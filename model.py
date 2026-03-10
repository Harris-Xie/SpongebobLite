"""
Decoder-only LLM，结构：Embedding → N × (Attention + FFN) → LMHead
"""
import torch
import torch.nn.functional as F
from torch import nn
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size:   int   = 15000
    hidden_size:  int   = 512
    num_layers:   int   = 8
    num_heads:    int   = 8
    num_kv_heads: int   = 4      # GQA：KV 头比 Q 头少，节省显存；等于 num_heads 时退化为标准 MHA
    ffn_size:     int   = 1536   # SwiGLU 中间层维度
    max_seq_len:  int   = 512
    rope_base:    float = 10000.0
    norm_eps:     float = 1e-5


# ───────────────────────────── RMSNorm ──────────────────────────────

class RMSNorm(nn.Module):
    """比 LayerNorm 更简洁的归一化：只除以 RMS，不减均值。"""
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).type_as(x) * self.weight


# ───────────────────────────── RoPE ─────────────────────────────────

def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0):
    """
    RoPE（旋转位置编码）：把位置信息编码进 Q/K 的旋转角度，
    而非加在词向量上，对长序列外推更好。
    预计算好 cos/sin 表，训练和推理时直接查表。
    """
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t     = torch.arange(max_seq_len)
    freqs = torch.outer(t, theta)
    cos   = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
    sin   = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """将旋转位置编码施加到 Q 或 K 上。x: (B, n_heads, T, head_dim)"""
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    half  = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)  # 旋转半个维度
    return x * cos + x_rot * sin


# ───────────────────────────── GQA 工具 ─────────────────────────────

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    GQA（分组查询注意力）辅助函数。
    把 KV 头重复 n_rep 次，使其数量与 Q 头对齐，然后再做注意力计算。
    """
    if n_rep == 1:
        return x
    B, n_kv, T, hd = x.shape
    return x.unsqueeze(2).expand(B, n_kv, n_rep, T, hd).reshape(B, n_kv * n_rep, T, hd)


# ───────────────────────────── Attention ────────────────────────────

class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads    = config.num_heads
        self.n_kv_heads = config.num_kv_heads
        self.n_rep      = self.n_heads // self.n_kv_heads  # 每个 KV 头被多少 Q 头共享
        self.head_dim   = config.hidden_size // config.num_heads

        self.q_proj = nn.Linear(config.hidden_size, self.n_heads    * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size,    bias=False)

    def _qkv(self, x, cos, sin):
        """线性投影 + reshape 成多头格式 + 施加 RoPE。"""
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads,    self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    # ── 训练 & prefill 共用路径 ───────────────────────────────────────
    def forward(self, x, cos, sin):
        """
        处理完整序列，is_causal=True 保证每个位置只能看到自身及之前的 token。
        同时返回 (k, v)：训练时丢弃，prefill 时保存为 KV cache。
        """
        B, T, C = x.shape
        q, k, v = self._qkv(x, cos, sin)
        out = F.scaled_dot_product_attention(
            q, repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep), is_causal=True
        )
        return self.o_proj(out.transpose(1, 2).reshape(B, T, C)), (k, v)

    # ── decode 专用路径 ───────────────────────────────────────────────
    def decode(self, x, cos, sin, past_kv):
        """
        每次只输入 1 个新 token，将其 K/V 拼到历史 cache 后面。
        由于 Q 只有 1 个位置且历史在前，天然满足因果顺序，无需 mask。
        """
        B, T, C = x.shape
        q, k, v = self._qkv(x, cos, sin)

        k = torch.cat([past_kv[0], k], dim=2)  # 历史 K + 新 K
        v = torch.cat([past_kv[1], v], dim=2)  # 历史 V + 新 V

        out = F.scaled_dot_product_attention(
            q, repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep), is_causal=False
        )
        return self.o_proj(out.transpose(1, 2).reshape(B, T, C)), (k, v)


# ───────────────────────────── SwiGLU FFN ───────────────────────────

class FFN(nn.Module):
    """
    SwiGLU 前馈网络：down(silu(gate(x)) * up(x))
    用门控机制控制信息流，比普通 ReLU FFN 效果更好。
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.ffn_size, bias=False)
        self.up   = nn.Linear(config.hidden_size, config.ffn_size, bias=False)
        self.down = nn.Linear(config.ffn_size,    config.hidden_size, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ───────────────────────────── Block ────────────────────────────────

class Block(nn.Module):
    """
    一个 Transformer 层 = Attention + FFN，均采用 Pre-Norm + 残差连接。
    Pre-Norm（先归一化再计算）比 Post-Norm 训练更稳定。
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, config.norm_eps)
        self.attn  = Attention(config)
        self.norm2 = RMSNorm(config.hidden_size, config.norm_eps)
        self.ffn   = FFN(config)

    def forward(self, x, cos, sin):
        attn_out, kv = self.attn.forward(self.norm1(x), cos, sin)
        x = x + attn_out            # 残差：保留原始信号
        x = x + self.ffn(self.norm2(x))
        return x, kv

    def decode(self, x, cos, sin, past_kv):
        attn_out, new_kv = self.attn.decode(self.norm1(x), cos, sin, past_kv)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv


# ───────────────────────────── SpongeBobLite ────────────────────────

class SpongeBobLite(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config  = config
        self.embed   = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers  = nn.ModuleList([Block(config) for _ in range(config.num_layers)])
        self.norm    = RMSNorm(config.hidden_size, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # 权重绑定：输入嵌入与输出投影共享参数，减少参数量

        # RoPE 表预计算并注册为 buffer（跟随模型移动到 GPU，但不参与梯度计算）
        cos, sin = precompute_rope(
            config.hidden_size // config.num_heads,
            config.max_seq_len, config.rope_base
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        """标准正态初始化，std=0.02 是 GPT 系列的经典设定。"""
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    # ── 训练路径 ──────────────────────────────────────────────────────
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None):
        """
        训练时调用。计算 next-token prediction loss：
        用位置 0~T-2 的输出预测位置 1~T-1 的 token（shift by 1）。
        labels 中 -100 的位置不计入 loss（用于 SFT 的 user 部分 mask）。
        """
        B, T = input_ids.shape
        x = self.embed(input_ids)
        cos, sin = self.cos[:T], self.sin[:T]

        for layer in self.layers:
            x, _ = layer.forward(x, cos, sin)  # 训练时不需要 KV cache，直接丢弃

        logits = self.lm_head(self.norm(x))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100
            )
        return logits, loss

    # ── 推理路径：两步 ────────────────────────────────────────────────
    def prefill(self, input_ids: torch.Tensor):
        """
        推理第一步：处理完整 prompt，计算并保存每层的 KV cache。
        返回 logits（用于采样第一个新 token）和 past_kv（供后续 decode 使用）。
        """
        B, T = input_ids.shape
        x = self.embed(input_ids)
        cos, sin = self.cos[:T], self.sin[:T]

        past_kv = []
        for layer in self.layers:
            x, kv = layer.forward(x, cos, sin)
            past_kv.append(kv)   # 每层的 K、V 都保存下来

        return self.lm_head(self.norm(x)), past_kv

    def decode(self, token: torch.Tensor, past_kv: list):
        """
        推理后续步：每次只输入 1 个新 token，利用 past_kv 中缓存的历史
        避免对 prompt 重复计算，大幅提升生成速度。
        """
        x = self.embed(token)
        start    = past_kv[0][0].shape[2]                   # 当前已缓存的序列长度
        cos, sin = self.cos[start:start+1], self.sin[start:start+1]

        new_past_kv = []
        for layer, kv in zip(self.layers, past_kv):
            x, new_kv = layer.decode(x, cos, sin, kv)
            new_past_kv.append(new_kv)

        return self.lm_head(self.norm(x)), new_past_kv

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
