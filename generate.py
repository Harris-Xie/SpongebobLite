"""
推理脚本，支持两种模式：
  pretrain：直接续写输入文本（测试语言建模能力）
  sft     ：对话格式，模型扮演 assistant 回答问题

生成采用"prefill + decode"两阶段：
  prefill：一次性处理整个 prompt，建立 KV cache
  decode ：每步只输入 1 个新 token，查 cache 避免重复计算，逐字流式输出
"""
import os, sys, argparse
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.append(os.path.dirname(__file__))
from model import SpongeBobLite, ModelConfig


# ─────────────────────────── Sampling ───────────────────────────────

def top_p_sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """
    Temperature + Top-p（nucleus）采样：
      temperature：控制随机性，越小越保守（→0 等价于贪心取 argmax）
      top_p：只从累积概率前 top_p 的候选词中采样，过滤掉低概率的长尾噪声
    """
    logits = logits / max(temperature, 1e-5)
    probs  = F.softmax(logits, dim=-1)

    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum_probs = sorted_probs.cumsum(dim=-1)
    # 去掉累积概率已超过 top_p 的词（保留第一个超过阈值的，确保至少有一个候选）
    mask = (cum_probs - sorted_probs) >= top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()

    next_token = sorted_idx[torch.multinomial(sorted_probs, num_samples=1)]
    return next_token.item()


# ─────────────────────────── Generate ───────────────────────────────

@torch.inference_mode()
def generate(model: SpongeBobLite, input_ids: torch.Tensor,
             max_new_tokens: int = 200,
             temperature: float = 0.8,
             top_p: float = 0.9,
             eos_token_id: int = 2) -> torch.Tensor:
    """
    带 KV cache 的自回归生成（可复用于外部调用）。
    返回包含 prompt + 生成内容的完整 token 序列。
    """
    model.eval()

    def sample(logits):
        return (logits.argmax().item() if temperature == 0.0
                else top_p_sample(logits, temperature, top_p))

    # 第一步：prefill，处理 prompt 并拿到第一个预测 token
    logits, past_kv = model.prefill(input_ids)
    next_token = sample(logits[0, -1])
    input_ids  = torch.cat([input_ids,
                             torch.tensor([[next_token]], device=input_ids.device)], dim=1)

    # 后续步：decode，每步只输入 1 个 token，利用 cache 加速
    for _ in range(max_new_tokens - 1):
        if next_token == eos_token_id:
            break
        logits, past_kv = model.decode(
            torch.tensor([[next_token]], device=input_ids.device), past_kv
        )
        next_token = sample(logits[0, -1])
        input_ids  = torch.cat([input_ids,
                                 torch.tensor([[next_token]], device=input_ids.device)], dim=1)

    return input_ids


# ─────────────────────────── Main ───────────────────────────────────

def main(args):
    device = torch.device(args.device)

    cfg = ModelConfig(
        hidden_size  = args.hidden_size,
        num_layers   = args.num_layers,
        num_heads    = args.num_heads,
        num_kv_heads = args.num_kv_heads,
        ffn_size     = args.ffn_size,
        vocab_size   = args.vocab_size,
        max_seq_len  = args.max_seq_len,
    )
    model = SpongeBobLite(cfg).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    print(f"[model] loaded from {args.ckpt}  ({model.num_params()/1e6:.1f}M params)")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)

    IM_START, IM_END, USER, ASST = 1, 2, 8, 9
    stop_token = None if args.mode == 'pretrain' else IM_END  # pretrain 不提前停止

    def sample(logits):
        return (logits[0, -1].argmax().item() if args.temperature == 0.0
                else top_p_sample(logits[0, -1], args.temperature, args.top_p))

    def run_one(prompt: str):
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)

        if args.mode == 'pretrain':
            # 直接把 prompt token 喂给模型，让它自由续写
            input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
        else:
            # SFT：包上对话模板，模型会续写 <asst> 之后的内容
            input_ids = torch.tensor(
                [[IM_START, USER] + prompt_tokens + [IM_END, ASST]],
                dtype=torch.long, device=device
            )

        print("[output] ", end="", flush=True)
        with torch.inference_mode():
            logits, past_kv = model.prefill(input_ids)
            next_token = sample(logits)
            print(tokenizer.decode([next_token], skip_special_tokens=False), end="", flush=True)

            for _ in range(args.max_new_tokens - 1):
                if stop_token is not None and next_token == stop_token:
                    break
                logits, past_kv = model.decode(
                    torch.tensor([[next_token]], device=device), past_kv
                )
                next_token = sample(logits)
                # 逐 token 打印，实现流式输出效果
                print(tokenizer.decode([next_token], skip_special_tokens=False), end="", flush=True)
        print()

    print(f"\n[mode] {args.mode} | 输入 prompt 后回车生成，输入 q 或 Ctrl-C 退出\n")
    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            break
        if not prompt:
            continue
        if prompt.lower() in ("q", "quit", "exit"):
            print("退出。")
            break
        run_one(prompt)


if __name__ == "__main__":
    _D = os.path.dirname(os.path.abspath(__file__))  # 脚本所在目录
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",           default=os.path.join(_D, 'out_pretrain/epoch_2.pt'), help="模型权重 .pt 路径")
    p.add_argument("--tokenizer_path", default=os.path.join(_D, '../mini_lm/tokenizer_15k'), help="tokenizer 目录")
    p.add_argument("--mode",           default="sft", choices=["pretrain", "sft"],
                                       help="pretrain=直接续写；sft=对话格式")
    p.add_argument("--max_new_tokens", type=int,   default=200)
    p.add_argument("--temperature",    type=float, default=0.8,  help="0=贪心；越大越随机")
    p.add_argument("--top_p",          type=float, default=0.9)
    # 模型结构（须与训练时一致）
    p.add_argument("--hidden_size",  type=int, default=512)
    p.add_argument("--num_layers",   type=int, default=8)
    p.add_argument("--num_heads",    type=int, default=8)
    p.add_argument("--num_kv_heads", type=int, default=4)
    p.add_argument("--ffn_size",     type=int, default=1536)
    p.add_argument("--vocab_size",   type=int, default=15000)
    p.add_argument("--max_seq_len",  type=int, default=512)
    p.add_argument("--device",       default="cpu")
    main(p.parse_args())
