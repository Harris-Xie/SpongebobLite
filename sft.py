"""
SFT（监督微调）训练脚本：在预训练模型基础上，用对话数据教模型"怎么回答问题"。
与 pretrain.py 结构对称，核心差异：
  1. 只对 assistant 的回复部分计算 loss，user 输入部分 mask 掉（=-100）
  2. 从预训练 checkpoint 初始化，而非随机初始化

对话格式（jsonl 每行）：
  {"conversations": [
    {"role": "user",      "content": "你好"},
    {"role": "assistant", "content": "你好！有什么我可以帮你的吗？"}
  ]}

特殊 token ID（与 tokenizer_15k 对应）：
  1=<|im_start|>  2=<|im_end|>  8=<|user|>  9=<|assistant|>
"""
import os, sys, json, math, time, argparse
import torch
from torch import optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

sys.path.append(os.path.dirname(__file__))
from model import SpongeBobLite, ModelConfig


# ─────────────────────────── Dataset ────────────────────────────────

class SFTDataset(Dataset):
    # 特殊 token ID（与 tokenizer_15k 约定一致）
    IM_START = 1
    IM_END   = 2
    USER     = 8
    ASST     = 9

    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 512):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        # 直接全部读入内存（SFT 数据通常不大）
        with open(jsonl_path, encoding='utf-8') as f:
            self.data = [json.loads(line) for line in f if line.strip()]
        print(f"[data] {len(self.data)} conversations from {jsonl_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        将一条对话拼成如下序列：
          input:  <im_start> <user> ...话语... <im_end> <asst> ...回复... <im_end>
          labels: -100       -100   -100        -100     <asst> ...回复... <im_end>
        只有 assistant 部分的 label 是真实 token，其余为 -100（不计 loss）。
        """
        ids    = [self.IM_START]
        labels = [-100]  # <im_start> 不计 loss

        for turn in self.data[idx]['conversations']:
            tokens = self.tokenizer.encode(turn['content'], add_special_tokens=False)
            if turn['role'] == 'user':
                toks    = [self.USER] + tokens + [self.IM_END]
                ids    += toks
                labels += [-100] * len(toks)   # user 部分全部 mask
            else:  # assistant
                toks    = [self.ASST] + tokens + [self.IM_END]
                ids    += toks
                labels += toks                 # assistant 部分正常计算 loss

        # 超长截断
        ids    = ids[:self.max_len]
        labels = labels[:self.max_len]
        # 不足则右侧 padding（padding 位置 label=-100，不计 loss）
        pad     = self.max_len - len(ids)
        ids    += [0] * pad
        labels += [-100] * pad

        return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


# ─────────────────────────── LR Schedule ────────────────────────────

def get_lr(step: int, total_steps: int, max_lr: float, min_lr: float = 0.0) -> float:
    """
    SFT 的 warmup 比预训练略长（5% vs 3%），因为从已有权重微调，
    初期需要更温和地适应新任务分布。
    """
    warmup = int(total_steps * 0.05)
    if step < warmup:
        return max_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total_steps - warmup, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ─────────────────────────── Train ──────────────────────────────────

def train(args):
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

    # 从预训练权重初始化（迁移学习：继承语言能力，再学对话风格）
    if args.from_pretrain and os.path.exists(args.from_pretrain):
        state = torch.load(args.from_pretrain, map_location='cpu')
        model.load_state_dict(state)
        print(f"[model] loaded from {args.from_pretrain}")
    else:
        print("[model] no pretrain checkpoint found, training from scratch")
    print(f"[model] {model.num_params()/1e6:.2f}M params")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    dataset   = SFTDataset(args.jsonl_path, tokenizer, max_len=args.max_seq_len)
    loader    = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                           num_workers=4, pin_memory=True)

    # SFT 用更小的 lr（防止灾难性遗忘）和更小的 weight_decay
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))

    total_steps = args.epochs * len(loader)
    os.makedirs(args.save_dir, exist_ok=True)

    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)

            lr = get_lr(global_step, total_steps, args.lr)
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                _, loss = model(x, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1

            if step % args.log_interval == 0:
                elapsed = time.time() - t0
                eta_min = elapsed / max(step + 1, 1) * len(loader) / 60 - elapsed / 60
                print(f"epoch {epoch+1}/{args.epochs} | step {step}/{len(loader)} "
                      f"| loss {loss.item():.4f} | lr {lr:.2e} | eta {eta_min:.1f}min")

        ckpt = os.path.join(args.save_dir, f"epoch_{epoch+1}.pt")
        torch.save(model.state_dict(), ckpt)
        print(f"[ckpt] saved → {ckpt}")

    print("Done.")


# ─────────────────────────── Entry ──────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # 数据 & 保存（路径需手动填写）
    p.add_argument("--jsonl_path",     default='', help="SFT 对话数据 jsonl 路径")
    p.add_argument("--tokenizer_path", default='', help="tokenizer 目录路径")
    p.add_argument("--from_pretrain",  default='', help="预训练权重 .pt 路径")
    p.add_argument("--save_dir",       default="./out_sft")
    # 模型结构（须与 pretrain 完全一致）
    p.add_argument("--hidden_size",  type=int, default=512)
    p.add_argument("--num_layers",   type=int, default=8)
    p.add_argument("--num_heads",    type=int, default=8)
    p.add_argument("--num_kv_heads", type=int, default=4)
    p.add_argument("--ffn_size",     type=int, default=1536)
    p.add_argument("--vocab_size",   type=int, default=15000)
    p.add_argument("--max_seq_len",  type=int, default=512)
    # 训练超参
    p.add_argument("--epochs",       type=int,   default=3)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=2e-5)
    p.add_argument("--log_interval", type=int,   default=50)
    p.add_argument("--device",       default="cuda:0")
    train(p.parse_args())
