"""
预训练脚本：让模型学会"预测下一个 token"，即语言建模基础能力。
单卡，无 DDP / SwanLab / 断点续训。

数据格式：numpy memmap .bin 文件（uint16）+ 同名 .meta JSON。
  .meta: {"seq_len": 512, "num_chunks": N, "shape": [N, 512]}
"""
import os, sys, json, math, time, argparse
import numpy as np
import torch
from torch import optim
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(__file__))
from model import SpongeBobLite, ModelConfig


# ─────────────────────────── Dataset ────────────────────────────────

class PretrainDataset(Dataset):
    def __init__(self, bin_path: str):
        meta_path = bin_path.replace('.bin', '.meta')
        with open(meta_path) as f:
            meta = json.load(f)
        # memmap 本身不加载文件，np.array() 强制把整个文件读入 RAM，
        # 避免训练时随机磁盘 IO（在网络文件系统上尤其重要）
        print(f"[data] loading {bin_path} into RAM ...")
        mmap = np.memmap(bin_path, dtype=np.uint16, mode='r', shape=tuple(meta['shape']))
        self.data = np.array(mmap)
        del mmap
        print(f"[data] {len(self.data)} chunks, seq_len={meta['seq_len']}, "
              f"RAM usage ≈ {self.data.nbytes / 1024**3:.2f} GB")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chunk = torch.from_numpy(self.data[idx].astype(np.int64))
        # 预训练目标：用 token[0..T-2] 预测 token[1..T-1]，所以 x==y，shift 在模型内部做
        return chunk, chunk


# ─────────────────────────── LR Schedule ────────────────────────────

def get_lr(step: int, total_steps: int, max_lr: float, min_lr: float = 0.0) -> float:
    """
    Warmup + Cosine Decay：
      前 3% 步线性升温（防止训练初期梯度爆炸）；
      之后余弦衰减到 min_lr（让模型在后期精细收敛）。
    """
    warmup = int(total_steps * 0.03)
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
    print(f"[model] {model.num_params()/1e6:.2f}M params")

    dataset = PretrainDataset(args.bin_path)
    # prefetch_factor + persistent_workers：让数据加载与 GPU 计算尽量并行
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                         num_workers=4, pin_memory=True,
                         prefetch_factor=4, persistent_workers=True)

    # AdamW：Adam + 权重衰减（L2 正则化的改进版，不对 bias/norm 参数衰减）
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1,
                            betas=(0.9, 0.95))

    total_steps = args.epochs * len(loader)
    os.makedirs(args.save_dir, exist_ok=True)

    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)

            # 每步手动更新学习率（PyTorch scheduler 也可以做，这里为了透明直接写）
            lr = get_lr(global_step, total_steps, args.lr)
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            # bfloat16 混合精度：用低精度做前向/反向，减少显存；bf16 比 fp16 数值更稳定
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                _, loss = model(x, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪，防止梯度爆炸
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)  # set_to_none 比置零更节省内存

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
    _D = os.path.dirname(os.path.abspath(__file__))  # 脚本所在目录，用于构造相对路径
    p = argparse.ArgumentParser()
    # 数据 & 保存
    p.add_argument("--bin_path",  default=os.path.join(_D, '../../data/pretrain_data/spongebob_pretrain_512.bin'), help=".bin 预训练数据文件路径")
    p.add_argument("--save_dir",  default="./out_pretrain")
    # 模型结构
    p.add_argument("--hidden_size",  type=int, default=512)
    p.add_argument("--num_layers",   type=int, default=8)
    p.add_argument("--num_heads",    type=int, default=8)
    p.add_argument("--num_kv_heads", type=int, default=4)
    p.add_argument("--ffn_size",     type=int, default=1536)
    p.add_argument("--vocab_size",   type=int, default=15000)
    p.add_argument("--max_seq_len",  type=int, default=512)
    # 训练超参
    p.add_argument("--epochs",       type=int,   default=2)
    p.add_argument("--batch_size",   type=int,   default=100)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--log_interval", type=int,   default=1)
    p.add_argument("--device",       default="cuda:0")
    train(p.parse_args())
