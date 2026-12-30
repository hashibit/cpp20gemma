#!/usr/bin/env python3
"""Train GujiModel for a fixed wall-clock budget on CUDA, MPS or CPU.

  python train/train.py --minutes 55                                   # translation, from scratch
  python train/train.py --minutes 45 --task qa --init train/out/ckpt.pt  # QA fine-tune
"""
import argparse, math, os, struct, time

import numpy as np
import torch
import torch.nn.functional as F

from model import CONFIGS, GujiModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "train", "out"))
ap.add_argument("--task", choices=["translate", "qa"], default="translate")
ap.add_argument("--init", default="", help="checkpoint to start from")
ap.add_argument("--minutes", type=float, default=55)
ap.add_argument("--size", choices=list(CONFIGS), default="24m", help="model size in model.py CONFIGS")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--compile", action="store_true", help="torch.compile (CUDA on Linux works best)")
args = ap.parse_args()

CFG = CONFIGS[args.size]
SUF = "" if args.size == "24m" else f"_{args.size}"  # file name suffix
TAG = "_qa" if args.task == "qa" else ""
B, PAD, BUDGET = args.batch, 0, args.minutes * 60
LR = 1.5e-3 if args.size == "24m" else 8e-4  # a larger model needs a lower peak LR
LR, WARM = (LR * 0.4, 100) if args.init else (LR, 300)
dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
amp = dev.type in ("cuda", "mps")  # bf16 autocast; CPU stays fp32
torch.manual_seed(0)
print(f"device {dev}", flush=True)

with open(os.path.join(args.out, "tokenizer.bin"), "rb") as f:
    vocab = struct.unpack("<4sII", f.read(12))[2]
assert vocab == CFG["vocab_size"], f"tokenizer vocab {vocab} != model.py CFG vocab_size {CFG['vocab_size']}"

T = CFG["max_seq_len"]
train = np.fromfile(os.path.join(args.out, f"train{TAG}.u16"), np.uint16).reshape(-1, T)
val = np.fromfile(os.path.join(args.out, f"val{TAG}.u16"), np.uint16).reshape(-1, T)[:256]
val = torch.from_numpy(val.astype(np.int64))

model = GujiModel(CFG)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location="cpu"))
model = model.to(dev)
fwd = torch.compile(model) if args.compile else model
print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M  train rows {len(train)}", flush=True)
decay = [p for p in model.parameters() if p.dim() == 2]
other = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=other, weight_decay=0.0)],
                        lr=LR, betas=(0.9, 0.95))
ckpt = os.path.join(args.out, f"ckpt{SUF}{TAG}.pt")


def loss_fn(x):
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
        logits = fwd(x[:, :-1])
    y = x[:, 1:].masked_fill(x[:, 1:] == PAD, -100)
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)


@torch.no_grad()
def evaluate():
    model.eval()
    ls = [loss_fn(val[i:i + B].to(dev)).item() for i in range(0, len(val), B)]
    model.train()
    return sum(ls) / len(ls)


best = float("inf")


def save_if_best(v):
    """Keep only the checkpoint with the lowest validation loss."""
    global best
    mark = ""
    if v < best:
        best, mark = v, "  (saved)"
        torch.save(model.state_dict(), ckpt)
    print(f"  val {v:.3f}{mark}", flush=True)


t0, step, perm, pi = time.time(), 0, np.random.permutation(len(train)), 0
while (el := time.time() - t0) < BUDGET:
    frac = el / BUDGET
    lr = LR * min(1.0, (step + 1) / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups:
        g["lr"] = lr
    if pi + B > len(perm):
        perm, pi = np.random.permutation(len(train)), 0
    x = torch.from_numpy(train[perm[pi:pi + B]].astype(np.int64)).to(dev)
    pi += B
    loss = loss_fn(x)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    step += 1
    if step % 200 == 0:
        print(f"step {step}  {el / 60:.1f}min  epoch {step * B / len(train):.2f}  "
              f"lr {lr:.2e}  loss {loss.item():.3f}", flush=True)
    if step % 500 == 0:
        save_if_best(evaluate())

v = evaluate()
print(f"done step {step}  val {v:.3f}", flush=True)
save_if_best(v)
print(f"kept checkpoint: val {best:.3f}", flush=True)
