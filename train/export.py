#!/usr/bin/env python3
"""Export a checkpoint to GMW1 weights and measure the INT8 cost on the validation rows.

  python train/export.py                # train/out/ckpt.pt    -> train/out/weights.bin
  python train/export.py --task qa      # train/out/ckpt_qa.pt -> train/out/weights_qa.bin
"""
import argparse, os, sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py"))
from common import quantize, write_weights  # noqa: E402
from reference_model import TokenizerRef  # noqa: E402
from model import CONFIGS, GujiModel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "train", "out"))
ap.add_argument("--task", choices=["translate", "qa"], default="translate")
ap.add_argument("--size", choices=list(CONFIGS), default="24m")
args = ap.parse_args()
CFG = CONFIGS[args.size]
SUF = "" if args.size == "24m" else f"_{args.size}"
TAG = "_qa" if args.task == "qa" else ""

model = GujiModel(CFG)
model.load_state_dict(torch.load(os.path.join(args.out, f"ckpt{SUF}{TAG}.pt"), map_location="cpu"))
model.eval()
wpath = os.path.join(args.out, f"weights{SUF}{TAG}.bin")
write_weights(wpath, CFG, model.engine_tensors())
print(f"wrote {wpath}  {os.path.getsize(wpath) // 1024} KiB")

# The chat template must encode to the same ids that training used.
tok = TokenizerRef(os.path.join(args.out, "tokenizer.bin"))
ids = tok.encode("<bos><start_of_turn>user\n学而<end_of_turn>\n<start_of_turn>model\n")
assert ids[:2] == [1, 4] and 2 in ids, ids

T = CFG["max_seq_len"]
val = np.fromfile(os.path.join(args.out, f"val{TAG}.u16"), np.uint16).reshape(-1, T)[:128]
val = torch.from_numpy(val.astype(np.int64))


@torch.no_grad()
def val_loss(m):
    tot, n = 0.0, 0
    for i in range(0, len(val), 16):
        x = val[i:i + 16]
        y = x[:, 1:].masked_fill(x[:, 1:] == 0, -100)
        lg = m(x[:, :-1])
        tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum").item()
        n += (y != -100).sum().item()
    return tot / n


fp32 = val_loss(model)
# Replace each matrix with its INT8 dequantized copy (same scheme as the engine).
sd = model.state_dict()
for k, v in sd.items():
    if v.dim() == 2:
        q, s = quantize(v.numpy())
        sd[k] = torch.from_numpy(q.astype(np.float32) * s)
model.load_state_dict(sd)
i8 = val_loss(model)
print(f"val loss fp32 {fp32:.4f}  int8 {i8:.4f}  (ppl {np.exp(fp32):.2f} -> {np.exp(i8):.2f})")
