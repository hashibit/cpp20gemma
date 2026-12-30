"""PyTorch twin of the engine architecture (py/reference_model.py):
  h = embed_tokens[tok] + embed_positions[pos]
  per layer: h += o(attn(rope(q), rope(k), v)) on rmsnorm(h); h += down(silu(gate) * up) on rmsnorm(h)
  logits = lm_head(rmsnorm(h))
RMSNorm is x / sqrt(mean(x^2) + eps) * gamma (no 1 + gamma). RoPE uses
interleaved pairs (2j, 2j+1). Query head h reads KV head h * n_kv // n_heads.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6
_BASE = dict(vocab_size=8261, max_seq_len=512, head_dim=64, rope_base=10000.0)
CONFIGS = {  # head_dim must equal dim / n_heads; vocab_size must equal prep.py's value
    "24m": dict(_BASE, n_layers=8, dim=384, n_heads=6, n_kv_heads=2, mlp_dim=1536),
    "70m": dict(_BASE, n_layers=10, dim=640, n_heads=10, n_kv_heads=2, mlp_dim=2560),
}
CFG = CONFIGS["24m"]


def rmsnorm(x, g):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * g


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, kv = c["dim"], c["n_kv_heads"] * c["head_dim"]
        self.q, self.k = nn.Linear(d, d, bias=False), nn.Linear(d, kv, bias=False)
        self.v, self.o = nn.Linear(d, kv, bias=False), nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, c["mlp_dim"], bias=False)
        self.up = nn.Linear(d, c["mlp_dim"], bias=False)
        self.down = nn.Linear(c["mlp_dim"], d, bias=False)
        self.gamma_attn = nn.Parameter(torch.ones(d))
        self.gamma_ffn = nn.Parameter(torch.ones(d))


class GujiModel(nn.Module):
    def __init__(self, c=CFG):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["dim"])
        self.embed_positions = nn.Embedding(c["max_seq_len"], c["dim"])
        self.layers = nn.ModuleList(Layer(c) for _ in range(c["n_layers"]))
        self.final_norm_gamma = nn.Parameter(torch.ones(c["dim"]))
        self.lm_head = nn.Linear(c["dim"], c["vocab_size"], bias=False)

        hd = c["head_dim"]
        freqs = 1.0 / (c["rope_base"] ** (torch.arange(hd // 2, dtype=torch.float32) * 2 / hd))
        ang = torch.arange(c["max_seq_len"], dtype=torch.float32)[:, None] * freqs[None, :]
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

        for n, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * c["n_layers"]) if n.endswith(("o.weight", "down.weight")) else 0.02
                nn.init.normal_(p, 0.0, std)

    def rope(self, x, T):  # x: [B, H, T, hd]
        c, s = self.cos[:T], self.sin[:T]
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), -1).flatten(-2)

    def forward(self, idx):
        c = self.c
        B, T = idx.shape
        nh, nkv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
        h = self.embed_tokens(idx) + self.embed_positions.weight[:T]
        for L in self.layers:
            x = rmsnorm(h, L.gamma_attn)
            q = self.rope(L.q(x).view(B, T, nh, hd).transpose(1, 2), T)
            k = self.rope(L.k(x).view(B, T, nkv, hd).transpose(1, 2), T)
            v = L.v(x).view(B, T, nkv, hd).transpose(1, 2)
            k = k.repeat_interleave(nh // nkv, dim=1)
            v = v.repeat_interleave(nh // nkv, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + L.o(a.transpose(1, 2).reshape(B, T, c["dim"]))
            x = rmsnorm(h, L.gamma_ffn)
            h = h + L.down(F.silu(L.gate(x)) * L.up(x))
        return self.lm_head(rmsnorm(h, self.final_norm_gamma))

    def engine_tensors(self):
        """fp32 numpy tensors keyed by the names in py/common.py tensor_order."""
        t = {"embed_tokens": self.embed_tokens.weight, "embed_positions": self.embed_positions.weight,
             "final_norm_gamma": self.final_norm_gamma, "lm_head": self.lm_head.weight}
        for l, L in enumerate(self.layers):
            for name, p in [("q_proj", L.q.weight), ("k_proj", L.k.weight), ("v_proj", L.v.weight),
                            ("o_proj", L.o.weight), ("gate_proj", L.gate.weight), ("up_proj", L.up.weight),
                            ("down_proj", L.down.weight), ("gamma_attn", L.gamma_attn),
                            ("gamma_ffn", L.gamma_ffn)]:
                t[f"{name}_{l}"] = p
        return {k: v.detach().float().cpu().numpy() for k, v in t.items()}
