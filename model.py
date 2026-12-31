"""Shaw-15M: nGPT Hyperspherical + 8:2 GQA + Canon-ABCD + Value Residual + Degree-3 FFN."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ShawConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 12
    n_q_heads: int = 8
    n_kv_heads: int = 2
    head_size: int = 64
    geo_h: int = 768
    geo_k: int = 3
    max_seq: int = 1024
    conv_k: int = 4
    eps: float = 1e-6


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)


def causal_shortconv4(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Causal depthwise 1D convolution of kernel size 4 (Canon layer)."""
    y = x * w[:, 0]
    if x.shape[1] > 1:
        y[:, 1:] = y[:, 1:] + x[:, :-1] * w[:, 1]
    if x.shape[1] > 2:
        y[:, 2:] = y[:, 2:] + x[:, :-2] * w[:, 2]
    if x.shape[1] > 3:
        y[:, 3:] = y[:, 3:] + x[:, :-3] * w[:, 3]
    return y


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat((x0 * cos + x1 * sin, -x0 * sin + x1 * cos), dim=-1)


class ShawBlock(nn.Module):
    def __init__(self, cfg: ShawConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.q_dim = cfg.n_q_heads * cfg.head_size
        self.kv_dim = cfg.n_kv_heads * cfg.head_size
        self.qkv_dim = self.q_dim + 2 * self.kv_dim
        self.sqrt_d = math.sqrt(cfg.d_model)

        # Canon-A (pre-attention) & Canon-B (post-QKV)
        self.conv_w = nn.Parameter(torch.zeros(cfg.d_model, cfg.conv_k))
        self.conv_w.data[:, 0] = 1.0
        self.gqa_qkv = nn.Parameter(torch.empty(self.qkv_dim, cfg.d_model))
        nn.init.uniform_(self.gqa_qkv, -1.0 / self.sqrt_d, 1.0 / self.sqrt_d)
        self.conv_b_w = nn.Parameter(torch.zeros(self.qkv_dim, cfg.conv_k))
        self.conv_b_w.data[:, 0] = 1.0

        # Cross-layer Value Residual (v_first)
        self.v_lam = nn.Parameter(torch.full((self.kv_dim,), -2.0)) if layer_idx > 0 else None

        self.gqa_o = nn.Parameter(torch.empty(cfg.d_model, self.q_dim))
        nn.init.uniform_(self.gqa_o, -1.0 / math.sqrt(self.q_dim), 1.0 / math.sqrt(self.q_dim))
        self.alpha_a = nn.Parameter(torch.full((cfg.d_model,), 0.05))

        # Canon-C (pre-FFN) & Degree-3 FFN + Canon-D (hidden)
        self.conv_c_w = nn.Parameter(torch.zeros(cfg.d_model, cfg.conv_k))
        self.conv_c_w.data[:, 0] = 1.0
        self.geo_in = nn.Parameter(l2_norm(torch.randn(cfg.geo_k * cfg.geo_h, cfg.d_model)))
        self.geo_c = nn.Parameter(torch.tensor([[0.70710678, 0.5, 0.5]]).repeat(cfg.geo_h, 1))
        self.geo_s = nn.Parameter(torch.full((cfg.geo_h,), 2.0))
        self.conv_d_w = nn.Parameter(torch.zeros(cfg.geo_h, cfg.conv_k))
        self.conv_d_w.data[:, 0] = 1.0
        self.geo_out = nn.Parameter(torch.empty(cfg.d_model, cfg.geo_h))
        nn.init.uniform_(self.geo_out, -1.0 / math.sqrt(cfg.geo_h), 1.0 / math.sqrt(cfg.geo_h))
        self.alpha_f = nn.Parameter(torch.full((cfg.d_model,), 0.05))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        cfg = self.cfg

        # Attention sub-block
        cx = causal_shortconv4(x, self.conv_w)
        qkv = causal_shortconv4(F.linear(cx, self.gqa_qkv) * self.sqrt_d, self.conv_b_w)
        q = rms_norm(apply_rope(qkv[..., : self.q_dim].view(B, T, cfg.n_q_heads, cfg.head_size), cos, sin)).transpose(1, 2)
        k = rms_norm(apply_rope(qkv[..., self.q_dim : self.q_dim + self.kv_dim].view(B, T, cfg.n_kv_heads, cfg.head_size), cos, sin)).transpose(1, 2)
        v_raw = qkv[..., self.q_dim + self.kv_dim :]
        if v_first is None:
            v_first = v_raw
            v_use = v_raw
        else:
            v_use = v_raw + torch.sigmoid(self.v_lam) * (v_first - v_raw)
        v = v_use.view(B, T, cfg.n_kv_heads, cfg.head_size).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        o = o.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        a_out = F.linear(o, self.gqa_o)
        x = l2_norm(x + self.alpha_a * (l2_norm(a_out) - x))

        # Degree-3 FFN sub-block
        cx_f = causal_shortconv4(x, self.conv_c_w)
        z = (F.linear(cx_f, self.geo_in) * self.sqrt_d).view(B, T, cfg.geo_h, cfg.geo_k)
        c = l2_norm(self.geo_c)
        p = z[..., 0] * (c[:, 0] + z[..., 1] * (c[:, 1] + c[:, 2] * z[..., 2]))
        s = self.geo_s.clamp(min=0.25)
        h = p * torch.pow(1.0 + (p / s) ** 2, -1.0 / 3.0)
        h = causal_shortconv4(h, self.conv_d_w)
        f_out = F.linear(h, self.geo_out)
        x = l2_norm(x + self.alpha_f * (l2_norm(f_out) - x))
        return x, v_first


class ShawLM(nn.Module):
    def __init__(self, cfg: ShawConfig = ShawConfig()):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model) / math.sqrt(cfg.d_model))
        self.layers = nn.ModuleList([ShawBlock(cfg, l) for l in range(cfg.n_layers)])
        self.s_z = nn.Parameter(torch.full((cfg.vocab_size,), math.sqrt(cfg.d_model)))

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, cfg.head_size, 2, dtype=torch.float32) / cfg.head_size))
        freqs = torch.outer(torch.arange(cfg.max_seq, dtype=torch.float32), inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _, T = tokens.shape
        x = l2_norm(F.embedding(tokens, self.emb))
        cos = self.cos[:T][None, :, None, :]
        sin = self.sin[:T][None, :, None, :]
        v_first = None
        for layer in self.layers:
            x, v_first = layer(x, cos, sin, v_first)
        return F.linear(x, self.emb) * self.s_z

    @torch.inference_mode()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new: int = 128,
        temp: float = 0.75,
        top_k: int = 40,
        min_p: float = 0.05,
        rep_penalty: float = 1.15,
    ) -> torch.Tensor:
        x = tokens
        for _ in range(max_new):
            logits = self(x[:, -self.cfg.max_seq :])[0, -1].float()
            if rep_penalty != 1.0:
                recent = x[0, -64:].unique()
                sc = logits[recent]
                logits[recent] = torch.where(sc > 0, sc / rep_penalty, sc * rep_penalty)
            if temp <= 0.0:
                nxt = int(logits.argmax().item())
            else:
                probs = torch.softmax(logits / temp, dim=-1)
                if min_p > 0.0:
                    probs = torch.where(probs >= probs.max() * min_p, probs, torch.zeros_like(probs))
                v, ix = torch.topk(probs, min(top_k, probs.numel()))
                nxt = int(ix[torch.multinomial(v / v.sum(), 1)].item()) if v.sum() > 0 else int(logits.argmax().item())
            x = torch.cat([x, torch.tensor([[nxt]], device=x.device, dtype=torch.long)], dim=1)
        return x

    @classmethod
    def from_raw_bin(cls, path: str | Path, cfg: ShawConfig = ShawConfig()) -> "ShawLM":
        model = cls(cfg)
        w = torch.from_numpy(np.fromfile(path, dtype=np.float32).copy())
        pos = 0
        ordered = [model.emb, *[p for layer in model.layers for p in layer.parameters()], model.s_z]
        with torch.no_grad():
            for p in ordered:
                n = p.numel()
                p.copy_(w[pos : pos + n].view_as(p))
                pos += n
        assert pos == w.numel(), f"Expected {w.numel()} floats, read {pos}"
        return model
