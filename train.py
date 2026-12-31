#!/usr/bin/env python3
"""Minimal PyTorch training script for Shaw-15M (AdamW + Oblique Manifold retraction)."""

import argparse
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from model import ShawConfig, ShawLM, l2_norm


def load_bin(path: Path) -> tuple[np.ndarray, float]:
    with open(path, "rb") as f:
        n_tokens, n_bytes = struct.unpack("<QQ", f.read(16))
    arr = np.memmap(path, dtype=np.int16, mode="r", offset=16, shape=(n_tokens,))
    return arr, n_bytes / max(n_tokens, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-bin", type=Path, required=True)
    ap.add_argument("--val-bin", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("shaw_15m_trained.safetensors"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--val-every", type=int, default=1000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ShawConfig(max_seq=args.seq_len)
    model = ShawLM(cfg).to(device)
    print(f"Shaw-15M: {sum(p.numel() for p in model.parameters()):,} params on {device}")

    decay_params = [p for n, p in model.named_parameters() if p.ndim == 2 and "emb" not in n and "geo_in" not in n]
    nodecay_params = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "emb" not in n and "geo_in" not in n)]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.wd}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    tr_arr, tr_bpt = load_bin(args.train_bin)
    va_arr, va_bpt = load_bin(args.val_bin)
    stride = args.batch_size * args.seq_len
    total_steps = (len(tr_arr) - 1) // stride

    t0 = time.time()
    for step in range(1, total_steps + 1):
        # Cosine LR schedule with warmup
        if step <= args.warmup:
            scale = max(0.05, step / args.warmup)
        else:
            prog = (step - args.warmup) / max(1, total_steps - args.warmup)
            scale = 0.02 + 0.49 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = args.lr * scale

        off = (step - 1) * stride
        chunk = torch.from_numpy(np.array(tr_arr[off : off + stride + 1], dtype=np.int64)).to(device)
        x = chunk[:-1].view(args.batch_size, args.seq_len)
        y = chunk[1:].view(args.batch_size, args.seq_len)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
        loss.backward()

        # Riemannian tangent-space projection for geo_in (Oblique Manifold)
        with torch.no_grad():
            for layer in model.layers:
                w, g = layer.geo_in.data, layer.geo_in.grad
                if g is not None:
                    g.sub_((w * g).sum(dim=-1, keepdim=True) * w)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Oblique Manifold retraction
        with torch.no_grad():
            for layer in model.layers:
                layer.geo_in.data.copy_(l2_norm(layer.geo_in.data))

        if step % 100 == 0 or step == 1 or step == total_steps:
            dt = time.time() - t0
            bpb = loss.item() / (math.log(2.0) * tr_bpt)
            print(f"step {step}/{total_steps} | loss={loss.item():.4f} bpb={bpb:.4f} | lr={args.lr*scale:.5f} | {step*stride/dt:.0f} tok/s")

        if step % args.val_every == 0 or step == total_steps:
            model.eval()
            vloss, n = 0.0, 0
            with torch.inference_mode():
                for voff in range(0, len(va_arr) - stride, stride):
                    vc = torch.from_numpy(np.array(va_arr[voff : voff + stride + 1], dtype=np.int64)).to(device)
                    vx = vc[:-1].view(args.batch_size, args.seq_len)
                    vy = vc[1:].view(args.batch_size, args.seq_len)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        vl = F.cross_entropy(model(vx).view(-1, cfg.vocab_size), vy.view(-1))
                    vloss += vl.item()
                    n += 1
            vloss /= max(n, 1)
            vbpb = vloss / (math.log(2.0) * va_bpt)
            print(f"VAL step {step}/{total_steps} | val_loss={vloss:.5f} val_bpb={vbpb:.5f} val_ppl={math.exp(vloss):.3f}")
            model.train()

    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
