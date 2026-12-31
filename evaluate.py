#!/usr/bin/env python3
"""Standalone zero-shot evaluation for Shaw-15M: LAMBADA (OpenAI), BLiMP (67K), WikiText-103 BPB."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import get_dataset_config_names, load_dataset
from safetensors.torch import load_file
from tokenizers import Tokenizer

from model import ShawConfig, ShawLM


@torch.inference_mode()
def score_continuations(model, items, device, max_seq=1024, batch_size=32):
    out = []
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        seqs = [s[-max_seq:] for s, _ in batch]
        ml = max(len(s) for s in seqs)
        inp = torch.zeros((len(batch), ml - 1), dtype=torch.long, device=device)
        tgt = torch.full((len(batch), ml - 1), -100, dtype=torch.long, device=device)
        for b, (s, n_cont) in enumerate(zip(seqs, (c for _, c in batch))):
            inp[b, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
            start = max(0, len(s) - 1 - n_cont)
            tgt[b, start : len(s) - 1] = torch.tensor(s[start + 1 :], dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(inp)
        logp = F.log_softmax(logits.float(), dim=-1)
        preds = logits.argmax(dim=-1)
        for b, (s, n_cont) in enumerate(zip(seqs, (c for _, c in batch))):
            start = max(0, len(s) - 1 - n_cont)
            end = len(s) - 1
            t_slice = tgt[b, start:end]
            nll = -logp[b, start:end].gather(-1, t_slice.unsqueeze(-1)).squeeze(-1).sum().item()
            exact = bool((preds[b, start:end] == t_slice).all().item())
            out.append((nll, exact))
    return out


def eval_lambada(model, tok, device, batch_size=32):
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    items = []
    for row in ds:
        text = row["text"]
        split = text.rfind(" ")
        if split <= 0:
            continue
        pref = tok.encode(text[:split]).ids
        word = tok.encode(text[split:]).ids
        if pref and word:
            items.append((pref + word, len(word)))
    scores = score_continuations(model, items, device, batch_size=batch_size)
    nll = sum(s[0] for s in scores) / len(scores)
    acc = sum(1 for s in scores if s[1]) / len(scores)
    return {"examples": len(scores), "word_nll": nll, "perplexity": math.exp(nll), "accuracy": acc}


def eval_blimp(model, tok, device, batch_size=64):
    configs = get_dataset_config_names("nyu-mll/blimp")
    items = []
    for cfg in configs:
        ds = load_dataset("nyu-mll/blimp", cfg, split="train")
        for row in ds:
            g = tok.encode(row["sentence_good"]).ids
            b = tok.encode(row["sentence_bad"]).ids
            if len(g) >= 2 and len(b) >= 2:
                items.append((g, len(g) - 1))
                items.append((b, len(b) - 1))
    scores = score_continuations(model, items, device, batch_size=batch_size)
    hits = sum(1 for i in range(0, len(scores), 2) if scores[i][0] < scores[i + 1][0])
    n = len(scores) // 2
    return {"examples": n, "accuracy": hits / max(n, 1)}


@torch.inference_mode()
def eval_wt103_bpb(model, tok, device, max_seq=1024, batch_size=8):
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    text = "\n".join(r["text"] for r in ds if r["text"].strip())
    n_bytes = len(text.encode("utf-8"))
    ids = tok.encode(text).ids
    seqs = [ids[i : i + max_seq] for i in range(0, len(ids) - 1, max_seq - 1) if len(ids[i : i + max_seq]) >= 2]
    tot_nll = 0.0
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i : i + batch_size]
        ml = max(len(s) for s in chunk)
        inp = torch.zeros((len(chunk), ml - 1), dtype=torch.long, device=device)
        tgt = torch.full((len(chunk), ml - 1), -100, dtype=torch.long, device=device)
        for b, s in enumerate(chunk):
            inp[b, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
            tgt[b, : len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(inp)
        tot_nll += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum").item()
    return {"bytes": n_bytes, "tokens": len(ids), "bpb": tot_nll / (math.log(2.0) * n_bytes)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("shaw_15m.safetensors"))
    ap.add_argument("--tokenizer", type=Path, default=Path("bpe_4096.json"))
    ap.add_argument("--tasks", nargs="+", default=["lambada", "blimp", "wikitext103"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(args.tokenizer))
    model = ShawLM(ShawConfig()).to(device).eval()
    model.load_state_dict(load_file(str(args.model)))

    results = {}
    if "lambada" in args.tasks:
        results["lambada_openai"] = eval_lambada(model, tok, device)
        print("lambada_openai:", json.dumps(results["lambada_openai"]), flush=True)
    if "blimp" in args.tasks:
        results["blimp"] = eval_blimp(model, tok, device)
        print("blimp:", json.dumps(results["blimp"]), flush=True)
    if "wikitext103" in args.tasks:
        results["wikitext103"] = eval_wt103_bpb(model, tok, device)
        print("wikitext103:", json.dumps(results["wikitext103"]), flush=True)


if __name__ == "__main__":
    main()
