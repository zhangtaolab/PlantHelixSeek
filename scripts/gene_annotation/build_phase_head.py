#!/usr/bin/env python3
"""Train the 4-class reading-frame head used by the splice graph decoder.

The encoder is frozen: per-base frame labels (0 = non-CDS, 1/2/3 = codon
position) are derived from a reference annotation, hidden states are cached at a
subsample of positions, and a linear 512->4 head is fitted. This is a one-off,
species-agnostic step (an Arabidopsis-trained head works across plants) and it
cannot disturb the BILUO classifier.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _model_io import DEFAULT_MODEL_DIR, build_inference_model, load_tokenizer  # noqa: E402

WINDOW = 8192
DEFAULT_OUT = DEFAULT_MODEL_DIR / "phase_head.safetensors"


def open_maybe_gz(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path, "rt")


def read_fasta(path: Path) -> dict[str, str]:
    out, name, chunks = {}, None, []
    with open_maybe_gz(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    out[name] = "".join(chunks).upper()
                name, chunks = line[1:].split()[0], []
                continue
            chunks.append(line.strip())
    if name is not None:
        out[name] = "".join(chunks).upper()
    return out


def parse_attrs(field: str) -> dict:
    return dict(kv.split("=", 1) for kv in field.split(";") if "=" in kv)


def build_phase_labels(gff: Path, seqs: dict[str, str]) -> dict[str, np.ndarray]:
    phase = {c: np.zeros(len(s), dtype=np.uint8) for c, s in seqs.items()}
    tx_cds: dict[str, list] = {}
    tx_gene: dict[str, str] = {}
    gene_contig: dict[str, str] = {}
    with open_maybe_gz(gff) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[0] not in phase:
                continue
            try:
                s, e = int(f[3]), int(f[4])
            except ValueError:
                continue
            a = parse_attrs(f[8])
            if f[2] == "gene":
                gene_contig[a.get("ID", "")] = f[0]
            elif f[2] in ("mRNA", "transcript"):
                tx_gene[a.get("ID", "")] = a.get("Parent", "")
                tx_cds.setdefault(a.get("ID", ""), [])
            elif f[2] == "CDS":
                par = a.get("Parent", "")
                if par:
                    tx_cds.setdefault(par, []).append((s, e, f[6]))
    by_gene: dict[str, list] = {}
    for tx, cds in tx_cds.items():
        if cds:
            by_gene.setdefault(tx_gene.get(tx, tx), []).append(cds)

    for gid, cands in by_gene.items():
        cds = max(cands, key=lambda c: sum(e - s + 1 for s, e, _ in c))
        contig = gene_contig.get(gid)
        if contig is None or contig not in phase:
            continue
        arr = phase[contig]
        segs = sorted(cds, key=lambda x: x[0], reverse=(cds[0][2] == "-"))
        c = 0
        for s, e, _ in segs:
            s0, e0 = max(s - 1, 0), min(e, len(arr))
            if e0 <= s0:
                continue
            idx = (np.arange(s0, e0) if cds[0][2] == "+"
                   else np.arange(e0 - 1, s0 - 1, -1))
            arr[idx] = ((np.arange(len(idx)) + c) % 3 + 1).astype(np.uint8)
            c += len(idx)
    return phase


def cache_features(args) -> tuple[np.ndarray, np.ndarray]:
    seqs = read_fasta(Path(args.genome))
    phase = build_phase_labels(Path(args.gff), seqs)
    starts = []
    for contig, s in seqs.items():
        ph = phase[contig]
        for st in range(0, max(len(s) - WINDOW, 0) + 1, args.stride):
            seg = ph[st:st + WINDOW]
            if len(seg) == WINDOW and (seg > 0).mean() >= args.min_cds_frac:
                starts.append((contig, st))
    rng = np.random.default_rng(args.seed)
    if len(starts) > args.max_windows:
        sel = rng.choice(len(starts), args.max_windows, replace=False)
        starts = [starts[i] for i in sorted(sel)]
    print(f"phase windows: {len(starts)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(args.model_path)
    model, _ = build_inference_model(args.model_path, None, torch.bfloat16, device)
    model = model.base

    H_all, Y_all = [], []
    n_cds = args.per_window * 3 // 4
    for bi in range(0, len(starts), args.batch_size):
        chunk = starts[bi:bi + args.batch_size]
        seqs_b = [seqs[c][s:s + WINDOW] for c, s in chunk]
        enc = tok(seqs_b, return_tensors="pt", truncation=True,
                  padding="max_length", max_length=WINDOW + 2)
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                             enabled=device.type == "cuda"):
            hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        hidden = hidden[:, 1:WINDOW + 1, :].float().cpu().numpy()
        for j, (c, s) in enumerate(chunk):
            lab = phase[c][s:s + WINDOW]
            pos, neg = np.where(lab > 0)[0], np.where(lab == 0)[0]
            k1 = min(n_cds, len(pos))
            k2 = min(args.per_window - k1, len(neg))
            take = np.concatenate([
                rng.choice(pos, k1, replace=False) if k1 else np.array([], int),
                rng.choice(neg, k2, replace=False) if k2 else np.array([], int)])
            if len(take) == 0:
                continue
            H_all.append(hidden[j, take].astype(np.float16))
            Y_all.append(lab[take].astype(np.int8))
        if (bi // args.batch_size) % 50 == 0:
            print(f"  {bi + len(chunk)}/{len(starts)} windows", flush=True)
    return np.concatenate(H_all), np.concatenate(Y_all)


def train_head(hidden: np.ndarray, phase: np.ndarray, args) -> tuple[nn.Linear, float]:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(phase))
    n_val = int(len(phase) * args.val_frac)
    vi, ti = idx[:n_val], idx[n_val:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr = torch.from_numpy(hidden[ti].astype(np.float32))
    Ytr = torch.from_numpy(phase[ti].astype(np.int64))
    Xva = torch.from_numpy(hidden[vi].astype(np.float32)).to(device)
    Yva = torch.from_numpy(phase[vi].astype(np.int64)).to(device)
    counts = np.bincount(phase[ti].astype(np.int64), minlength=4).astype(np.float64)
    weight = torch.tensor(counts.sum() / (4 * np.maximum(counts, 1)),
                          dtype=torch.float32, device=device)
    head = nn.Linear(hidden.shape[1], 4).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = nn.CrossEntropyLoss(weight=weight)
    best, best_state = -1.0, None
    for ep in range(args.epochs):
        head.train()
        perm = torch.randperm(len(Xtr))
        for b in range(0, len(perm), args.head_batch_size):
            sl = perm[b:b + args.head_batch_size]
            opt.zero_grad()
            loss = lossf(head(Xtr[sl].to(device, non_blocking=True)),
                         Ytr[sl].to(device, non_blocking=True))
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            acc = (head(Xva).argmax(1) == Yva).float().mean().item()
        if acc > best:
            best = acc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            print(f"  epoch {ep + 1:3d} val_acc={acc:.4f}", flush=True)
    head.load_state_dict(best_state)
    return head, best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--gff", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--max-windows", type=int, default=1200)
    ap.add_argument("--per-window", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=8, help="encoder inference batch")
    ap.add_argument("--head-batch-size", type=int, default=8192, help="linear head training batch")
    ap.add_argument("--min-cds-frac", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    hidden, phase = cache_features(args)
    print(f"cached {len(phase):,} samples, hidden={hidden.shape}", flush=True)
    head, best = train_head(hidden, phase, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({"weight": head.weight.detach().cpu().contiguous(),
               "bias": head.bias.detach().cpu().contiguous()}, str(args.out))
    with open(args.out.with_suffix(".json"), "w") as fh:
        json.dump({"val_acc": best, "hidden_dim": int(hidden.shape[1]),
                   "n_samples": int(len(phase))}, fh, indent=2)
    print(f"saved {args.out}  best val_acc={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
