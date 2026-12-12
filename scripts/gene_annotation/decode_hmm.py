#!/usr/bin/env python3
"""Decode cached probabilities into GFF3 with the phase-aware 15-state HMM.

It enforces ATG start, GT/GC/AT donor + AG acceptor, in-frame stop codon and
reading-frame continuity across introns, producing structurally valid gene
models.

Reverse-strand probabilities are stored in genomic coordinates; mirroring them
into reverse-complement space puts minus-strand genes on the + strand, which is
what the HMM expects. Labels need no B/L swap because the mirrored arrays are
already transcript-oriented.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hmm_decoder as H  # noqa: E402
from _model_io import DEFAULT_MODEL_DIR  # noqa: E402

BND_COLS = np.array([1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16], dtype=np.int64)
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

_WORKER_GENOME: dict[str, str] = {}


def read_fasta(path: Path) -> dict[str, str]:
    out, name, chunks = {}, None, []
    with open(path) as fh:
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


def _init_worker(fasta_path: str) -> None:
    global _WORKER_GENOME
    _WORKER_GENOME = read_fasta(Path(fasta_path))


def _to_gff_coord(s: int, e: int, length: int, rc: bool) -> tuple[int, int]:
    return (length - e, length - s) if rc else (s + 1, e + 1)


def _filter_genes(genes, cds_prob, min_cds_len, min_gene_span, se_min_cds, se_min_prob):
    kept = []
    for g in genes:
        if not g["cds"]:
            continue
        cds_len = sum(e - b + 1 for b, e in g["cds"])
        if cds_len < min_cds_len:
            continue
        if g["end"] - g["start"] + 1 < min_gene_span:
            continue
        if len(g["cds"]) == 1 and (se_min_cds or se_min_prob):
            b, e = g["cds"][0]
            if cds_len < se_min_cds:
                continue
            if float(cds_prob[b:e + 1].mean()) < se_min_prob:
                continue
        kept.append(g)
    return kept


def _decode_strand(seq, probs17, phase, strand, opts):
    length = len(seq)
    bnd = probs17.astype(np.float32)[:, BND_COLS].sum(1)
    s = seq if strand == "+" else seq.translate(COMP)[::-1]
    if strand == "-":
        probs17 = probs17[::-1]
        phase = phase[::-1]
        bnd = bnd[::-1]

    path, _ = H.viterbi_decode(
        s, probs17.astype(np.float32), phase.astype(np.float32), bnd.astype(np.float32),
        opts["len_prior"], ig_boost=opts["ig_boost"], trans_log=opts["trans_log"],
        bnd_bonus=opts["bnd_bonus"], int_mix=opts["int_mix"])
    genes = H.parse_genes(path)
    if opts["rescue"]:
        genes = H.rescue_split_genes(
            s, genes, probs17.astype(np.float32), phase.astype(np.float32),
            bnd.astype(np.float32), opts["len_prior"], ig_boost=opts["ig_boost"],
            trans_log=opts["trans_log"], bnd_bonus=opts["bnd_bonus"],
            int_mix=opts["int_mix"])
    cds_prob = probs17.astype(np.float32)[:, 1:5].sum(1)
    genes = _filter_genes(genes, cds_prob, opts["min_cds_len"], opts["min_gene_span"],
                          opts["se_min_cds"], opts["se_min_prob"])

    rc = strand == "-"
    out = []
    for g in genes:
        if not g["cds"]:
            continue
        feats = [("CDS", a, b) for a, b in g["cds"]]
        if g["u5"]:
            feats.append(("five_prime_UTR", *g["u5"]))
        if g["u3"]:
            feats.append(("three_prime_UTR", *g["u3"]))
        conv = [(t, *_to_gff_coord(a, b, length, rc)) for t, a, b in feats]
        cds_rc = sorted(g["cds"], key=lambda x: x[0])
        phases, cum = [], 0
        for a, b in cds_rc:
            phases.append((3 - cum % 3) % 3)
            cum += b - a + 1
        phase_by_start = {}
        for (a, b), pv in zip(cds_rc, phases):
            phase_by_start[_to_gff_coord(a, b, length, rc)[0]] = pv
        out.append((strand, conv, phase_by_start))
    return out


def _decode_contig(name: str, probs_dir: str, opts: dict) -> tuple[str, int, int, list[str]]:
    seq = _WORKER_GENOME[name]
    z = np.load(Path(probs_dir) / f"{name}.npz")
    lines = []
    n_genes = 0
    for strand, pr_key, ph_key in (("+", "probs17_fwd", "phase_fwd"),
                                   ("-", "probs17_rev", "phase_rev")):
        decoded = _decode_strand(seq, z[pr_key], z[ph_key], strand, opts)
        for strand_s, conv, phase_by_start in decoded:
            n_genes += 1
            gid = f"{opts['source']}_{name}_g{n_genes}"
            mid = f"{gid}.t1"
            gs = min(c[1] for c in conv) - opts["pad"]
            ge = max(c[2] for c in conv) + opts["pad"]
            gs, ge = max(gs, 1), min(ge, len(seq))
            lines.append("\t".join([name, opts["source"], "gene", str(gs), str(ge),
                                    ".", strand_s, ".", f"ID={gid}"]))
            lines.append("\t".join([name, opts["source"], "mRNA", str(gs), str(ge),
                                    ".", strand_s, ".", f"ID={mid};Parent={gid}"]))
            for t, a, b in sorted(conv, key=lambda c: c[1]):
                if t == "CDS":
                    ph = phase_by_start.get(a, 0)
                    lines.append("\t".join([name, opts["source"], "CDS", str(a), str(b),
                                            ".", strand_s, str(ph),
                                            f"ID={mid}.cds;Parent={mid}"]))
                elif t in ("five_prime_UTR", "three_prime_UTR"):
                    lines.append("\t".join([name, opts["source"], t, str(a), str(b),
                                            ".", strand_s, ".",
                                            f"ID={mid}.{t};Parent={mid}"]))
    return name, n_genes, len(seq), lines


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HMM decoder (default scheme).")
    ap.add_argument("--probs-dir", type=Path, required=True)
    ap.add_argument("--genome-fasta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--length-priors", type=Path, default=None,
                    help="defaults to <model-path>/plant_length_priors.npz")
    ap.add_argument("--min-cds-len", type=int, default=300)
    ap.add_argument("--min-gene-span", type=int, default=0)
    ap.add_argument("--se-min-cds", type=int, default=200)
    ap.add_argument("--se-min-prob", type=float, default=0.7)
    ap.add_argument("--ig-boost", type=float, default=1.0)
    ap.add_argument("--bnd-bonus", type=float, default=2.0)
    ap.add_argument("--trans-log", type=float, default=H.TRANS_LOG)
    ap.add_argument("--int-mix", type=float, default=H.INT_MIX)
    ap.add_argument("--no-rescue", action="store_true")
    ap.add_argument("--pad", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source", default="PlantHelixSeek-Anno")
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_DIR)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    priors = args.length_priors
    if priors is None:
        candidate = args.model_path / "plant_length_priors.npz"
        priors = candidate if candidate.exists() else None
        if priors is None:
            raise SystemExit(f"length priors not found at {candidate}; "
                             "run build_length_priors.py or pass --length-priors")
    z = np.load(priors)
    opts = {
        "len_prior": (z["intron"], z["exon"]),
        "ig_boost": args.ig_boost, "trans_log": args.trans_log,
        "bnd_bonus": args.bnd_bonus, "int_mix": args.int_mix,
        "rescue": not args.no_rescue, "min_cds_len": args.min_cds_len,
        "min_gene_span": args.min_gene_span, "se_min_cds": args.se_min_cds,
        "se_min_prob": args.se_min_prob, "pad": args.pad, "source": args.source,
    }

    names = [p.stem for p in sorted(args.probs_dir.glob("*.npz"))]
    if not names:
        raise SystemExit(f"no npz files in {args.probs_dir}")
    print(f"decoding {len(names)} contig(s) with {args.workers} worker(s)", flush=True)

    t0 = time.time()
    results = {}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(str(args.genome_fasta),)) as pool:
            futures = [pool.submit(_decode_contig, n, str(args.probs_dir), opts)
                       for n in names]
            for fut in futures:
                name, n_genes, seq_len, lines = fut.result()
                results[name] = (n_genes, seq_len, lines)
                print(f"  [{name}] {n_genes} genes", flush=True)
    else:
        _init_worker(str(args.genome_fasta))
        for n in names:
            name, n_genes, seq_len, lines = _decode_contig(n, str(args.probs_dir), opts)
            results[name] = (n_genes, seq_len, lines)
            print(f"  [{name}] {n_genes} genes", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(args.out, "w") as fh:
        fh.write("##gff-version 3\n")
        for name in names:
            n_genes, seq_len, lines = results[name]
            total += n_genes
            fh.write(f"##sequence-region {name} 1 {seq_len}\n")
            for line in lines:
                fh.write(line + "\n")
    print(f"wrote {args.out}  genes={total}  {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
