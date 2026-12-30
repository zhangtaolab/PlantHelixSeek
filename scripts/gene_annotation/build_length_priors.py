#!/usr/bin/env python3
"""Build empirical plant exon/intron length priors for the splice graph decoder.

Counts exon and intron lengths from reference GFF3 files (longest transcript per
gene) and stores peak-normalised log-densities indexed by length, floored at
log(1e-6). The splice graph decoder reads the resulting arrays.
"""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np

MAX_LEN = 10001
FLOOR = float(np.log(1e-6))

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "models" / "PlantHelixSeek-Anno" / "plant_length_priors.npz"


def open_maybe_gz(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path, "rt")


def parse_attrs(field: str) -> dict:
    return dict(kv.split("=", 1) for kv in field.split(";") if "=" in kv)


def collect(gff: Path):
    tx_cds: dict[str, list] = {}
    tx_gene: dict[str, str] = {}
    with open_maybe_gz(gff) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            if f[2] in ("mRNA", "transcript"):
                a = parse_attrs(f[8])
                tx_gene[a.get("ID", "")] = a.get("Parent", "")
                tx_cds.setdefault(a.get("ID", ""), [])
            elif f[2] == "CDS":
                a = parse_attrs(f[8])
                par = a.get("Parent", "")
                if par:
                    try:
                        tx_cds.setdefault(par, []).append((int(f[3]), int(f[4]), f[6]))
                    except ValueError:
                        pass
    by_gene: dict[str, list] = {}
    for tx, cds in tx_cds.items():
        if cds:
            by_gene.setdefault(tx_gene.get(tx, tx), []).append(cds)

    intron_lens, exon_lens = [], []
    for cands in by_gene.values():
        cds = max(cands, key=lambda c: sum(e - s + 1 for s, e, _ in c))
        strand = cds[0][2]
        segs = sorted(cds, key=lambda x: x[0], reverse=(strand == "-"))
        for s, e, _ in segs:
            n = e - s + 1
            if 0 < n < MAX_LEN:
                exon_lens.append(n)
        for i in range(len(segs) - 1):
            a, b = segs[i], segs[i + 1]
            gap = (b[0] - a[1] - 1) if strand == "+" else (a[0] - b[1] - 1)
            if 0 < gap < MAX_LEN:
                intron_lens.append(gap)
    return np.array(intron_lens), np.array(exon_lens)


def log_density(lens: np.ndarray) -> np.ndarray:
    counts = np.bincount(lens, minlength=MAX_LEN).astype(np.float64)
    dens = counts / counts.sum()
    with np.errstate(divide="ignore"):
        ld = np.log(dens)
    ld[~np.isfinite(ld)] = FLOOR
    ld = np.maximum(ld, FLOOR)
    return ld - ld.max()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gff", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    introns, exons = [], []
    for g in args.gff:
        i, e = collect(Path(g))
        introns.append(i)
        exons.append(e)
        print(f"{Path(g).name[:54]:56s} introns={len(i):>8,d} exons={len(e):>8,d}")
    introns = np.concatenate(introns)
    exons = np.concatenate(exons)
    li, le = log_density(introns), log_density(exons)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, intron=li, exon=le)
    print(f"total introns={len(introns):,} exons={len(exons):,}")
    print(f"intron median={np.median(introns):.0f}  exon median={np.median(exons):.0f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
