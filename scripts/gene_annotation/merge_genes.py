#!/usr/bin/env python3
"""Merge HMM gene models with structurally valid BILUO-only genes.

The HMM decoder yields structurally valid models but predicts slightly fewer
genes than the BILUO interval decoder. This script keeps every HMM gene and
adds only those BILUO genes that

  * do not overlap any HMM gene on the same contig, and
  * pass the same structural validation as HMM output (ATG start, terminal
    stop, in-frame CDS, no internal stop, canonical GT/GC/AT-AG splice sites).

Added genes keep their BILUO coordinates and UTR features; their IDs are
prefixed with the contig name so they stay unique in the merged file.
"""
from __future__ import annotations

import argparse
import bisect
import gzip
from pathlib import Path

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
STOPS = ("TAA", "TAG", "TGA")
DONORS = ("GT", "GC", "AT")


def read_fasta(path: Path) -> dict[str, str]:
    opener = gzip.open if str(path).endswith(".gz") else open
    seqs: dict[str, str] = {}
    name, chunks = None, []
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks).upper()
                name, chunks = line[1:].split()[0], []
                continue
            chunks.append(line.strip())
    if name is not None:
        seqs[name] = "".join(chunks).upper()
    return seqs


def parse_gff(path: Path) -> tuple[list[str], list[dict]]:
    headers: list[str] = []
    genes: list[dict] = []
    cur = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                headers.append(line.rstrip("\n"))
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            if f[2] == "gene":
                cur = {"contig": f[0], "strand": f[6], "lines": [f], "cds": []}
                genes.append(cur)
            elif cur is not None:
                cur["lines"].append(f)
                if f[2] == "CDS":
                    cur["cds"].append(len(cur["lines"]) - 1)
    return headers, genes


def cds_seq(seq: str, cds: list[tuple[int, int]], strand: str) -> str:
    s = "".join(seq[a - 1:b] for a, b in cds)
    return s.translate(COMP)[::-1] if strand == "-" else s


def splice_ok(seq: str, cds: list[tuple[int, int]], strand: str) -> bool:
    for (_, b1), (a2, _) in zip(cds, cds[1:]):
        if a2 <= b1 + 1:
            return False
        if strand == "+":
            donor = seq[b1:b1 + 2]
            acceptor = seq[a2 - 3:a2 - 1]
        else:
            donor = seq[a2 - 3:a2 - 1].translate(COMP)[::-1]
            acceptor = seq[b1:b1 + 2].translate(COMP)[::-1]
        if donor not in DONORS or acceptor != "AG":
            return False
    return True


def is_valid(seq: str, cds: list[tuple[int, int]], strand: str) -> bool:
    if not cds or any(b < a for a, b in cds):
        return False
    if not splice_ok(seq, cds, strand):
        return False
    s = cds_seq(seq, cds, strand)
    if len(s) % 3 or s[:3] != "ATG" or s[-3:] not in STOPS:
        return False
    return not any(s[i:i + 3] in STOPS for i in range(0, len(s) - 3, 3))


def gene_span(gene: dict) -> tuple[int, int]:
    starts = [int(gene["lines"][i][3]) for i in gene["cds"]]
    ends = [int(gene["lines"][i][4]) for i in gene["cds"]]
    return min(starts), max(ends)


def cds_sorted(gene: dict) -> list[tuple[int, int]]:
    return sorted((int(gene["lines"][i][3]), int(gene["lines"][i][4]))
                  for i in gene["cds"])


def prefix_attrs(field: str, contig: str) -> str:
    out = []
    for part in field.split(";"):
        if "=" in part:
            key, val = part.split("=", 1)
            if key in ("ID", "Parent"):
                val = f"{contig}_{val}"
            out.append(f"{key}={val}")
        else:
            out.append(part)
    return ";".join(out)


def build_index(spans: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    spans = sorted(spans)
    starts = [a for a, _ in spans]
    prefix_max_end: list[int] = []
    cur = 0
    for _, b in spans:
        cur = max(cur, b)
        prefix_max_end.append(cur)
    return starts, prefix_max_end


def overlaps_any(index: tuple[list[int], list[int]], lo: int, hi: int) -> bool:
    starts, prefix_max_end = index
    i = bisect.bisect_right(starts, hi) - 1
    return i >= 0 and prefix_max_end[i] >= lo


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Add structurally valid BILUO-only genes to an HMM annotation.")
    ap.add_argument("--hmm-gff", type=Path, required=True)
    ap.add_argument("--biluo-gff", type=Path, required=True)
    ap.add_argument("--genome-fasta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    seqs = read_fasta(args.genome_fasta)
    headers, hmm_genes = parse_gff(args.hmm_gff)
    _, biluo_genes = parse_gff(args.biluo_gff)

    contig_order: list[str] = []
    hmm_spans: dict[str, list[tuple[int, int]]] = {}
    for g in hmm_genes:
        c = g["contig"]
        if c not in hmm_spans:
            hmm_spans[c] = []
            contig_order.append(c)
        if g["cds"]:
            hmm_spans[c].append(gene_span(g))
    hmm_index = {c: build_index(sp) for c, sp in hmm_spans.items()}

    n_total = n_overlap = n_invalid = n_added = 0
    added: list[tuple[str, int, list[list[str]]]] = []
    for g in biluo_genes:
        if not g["cds"]:
            continue
        n_total += 1
        contig = g["contig"]
        seq = seqs.get(contig)
        if seq is None:
            continue
        lo, hi = gene_span(g)
        if overlaps_any(hmm_index.get(contig, ([], [])), lo, hi):
            n_overlap += 1
            continue
        cds = cds_sorted(g)
        if not is_valid(seq, cds, g["strand"]):
            n_invalid += 1
            continue
        lines = [list(l) for l in g["lines"]]
        for l in lines:
            l[8] = prefix_attrs(l[8], contig)
        added.append((contig, lo, lines))
        n_added += 1

    order = {c: i for i, c in enumerate(contig_order)}
    records: list[tuple[int, int, list[list[str]]]] = []
    for g in hmm_genes:
        lo = gene_span(g)[0] if g["cds"] else 0
        records.append((order.get(g["contig"], len(order)), lo, g["lines"]))
    for contig, lo, lines in added:
        records.append((order.get(contig, len(order)), lo, lines))
    records.sort(key=lambda r: (r[0], r[1]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as dst:
        for h in headers:
            dst.write(h + "\n")
        for _, _, lines in records:
            for l in lines:
                dst.write("\t".join(l) + "\n")

    print(f"hmm_genes={len(hmm_genes)} biluo_genes={n_total} "
          f"skipped_overlap={n_overlap} skipped_invalid={n_invalid} "
          f"added={n_added} total_out={len(hmm_genes) + n_added}", flush=True)


if __name__ == "__main__":
    main()
