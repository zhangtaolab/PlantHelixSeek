"""Boundary-anchored terminal ORF repair for gene models.

This module is used by ``pred_to_gff3.py --decoding-method viterbi+repair``.
It keeps every predicted internal splice site fixed and only trims/extends the
first and last CDS exons to obtain a valid ORF (ATG, in-frame stop, length %3,
no internal stop).  If no valid repair is found near the predicted boundaries,
the gene is left unchanged.

Coordinates are 0-based half-open.  Minus-strand genes are repaired on the
reverse-complement chromosome.

The module also provides a minimal GFF3/FASTA I/O layer (``GeneRec``,
``parse_gff``, ``write_gff``, ``load_fasta``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from Bio import SeqIO

STOP = {"TAA", "TAG", "TGA"}
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def rc(s: str) -> str:
    return s.translate(COMP)[::-1]


def cds_seq(exons: list[tuple[int, int]], seq: str) -> str:
    return "".join(seq[s:e] for s, e in sorted(exons))


def first_stop(cds: str) -> int | None:
    for q in range(0, len(cds) - 2, 3):
        if cds[q : q + 3] in STOP:
            return q + 3
    return None


def valid_orf(exons: list[tuple[int, int]], seq: str) -> bool:
    if not exons:
        return False
    c = cds_seq(exons, seq)
    if len(c) < 60 or len(c) % 3 != 0:
        return False
    if c[:3] != "ATG" or c[-3:] not in STOP:
        return False
    return all(c[q : q + 3] not in STOP for q in range(0, len(c) - 3, 3))


def _map_cds_to_exon(cds_pos: int, exons: list[tuple[int, int]]) -> tuple[int, int] | None:
    remaining = cds_pos
    for i, (s, e) in enumerate(exons):
        length = e - s
        if remaining <= length:
            return i, remaining
        remaining -= length
    return None


def repair_exons(
    exons: list[tuple[int, int]],
    seq: str,
    w5: int = 300,
    w3: int = 300,
    start_rule: str = "nearest",
) -> list[tuple[int, int]] | None:
    """Repair a plus-orientation CDS chain by moving only terminal boundaries."""
    if not exons:
        return None
    exons = sorted(exons)
    pred5, pred3 = exons[0][0], exons[-1][1]
    if pred3 - pred5 < 60:
        return None

    lo = max(0, pred5 - w5)
    hi = min(exons[0][1] - 3, len(seq) - 3)
    starts = [p for p in range(lo, hi + 1) if seq[p : p + 3] == "ATG"]
    if not starts:
        return None

    candidates: list[tuple[tuple, list[tuple[int, int]]]] = []
    for p in starts:
        test_exons = [(p, exons[0][1])] + exons[1:]
        cds = cds_seq(test_exons, seq)
        stop_end = first_stop(cds)
        if stop_end is None:
            continue
        mapped = _map_cds_to_exon(stop_end, test_exons)
        if mapped is None:
            continue
        idx, off = mapped
        if idx != len(test_exons) - 1:
            continue
        stop_genomic = test_exons[-1][0] + off
        if stop_genomic <= test_exons[-1][0] + 3:
            continue
        if abs(stop_genomic - pred3) > w3:
            continue
        final = [(p, exons[0][1])] + exons[1:-1] + [(exons[-1][0], stop_genomic)]
        if not valid_orf(final, seq):
            continue
        dist = abs(p - pred5) + abs(stop_genomic - pred3)
        kozak = 0
        if p >= 3 and seq[p - 3] in "AG":
            kozak -= 4
        if p + 3 < len(seq) and seq[p + 3] == "G":
            kozak -= 2
        if start_rule == "first":
            key = (p, dist)
        elif start_rule == "longest":
            key = (-len(cds_seq(final, seq)), dist)
        else:
            key = (dist + kozak, abs(p - pred5))
        candidates.append((key, final))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def repair_genes(
    genes,
    seq: str,
    rc_seq: str | None = None,
    w5: int = 300,
    w3: int = 300,
    start_rule: str = "nearest",
    exon_factory: Callable[[int, int, str], object] | None = None,
) -> int:
    """Repair a list of Gene-like objects in place.

    Each gene must expose ``.strand`` and ``.exons`` (objects with ``.start``
    and ``.end``).  Returns the number of repaired genes.
    """
    if rc_seq is None:
        rc_seq = rc(seq)
    if exon_factory is None:
        raise ValueError("exon_factory is required")
    n_repaired = 0
    for g in genes:
        if not g.exons:
            continue
        if g.strand == "-":
            L = len(seq)
            work = sorted((L - e.end, L - e.start) for e in g.exons)
            wseq = rc_seq
        else:
            work = sorted((e.start, e.end) for e in g.exons)
            wseq = seq
        if valid_orf(work, wseq):
            continue
        fixed = repair_exons(work, wseq, w5, w3, start_rule)
        if fixed is None:
            continue
        n_repaired += 1
        if g.strand == "-":
            g.exons = [exon_factory(L - b, L - a, "-") for a, b in fixed]
        else:
            g.exons = [exon_factory(a, b, "+") for a, b in fixed]
    return n_repaired


# ---------------------------------------------------------------------------
# Minimal GFF3 / FASTA I/O
# ---------------------------------------------------------------------------


@dataclass
class GeneRec:
    chrom: str
    strand: str
    gene_id: str
    mrna_id: str
    exons: list[tuple[int, int]]  # 0-based half-open, ascending


def load_fasta(path: Path) -> dict[str, str]:
    return {record.id: str(record.seq).upper() for record in SeqIO.parse(path, "fasta")}


def parse_gff(path: Path) -> list[GeneRec]:
    """Parse gene/mRNA/CDS records into one GeneRec per gene (mRNA CDS combined)."""
    genes: list[GeneRec] = []
    current: GeneRec | None = None
    mrna_to_gene: dict[str, GeneRec] = {}
    with open(path) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            chrom, ftype, start, end, strand, attributes = (
                fields[0], fields[2], int(fields[3]), int(fields[4]), fields[6], fields[8]
            )
            attrs = dict(item.split("=", 1) for item in attributes.split(";") if "=" in item)
            if ftype == "gene":
                current = GeneRec(
                    chrom=chrom,
                    strand=strand,
                    gene_id=attrs.get("ID", ""),
                    mrna_id="",
                    exons=[],
                )
                genes.append(current)
            elif ftype in ("mRNA", "transcript"):
                if current is None:
                    continue
                current.mrna_id = attrs.get("ID", "")
                mrna_to_gene[current.mrna_id] = current
            elif ftype == "CDS":
                parent = attrs.get("Parent", "")
                gene = mrna_to_gene.get(parent) or current
                if gene is not None:
                    gene.exons.append((start - 1, end))
    for gene in genes:
        gene.exons.sort()
        if not gene.mrna_id:
            gene.mrna_id = f"{gene.gene_id}.t1" if gene.gene_id else "transcript_1"
    return genes


def cds_phases(exons: list[tuple[int, int]], strand: str) -> dict[int, int]:
    """Return GFF3 CDS phase keyed by exon start (0-based half-open)."""
    phases: dict[int, int] = {}
    exons = sorted(exons)
    cumulative = 0
    ordered = reversed(exons) if strand == "-" else exons
    for start, end in ordered:
        # Number of bases to skip at the start of this CDS to reach a codon.
        phases[start] = (3 - cumulative % 3) % 3
        cumulative += end - start
    return phases


def write_gff(genes: list[GeneRec], path: Path, source: str = "PlantHelixSeek-anno") -> None:
    """Write gene/mRNA/CDS records with ID/Parent hierarchy and CDS phase."""
    with open(path, "w") as out:
        out.write("##gff-version 3\n")
        for gene in genes:
            if not gene.exons:
                continue
            start = min(a for a, _ in gene.exons) + 1
            end = max(b for _, b in gene.exons)
            out.write(
                f"{gene.chrom}\t{source}\tgene\t{start}\t{end}\t.\t{gene.strand}\t.\tID={gene.gene_id}\n"
            )
            out.write(
                f"{gene.chrom}\t{source}\tmRNA\t{start}\t{end}\t.\t{gene.strand}\t.\t"
                f"ID={gene.mrna_id};Parent={gene.gene_id}\n"
            )
            exons = sorted(gene.exons)
            phases = cds_phases(exons, gene.strand)
            for idx, (a, b) in enumerate(exons, 1):
                out.write(
                    f"{gene.chrom}\t{source}\tCDS\t{a+1}\t{b}\t.\t{gene.strand}\t{phases[a]}\t"
                    f"ID={gene.mrna_id}.CDS.{idx};Parent={gene.mrna_id}\n"
                )
