"""Output complete coding genes in ascending genomic coordinates."""

from dataclasses import dataclass

import numpy as np

STOP_CODONS = {"TAA", "TAG", "TGA"}
JUNCTIONS = {"GTAG", "GCAG", "ATAC", "ATAG"}


@dataclass(frozen=True)
class Gene:
    strand: str
    cds: tuple
    coding: float
    phase: float
    votes: int
    quality: float
    utr: tuple = ()

    @property
    def start(self):
        return self.cds[0][0]

    @property
    def end(self):
        return self.cds[-1][1]

    @property
    def coding_length(self):
        return sum(b - a for a, b in self.cds)

    @property
    def midpoint(self):
        return (self.start + self.end - 1) // 2


_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def rc(seq):
    return seq.translate(_COMPLEMENT)[::-1]


def check_chain(seq, exons, strand="+"):
    """Validate CDS bounds, splice pairs and translation including split codons."""
    if not exons or strand not in ("+", "-"):
        return "missing CDS or strand"
    if any(a < 0 or b > len(seq) or b <= a for a, b in exons):
        return "invalid interval"
    for (_, b), (a, _) in zip(exons, exons[1:]):
        if a - b < 4:
            return "overlap or short intron"
        motif = seq[b : b + 2] + seq[a - 2 : a]
        if (motif if strand == "+" else rc(motif)) not in JUNCTIONS:
            return "unexpected splice pair"
    coding = "".join(seq[a:b] for a, b in exons)
    if strand == "-":
        coding = rc(coding)
    if len(coding) % 3:
        return "incomplete last codon"
    if set(coding) - set("ACGT"):
        return "ambiguous CDS"
    if coding[:3] != "ATG":
        return "missing start"
    if coding[-3:] not in STOP_CODONS:
        return "missing stop"
    if any(coding[i : i + 3] in STOP_CODONS for i in range(3, len(coding) - 3, 3)):
        return "internal stop"
    return None


def utr_length(prob, seq):
    """Optional contiguous terminal extension only, with no inferred UTR introns."""
    if len(prob) == 0:
        return 0
    end = seq.find("N")
    if end >= 0:
        prob = prob[:end]
    if len(prob) == 0:
        return 0
    p = prob.sum(axis=1)
    if p[:10].mean() < 0.45:
        return 0
    odds = np.log((p + 0.01) / (np.maximum(1.0 - p, 0.0) + 0.01))
    evidence = np.cumsum(odds) + np.log(0.05 + prob[:, 2])
    n = int(evidence.argmax()) + 1
    return n if n >= 5 and evidence[n - 1] > 5 and p[:n].mean() >= 0.6 else 0


def utr_extensions(seq, p, cds):
    a, b = cds[0][0], cds[-1][1]
    left = max(0, a - 1500)
    right = min(len(seq), b + 1500)
    five = utr_length(p[left:a, 9:13][::-1, [2, 1, 0, 3]], seq[left:a][::-1])
    three = utr_length(p[b:right, 13:17], seq[b:right])
    return tuple(
        f
        for f in [("five_prime_UTR", a - five, a), ("three_prime_UTR", b, b + three)]
        if f[1] < f[2]
    )


def phases(exons, strand):
    used = 0
    vals = {}
    for a, b in exons[:: 1 if strand == "+" else -1]:
        vals[a] = (-used) % 3
        used += b - a
    return vals


def write_contig(f, name, length, genes, counter):
    f.write(f"##sequence-region {name} 1 {length}\n")
    source = "PlantHelixSeek-Anno"

    def line(feature, a, b, attrs, phase="."):
        if not 0 <= a < b <= length:
            raise ValueError((name, a, b, length))
        f.write(f"{name}\t{source}\t{feature}\t{a + 1}\t{b}\t.\t{strand}\t{phase}\t{attrs}\n")

    limits = {}
    for strand in ("+", "-"):
        on = [g for g in genes if g.strand == strand]
        for i, g in enumerate(on):
            lower = (on[i - 1].end + g.start) // 2 if i > 0 else 0
            upper = (on[i + 1].start + g.end) // 2 if i + 1 < len(on) else length
            limits[strand, g.start] = (lower, upper)
    for g in genes:
        strand = g.strand
        low, high = limits[strand, g.start]
        left, right = g.start, g.end
        utr = []
        for kind, x, y in g.utr:
            a, b = max(low, x), min(high, y)
            if a < b:
                left = min(left, a)
                right = max(right, b)
                utr.append((kind, a, b))
        counter += 1
        gid = f"PHS_G{counter:08d}"
        tid = gid + ".t1"
        line("gene", left, right, f"ID={gid}")
        line(
            "mRNA",
            left,
            right,
            f"ID={tid};Parent={gid};cds_mean={g.coding:.5f};phase_mean={g.phase:.5f};"
            f"path_support={g.votes};evidence_score={g.quality:.4f}",
        )
        rows = []
        phases_by_start = phases(g.cds, strand)
        for j, (a, b) in enumerate(g.cds):
            i = j + 1 if strand == "+" else len(g.cds) - j
            rows.append(
                (
                    "exon",
                    a if j else left,
                    b if j + 1 < len(g.cds) else right,
                    f"ID={tid}.exon{i};Parent={tid}",
                    ".",
                )
            )
            rows.append(("CDS", a, b, f"ID={tid}.cds;Parent={tid}", phases_by_start[a]))
        for kind, a, b in utr:
            rows.append((kind, a, b, f"Parent={tid}", "."))
        for row in sorted(rows, key=lambda r: (r[1], r[0] != "exon")):
            line(*row)
    return counter
