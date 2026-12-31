"""Pool, filter and schedule complete CDS chains from the five graph passes."""

from bisect import bisect_right
from functools import partial
from math import log, sqrt

import numpy as np
from numba import njit

from .gff import Gene, check_chain, rc, utr_extensions
from .graph import PROFILES, events, paths


@njit(cache=True)
def _word_counts(s, k):
    n = len(s)
    size = 1
    while size < n * 1.6:
        size *= 2
    keys = np.full(size, -1, np.int64)
    count = np.zeros(size, np.uint8)
    index = np.full(n, -1, np.int32)
    out = np.zeros(n, np.uint8)
    length = forward = reverse = 0
    mask = (1 << (2 * k)) - 1
    for i in range(n):
        b = s[i]
        if b == 65:
            x = 0
        elif b == 67:
            x = 1
        elif b == 71:
            x = 2
        elif b == 84:
            x = 3
        else:
            length = forward = reverse = 0
            continue
        forward = ((forward << 2) | x) & mask
        reverse = (reverse >> 2) | ((x ^ 3) << (2 * k - 2))
        length += 1
        if length < k:
            continue
        key = min(forward, reverse)
        slot = ((key ^ (key >> 21) ^ (key >> 12)) * 2654435761) & (size - 1)
        while keys[slot] != -1 and keys[slot] != key:
            slot = (slot + 1) & (size - 1)
        keys[slot] = key
        if count[slot] < 255:
            count[slot] += 1
        index[i - k // 2] = slot
    for i in range(n):
        if index[i] >= 0:
            out[i] = count[index[i]]
    return out


def frequencies(bases, k=17):
    """Centred counts; ambiguous words and uncovered ends get zero."""
    if k < 3 or k > 31 or k % 2 == 0:
        raise ValueError("k must be odd and in [3,31]")
    return _word_counts(np.frombuffer(bases.encode("ascii"), np.uint8), k)


def logit(p):
    p = min(0.9999, max(0.0001, p))
    return log(p / (1.0 - p))


def schedule(intervals):
    """Maximum total weight over disjoint half-open intervals, return indices."""
    order = sorted(range(len(intervals)), key=lambda i: (intervals[i][1], intervals[i][0], i))
    values = [0.0]
    ends = []
    back = []
    for i in order:
        a, b, w = intervals[i]
        j = bisect_right(ends, a)
        take = values[j] + w
        if take > values[-1]:
            values.append(take)
            back.append(j)
        else:
            values.append(values[-1])
            back.append(-1)
        ends.append(b)
    i = len(order)
    result = []
    while i > 0:
        if back[i - 1] < 0:
            i -= 1
        else:
            result.append(order[i - 1])
            i = back[i - 1]
    return result[::-1]


def proposals(ev, priors, pool):
    """Preserve profile order and count each profile once per unique chain."""
    solve = partial(paths, ev, priors=priors)
    results = (pool.map if pool else map)(solve, PROFILES.values())
    support = {}
    for name, chains in zip(PROFILES, results, strict=True):
        for cds in chains:
            support.setdefault(cds, set()).add(name)
    return support


def evidence(cds, support, p, h, repeat, density):
    """Score coding evidence, in-frame support, boundaries and local repeats."""
    ix = np.concatenate([np.arange(a, b) for a, b in cds])
    n = len(ix)
    coding = float(p[ix, 1:5].sum(axis=1).mean())
    phase = float(h[ix, 1 + np.arange(n) % 3].mean())
    boundaries = [p[a, 1] for a, _ in cds] + [p[b - 1, 3] for _, b in cds]

    # The phase head may compensate for weak local coding evidence. Keep the
    # unadjusted mean for GFF3 and for resolving overlaps between tiles.
    score = logit(max(coding, phase - 0.05)) + (logit(phase) - 1.5)
    score += max(-1.2, min(1.2, log((density + 0.005) / 0.06)))
    score -= 2.5 * float((repeat[ix] > 1).mean())
    score += 0.25 * (max(-2.0, min(5.0, logit(float(np.mean(boundaries))))) - 1.0)
    score += 0.5 * log(len(support) / 4.0)
    score += max(-0.9, min(1.0, log(n / 900.0)))
    if len(cds) == 1:
        score -= 0.25
    return coding, phase, score


def decode_block(seq, arrays, offset, priors, pool=None, *, with_utr=True, min_cds=180):
    """Decode oriented paths, then map selected genes back to genomic intervals."""
    n = len(seq)
    repeat = frequencies(seq)
    density = (
        sum(np.count_nonzero(p[:, 1:5].sum(axis=1, dtype=np.float32) > 0.9) for p, _ in arrays) / n
    )
    for (p, h), (strand, order) in zip(arrays, (("+", 1), ("-", -1)), strict=True):
        bases = seq if strand == "+" else rc(seq)
        p = np.ascontiguousarray(p[::order], dtype=np.float32)
        h = np.ascontiguousarray(h[::order], dtype=np.float32)
        for arr in (p, h):
            if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1.001:
                raise ValueError("Invalid class or phase probabilities")
            if not np.allclose(arr.sum(axis=1), 1.0, rtol=0.002, atol=0.0001):
                raise ValueError("Class or phase probabilities do not sum to one")

        candidates = []
        intervals = []
        for cds, support in proposals(events(bases, p, h), priors, pool).items():
            length = sum(b - a for a, b in cds)
            if length < min_cds or (len(cds) == 1 and length < 300):
                continue
            coding, phase, score = evidence(cds, support, p, h, repeat[::order], density)
            if score < 1.25:
                continue
            votes = len(support) + (4.0 if "sensitive" in support else 0.0)
            intervals.append((cds[0][0], cds[-1][1], length / 600.0 * sqrt(votes)))
            candidates.append((cds, coding, phase, len(support), score))

        def genomic(a, b):
            return (offset + a, offset + b) if order == 1 else (offset + n - b, offset + n - a)

        for i in schedule(intervals):
            cds, coding, phase, votes, score = candidates[i]
            error = check_chain(bases, cds)
            if error:
                raise RuntimeError(f"Invalid decoded chain: {error}, {strand} {cds}")
            regions = tuple(genomic(a, b) for a, b in cds[::order])
            utr = ()
            if with_utr:
                utr = tuple((t, *genomic(a, b)) for t, a, b in utr_extensions(bases, p, cds))
            yield Gene(strand, regions, coding, phase, votes, score, utr)


def resolve_overlaps(genes):
    """Resolve conflicts at tile boundaries independently on each strand."""
    selected = []
    for strand in ("+", "-"):
        group = [g for g in genes if g.strand == strand]
        keep = schedule([(g.start, g.end, g.coding_length * g.coding) for g in group])
        selected.extend(group[i] for i in keep)
    return sorted(selected, key=lambda g: (g.start, g.end, g.strand))
