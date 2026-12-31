"""Sparse, strand-oriented, frame-aware CDS decoder for the frozen V1 heads.

The graph nodes are candidate starts, splice sites and ends. Each path alternates
coding intervals and introns. Three scores at a node distinguish the number of
translated bases modulo three. All internal coordinates are zero-based half-open.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

A, C, G, T = 65, 67, 71, 84
STOP, DONOR, START, ACCEPT = 0, 1, 2, 3
POS, KIND, BND, NEAR, TERM, SITE, LEFT, RIGHT, PREV = range(9)
COD, INT, PH0, PH1, PH2, OLD0, OLD1, OLD2, GAP = range(9, 18)
AMB = 18
SIZE = 19
NEG = -1e30


@dataclass(frozen=True)
class Params:
    coding: float = 0.018
    phase: float = 0.017
    intron: float = 0.006
    cds_bias: float = -0.25
    int_bias: float = -0.5
    mix: float = 0.40
    terminal: float = 1.0
    context: float = 0.45
    intron_prior: float = 0.65
    exon_prior: float = 0.35
    intron_cost: float = 1.0
    gene_cost: float = 9.0
    gc_cost: float = 3.0
    rare_cost: float = 6.0
    min_intron: int = 35
    max_intron: int = 40000
    weak_range: int = 3500
    int_positive: float = 1000.0
    int_negative: float = 2800.0
    max_ambiguous: int = 100
    max_exon: int = 100000

    def weights(self):
        # The order matches the unpacking at the start of _best.
        return np.array(
            (
                self.coding,
                self.phase,
                self.intron,
                self.cds_bias,
                self.int_bias,
                self.mix,
                self.terminal,
                self.context,
                self.intron_prior,
                self.exon_prior,
                self.intron_cost,
                self.gene_cost,
                self.gc_cost,
                self.rare_cost,
                self.min_intron,
                self.max_intron,
                self.weak_range,
                self.int_positive,
                self.int_negative,
                self.max_ambiguous,
                self.max_exon,
            ),
            np.float64,
        )


# Each setting scores the same events. The order also breaks ties deterministically.
RECALL = Params()
BALANCED = replace(
    RECALL,
    coding=0.012,
    phase=0.007,
    intron=0.003,
    cds_bias=-1.4,
    gene_cost=13.0,
    mix=0.55,
    context=0.65,
)
PROFILES = {
    "sensitive": replace(
        BALANCED,
        context=0.75,
        coding=0.006,
        phase=0.003,
        gene_cost=7.0,
        intron=0.001,
        intron_cost=0.0,
        gc_cost=1.0,
        intron_prior=0.35,
        exon_prior=0.15,
    ),
    "balanced": BALANCED,
    "recall": RECALL,
    "strict": replace(BALANCED, cds_bias=-2.3, intron=0.005, gene_cost=16.0, phase=0.003),
    "split": replace(
        BALANCED,
        coding=0.022,
        phase=0.01,
        intron=0.009,
        cds_bias=-0.5,
        gene_cost=5.0,
        intron_cost=2.0,
        context=1.25,
        terminal=1.6,
    ),
}


@njit(cache=True, inline="always")
def _odds(p, q):
    return min(7.0, max(-9.0, math.log((p + 0.00004) / (q + 0.00004))))


@njit(cache=True, inline="always")
def _logit(p):
    return _odds(p, max(0.0, 1.0 - p))


@njit(cache=True, inline="always")
def _is_stop(q, r, s):
    return q == T and ((r == A and (s == A or s == G)) or (r == G and s == A))


@njit(cache=True, nogil=True)
def _events(s, p, ph, threshold):
    """Accumulate interval features only at candidate boundaries. Include the
    last complete stop in each absolute frame and the last ambiguous base."""
    n = len(s)
    out = np.empty((n // 20 + 256, SIZE), np.float64)
    count = 0
    prefix = np.zeros(5, np.float64)
    stops = np.full(3, -1, np.int64)
    prev = np.full(4, -1, np.int64)
    gap = -1
    n_ambiguous = 0
    for i in range(n + 1):
        if count + 4 > len(out):
            temp = np.empty((len(out) * 2, SIZE), np.float64)
            temp[:count] = out[:count]
            out = temp
        l1 = s[i - 1] if i >= 1 else 0
        l2 = s[i - 2] if i >= 2 else 0
        r0 = s[i] if i < n else 0
        r1 = s[i + 1] if i + 1 < n else 0
        has_stop = i >= 3 and _is_stop(s[i - 3], l2, l1)
        for kind in range(4):
            site = 0
            if kind == STOP:
                if not has_stop:
                    continue
                # All stops constrain the exon, even if unlikely as a CDS end.
                old = stops[i % 3]
                stops[i % 3] = i - 3
                if p[i - 1, 3] < threshold:
                    continue
                bnd = p[i - 1, 3]
                near = p[i, 13] if i < n else 0.0
            elif kind == DONOR:
                if i < 2 or i + 1 >= n:
                    continue
                if r0 == G and r1 == T:
                    site = 0
                elif r0 == G and r1 == C:
                    site = 1
                elif r0 == A and r1 == T:
                    site = 2
                else:
                    continue
                bnd = p[i - 1, 3]
                near = p[i, 5]
                if max(bnd, near) < threshold:
                    continue
            elif kind == START:
                if i + 2 >= n or r0 != A or r1 != T or s[i + 2] != G:
                    continue
                bnd = p[i, 1]
                if bnd < threshold:
                    continue
                near = p[i - 1, 11] if i > 0 else 0.0
            else:
                if i < 2 or i + 1 >= n or l2 != A:
                    continue
                if l1 == G:
                    site = 0
                elif l1 == C:
                    site = 1
                else:
                    continue
                bnd = p[i, 1]
                near = p[i - 1, 7]
                if max(bnd, near) < threshold:
                    continue
            row = out[count]
            row[POS] = i
            row[KIND] = kind
            row[BND] = _logit(bnd)
            row[NEAR] = _logit(near)
            row[TERM] = 0.0
            if kind == START and i > 0:
                row[TERM] = _odds(
                    p[i - 1, 0] + p[i - 1, 9:13].sum() + 0.02, p[i - 1, 1:9].sum() + 0.02
                )
            if kind == STOP and i < n:
                row[TERM] = _odds(p[i, 0] + p[i, 13:17].sum() + 0.02, p[i, 1:9].sum() + 0.02)
            row[SITE] = site
            # A split stop can be T|AA, T|AG, T|GA, TA|A, TA|G or TG|A.
            row[LEFT] = (
                (1 if l1 == T else 0)
                | (2 if l2 == T and l1 == A else 0)
                | (4 if l2 == T and l1 == G else 0)
            )
            row[RIGHT] = (
                (1 if _is_stop(T, r0, r1) else 0)
                | (2 if r0 == A or r0 == G else 0)
                | (4 if r0 == A else 0)
            )
            row[PREV] = prev[kind]
            prev[kind] = count
            for f in range(5):
                row[COD + f] = prefix[f]
            for f in range(3):
                row[OLD0 + f] = stops[f]
            if kind == STOP:
                row[OLD0 + i % 3] = old
            row[GAP] = gap
            row[AMB] = n_ambiguous
            count += 1
        if i == n:
            break
        if r0 != A and r0 != T and r0 != C and r0 != G:
            gap = i
            n_ambiguous += 1
        pc = p[i, 1] + p[i, 2] + p[i, 3] + p[i, 4]
        pi = p[i, 5] + p[i, 6] + p[i, 7] + p[i, 8]
        prefix[0] += _logit(pc)
        prefix[1] += _logit(pi)
        mean = (ph[i, 1] + ph[i, 2] + ph[i, 3]) / 3
        for f in range(3):
            prefix[2 + f] += max(-4.0, math.log((ph[i, 1 + (i - f) % 3] + 0.001) / (mean + 0.001)))
    return out[:count].copy()


def events(sequence, prob, phase, threshold=0.0015):
    if prob.shape != (len(sequence), 17) or phase.shape != (len(sequence), 4):
        raise ValueError("Signal shape mismatch")
    return _events(
        np.frombuffer(sequence.encode("ascii"), np.uint8),
        np.ascontiguousarray(prob, dtype=np.float32),
        np.ascontiguousarray(phase, dtype=np.float32),
        threshold,
    )


def load_priors(path):
    """Read log length densities indexed by intron and exon length."""
    with np.load(path, allow_pickle=False) as data:
        priors = tuple(np.asarray(data[key], dtype=np.float64) for key in ("intron", "exon"))
    if any(x.ndim != 1 or not x.size or not np.isfinite(x).all() for x in priors):
        raise ValueError(f"Invalid length priors in {path}")
    return priors


@njit(cache=True, nogil=True)
def _best(ev, li, le, w):
    """Best non-overlapping path. Back-pointers at starts also record the best
    previously closed path, so multiple complete genes compete with a fusion."""
    (
        wc,
        wp,
        wi,
        bc,
        bi,
        mix,
        wt,
        ct,
        wl,
        we,
        ip,
        gp,
        gc,
        rare,
        minimum,
        maximum,
        weak,
        cap,
        limit,
        max_ambiguous,
        max_exon,
    ) = w
    m = len(ev)
    scores = np.full((m, 3), NEG)
    back = np.full((m, 3), -1, np.int32)
    global_score = 0.0
    closed = -1
    donor = -1
    opening = -1
    links = np.full(m, -1, np.int32)
    for i in range(m):
        b = int(ev[i, POS])
        t = int(ev[i, KIND])
        terminal = wt * ev[i, BND] + ct * ev[i, TERM]
        splice = (1 - mix) * ev[i, BND] + mix * ev[i, NEAR]
        if t == START:
            scores[i, 0] = global_score + terminal - gp
            back[i, 0] = closed
            links[i] = opening
            opening = i
        elif t == ACCEPT:
            j = donor
            while j >= 0:
                a = int(ev[j, POS])
                d = b - a
                if d > maximum:
                    break
                if a <= ev[i, GAP]:
                    # Only allow an ambiguous run inside a well-supported
                    # intron. CDS intervals can never include an unknown base.
                    if max_ambiguous == 0 or ev[i, AMB] - ev[j, AMB] > max_ambiguous:
                        break
                    if min(ev[i, BND], ev[i, NEAR], ev[j, BND], ev[j, NEAR]) < 0.0:
                        j = int(ev[j, PREV])
                        continue
                site = ev[j, SITE]
                # GC-AG and AT-AC/AG are possible but less frequent.
                if (
                    d >= minimum
                    and (ev[i, SITE] == 0 or site == 2)
                    and (
                        d <= weak
                        or (
                            max(ev[j, BND], ev[j, NEAR]) >= -2
                            and max(ev[i, BND], ev[i, NEAR]) >= -2
                        )
                    )
                ):
                    e = ev[i, INT] - ev[j, INT] + bi * d
                    val = splice - ip + wi * min(cap, max(-limit, e)) + wl * li[min(d, len(li) - 1)]
                    pair = int(ev[j, LEFT]) & int(ev[i, RIGHT])
                    for k in range(3):
                        if k == 1 and (pair & 1) or k == 2 and (pair & 6):
                            continue
                        sc = scores[j, k] + val
                        if sc > scores[i, k]:
                            back[i, k] = j
                            scores[i, k] = sc
                j = int(ev[j, PREV])
            if back[i, 0] >= 0 or back[i, 1] >= 0 or back[i, 2] >= 0:
                links[i] = opening
                opening = i
        else:
            stop = t == STOP
            extra = (
                terminal
                if stop
                else splice - (gc if ev[i, SITE] == 1 else rare if ev[i, SITE] == 2 else 0.0)
            )
            lo = max(ev[i, GAP], min(ev[i, OLD0], ev[i, OLD1], ev[i, OLD2]))
            j = opening
            while j >= 0:
                a = int(ev[j, POS])
                if a <= lo or b - a > max_exon:
                    break
                d = b - a
                initial = ev[j, KIND] == START
                if d >= (3 if initial or stop else 2):
                    val = extra + wc * (ev[i, COD] - ev[j, COD] + bc * d)
                    if not stop and not initial:
                        val += we * le[min(d, len(le) - 1)]
                    for k in range(1 if initial else 3):
                        if scores[j, k] < NEG / 2:
                            continue
                        h = (d + k) % 3
                        if stop and h != 0:
                            continue
                        f = (a - k) % 3
                        if a <= ev[i, OLD0 + f]:
                            continue
                        score = scores[j, k] + val + wp * (ev[i, PH0 + f] - ev[j, PH0 + f])
                        if score > scores[i, h]:
                            scores[i, h] = score
                            back[i, h] = j
                j = links[j]
            if stop:
                if scores[i, 0] > global_score:
                    global_score = scores[i, 0]
                    closed = i
            else:
                donor = i
    return closed, back


def paths(ev, params, priors):
    """Trace complete paths on one strand, ordered from 5′ to 3′."""
    if not np.any(ev[:, KIND] == START) or not np.any(ev[:, KIND] == STOP):
        return []
    closed, back = _best(ev, *priors, params.weights())
    ret = []
    while closed >= 0:
        i, k = closed, 0
        segs = []
        while True:
            j = back[i, k]
            if j < 0:
                raise RuntimeError("Broken exon predecessor")
            a, b = int(ev[j, POS]), int(ev[i, POS])
            segs.append((a, b))
            k = (k - (b - a)) % 3
            i = back[j, k]
            if ev[j, KIND] == START:
                break
        ret.append(tuple(reversed(segs)))
        closed = i
    return ret[::-1]
