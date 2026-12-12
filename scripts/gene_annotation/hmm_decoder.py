"""Phase-aware 15-state HMM-Viterbi gene decoder.

States: IG / U5 / S0 S1 S2 / CDS0 CDS1 CDS2 / INT0 INT1 INT2 / STOP0 STOP1 STOP2 / U3
Hard constraints: ATG start, GT/GC/AT donor + AG acceptor, in-frame stop codon,
period-3 phase continuity across introns.
Soft signals: BILUO boundary probabilities, phase-head probabilities, empirical
exon/intron length priors, and a boundary bonus on gene-terminal transitions.
"""
from __future__ import annotations

import numpy as np
from numba import njit

NEG = -1e9
TRANS_LOG = -2.0
BND_BONUS = 1.0
EPS = 1e-8
INT_MIX = 0.4

IG, U5, S0, S1, S2 = 0, 1, 2, 3, 4
CDS = (5, 6, 7)
INT = (8, 9, 10)
STOP0, STOP1, STOP2 = 11, 12, 13
U3 = 14
N_STATES = 15

STOP_CODONS = ("TAA", "TAG", "TGA")
DONORS = ("GT", "GC", "AT")
ACCEPTOR = "AG"

START_STATES = (IG, U5, S0)
END_STATES = (IG, U3, STOP2)

STRUCTURAL = frozenset({
    (S0, S1), (S1, S2), (S2, CDS[0]),
    (CDS[0], CDS[1]), (CDS[1], CDS[2]), (CDS[2], CDS[0]),
    (STOP0, STOP1), (STOP1, STOP2),
})

_CDS_GROUP = frozenset((S0, S1, S2, *CDS, STOP0, STOP1, STOP2))
_INT_GROUP = frozenset(INT)
SINGLE_GENE_STATES = frozenset((S0, S1, S2, *CDS, *INT, STOP0, STOP1, STOP2))

KIND_PLAIN, KIND_SPLICE, KIND_BND = 0, 1, 2


def _group(s: int) -> int:
    if s in _INT_GROUP:
        return 1
    if s in _CDS_GROUP:
        return 2
    return 0


GROUP_OF = np.array([_group(s) for s in range(N_STATES)], dtype=np.int64)


def transitions():
    add = []
    add += [(IG, IG), (IG, U5), (IG, S0), (U5, U5), (U5, S0)]
    add += [(S0, S1), (S1, S2), (S2, CDS[0])]
    add += [(CDS[0], CDS[1]), (CDS[1], CDS[2]), (CDS[2], CDS[0])]
    add += [(CDS[2], STOP0)]
    for i in range(3):
        add += [(CDS[i], INT[i]), (INT[i], INT[i]), (INT[i], CDS[(i + 1) % 3])]
    add += [(STOP0, STOP1), (STOP1, STOP2)]
    add += [(STOP2, U3), (STOP2, IG), (U3, U3), (U3, IG)]
    out = []
    for src, dst in add:
        if src == dst or (src, dst) in STRUCTURAL:
            kind = KIND_PLAIN
        elif (src in CDS and dst in _INT_GROUP) or (src in _INT_GROUP and dst in CDS):
            kind = KIND_SPLICE
        else:
            kind = KIND_BND
        out.append((src, dst, kind))
    return out


EDGES = transitions()
EDGE_SRC = np.array([e[0] for e in EDGES], dtype=np.int64)
EDGE_DST = np.array([e[1] for e in EDGES], dtype=np.int64)
EDGE_KIND = np.array([e[2] for e in EDGES], dtype=np.int64)

_O, _B_CDS, _L_CDS = 0, 1, 3
_B_INT, _L_INT = 5, 7
_UTR5 = slice(9, 13)
_UTR3 = slice(13, 17)


def seq_flags(seq: str):
    b = np.frombuffer(seq.encode(), dtype=np.uint8)
    L = len(seq)
    is_A = b == ord("A")
    is_T = b == ord("T")
    is_G = b == ord("G")
    stop_start = np.zeros(L, dtype=np.bool_)
    donor_ok = np.zeros(L, dtype=np.bool_)
    acceptor_ok = np.zeros(L, dtype=np.bool_)
    if L >= 3:
        tri = b[:-2].astype(np.int64) << 16 | b[1:-1].astype(np.int64) << 8 | b[2:].astype(np.int64)
        stop_start[:L - 2] = (tri == _code("TAA")) | (tri == _code("TAG")) | (tri == _code("TGA"))
    if L >= 2:
        di = b[:-1].astype(np.int64) << 8 | b[1:].astype(np.int64)
        donor_ok[:L - 1] = (di == _code2("GT")) | (di == _code2("GC")) | (di == _code2("AT"))
        acceptor_ok[2:] = di[:-1] == _code2("AG")
    return is_A, is_T, is_G, stop_start, donor_ok, acceptor_ok


def _code(s: str) -> int:
    return (ord(s[0]) << 16) | (ord(s[1]) << 8) | ord(s[2])


def _code2(s: str) -> int:
    return (ord(s[0]) << 8) | ord(s[1])


def build_emissions(seq: str, p17: np.ndarray, p_phase: np.ndarray):
    L = len(seq)
    is_A, is_T, is_G, stop_start, donor_ok, acceptor_ok = seq_flags(seq)
    em = np.full((L, N_STATES), NEG, dtype=np.float64)
    p17 = p17.astype(np.float64)
    logp = np.log(p17 + EPS)
    log_phase = np.log(p_phase.astype(np.float64) + EPS)

    em[:, IG] = logp[:, _O]
    em[:, U5] = np.log(p17[:, _UTR5].sum(axis=1) + EPS)
    em[:, U3] = np.log(p17[:, _UTR3].sum(axis=1) + EPS)

    cds_coarse = np.log(p17[:, _B_CDS:_L_CDS + 2].sum(axis=1) + EPS)
    em[:, S0] = np.where(is_A, logp[:, _B_CDS], NEG)
    em[is_T, S1] = cds_coarse[is_T]
    em[is_G, S2] = cds_coarse[is_G]

    for i in range(3):
        cds_em = cds_coarse + log_phase[:, i + 1]
        if i == 0:
            cds_em = cds_em.copy()
            cds_em[stop_start] = NEG
        em[:, CDS[i]] = cds_em

    int_coarse = np.log(p17[:, _B_INT:_L_INT + 2].sum(axis=1) + EPS)
    for i in range(3):
        em[:, INT[i]] = int_coarse

    em[stop_start, STOP0] = cds_coarse[stop_start]
    em[:, STOP1] = cds_coarse
    em[:, STOP2] = logp[:, _L_CDS]

    aux = np.stack([
        logp[:, _L_CDS], logp[:, _B_CDS], logp[:, _B_INT], logp[:, _L_INT],
        int_coarse,
    ], axis=1)
    return em, donor_ok, acceptor_ok, aux, log_phase


@njit(cache=True)
def _mix(boundary_log, coarse_log, p, log_alpha):
    b = boundary_log[p]
    c = coarse_log[p] + log_alpha
    m = b if b > c else c
    return m + np.log(np.exp(b - m) + np.exp(c - m))


@njit(cache=True)
def _dp(em, log_bnd, donor_ok, acceptor_ok, aux, log_phase,
        e_src, e_dst, e_kind, group_of, len_intron, len_exon,
        use_len, sg_mask, start_mask, end_mask,
        trans_log, bnd_bonus, log_int_mix):
    L = em.shape[0]
    n_edges = e_src.shape[0]
    n_int = len_intron.shape[0]
    n_exo = len_exon.shape[0]

    dp = np.full(N_STATES, NEG, dtype=np.float64)
    for s in range(N_STATES):
        if start_mask[s]:
            dp[s] = 0.0
    for s in range(N_STATES):
        dp[s] += em[0, s]

    btr = np.zeros((L, N_STATES), dtype=np.int8)
    run_start = np.zeros(N_STATES, dtype=np.int64)

    for p in range(1, L):
        best_prev = np.full(N_STATES, NEG, dtype=np.float64)
        best_src = np.zeros(N_STATES, dtype=np.int8)
        for e in range(n_edges):
            src = e_src[e]
            dst = e_dst[e]
            if not sg_mask[src] or not sg_mask[dst]:
                continue
            kind = e_kind[e]
            if kind == 0:
                score = dp[src] + em[p, dst]
            elif kind == 1:
                if dst >= 8 and dst <= 10:
                    if p == 0:
                        continue
                    if not donor_ok[p]:
                        continue
                    score = (dp[src] + trans_log + aux[p - 1, 0]
                             + _mix(aux[:, 2], aux[:, 4], p, log_int_mix))
                else:
                    if p < 2:
                        continue
                    if not acceptor_ok[p]:
                        continue
                    ci = dst - 5
                    score = (dp[src] + trans_log + aux[p, 1]
                             + log_phase[p, ci + 1]
                             + _mix(aux[:, 3], aux[:, 4], p - 1, log_int_mix))
            else:
                score = dp[src] + trans_log + bnd_bonus * log_bnd[p] + em[p, dst]

            if use_len and dp[src] > NEG / 2:
                d = p - run_start[src]
                if src >= 8 and src <= 10 and not (dst >= 8 and dst <= 10):
                    if d < n_int:
                        score += len_intron[d]
                    else:
                        score += len_intron[n_int - 1]
                elif (src >= 2 and src <= 7 or src >= 11 and src <= 13) and dst >= 8 and dst <= 10:
                    if d < n_exo:
                        score += len_exon[d]
                    else:
                        score += len_exon[n_exo - 1]

            if score > best_prev[dst]:
                best_prev[dst] = score
                best_src[dst] = src

        if use_len:
            for s in range(N_STATES):
                if best_prev[s] > NEG / 2 and group_of[s] == group_of[best_src[s]]:
                    run_start[s] = run_start[best_src[s]]
                else:
                    run_start[s] = p
        dp = best_prev
        for s in range(N_STATES):
            btr[p, s] = best_src[s]

    end_state = -1
    best = NEG
    for s in range(N_STATES):
        if end_mask[s]:
            if end_state < 0 or dp[s] > best:
                best = dp[s]
                end_state = s
    path = np.zeros(L, dtype=np.int8)
    path[L - 1] = end_state
    for p in range(L - 1, 0, -1):
        path[p - 1] = btr[p, path[p]]
    return path, best


def _masks(single_gene: bool):
    sg = np.zeros(N_STATES, dtype=np.bool_)
    sm = np.zeros(N_STATES, dtype=np.bool_)
    em = np.zeros(N_STATES, dtype=np.bool_)
    if single_gene:
        for s in SINGLE_GENE_STATES:
            sg[s] = True
        sm[S0] = True
        em[STOP2] = True
    else:
        sg[:] = True
        for s in START_STATES:
            sm[s] = True
        for s in END_STATES:
            em[s] = True
    return sg, sm, em


def viterbi_decode(seq: str, p17: np.ndarray, p_phase: np.ndarray, p_bnd: np.ndarray,
                   len_prior: tuple | None, single_gene: bool = False,
                   ig_boost: float = 0.0, trans_log: float = TRANS_LOG,
                   bnd_bonus: float = BND_BONUS, int_mix: float = INT_MIX):
    em, donor_ok, acceptor_ok, aux, log_phase = build_emissions(seq, p17, p_phase)
    if ig_boost:
        em[:, IG] += ig_boost
    log_bnd = np.log(p_bnd.astype(np.float64) + EPS)
    if len_prior is not None:
        li = np.ascontiguousarray(len_prior[0], dtype=np.float64)
        le = np.ascontiguousarray(len_prior[1], dtype=np.float64)
        use_len = True
    else:
        li = np.zeros(1, dtype=np.float64)
        le = np.zeros(1, dtype=np.float64)
        use_len = False
    sg, sm, emask = _masks(single_gene)
    return _dp(em, log_bnd, donor_ok, acceptor_ok, aux, log_phase,
               EDGE_SRC, EDGE_DST, EDGE_KIND, GROUP_OF, li, le,
               use_len, sg, sm, emask,
               float(trans_log), float(bnd_bonus), float(np.log(int_mix)))


def parse_genes(path: np.ndarray) -> list[dict]:
    genes = []
    L = len(path)
    p = 0
    while p < L:
        if path[p] == S0:
            g = _parse_gene(path, p)
            if g and g["cds"]:
                genes.append(g)
                p = g["end"] + 1
                continue
        p += 1
    return genes


def _parse_gene(path: np.ndarray, start: int) -> dict | None:
    L = len(path)
    gene = {"start": start, "cds": [], "introns": [], "u5": None, "u3": None, "end": None}
    u5_start = None
    q = start - 1
    while q >= 0 and path[q] == U5:
        u5_start = q
        q -= 1
    if u5_start is not None:
        gene["u5"] = (u5_start, start - 1)

    cur_cds, cur_intron = start, None
    p = start
    while p < L:
        s = path[p]
        if 8 <= s <= 10:
            if cur_intron is None:
                gene["cds"].append((cur_cds, p - 1))
                cur_cds = None
                cur_intron = p
            p += 1
            continue
        if s in CDS or s in (S0, S1, S2, STOP0, STOP1, STOP2):
            if cur_intron is not None:
                gene["introns"].append((cur_intron, p - 1))
                cur_intron = None
                cur_cds = p
            p += 1
            continue
        if cur_intron is not None:
            gene["introns"].append((cur_intron, p - 1))
            cur_intron = None
        if cur_cds is not None:
            gene["cds"].append((cur_cds, p - 1))
            cur_cds = None
        if s == U3:
            u3s = p
            while p < L and path[p] == U3:
                p += 1
            gene["u3"] = (u3s, p - 1)
            gene["end"] = p - 1
            return gene
        gene["end"] = p - 1
        return gene
    if cur_intron is not None:
        gene["introns"].append((cur_intron, L - 1))
    if cur_cds is not None:
        gene["cds"].append((cur_cds, L - 1))
    gene["end"] = L - 1
    return gene


def rescue_split_genes(seq: str, genes: list[dict], p17: np.ndarray, p_phase: np.ndarray,
                       p_bnd: np.ndarray, len_prior, max_join: int = 2000,
                       intron_min: int = 40, ig_boost: float = 0.0,
                       trans_log: float = TRANS_LOG, bnd_bonus: float = BND_BONUS,
                       int_mix: float = INT_MIX) -> list[dict]:
    genes = sorted(genes, key=lambda g: g["start"])
    merged, i = [], 0
    while i < len(genes):
        g1 = genes[i]
        if i + 1 < len(genes):
            g2 = genes[i + 1]
            lo, hi = g1["cds"][0][0], g2["cds"][-1][1]
            gap = g2["cds"][0][0] - g1["cds"][-1][1] - 1
            if intron_min <= gap <= max_join and hi - lo < 20000:
                sub = seq[lo:hi + 1]
                a17, aph, abnd = p17[lo:hi + 1], p_phase[lo:hi + 1], p_bnd[lo:hi + 1]
                _, split_score = viterbi_decode(
                    sub, a17, aph, abnd, len_prior, ig_boost=ig_boost,
                    trans_log=trans_log, bnd_bonus=bnd_bonus, int_mix=int_mix)
                join_path, join_score = viterbi_decode(
                    sub, a17, aph, abnd, len_prior, single_gene=True,
                    ig_boost=ig_boost, trans_log=trans_log, bnd_bonus=bnd_bonus,
                    int_mix=int_mix)
                if join_score > split_score:
                    new = _parse_gene(join_path, 0)
                    if new and len(new["introns"]) >= 1:
                        new["start"] += lo
                        new["end"] += lo
                        new["cds"] = [(s + lo, e + lo) for s, e in new["cds"]]
                        new["introns"] = [(s + lo, e + lo) for s, e in new["introns"]]
                        new["u5"] = g1.get("u5")
                        new["u3"] = g2.get("u3")
                        merged.append(new)
                        i += 2
                        continue
        merged.append(g1)
        i += 1
    return merged
