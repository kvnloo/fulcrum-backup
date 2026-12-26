"""Did the expression of a population change with the contrast, and which genes did?

Donors differ in expression for many reasons, and genes differ together. A change is real if it is large against the differences between donors that carry the same label, and against what
counting few molecules in few cells leaves to chance.

For every community of the hierarchy in which abundance is tested, too, a table of counts donors x genes:
  1. If one side of the contrast has more cells per donor than chance would give it, or more counts, it leaves cells and molecules out at random until both sides have the same
     distributions. The noise of few cells and of few molecules has a shape of its own, and nothing but few cells or few molecules looks like it.
  2. Every donor is compared with what its own cells lead to expect: the profiles of the leaves they are in, in the donor's own proportions. These profiles are fitted together with what
     each donor makes more or less of, or donors with many cells in a leaf would be compared with themselves. A change of abundance is no change of state. Donors differ by factors, so they are
     compared on the scale of the logarithm, but on that of counts where counting outweighs the differences between donors. What all genes of a donor have in common is its depth.
  3. The variance of a gene is that of counting plus a common squared coefficient of variation, each gene moderated towards it (Smyth 2004), and each donor with a share of its own:
     patients may differ from each other more than controls.
  4. Do some genes stand out? The effect is read along K^-1 x, K the covariance of the donors over all genes, which leaves out what donors have in common with the contrast by chance. Every
     gene gives a likelihood ratio for a change of its log expression against none (Student). The evidence of the community is the likelihood ratio for "a share of the genes changes, by about
     one e-fold", or by about half of one, averaged; the share is at the border between changes that are seen in the sum over the genes and changes that are seen in single genes, G^(-1/2)
     (Ingster 1997, Donoho and Jin 2004). The scale of the t values is read from the bulk of the genes of the same contrast (Efron 2004): if patients differ more from each other than
     controls, or if donors differ along programs that many genes share, all t values are larger or smaller together, which is no change of some.
  5. Do all genes together move more than donors do? How much of their squares lies along x as it is, over what donors make of it. A contrast that acts through the very differences between
     donors is left out by the first question, not by this one.
Reference sets deal the contrast out anew among the donors that are present; in the smallest designs they are random directions. The study is treated exactly as they are: every number is a
function of the data and of one dealing. The evidence for a community is the mean over both questions; a gene is named by its evidence in both ways to read an effect, along K^-1 x and along x.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import solve_triangular
from scipy.optimize import nnls
from scipy.special import chdtri, digamma, expit, fdtr, fdtri, ndtr, polygamma, stdtr, stdtrit

from .calibration import StratifiedPermutationStream
from .depth import alike, anew, kept, lots, mixed, totals, uniform
from .glmm import nuisance_basis
from .multires import lone_share, overlap_tree, resolution_posterior, stopping_prior
from ._packed import CompactCSR
from .quantize import _cpu_worker_budget, bounded_map, worker_pool

SIZES = 1.0, 0.25                # variances of the log fold-changes that are looked for: one e-fold, as for abundance, or half of one
TOGETHER = 2 ** 21               # numbers per array in the innermost loop: run time only. One thread is a third faster with less, but many threads would wait for each other after every step
NEAR, DEGREE = 3.0, 6            # up to |t| = NEAR the sums over genes are taken by a polynomial of that degree (error below 1e-4 per gene), beyond it gene by gene: run time only
NODES = np.cos(np.pi * (np.arange(DEGREE + 1) + 0.5) / (DEGREE + 1))
POWERS = np.linalg.inv(np.vander(NODES, increasing=True))
ENOUGH = 2 ** 11                 # genes that tell from which level on donors differ by factors, those with most counts: run time only


def variance_trend(y: np.ndarray, noise: np.ndarray, square: np.ndarray, start: float = 0.0) -> float:
    """b >= 0 of the model variance = noise + b square, every gene weighted by the inverse square of its expectation: the root of the sum of square (y - noise - b square) / (noise + b square)^2,
    by Newton's steps between bounds. start: where to begin, if something is known."""
    y, noise, square = (np.asarray(a, dtype=np.float64) for a in (y, np.maximum(noise, 1e-300), square))

    def score(b):
        u = square / (noise + b * square)
        r = (y - noise - b * square) / (noise + b * square)
        return float(u @ r), float((u * u) @ (1 + 2 * r))
    low, high = 0.0, float(np.max((y - noise) / square))
    b = start if 0 < start < high else min(float(square @ (y - noise) / (square @ square)), high)
    if b <= 0:
        b = high / 2
    for _ in range(100 if high > 0 else 0):
        up, bend = score(b)
        low, high = (b, high) if up > 0 else (low, b)
        new = b + up / bend if bend > 0 else -1.0
        if new <= 0 == low and score(0.0)[0] <= 0:
            return 0.0
        b, old = new if low < new < high else (low + high) / 2, b
        if abs(b - old) <= 1e-7 * b:
            return b
    return max(b, 0.0)


def variance_prior(ratio: np.ndarray, df: float) -> tuple[float, float]:
    """Location and degrees of freedom of the scaled inverse chi-square law of the genes' true variance ratios, from observed ones > 0 with df degrees of freedom (Smyth 2004)."""
    z = np.log(ratio)
    e = z - digamma(df / 2.0) + math.log(df / 2.0)
    v = float(np.var(e, ddof=1)) - float(polygamma(1, df / 2.0)) if len(e) > 1 else 0.0
    if v <= 1e-6:
        return float(np.exp(e.mean())), 1e6
    half = 0.5 + 1 / v                                               # trigamma(d0 / 2) = v, by Newton's steps for 1 / trigamma, which is convex and almost a line
    for _ in range(50):
        now = float(polygamma(1, half))
        step = now * (1 - now / v) / float(polygamma(2, half))
        half += step
        if abs(step) < 1e-10 * half:
            break
    half = min(max(half, 1e-2), 5e5)
    return float(np.exp(e.mean() + digamma(half) - math.log(half))), 2.0 * half


def _canonical_row_codes(x: np.ndarray) -> np.ndarray:
    """GL(q)- and shift-invariant level codes in order of first appearance along rows 0..D-1."""
    Xa = np.asarray(x, dtype=np.float64)
    if Xa.ndim == 1:
        Xa = Xa[:, None]
    D = Xa.shape[0]
    if D == 0:
        return np.zeros(0, dtype=np.int64)
    Xc = Xa - Xa.mean(axis=0, keepdims=True)
    span = np.ptp(Xa, axis=0)
    active = span > 1e-12 * np.maximum(np.max(np.abs(Xa), axis=0), 1.0)
    if not active.any():
        return np.zeros(D, dtype=np.int64)
    U, _ = nuisance_basis(Xc[:, active] / span[None, active], rtol=1e-10)
    if U.shape[1] == 0:
        return np.zeros(D, dtype=np.int64)
    P = U @ U.T
    codes = np.full(D, -1, dtype=np.int64)
    nxt = 0
    for i in range(D):
        if codes[i] >= 0:
            continue
        same = np.flatnonzero((codes[i:] < 0) & (np.linalg.norm(P[i:] - P[i], axis=1) <= 1e-8)) + i
        codes[same] = nxt
        nxt += 1
    return codes


def _canonical_target_matrix(x: np.ndarray) -> np.ndarray:
    """Canonical target matrix for q >= 2: symmetric G_ind / sqrt(2) for K == q + 1 categorical levels
    (strictly GL(q)-invariant with pairwise scale matching q = 1), or centered span-normalized columns for continuous multi-DOF."""
    Xa = np.asarray(x, dtype=np.float64)
    D, q = Xa.shape
    codes = _canonical_row_codes(Xa)
    K = int(codes.max()) + 1 if D > 0 else 0
    if K == q + 1:
        G_ind = np.zeros((D, K), dtype=np.float64)
        G_ind[np.arange(D), codes] = 1.0 / math.sqrt(2.0)
        return G_ind
    Xc = Xa - Xa.mean(axis=0, keepdims=True)
    span = np.ptp(Xa, axis=0)
    active = span > 1e-12 * np.maximum(np.max(np.abs(Xa), axis=0), 1.0)
    out = np.zeros_like(Xc)
    if active.any():
        out[:, active] = Xc[:, active] / span[None, active]
    return out


def _stratified_code_perms(
    codes: np.ndarray,
    stratum: np.ndarray,
    sets: int,
    rng: np.random.Generator,
    sym_orbits: bool = False,
    alpha: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Draw up to `sets` distinct non-identity within-stratum permutations (or G_sym <= S_K canonical orbits when sym_orbits=True)."""
    D = len(codes)
    if D == 0:
        return np.empty((0, 0), dtype=np.int64), 1
    _, strat_idx = np.unique(stratum, return_inverse=True)
    n_strat = int(strat_idx.max()) + 1
    groups = [np.flatnonzero(strat_idx == s) for s in range(n_strat)]
    uniq_all = np.unique(codes)
    K = len(uniq_all)
    if K <= 1:
        return np.empty((0, D), dtype=np.int64), 1
    code_map = np.searchsorted(uniq_all, codes)

    b_exact = 1
    for grp in groups:
        _, cnts = np.unique(code_map[grp], return_counts=True)
        if len(cnts) > 1:
            den = 1
            for c in cnts:
                den *= math.factorial(int(c))
            b_exact *= math.factorial(len(grp)) // den
    if b_exact <= 1:
        return np.empty((0, D), dtype=np.int64), 1

    if sym_orbits:
        prof_classes: dict[tuple[int, ...], list[int]] = {}
        for u in range(K):
            prof = tuple(int(np.sum(code_map[grp] == u)) for grp in groups)
            prof_classes.setdefault(prof, []).append(u)
        classes = [sorted(v) for v in prof_classes.values()]
        g_ord = 1
        for cls in classes:
            if len(cls) > 1:
                g_ord *= math.factorial(len(cls))
        b_orbit = b_exact // g_ord
    else:
        classes = [[u] for u in range(K)]
        b_orbit = b_exact

    if b_orbit <= 1 or (alpha > 0.0 and 1.0 > alpha * b_orbit):
        return np.empty((0, D), dtype=np.int64), b_orbit

    class_of = [0] * K
    for cid, cls in enumerate(classes):
        for u in cls:
            class_of[u] = cid
    multi_classes = [cid for cid, cls in enumerate(classes) if len(cls) > 1]

    def canon_key(arr: np.ndarray) -> tuple[int, ...]:
        if not multi_classes:
            return tuple(int(v) for v in arr)
        remap = list(range(K))
        nxt = [0] * len(classes)
        seen_lbl = [False] * K
        out = [0] * D
        for i in range(D):
            u = int(arr[i])
            cid = class_of[u]
            if len(classes[cid]) > 1:
                if not seen_lbl[u]:
                    seen_lbl[u] = True
                    remap[u] = classes[cid][nxt[cid]]
                    nxt[cid] += 1
                out[i] = remap[u]
            else:
                out[i] = u
        return tuple(out)

    obs_key = canon_key(code_map)

    if b_orbit - 1 <= 2 * sets:
        rem = [[0] * K for _ in range(n_strat)]
        for s, grp in enumerate(groups):
            for u in code_map[grp]:
                rem[s][int(u)] += 1
        strat_classes = [[cid for cid, cls in enumerate(classes) if rem[s][cls[0]] > 0] for s in range(n_strat)]
        seen_cnt = [0] * len(classes)
        buf = [0] * D
        strat_list = [int(v) for v in strat_idx]
        rows: list[np.ndarray] = []

        def rec(pos: int):
            if pos == D:
                if tuple(buf) != obs_key:
                    arr = np.array(buf, dtype=np.int64)
                    if multi_classes:
                        lut = np.arange(K, dtype=np.int64)
                        for cid in multi_classes:
                            cls = classes[cid]
                            lut[cls] = rng.permutation(cls)
                        arr = lut[arr]
                    rows.append(uniq_all[arr])
                return
            s = strat_list[pos]
            rem_s = rem[s]
            for cid in strat_classes[s]:
                cls = classes[cid]
                m = seen_cnt[cid]
                for j in range(m):
                    u = cls[j]
                    if rem_s[u] > 0:
                        rem_s[u] -= 1
                        buf[pos] = u
                        rec(pos + 1)
                        rem_s[u] += 1
                if m < len(cls):
                    u = cls[m]
                    if rem_s[u] > 0:
                        rem_s[u] -= 1
                        seen_cnt[cid] = m + 1
                        buf[pos] = u
                        rec(pos + 1)
                        seen_cnt[cid] = m
                        rem_s[u] += 1

        rec(0)
        return (np.stack(rows, axis=0) if rows else np.empty((0, D), dtype=np.int64)), b_orbit

    seen = {obs_key}
    rows = []
    for _ in range(max(sets * 25, 2000)):
        arr = code_map.copy()
        for grp in groups:
            if len(grp) > 1:
                arr[grp] = code_map[rng.permutation(grp)]
        key = canon_key(arr)
        if key not in seen:
            seen.add(key)
            rows.append(uniq_all[arr])
            if len(rows) >= sets:
                break
    return (np.stack(rows, axis=0) if rows else np.empty((0, D), dtype=np.int64)), b_orbit


def _simul_diag_batch(A_few: np.ndarray, A_bio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Batched simultaneous diagonalization of PSD/SPD pairs (A_few[s], A_bio[s]) of shape (S, q, q):
    W^T A_bio W = I_q and W^T A_few W = diag(mu_few) with mu_few >= 0 (whitening guaranteed-SPD A_bio)."""
    q = A_bio.shape[1]
    Af = 0.5 * (A_few + A_few.swapaxes(-1, -2))
    Ab = 0.5 * (A_bio + A_bio.swapaxes(-1, -2))
    tr_b = np.maximum(np.einsum("sii->s", Ab) / q, 1e-300)
    ev_b, U_b = np.linalg.eigh(Ab)
    inv_sqrt = U_b * (1.0 / np.sqrt(np.maximum(ev_b, 1e-12 * tr_b[:, None])))[:, None, :]
    M_sym = inv_sqrt.swapaxes(-1, -2) @ Af @ inv_sqrt
    mu_few, U_m = np.linalg.eigh(0.5 * (M_sym + M_sym.swapaxes(-1, -2)))
    mu_max = np.maximum(np.max(mu_few, axis=1, keepdims=True), 0.0)
    mu_few = np.where(mu_few > 1e-12 * mu_max, mu_few, 0.0)
    return inv_sqrt @ U_m, mu_few


def _spatial_median_batch(u: np.ndarray, w: np.ndarray, n_iter: int = 8) -> np.ndarray:
    """O(q)-invariant precision-weighted Weiszfeld spatial median over genes: u (S, q, G), w (S, G) -> (S, q)."""
    delta = np.einsum("sg,sqg->sq", w, u) / np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
    scale = np.maximum(np.sqrt(np.mean(np.sum((u - delta[:, :, None]) ** 2, axis=1), axis=1)), 1e-12)
    eps2 = (1e-6 * scale)[:, None] ** 2
    active = np.ones(len(u), dtype=bool)
    for _ in range(n_iter):
        if not active.any():
            break
        if active.all():
            diff = u - delta[:, :, None]
            wt = w / np.sqrt(np.sum(diff * diff, axis=1) + eps2)
            nxt = np.einsum("sg,sqg->sq", wt, u) / np.maximum(wt.sum(axis=1, keepdims=True), 1e-300)
            step = np.sqrt(np.sum((nxt - delta) ** 2, axis=1)) / scale
            delta = nxt
            active = step >= 1e-5
        else:
            idx = np.flatnonzero(active)
            ua, wa = u[idx], w[idx]
            diff = ua - delta[idx, :, None]
            wt = wa / np.sqrt(np.sum(diff * diff, axis=1) + eps2[idx])
            nxt = np.einsum("sg,sqg->sq", wt, ua) / np.maximum(wt.sum(axis=1, keepdims=True), 1e-300)
            step = np.sqrt(np.sum((nxt - delta[idx]) ** 2, axis=1)) / scale[idx]
            delta[idx] = nxt
            active[idx] = step >= 1e-5
    return delta


class References:
    """The contrast x between donors in studies in which it means nothing: its values dealt out anew among the donors that are present, within strata. The same dealing serves all
    communities, so a reference set is one study: a donor is on the same side nearly everywhere. All different dealings are used if they are few, else so many of them that a p-value of
    alpha has a standard error of alpha / 5, shared out among all looks at the study. If there are fewer than 1 / alpha, no p-value could be as low as alpha, and an assumption has to
    help: donors are alike and differ from each other normally, so that any direction is as good as the contrast (Langsrud 2005)."""

    def __init__(self, x: np.ndarray, stratum: np.ndarray, alpha: float, rng: np.random.Generator, looks: int = 1, q_dim: int = 1):
        self.q_dim = int(q_dim)
        D, sets = len(x), math.ceil(25 * (1 - alpha) / alpha / looks)
        if self.q_dim == 1:
            x = x if x[0] <= x.mean() else -x                        # the same sets whichever side is called which
            dealt = StratifiedPermutationStream(x, stratum, rng).draw_batch(sets)[0]
            self.few = 1 > alpha * (len(dealt) + 1)
            self.numbers = rng.standard_normal((sets, D)) if self.few else np.empty(dealt.shape)
            if not self.few:                                         # places of the donors in the order of their dealt values, equal ones in random order
                np.put_along_axis(self.numbers, np.lexsort((rng.random(dealt.shape), dealt)), np.broadcast_to(np.arange(D) / D, dealt.shape), axis=1)
            self.listed, self.stratum = np.argsort(np.argsort(x, kind="stable"), kind="stable") / D, stratum.astype(np.float64)
            return

        codes = _canonical_row_codes(x)
        K = int(codes.max()) + 1 if D > 0 else 0
        _, strat_idx = np.unique(stratum, return_inverse=True)
        dealt_codes, b_orb = _stratified_code_perms(codes, strat_idx, sets, rng, sym_orbits=(K == self.q_dim + 1), alpha=alpha)
        self.few = (1.0 > alpha * b_orb) or (1.0 > alpha * (len(dealt_codes) + 1))
        if self.few:
            self.numbers = rng.standard_normal((sets, D, self.q_dim))
        else:
            self.numbers = np.empty(dealt_codes.shape, dtype=np.float64)
            np.put_along_axis(self.numbers, np.lexsort((rng.random(dealt_codes.shape), dealt_codes)), np.broadcast_to(np.arange(D) / D, dealt_codes.shape), axis=1)
        self.listed, self.stratum = np.argsort(np.argsort(codes, kind="stable"), kind="stable") / max(D, 1), strat_idx.astype(np.float64)

    def __call__(self, value: np.ndarray, present: np.ndarray) -> np.ndarray:
        """The values of the donors that are present as they are (first row), then in every reference set."""
        at = np.flatnonzero(present)
        if self.q_dim == 1:
            if self.few:
                return np.vstack([value, self.numbers[:, at]])
            source = np.argsort(self.stratum[at] + self.listed[at], kind="stable")
            to = np.argsort(self.stratum[at] + self.numbers[:, at], axis=1, kind="stable")
            out = np.empty((len(to) + 1, len(at)))
            out[0] = value
            np.put_along_axis(out[1:], to, np.broadcast_to(value[source], to.shape), axis=1)
            return out
        if self.few:
            return self.numbers[:, at, :]
        source = np.argsort(self.stratum[at] + self.listed[at], kind="stable")
        to = np.argsort(self.stratum[at] + self.numbers[:, at], axis=1, kind="stable")
        out = np.empty((len(to) + 1, len(at), value.shape[1]), dtype=np.float64)
        out[0] = value
        np.put_along_axis(out[1:], to[:, :, None], np.broadcast_to(value[source][None, :, :], out[1:].shape), axis=1)
        return out


class Table:
    """One community of cells: how its donors and genes vary, whatever their labels, and the contrast with its reference sets.

    C, profile, held: the counts, donors x genes, leaves x genes and leaves x donors. P, W: counts and squared deviations from the leaf's profile, per gene, over all cells of the community.
    order: a number for every gene by which they are put in order, so that sums over genes are the same to the last digit whatever their order in the table. sets is 0 if there is nothing to
    compare: too few donors, or donors that are the same.
    """

    def __init__(self, C: np.ndarray, profile: np.ndarray, held: np.ndarray, P: np.ndarray, W: np.ndarray, X0: np.ndarray, x: np.ndarray, references: References, order: np.ndarray, q_dim: int = 1):
        self.sets, self.genes, self.q_dim, T = 0, np.zeros(0, dtype=np.int64), int(q_dim), C.sum(axis=1)
        ok = T > 0
        D, C, T, X_, held = int(ok.sum()), C[ok], T[ok], X0[ok], held[:, ok]
        if self.q_dim == 1:
            x_ = x[ok] - X_ @ np.linalg.lstsq(X_, x[ok], rcond=None)[0]
            if D < 4 or np.linalg.norm(x_) <= 1e-8 * math.sqrt(D):
                return
            if np.square(x_).max() > 0.5 * np.square(x_).sum():
                return                                               # one donor is most of the contrast: nothing in the data tells a change from an unusual donor
            _, B = nuisance_basis(np.column_stack([np.ones(D), X_]), rtol=1e-10, full_matrices=True)  # what the nuisance design leaves
            nf, V = B.shape[1], references(x[ok], ok) @ B
            length = np.linalg.norm(V, axis=1)
            self.good = length > 1e-8 * math.sqrt(D)                 # sets with a contrast
            if nf < 3 or not self.good[0]:
                return
            V, length = V[self.good] / length[self.good, None], length[self.good]
        else:
            if D < self.q_dim + 3:
                return
            Q0, B = nuisance_basis(np.column_stack([np.ones(D), X_]), rtol=1e-10, full_matrices=True)
            nf = B.shape[1]
            if nf < self.q_dim + 2:
                return
            U0, s0_sv, _ = np.linalg.svd(B.T @ x[ok], full_matrices=False)
            if len(s0_sv) < self.q_dim or float(s0_sv[self.q_dim - 1]) <= 1e-8 * math.sqrt(D):
                return
            V0 = U0[:, :self.q_dim]
            h_0 = np.sum(Q0 * Q0, axis=1)
            h_t = np.sum((B @ V0) ** 2, axis=1)
            act_c = h_t > 1e-9
            if act_c.any() and float((h_t[act_c] / np.maximum(1.0 - h_0[act_c], 1e-12)).max()) > 0.90:
                return                                               # one donor dominates the contrast (e.g. singleton arm or extreme leverage > 0.90): abstain
            len2_0 = float(np.sum(s0_sv[:self.q_dim] ** 2)) / self.q_dim
            if references.few:
                Ms = np.einsum("di,sdq->siq", B, references(x[ok], ok))
                U_all, s_all, _ = np.linalg.svd(Ms, full_matrices=False)
                valid_r = (s_all.shape[1] >= self.q_dim) and (s_all[:, self.q_dim - 1] > 1e-8 * math.sqrt(D))
                self.good = np.r_[True, valid_r] if isinstance(valid_r, np.ndarray) else np.r_[True, np.zeros(len(Ms), dtype=bool)]
                V = np.concatenate([V0[None], U_all[self.good[1:], :, :self.q_dim]], axis=0)
                len2 = np.full(len(V), len2_0, dtype=np.float64)
            else:
                Ms = np.einsum("di,sdc->sic", B, references(x[ok], ok))
                U_all, s_all, _ = np.linalg.svd(Ms, full_matrices=False)
                self.good = (s_all[:, self.q_dim - 1] > 1e-8 * math.sqrt(D)) if s_all.shape[1] >= self.q_dim else np.zeros(len(Ms), dtype=bool)
                if not self.good[0]:
                    return
                V = U_all[self.good, :, :self.q_dim]
                len2 = np.sum(s_all[self.good, :self.q_dim] ** 2, axis=1) / self.q_dim
        depth, total, f = float(np.median(T)), float(P.sum()), np.float32
        p, c, reach = P / total, W / total * depth, T / depth        # profile; variance of a gene's count in a donor of that depth; depth of a donor in units of it
        some = np.flatnonzero((c > 1e-9 * p * depth) & (C[np.square(B).sum(axis=1) > 1e-9].max(axis=0, initial=0.0) > 0))      # seen in donors of which the design leaves something
        some, G = some[np.argsort(order[some], kind="stable")], len(some)
        if G < 2:
            return
        c, m, B32 = c[some], p[some] * depth, B.T.astype(f)
        there = held.sum(axis=1) > 0
        seen, profile, held = (C[:, some] / reach[:, None]).astype(f), profile[there][:, some], held[there]          # counts of the donors, for that depth, and of the leaves
        part = held / T                                              # of a donor's molecules that is in every leaf
        few = B.T @ ((np.eye(D) - part.T @ (held / held.sum(axis=1)[:, None])) / reach) @ B          # covariance of what is compared, from counting; that from differences between donors is 1
        noise, best = c * np.trace(few) / nf, np.argsort(-m, kind="stable")[:ENOUGH]
        # What a donor's own cells lead to expect: the profiles of their leaves. The profile of a leaf is that of its cells after what each donor makes more or less of has been taken out of them,
        # as far as counting does not explain it: a two-way fit of leaves and donors by turns. Else donors who have many cells in a leaf would be compared with themselves, the more so the more
        # the sides differ in abundance, and in genes of one leaf otherwise than in those of all. If the turns end early, less is left of the donors than is taken for granted: that is safe
        expected = lambda makes: depth * (part.T.astype(f) @ (profile / (held.astype(f) @ makes)))
        between = lambda own: max(variance_trend(np.square(B32 @ (seen[:, best] - own[:, best])).sum(axis=0, dtype=np.float64) / nf, noise[best], m[best] ** 2), 1e-12)
        own, chance = expected(np.ones((D, G), dtype=f)), (c / m / reach[:, None]).astype(f)         # chance: variance from counting per molecule that is expected
        b = between(own)
        for _ in range(20 if len(held) > 1 else 0):
            before, own = own, expected((seen * f(b) + chance) / (own * f(b) + chance))
            b = between(own)
            if (np.abs(own - before) <= 0.01 * m).all():
                break
        # donors differ by factors: beyond the level at which that outweighs counting in all of them, c x / (m reach) = 4 b x^2, genes are compared on the scale of the logarithm, on which
        # their variance does not depend on their level, below it as they are (Ahlmann-Eltze and Huber 2023); in units of counts at the gene's mean. Counting noise lowers the mean of a
        # logarithm, which is put right
        shift = c / m / (4 * b * float(reach.min()))
        seen += f(0.5) * chance * (own / (own + shift.astype(f)))
        seen, own = (np.log1p(np.multiply(a, (1 / shift).astype(f), out=a), out=a) for a in (seen, own))
        seen -= own
        Q = (B32 @ seen) * (m + shift).astype(f)
        spread = c + b * m * m
        for _ in range(100):
            # a shift that all genes of a donor have in common is no change of any: the donor's scale. Genes count by how little they vary themselves: where some rise all others fall in
            # proportion, and the shift is that of the many, not of the few that move (the likeliest one if the genes' deviations are Student's)
            shifts = Q @ (m / spread).astype(f) / float(m @ (m / spread))
            Q -= np.outer(shifts, m).astype(f)
            ss = np.square(Q).sum(axis=0, dtype=np.float64)
            b = variance_trend(ss / nf, noise, m * m, b)
            e = np.maximum(noise + b * m * m, 1e-300)
            differ = ss > nf * np.square(1e-5 * m)                   # more than rounding leaves: a gene that is the same in all donors tells nothing of how genes vary
            if differ.sum() < 2:
                return                                               # the donors are the same
            s0, d0 = variance_prior((ss / nf / e)[differ], float(nf))
            spread = np.maximum((d0 * s0 * e + ss) / (d0 + nf), noise)
            if np.abs(shifts).max() < 1e-4:                          # a hundredth of a per cent
                break
        over_genes = lambda w: ((Q * w.astype(f)) @ Q.T).astype(np.float64)
        weight = np.square(m / spread)
        K = over_genes(weight)                                       # how the donors resemble each other, over all genes
        mu, k2 = float(np.trace(K)) / nf, float((K * K).sum())       # shrunk towards its mean diagonal, the genes being the observations (Ledoit and Wolf 2004)
        uneven = k2 - nf * mu * mu
        rho = max(min(max(float(np.square(weight * ss).sum()) - k2 / G, 0.0) / uneven, 1.0) if uneven > 0 else 1.0, 1e-6)
        K_reg = (1 - rho) * K + rho * mu * np.eye(nf)
        # how much every donor varies, and what they are expected to have along a contrast. Here genes count by what is expected of their level, whatever they do themselves (a gene in which few
        # donors vary much would count less, and those donors with it), but none more than the largest of so many genes should
        even = np.minimum(1.0, fdtri(nf, d0, 1 - 1 / G) * s0 * nf * e / np.maximum(ss, 1e-300)) / e
        weight = even * m * m / e
        if references.few:                                           # directions drawn at random stand for the contrast if donors are alike: then none has a variance of its own
            each = np.ones(D)
        else:
            each = self.variances(over_genes(weight) - float(weight @ c) * few, B, 2 * float(np.square(weight) @ (noise * (2 * e - noise))), 2 * float(np.square(weight * ss).sum()) / float(weight @ ss) ** 2)
        among = (B.T * each) @ B
        apart = np.stack([c, b * m * m])
        self.genes, self.sets, self.G, self.d0, self.b = some, len(V), G, d0 * s0, b
        self.free, self.nu = float(nf - self.q_dim), d0 + nf - self.q_dim
        self.Q, self.ss, self.c, self.m = (a.astype(f) for a in (Q, ss, c, m))
        if self.q_dim == 1:
            square = lambda a, S: np.einsum("si,ij,sj->s", a, S, a, optimize=True)
            E = np.linalg.solve(K_reg, V.T).T
            E /= (E * V).sum(axis=1)[:, None]
            self.whole = square(V, over_genes(even)) / square(V, float(even @ c) * few + float(even @ (b * m * m)) * among)
            self.V, self.E = V.astype(f), E.astype(f)                # the effect is read off along K^-1 x and along x
            self.unit = f(length[0]) * self.m                        # what a change of one e-fold per unit does to a gene's mean
            varies = lambda a: np.column_stack([square(a, few), square(a, among)])            # variance of an effect per unit of either variance of a gene
            self.beyond, self.along, self.left = varies(E).astype(f), varies(V).astype(f), (np.array([np.trace(few), nf]) - varies(V)).astype(f)
            # how much is known about a change of every gene, for both readings: the same for all sets, or a set that knows little, which leaves likelihood ratios near 1, would look changed beside
            # sets that know enough to rule a change out. So it is read from all squares of the gene, and from the variance of an effect averaged over the sets
            usual = [(a.astype(np.float64) / np.square(length)[:, None]).mean(axis=0) for a in (self.beyond, self.along)]
        else:
            tr_quad = lambda A, S: np.einsum("siq,ij,sjq->s", A, S, A, optimize=True)
            Kinv_V = np.linalg.solve(K_reg, V.transpose(1, 0, 2).reshape(nf, len(V) * self.q_dim)).reshape(nf, len(V), self.q_dim).transpose(1, 0, 2)
            E = np.linalg.solve(np.einsum("siq,sir->sqr", V, Kinv_V), Kinv_V.transpose(0, 2, 1)).transpose(0, 2, 1)
            self.whole = tr_quad(V, over_genes(even)) / tr_quad(V, float(even @ c) * few + float(even @ (b * m * m)) * among)
            self.V, self.E, self.len_sqrt = V.astype(f), E.astype(f), np.sqrt(len2).astype(f)

            def prep(A):
                Af = np.einsum("siq,ij,sjr->sqr", A, few, A, optimize=True)
                Ab = np.einsum("siq,ij,sjr->sqr", A, among, A, optimize=True)
                W_s, mu_s = _simul_diag_batch(Af, Ab)
                return np.einsum("siq,sqr->sir", A, W_s).astype(f), W_s.astype(f), mu_s.astype(f), np.column_stack([np.einsum("sii->s", Af), np.einsum("sii->s", Ab)]) / self.q_dim

            self.EW, self.W_E, self.mu_E, tr_E = prep(E)
            self.VW, self.W_V, self.mu_V, tr_V = prep(V)
            self.left = (np.array([np.trace(few), float(nf)]) - self.q_dim * tr_V).astype(f)
            usual = [(a / len2[:, None]).mean(axis=0) for a in (tr_E, tr_V)]
        self.known = np.stack([m ** 2 / np.maximum(a @ apart * (self.d0 + nf * ss / (np.array([np.trace(few), nf]) @ apart)) / (d0 + nf), a[0] * c) for a in usual])

    @staticmethod
    def variances(K: np.ndarray, B: np.ndarray, chance: float, weak: float) -> np.ndarray:
        """Variance of every donor in units of their mean, read without the labels. What the nuisance design leaves of a donor, squared and summed over all genes (from K, without what counting
        adds), is a sum over the donors: the square of what is left of one along the other times the variance of the other (Rao 1970). These equations are solved for variances >= 0. Counting
        noise makes donors look different, too (chance: the variance that it gives to such a sum): they are taken to differ as far as is beyond that (James and Stein), and not at all if
        counting explains everything. Beforehand a variance is 1 +- 1, and so many genes know it to weak = 2 / genes: this decides where little is left of the donors."""
        G = B @ B.T
        M, own, left, D = np.square(G), np.diag(G), np.einsum("di,ij,dj->d", B, K, B), len(G)
        even, some = M.sum(axis=1), own > 1e-9 * own.max()           # nothing is left of a donor who is alone in a batch: it stays at 1
        level = left[some].sum() / even[some].sum()
        off = np.where(some, left - level * even, 0.0)
        differ, by_chance = float(np.square(off[some] / own[some]).sum()), chance * (some.sum() - 1)
        if level <= 0 or differ <= by_chance:
            return np.ones(D)
        root = np.linalg.cholesky(M + weak * np.eye(D))
        v = nnls(root.T, solve_triangular(root, even + weak + off * (1 - by_chance / differ) / level, lower=True))[0]
        denom = float(v @ own)
        if denom <= 1e-12 * float(own.sum()):
            return np.ones(D)
        v = v * (float(own.sum()) / denom)
        v_floor = min(max(float(weak), 1e-4), 0.05)
        v = np.maximum(v, v_floor)
        return v * (float(own.sum()) / float(v @ own))

    def read(self, j: slice, g: slice):
        """Effect of the contrast on genes g in sets j, in counts at the gene's mean, and what is known about it, 1 / its variance: beyond what donors differ in anyway, then as it is."""
        f, Q = np.float32, self.Q[:, g]
        apart, plain = np.stack([self.c[g], f(self.b) * self.m[g] ** 2]), self.V[j] @ Q       # variance of a gene from counting, and from differences between donors
        ratio = np.square(plain)
        np.maximum(np.subtract(self.ss[g], ratio, out=ratio), f(0), out=ratio)                # squares that are left
        ratio /= self.left[j] @ apart                                # over their expectation
        ratio *= f(self.free / self.nu)
        ratio += f(self.d0 / self.nu)
        for b, by in ((self.E[j] @ Q, self.beyond), (plain, self.along)):
            v = by[j] @ apart
            v *= ratio                                               # variance of the effect: moderated, and never less than counting alone
            yield b, np.reciprocal(np.maximum(v, by[j, :1] * apart[0], out=v), out=v)

    def _ratio_multi(self, j: slice, g: slice):
        """Moderated variance ratio for q >= 2 contrasts on genes g in sets j."""
        f, Q = np.float32, self.Q[:, g]
        apart = np.stack([self.c[g], f(self.b) * self.m[g] ** 2])
        plain = np.einsum("sir,ig->srg", self.V[j], Q)
        ratio = np.maximum(self.ss[g] - np.sum(plain * plain, axis=1), f(0))
        ratio /= self.left[j] @ apart
        ratio *= f(self.free / self.nu)
        ratio += f(self.d0 / self.nu)
        return ratio, apart

    def _changes_multi(self, j: slice):
        """Yield (Q_stat, beta_adj, var_w) for E then V after O(q)-invariant spatial-median shift removal."""
        f, Q, m = np.float32, self.Q, self.m
        ratio, apart = self._ratio_multi(j, slice(None))
        for A_raw, W_s, mu in ((self.E[j], self.W_E[j], self.mu_E[j]), (self.V[j], self.W_V[j], self.mu_V[j])):
            beta = np.einsum("sir,ig->srg", A_raw, Q)
            c_mu = apart[0][None, None, :] * mu[:, :, None]
            var_w = np.maximum(ratio[:, None, :] * (c_mu + apart[1][None, None, :]), c_mu)
            pos = var_w > f(1e-30)
            var_safe = np.maximum(var_w, f(1e-30))
            u = (beta / m[None, None, :]).astype(np.float64)
            w_g = np.sqrt(np.mean(np.where(pos, (m[None, None, :] ** 2) / var_safe, f(0)), axis=1)).astype(np.float64)
            beta_adj = beta - (_spatial_median_batch(u, w_g)[:, :, None].astype(f) * m[None, None, :])
            bw = np.einsum("skr,skg->srg", W_s, beta_adj)
            yield np.sum(np.where(pos, (bw * bw) / var_safe, f(0)), axis=1), beta_adj, var_w

    def rescaled(self, t2: np.ndarray, known: np.ndarray) -> np.ndarray:
        """Squared t (or q-DOF quadratic form Q) values, sets x genes, over their scale in every set, which is read from the bulk of the genes themselves (Efron 2004). If the donors of one side
        vary more than the others, all genes of the study have somewhat larger values than in a set that mixes the sides, and over thousands of genes that would be seen; and what donors have in
        common moves all genes of a set. A change moves some genes against the others, out of the bulk: so what is read is how many of the genes below the upper tenth of their law are below its
        median, every gene counting by what it can tell. The scale is taken out as far as it differs between the sets by more than its error (James and Stein)."""
        tells = 1 - 1 / (1 + known * SIZES[0])
        if self.q_dim == 1:
            law = lambda x: 2 * stdtr(self.nu, np.sqrt(x)) - 1
            middle, upper = np.square(stdtrit(self.nu, [0.75, 0.95]))
        else:
            q_d = self.q_dim
            law = lambda x: fdtr(q_d, self.nu, x / q_d)
            middle, upper = q_d * fdtri(q_d, self.nu, [0.5, 0.9])
        below = [np.maximum((t2 < np.float32(at)) @ tells.astype(np.float32) / tells.sum(), 0.5 / self.G) for at in (middle, upper)]
        logs = np.linspace(-3, 3, 1201)                              # of the scale
        share, expected = np.minimum(below[0] / below[1], 1.0), law(middle / np.exp(logs)) / law(upper / np.exp(logs))
        scale = np.interp(-share, -expected, logs)
        slope = np.interp(scale, logs, np.gradient(expected, logs))
        error = float(np.mean(share * (1 - share) / below[1] / np.maximum(np.square(slope), 1e-12))) * float(np.square(tells).sum()) / float(tells.sum()) ** 2
        varies = float(np.var(scale, ddof=1)) if len(scale) > 1 else 0.0
        t2 *= np.exp(-scale.mean() - max(1 - error / max(varies, 1e-300), 0.0) * (scale - scale.mean()))[:, None].astype(np.float32)
        return t2

    def statistics(self) -> np.ndarray:
        """For the study, then for every set (NaN if it has no contrast): do some genes stand out from the others, the sum over the genes of log(1 - share + share BF), averaged over the sizes
        that changes may have; and do all of them together move more than donors do, log of the squares that lie along the contrast, summed over the genes in units of their variances, over
        their expectation."""
        out, t2 = np.full((len(self.good), 2), np.nan), np.empty((self.sets, self.G), dtype=np.float32)
        step = max(TOGETHER // (self.sets * self.q_dim), 1)
        parts, known = [slice(g, g + step) for g in range(0, self.G, step)], self.known[0]
        if self.q_dim == 1:
            for g in parts:
                b, v = next(self.read(slice(None), g))
                b *= b
                np.multiply(b, v, out=t2[:, g])
        else:
            f = np.float32
            for g in parts:
                ratio, apart = self._ratio_multi(slice(None), g)
                bw = np.einsum("sir,ig->srg", self.EW, self.Q[:, g])
                c_mu = apart[0][None, None, :] * self.mu_E[:, :, None]
                v = np.maximum(ratio[:, None, :] * (c_mu + apart[1][None, None, :]), c_mu)
                t2[:, g] = np.sum(np.where(v > f(1e-30), (bw * bw) / np.maximum(v, f(1e-30)), f(0)), axis=1)
        self.rescaled(t2, known)
        each = [sum(sums(t2[:, g].copy(), known[g] * size, self.nu, self.G ** -0.5, self.q_dim) for g in parts) for size in SIZES]
        out[self.good, 0] = np.logaddexp.reduce(each) - math.log(len(SIZES))
        out[self.good, 1] = np.log(self.whole)
        return out

    def changes(self, j: slice):
        """Log fold-changes per unit of the contrast in sets j and what is known about them, for all genes, without the shift that all genes have in common: where some genes fall, the
        others rise in proportion. It is the median, weighted by precision."""
        for b, r in self.read(j, slice(None)):
            b, r = b / self.unit, r * self.unit ** 2
            order = np.argsort(b, axis=1)
            known = np.cumsum(np.take_along_axis(np.sqrt(r), order, axis=1), axis=1, dtype=np.float64)
            yield b - np.take_along_axis(b, np.take_along_axis(order, (known >= 0.5 * known[:, -1:]).argmax(axis=1)[:, None], axis=1), axis=1), r

    def size(self) -> float:
        """Standard deviation of the genes' log fold-changes in the study, noise taken out."""
        if self.q_dim == 1:
            b, r = (a[0].astype(np.float64) for a in list(self.changes(slice(1)))[1])
            return math.sqrt(variance_trend(np.square(b), 1 / r, np.ones(self.G)))
        _, beta_adj, var_w = list(self._changes_multi(slice(1)))[1]
        scale = float(self.len_sqrt[0]) * self.m.astype(np.float64)
        u2 = np.mean((beta_adj[0].astype(np.float64) / scale[None, :]) ** 2, axis=0)
        W_inv = np.linalg.inv(self.W_V[0].astype(np.float64))
        nv = (np.sum(W_inv * W_inv, axis=1) @ var_w[0].astype(np.float64)) / (self.q_dim * scale * scale)
        return math.sqrt(variance_trend(u2, nv, np.ones(self.G)))

    def likelihood(self, every: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """Log fold-change of every gene in the study (0 for multi-DOF omnibus), and its log likelihood ratio for a change, averaged over both ways to read the effect (contrast-row striped for bounded RAM)."""
        f, row, other = np.float32, np.cumsum(self.good) - 1, self.good.copy()
        if self.q_dim == 1:
            other[self.good] = np.abs(self.V @ self.V[0]) < 1 - 1e-4
            if not other.any():
                b0 = None
                for b, _ in self.changes(slice(1)):
                    b0 = b[0]
                return b0, None
            n_sets = self.sets if every else 1
            strip = max(1, (2 ** 19) // max(self.G, 1))
            s = np.full((n_sets, self.G), f(-np.inf), dtype=f)
            known_f = self.known.astype(f)
            b0 = None
            for s0 in range(0, n_sets, strip):
                s1 = min(s0 + strip, n_sets)
                for k_idx, (known, (b, r)) in enumerate(zip(known_f, self.changes(slice(s0, s1)))):
                    if s0 == 0:
                        b0 = b[0].copy()
                    t2 = b * b * r
                    lbf_k = log_bayes_factor(t2 / (t2 + f(self.nu)), f(1.0) + known * f(SIZES[0]), f(self.nu))
                    if k_idx == 0:
                        s[s0:s1] = lbf_k
                    else:
                        np.logaddexp(s[s0:s1], lbf_k, out=s[s0:s1])
            lfc_out = b0
        else:
            ov = np.einsum("sir,siq->srq", self.V, np.broadcast_to(self.V[0], self.V.shape))
            other[self.good] = np.sum(ov * ov, axis=(1, 2)) < self.q_dim - 1e-4
            lfc_out = np.zeros(self.G, dtype=f)
            if not other.any():
                return lfc_out, None
            n_sets = self.sets if every else 1
            strip = max(1, (2 ** 19) // max(self.G * self.q_dim, 1))
            s = np.full((n_sets, self.G), f(-np.inf), dtype=f)
            known_f = self.known.astype(f)
            for s0 in range(0, n_sets, strip):
                s1 = min(s0 + strip, n_sets)
                for k_idx, (known, (q2, _, _)) in enumerate(zip(known_f, self._changes_multi(slice(s0, s1)))):
                    lbf_k = log_bayes_factor(q2 / (q2 + f(self.nu)), f(1.0) + known * f(SIZES[0]), f(self.nu), self.q_dim)
                    if k_idx == 0:
                        s[s0:s1] = lbf_k
                    else:
                        np.logaddexp(s[s0:s1], lbf_k, out=s[s0:s1])
        row = np.where(other, row, np.resize(row[other], len(row)))[:len(row) if every else 1]
        row[0] = 0
        return lfc_out, s[row] - f(math.log(2))


def log_bayes_factor(z, q, nu: float, q_dof: int = 1):
    """log likelihood ratio of a change from z = Q / (nu + Q), Q = q F with (q, nu) degrees of freedom; q = 1 + variance of the change x information on it: how much wider the effect is spread."""
    return -0.5 * q_dof * np.log(q) - 0.5 * (nu + q_dof) * np.log(1 - z * (1 - 1 / q))


def sums(t2: np.ndarray, r: np.ndarray, nu: float, share: float, q_dof: int = 1) -> np.ndarray:
    """Sum of log(1 - share + share BF) over the genes, for every set, from squared t (or q-DOF Q) values (sets x genes, used up) and what is known of a change of every gene, r: its variance
    over that of its estimate. That is a smooth function of z = Q / (nu + Q), other than for the few genes far out: a polynomial in z, so the sums over genes are products of matrices."""
    f, q = np.float32, 1 + r
    near_q = NEAR ** 2 if q_dof == 1 else float(chdtri(q_dof, 2.0 * float(ndtr(-NEAR))))
    top = near_q / (nu + near_q)

    def each(z, q):
        y = log_bayes_factor(z, q, nu, q_dof) + math.log(share / (1 - share))
        return np.maximum(y, 0) + np.log(1 + np.exp(-np.abs(y))) + math.log1p(-share)
    A = POWERS @ each((NODES[:, None] + 1) / 2 * top, q)             # powers of w = 2 z / top - 1, genes
    out, w = np.full(len(t2), A[0].sum()), np.add(t2, f(nu))
    np.divide(t2, w, out=w)
    far = np.flatnonzero(w > f(top))
    if len(far):
        at, gene = np.divmod(far, len(r))
        out += np.bincount(at, each(w.ravel()[far].astype(np.float64), q[gene]) - A.sum(axis=0)[gene], len(t2))       # A.sum: the polynomial at w = 1
        w.ravel()[far] = f(top)
    w *= f(2 / top)
    w -= f(1)
    A, power = A.astype(f), t2
    power[:] = w
    for k in range(1, DEGREE + 1):
        out += power @ A[k]
        power *= w
    return out


def leaf_tables(X, leaf: np.ndarray, depth: np.ndarray, M: int, threads: int = 1, together: int = 2 ** 21) -> tuple[np.ndarray, np.ndarray]:
    """Per leaf and gene: counts P and squared deviations W of the cells from the leaf's profile (chunked CSR-SpMM for bounded RAM)."""
    P, W, cross, cells = np.zeros((M, X.shape[1])), np.zeros((M, X.shape[1])), np.zeros((M, X.shape[1])), np.argsort(leaf, kind="stable")
    begin = np.concatenate([[0], np.cumsum(np.bincount(leaf, minlength=M))])
    cell_nnz = np.diff(X.indptr)[cells]
    cum_nnz = np.concatenate([[0], np.cumsum(cell_nnz)])
    stored = cum_nnz[begin]

    def some(a, b):
        # Process leaves [a, b) in sub-windows of <= together nonzeros so oversized leaves never blow up RAM!
        if b - a == 1 and int(stored[b] - stored[a]) > together:
            lo, hi = int(begin[a]), int(begin[b])
            p_acc = np.zeros(X.shape[1], dtype=np.float64)
            c_acc = np.zeros(X.shape[1], dtype=np.float64)
            w_acc = np.zeros(X.shape[1], dtype=np.float64)
            pos = lo
            while pos < hi:
                nxt = int(np.searchsorted(cum_nnz, cum_nnz[pos] + together, side="right")) - 1
                nxt = min(max(nxt, pos + 1), hi)
                rows = cells[pos:nxt]
                part = X[rows].astype(np.float64)
                p_acc += np.asarray(part.sum(axis=0)).ravel()
                c_acc += np.asarray(depth[rows] @ part).ravel()
                part.data **= 2
                w_acc += np.asarray(part.sum(axis=0)).ravel()
                pos = nxt
            P[a], cross[a], W[a] = p_acc, c_acc, w_acc
            return
        rows = cells[begin[a]:begin[b]]
        part = X[rows].astype(np.float64)
        pick = lambda weight: sp.csr_matrix((weight, np.arange(len(rows)), begin[a:b + 1] - begin[a]), shape=(b - a, len(rows)))
        P[a:b], cross[a:b] = (pick(np.ones(len(rows))) @ part).toarray(), (pick(depth[rows]) @ part).toarray()
        part.data **= 2
        W[a:b] = (pick(np.ones(len(rows))) @ part).toarray()

    edge = [0]
    while edge[-1] < M:                                              # so many counts at a time, but whole leaves
        edge.append(max(int(np.searchsorted(stored, stored[edge[-1]] + together, side="right")) - 1, edge[-1] + 1))
    with worker_pool(threads) as pool:
        list(pool.map(some, edge[:-1], edge[1:]))
    p = P / np.maximum(P.sum(axis=1), 1e-300)[:, None]
    return P, np.maximum(W - 2 * p * cross + p * p * np.bincount(leaf, depth ** 2, M)[:, None], 0.0)


def lowest(cells: np.ndarray, start: np.ndarray, stop: np.ndarray, key: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Of every donor d the keep[d] cells with the lowest keys among cells[start[d]:stop[d]], one donor after the other."""
    return np.concatenate([cells[a:b] if k >= b - a else cells[a:b][np.argpartition(key[cells[a:b]], k - 1)[:k]] if k > 0 else cells[:0] for a, b, k in zip(start, stop, keep)])


def summed(X, group: np.ndarray, groups: int, rows: np.ndarray | None = None, presorted: bool = False):
    """Sums of the rows of X (or of those listed), group by group; sparse."""
    rows = np.arange(X.shape[0]) if rows is None else rows
    r_ord = rows if presorted else rows[np.argsort(group, kind="stable")]
    begin = np.concatenate([[0], np.cumsum(np.bincount(group, minlength=groups))])
    if isinstance(X, CompactCSR):
        sub = X.gather_csr(r_ord)
        return sp.csr_matrix((np.ones(len(r_ord), dtype=sub.dtype), np.arange(len(r_ord), dtype=sub.indices.dtype), begin.astype(sub.indptr.dtype)), shape=(groups, len(r_ord))) @ sub
    return sp.csr_matrix((np.ones(len(r_ord), dtype=X.dtype), r_ord.astype(X.indices.dtype), begin.astype(X.indptr.dtype)), shape=(groups, X.shape[0])) @ X       # types as in X, or X would be copied


class States:
    """The communities of a hierarchy of leaves (leaves first, then merges[t] joined as node M + t, the root left out) for one contrast x between donors, and its reference sets.
    X: counts, cells x genes, CSR. donor, leaf: of every cell. stays: which cells the leaves were made from (a mask, or all). seed, look: they decide what is left out where the sides of the
    contrast are brought to the same numbers of cells and molecules."""

    def __init__(self, X, donor: np.ndarray, leaf: np.ndarray, merges: np.ndarray, X0: np.ndarray, x: np.ndarray, references: References, seed: int, look: int = 0, threads: int = 1, stays=slice(None), q_dim: int = 1):
        D, M = len(x), len(merges) + 1
        self.X, self.X0, self.x, self.merges, self.threads, self.q_dim = X, X0, x, merges, threads, int(q_dim)
        self.depth = totals(X)
        self.count, self.first = np.ones(2 * M - 1, dtype=np.int64), np.zeros(2 * M - 1, dtype=np.int64)
        for t, (a, b) in enumerate(merges, start=M):
            self.count[t] = self.count[a] + self.count[b]
        for t in range(2 * M - 2, M - 1, -1):                        # leaves in the order of the tree: the leaves of a community, and its cells in every donor, are one stretch
            a, b = merges[t - M]
            self.first[a], self.first[b] = self.first[t], self.first[t] + self.count[a]
        self.place = self.first[leaf]
        code, among = np.where(self.depth > 0, donor.astype(np.int64) * M + self.place, D * M), np.full(len(donor), D * M)            # an empty cell is none
        among[stays] = code[stays]

        def sort(code):
            edge = np.concatenate([[0], np.cumsum(np.bincount(code, minlength=D * M)[:D * M])])
            return np.argsort(code, kind="stable"), np.column_stack([edge[:-1].reshape(D, M), edge[M::M]])
        self.cells = {True: sort(among), False: sort(code)}          # fair or not, see table
        self.P, self.W = leaf_tables(X, self.place, self.depth, M, threads)
        self.references, self.sets = references, len(references.numbers)
        cells, self.genes = lots(X, threads)
        self.key = anew(cells, seed, look)
        self._row_nnz = np.diff(X.indptr)

    def table(self, v: int, fair: bool = True, references: References | None = None) -> Table:
        """The counts of community v; fair: of the cells that the leaves were made from, after both sides of the contrast have been brought to the same distributions of cells and counts per
        donor; else of all."""
        first, L, D, G = int(self.first[v]), int(self.count[v]), len(self.x), self.X.shape[1]
        cells, edge = self.cells[fair]
        start, stop = edge[:, first], edge[:, first + L]
        keep, here, share = stop - start, stop > start, np.ones(D)
        if fair:
            keep[here] = np.clip(np.rint(alike(keep[here], self.x[here], self.X0[here])), 1, keep[here]).astype(np.int64)
        rows, who = lowest(cells, start, stop, self.key, keep), np.repeat(np.arange(D), keep)
        if fair:                                                     # molecules
            T = np.bincount(who, self.depth[rows], D)
            some = T > 0
            share[some] = np.minimum(alike(T[some], self.x[some], self.X0[some]) / T[some], 1.0)
        C, where = np.zeros((D, G)), self.place[rows] - first
        win_cap = 2 ** 21
        row_nnz = self._row_nnz
        if not fair:
            # Unthinned full-community fast path (genes()): profile == self.P[first:first+L], stream donor sums directly into C!
            profile = self.P[first : first + L].astype(np.float32)
            held = np.bincount(where * D + who, self.depth[rows], L * D).reshape(L, D)
            if len(rows) > 0:
                c_nnz = row_nnz[rows]
                cum = np.concatenate([[0], np.cumsum(c_nnz)])
                pos = 0
                n_r = len(rows)
                while pos < n_r:
                    nxt = int(np.searchsorted(cum, cum[pos] + win_cap, side="right")) - 1
                    nxt = min(max(nxt, pos + 1), n_r)
                    Y = summed(self.X, who[pos:nxt], D, rows[pos:nxt], presorted=True)
                    Y.data = Y.data.astype(np.float64, copy=False)
                    for d_i in np.flatnonzero(np.diff(Y.indptr) > 0):
                        y0, y1 = int(Y.indptr[d_i]), int(Y.indptr[d_i + 1])
                        C[d_i, Y.indices[y0:y1]] += Y.data[y0:y1]
                    pos = nxt
            leaves = slice(first, first + L)
            return Table(C, profile, held, self.P[leaves].sum(axis=0), self.W[leaves].sum(axis=0), self.X0, self.x, self.references if references is None else references, self.genes, q_dim=self.q_dim)

        profile, held = np.zeros((L, G), dtype=np.float32), np.zeros((L, D))
        thin_any = share.min() < 1.0
        for a in range(0, L, 8):                                     # so many leaves at a time: windowed <= 2^21 nnz, direct into C!
            now, l = (where >= a) & (where < a + 8), min(8, L - a)
            r_now = rows[now]
            if len(r_now) == 0:
                continue
            both = (where[now] - a) * D + who[now]
            ord_b = np.argsort(both, kind="stable")
            b_sorted = both[ord_b]
            r_sorted = r_now[ord_b]
            g_counts = np.bincount(b_sorted, minlength=l * D)
            g_starts = np.concatenate([[0], np.cumsum(g_counts)])
            active_g = np.flatnonzero(g_counts > 0)
            if len(active_g) == 0:
                continue
            cell_nnz = row_nnz[r_sorted]
            cum_nnz = np.concatenate([[0], np.cumsum(cell_nnz)])
            g_nnz = cum_nnz[g_starts[active_g + 1]] - cum_nnz[g_starts[active_g]]
            block_P = np.zeros((l, G), dtype=np.float64)

            p_idx = 0
            n_act = len(active_g)
            while p_idx < n_act:
                w_end = p_idx + 1
                w_sum = int(g_nnz[p_idx])
                while w_end < n_act and w_sum + int(g_nnz[w_end]) <= win_cap:
                    w_sum += int(g_nnz[w_end])
                    w_end += 1
                wg = active_g[p_idx:w_end]
                p_idx = w_end

                if len(wg) == 1 and w_sum > win_cap:
                    gid = int(wg[0])
                    lo, hi = int(g_starts[gid]), int(g_starts[gid + 1])
                    lf_loc, dn_loc = divmod(gid, D)
                    acc = np.zeros(G, dtype=np.float64)
                    pos = lo
                    while pos < hi:
                        nxt = int(np.searchsorted(cum_nnz, cum_nnz[pos] + win_cap, side="right")) - 1
                        nxt = min(max(nxt, pos + 1), hi)
                        sub = self.X[r_sorted[pos:nxt]].astype(np.float64)
                        acc += np.asarray(sub.sum(axis=0)).ravel()
                        pos = nxt
                    nz_c = np.flatnonzero(acc)
                    if len(nz_c) > 0:
                        vals = acc[nz_c]
                        if thin_any and share[dn_loc] < 1.0 - 1e-9:
                            num_g = np.sum(self.key[r_sorted[lo:hi]], dtype=np.uint64)
                            h_g = mixed(np.array([num_g], dtype=np.uint64))[0]
                            vals = kept(vals, np.full(len(nz_c), share[dn_loc]), uniform(h_g, self.genes[nz_c]))
                        held[a + lf_loc, dn_loc] = float(vals.sum())
                        C[dn_loc, nz_c] += vals
                        block_P[lf_loc, nz_c] += vals
                    continue

                s_lo, s_hi = int(g_starts[wg[0]]), int(g_starts[wg[-1] + 1])
                if len(wg) == (int(wg[-1]) - int(wg[0]) + 1):
                    w_rows = r_sorted[s_lo:s_hi]
                    w_grp = b_sorted[s_lo:s_hi] - int(wg[0])
                    n_wg = len(wg)
                    wg_ids = wg
                else:
                    parts_r = [r_sorted[g_starts[g]:g_starts[g + 1]] for g in wg]
                    w_rows = np.concatenate(parts_r)
                    w_grp = np.repeat(np.arange(len(wg), dtype=np.int64), g_counts[wg])
                    n_wg = len(wg)
                    wg_ids = wg
                Y = summed(self.X, w_grp, n_wg, w_rows, presorted=True)
                Y.data = Y.data.astype(np.float64)
                if thin_any:
                    numbers = np.zeros(n_wg, dtype=np.uint64)
                    np.add.at(numbers, w_grp, self.key[w_rows])
                    row_i = np.repeat(np.arange(n_wg), np.diff(Y.indptr))
                    p_w = share[wg_ids % D][row_i]
                    cut = np.flatnonzero(p_w < 1.0 - 1e-9)
                    if len(cut) > 0:
                        Y.data[cut] = kept(Y.data[cut], p_w[cut], uniform(mixed(numbers)[row_i[cut]], self.genes[Y.indices[cut]]))
                rs_y = np.asarray(Y.sum(axis=1)).ravel()
                lf_ids, dn_ids = np.divmod(wg_ids, D)
                held[a + lf_ids, dn_ids] = rs_y
                if Y.nnz > 0:
                    yc = summed(Y, dn_ids, D)
                    for d_i in np.flatnonzero(np.diff(yc.indptr) > 0):
                        y0, y1 = int(yc.indptr[d_i]), int(yc.indptr[d_i + 1])
                        C[d_i, yc.indices[y0:y1]] += yc.data[y0:y1]
                    yp = summed(Y, lf_ids, l)
                    for l_i in np.flatnonzero(np.diff(yp.indptr) > 0):
                        y0, y1 = int(yp.indptr[l_i]), int(yp.indptr[l_i + 1])
                        block_P[l_i, yp.indices[y0:y1]] += yp.data[y0:y1]
            profile[a:a + l] = block_P.astype(np.float32)
        leaves = slice(first, first + L)
        return Table(C, profile, held, self.P[leaves].sum(axis=0), self.W[leaves].sum(axis=0), self.X0, self.x, self.references if references is None else references, self.genes, q_dim=self.q_dim)

    def statistics(self) -> tuple[np.ndarray, np.ndarray]:
        """(1 + sets, nodes, questions), the study first, NaN where a community, or a set in it, cannot be tested; and the size of the change in every community of the study."""
        nodes = max(2 * len(self.merges), 1)
        out, size = np.full((1 + self.sets, nodes, 2), np.nan), np.zeros(nodes)

        def one(v):
            t = self.table(v)
            if t.sets:
                out[:, v], size[v] = t.statistics(), t.size()

        # Memory-budget concurrent Table builders (<= 512 MB live dense tables -> full threads on medium cohorts, bounded HWM on 1.26M!)
        _live_s = max(1, min(self.threads, (512 * 1024 * 1024) // max(len(self.x) * self.X.shape[1] * 8, 1)))
        with worker_pool(_live_s) as pool:
            for _ in bounded_map(pool, _live_s, one, range(nodes)):
                pass
        return out, size


def shares(s: np.ndarray) -> np.ndarray:
    """Share of the genes that changed in each of several communities, by maximum likelihood from their log likelihood ratios (communities x genes): a gene changed in one of them or in none.
    Shares that fade away are left out of the sums, and taken up again if they should grow in the end."""
    ratio, w, G = np.exp(np.minimum(s, 60), dtype=np.float32), np.full(len(s), 0.5 / len(s)), s.shape[1]
    use, now = np.arange(len(s)), ratio
    for _ in range(10000):
        rest = 1.0 / np.maximum(max(1.0 - float(w.sum()), 0.0) + w[use].astype(np.float32) @ now, 1e-30)
        gain = now @ rest / G                                        # 1 for every share above 0 where the likelihood is highest, and at most 1 for the others
        done, w[use] = np.abs(gain - 1) @ w[use] < 0.01 / G, w[use] * gain                            # a hundredth of a gene moves
        fade = (w[use] < 0.01 / G) & (gain < 1)
        if fade.any():
            w[use[fade]] = 0
            use = use[~fade]
            now = ratio[use]
        if done:
            grow = np.flatnonzero((w == 0) & (ratio @ rest / G > 1 + 1e-3))
            if not len(grow):
                break
            w[grow], use = 0.02 / G, np.union1d(use, grow)
            now = ratio[use]
    return w


def evidence(T: np.ndarray) -> np.ndarray:
    """Log evidence for a change, (1 + sets, nodes), from the statistics of communities, (1 + sets, nodes, questions): the study, then its reference sets.

    Every statistic is measured against those of all other dealings in its community. How far out such a value is, is read from all other dealings in all communities together, the upper
    tenth of their law taken as exponential. So the study is judged by the sets as each of them is by the others and the study, and if nothing changed all of them are alike. A p-value
    counts as evidence by the average over all power calibrators, the integral of k p^(k-1) over k in (0, 1) (Vovk and Sellke): its mean is 1 if nothing changed, whatever a change would
    look like. So the evidence is the mean over both questions.
    """
    known, total = np.isfinite(T), np.full(T.shape[:2], -np.inf)
    T = np.where(known, T, 0.0)
    n = np.maximum(known.sum(axis=0) - 1, 1)                         # others
    mean = T.sum(axis=0) / (n + 1)
    away = (T - mean) * known
    spread = np.sqrt(np.maximum(np.square(away).sum(axis=0) - np.square(away) * (n + 1) / n, 0.0) / n)         # of the others about their own mean
    ok = known & (spread > 1e-6 * np.maximum(np.abs(mean), 1e-3))
    z = np.where(ok, np.clip(away * (n + 1) / n / np.where(ok, spread, 1.0), -1e9, 1e9), -np.inf)
    for k in range(T.shape[2]):
        row, use = z[:, :, k], ok[:, :, k]
        law, others = np.sort(row[use]), (use.sum() - use.sum(axis=1))[:, None]
        if len(law) == 0:
            continue
        start = law[int(0.9 * len(law))]                             # of the tail
        above = len(law) - np.searchsorted(law, row) - np.stack([len(r) - np.searchsorted(np.sort(r), r) for r in row])        # values of the others that are not lower
        excess = np.maximum(np.where(use, row, start) - start, 0.0)
        beyond, far = (a.sum() - a.sum(axis=1)[:, None] for a in (excess > 0, excess))                                         # number and sum of theirs in the tail
        with np.errstate(divide="ignore", invalid="ignore"):
            log_p = np.where((excess > 0) & (beyond > 0), np.log(beyond / others) - excess * beyond / far, np.log((above + 1) / (others + 1)))
        total = np.logaddexp(total, np.where(use, calibrated(log_p), 0.0))
    return total - math.log(T.shape[2])


def calibrated(log_p: np.ndarray) -> np.ndarray:
    """log of (1 - p + p log p) / (p log(p)^2)."""
    near = log_p > -1e-3
    q = np.where(near, -1.0, log_p)
    return np.where(near, -math.log(2.0), np.log(-np.expm1(q) + np.exp(q) * q) - q - 2 * np.log(-q))


def shared_noise(merges: np.ndarray, stop: np.ndarray, lbf: np.ndarray) -> np.ndarray:
    """Power <= 1 of the evidence "look inside t" for every merge t = (a, b): both parts rest on the same donors, so together they are worth less than their product. Read from the
    variances over the sets, (Var W_a + Var W_b) / Var(W_a + W_b), W the log evidence at and below a node as in resolution_posterior."""
    M, p = len(merges) + 1, lone_share(len(merges) + 1)[0]
    W, power = np.logaddexp(math.log1p(-p), math.log(p) + lbf), np.ones(M - 1)
    with np.errstate(divide="ignore"):
        here, below = np.log(stop), np.log1p(-stop)
    for t, (a, b) in enumerate(merges, start=M):
        both = W[:, a] + W[:, b]
        spread = float(both.var())
        if spread > 0:
            power[t - M] = min(float(W[:, a].var() + W[:, b].var()) / spread, 1.0)
        if t < 2 * M - 2:
            W[:, t] = np.logaddexp(here[t] + W[:, t], below[t] + power[t - M] * both)
    return power


def in_rows(X):
    """The counts, cells x genes, canonical, without stored zeros, and wide enough to sum without overflow (CompactCSR for backed inputs)."""
    if isinstance(X, CompactCSR):
        return X
    copied = False
    if not sp.issparse(X) and not isinstance(X, np.ndarray):         # backed on disk -> single-pass 1-byte CompactCSR!
        packed, is_nc, _ = CompactCSR.ingest_backed(X)
        if not is_nc and packed is not None:
            return packed
        X = sp.vstack([sp.csr_matrix(X[i:i + 2 ** 14]) for i in range(0, X.shape[0], 2 ** 14)], format="csr")
        copied = True
    elif not sp.isspmatrix_csr(X):
        X = sp.csr_matrix(X)
        copied = True

    def twice(part):
        n = part.nnz
        part.sum_duplicates()
        return part.nnz < n
    if not X.has_canonical_format and any(twice(X[i:i + 2 ** 14]) for i in range(0, X.shape[0], 2 ** 14)):       # a gene twice in a cell
        if not copied:
            X = X.copy()
            copied = True
        X.sum_duplicates()
    if np.count_nonzero(X.data) < X.nnz:                             # zeros in so many words
        if not copied:
            X = X.copy()
            copied = True
        X.eliminate_zeros()
    if np.issubdtype(X.dtype, np.integer):
        need_i64 = X.nnz > 0 and float(X.data.max()) * max(X.shape[0], 1) > float(np.iinfo(np.int32).max)
        if need_i64 and X.dtype.itemsize < 8:
            X = X.astype(np.int64, copy=True)
        elif X.dtype.itemsize < 4:
            X = X.astype(np.int32, copy=True)
    if X.indices.dtype == np.int64 and X.shape[1] < np.iinfo(np.int32).max:
        X = sp.csr_matrix((X.data, X.indices.astype(np.int32, copy=False), X.indptr), shape=X.shape)
    if not X.has_sorted_indices:
        if not copied:
            X = X.copy()
            copied = True
        X.sort_indices()
    return X


@dataclass
class StateChanges:
    """Changes of expression for a contrast with one or more degrees of freedom. Effects are log2 fold-changes per unit of the covariate (0 for multi-DOF omnibus; size is RMS log2 FC)."""
    p: np.ndarray                    # (leaves,) share of reference sets in which some leaf is at least as surely changed (family-wise)
    doubt: np.ndarray                # (leaves,) probability that the leaf's expression did not change, averaged over all resolutions of the hierarchy
    size: np.ndarray                 # (leaves,) expected standard deviation of the genes' fold-changes
    community: np.ndarray            # (leaves,) the community with the strongest evidence among those that hold the leaf; -1 if none of its cells is called
    communities: pd.DataFrame        # one row for each of these communities, and for those that genes are named for
    holds: np.ndarray                # (rows of communities, leaves) which leaves they are made of
    genes: pd.DataFrame              # one row for every gene that could be tested, for the community where it most probably changed; more if it changed in others apart from that one
    sets: int                        # number of reference sets


@dataclass
class Look:
    """What was found about the study with the cells and counts of one look. Of every community: the log evidence for a change (lbf) and its size; of every leaf: p, the share of reference
    sets in which some leaf is at least as surely changed (family-wise); the doubt, which is the probability that nothing changed there; and the size to be expected. The last two are
    averaged over all resolutions of the hierarchy."""
    states: States
    parent: np.ndarray
    lbf: np.ndarray
    size: np.ndarray
    p: np.ndarray
    doubt: np.ndarray
    expected: np.ndarray


class StateTest:
    """Which populations changed their expression with column(s) target of the design X (samples x columns), and which genes did. counts: cells x genes, donor: sample of every cell; both only
    to put the samples in an order. Cells are looked at once, or several times if molecules have to be left out at random (fulcrum.depth): then each look has populations of its own."""

    def __init__(self, counts, donor: np.ndarray, X: np.ndarray, target: int | list[int], strata: np.ndarray | None = None, sample_blocks: np.ndarray | None = None, alpha: float = 0.05, seed: int = 0, looks: int = 1):
        tcols = [int(target)] if isinstance(target, (int, np.integer)) else [int(c) for c in target]
        self.q_dim = len(tcols)
        donor = np.asarray(donor)
        x = X[:, tcols[0]].astype(np.float64) if self.q_dim == 1 else X[:, tcols].astype(np.float64)
        order_of = lambda donor, n: np.lexsort((np.bincount(donor, totals(counts), n), np.bincount(donor, minlength=n)))       # nothing depends on what donors, arms, strata or blocks are called
        rank = np.argsort(order_of(donor, len(x)))
        codes = lambda a: np.unique([rank[np.asarray(a) == v].min() for v in a], return_inverse=True)[1]
        self.alpha, self.seed = alpha, seed
        X0 = np.delete(X, tcols, axis=1).astype(np.float64)
        if self.q_dim == 1:
            self.per_unit = math.log2(math.e) / max(float(np.ptp(x)), 1e-300)
            x = x / max(float(np.ptp(x)), 1e-300)
        else:
            self.per_unit = math.log2(math.e)
        stratum, of_sample = np.zeros(len(x)) if strata is None else codes(strata), np.arange(len(x))
        if sample_blocks is not None:
            block = codes(sample_blocks)
            Z = (block == np.arange(block.max() + 1)[:, None]).astype(np.float64)
            Xa_chk = x[:, None] if x.ndim == 1 else x
            if all(np.all(np.ptp(Xa_chk[z > 0], axis=0) == 0) for z in Z):  # a contrast between blocks: the samples of a block are one donor
                stratum = stratum[Z.argmax(axis=1)] if all(np.ptp(stratum[z > 0]) == 0 for z in Z) else np.zeros(len(Z))
                Z /= Z.sum(axis=1, keepdims=True)
                of_sample, x, X0 = block, Z @ x, Z @ X0
            else:                                                    # one within blocks: what a block has in common is no change, and samples change places within their block
                X0, stratum = np.column_stack([X0, Z.T]), block
        donor = of_sample[donor]
        order = order_of(donor, len(x))
        x_ord = x[order] if self.q_dim == 1 else _canonical_target_matrix(x[order])
        self.donor, self.x, self.X0 = np.argsort(order)[of_sample], x_ord, X0[order]
        self._stratum_ord, self._looks = stratum[order], looks
        self.references = [
            References(self.x, self._stratum_ord, alpha, np.random.default_rng([seed, look]), looks)
            if self.q_dim == 1
            else References(self.x, self._stratum_ord, alpha, np.random.default_rng([seed, look]), looks, q_dim=self.q_dim)
            for look in range(looks)
        ]
        if self.references[0].few:
            warnings.warn("The labels can be dealt out in fewer than 1 / alpha different ways, too few for a test by relabelling: the test of expression is calibrated by random orthogonal "
                          "rotations of what the design leaves of the donors, which takes donors to be alike and their differences to be normally distributed.", UserWarning, stacklevel=3)

    def look(self, counts, leaf: np.ndarray, qm, number: int = 0, stays=slice(None)) -> Look:
        """leaf: of every cell of counts, the hierarchy of the leaves: that of qm. stays: the cells from which the leaves were made."""
        M, merges, parent, stop = len(qm.leaf_masses), np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64), None
        if M > 1:
            merges, heights = overlap_tree(np.asarray(qm.gram_leaves, dtype=np.float64), np.asarray(qm.leaf_centroids, dtype=np.float64), np.asarray(qm.leaf_iso_vars, dtype=np.float64))
            parent, stop = stopping_prior(merges, heights)
        states = States(in_rows(counts), self.donor[np.asarray(qm.donor_codes)], np.asarray(leaf), merges, self.X0, self.x, self.references[number], self.seed, number, _cpu_worker_budget(), stays, q_dim=self.q_dim)
        T, size = states.statistics()
        lbf = evidence(T)
        if M == 1:                                                   # one population
            doubt = expit(-lbf)
            expected = size * (1 - doubt)
        else:
            power = np.broadcast_to(shared_noise(merges, stop, lbf), (len(lbf), M - 1))
            expected, doubt = resolution_posterior(merges, parent, stop, power, lbf, np.broadcast_to(size, lbf.shape), lone_share(M))
        p = (1 + np.sum(doubt[1:].min(axis=1)[:, None] <= doubt[0] * (1 + 1e-9), axis=0)) / len(doubt)
        return Look(states, parent, lbf[0], size, p, doubt[0], expected[0])

    def result(self, look: Look, qm, p: np.ndarray) -> StateChanges:
        """What is reported of a look with the leaves of qm. p: of every cell."""
        M, states, lbf, leaf, called = len(qm.leaf_masses), look.states, look.lbf, qm.cell_leaf_hard, p <= self.alpha
        strongest = np.arange(len(lbf))
        for v in range(len(look.parent) - 1, -1, -1):                # from the top down: the best community at or above every node
            above = strongest[look.parent[v]] if look.parent[v] < len(look.parent) else v
            strongest[v] = above if lbf[above] > lbf[v] else v
        cells, hits = np.bincount(leaf, minlength=M), np.bincount(leaf[called], minlength=M)
        community = np.where(hits > 0, strongest[:M], -1)
        inside = lambda v: (states.first[:M] >= states.first[v]) & (states.first[:M] < states.first[v] + states.count[v])
        genes = self.genes(look, np.array([hits[inside(v)].any() for v in range(len(lbf))]), np.unique(community[community >= 0]))
        found = [int(v) for v in np.unique(np.concatenate([community[community >= 0], genes["community"].to_numpy()]))]
        within = [inside(v) for v in found]
        table = pd.DataFrame({
            "community": np.array(found, dtype=np.int64),
            "n_leaves": np.array([int(w.sum()) for w in within], dtype=np.int64),
            "n_cells": np.array([int(cells[w].sum()) for w in within], dtype=np.int64),
            "n_cells_called": np.array([int(hits[w].sum()) for w in within], dtype=np.int64),
            "evidence": np.array([float(lbf[v]) for v in found]),
            "p": np.array([float(p[called & w[leaf]].min()) for w in within]),
            "size": np.array([float(look.size[v]) * self.per_unit for v in found]),
            "n_genes": np.array([int(((genes["community"] == v) & (genes["fdr"] <= self.alpha)).sum()) for v in found], dtype=np.int64),
        })
        return StateChanges(look.p, look.doubt, look.expected * self.per_unit, community, table, np.reshape(within, (len(found), M)).astype(bool), genes, states.sets)

    def genes(self, look: Look, called: np.ndarray, strongest: np.ndarray) -> pd.DataFrame:
        """Which genes changed, and where. A gene changed in one community or in none; how many did in each is read from all genes, so nothing is paid for looking at many communities if only
        one has changed. A gene has odds to have changed, the sum over the communities of their share of the genes times the likelihood ratio of the gene there. It is named for the community
        that gives the largest part, and judged by the genes that the reference sets would name for the same one, so that each has a false discovery rate of its own. called: communities that
        hold a called cell; strongest: those with the strongest evidence for any of them."""
        states, G, M = look.states, look.states.X.shape[1], len(look.states.merges) + 1
        prior = lone_share(M)[0] if M > 1 else 0.5
        nodes = np.union1d(np.flatnonzero(called & (look.lbf > math.log(1 / prior - 1))), strongest).astype(np.int64)            # rather changed than not
        lfc, alone, tested = (np.zeros((len(nodes), G), dtype=a) for a in (np.float32, np.float32, bool))

        empty_df = pd.DataFrame({
            "community": np.empty(0, dtype=np.int64),
            "gene": np.empty(0, dtype=np.int64),
            "lfc": np.empty(0, dtype=np.float64),
            "evidence": np.empty(0, dtype=np.float64),
            "fdr": np.empty(0, dtype=np.float64),
        })
        if not len(nodes):
            return empty_df
        q_d = getattr(self, "q_dim", 1)
        gene_refs = (
            (References(self.x, self._stratum_ord, self.alpha, np.random.default_rng([self.seed, getattr(self, "_looks", 1)]), looks=1)
             if q_d == 1 else
             References(self.x, self._stratum_ord, self.alpha, np.random.default_rng([self.seed, getattr(self, "_looks", 1)]), looks=1, q_dim=q_d))
            if getattr(self, "_looks", 1) > 1
            else states.references
        )
        gene_sets = len(gene_refs.numbers)

        def judged(i, every):
            t = states.table(nodes[i], fair=False, references=gene_refs)
            return i, t.genes, *(t.likelihood(every) if t.sets else (None, None))

        def results(which, every, live: int | None = None):
            cap = states.threads if live is None else max(1, min(states.threads, int(live)))
            with worker_pool(cap) as pool:
                for r in bounded_map(pool, cap, lambda i: judged(i, every), which):
                    if r[3] is not None:
                        yield r

        for i, g, b, s in results(np.arange(len(nodes)), False):
            lfc[i, g], alone[i, g], tested[i, g] = b, s[0], True
        ok_nodes = np.flatnonzero(tested.any(axis=1))
        some = np.flatnonzero(tested.any(axis=0))
        if not len(ok_nodes) or not len(some):
            return empty_df
        nodes, lfc, alone, tested = nodes[ok_nodes], lfc[ok_nodes], alone[ok_nodes], tested[ok_nodes]
        share = shares(alone[:, some])
        if float(share.max()) <= 0.0:
            return empty_df
        keep = np.flatnonzero((share * len(some) >= 1) | (share == share.max()))                      # one gene at least is expected to have changed there
        some = some[tested[keep][:, some].any(axis=0)]
        if not len(some):
            return empty_df
        share = share[keep].astype(np.float32)
        pos = {int(idx): k for k, idx in enumerate(keep)}
        odds, best, at = (np.zeros((1 + gene_sets, len(some)), dtype=a) for a in (np.float32, np.float32, np.int16))
        # Memory-budget concurrent every=True contrast tensors (~256 MB cap -> parallel on medium cohorts, bounded on 1.26M!)
        _live_g = max(1, min(states.threads, (256 * 1024 * 1024) // max((1 + gene_sets) * len(some) * 4, 1)))
        for i, g, _, s in results(keep, True, live=_live_g):
            k = pos[int(i)]
            part, j = share[k] * np.exp(np.minimum(s, 60)), np.searchsorted(some, g)
            odds += share[k]
            odds[:, j] += part - share[k]
            higher = part > best[:, j]
            best[:, j], at[:, j] = np.where(higher, part, best[:, j]), np.where(higher, k, at[:, j])
        own = np.where(tested[keep][:, some], share[:, None] * np.exp(np.minimum(alone[keep][:, some], 60)), 0)
        begin, end, rows = states.first[nodes[keep]], (states.first + states.count)[nodes[keep]], []
        for k in range(len(keep)):
            mine, null = np.flatnonzero(at[0] == k), np.sort(odds[1:][at[1:] == k])
            mine = mine[np.argsort(-odds[0, mine], kind="stable")]
            false = (len(null) - np.searchsorted(null, odds[0, mine]) + 1) / gene_sets
            q = np.minimum(np.minimum.accumulate((false / np.arange(1, len(mine) + 1))[::-1])[::-1], 1.0)
            # genes that changed here, too, and more surely in another community apart from this one
            meets = (begin < end[k]) & (begin[k] < end)
            more = np.flatnonzero((at[0] != k) & (own[k] >= odds[0, mine[q <= self.alpha]].min(initial=np.inf)) & ~(own[meets] > own[k]).any(axis=0))
            g, score = np.concatenate([mine, more]), np.concatenate([odds[0, mine], own[k, more]])
            if not len(g):
                continue
            table = {"community": nodes[keep[k]], "gene": some[g], "lfc": lfc[keep[k], some[g]] * self.per_unit,
                     "evidence": np.log(np.maximum(score, 1e-300)) - math.log(max(1.0 - float(share.sum()), 1.0 / len(some))),
                     "fdr": np.concatenate([q, q[np.searchsorted(-odds[0, mine], -own[k, more])]])}
            rows.append(pd.DataFrame(table).sort_values("evidence", ascending=False, kind="stable"))
        return pd.concat(rows, ignore_index=True) if rows else empty_df
