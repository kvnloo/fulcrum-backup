"""Populations of cells: leaves of a tree, and the hierarchy in which they join.

A node is split along one of its widest axes if two normal densities describe its cells better than one, by Schwarz's criterion. Where exactly a tree splits hangs on chance: leave out a cell, and
many leaves come out otherwise. So no tree is relied on. Many are grown, each of the same cells with other random weights (Rubin's Bayesian bootstrap), and whatever is said about a cell is
said by all of them together.

All nodes of a level are split at once. All that the test needs of a node is a histogram along an axis whose unit is the node's own standard deviation, so that one grid serves all nodes, and
the fits of all nodes, axes and starting points are operations on one array.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import blas as _blas
import scipy.sparse as sp

from .gauge import compute_heat_trace_weights
from .glmm import smyth_eb_shrink
from .hierarchy import overlap_tree
from .quantize import worker_pool

AXES = 3                         # of a node that are looked at, the widest
REACH, BINS = 6.0, 64           # half width of the grid in standard deviations (what lies beyond counts at its end), and its points: accuracy only
STEP = 2.0 * REACH / (BINS - 1)
GRID = np.linspace(-REACH, REACH, BINS).astype(np.float32)
POWERS = np.stack([np.ones_like(GRID), GRID, GRID * GRID])
NARROW = 0.05                    # least variance of a part, in units of the node's
KEEP, CYCLES, CLOSE = 4, 8, 1e-2                  # starting points of a node that are followed, and how far: accuracy only
EXACT, END = 1e-6, 1000          # the best of them is followed to the end (and never longer than so many cycles), or a cut would hang on the last digits of the numbers
TOGETHER = 2 ** 11               # fits, and twice as many cells, in one array: run time only
GOLDEN = (math.sqrt(5) - 1) / 2  # its multiples, less their whole parts, fill the unit interval evenly however many there are
AT_ONCE = 2 ** 23                # numbers in the places of all cells in all trees that grow at the same time: run time and memory only


def effective_depth(donor_counts: np.ndarray) -> tuple[float, float]:
    """Cells of a donor that count, at most, and the votes of all cells when they do. A donor counts as such, so its cells add the less the more there are: it is the harmonic mean of the donors'
    numbers of cells, of those donors (the deepest, and more than half) that make the largest effective number of cells if all of them count the same (Kish). With a few who have next to no cells
    it would be next to nothing; they are left out of it, and count by the cells that they have."""
    n = np.sort(np.maximum(np.asarray(donor_counts, dtype=np.float64), 1.0))[::-1]
    k = np.arange(1, len(n) + 1)
    mean = k / np.cumsum(1.0 / n)
    depth = max(float(mean[(at := len(n) // 2) + np.argmax((k * mean)[at:])]) if len(n) else 0.0, 2.0)
    return depth, float(np.minimum(donor_counts, depth).sum())


def _hard(H: np.ndarray, least: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where fits begin, as (row of H, first bin on the right): the cuts at which two normals, every cell on its side, are locally likeliest, and those that take away 1/2, 1/4, 1/8 ... of a node
    from either side, down to the smallest part that may be split off."""
    c = [np.cumsum(H * p, axis=1, dtype=np.float64) for p in POWERS]
    left, right = [x[:, :-1] for x in c], [x[:, -1:] - x[:, :-1] for x in c]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = sum(s[0] * (np.log(s[0]) - 0.5 * np.log(np.maximum(s[2] / s[0] - np.square(s[1] / s[0]), STEP ** 2 / 12))) for s in (left, right))
    q = np.where((np.minimum(left[0], right[0]) >= least[:, None] * (1 - 1e-6)) & np.isfinite(q), q, -np.inf)
    z = np.pad(q, ((0, 0), (1, 1)), constant_values=-np.inf)
    row, at = np.nonzero((q > z[:, :-2]) & (q >= z[:, 2:]) & np.isfinite(q))
    share = 0.5 ** np.arange(1, max(int(-math.log2(max(float(least.min()), 1e-9))), 1) + 1)
    r, k = np.nonzero(share[None] >= np.minimum(least[:, None], 0.5))
    low, high = (c[0][r] < share[k][:, None]).sum(axis=1), (c[0][r] <= 1.0 - share[k][:, None]).sum(axis=1) + 1
    one = np.unique(np.concatenate([row, r, r]) * BINS + np.clip(np.concatenate([at + 1, low, high]), 1, BINS - 1))
    return np.divmod(one, BINS)


def _parameters(L: np.ndarray, T: np.ndarray, least: np.ndarray) -> np.ndarray:
    """Log odds of the left part, mean and log variance of the left, then of the right one, from the sums over the left part and over all; no part smaller than may be split off."""
    R = T - L
    share = np.clip(L[:, 0] / np.maximum(T[:, 0], 1e-30), least, 1 - least)
    m, c = L[:, 1] / np.maximum(L[:, 0], 1e-12), R[:, 1] / np.maximum(R[:, 0], 1e-12)
    v, e = (np.maximum(S[:, 2] / np.maximum(S[:, 0], 1e-12) - a * a, NARROW) for S, a in ((L, m), (R, c)))
    return np.stack([np.log(share / (1 - share)), m, np.log(v), c, np.log(e)], axis=1)


def _odds(th: np.ndarray) -> np.ndarray:
    """Coefficients of 1, x, x^2 in the log odds of left against right."""
    v, e, m, c = np.exp(-th[:, 2]), np.exp(-th[:, 4]), th[:, 1], th[:, 3]
    return np.stack([th[:, 0] + 0.5 * (th[:, 4] - th[:, 2]) + 0.5 * (c * c * e - m * m * v), m * v - c * e, 0.5 * (e - v)], axis=1)


def _step(H: np.ndarray, T: np.ndarray, th: np.ndarray, least: np.ndarray) -> np.ndarray:
    """Expectation and maximisation for many fits. H: fits x bins, T: their sums."""
    powers = POWERS.astype(H.dtype)
    q = np.einsum("ik,kb->ib", _odds(th).astype(H.dtype), powers)    # not a product of matrices, whose last digits hang on how many fits there are
    np.exp(np.minimum(np.negative(q, out=q), 80.0, out=q), out=q)
    q += 1.0
    return _parameters(np.einsum("ib,kb->ik", np.divide(H, q, out=q), powers).astype(np.float64), T, least)


def _fit(H: np.ndarray, T: np.ndarray, th: np.ndarray, least: np.ndarray, cycles: int, close: float) -> tuple[np.ndarray, np.ndarray]:
    """Many fits followed uphill, two steps and a leap at a time (squared extrapolation, Varadhan and Roland 2008), until a step is as short as close, and their mean log densities."""
    out, live, end = th.copy(), np.arange(len(th)), np.log((1 - least) / least)
    for _ in range(cycles):
        h, t, l = (H, T, least) if len(live) == len(H) else (H[live], T[live], least[live])
        one = _step(h, t, out[live], l)
        two = _step(h, t, one, l)
        u, w = one - out[live], two - one
        d = w - u
        a = np.maximum(np.sqrt(np.square(u).sum(axis=1) / np.maximum(np.square(d).sum(axis=1), 1e-24)), 1.0)[:, None]
        leap = out[live] + 2 * a * u + a * a * d
        leap[:, 0] = np.clip(leap[:, 0], -end[live], end[live])
        leap[:, [2, 4]] = np.maximum(leap[:, [2, 4]], math.log(NARROW))
        out[live] = np.where((np.isfinite(leap).all(axis=1) & (np.abs(leap[:, [1, 3]]) <= REACH).all(axis=1) & (leap[:, [2, 4]] <= 4).all(axis=1))[:, None], leap, two)
        moving = np.abs(w).max(axis=1) > close
        out[live[~moving]] = two[~moving]
        live = live[moving]
        if len(live) == 0:
            break
    else:
        out[live] = _step(H[live], T[live], out[live], least[live])
    return out, _density(H, T, out)


def _density(H: np.ndarray, T: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Mean log density of the cells under two normals."""
    q = np.einsum("ik,kb->ib", _odds(th).astype(H.dtype), POWERS.astype(H.dtype))
    c, e = th[:, 3], np.exp(-th[:, 4])
    both = (H * (np.maximum(q, 0) + np.log1p(np.exp(-np.abs(q))))).sum(axis=1, dtype=np.float64)
    return both - (np.logaddexp(0.0, th[:, 0]) + 0.5 * (math.log(2 * math.pi) + th[:, 4])) * T[:, 0] - 0.5 * e * (T[:, 2] - 2 * c * T[:, 1] + c * c * T[:, 0])


def _border(th: np.ndarray) -> np.ndarray:
    """Where both parts are equally likely, between their means."""
    s, m, lv, c, le = th.T
    turn = m > c
    m, c, lv, le, s = np.where(turn, c, m), np.where(turn, m, c), np.where(turn, le, lv), np.where(turn, lv, le), np.where(turn, -s, s)
    v, e, mid = np.exp(-lv), np.exp(-le), 0.5 * (m + c)
    a2, a1, a0 = 0.5 * (e - v), m * v - c * e, s + 0.5 * (le - lv) + 0.5 * (c * c * e - m * m * v)
    disc = a1 * a1 - 4 * a2 * a0
    q = -0.5 * (a1 + np.copysign(np.sqrt(np.maximum(disc, 0)), a1))
    with np.errstate(divide="ignore", invalid="ignore"):
        roots = [np.where(np.isfinite(x) & (x >= m) & (x <= c), x, np.nan) for x in (q / a2, a0 / q)]
    away = [np.where(np.isnan(x), np.inf, np.abs(x - mid)) for x in roots]
    cut = np.where(away[0] <= away[1], *roots)
    return np.where(np.isnan(cut), np.where(disc < 0, mid, np.where(a1 * mid + a0 + a2 * mid * mid > 0, c, m)), cut)


def _best_split(P: np.ndarray, votes: np.ndarray, least: np.ndarray, pool, threads: int, n_axes_total: int | None = None, bimodal: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P: nodes x axes x bins, rows that sum to 1 (0 for an axis that is none). For every node the axis and the place at which it is best cut, and by how much two normals are better than one
    (difference of Schwarz's criterion; the axis was chosen among several, which costs twice its logarithm). votes: evidence in a node, least: smallest share of it that may be split off."""
    N, A, _ = P.shape
    P = P.reshape(N * A, BINS)
    some = np.flatnonzero(P.sum(axis=1) > 0.5)
    P, H, node = P[some], P[some].astype(np.float32), some // A
    axis, where, gain = np.zeros(N, dtype=np.int64), np.zeros(N), np.full(N, -np.inf)
    if len(some) == 0:
        return axis, where, gain
    row, at = _hard(H, least[node])
    F = np.cumsum(P, axis=1)
    sums = np.stack([np.cumsum(P * p, axis=1) for p in POWERS], axis=2)
    L, T, l, v = sums[row, at - 1], sums[row, -1], least[node][row], votes[node][row]
    spread = -0.5 * (1 + np.log(2 * math.pi * np.maximum(T[:, 2] / T[:, 0] - np.square(T[:, 1] / T[:, 0]), 1e-12)))     # mean log density under one normal
    def over(work, n):
        """work on so many fits, as many at a time as there are threads for, but not too few"""
        edge = np.linspace(0, n, max(-(-n // TOGETHER), min(threads, -(-8 * n // TOGETHER))) + 1).astype(np.int64)
        return [np.concatenate(p) for p in zip(*pool.map(work, map(slice, edge[:-1], edge[1:])))]

    def small(row, th, l):
        """Is one of the parts left and right of the border too small? The histogram is read as a density that is the same half a step to both sides of every point."""
        x = np.clip((_border(th) + REACH) / STEP, 0, BINS - 1)
        i = np.minimum(x.astype(np.int64), BINS - 2)
        part = F[row, i] + (x - i - 0.5) * P[row, i + (x > i + 0.5)]
        return np.minimum(part, 1 - part) < l

    def criterion(k, th, density):
        """By how much two normals are better than one."""
        return np.where(small(row[k], th, l[k]), -np.inf, 2 * v[k] * (density - spread[k]) - 3 * np.log(np.maximum(v[k], 2.0)) - 2 * math.log(A if n_axes_total is None else n_axes_total))

    def begin(s):
        h = H[row[s]]
        one = _step(h, T[s], _parameters(L[s], T[s], l[s]), l[s])
        return one, _density(h, T[s], one)
    th, better = over(begin, len(row))
    order = np.lexsort((spread - better, small(row, th, l), node[row]))                              # after one step the most promising of every node go on
    top = np.flatnonzero(np.r_[True, np.diff(node[row][order]) > 0])
    go = np.sort(order[np.arange(len(order)) - np.repeat(top, np.diff(np.r_[top, len(order)])) < KEEP])
    th, density = over(lambda s: _fit(H[row[go[s]]], T[go[s]], th[go[s]], l[go[s]], CYCLES, CLOSE), len(go))
    order = np.lexsort((-criterion(go, th, density), node[row[go]]))
    order = order[np.r_[True, np.diff(node[row[go]][order]) > 0]]
    best, th = go[order], th[order]
    th, density = over(lambda s: _fit(P[row[best[s]]], T[best[s]], th[s], l[best[s]], END, EXACT), len(best))
    to = node[row[best]]
    axis[to], where[to], gain[to] = some[row[best]] % A, _border(th), criterion(best, th, density)
    if bimodal:
        # Require BOTH Behboodian/Ashman 2-Gaussian bimodality (D > 2.0) AND an actual empirical density valley
        # in the 64-bin histogram P between the two modes (zero over-splitting on flat-topped balls; catches all bimodal PC4+ clusters!)
        ashman = np.sqrt(2.0) * np.abs(th[:, 1] - th[:, 3]) / np.sqrt(np.maximum(np.exp(th[:, 2]) + np.exp(th[:, 4]), 1e-30))
        hist_b = P[row[best]]
        m_lo = np.minimum(th[:, 1], th[:, 3])
        m_hi = np.maximum(th[:, 1], th[:, 3])
        i_lo = np.clip(np.rint((m_lo + REACH) / STEP).astype(np.int64), 0, BINS - 1)
        i_hi = np.clip(np.rint((m_hi + REACH) / STEP).astype(np.int64), 0, BINS - 1)
        has_dip = np.zeros(len(best), dtype=bool)
        for idx_b in range(len(best)):
            a_i, b_i = int(i_lo[idx_b]), int(i_hi[idx_b])
            if b_i - a_i >= 2:
                hb = hist_b[idx_b]
                pk_l = float(hb[max(0, a_i - 1):min(BINS, a_i + 2)].max())
                pk_r = float(hb[max(0, b_i - 1):min(BINS, b_i + 2)].max())
                val = float(hb[a_i + 1:b_i].min())
                has_dip[idx_b] = val < 0.5 * min(pk_l, pk_r)
        gain[to] = np.where((ashman > 2.0) & has_dip, gain[to], 0.0)
    return axis, where, gain


def products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a' b, in single precision for so many rows at a time that rounding errors do not add up, and in double precision over these."""
    return sum((a[s:s + TOGETHER].T @ b[s:s + TOGETHER]).astype(np.float64) for s in range(0, len(a), TOGETHER))


def grow(X: list, W: list, votes: np.ndarray, least: float, threads: int = 1) -> list[np.ndarray]:
    """The leaves of the cells in several trees. X: of every tree the places of its cells (cells x coordinates, float32), W: their weights, that sum to 1 in every tree, votes: evidence of all cells
    together in each, least: smallest weight of a leaf. All trees grow at the same time, level by level."""
    ends_of = np.cumsum([0] + [len(w) for w in W])
    T, N, K = len(W), int(ends_of[-1]), X[0].shape[1]
    A, leaf, leaves = min(AXES, K), np.zeros(N, dtype=np.int32), np.zeros(T, dtype=np.int64)
    Y, wo, cell, tree = np.concatenate(X), np.concatenate(W).astype(np.float32), np.arange(N), np.arange(T)
    start, stop = ends_of[:-1], ends_of[1:]
    with worker_pool(threads) as pool:
        def over(work, size):
            """work on stretches of nodes, about as large each"""
            edge = np.unique(np.searchsorted(np.cumsum(size), np.linspace(0, size.sum(), min(threads, len(size), int(size.sum() // 2 ** 14) + 1) + 1)[1:-1]))
            list(pool.map(work, np.r_[0, edge], np.r_[edge, len(size)]))
        def moved(rows, order):
            """rows[order]"""
            out, edge = np.empty((len(order), rows.shape[1]), dtype=rows.dtype), np.linspace(0, len(order), threads + 1).astype(np.int64)
            list(pool.map(lambda a, b: np.take(rows, order[a:b], axis=0, out=out[a:b], mode="clip"), edge[:-1], edge[1:]))
            return out
        while len(start):
            n, size = len(start), stop - start
            mass, cov, U = np.empty(n), np.empty((n, K, K)), np.empty((len(Y), A), dtype=np.float32)
            lam_all, vec_all = np.empty((n, K)), np.empty((n, K, K), dtype=np.float64)

            def turn(i, j):
                """Mean, covariance and eigenspectrum of nodes i to j; places along top A axes."""
                ends = list(zip(range(i, j), start[i:j].tolist(), stop[i:j].tolist()))
                for v, a, b in ends:
                    y, q = Y[a:b], wo[a:b]
                    mass[v] = m = float(q.sum(dtype=np.float64))
                    y -= (products(q[:, None], y)[0] / m).astype(np.float32)
                    cov[v] = products(y * q[:, None], y) / m
                l, vec = np.linalg.eigh(cov[i:j])
                l, vec = np.maximum(l[:, ::-1], 0.0), vec[:, :, ::-1]
                vec = vec * np.where(np.take_along_axis(vec, np.abs(vec).argmax(axis=1)[:, None], axis=1) < 0, -1.0, 1.0)
                lam_all[i:j], vec_all[i:j] = l, vec
                unit_top = (vec[:, :, :A] / np.sqrt(np.maximum(l[:, :A], 1e-30))[:, None]).astype(np.float32)
                for loc, (v, a, b) in enumerate(ends):
                    np.matmul(Y[a:b], unit_top[loc], out=U[a:b])
            over(turn, size + 2 ** 6)
            lam = lam_all[:, :A]
            # every cell counts at the two points of the grid next to it
            of = np.repeat(np.arange(n), size)
            P = np.empty((n, A, BINS))

            def count(k):
                x = np.clip((U[:, k] + np.float32(REACH)) / np.float32(STEP), 0, np.float32(BINS - 1))
                i = np.minimum(x.astype(np.int64), BINS - 2)
                f, i = (x - i).astype(np.float32), i + of * BINS
                P[:, k] = (np.bincount(i, wo * (1 - f), n * BINS) + np.bincount(i + 1, wo * f, n * BINS + 1)[:-1]).reshape(n, BINS) / mass[:, None]
            list(pool.map(count, range(A)))
            P[(lam <= 1e-10 * lam[:, :1]) | (lam[:, :1] <= 1e-12)] = 0.0
            axis, cut, gain = _best_split(P, votes[tree] * mass, np.minimum(least / mass, 0.5), pool, threads)
            right = U[np.arange(len(U)), axis[of]] > cut[of]
            heavy = np.bincount(of, wo * right, n)
            yes = (gain > 0) & (np.minimum(heavy, mass - heavy) >= least * (1 - 1e-6))
            # Adaptive fallback beyond top-3 axes ONLY for nodes that did not split on top-3 (exact BIC penalty 2*log(K)!)
            if K > A and (~yes).any():
                stuck = np.flatnonzero(~yes & (lam_all[:, 0] > 1e-12) & (lam_all[:, A] > 1e-10 * lam_all[:, 0]))
                if len(stuck):
                    A_ext = K - A
                    P_ext = np.zeros((len(stuck), A_ext, BINS))
                    u_ext_list = []
                    for loc, v in enumerate(stuck.tolist()):
                        a, b = int(start[v]), int(stop[v])
                        lv = lam_all[v, A:]
                        ok_ax = lv > 1e-10 * lam_all[v, 0]
                        if not ok_ax.any():
                            u_ext_list.append(None)
                            continue
                        uv = (vec_all[v, :, A:] / np.sqrt(np.maximum(lv, 1e-30))[None, :]).astype(np.float32)
                        Uv = Y[a:b] @ uv
                        u_ext_list.append(Uv)
                        wv, mv = wo[a:b], mass[v]
                        for k_e in np.flatnonzero(ok_ax).tolist():
                            xk = np.clip((Uv[:, k_e] + np.float32(REACH)) / np.float32(STEP), 0, np.float32(BINS - 1))
                            ik = np.minimum(xk.astype(np.int64), BINS - 2)
                            fk = (xk - ik).astype(np.float32)
                            P_ext[loc, k_e] = (np.bincount(ik, wv * (1 - fk), BINS) + np.bincount(ik + 1, wv * fk, BINS + 1)[:-1]) / mv
                    ax_e, cut_e, gain_e = _best_split(P_ext, votes[tree[stuck]] * mass[stuck], np.minimum(least / mass[stuck], 0.5), pool, threads, n_axes_total=K, bimodal=True)
                    for loc, v in enumerate(stuck.tolist()):
                        if gain_e[loc] > 0 and u_ext_list[loc] is not None:
                            a, b = int(start[v]), int(stop[v])
                            rv = u_ext_list[loc][:, int(ax_e[loc])] > cut_e[loc]
                            hv = float(wo[a:b][rv].sum(dtype=np.float64))
                            if min(hv, mass[v] - hv) >= least * (1 - 1e-6):
                                right[a:b] = rv
                                heavy[v] = hv
                                yes[v] = True
            child = 2 * of + (right & yes[of])
            order, count_, weight = np.argsort(child, kind="stable"), np.bincount(child, minlength=2 * n), np.bincount(child, wo, 2 * n)
            go = np.repeat(yes, 2) & (weight >= 2 * least) & (count_ >= 4)                           # the others cannot be split again
            ends, up = (count_ > 0) & ~go, np.repeat(tree, 2)
            done = np.cumsum(ends) - 1                               # leaves are counted in every tree by itself
            first = np.concatenate([[0], np.cumsum(np.bincount(up[ends], minlength=T))])
            number = np.where(ends, leaves[up] + done - first[up], -1)
            leaves += np.diff(first)
            stays = go[child[order]]
            gone = order[~stays]
            leaf[cell[gone]] = number[child[gone]]
            order = order[stays]
            Y, wo, cell, tree = moved(Y, order), wo[order], cell[order], up[go]
            stop = np.cumsum(count_[go])
            start = stop - count_[go]
    return np.split(leaf, ends_of[1:-1])


@dataclass
class Tree:
    """The leaves of one tree, how the cells of the donors are shared out among them, and the hierarchy in which they join."""
    leaf: np.ndarray             # (cells,) the leaf a cell most probably belongs to
    centre: np.ndarray           # (leaves, coordinates)
    spread: np.ndarray           # (leaves,) variance per coordinate
    prior: np.ndarray            # (leaves,) log weight less half the log determinant and the squared length of the centre: what a membership needs beside distances
    share: np.ndarray            # (leaves,) weight
    counts: np.ndarray           # (donors, leaves) cells, by their memberships
    squares: np.ndarray          # (donors, leaves) sums of squared memberships
    overlap: np.ndarray          # (leaves, leaves) weight of cells that belong to both
    merges: np.ndarray           # (leaves - 1, 2) which nodes join; node leaves + t is the t-th to form
    mass: np.ndarray             # (leaves,) mean share of the donors' cells
    reference: np.ndarray        # (leaves,) as how many independent populations it counts where zero is looked for, sums to 1
    heat: tuple                  # eigenvalues and eigenvectors of the Laplacian of the overlaps, and the time for which heat flows
    least: float                 # memberships below this are none
    label: np.ndarray | None = None                  # (leaves,) the annotated type all of whose cells it holds, if types are given

    def __len__(self) -> int:
        return len(self.share)

    def memberships(self, X: np.ndarray, torch_dev=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """With what probability a cell belongs to a leaf, leaves taken as round normal clouds: cells, leaves, probabilities; and the likeliest leaf of every cell, and the one after it. What is left
        out is less than a cell of a donor."""
        half, each = 0.5 / self.spread, np.arange(len(X))
        full, turned = lambda X: np.column_stack([X, np.einsum("ij,ij->i", X, X), np.ones(len(X), dtype=X.dtype)]), np.vstack([(self.centre * 2 * half[:, None]).T, -half, self.prior])
        use_gpu = torch_dev is not None and len(X) * len(self) >= 2 ** 20
        if use_gpu:
            import torch
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
              with torch.no_grad():
                xt = torch.as_tensor(full(X), dtype=torch.float32, device=torch_dev)
                tt = torch.as_tensor(turned.astype(np.float32), dtype=torch.float32, device=torch_dev)
                lp = (xt @ tt).cpu().numpy()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            lp = full(X) @ turned.astype(np.float32)
        top = lp.argmax(axis=1)
        best = lp[each, top]
        lp[each, top] = -np.inf
        after = lp.argmax(axis=1)
        close = np.flatnonzero(lp[each, after] > best - CLOSE)       # single precision does not tell which of two leaves is the likelier one
        lp[each, top] = best
        if len(close):
            if use_gpu:
                import torch
                with torch.no_grad():
                    xc = torch.as_tensor(full(X[close].astype(np.float64)), dtype=torch.float64, device=torch_dev)
                    tc = torch.as_tensor(turned, dtype=torch.float64, device=torch_dev)
                    first = (xc @ tc).cpu().numpy().argmax(axis=1)
            else:
                first = (full(X[close].astype(np.float64)) @ turned).argmax(axis=1)
            after[close] = np.where(first == after[close], top[close], after[close])
            top[close] = first
        cell, leaf = np.divmod(np.flatnonzero(lp > (best + math.log(self.least))[:, None]), len(self))
        p = np.exp(lp[cell, leaf] - best[cell])
        for _ in range(2):                                           # without those that are none
            p /= np.bincount(cell, p, len(X)).astype(np.float32)[cell]
            some = p > self.least
            cell, leaf, p = cell[some], leaf[some], p[some]
        return cell, leaf, p / np.bincount(cell, p, len(X)).astype(np.float32)[cell], top, after

    def _turned(self) -> tuple[np.ndarray, np.ndarray]:
        cached = getattr(self, "_turned_cache", None)
        if cached is None:
            half = 0.5 / self.spread
            t64 = np.ascontiguousarray(np.vstack([(self.centre * 2 * half[:, None]).T, -half, self.prior]), dtype=np.float64)
            t32 = np.ascontiguousarray(t64, dtype=np.float32)
            cached = (t64, t32)
            self._turned_cache = cached
        return cached

    def _memberships_block(self, X: np.ndarray, torch_dev=None, need_after: bool = False, label: np.ndarray | None = None):
        """Exact memberships for a chunk X: returns (P_dense, (top, after)) when average active leaves >= 16 (BLAS-optimal), else (None, (cell, leaf, p, top, after)).
        label: annotated types of the cells, if they are given. A cell belongs to leaves of its own type alone; the leaf after the likeliest one may be any."""
        turned, turned32 = self._turned()
        other = None if label is None else label[:, None] != self.label
        own = lambda lp, rows: lp if other is None else np.where(other[rows], -np.inf, lp)
        def full(A: np.ndarray) -> np.ndarray:
            buf = np.empty((len(A), A.shape[1] + 2), dtype=A.dtype)
            buf[:, :-2] = A
            buf[:, -2] = np.einsum("ij,ij->i", A, A)
            buf[:, -1] = 1.0
            return buf
        each = np.arange(len(X))
        log_least = np.float32(math.log(self.least))
        use_gpu = torch_dev is not None and len(X) * len(self) >= 2 ** 20
        if use_gpu:
            import torch
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
              with torch.no_grad():
                xt = torch.as_tensor(full(X), dtype=torch.float32, device=torch_dev)
                tt = torch.as_tensor(turned32, dtype=torch.float32, device=torch_dev)
                lp = (xt @ tt).cpu().numpy()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            lp = full(X) @ turned32
        if other is not None:
            everywhere = lp.copy() if need_after else None
            has_own = ~other.all(axis=1)
            lp[other & has_own[:, None]] = -np.inf
        top = lp.argmax(axis=1)
        best = lp[each, top]
        lp -= best[:, None]
        mask = lp > log_least
        nnz = int(mask.sum())
        after = None

        def beside(after):
            """the likeliest leaf after the first, of whatever type"""
            if other is None or not need_after:
                return after
            everywhere[each, top] = -np.inf
            return everywhere.argmax(axis=1)
        if nnz * 20 >= len(X) * len(self):
            lp[each, top] = -np.inf
            if need_after:
                after = lp.argmax(axis=1)
                close = np.flatnonzero(lp[each, after] > -CLOSE)
            else:
                close = np.flatnonzero(lp.max(axis=1) > -CLOSE)
            lp[each, top] = np.float32(0.0)
            if len(close):
                if use_gpu:
                    import torch
                    with torch.no_grad():
                        xc = torch.as_tensor(full(X[close].astype(np.float64)), dtype=torch.float64, device=torch_dev)
                        tc = torch.as_tensor(turned, dtype=torch.float64, device=torch_dev)
                        first = own((xc @ tc).cpu().numpy(), close).argmax(axis=1)
                else:
                    first = own(full(X[close].astype(np.float64)) @ turned, close).argmax(axis=1)
                if need_after:
                    after[close] = np.where(first == after[close], top[close], after[close])
                top[close] = first
            if nnz * 2 < mask.size:
                P = np.zeros_like(lp)
                P[mask] = np.exp(lp[mask])
            else:
                np.maximum(lp, np.float32(-80.0), out=lp)
                np.exp(lp, out=lp)
                lp *= mask
                P = lp
            for _ in range(2):
                P /= P.sum(axis=1, keepdims=True)
                P[P <= self.least] = np.float32(0.0)
            P /= P.sum(axis=1, keepdims=True)
            return P, (top, beside(after))
        cell, leaf = np.divmod(np.flatnonzero(mask), len(self))
        diff = lp[cell, leaf]
        if need_after or float(log_least) >= -CLOSE:
            lp[each, top] = -np.inf
            if need_after:
                after = lp.argmax(axis=1)
                close = np.flatnonzero(lp[each, after] > -CLOSE)
            else:
                close = np.flatnonzero(lp.max(axis=1) > -CLOSE)
            lp[each, top] = np.float32(0.0)
        else:
            near = (leaf != top[cell]) & (diff > -CLOSE)
            close = np.unique(cell[near]) if near.any() else np.empty(0, dtype=np.int64)
        if len(close):
            if use_gpu:
                import torch
                with torch.no_grad():
                    xc = torch.as_tensor(full(X[close].astype(np.float64)), dtype=torch.float64, device=torch_dev)
                    tc = torch.as_tensor(turned, dtype=torch.float64, device=torch_dev)
                    first = own((xc @ tc).cpu().numpy(), close).argmax(axis=1)
            else:
                first = own(full(X[close].astype(np.float64)) @ turned, close).argmax(axis=1)
            if need_after:
                after[close] = np.where(first == after[close], top[close], after[close])
            top[close] = first
        p = np.exp(diff)
        for _ in range(2):
            p /= np.bincount(cell, p, len(X)).astype(np.float32)[cell]
            some = p > self.least
            cell, leaf, p = cell[some], leaf[some], p[some]
        return None, (cell, leaf, p / np.bincount(cell, p, len(X)).astype(np.float32)[cell], top, beside(after))

    def spread_out(self, X: np.ndarray, values: np.ndarray, torch_dev=None, label: np.ndarray | None = None) -> np.ndarray:
        """Values of the leaves (leaves x columns) seen from every cell, by its memberships."""
        if len(self) == 1:
            return np.repeat(values, len(X), axis=0)
        out = np.empty((len(X), values.shape[1]))
        vals64 = np.ascontiguousarray(values, dtype=np.float64)
        for s in range(0, len(X), 2 * TOGETHER):
            x_s = X[s:s + 2 * TOGETHER]
            P, sparse_res = self._memberships_block(x_s, torch_dev=torch_dev, label=None if label is None else label[s:s + 2 * TOGETHER])
            if P is not None:
                # Chunked float64 matmul avoids allocating a full (4096 x M) float64 copy!
                for r0 in range(0, len(x_s), 512):
                    r1 = min(r0 + 512, len(x_s))
                    out[s + r0:s + r1] = P[r0:r1].astype(np.float64) @ vals64
            else:
                cell, leaf, p, *_ = sparse_res
                for k in range(values.shape[1]):
                    out[s:s + len(x_s), k] = np.bincount(cell, p * values[leaf, k], len(x_s))
        return out


def plant(X: np.ndarray, W: np.ndarray, votes: np.ndarray, donor: np.ndarray, n: np.ndarray, depth: float, threads: int = 1, cells: np.ndarray | None = None, phase: int = 0,
          label: np.ndarray | None = None) -> list[Tree]:
    """Grow trees and share out the cells among their leaves. X: cells x coordinates (or trees x cells x coordinates), less their mean; W, votes: weights of the cells in every tree (trees x cells),
    and their evidence; donor: of every cell, n: cells of the donors, depth: effective number of cells per donor. The smallest leaf has a vote of every donor. cells: on how many cells every tree is
    grown, if not on all: drawn by their weights, others for every tree. All are shared out. label: annotated types of the cells, numbered from 0, if they are given: every
    type is then divided by itself."""
    N, K, places = X.shape[-2], X.shape[-1], (lambda t: X if X.ndim == 2 else X[t])
    cells = np.minimum(np.full(len(W), N) if cells is None else cells, N)
    out, t = [], 0
    while t < len(W):
        end = t + max(int(np.searchsorted(np.cumsum(cells[t:]) * K, AT_ONCE, side="right")), 1)
        some = range(t, min(end, len(W)))
        # at even steps along the cells, donor by donor and from the middle outwards: of every donor and from every distance as many as their weight says
        own = [None if cells[s] == N else np.minimum(np.searchsorted(np.cumsum(W[s]), (np.arange(cells[s]) + GOLDEN * (phase + s + 1) % 1) / cells[s] * W[s].sum()), N - 1) for s in some]
        if label is not None:                                        # of a type that a tree has not come upon it sees all cells
            own = [None if rows is None else np.sort(np.concatenate([rows, np.flatnonzero(np.bincount(label[rows], minlength=label.max() + 1)[label] == 0)])) for rows in own]
        evidence = np.array([votes[s] if rows is None else 1 / (1 / votes[s] + 1 / len(rows)) for s, rows in zip(some, own)])
        Xs, Ws = [places(s) if rows is None else places(s)[rows] for s, rows in zip(some, own)], [W[s] if rows is None else np.full(len(rows), 1.0 / len(rows)) for s, rows in zip(some, own)]
        least = min(1.0 / max(depth, 2.0), 0.5)
        leaves = grow(Xs, Ws, evidence, least, threads) if label is None else grow_apart(Xs, Ws, evidence, least, threads, [label if rows is None else label[rows] for rows in own])
        del Xs, Ws
        with worker_pool(threads) as pool:
            out += pool.map(lambda s: share_out(places(s), W[s], leaves[s - t], donor, n, depth, own[s - t], label), some)
        t = some[-1] + 1
    return out


def grow_apart(X: list, W: list, votes: np.ndarray, least: float, threads: int, labels: list) -> list[np.ndarray]:
    """As grow, but no leaf holds cells of two types: a tree in every type of every tree, whose leaves are numbered on. A type keeps its share of the weight, so leaves are as fine as without types."""
    parts = [np.split(np.argsort(label, kind="stable"), np.cumsum(np.unique(label, return_counts=True)[1])[:-1]) for label in labels]
    alone = [[a[at] for a, those in zip(all_, parts) for at in those] for all_ in (X, W)]
    grown, out = iter(grow(*alone, np.repeat(votes, [len(those) for those in parts]), least, threads)), []
    for label, those in zip(labels, parts):
        leaf, M = np.empty(len(label), dtype=np.int32), 0
        for at in those:
            leaf[at] = next(grown) + M
            M = int(leaf[at].max()) + 1
        out.append(leaf)
    return out


def share_out(X: np.ndarray, w: np.ndarray, leaf: np.ndarray, donor: np.ndarray, n: np.ndarray, depth: float, seen: np.ndarray | None = None, label: np.ndarray | None = None) -> Tree:
    """The tree of these leaves. leaf: of all cells, or of those that it was grown on (seen: which, each of the same weight). label: annotated types of all cells, if they are given."""
    M, D, K, order = int(leaf.max()) + 1, len(n), X.shape[1], np.argsort(leaf, kind="stable")
    count = np.bincount(leaf, minlength=M)
    end, Y, q = np.cumsum(count), X[order if seen is None else seen[order]], w[order].astype(np.float32) if seen is None else np.full(len(seen), 1.0 / len(seen), dtype=np.float32)
    share, centre, spread, dims = np.empty(M), np.empty((M, K)), np.empty(M), np.empty(M)
    for j, (a, b) in enumerate(zip((end - count).tolist(), end.tolist())):
        y, p = Y[a:b], q[a:b]
        share[j] = m = float(p.sum(dtype=np.float64))
        centre[j] = c = products(p[:, None], y)[0] / m
        y -= c.astype(np.float32)
        S = products(y * p[:, None], y) / m
        one, two = float(np.trace(S)), float(np.square(S).sum())
        spread[j], dims[j] = max(one / max(K, 1), 1e-12), min(max(one * one / two, 1.0), K) if one > 1e-30 and two > 1e-30 else 1.0
    if M >= 3:
        spread = smyth_eb_shrink(spread, np.maximum((count - 1.0) * dims, 1.0))[0]
    type_of = None if label is None else np.empty(M, dtype=label.dtype)
    if label is not None:
        type_of[leaf] = label if seen is None else label[seen]
    if seen is not None:
        leaf = np.zeros(len(X), dtype=leaf.dtype)
    unit = max(float(np.median(spread)), 1e-12)
    spread, share = np.maximum(spread, 1e-6 * unit), share / share.sum()
    prior = np.log(np.maximum(share, 1e-30)) - 0.5 * K * np.log(spread / unit) - np.square(centre).sum(axis=1) * 0.5 / spread
    tree = Tree(leaf, centre, spread, prior, share, n[:, None].astype(np.float64), n[:, None].astype(np.float64), np.ones((1, 1)), np.empty((0, 2), dtype=np.int64), np.ones(1), np.ones(1), (np.zeros(1), np.ones((1, 1)), 1.0), 1.0 / max(depth, 2.0) / M, type_of)
    if M > 1:
        C, C2, G, G_tri_acc, between, w = np.zeros((D, M), dtype=np.float64), np.zeros((D, M), dtype=np.float64), np.zeros((M, M), dtype=np.float64), None, np.zeros((M, M), dtype=np.float64), w.astype(np.float32)
        C_flat, C2_flat, centre32 = C.ravel(), C2.ravel(), centre.astype(np.float32)
        for s in range(0, len(X), 2 * TOGETHER):
            x = X[s:s + 2 * TOGETHER]
            n_x = len(x)
            d_s = donor[s:s + n_x]
            w_s = w[s:s + n_x]
            P, sparse_res = tree._memberships_block(x, need_after=True, label=None if label is None else label[s:s + n_x])
            if P is not None:
                first, after = sparse_res
                leaf[s:s + n_x] = first
                # Exact symmetric rank-k BLAS ssyrk (2x fewer FLOPs than SGEMM!) accumulated to float64 per chunk + float32 donor SpMM!
                D_sp = sp.csr_matrix((np.ones(n_x, dtype=np.float32), (d_s, np.arange(n_x, dtype=np.int32))), shape=(D, n_x))
                C += (D_sp @ P).astype(np.float64)
                C2 += (D_sp @ (P * P)).astype(np.float64)
                P *= np.sqrt(w_s)[:, None]
                G_tri = _blas.ssyrk(1.0, P, trans=1, lower=0)
                if G_tri_acc is None:
                    G_tri_acc = G_tri.astype(np.float64)
                else:
                    G_tri_acc += G_tri
            else:
                cell, l, p, first, after = sparse_res
                leaf[s:s + n_x] = first
                at, begin = d_s[cell].astype(np.int64) * M + l, np.concatenate([[0], np.cumsum(np.bincount(cell, minlength=n_x))])
                C_flat += np.bincount(at, p, D * M)
                C2_flat += np.bincount(at, p * p, D * M)
                G += (sp.csr_matrix((p, l, begin), shape=(n_x, M)).T @ sp.csr_matrix((p * w_s[cell], l, begin), shape=(n_x, M))).toarray()
            near = np.square(x - centre32[first]).sum(axis=1)
            far = np.square(x - centre32[after]).sum(axis=1)
            odds = np.minimum(near / np.maximum(far, 1e-30), 1.0) ** (0.5 * dims[first])
            np.add.at(between, (first, after), w_s * odds)
        if G_tri_acc is not None:
            iu = np.triu_indices(M, 1)
            G_tri_acc[iu[1], iu[0]] = G_tri_acc[iu]
            G += G_tri_acc
        tree.counts, tree.squares, tree.overlap = C, C2, G
        tree.mass = (tree.counts / n[:, None]).mean(axis=0)
        np.fill_diagonal(between, np.bincount(leaf, w, M) - between.sum(axis=1))
        tree.merges = overlap_tree(between, centre, spread, tree.label)
        tree.reference, *heat = compute_heat_trace_weights(G, tree.mass, depth, C_leaf=tree.counts, donor_counts=n, walkers=2)
        tree.heat = tuple(heat)
    return tree
