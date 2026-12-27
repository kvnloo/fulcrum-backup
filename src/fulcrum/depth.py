"""Both sides of a contrast at the same sequencing depth, in the counts and in the embedding that was made from them, and with the same numbers of cells.

A cell that is sequenced more deeply lies elsewhere in an embedding. If the donors on one side of a contrast are sequenced more deeply than those on the other, cells of one and the same
state lie in different places, and in one place lie cells of different states: that looks like a change of abundance and like a change of expression, and is neither. So both questions
are asked at equal depth. The deeper side leaves molecules out at random, and its cells are put where they would lie had they been sequenced like that. How the embedding answers to
the counts is learnt from the cells themselves: by the linear map from log counts to coordinates that predicts left-out cells best. The axes of an embedding are fitted to the noise of
the cells that they were learnt from, but not to the noise that leaving molecules out makes; that is made up for, or these cells would lie closer together than the others.

In the same way both sides get the same numbers of cells per donor: populations are made from the cells there are, so they fit donors with many cells better than those with few.
"""
from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.special import ndtri

from .glmm import nuisance_basis
from ._packed import CompactCSR, _ChunkBuilder, _delta_dtype, pack_csr_arrays
from .quantize import bounded_map, worker_pool

PIECES, LEAST = 2 ** 6, 2 ** 20   # pieces of work, and entries in one at least: run time and memory only
ENOUGH = 2 ** 16                 # cells from which the map is learnt, several times as many as there are genes: run time only
FEW = 2 ** 13                    # cells by which the scale of the logarithm is found: run time only
FINE = 2 ** 8                    # points of the curve from which it is read how much axes are fitted to noise: accuracy only
MANY = 2 ** 6                    # molecules from which on a binomial law is read from an expansion: accuracy only
TOGETHER = 2 ** 12               # cells at a time: run time and memory only
ROUNDS = 30                      # at most, to find how much is left out, or how depth enters the embedding: accuracy only
SHALLOW = 1.0                    # percentile of the depths of the cells at which it is asked of what kind they are
_COMPACT_LOOKS: ContextVar[bool] = ContextVar("_COMPACT_LOOKS", default=False)

_BINOM_SMALL = np.zeros((9, 9), dtype=np.float64)
for _n in range(9):
    _BINOM_SMALL[_n, 0] = 1.0
    for _k in range(1, _n + 1):
        _BINOM_SMALL[_n, _k] = _BINOM_SMALL[_n - 1, _k - 1] + _BINOM_SMALL[_n - 1, _k]


def _row_chunks(X, max_nnz: int = 2 ** 20):
    """Yield (i, j) row slices whose nonzeros stay within max_nnz (always advancing >= 1 row)."""
    N = int(X.shape[0])
    indptr = X.indptr
    i = 0
    while i < N:
        target = int(indptr[i]) + max_nnz
        j = int(np.searchsorted(indptr, target, side="right")) - 1
        if j <= i:
            j = i + 1
        yield i, min(j, N)
        i = j


def totals(X, of=None) -> np.ndarray:
    """Counts per cell (chunked to avoid full-matrix float64 reduceat spikes), or sums of of(x)."""
    if isinstance(X, CompactCSR) and of is None:
        return X.row_totals.copy()
    out = np.zeros(X.shape[0], dtype=np.float64)
    if X.nnz == 0:
        return out
    fn = (lambda x: x) if of is None else of
    for i, j in _row_chunks(X):
        if isinstance(X, CompactCSR):
            sub = X.slice_csr(i, j)
            loc_ind, dat = sub.indptr, sub.data
        else:
            a, b = int(X.indptr[i]), int(X.indptr[j])
            loc_ind = X.indptr[i : j + 1] - a
            dat = X.data[a:b]
        if len(dat) == 0:
            continue
        some = np.diff(loc_ind) > 0
        if some.any():
            out[i:j][some] = np.add.reduceat(fn(dat), loc_ind[:-1][some], dtype=np.float64)
    return out


def wealth(X) -> np.ndarray:
    """Counts and positive-gene counts of every cell, computed in bounded chunks (zero full-matrix copy)."""
    if isinstance(X, CompactCSR):
        return np.stack([X.row_totals.copy(), X.row_pos.astype(np.float64)])
    N = int(X.shape[0])
    out = np.zeros((2, N), dtype=np.float64)
    if X.nnz == 0:
        return out
    for i, j in _row_chunks(X):
        a, b = int(X.indptr[i]), int(X.indptr[j])
        if b == a:
            continue
        loc_ind = X.indptr[i : j + 1] - a
        dat = X.data[a:b]
        some = np.diff(loc_ind) > 0
        if some.any():
            starts = loc_ind[:-1][some]
            out[0, i:j][some] = np.add.reduceat(dat, starts, dtype=np.float64)
            out[1, i:j][some] = np.add.reduceat((dat > 0).astype(np.int32), starts, dtype=np.float64)
    return out


def _det_prob(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Exact binomial detection probability P(Bin(x, p) > 0) = 1 - (1 - p)^x for x > 0, 0 elsewhere."""
    pos = x > 0.0
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        p_cl = np.minimum(p, 1.0 - 1e-16)
        return np.where(~pos | (p <= 0.0), 0.0, np.where(p >= 1.0, 1.0, -np.expm1(x * np.log1p(-p_cl))))


def _row_subblocks(indptr: np.ndarray, i: int, j: int, max_nnz: int) -> list[tuple[int, int]]:
    """Partition CSR row range [i, j) into contiguous row sub-blocks of at most max_nnz stored entries
    (always advancing by at least 1 row so single ultra-dense rows still make progress)."""
    out: list[tuple[int, int]] = []
    cur = i
    while cur < j:
        target = int(indptr[cur]) + max_nnz
        nxt = int(np.searchsorted(indptr[cur:j + 1], target, side="right")) - 1 + cur
        if nxt <= cur:
            nxt = cur + 1
        elif nxt > j:
            nxt = j
        out.append((cur, nxt))
        cur = nxt
    return out


def expected_wealth(X, share: np.ndarray | float, threads: int = 1) -> np.ndarray:
    """Exact analytical expected UMI counts and detected genes per cell under Binomial(x, share) thinning.
    Supports CompactCSR, CSR, CSC, other sparse matrices, and dense NumPy arrays in memory-bounded chunks."""
    N = int(X.shape[0])
    if N == 0 or int(X.shape[1]) == 0:
        return np.zeros((2, N), dtype=np.float64)
    sh = np.clip(np.broadcast_to(np.asarray(share, dtype=np.float64), (N,)), 0.0, 1.0)
    exp_tot = np.zeros(N, dtype=np.float64)
    exp_genes = np.zeros(N, dtype=np.float64)
    sub_cap = LEAST // 8

    is_compact = isinstance(X, CompactCSR)
    if is_compact or sp.issparse(X):
        if not is_compact and sp.isspmatrix_csc(X):
            if X.nnz == 0:
                return np.stack([exp_tot, exp_genes])
            for c0, c1 in _row_subblocks(X.indptr, 0, X.shape[1], sub_cap):
                a, b = int(X.indptr[c0]), int(X.indptr[c1])
                if b <= a:
                    continue
                rows = X.indices[a:b]
                x = X.data[a:b].astype(np.float64)
                p = sh[rows]
                pos = x > 0.0
                exp_tot += np.bincount(rows, weights=np.where(pos, p * x, 0.0), minlength=N)
                exp_genes += np.bincount(rows, weights=_det_prob(x, p), minlength=N)
            return np.stack([exp_tot, exp_genes])
        if not is_compact and not sp.isspmatrix_csr(X):
            X = X.tocsr()
        if X.nnz == 0:
            return np.stack([exp_tot, exp_genes])

        def one_block(rng_ij: tuple[int, int]) -> None:
            r0, r1 = rng_ij
            if is_compact:
                sub = X.slice_csr(r0, r1)
                loc_ind, dat = sub.indptr, sub.data
            else:
                a, b = int(X.indptr[r0]), int(X.indptr[r1])
                loc_ind = X.indptr[r0:r1 + 1] - a
                dat = X.data[a:b]
            if len(dat) == 0:
                return
            nn = np.diff(loc_ind)
            some = nn > 0
            if not some.any():
                return
            x = dat.astype(np.float64)
            starts = loc_ind[:-1][some]
            pos = x > 0.0
            row_tot = np.add.reduceat(np.where(pos, x, 0.0), starts, dtype=np.float64)
            exp_tot[r0:r1][some] = sh[r0:r1][some] * row_tot
            p = np.repeat(sh[r0:r1], nn)
            exp_genes[r0:r1][some] = np.add.reduceat(_det_prob(x, p), starts, dtype=np.float64)

        if threads > 1 and X.nnz > sub_cap:
            with worker_pool(threads) as pool:
                for _ in bounded_map(pool, threads, one_block, _row_chunks(X, max_nnz=sub_cap)):
                    pass
        else:
            for rng_ij in _row_chunks(X, max_nnz=sub_cap):
                one_block(rng_ij)
        return np.stack([exp_tot, exp_genes])

    arr = np.asarray(X)
    row_step = max(1, min(TOGETHER, sub_cap // max(X.shape[1], 1)))
    for i in range(0, N, row_step):
        j = min(i + row_step, N)
        x = np.asarray(arr[i:j], dtype=np.float64)
        p = sh[i:j, None]
        pos = x > 0.0
        exp_tot[i:j] = sh[i:j] * np.sum(np.where(pos, x, 0.0), axis=1)
        exp_genes[i:j] = np.sum(_det_prob(x, np.broadcast_to(p, x.shape)), axis=1)
    return np.stack([exp_tot, exp_genes])


def _expected_binomial_log1p_moments(
    x: np.ndarray,
    p: np.ndarray,
    s: np.ndarray,
    need_moments: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Exact binomial expectation of log1p(s * X') for X' ~ Bin(x, p) with x > 0, 0 <= p < 1.
    Uses exact closed-form binomial sums for small integer counts (x <= 8) and mirrored exact binomial
    recurrence on r = min(p, 1 - p) whenever x * r <= MANY / 2 (provably underflow-free for all p in (0, 1)),
    switching smoothly to 4th-order Taylor (eh, var) + 3-point Gauss-Hermite (ex_dn, ex_dn2) when x * r > MANY / 2.
    When need_moments=True, also returns E[log1p(s * X')^2], E[X' * delta(X')], and E[X' * delta(X')^2]
    where delta(k) = log1p(s / (1 + s * (k - 1)))."""
    eh = np.zeros_like(x)
    eh2 = np.zeros_like(x) if need_moments else None
    ex_dn = np.zeros_like(x) if need_moments else None
    ex_dn2 = np.zeros_like(x) if need_moments else None
    pos_p = p > 0.0
    if not np.any(pos_p):
        return eh, eh2, ex_dn, ex_dn2

    last = lambda k_val, add: np.log1p(add / (1.0 + add * (k_val - 1.0)))
    p1, x1, s1 = p[pos_p], x[pos_p], s[pos_p]
    r1 = np.minimum(p1, 1.0 - p1)
    is_int = x1 == np.floor(x1)
    small = is_int & (x1 <= 8.0)
    mid = is_int & (x1 > 8.0) & (x1 * r1 <= MANY / 2)
    large = ~(small | mid)

    o_eh = np.zeros_like(x1)
    o_eh2 = np.zeros_like(x1) if need_moments else None
    o_xdn = np.zeros_like(x1) if need_moments else None
    o_xdn2 = np.zeros_like(x1) if need_moments else None

    if np.any(small):
        ps, xs, ss = p1[small], np.rint(x1[small]).astype(np.int64), s1[small]
        ev = np.zeros_like(ps)
        if need_moments:
            ev2, ed1, ed2 = np.zeros_like(ps), np.zeros_like(ps), np.zeros_like(ps)
        for k in range(1, int(xs.max()) + 1):
            mk = xs >= k
            xm, pm, sm = xs[mk], ps[mk], ss[mk]
            prob = _BINOM_SMALL[xm, k] * (pm ** k) * ((1.0 - pm) ** (xm - k))
            lv = np.log1p(sm * k)
            ev[mk] += prob * lv
            if need_moments:
                dl = last(float(k), sm)
                ev2[mk] += prob * lv * lv
                ed1[mk] += prob * k * dl
                ed2[mk] += prob * k * dl * dl
        o_eh[small] = ev
        if need_moments:
            o_eh2[small], o_xdn[small], o_xdn2[small] = ev2, ed1, ed2

    if np.any(mid):
        pm, xm, sm = p1[mid], x1[mid], s1[mid]
        most = pm > 0.5
        rm = np.where(most, 1.0 - pm, pm)
        ev = np.zeros_like(pm)
        if need_moments:
            ev2, ed1, ed2 = np.zeros_like(pm), np.zeros_like(pm), np.zeros_like(pm)
        # Guaranteed rm <= 0.5 and xm * rm <= MANY / 2 = 32, so (1 - rm)^xm >= 5.4e-20 (underflow-free)
        term = np.exp(xm * np.log1p(-rm))
        # m = 0 corresponds to k = 0 (contributes 0) when ~most, and k = xm when most
        if np.any(most):
            k0 = xm[most]
            s0 = sm[most]
            t0 = term[most]
            lv0 = np.log1p(s0 * k0)
            ev[most] = t0 * lv0
            if need_moments:
                dl0 = last(k0, s0)
                ev2[most] = t0 * lv0 * lv0
                ed1[most] = t0 * k0 * dl0
                ed2[most] = t0 * k0 * dl0 * dl0
        ratio = rm / (1.0 - rm)
        m = 0
        act = np.arange(len(pm))
        max_steps = 2 * MANY
        while len(act) > 0 and m < max_steps:
            m += 1
            go = (xm[act] >= m) & ((m <= xm[act] * rm[act] + 1.0) | (term[act] > 1e-13))
            if not np.any(go):
                break
            act = act[go]
            term[act] *= (xm[act] - m + 1.0) / m * ratio[act]
            kv = np.where(most[act], xm[act] - m, float(m))
            pos_k = kv > 0.0
            if not np.any(pos_k):
                continue
            ak = act[pos_k]
            ka = kv[pos_k]
            sa_k = sm[ak]
            ta_k = term[ak]
            lv = np.log1p(sa_k * ka)
            ev[ak] += ta_k * lv
            if need_moments:
                dl = last(ka, sa_k)
                ev2[ak] += ta_k * lv * lv
                ed1[ak] += ta_k * ka * dl
                ed2[ak] += ta_k * ka * dl * dl
        o_eh[mid] = ev
        if need_moments:
            o_eh2[mid], o_xdn[mid], o_xdn2[mid] = ev2, ed1, ed2

    if np.any(large):
        pl, xl, sl = p1[large], x1[large], s1[large]
        ql = 1.0 - pl
        mu = xl * pl
        vr = mu * ql
        smu = sl * mu
        u = sl / (1.0 + smu)
        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        k3 = vr * (1.0 - 2.0 * pl)
        m4 = 3.0 * vr * vr + vr * (1.0 - 6.0 * pl * ql)
        ev = np.maximum(np.log1p(smu) - 0.5 * vr * u2 + (1.0 / 3.0) * k3 * u3 - 0.25 * m4 * u4, 0.0)
        o_eh[large] = ev
        if need_moments:
            var_f = np.maximum(vr * u2 - k3 * u3 + (2.5 * vr * vr + (11.0 / 12.0) * vr * (1.0 - 6.0 * pl * ql)) * u4, 0.0)
            o_eh2[large] = ev * ev + var_f
            rad = np.sqrt(3.0 * vr)
            y0 = np.maximum(mu, 1.0)
            ym = np.maximum(mu - rad, 1.0)
            yp = np.maximum(mu + rad, 1.0)
            d0, dm, dp_v = last(y0, sl), last(ym, sl), last(yp, sl)
            o_xdn[large] = (4.0 * y0 * d0 + ym * dm + yp * dp_v) / 6.0
            o_xdn2[large] = (4.0 * y0 * d0 * d0 + ym * dm * dm + yp * dp_v * dp_v) / 6.0

    eh[pos_p] = o_eh
    if need_moments:
        eh2[pos_p], ex_dn[pos_p], ex_dn2[pos_p] = o_eh2, o_xdn, o_xdn2
    return eh, eh2, ex_dn, ex_dn2


def mixed(z: np.ndarray) -> np.ndarray:
    """A 64-bit number for every 64-bit number, such that neighbours have nothing in common (the last step of splitmix64, Steele et al. 2014)."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def lots(X, threads: int) -> tuple[np.ndarray, np.ndarray]:
    """A number for every cell and every gene, made from the counts alone (modulo 2^64, order-invariant)."""
    edge = np.unique(np.linspace(0, X.shape[0], X.shape[0] // TOGETHER + 2).astype(np.int64))
    if isinstance(X, CompactCSR):
        genes = mixed(X.raw_gene_sum)

        def part_cells(k):
            i, j = int(edge[k]), int(edge[k + 1])
            sub = X.slice_csr(i, j)
            if sub.nnz == 0:
                return np.zeros(j - i, dtype=np.uint64)
            u = sp.csr_matrix((sub.data.astype(np.uint64), sub.indices, sub.indptr), shape=sub.shape)
            return mixed(u @ genes)

        with worker_pool(threads) as pool:
            return np.concatenate(list(pool.map(part_cells, range(len(edge) - 1)))), genes

    def part(k, of=lambda x: x):
        i, j = edge[k], edge[k + 1]
        a, b = X.indptr[i], X.indptr[j]
        return sp.csr_matrix((of(X.data[a:b].astype(np.uint64)), X.indices[a:b], X.indptr[i:j + 1] - a), shape=(j - i, X.shape[1]))
    with worker_pool(threads) as pool:
        every_part = lambda f: list(pool.map(f, range(len(edge) - 1)))
        cells = every_part(lambda k: mixed(part(k, mixed) @ np.ones(X.shape[1], dtype=np.uint64)))
        genes = mixed(sum(every_part(lambda k: part(k).T @ cells[k])))
        return np.concatenate(every_part(lambda k: mixed(part(k) @ genes))), genes


def anew(cells: np.ndarray, seed: int, draw: int = 0) -> np.ndarray:
    """Other numbers for the cells for every seed and every draw."""
    return mixed(mixed(cells + np.uint64(int(seed) % 2 ** 64)) + np.uint64(draw))


def uniform(cell: np.ndarray, gene: np.ndarray) -> np.ndarray:
    """A number between 0 and 1 from that of a cell and that of a gene."""
    return (mixed(cell + gene) >> np.uint64(11)) * 2.0 ** -53 + 2.0 ** -54


def kept(x: np.ndarray, p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """How many of x molecules are kept if every one is with probability p: the quantile of the binomial law at u."""
    if len(x) == 0:
        return x.copy()
    # Exact IEEE-754 bit-identical fast-path for singleton counts (x == 1)
    one = x == 1
    if one.all():
        most = p > 0.5
        r = np.where(most, 1.0 - p, p)
        u1 = np.where(most, 1.0 - u, u)
        o1 = (u1 > (1.0 - r)).astype(np.float64)
        return np.where(most, 1.0 - o1, o1).astype(x.dtype)
    res = np.empty(len(x), dtype=x.dtype)
    if one.any():
        p1, u1_in = p[one], u[one]
        most1 = p1 > 0.5
        r1 = np.where(most1, 1.0 - p1, p1)
        u1 = np.where(most1, 1.0 - u1_in, u1_in)
        o1 = (u1 > (1.0 - r1)).astype(np.float64)
        res[one] = np.where(most1, 1.0 - o1, o1).astype(x.dtype)
    rest = ~one
    xr, pr, ur = x[rest], p[rest], u[rest]
    n, most = xr.astype(np.float64), pr > 0.5
    r, u_e = np.where(most, 1 - pr, pr), np.where(most, 1 - ur, ur)        # of the rarer kind, kept or left out, there are so many:
    out, many = np.zeros(len(n)), n * r > MANY / 2
    a, b, z = n[many], r[many], ndtri(u_e[many])
    out[many] = np.clip(np.rint(a * b + z * np.sqrt(a * b * (1 - b)) + (1 - 2 * b) * (z * z - 1) / 6), 0, a)       # Cornish and Fisher
    at = np.flatnonzero(~many)
    n, r, u_e, k = n[at], r[at], u_e[at], 0
    term = (1 - r) ** n
    while len(go := np.flatnonzero((u_e > term) & (k < n))):
        k += 1
        at, n, r, u_e, term = at[go], n[go], r[go], u_e[go] - term[go], term[go]
        term = term * (n - k + 1) / k * r / (1 - r)
        out[at] = k
    res[rest] = np.where(most, xr - out, out).astype(x.dtype)
    return res

def alike(size: np.ndarray, x: np.ndarray, X0: np.ndarray) -> np.ndarray:
    """The sizes (cells, depth) of the donors after all arms/axes of the contrast x (1-DOF or multi-DOF q >= 1) have been brought to the same distribution, as far as they differ by more than chance.

    For q = 1, couples the two sides quantile by quantile with James-Stein shrinkage 1 - 1/F. For q >= 2, projects log-size onto the GL(q)-invariant orthogonal contrast subspace Q_t and applies
    the identical quantile coupling along the leading depth-contrast axis (up to q_eff passes until F <= 1), reducing identically to the 1-DOF formula when q = 1."""
    cur = np.asarray(size, dtype=np.float64).copy()
    if len(cur) < 2:
        return cur
    U, _ = nuisance_basis(X0, rtol=1e-10)
    Xa = np.asarray(x, dtype=np.float64)
    if Xa.ndim == 1:
        Xt_p = (Xa - U @ (U.T @ Xa))[:, None]
        q_in = 1
    else:
        Xt_p = Xa - U @ (U.T @ Xa)
        q_in = Xt_p.shape[1]
    if q_in == 1:
        side = Xt_p[:, 0]
        y = np.log(cur)
        y = y - U @ (U.T @ y)
        order = np.argsort(cur, kind="stable")
        up, down = (order[a * side[order] > 1e-12 * max(float(np.abs(Xa).max()), 1e-300)] for a in (1.0, -1.0))
        along, df = float(side @ y) ** 2 / max(float(side @ side), 1e-300), len(cur) - U.shape[1] - 1
        beyond = 1.0 - max(float(y @ y) - along, 0.0) / max(df * along, 1e-300) if df > 0 else 0.0
        if beyond <= 0 or len(up) == 0 or len(down) == 0:
            return cur
        a, b = (np.cumsum(np.abs(side[i])) for i in (up, down))
        a, b = np.round(a / a[-1], 12), np.round(b / b[-1], 12)
        q = np.union1d(a, b)
        length = np.diff(np.r_[0.0, q])
        i, j = (np.minimum(np.searchsorted(c, q - length / 2), len(c) - 1) for c in (a, b))
        inverse, out = length / np.minimum(cur[up[i]], cur[down[j]]), cur.copy()
        for donors, at in ((up, i), (down, j)):
            out[donors] = np.bincount(at, length, len(donors)) / np.maximum(np.bincount(at, inverse, len(donors)), 1e-300)
        return cur * np.round(out / cur, 12) ** beyond

    col_scale = np.maximum(np.max(np.abs(Xa), axis=0), 1e-300)
    Xa_s = Xa / col_scale[None, :]
    Xt_ps = Xa_s - U @ (U.T @ Xa_s)
    if float(np.max(np.abs(Xt_ps))) <= 1e-12:
        return cur
    Qt, _ = nuisance_basis(Xt_ps, rtol=1e-10)
    q_eff = Qt.shape[1]
    df = len(cur) - U.shape[1] - q_eff
    if q_eff == 0 or df <= 0:
        return cur
    for _ in range(q_eff):
        y = np.log(cur)
        y = y - U @ (U.T @ y)
        side = Qt @ (Qt.T @ y)
        along = float(side @ side)
        beyond = 1.0 - (q_eff * max(float(y @ y) - along, 0.0)) / max(df * along, 1e-300)
        if beyond <= 0:
            break
        scale_s = max(float(np.abs(side).max()), 1e-300)
        order = np.argsort(cur, kind="stable")
        up, down = (order[a * side[order] > 1e-12 * scale_s] for a in (1.0, -1.0))
        if len(up) == 0 or len(down) == 0:
            break
        a, b = (np.cumsum(np.abs(side[i])) for i in (up, down))
        a, b = np.round(a / a[-1], 12), np.round(b / b[-1], 12)
        q = np.union1d(a, b)
        length = np.diff(np.r_[0.0, q])
        i, j = (np.minimum(np.searchsorted(c, q - length / 2), len(c) - 1) for c in (a, b))
        inverse, out = length / np.minimum(cur[up[i]], cur[down[j]]), cur.copy()
        for donors, at in ((up, i), (down, j)):
            out[donors] = np.bincount(at, length, len(donors)) / np.maximum(np.bincount(at, inverse, len(donors)), 1e-300)
        nxt = cur * np.round(out / cur, 12) ** beyond
        if float(np.max(np.abs(nxt - cur) / np.maximum(cur, 1e-300))) < 1e-6:
            cur = nxt
            break
        cur = nxt
    return cur


def within_blocks(x: np.ndarray, X0: np.ndarray, blocks: np.ndarray | None) -> np.ndarray:
    """The nuisance design of a contrast between samples of which some belong together: if a block has samples of both sides, what its samples have in common is nuisance, too, or sides that
    differ in every block would not seem to differ beside blocks that differ more."""
    if blocks is None:
        return X0
    Xa = np.asarray(x, dtype=np.float64)
    if Xa.ndim == 1:
        Xa = Xa[:, None]
    member = (np.asarray(blocks)[:, None] == np.unique(blocks)).astype(np.float64)
    return X0 if all(np.all(np.ptp(Xa[m > 0], axis=0) == 0) for m in member.T) else np.column_stack([X0, member])


def donor_effect(y: np.ndarray, donor: np.ndarray, kind: np.ndarray, D: int, M: int) -> np.ndarray:
    """a of y = a[donor] + b[kind] over the cells, least squares, mean 0."""
    n = np.bincount(donor.astype(np.int64) * M + kind, minlength=D * M).reshape(D, M).astype(np.float64)
    share = n / np.maximum(n.sum(axis=0), 1.0)
    a = np.linalg.lstsq(np.diag(n.sum(axis=1)) - share @ n.T, np.bincount(donor, y, D) - share @ np.bincount(kind, y, M), rcond=1e-10)[0]
    return a - a.mean()


def _soft_donor_effect(
    y: np.ndarray,
    donor: np.ndarray,
    lie: np.ndarray,
    cent: np.ndarray,
    sig2: float,
    D: int,
    stays: np.ndarray | None = None,
) -> np.ndarray:
    """Rao-Blackwellized donor_effect integrating over Gaussian thinning responsibilities at SHALLOW depth."""
    M = len(cent)
    idx = np.arange(len(y), dtype=np.int64) if stays is None else np.flatnonzero(stays)
    if len(idx) == 0:
        return np.zeros(D, dtype=np.float64)
    if M <= 1:
        return donor_effect(y[idx], donor[idx], np.zeros(len(idx), dtype=np.int64), D, 1)
    if not (np.isfinite(sig2) and sig2 > 1e-30):
        return donor_effect(y[idx], donor[idx], nearest(lie[idx], cent), D, M)
    c64 = np.asarray(cent, dtype=np.float64)
    c_mean = np.mean(c64, axis=0)
    c_c = c64 - c_mean[None, :]
    c_norm2 = np.sum(c_c * c_c, axis=1)
    inv_2s2 = 1.0 / (2.0 * float(sig2))
    y_mean = float(np.mean(y[idx]))
    n_mat = np.zeros((D, M), dtype=np.float64)
    py = np.zeros(M, dtype=np.float64)
    dy = np.zeros(D, dtype=np.float64)
    step = max(1, min(TOGETHER, (2 ** 20) // max(M, 1)))
    for s0 in range(0, len(idx), step):
        sub = idx[s0:s0 + step]
        lb = np.asarray(lie[sub], dtype=np.float64) - c_mean[None, :]
        d2 = np.maximum(np.sum(lb * lb, axis=1, keepdims=True) + c_norm2[None, :] - 2.0 * (lb @ c_c.T), 0.0)
        logits = -d2 * inv_2s2
        logits -= np.max(logits, axis=1, keepdims=True)
        P = np.exp(logits)
        P /= np.maximum(np.sum(P, axis=1, keepdims=True), 1e-300)
        yb = y[sub] - y_mean
        db = donor[sub]
        np.add.at(n_mat, db, P)
        py += P.T @ yb
        dy += np.bincount(db, yb, D)
    col_sum = n_mat.sum(axis=0)
    share = np.where(col_sum > 1e-300, n_mat / np.maximum(col_sum, 1e-300), 0.0)
    deg = n_mat.sum(axis=1)
    L = np.diag(deg) - share @ n_mat.T
    rhs = dy - share @ py
    act = deg > 1e-300
    a = np.zeros(D, dtype=np.float64)
    if np.count_nonzero(act) >= 2:
        inv_sd = 1.0 / np.sqrt(deg[act])
        L_norm = (inv_sd[:, None] * L[np.ix_(act, act)]) * inv_sd[None, :]
        L_norm = 0.5 * (L_norm + L_norm.T)
        ev, U = np.linalg.eigh(L_norm)
        keep = ev > 1e-3
        if np.any(keep):
            rhs_norm = inv_sd * rhs[act]
            b = U @ np.where(keep, (U.T @ rhs_norm) / np.where(keep, ev, 1.0), 0.0)
            a[act] = inv_sd * b
    return a - a.mean()


def means(A: np.ndarray, group: np.ndarray, groups: int, weight: np.ndarray | None = None) -> np.ndarray:
    """Mean of the rows of A in every group."""
    weight = np.ones(len(group), dtype=A.dtype) if weight is None else weight.astype(A.dtype)
    return np.asarray(sp.csr_matrix((weight, (group, np.arange(len(group)))), shape=(groups, len(group))) @ A) / np.maximum(np.bincount(group, weight, groups), 1)[:, None].astype(A.dtype)


class Logs:
    """H = log(1 + scale x / depth) of counts X, cells x genes, CSR or CompactCSR: products with it, without storing it."""

    def __init__(self, X, scale: float, threads: int, keep: bool = False, power: float = 0.0, centre: np.ndarray | None = None):
        self.X, self.depth, self.scale, self.threads, self.kept = X, np.maximum(totals(X), 1.0), scale, threads, {} if keep else None
        n_pieces = max(int(X.indptr[-1] // LEAST), 1)
        edge = np.searchsorted(X.indptr, np.linspace(0, X.indptr[-1], n_pieces + 1))
        edge[0], edge[-1] = 0, X.shape[0]
        self.pieces = [(int(i), int(j)) for i, j in zip(edge[:-1], edge[1:]) if j > i]
        self.power, self.lift = power, self.depth ** power
        if power:
            self.centre = np.sum(self.over(lambda k: np.asarray(self.piece(k).sum(axis=0)).ravel()), axis=0) / self.lift.sum() if centre is None else centre

    def _raw_slice(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (data, indices, 0-based indptr) for rows [i, j) from either CSR or CompactCSR."""
        if isinstance(self.X, CompactCSR):
            sub = self.X.slice_csr(i, j)
            return sub.data, sub.indices, sub.indptr
        a, b = int(self.X.indptr[i]), int(self.X.indptr[j])
        return self.X.data[a:b], self.X.indices[a:b], self.X.indptr[i : j + 1] - a

    def rows(self, i: int, j: int, data: np.ndarray | None = None, depth: np.ndarray | None = None, indices: np.ndarray | None = None, indptr: np.ndarray | None = None):
        """H of cells i to j, or of the same cells with other counts; the genes not centred."""
        if indices is None or indptr is None or data is None:
            r_dat, r_idx, r_ind = self._raw_slice(i, j)
            if data is None:
                data = r_dat
            if indices is None:
                indices = r_idx
            if indptr is None:
                indptr = r_ind
        n = np.diff(indptr)
        depth = self.depth[i:j] if depth is None else depth
        h = np.repeat((self.scale / depth).astype(np.float32), n)
        h *= data
        np.log1p(h, out=h)
        if self.power:
            h *= np.repeat((depth ** self.power).astype(np.float32), n)
        return sp.csr_matrix((h, indices, indptr), shape=(j - i, self.X.shape[1]))

    def over(self, work) -> list:
        with worker_pool(self.threads) as pool:
            return list(bounded_map(pool, self.threads, work, range(len(self.pieces))))

    def piece(self, k: int):
        """H of piece k: made anew every time, or once and kept (few cells, many products)."""
        if self.kept is None:
            return self.rows(*self.pieces[k])
        if k not in self.kept:
            self.kept[k] = self.rows(*self.pieces[k])
        return self.kept[k]

    def times(self, B: np.ndarray) -> np.ndarray:
        """H B"""
        out = np.empty((self.X.shape[0], B.shape[1]), dtype=B.dtype)

        def one(k):
            i, j = self.pieces[k]
            out[i:j] = self.piece(k) @ B
        self.over(one)
        return out - np.outer(self.lift, self.centre @ B).astype(out.dtype) if self.power else out

    def back(self, R: np.ndarray) -> np.ndarray:
        """H'R"""
        out = np.zeros((self.X.shape[1], R.shape[1]), dtype=R.dtype)
        with worker_pool(self.threads) as pool:
            for part in bounded_map(pool, self.threads, lambda k: self.piece(k).T @ R[slice(*self.pieces[k])], range(len(self.pieces))):
                out += part
        return out - np.outer(self.centre, self.lift @ R).astype(out.dtype) if self.power else out

    def with_fewer(
        self,
        share: np.ndarray,
        cells: np.ndarray,
        genes: np.ndarray,
        B: np.ndarray | None = None,
        weight: np.ndarray | None = None,
        mode: str = "counts",
    ):
        """Thin molecules by share[c] per cell.

        mode:
          - "counts": legacy flat X.data-shaped array (for backward-compatible direct callers on CSR)
          - "none":   compute only (None, step, noise) with zero full-matrix copy
          - "wealth": compute only (wealth_2xN, step, noise) with zero full-matrix copy
          - "packed": stream zero-stripped thinned chunks into a CompactCSR (~1.2 B/nnz) with zero CSR copy!
        """
        N, G = int(self.X.shape[0]), int(self.X.shape[1])
        step = None if B is None else np.zeros((N, B.shape[1]), dtype=np.float64)
        noise = np.zeros((N, 2), dtype=np.float64)

        if mode == "counts":
            if isinstance(self.X, CompactCSR):
                # Materialize into CompactCSR when X is already CompactCSR
                mode = "packed"
            else:
                counts = self.X.data.copy()
                def one_c(k):
                    i, j = self.pieces[k]
                    a, b = int(self.X.indptr[i]), int(self.X.indptr[j])
                    loc_ind = self.X.indptr[i : j + 1] - a
                    cell = np.repeat(np.arange(i, j), np.diff(loc_ind))
                    cut = np.flatnonzero(share[cell] < 1)
                    if len(cut) == 0:
                        return
                    data, at, gene = counts[a:b], cell[cut], self.X.indices[a:b][cut]
                    data[cut] = kept(data[cut], share[at], uniform(cells[at], genes[gene]))
                    if B is None:
                        return
                    depth = np.maximum(np.bincount(cell - i, data, j - i), 1.0)
                    change = self.rows(i, j, data, depth, self.X.indices[a:b], loc_ind)
                    change.data -= self.rows(i, j, self.X.data[a:b], None, self.X.indices[a:b], loc_ind).data
                    step[i:j], lift = change @ B, depth ** self.power
                    if self.power:
                        step[i:j] -= np.outer(lift - self.lift[i:j], self.centre @ B)
                    last = lambda x, add: np.log1p(add / (1 + add * (x - 1)))
                    new = np.where(data[cut] > 0, last(np.maximum(data[cut], 1), (self.scale / depth)[at - i]), 0.0) * lift[at - i]
                    orig = self.X.data[a:b][cut]
                    old_step = np.where(orig > 0, last(np.maximum(orig, 1), (self.scale / self.depth)[at]), 0.0) * self.lift[at]
                    for q, old in enumerate((old_step, new)):
                        noise[i:j, q] = np.bincount(at - i, weight[gene] * data[cut] * old * new, j - i)
                self.over(one_c)
                return counts, step, noise

        w_out = np.zeros((2, N), dtype=np.float64) if mode == "wealth" else None
        ones_g = np.ones(G, dtype=np.uint64) if mode == "packed" else None

        def one_stream(k):
            i, j = self.pieces[k]
            m = j - i
            orig_data, loc_idx, loc_ind = self._raw_slice(i, j)
            lens = np.diff(loc_ind)
            cell = np.repeat(np.arange(i, j), lens)
            cut = np.flatnonzero(share[cell] < 1)
            if len(cut) == 0:
                thinned = orig_data
            else:
                thinned = orig_data.copy()
                at, gene = cell[cut], loc_idx[cut]
                thinned[cut] = kept(thinned[cut], share[at], uniform(cells[at], genes[gene]))
                if B is not None:
                    depth = np.maximum(np.bincount(cell - i, thinned, m), 1.0)
                    change = self.rows(i, j, thinned, depth, loc_idx, loc_ind)
                    change.data -= self.rows(i, j, orig_data, None, loc_idx, loc_ind).data
                    step[i:j], lift = change @ B, depth ** self.power
                    if self.power:
                        step[i:j] -= np.outer(lift - self.lift[i:j], self.centre @ B)
                    last = lambda x, add: np.log1p(add / (1 + add * (x - 1)))
                    new = np.where(thinned[cut] > 0, last(np.maximum(thinned[cut], 1), (self.scale / depth)[at - i]), 0.0) * lift[at - i]
                    orig_cut = orig_data[cut]
                    old_step = np.where(orig_cut > 0, last(np.maximum(orig_cut, 1), (self.scale / self.depth)[at]), 0.0) * self.lift[at]
                    for q_i, old in enumerate((old_step, new)):
                        noise[i:j, q_i] = np.bincount(at - i, weight[gene] * thinned[cut] * old * new, m)

            if mode == "none":
                return None
            if mode == "wealth":
                some = lens > 0
                if some.any():
                    starts = loc_ind[:-1][some]
                    w_out[0, i:j][some] = np.add.reduceat(thinned, starts, dtype=np.float64)
                    w_out[1, i:j][some] = np.add.reduceat((thinned > 0).astype(np.int32), starts, dtype=np.float64)
                return None

            # mode == "packed": strip zeros & pack piece k into compact (q_c, dc_c, dx_c) right inside worker thread!
            nz = thinned != 0
            if nz.all():
                c_dat, c_idx, c_ind = thinned, loc_idx.astype(np.int32, copy=False), loc_ind.astype(np.int64, copy=False)
            else:
                c_dat = thinned[nz]
                c_idx = loc_idx[nz].astype(np.int32, copy=False)
                c_ind = np.empty(m + 1, dtype=np.int64)
                c_ind[0] = 0
                c_lens_nz = np.zeros(m, dtype=np.int64)
                some = lens > 0
                if some.any():
                    c_lens_nz[some] = np.add.reduceat(nz.astype(np.int64), loc_ind[:-1][some])
                np.cumsum(c_lens_nz, out=c_ind[1:])
            c_lens = np.diff(c_ind)
            rt = np.zeros(m, dtype=np.float64)
            rp = np.zeros(m, dtype=np.int32)
            h0 = np.zeros(m, dtype=np.uint64)
            gsum = np.zeros(G, dtype=np.uint64)
            if len(c_dat) > 0:
                some = c_lens > 0
                if some.any():
                    starts = c_ind[:-1][some]
                    rt[some] = np.add.reduceat(c_dat, starts, dtype=np.float64)
                    rp[some] = np.add.reduceat((c_dat > 0).astype(np.int32), starts, dtype=np.int32)
                u_dat = c_dat.astype(np.uint64)
                h0 = mixed(sp.csr_matrix((mixed(u_dat), c_idx, c_ind), shape=(m, G)) @ ones_g)
                gsum = (sp.csr_matrix((u_dat, c_idx, c_ind), shape=(m, G)).T @ h0).astype(np.uint64, copy=False)
            e_cnt = np.zeros(m, dtype=np.int64)
            if len(c_dat) > 0:
                q_c, dc_c, dx_c = pack_csr_arrays(c_idx, c_dat, c_ind, G)
                some = c_lens > 0
                if some.any():
                    e_cnt[some] = np.add.reduceat((q_c == 0).astype(np.int64), c_ind[:-1][some])
            else:
                q_c = np.empty(0, dtype=np.uint8)
                dc_c = np.empty(0, dtype=_delta_dtype(G))
                dx_c = np.empty(0, dtype=self.X.dtype)
            return (i, j, c_ind, e_cnt, q_c, dc_c, dx_c, rt, rp, h0, gsum)

        if mode in ("none", "wealth"):
            self.over(one_stream)
            return (None if mode == "none" else w_out), step, noise

        # Stream into pre-allocated flat q (nnz <= X.nnz -> ZERO q concatenation copy & O(1)-dispatch gather_csr!)
        q_pre = np.empty(int(self.X.nnz), dtype=np.uint8)
        dc_b = _ChunkBuilder(_delta_dtype(G))
        dx_b = _ChunkBuilder(self.X.dtype)
        indptr = np.empty(N + 1, dtype=np.int64)
        esc_ptr = np.empty(N + 1, dtype=np.int64)
        indptr[0] = 0
        esc_ptr[0] = 0
        row_totals = np.zeros(N, dtype=np.float64)
        row_pos = np.zeros(N, dtype=np.int32)
        cell_h0 = np.zeros(N, dtype=np.uint64)
        raw_gene_sum = np.zeros(G, dtype=np.uint64)
        nnz_acc = 0
        esc_acc = 0
        with worker_pool(self.threads) as pool:
            for i, j, c_ind, e_cnt, q_c, dc_c, dx_c, rt, rp, h0, gsum in bounded_map(pool, self.threads, one_stream, range(len(self.pieces))):
                c_nnz = int(c_ind[-1])
                indptr[i + 1 : j + 1] = nnz_acc + c_ind[1:]
                if c_nnz > 0:
                    q_pre[nnz_acc : nnz_acc + c_nnz] = q_c
                nnz_acc += c_nnz
                np.cumsum(e_cnt, out=esc_ptr[i + 1 : j + 1])
                esc_ptr[i + 1 : j + 1] += esc_acc
                esc_acc = int(esc_ptr[j])
                row_totals[i:j] = rt
                row_pos[i:j] = rp
                cell_h0[i:j] = h0
                raw_gene_sum = (raw_gene_sum + gsum).astype(np.uint64, copy=False)
                dc_b.append(dc_c)
                dx_b.append(dx_c)
        packed = CompactCSR(
            shape=(N, G), dtype=self.X.dtype, indptr=indptr, esc_ptr=esc_ptr,
            q=q_pre[:nnz_acc], dc=dc_b.finish(), dx=dx_b.finish(),
            row_totals=row_totals, row_pos=row_pos, cell_h0=cell_h0,
            raw_gene_sum=raw_gene_sum, has_sorted_indices=True,
        )
        return packed, step, noise

    def expected_with_fewer(
        self,
        share: np.ndarray,
        B: np.ndarray,
        weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Deterministic analytical expectation of (step, noise, var_b) under Binomial(x, share) thinning.
        var_b has shape (N, K): per-cell, per-axis variance of step = (H' - H) B.
        Streams CSR or CompactCSR sub-blocks capped at <= LEAST // 32 (2**15) nonzeros via _raw_slice so peak memory
        stays strictly bounded even at million-cell scale. 100% seed-independent and contrast-blind given share."""
        N = int(self.X.shape[0])
        sh = np.clip(np.broadcast_to(np.asarray(share, dtype=np.float64), (N,)), 0.0, 1.0)
        step = np.zeros((N, B.shape[1]), dtype=np.float64)
        noise = np.zeros((N, 2), dtype=np.float64)
        var_b = np.zeros((N, B.shape[1]), dtype=np.float64)
        if not np.any(sh < 1.0):
            return step, noise, var_b
        B2 = np.square(B.astype(np.float64))
        cB = (self.centre @ B) if self.power else None
        sub_cap = LEAST // 32
        last = lambda x_val, add: np.log1p(add / (1.0 + add * (x_val - 1.0)))

        def one(k: int) -> None:
            i, j = self.pieces[k]
            for r0, r1 in _row_subblocks(self.X.indptr, i, j, sub_cap):
                sh_loc = sh[r0:r1]
                if not np.any(sh_loc < 1.0):
                    continue
                d_new = np.where(sh_loc < 1.0, np.maximum(sh_loc * self.depth[r0:r1], 1.0), self.depth[r0:r1])
                lift_new = d_new ** self.power
                if int(self.X.indptr[r1]) <= int(self.X.indptr[r0]):
                    if self.power:
                        step[r0:r1] = -np.outer(lift_new - self.lift[r0:r1], cB)
                    continue
                orig_data, indices_loc, indptr_loc = self._raw_slice(r0, r1)
                n_nz = len(orig_data)
                if n_nz == 0:
                    if self.power:
                        step[r0:r1] = -np.outer(lift_new - self.lift[r0:r1], cB)
                    continue
                nn = np.diff(indptr_loc)
                cell = np.repeat(np.arange(r0, r1), nn)
                p_all = sh[cell]
                x_all = orig_data.astype(np.float64)
                cut = np.flatnonzero((p_all < 1.0) & (x_all > 0.0))
                if len(cut) == 0:
                    if self.power:
                        step[r0:r1] = -np.outer(lift_new - self.lift[r0:r1], cB)
                    continue
                at = cell[cut]
                at_loc = at - r0
                gene = indices_loc[cut]
                pa = p_all[cut]
                xa = x_all[cut]
                sa = (self.scale / d_new)[at_loc]
                la = lift_new[at_loc]
                s_old = (self.scale / self.depth)[at]
                l_old = self.lift[at]

                eh, eh2, ex_dn, ex_dn2 = _expected_binomial_log1p_moments(xa, pa, sa, need_moments=True)
                h_old = np.log1p(s_old * xa) * l_old
                diff_data = np.zeros(n_nz, dtype=np.float64)
                diff_data[cut] = eh * la - h_old
                diff_csr = sp.csr_matrix((diff_data, indices_loc, indptr_loc), shape=(r1 - r0, self.X.shape[1]))
                step[r0:r1] = diff_csr @ B
                if self.power:
                    step[r0:r1] -= np.outer(lift_new - self.lift[r0:r1], cB)
                diff_data.fill(0.0)
                diff_data[cut] = np.maximum(eh2 - eh * eh, 0.0) * (la * la)
                vh_csr = sp.csr_matrix((diff_data, indices_loc, indptr_loc), shape=(r1 - r0, self.X.shape[1]))
                var_b[r0:r1] = vh_csr @ B2
                if weight is not None:
                    old_step = last(np.maximum(xa, 1.0), s_old) * l_old
                    noise[r0:r1, 0] = np.bincount(at_loc, weight[gene] * old_step * ex_dn * la, r1 - r0)
                    noise[r0:r1, 1] = np.bincount(at_loc, weight[gene] * ex_dn2 * (la * la), r1 - r0)

        self.over(one)
        return step, noise, var_b

    def noise(self, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The noise of H, summed over the genes with these weights for every cell, and over the cells for every gene."""
        out = np.zeros(self.X.shape[0])

        def one(k):
            i, j = self.pieces[k]
            orig_data, loc_idx, loc_ind = self._raw_slice(i, j)
            part = self.rows(i, j, orig_data, None, loc_idx, loc_ind)
            x = orig_data.astype(np.float64)
            add = np.repeat(self.scale / self.depth[i:j], np.diff(part.indptr))
            part.data = np.where(x > 0, x * np.square(np.log1p(add / (1 + add * (np.maximum(x, 1.0) - 1.0))) * np.repeat(self.lift[i:j], np.diff(part.indptr))), 0.0)
            out[i:j] = part @ weight
            return np.asarray(part.sum(axis=0)).ravel()
        g_acc = np.zeros(self.X.shape[1], dtype=np.float64)
        with worker_pool(self.threads) as pool:
            for g_part in bounded_map(pool, self.threads, one, range(len(self.pieces))):
                g_acc += g_part
        return out, g_acc

def fitted(H: Logs, B: np.ndarray):
    """How much the axes of the embedding H B are fitted to the noise of the very cells that they were learnt from.

    Let S be the sum of h'h over all cells but one, h the row of that cell, and v an axis with eigenvalue s: (S + h'h) v = s v, so v = (s - S)^-1 h' (h v), and the place h v of the
    cell is 1 / (1 - w T) times what it would be on an axis learnt without it, w the noise of the cell, T the diagonal of (s - S)^-1, averaged over the genes with their shares p in the
    noise. For many cells and genes it follows from the noise alone (Silverstein and Bai 1995): T = sum over genes of p / (s - p W), W = sum over cells of w / (1 - w T). The smallest s
    with a solution is the edge of the noise; axes that are noise only have the T of the edge. White noise: 1 / (1 - w T) = 1 + sqrt(genes / cells) there (Marchenko and Pastur 1967).

    B may be any map from the counts. Which weights the genes had in the embedding is told by the covariance of counts and places: for principal components it is B itself, 0 for genes that
    were not used. T counts as far as B is explained like this. Returned: centre and axes of the places, T of every axis, noise of every cell, weights of the genes."""
    Y = H.times(B)
    centre = Y.mean(axis=0)
    Y -= centre
    size, turn = np.linalg.eigh(Y.T @ Y)
    A = H.back(Y) @ np.linalg.pinv(Y.T @ Y, rcond=1e-12, hermitian=True)
    weight = np.maximum((A * B).sum(axis=1), 0.0) / np.maximum(np.square(A).sum(axis=1), 1e-300)
    like = 1 - np.square(B - weight[:, None] * A).sum() / max(np.square(B).sum(), 1e-300)
    w, gene = H.noise(weight)
    p = (gene * weight)[gene * weight > 0]
    if len(p) == 0:                                                  # the counts say nothing about the places
        return centre, turn, np.zeros(len(size)), w, weight
    p /= p.sum()
    T = np.geomspace(1e-4, 1 - 1e-6, FINE) / w.max()
    W = np.array([(w / (1 - w * t)).sum() for t in T])
    low = np.full(FINE, p.max())
    high = low + 1 / (T * W)
    for _ in range(50):
        middle = (low + high) / 2
        above = np.array([(p / (m - p)).sum() for m in middle]) > T * W
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    s = high * W
    edge = int(np.argmin(s)) + 1
    return centre, turn, max(like, 0.0) * np.interp(-size, -s[:edge], T[:edge]), w, weight


def encoder(H: Logs, Z: np.ndarray, donor: np.ndarray, D: int, test: np.ndarray, exact: float, enough: float = 0.95) -> tuple[np.ndarray, float]:
    """B, genes x coordinates, of Z = own mean of the donor + H B, and the share of the left-out cells' places that it explains. Least squares by block conjugate gradients, all
    coordinates at once (O'Leary 1980), until a step takes away less than a twentieth of what is left unexplained in the cells left out (test), or a share is left that does not count
    (exact). In double precision: leaves are made from what comes of it, and they are to be the same whatever the order of the cells under any row permutation."""
    learn = (~test).astype(np.float64)[:, None]
    own = lambda A: A - means(A, donor, D, learn[:, 0])[donor]       # without the mean of the donor
    product = lambda A, C: (A * learn).T @ C
    R, B, left = own(Z.astype(np.float64)), np.zeros((H.X.shape[1], Z.shape[1])), 1.0
    total = float(np.square(R[test]).sum())
    P = H.back(R * learn)
    Q = own(H.times(P))
    while total > 0:
        inverse = np.linalg.pinv(product(Q, Q), rcond=1e-7, hermitian=True)
        step = inverse @ product(Q, R)
        R -= Q @ step
        now = float(np.square(R[test]).sum()) / total
        if now < left:
            B += P @ step
        before, left = left, min(left, now)
        if now > enough * before or now < exact:
            break
        S = H.back(R * learn)
        HS = own(H.times(S))
        turn = inverse @ product(Q, HS)
        P, Q = S - P @ turn, HS - Q @ turn
        size = np.sqrt(np.square(Q).sum(axis=0)).clip(1e-30)
        P /= size
        Q /= size
    return B, 1 - left


def downhill(left, at: float, wide: float, exact: float) -> float:
    """Where left is lowest: downhill in steps of this width; then to the lowest point of the parabola through three points, each time a quarter as far apart, until they differ by less than a
    tenth, or what is left does not count (exact)."""
    known = {}

    def of(k):
        if k not in known:
            known[k] = left(k)
        return known[k]
    while of(at) > exact and of(best := min((at - wide, at + wide), key=of)) < 0.9 * of(at):
        at = best
    while of(at) > exact and max(a := of(at - wide), c := of(at + wide)) > of(at) / 0.9:
        of(at + wide * float(np.clip((a - c) / 2 / max(a - 2 * of(at) + c, 1e-300), -1.0, 1.0)))
        at, wide = min(known, key=known.get), wide / 4
    return at


def best_scale(X, Z: np.ndarray, donor: np.ndarray, D: int, test: np.ndarray, exact: float, threads: int) -> tuple[float, float]:
    """How the counts were transformed when the embedding was made: the scale of the logarithm (10,000 counts per cell, their median, a million, ...), and the power of depth with which places
    spread. With them the counts leave least of the places of left-out cells unexplained. The scale, in steps of a factor of four from the mean depth, is found for three powers: 0 (counts were
    brought to one total), 1/2 (to one level of noise, as Pearson's residuals are) and 1 (they were not changed). From the best of them on power and scale are found in turn, the power to a
    sixteenth, so that it is 0 where there is none. The scale has to be exact: a wrong one puts all cells that leave molecules out a little to one side."""
    A = (Z - means(Z, donor, D)[donor]).astype(np.float64)
    Z = Z @ np.linalg.eigh(A.T @ A)[1][:, -8:]                    # the widest axes tell it as well as all
    start = float(totals(X).sum()) / X.shape[0]
    left = lru_cache(maxsize=None)(lambda k, power: 1 - encoder(Logs(X, start * 4.0 ** k, threads, True, power), Z, donor, D, test, exact, 0.9)[1])
    k, power = min(((downhill(lambda k: left(k, power), 0.0, 1.0, exact), power) for power in (0.0, 0.5, 1.0)), key=lambda at: left(*at))
    for _ in range(ROUNDS):
        before, power = power, round(16 * downhill(lambda p: left(k, p), power, 0.5, exact)) / 16
        if power == before:
            break
        k = downhill(lambda k: left(k, power), k, 1.0, exact)
    return start * 4.0 ** k, power


def nearest(Z: np.ndarray, centre: np.ndarray, together: int = 2 ** 26) -> np.ndarray:
    """The centre next to every row of Z."""
    half, step = np.square(centre).sum(axis=1) / 2, together // len(centre) + 1
    return np.concatenate([np.argmax(Z[i:i + step] @ centre.T - half, axis=1) for i in range(0, len(Z), step)])


def stand_in(Z: np.ndarray, donor: np.ndarray, stays: np.ndarray) -> np.ndarray:
    """For every cell its number among those that stay; for one that goes, that of the nearest of its donor."""
    number, Z = np.cumsum(stays) - 1, Z.astype(np.float64)           # exact: places are whole multiples of a power of two
    for d in np.unique(donor[~stays]):
        here = donor == d
        goes, there = np.flatnonzero(here & ~stays), np.flatnonzero(here & stays)
        number[goes] = number[there[nearest(Z[goes], Z[there])]]
    return number


def expected_thinned_embedding(
    Z: np.ndarray,
    X,
    share: np.ndarray | float,
    B: np.ndarray,
    scale: float,
    power: float = 0.0,
    centre: np.ndarray | None = None,
    fitted_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    threads: int = 1,
) -> np.ndarray:
    """Deterministic analytical expected thinned embedding E[Z'] under Binomial(X, share) thinning.
    Handles p == 0, p == 1, zero-UMI cells, CompactCSR, sparse CSR/CSC, dense arrays, power != 0, centre,
    B projection, and optional fitted() resolvent. 100% seed-independent and contrast-blind given share."""
    Z64 = np.asarray(Z, dtype=np.float64)
    N = int(X.shape[0])
    sh = np.clip(np.broadcast_to(np.asarray(share, dtype=np.float64), (N,)), 0.0, 1.0)
    if N == 0 or not np.any(sh < 1.0):
        return np.asarray(Z, dtype=np.float32).copy()

    if isinstance(X, CompactCSR) or sp.isspmatrix_csr(X):
        X_use = X
    elif sp.issparse(X):
        X_use = X.tocsr()
    else:
        arr = np.asarray(X)
        parts = [sp.csr_matrix(np.maximum(arr[i:i + TOGETHER], 0)) for i in range(0, N, TOGETHER)]
        X_use = sp.vstack(parts, format="csr") if len(parts) > 1 else parts[0]

    B64 = np.asarray(B, dtype=np.float64)
    H = Logs(X_use, scale, threads, power=power, centre=centre)
    if fitted_params is not None:
        mean_f, turn, T_fit, w_fit, weight = fitted_params
        B_use = B64 @ turn
        step, noise, _ = H.expected_with_fewer(sh, B_use, weight)
        old = H.times(B_use) - mean_f @ turn
        move = (old + step - noise[:, :1] * T_fit * old) / (1.0 - np.minimum(noise[:, 1:], w_fit.max()) * T_fit) - old
        return (Z64 + move @ turn.T).astype(np.float32)

    step, _, _ = H.expected_with_fewer(sh, B64, None)
    return (Z64 + step).astype(np.float32)


def at_equal_depth(Z: np.ndarray, X, donor: np.ndarray, leaf: np.ndarray, x: np.ndarray, X0: np.ndarray, seed: int, threads: int):
    """Both sides of the contrast x between donors (nuisance design X0) brought to the same distribution of depth per cell, in the embedding Z and in the counts X (cells x genes, CSR):
    molecules are left out at random, and cells lie where they would lie without them. leaf: population of every cell in Z. A function that gives, for look number 0, 1, ... at the study, each
    time with other molecules left out, all as the seed says: the places of the cells, their counts, and which ones have enough left (the others get none). None if nothing has to be done."""
    N, D, M = len(donor), len(x), int(leaf.max()) + 1
    H = Logs(X, 1.0, threads)
    level = np.log(H.depth)
    donor_order = np.lexsort((np.bincount(donor, H.depth, D), np.bincount(donor, minlength=D)))                  # nothing depends on what the donors are called, not even the last digit
    donor, x, X0 = np.argsort(donor_order)[donor], x[donor_order], X0[donor_order]
    differ = lambda kind: alike(depth := np.exp(donor_effect(level, donor, kind, D, M)), x, X0) / depth      # the share of its molecules that every donor keeps
    if min(differ(leaf).min(), differ(np.zeros_like(leaf)).min()) == 1:              # neither in the same places nor on the whole do the sides differ by more than chance
        return None
    cells, genes = lots(X, threads)
    order, columns = np.lexsort((cells, H.depth)), np.argsort(genes, kind="stable")

    def some(most):
        """Cells of every depth, not more than most, and the tenth of them that is left out to judge by. Cells and genes in an order of their own: whatever their order in the table, all
        sums are the same to the last digit."""
        at = order[np.linspace(0, N - 1, min(N, most)).astype(np.int64)]
        Y = X[at][:, columns]
        Y.sort_indices()
        return Y, Z[at], donor[at], D, np.arange(len(at)) % 10 == 5, 1 / N
    scale, power = best_scale(*some(FEW), threads)
    Y, *of_cells = some(ENOUGH)
    Y = Logs(Y, scale, threads, True, power)
    B, centre = np.empty((X.shape[1], Z.shape[1])), np.zeros(X.shape[1])
    B[columns] = encoder(Y, *of_cells)[0]
    if power:
        centre[columns] = Y.centre
    del Y, of_cells
    H = Logs(X, scale, threads, power=power, centre=centre)
    mean, turn, T, w, weight = fitted(H, B)
    B = B @ turn
    old = H.times(B)
    code = donor.astype(np.int64) * M + leaf
    n = np.bincount(code, minlength=D * M).reshape(D, M, 1).astype(np.float64)
    of_donors = lambda A: means(A.astype(np.float64), code, D * M).reshape(D, M, -1)
    apart = lambda A, n=n: A - (n * A).sum(axis=0) / np.maximum(n.sum(axis=0), 1)
    left = Z @ turn - old                                            # of the places by the map
    rest, free = apart(of_donors(left)), np.maximum(n - 1, 0.0)
    left -= means(left, code, D * M)[code]
    old = old - mean @ turn
    grid = 2.0 ** (np.floor(np.log2(Z.std() or 1.0)) - 16)           # places to five digits: later ones hang on the order in which sums are taken and on the machine, and leaves on any
    w_max = float(w.max())
    n_safe = np.maximum(n.ravel(), 1.0)
    free_scale = (n / np.maximum(free, 1.0)).reshape(D, M, 1)

    slope = lambda x_v, y_v, w_v: float(np.clip((w_v * x_v * y_v).sum() / max((w_v * x_v * x_v).sum(), 1e-300), 0.0, 1.0))

    def with_fewer(share, draw, mode: str = "packed"):
        """Where the cells lie once every molecule of a cell has been kept with this probability, and (optionally) the compact counts."""
        counts, step, noise = H.with_fewer(share, anew(cells, seed, draw), genes, B, weight, mode=mode)
        by_donor = of_donors(step)
        by_flat = by_donor.reshape(D * M, -1)
        effect = apart(by_donor)
        # Tile within(old + step, step - usual) & within(old + step, left) in 8,192-row blocks (zero full N x K temporaries!)
        sum_ws = np.zeros(D * M, dtype=np.float64)
        sum_wl = np.zeros(D * M, dtype=np.float64)
        for s0 in range(0, N, 8192):
            s1 = min(s0 + 8192, N)
            c_b = code[s0:s1]
            there_b = old[s0:s1] + step[s0:s1]
            diff_b = step[s0:s1] - by_flat[c_b]
            sum_ws += np.bincount(c_b, weights=(there_b * diff_b).sum(axis=1), minlength=D * M)
            sum_wl += np.bincount(c_b, weights=(there_b * left[s0:s1]).sum(axis=1), minlength=D * M)
        ws_mat = (sum_ws / n_safe).reshape(D, M, 1) * free_scale
        wl_mat = (sum_wl / n_safe).reshape(D, M, 1) * free_scale
        gone = slope(effect, rest, n)
        hidden = round(slope(apart(ws_mat, free), wl_mat, free), 2)
        fit = (1.0 - hidden) * T
        # Tile in-place displacement and projection back to Z coordinates (saves ~1.5 GB on 1.26M!)
        out_Z = np.empty_like(Z, dtype=np.float32)
        turn_T = turn.T
        for s0 in range(0, N, 8192):
            s1 = min(s0 + 8192, N)
            u_b = by_flat[code[s0:s1]]
            st_b = step[s0:s1]
            st_b -= hidden * (st_b - u_b)
            o_b = old[s0:s1]
            mv_b = (o_b + st_b - noise[s0:s1, :1] * fit * o_b) / (1.0 - np.minimum(noise[s0:s1, 1:], w_max) * fit) - o_b - gone * u_b
            out_Z[s0:s1] = (np.rint((Z[s0:s1] + mv_b @ turn_T) / grid) * grid).astype(np.float32)
        del step, noise
        return out_Z, counts

    def expected_places(share, return_var: bool = False, match_var: bool = False):
        """Deterministic analytical expectation of where cells lie under Binomial(X, share) thinning (tiled in 8,192-row blocks).
        When match_var=True, restores per-axis within-(donor, leaf) thinning variance deterministically
        so reference-tree quantization sees matched first and second moments across thinned and unthinned donors."""
        step, noise, var_b = H.expected_with_fewer(share, B, weight)
        by_donor = of_donors(step)
        by_flat = by_donor.reshape(D * M, -1)
        effect = apart(by_donor)
        sum_ws = np.zeros(D * M, dtype=np.float64)
        sum_wl = np.zeros(D * M, dtype=np.float64)
        sum_vb = np.zeros(D * M, dtype=np.float64)
        for s0 in range(0, N, 8192):
            s1 = min(s0 + 8192, N)
            c_b = code[s0:s1]
            st_b = step[s0:s1]
            there_b = old[s0:s1] + st_b
            diff_b = st_b - by_flat[c_b]
            sum_ws += np.bincount(c_b, weights=(there_b * diff_b).sum(axis=1), minlength=D * M)
            sum_wl += np.bincount(c_b, weights=(there_b * left[s0:s1]).sum(axis=1), minlength=D * M)
            sum_vb += np.bincount(c_b, weights=var_b[s0:s1].sum(axis=1), minlength=D * M)
        ws_mat = (sum_ws / n_safe).reshape(D, M, 1) * free_scale
        wl_mat = (sum_wl / n_safe).reshape(D, M, 1) * free_scale
        v_dm = (sum_vb / n_safe).reshape(D, M, 1)
        n_m = np.maximum(n.sum(axis=0), 1.0)
        extra_denom = float(((n > 0) * (1.0 - n / n_m) * v_dm).sum())
        gone = float(np.clip((n * effect * rest).sum() / max((n * effect * effect).sum() + extra_denom, 1e-300), 0.0, 1.0))
        hidden = round(slope(apart(ws_mat + v_dm, free), wl_mat, free), 2)
        fit = (1.0 - hidden) * T
        h2 = (1.0 - hidden) ** 2
        turn_T = turn.T
        K_dim = Z.shape[1]
        var_eff = np.empty(N, dtype=np.float64) if return_var else None

        if not match_var:
            out_Z = np.empty_like(Z, dtype=np.float32)
            for s0 in range(0, N, 8192):
                s1 = min(s0 + 8192, N)
                u_b = by_flat[code[s0:s1]]
                st_b = step[s0:s1]
                st_b -= hidden * (st_b - u_b)
                o_b = old[s0:s1]
                denom_b = 1.0 - np.minimum(noise[s0:s1, 1:], w_max) * fit
                mv_b = (o_b + st_b - noise[s0:s1, :1] * fit * o_b) / denom_b - o_b - gone * u_b
                out_Z[s0:s1] = (np.rint((Z[s0:s1].astype(np.float64) + mv_b @ turn_T) / grid) * grid).astype(np.float32)
                if return_var:
                    var_eff[s0:s1] = (h2 * var_b[s0:s1] / (np.maximum(denom_b, 1e-6) ** 2)).sum(axis=1)
            del step, noise, var_b
            return (out_Z, var_eff) if return_var else out_Z

        # match_var=True: overwrite step in-place with Y_det = Z_det @ turn to avoid extra N x K float64 allocations
        sum_y = np.zeros((D * M, K_dim), dtype=np.float64)
        sum_vthin = np.zeros((D * M, K_dim), dtype=np.float64)
        sum_y_all = np.zeros(K_dim, dtype=np.float64)
        for s0 in range(0, N, 8192):
            s1 = min(s0 + 8192, N)
            c_b = code[s0:s1]
            u_b = by_flat[c_b]
            st_b = step[s0:s1]
            st_b -= hidden * (st_b - u_b)
            o_b = old[s0:s1]
            denom_b = 1.0 - np.minimum(noise[s0:s1, 1:], w_max) * fit
            mv_b = (o_b + st_b - noise[s0:s1, :1] * fit * o_b) / denom_b - o_b - gone * u_b
            y_b = (Z[s0:s1].astype(np.float64) + mv_b @ turn_T) @ turn
            step[s0:s1] = y_b
            sum_y_all += y_b.sum(axis=0)
            vt_b = h2 * var_b[s0:s1] / (np.maximum(denom_b, 1e-6) ** 2)
            if return_var:
                var_eff[s0:s1] = vt_b.sum(axis=1)
            for k_i in range(K_dim):
                sum_y[:, k_i] += np.bincount(c_b, weights=y_b[:, k_i], minlength=D * M)
                sum_vthin[:, k_i] += np.bincount(c_b, weights=vt_b[:, k_i], minlength=D * M)
        del noise, var_b

        mu_dm_flat = sum_y / n_safe[:, None]
        mean_y = sum_y_all / max(N, 1)
        sum_dev2 = np.zeros((D * M, K_dim), dtype=np.float64)
        sum_gvar = np.zeros(K_dim, dtype=np.float64)
        for s0 in range(0, N, 8192):
            s1 = min(s0 + 8192, N)
            c_b = code[s0:s1]
            y_b = step[s0:s1]
            dev2_b = np.square(y_b - mu_dm_flat[c_b])
            for k_i in range(K_dim):
                sum_dev2[:, k_i] += np.bincount(c_b, weights=dev2_b[:, k_i], minlength=D * M)
            sum_gvar += np.square(y_b - mean_y).sum(axis=0)
        v_det = (sum_dev2 / n_safe[:, None]).reshape(D, M, K_dim)
        v_leaf = (n * v_det).sum(axis=0, keepdims=True) / np.maximum(n.sum(axis=0, keepdims=True), 1.0)
        v_det_sm = (free * v_det + v_leaf) / np.maximum(n, 1.0)
        v_thin = (sum_vthin / n_safe[:, None]).reshape(D, M, K_dim)
        gvar = np.maximum(sum_gvar / max(N, 1), 1e-30)[None, None, :]
        stretch_flat = np.where(v_det_sm > 1e-6 * gvar, np.sqrt((v_det_sm + v_thin) / np.maximum(v_det_sm, 1e-30)), 1.0).reshape(D * M, K_dim)

        out_Z = np.empty_like(Z, dtype=np.float32)
        for s0 in range(0, N, 8192):
            s1 = min(s0 + 8192, N)
            c_b = code[s0:s1]
            mu_b = mu_dm_flat[c_b]
            z_b = (mu_b + (step[s0:s1] - mu_b) * stretch_flat[c_b]) @ turn_T
            out_Z[s0:s1] = (np.rint(z_b / grid) * grid).astype(np.float32)
        del step
        return (out_Z, var_eff) if return_var else out_Z

    # depth of a donor: that of its cells against cells of the same kind in others. Of what kind a cell is may not depend on its depth: it is asked where the cells would lie had all been
    # sequenced as little as the shallowest (deterministically via Rao-Blackwellized expected coordinates and thinning variance, so kind, fade and share are 100% seed-independent)
    lie, var_low = expected_places(np.minimum(np.percentile(H.depth, SHALLOW) / H.depth, 1.0), return_var=True)
    sum_c = np.zeros((M, Z.shape[1]), dtype=np.float64)
    cnt_c = np.maximum(np.bincount(leaf, minlength=M), 1).astype(np.float64)
    for s0 in range(0, N, 8192):
        s1 = min(s0 + 8192, N)
        lf_b = leaf[s0:s1]
        lb = lie[s0:s1].astype(np.float64)
        for k_i in range(Z.shape[1]):
            sum_c[:, k_i] += np.bincount(lf_b, weights=lb[:, k_i], minlength=M)
    cent_low = sum_c / cnt_c[:, None]
    sq_sum = 0.0
    for s0 in range(0, N, 8192):
        s1 = min(s0 + 8192, N)
        lb = lie[s0:s1].astype(np.float64) - cent_low[leaf[s0:s1]]
        sq_sum += float(np.sum(lb * lb) + np.sum(var_low[s0:s1]))
    sig2_low = (sq_sum / max(N, 1)) / max(Z.shape[1], 1)
    del var_low
    dep_low = np.exp(_soft_donor_effect(level, donor, lie, cent_low, sig2_low, D))
    share = alike(dep_low, x, X0) / dep_low
    if share.min() == 1 or not np.any(share == 1):
        return None

    # There are no cells with next to nothing in them: such cells are filtered out before a study is looked at. So of the cells that have left out molecules those go that would not have passed:
    # that have fewer counts, or fewer genes, than max(min, Gumbel extreme-value tail fence anchored on the SHALLOW and 10*SHALLOW log-percentiles of the donors who keep everything), making the floor immune to isolated near-empty outlier cells. As those that stay are richer than all were, a little more is left out, until the donors have the
    # depth that they are to have. How counts and genes of a cell fade with its share is read analytically from exact closed-form binomial expectations
    share_init = share
    keeps, log = share == 1, np.log(share)
    rich, some = wealth(X), expected_wealth(X, share[donor], threads)
    w_keep = rich[:, keeps[donor]]
    q_lo, q_hi = np.percentile(np.log(np.maximum(w_keep, 1.0)), [SHALLOW, 10.0 * SHALLOW], axis=1)
    z_lo, z_hi = float(-ndtri(SHALLOW / 100.0)), float(-ndtri(10.0 * SHALLOW / 100.0))
    z_mode = float(np.sqrt(2.0 * np.log(max(w_keep.shape[1], 2))))
    z_ext = z_mode + 2.0 / z_mode
    fence = np.exp(q_lo - max(z_ext - z_lo, 0.0) / (z_lo - z_hi) * (q_hi - q_lo))
    least = np.maximum(w_keep.min(axis=1), fence)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        fade = np.where(keeps[donor] | (rich <= 0.0), 0.0, np.log(np.maximum(some, 1e-300) / np.maximum(rich, 1e-300)) / log[donor])
    effect = lambda log, stays: _soft_donor_effect(level + log[donor], donor, lie, cent_low, sig2_low, D, stays)
    aim = effect(log, np.ones(N, dtype=bool))
    aim -= aim[keeps].mean()
    for _ in range(ROUNDS):
        stays = (rich * np.exp(fade * np.minimum(log, -1e-12)[donor]) > least * (1 - 1e-9)).all(axis=0)
        now = effect(log, stays)
        step = np.where(keeps | (np.bincount(donor[stays], minlength=D) == 0), 0.0, aim - now + now[keeps].mean())
        log = np.minimum(log + step, 0.0)
        if np.abs(step).max() < 1e-3:
            break
    share = np.round(np.exp(log), 9)
    exp_final = some if np.array_equal(share, share_init) else expected_wealth(X, share[donor], threads)
    stays_det = (exp_final >= least).all(axis=0)
    stays_det |= np.bincount(donor[stays_det], minlength=D)[donor] == 0
    del lie, cent_low, some, exp_final
    expected_Z = expected_places(share[donor], match_var=True)

    use_compact = bool(_COMPACT_LOOKS.get() or isinstance(X, CompactCSR))

    def look(number):
        places, counts = with_fewer(share[donor], number + 1, mode="packed" if use_compact else "counts")
        if not use_compact:
            counts = sp.csr_matrix((counts, X.indices, X.indptr), shape=X.shape)
        stays = (wealth(counts) >= least).all(axis=0)
        stays |= np.bincount(donor[stays], minlength=D)[donor] == 0  # no donor goes altogether
        if not stays.all():
            if use_compact:
                counts = counts.mask_rows(stays)
            else:
                counts.data[np.repeat(~stays, np.diff(counts.indptr))] = 0
        return places, counts, stays
    look.share = share[np.argsort(donor_order)]
    look.fade = fade
    look.expected_Z = expected_Z
    look.expected_stays = stays_det
    return look


def both_sides_alike(Z: np.ndarray, X, donor: np.ndarray, leaf: np.ndarray, x: np.ndarray, X0: np.ndarray, seed: int, threads: int):
    """Both sides of the contrast brought to the same distributions of depth per cell (at_equal_depth) and of cells per donor. Populations are made from the cells there are, and a donor is
    brought to the others the better, the more cells it has: if one side has fewer, populations fit the donors of the other side better than theirs, and that looks like a change. So cells
    are left out at random, too. A function that gives, for look number 0, 1, ...: the places of the cells that stay, the counts of all, which ones stay, and for every cell the number of the
    one that stands for it, the nearest of its donor. None if nothing has to be done."""
    fewer, D = at_equal_depth(Z, X, donor, leaf, x, X0, seed, threads), len(x)
    order = np.lexsort((np.bincount(donor, totals(X), D), np.bincount(donor, minlength=D)))
    donor, x, X0 = np.argsort(order)[donor], x[order], X0[order]     # what the donors are called does not matter
    crowd = lambda n: np.clip(np.rint(alike(n, x, X0)), 1, n).astype(np.int64)
    n = np.bincount(donor, minlength=D)
    if fewer is None and np.array_equal(crowd(n), n):
        return None
    cells = lots(X, threads)[0]

    def look(number):
        places, counts, stays = (Z, X, np.ones(len(donor), dtype=bool)) if fewer is None else fewer(number)
        at = np.flatnonzero(stays)
        at = at[np.lexsort((mixed(anew(cells[at], seed, number + 1)), donor[at]))]                  # the cells of every donor in a random order
        n = np.bincount(donor[at], minlength=D)
        stays[at[np.arange(len(at)) - np.repeat(np.cumsum(n) - n, n) >= np.repeat(crowd(n), n)]] = False
        return (places, counts, slice(None), slice(None)) if stays.all() else (places[stays], counts, stays, stand_in(places, donor, stays))
    look.share = None if fewer is None else fewer.share
    look.fade = None if fewer is None else fewer.fade
    look.expected_Z = None if fewer is None else fewer.expected_Z
    look.expected_stays = None if fewer is None else fewer.expected_stays
    return look
