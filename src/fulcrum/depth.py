"""Both sides of a contrast at the same sequencing depth, in the counts and in the embedding that was made from them, and with the same numbers of cells.

A cell that is sequenced more deeply lies elsewhere in an embedding. If the donors on one side of a contrast are sequenced more deeply than those on the other, cells of one and the same
state lie in different places, and in one place lie cells of different states: that looks like a change of abundance and like a change of expression, and is neither. So both questions
are asked at equal depth. The deeper side leaves molecules out at random, and its cells are put where they would lie had they been sequenced like that. How the embedding answers to
the counts is learnt from the cells themselves: by the linear map from log counts to coordinates that predicts left-out cells best. The axes of an embedding are fitted to the noise of
the cells that they were learnt from, but not to the noise that leaving molecules out makes; that is made up for (second-order Last-Penrose-Shanks covariance), or these cells would lie
closer together than the others.

In the same way both sides get the same numbers of cells per donor: populations are made from the cells there are, so they fit donors with many cells better than those with few.
"""
from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache
import math

import numpy as np
import scipy.sparse as sp
from scipy.special import ndtri

from ._packed import CompactCSR, ThinnedView, _ChunkBuilder, _delta_dtype, pack_csr_arrays
from . import _stream
from .glmm import nuisance_basis
from .quantize import bounded_map, worker_pool

LEAST = 2 ** 20                  # target nonzeros per streaming piece: run time and memory only
ENOUGH = 2 ** 14                 # cells from which the map is learnt: run time only
FEW = 2 ** 13                    # cells by which the scale of the logarithm is found: run time only
FINE = 2 ** 8                    # points of the curve from which it is read how much axes are fitted to noise: accuracy only
MANY = 2 ** 6                    # molecules from which on a binomial law is read from an expansion: accuracy only
SMALL = 7                        # counts for which what a molecule adds to their logarithm is read from a table: run time only
TOGETHER = 2 ** 12               # cells at a time for hashing: run time and memory only
ROUNDS = 30                      # at most, to find how much is left out, or how depth enters the embedding: accuracy only
SHALLOW = 1.0                    # percentile of the depths of the cells at which it is asked of what kind they are
_COMPACT_LOOKS: ContextVar[bool] = ContextVar("_COMPACT_LOOKS", default=False)


def _row_chunks(indptr: np.ndarray, max_nnz: int = 2 ** 20):
    """Yield (i, j) row ranges whose cumulative nnz stays bounded by max_nnz (zero giant temporary copies)."""
    N = len(indptr) - 1
    i = 0
    while i < N:
        target = int(indptr[i]) + max_nnz
        j = int(np.searchsorted(indptr, target, side="right")) - 1
        j = min(max(j, i + 1), N)
        yield i, j
        i = j


def totals(X, of=lambda x: x) -> np.ndarray:
    """Counts per cell (zero-allocation chunked reduceat; O(1) on CompactCSR)."""
    if isinstance(X, (CompactCSR, ThinnedView)) and of is totals.__defaults__[0]:
        return X.row_totals.copy()
    N = int(X.shape[0])
    out = np.zeros(N, dtype=np.float64)
    if isinstance(X, (CompactCSR, ThinnedView)):
        for i, j in _row_chunks(X.indptr):
            sub = X.slice_csr(i, j)
            some = np.diff(sub.indptr) > 0
            if some.any():
                out[i:j][some] = np.add.reduceat(of(sub.data), sub.indptr[:-1][some], dtype=np.float64)
        return out
    for i, j in _row_chunks(X.indptr):
        a, b = int(X.indptr[i]), int(X.indptr[j])
        if b == a:
            continue
        loc_ind = X.indptr[i : j + 1] - a
        some = np.diff(loc_ind) > 0
        if some.any():
            out[i:j][some] = np.add.reduceat(of(X.data[a:b]), loc_ind[:-1][some], dtype=np.float64)
    return out


def wealth(X) -> np.ndarray:
    """Counts and positive genes per cell (O(1) on CompactCSR; single-pass chunked on CSR)."""
    if isinstance(X, CompactCSR):
        return np.stack([X.row_totals.copy(), X.row_pos.astype(np.float64)])
    N = int(X.shape[0])
    out = np.zeros((2, N), dtype=np.float64)
    for i, j in _row_chunks(X.indptr):
        a, b = int(X.indptr[i]), int(X.indptr[j])
        if b == a:
            continue
        loc_ind = X.indptr[i : j + 1] - a
        some = np.diff(loc_ind) > 0
        if some.any():
            starts = loc_ind[:-1][some]
            d = X.data[a:b]
            out[0, i:j][some] = np.add.reduceat(d, starts, dtype=np.float64)
            out[1, i:j][some] = np.add.reduceat((d > 0).astype(np.int32), starts, dtype=np.float64)
    return out


def mixed(z: np.ndarray) -> np.ndarray:
    """A 64-bit number for every 64-bit number, such that neighbours have nothing in common (the last step of splitmix64, Steele et al. 2014)."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def lots(X, threads: int) -> tuple[np.ndarray, np.ndarray]:
    """Order-invariant 64-bit hashes for every cell and gene (modulo 2^64, identical under any row or column permutation)."""
    N, G = int(X.shape[0]), int(X.shape[1])
    if isinstance(X, CompactCSR):
        genes = mixed(X.raw_gene_sum)
        cells = np.zeros(N, dtype=np.uint64)
        chunks = list(_row_chunks(X.indptr, max_nnz=2 ** 20))
        def _hash_packed(idx_pair):
            i, j = idx_pair
            sub = X.slice_csr(i, j)
            if sub.nnz == 0:
                return i, j, np.full(j - i, mixed(np.uint64(0)), dtype=np.uint64)
            u_dat = sub.data.astype(np.uint64)
            return i, j, mixed(sp.csr_matrix((u_dat, sub.indices, sub.indptr), shape=sub.shape) @ genes)
        with worker_pool(threads) as pool:
            for i, j, c_part in bounded_map(pool, threads, _hash_packed, chunks):
                cells[i:j] = c_part
        return cells, genes

    chunks = list(_row_chunks(X.indptr, max_nnz=2 ** 20))
    ones_g = np.ones(G, dtype=np.uint64)
    is_tv = isinstance(X, ThinnedView)
    def _pass1(idx_pair):
        i, j = idx_pair
        if is_tv:
            sub = X.slice_csr(i, j)
            if sub.nnz == 0:
                return np.zeros(G, dtype=np.uint64)
            u_dat, loc_idx, loc_ind = sub.data.astype(np.uint64), sub.indices, sub.indptr
        else:
            a, b = int(X.indptr[i]), int(X.indptr[j])
            if b == a:
                return np.zeros(G, dtype=np.uint64)
            u_dat, loc_idx, loc_ind = X.data[a:b].astype(np.uint64), X.indices[a:b], X.indptr[i : j + 1] - a
        h0 = mixed(sp.csr_matrix((mixed(u_dat), loc_idx, loc_ind), shape=(j - i, G)) @ ones_g)
        return sp.csr_matrix((u_dat, loc_idx, loc_ind), shape=(j - i, G)).T @ h0

    gene_acc = np.zeros(G, dtype=np.uint64)
    with worker_pool(threads) as pool:
        for g_part in bounded_map(pool, threads, _pass1, chunks):
            gene_acc = (gene_acc + g_part).astype(np.uint64, copy=False)
        genes = mixed(gene_acc)
        cells = np.zeros(N, dtype=np.uint64)
        def _pass2(idx_pair):
            i, j = idx_pair
            if is_tv:
                sub = X.slice_csr(i, j)
                if sub.nnz == 0:
                    return i, j, np.full(j - i, mixed(np.uint64(0)), dtype=np.uint64)
                u_dat, loc_idx, loc_ind = sub.data.astype(np.uint64), sub.indices, sub.indptr
            else:
                a, b = int(X.indptr[i]), int(X.indptr[j])
                if b == a:
                    return i, j, np.full(j - i, mixed(np.uint64(0)), dtype=np.uint64)
                u_dat, loc_idx, loc_ind = X.data[a:b].astype(np.uint64), X.indices[a:b], X.indptr[i : j + 1] - a
            return i, j, mixed(sp.csr_matrix((u_dat, loc_idx, loc_ind), shape=(j - i, G)) @ genes)
        for i, j, c_part in bounded_map(pool, threads, _pass2, chunks):
            cells[i:j] = c_part
    return cells, genes


def anew(cells: np.ndarray, seed: int, draw: int = 0) -> np.ndarray:
    """Other numbers for the cells for every seed and every draw."""
    return mixed(mixed(cells + np.uint64(int(seed) % 2 ** 64)) + np.uint64(draw))


def turned(z: np.ndarray, look: int) -> np.ndarray:
    """64-bit numbers shifted by van der Corput fractions 0, 1/2, 1/4, 3/4, 1/8, ... so looks leave out every molecule and cell evenly."""
    return z + np.uint64(int(f"{look % 2 ** 32:032b}"[::-1], 2) << 32)


def uniform(cell: np.ndarray, gene: np.ndarray, look: int = 0) -> np.ndarray:
    """A number between 0 and 1 from that of a cell and that of a gene, in this look."""
    return (turned(mixed(cell + gene), look) >> np.uint64(11)) * 2.0 ** -53 + 2.0 ** -54


def kept(x: np.ndarray, p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """How many of x molecules are kept if every one is with probability p: the quantile of the binomial law at u."""
    n, most = x.astype(np.float64), p > 0.5
    r, u = np.where(most, 1 - p, p), np.where(most, 1 - u, u)
    out, many = ((n == 1) & (u > 1 - r)).astype(np.float64), n * r > MANY / 2
    a, b, z = n[many], r[many], ndtri(u[many])
    out[many] = np.clip(np.rint(a * b + z * np.sqrt(a * b * (1 - b)) + (1 - 2 * b) * (z * z - 1) / 6), 0, a)
    at = np.flatnonzero(~many & (n > 1))
    n, r, u, k = n[at], r[at], u[at], 0
    term = (1 - r) ** n
    while len(go := np.flatnonzero((u > term) & (k < n))):
        k += 1
        at, n, r, u, term = at[go], n[go], r[go], u[go] - term[go], term[go]
        term = term * (n - k + 1) / k * r / (1 - r)
        out[at] = k
    return np.where(most, x - out, out).astype(x.dtype)


def alike(size: np.ndarray, x: np.ndarray, X0: np.ndarray) -> np.ndarray:
    """Unified q >= 1 equal-depth/cell-count matching with pre-projection column normalization and exact <= 1e-12 collinearity guard."""
    out = size.astype(np.float64)
    if len(size) < 2:
        return out
    x = np.asarray(x, dtype=np.float64).reshape(len(size), -1)
    U, _ = nuisance_basis(X0, rtol=1e-10)
    off = lambda a: a - U @ (U.T @ a)
    xs = x / np.maximum(np.abs(x).max(axis=0), 1e-300)
    x_perp = off(xs)
    if float(np.max(np.abs(x_perp))) <= 1e-12:
        return out
    V, _ = nuisance_basis(x_perp, rtol=1e-10)
    q, df = V.shape[1], len(size) - U.shape[1] - V.shape[1]
    for _ in range(ROUNDS if q and df > 0 else 0):
        y = off(np.log(out))
        side = V @ (V.T @ y)
        along = float(side @ side)
        beyond = 1.0 - max(float(y @ y) - along, 0.0) * q / max(df * along, 1e-300)
        order = np.argsort(out, kind="stable")
        up, down = (order[a * side[order] > 1e-12 * np.abs(side).max()] for a in (1.0, -1.0))
        if beyond <= 0 or along < 1e-20 or len(up) == 0 or len(down) == 0:
            break
        a, b = (np.cumsum(np.abs(side[i])) for i in (up, down))
        a, b = np.round(a / a[-1], 12), np.round(b / b[-1], 12)
        t = np.union1d(a, b)
        length = np.diff(np.r_[0.0, t])
        i, j = (np.minimum(np.searchsorted(c, t - length / 2), len(c) - 1) for c in (a, b))
        inverse, aim = length / np.minimum(out[up[i]], out[down[j]]), out.copy()
        for donors, at in ((up, i), (down, j)):
            aim[donors] = np.bincount(at, length, len(donors)) / np.maximum(np.bincount(at, inverse, len(donors)), 1e-300)
        out = out * np.round(aim / out, 12) ** beyond
    return out


def within_blocks(x: np.ndarray, X0: np.ndarray, blocks: np.ndarray | None) -> np.ndarray:
    """The nuisance design of a contrast between samples of which some belong together."""
    if blocks is None:
        return X0
    member = (np.asarray(blocks)[:, None] == np.unique(blocks)).astype(np.float64)
    return X0 if all(np.ptp(x[m > 0], axis=0).max() == 0 for m in member.T) else np.column_stack([X0, member])


def _wmed_1d(vals: np.ndarray, w: np.ndarray) -> float:
    ok = w > 0
    if not ok.any():
        return 0.0
    v, wt = vals[ok], w[ok]
    ord_ = np.argsort(v, kind="stable")
    v, wt = v[ord_], wt[ord_]
    cw = np.cumsum(wt)
    half = 0.5 * cw[-1]
    i_lo = int(np.searchsorted(cw, half, side="left"))
    i_hi = int(np.searchsorted(cw, half, side="right"))
    return 0.5 * (float(v[min(i_lo, len(v) - 1)]) + float(v[min(i_hi, len(v) - 1)]))


def donor_effect(y: np.ndarray, donor: np.ndarray, kind: np.ndarray, D: int, M: int) -> np.ndarray:
    """a of y = a[donor] + b[kind] over the cells, mean 0. Restricts to non-empty populations so unused/empty slots never affect the estimate; uses median-initialized Cauchy IRLS across active populations when M_act >= 3."""
    code = donor.astype(np.int64) * M + kind
    n_full = np.bincount(code, minlength=D * M).reshape(D, M).astype(np.float64)
    pop_ok = n_full.sum(axis=0) > 0
    if not pop_ok.any():
        return np.zeros(D, dtype=np.float64)
    n = n_full[:, pop_ok]
    M_act = int(n.shape[1])
    y_kind = np.bincount(kind, y, M)[pop_ok]
    share = n / np.maximum(n.sum(axis=0), 1.0)
    a = np.linalg.lstsq(np.diag(n.sum(axis=1)) - share @ n.T, np.bincount(donor, y, D) - share @ y_kind, rcond=1e-10)[0]
    a = a - a.mean()
    if M_act >= 3:
        ym = (np.bincount(code, weights=y, minlength=D * M).reshape(D, M)[:, pop_ok]) / np.maximum(n, 1.0)
        b = np.zeros(M_act, dtype=np.float64)
        for _ in range(15):
            prev = a.copy()
            for m_i in range(M_act):
                b[m_i] = _wmed_1d(ym[:, m_i] - a, n[:, m_i])
            for d_i in range(D):
                a[d_i] = _wmed_1d(ym[d_i] - b, n[d_i])
            a -= a.mean()
            if float(np.abs(a - prev).max()) < 1e-5:
                break
        # Median-initialized Cauchy IRLS refinement: retains breakdown against 1-of-3 activated clusters (Case A)
        # while recovering full Gaussian efficiency on homogeneous global depth shifts (sizes1)!
        ok_dm = n > 0
        for _ in range(10):
            prev = a.copy()
            res = ym - a[:, None] - b[None, :]
            s_mad = max(float(np.median(np.abs(res[ok_dm]))) * 1.4826, 0.05) if ok_dm.any() else 0.05
            w_dm = np.where(ok_dm, n / (1.0 + np.square(res / s_mad)), 0.0)
            b = np.sum(w_dm * (ym - a[:, None]), axis=0) / np.maximum(np.sum(w_dm, axis=0), 1e-12)
            a = np.sum(w_dm * (ym - b[None, :]), axis=1) / np.maximum(np.sum(w_dm, axis=1), 1e-12)
            a -= a.mean()
            if float(np.abs(a - prev).max()) < 1e-5:
                break
    return a


def means(A: np.ndarray, group: np.ndarray, groups: int, weight: np.ndarray | None = None) -> np.ndarray:
    """Mean of the rows of A in every group."""
    weight = np.ones(len(group), dtype=A.dtype) if weight is None else weight.astype(A.dtype)
    return np.asarray(sp.csr_matrix((weight, (group, np.arange(len(group)))), shape=(groups, len(group))) @ A) / np.maximum(np.bincount(group, weight, groups), 1)[:, None].astype(A.dtype)


def _last(x, scale, lift):
    # For a pair call _last(x - 1, ...): the two decrements round separately.
    return np.log1p(scale / (1 + scale * (x - 1))) * lift


def _increments(scale, lift):
    last = _last(np.arange(1, SMALL + 1), scale[:, None], lift[:, None])
    table = np.concatenate([np.zeros((len(scale), 1)), last], axis=1)
    pairs = np.concatenate([np.zeros((len(scale), 2)), np.diff(table[:, 1:])], axis=1)
    return table, pairs


def rises(x: np.ndarray, cell: np.ndarray, scale: np.ndarray, lift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and second factorial differences of h = lift log(1 + scale x) at positive counts x."""
    table, pairs = _increments(scale, lift)
    at = cell * (SMALL + 1) + np.minimum(x, SMALL).astype(np.int64)
    one, two, big = table.ravel()[at], pairs.ravel()[at], np.flatnonzero(x > SMALL)
    y, a, b = x[big], scale[cell[big]], lift[cell[big]]
    one[big] = _last(y, a, b)
    two[big] = one[big] - _last(y - 1, a, b)
    return one, two


def in_common(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Second-order Last-Penrose-Shanks Poisson chaos covariance ratio f1^2 / (f1 + f2)."""
    return first * first / np.maximum(first + second, 1e-300)


class Logs:
    """H = log(1 + scale x / depth) of counts X (CSR or CompactCSR), streamed in bounded-nnz pieces."""

    def __init__(self, X, scale: float, threads: int, keep: bool = False, power: float = 0.0, centre: np.ndarray | None = None):
        self.X, self.depth, self.scale, self.threads, self.kept = X, np.maximum(totals(X), 1.0), scale, threads, {} if keep else None
        self.pieces = list(_row_chunks(X.indptr, max_nnz=LEAST))
        if not self.pieces and X.shape[0] > 0:
            self.pieces = [(0, int(X.shape[0]))]
        self.power, self.lift = power, self.depth ** power
        if power:
            if centre is None:
                c_acc = np.zeros(X.shape[1], dtype=np.float64)
                with worker_pool(self.threads) as pool:
                    for part in bounded_map(pool, self.threads, lambda k: np.asarray(self.piece(k).sum(axis=0)).ravel(), range(len(self.pieces))):
                        c_acc += part
                self.centre = c_acc / self.lift.sum()
            else:
                self.centre = centre

    def _raw_slice(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if isinstance(self.X, CompactCSR):
            sub = self.X.slice_csr(i, j)
            return sub.data, sub.indices, sub.indptr
        a, b = int(self.X.indptr[i]), int(self.X.indptr[j])
        return self.X.data[a:b], self.X.indices[a:b], self.X.indptr[i : j + 1] - a

    def rows(self, i: int, j: int, data: np.ndarray | None = None, depth: np.ndarray | None = None,
             indices: np.ndarray | None = None, loc_ind: np.ndarray | None = None):
        if indices is None or loc_ind is None:
            raw_d, indices, loc_ind = self._raw_slice(i, j)
            if data is None:
                data = raw_d
        n = np.diff(loc_ind)
        d_use = self.depth[i:j] if depth is None else depth
        h = np.repeat((self.scale / d_use).astype(np.float32), n)
        h *= data
        np.log1p(h, out=h)
        if self.power:
            h *= np.repeat((d_use ** self.power).astype(np.float32), n)
        return sp.csr_matrix((h, indices, loc_ind), shape=(j - i, self.X.shape[1]))

    def over(self, work) -> list:
        with worker_pool(self.threads) as pool:
            return list(bounded_map(pool, self.threads, work, range(len(self.pieces))))

    def piece(self, k: int):
        if self.kept is None:
            return self.rows(*self.pieces[k])
        if k not in self.kept:
            self.kept[k] = self.rows(*self.pieces[k])
        return self.kept[k]

    def times(self, B: np.ndarray) -> np.ndarray:
        out = np.empty((self.X.shape[0], B.shape[1]), dtype=B.dtype)
        def one(k):
            i, j = self.pieces[k]
            out[i:j] = self.piece(k) @ B
        self.over(one)
        return out - np.outer(self.lift, self.centre @ B).astype(out.dtype) if self.power else out

    def back(self, R: np.ndarray) -> np.ndarray:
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
        look: int = 0,
        counted: bool = True,
        noisy: bool = True,
        mode: str | None = None,
    ):
        """Thin molecules by share[c] with van der Corput look and second-order Shanks noise.

        mode defaults to ("packed" if counted and (_COMPACT_LOOKS or CompactCSR) else "counts" if counted else "none").
        Returns (counts_or_None, step, noise, held_2xN).
        """
        N, G = int(self.X.shape[0]), int(self.X.shape[1])
        if mode is None:
            if not counted:
                mode = "none"
            elif isinstance(self.X, CompactCSR) or _COMPACT_LOOKS.get():
                mode = "packed"
            else:
                mode = "counts"
        if (mode == "none" and _stream.can_read(self.X)
                and share.dtype == np.float64 and cells.dtype == genes.dtype == np.uint64
                and (B is None or not noisy or weight is not None)):
            return _stream.change(self, share, cells, genes, B, weight, look, noisy)
        step = None if B is None else np.zeros((N, B.shape[1]), dtype=np.float64)
        noise = np.zeros((N, 2), dtype=np.float64)
        held = np.zeros((2, N), dtype=np.float64)
        w_f32 = None if weight is None else weight.astype(np.float32)

        if mode == "counts":
            if isinstance(self.X, CompactCSR):
                mode = "packed"
            else:
                counts = self.X.data.copy()
                def one_c(k):
                    i, j = self.pieces[k]
                    at = i + np.flatnonzero(share[i:j] < 1)
                    if len(at) == 0:
                        return
                    part = self.X[at]
                    n_r, old = np.diff(part.indptr), part.data
                    over = lambda a: np.repeat(a, n_r)
                    new = kept(old, over(share[at]), uniform(over(cells[at]), genes[part.indices], look))
                    some = np.flatnonzero(n_r)
                    if len(some):
                        starts = part.indptr[:-1][some]
                        held[0, at[some]] = np.add.reduceat(new, starts, dtype=np.float64)
                        held[1, at[some]] = np.add.reduceat((new > 0).astype(np.int32), starts, dtype=np.float64)
                    counts[over(self.X.indptr[at] - part.indptr[:-1]) + np.arange(len(new))] = new
                    if B is None:
                        return
                    depth = np.maximum(held[0, at], 1.0)
                    sc_o, lf_o = (self.scale / self.depth[at]).astype(np.float32), (self.depth[at] ** self.power).astype(np.float32)
                    sc_n, lf_n = (self.scale / depth).astype(np.float32), (depth ** self.power).astype(np.float32)
                    logf = lambda x, sc, lf: np.log1p(over(sc) * x) * (over(lf) if self.power else 1)
                    part.data = logf(new, sc_n, lf_n) - logf(old, sc_o, lf_o)
                    step[at] = part @ B
                    if self.power:
                        step[at] -= np.outer(lf_n - lf_o, self.centre @ B)
                    if not noisy:
                        return
                    here = np.flatnonzero(new)
                    if len(here) == 0:
                        return
                    c_h, g_h, n_h, o_h = np.repeat(np.arange(len(at)), n_r)[here], w_f32[part.indices[here]], new[here], old[here]
                    (a1, a2) = rises(o_h, c_h, sc_o.astype(np.float64), lf_o.astype(np.float64))
                    (b1, b2) = rises(n_h, c_h, sc_n.astype(np.float64), lf_n.astype(np.float64))
                    single, pair = g_h * n_h, g_h * n_h * (n_h - 1.0) / 2.0
                    noise[at, 0] = in_common(np.bincount(c_h, single * a1 * b1, len(at)), np.bincount(c_h, pair * a2 * b2, len(at)))
                    noise[at, 1] = in_common(np.bincount(c_h, single * b1 * b1, len(at)), np.bincount(c_h, pair * b2 * b2, len(at)))
                self.over(one_c)
                return counts, step, noise, held

        ones_g = np.ones(G, dtype=np.uint64) if mode == "packed" else None

        def one_stream(k):
            i, j = self.pieces[k]
            m = j - i
            orig_data, loc_idx, loc_ind = self._raw_slice(i, j)
            lens = np.diff(loc_ind)
            cell_rel = np.repeat(np.arange(m), lens)
            cut_rows = share[i:j] < 1
            if not cut_rows.any():
                thinned = orig_data
            else:
                cut = np.flatnonzero(cut_rows[cell_rel])
                if len(cut) == 0:
                    thinned = orig_data
                else:
                    thinned = orig_data.copy()
                    at_rel = cell_rel[cut]
                    at_abs = at_rel + i
                    g_cut = loc_idx[cut]
                    thinned[cut] = kept(thinned[cut], share[at_abs], uniform(cells[at_abs], genes[g_cut], look))
                    # Record held counts/genes for thinned rows
                    some_c = np.flatnonzero(cut_rows & (lens > 0))
                    if len(some_c):
                        starts_c = loc_ind[:-1][some_c]
                        # reduceat over full piece then mask to cut_rows
                        some_all = np.flatnonzero(lens > 0)
                        h0_all = np.zeros(m, dtype=np.float64)
                        h1_all = np.zeros(m, dtype=np.float64)
                        h0_all[some_all] = np.add.reduceat(thinned, loc_ind[:-1][some_all], dtype=np.float64)
                        h1_all[some_all] = np.add.reduceat((thinned > 0).astype(np.int32), loc_ind[:-1][some_all], dtype=np.float64)
                        held[0, i + some_c] = h0_all[some_c]
                        held[1, i + some_c] = h1_all[some_c]
                    if B is not None:
                        depth = np.where(cut_rows, np.maximum(held[0, i:j], 1.0), self.depth[i:j])
                        sc_o, lf_o = (self.scale / self.depth[i:j]).astype(np.float32), (self.depth[i:j] ** self.power).astype(np.float32)
                        sc_n, lf_n = (self.scale / depth).astype(np.float32), (depth ** self.power).astype(np.float32)
                        diff_d = np.zeros(len(thinned), dtype=np.float32)
                        diff_d[cut] = (
                            np.log1p(sc_n[at_rel] * thinned[cut]) * (lf_n[at_rel] if self.power else np.float32(1.0))
                            - np.log1p(sc_o[at_rel] * orig_data[cut]) * (lf_o[at_rel] if self.power else np.float32(1.0))
                        )
                        step[i:j] = sp.csr_matrix((diff_d, loc_idx, loc_ind), shape=(m, G)) @ B
                        if self.power:
                            step[i:j] -= np.outer(np.where(cut_rows, lf_n - lf_o, 0.0), self.centre @ B)
                        if noisy:
                            here_nz = cut[thinned[cut] > 0]
                            if len(here_nz) > 0:
                                c_h = cell_rel[here_nz]
                                g_h = w_f32[loc_idx[here_nz]]
                                n_h, o_h = thinned[here_nz], orig_data[here_nz]
                                a1, a2 = rises(o_h, c_h, sc_o.astype(np.float64), lf_o.astype(np.float64))
                                b1, b2 = rises(n_h, c_h, sc_n.astype(np.float64), lf_n.astype(np.float64))
                                single, pair = g_h * n_h, g_h * n_h * (n_h - 1.0) / 2.0
                                noise[i:j, 0] = in_common(np.bincount(c_h, single * a1 * b1, m), np.bincount(c_h, pair * a2 * b2, m))
                                noise[i:j, 1] = in_common(np.bincount(c_h, single * b1 * b1, m), np.bincount(c_h, pair * b2 * b2, m))
            if mode == "none":
                return None

            # mode == "packed": strip zeros cleanly without mutating caller arrays & pack piece k into 1-byte q/dc/dx!
            nz = thinned != 0
            if nz.all():
                c_dat, c_idx, c_ind = thinned, loc_idx.astype(np.int32, copy=False), loc_ind.astype(np.int64, copy=False)
            else:
                c_dat = thinned[nz]
                c_idx = loc_idx[nz].astype(np.int32, copy=False)
                row_nz = np.bincount(cell_rel[nz], minlength=m)
                c_ind = np.empty(m + 1, dtype=np.int64)
                c_ind[0] = 0
                np.cumsum(row_nz, out=c_ind[1:])
            c_lens = np.diff(c_ind)
            rt = np.zeros(m, dtype=np.float64)
            rp = np.zeros(m, dtype=np.int32)
            h0 = np.full(m, mixed(np.uint64(0)), dtype=np.uint64)
            gsum = np.zeros(G, dtype=np.uint64)
            if len(c_dat) > 0:
                some = c_lens > 0
                if some.any():
                    starts = c_ind[:-1][some]
                    rt[some] = np.add.reduceat(c_dat, starts, dtype=np.float64)
                    rp[some] = np.add.reduceat((c_dat > 0).astype(np.int32), starts, dtype=np.int32)
                u_dat = c_dat.astype(np.uint64)
                h0 = mixed(sp.csr_matrix((mixed(u_dat), c_idx, c_ind), shape=(m, G)) @ ones_g)
                gsum = sp.csr_matrix((u_dat, c_idx, c_ind), shape=(m, G)).T @ h0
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

        if mode == "none":
            self.over(one_stream)
            return None, step, noise, held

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
        return packed, step, noise, held

    def noise(self, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Second-order Last-Penrose-Shanks noise of H per cell and per gene."""
        if _stream.can_read(self.X):
            return _stream.noise(self, weight)
        out = np.zeros(self.X.shape[0])
        G = self.X.shape[1]
        def one(k):
            i, j = self.pieces[k]
            x, gene, loc_ind = self._raw_slice(i, j)
            n = np.diff(loc_ind)
            cell = np.repeat(np.arange(j - i), n)
            last, two = rises(x, cell, self.scale / self.depth[i:j], self.lift[i:j])
            both = x * last * last, x * (x - 1.0) / 2.0 * two * two
            out[i:j] = in_common(*(np.bincount(cell, b * weight[gene], j - i) for b in both))
            return np.stack([np.bincount(gene, b, G) for b in both])
        g_acc = np.zeros((2, G), dtype=np.float64)
        with worker_pool(self.threads) as pool:
            for part in bounded_map(pool, self.threads, one, range(len(self.pieces))):
                g_acc += part
        return out, in_common(g_acc[0], g_acc[1])


def fitted(H: Logs, B: np.ndarray, order: np.ndarray | None = None):
    """How much the axes of the embedding H B are fitted to the noise of the very cells that they were learnt from (canonical-order invariant when order is given)."""
    Y = H.times(B)
    if order is not None:
        Y_o = Y[order]
        centre = Y_o.mean(axis=0)
        Y_o -= centre
        G_yy = Y_o.T @ Y_o
        size, turn = np.linalg.eigh(G_yy)
        N_r, G_c = H.X.shape
        A_back = np.zeros((G_c, Y.shape[1]), dtype=np.float64)
        Y_c = Y - centre
        for s0 in range(0, N_r, 8192):
            idx_r = order[s0 : min(s0 + 8192, N_r)]
            sub = H.X[idx_r].astype(np.float64)
            if sub.nnz > 0:
                add = np.repeat(H.scale / H.depth[idx_r], np.diff(sub.indptr))
                sub.data = np.log1p(sub.data * add)
                if H.power:
                    sub.data *= np.repeat(H.lift[idx_r], np.diff(sub.indptr))
                A_back += sub.T @ Y_c[idx_r]
        if H.power:
            A_back -= np.outer(H.centre, H.lift[order] @ Y_c[order])
        A = A_back @ np.linalg.pinv(G_yy, rcond=1e-12, hermitian=True)
        weight = np.maximum((A * B).sum(axis=1), 0.0) / np.maximum(np.square(A).sum(axis=1), 1e-300)
        like = 1.0 - np.square(B - weight[:, None] * A).sum() / max(np.square(B).sum(), 1e-300)
        w = np.zeros(N_r, dtype=np.float64)
        g_acc = np.zeros((2, G_c), dtype=np.float64)
        for s0 in range(0, N_r, 8192):
            idx_r = order[s0 : min(s0 + 8192, N_r)]
            sub = H.X[idx_r]
            if sub.nnz > 0:
                n_r = np.diff(sub.indptr)
                c_r = np.repeat(np.arange(len(idx_r)), n_r)
                x_r, g_r = sub.data, sub.indices
                last, two = rises(x_r, c_r, H.scale / H.depth[idx_r], H.lift[idx_r])
                b0, b1 = x_r * last * last, x_r * (x_r - 1.0) / 2.0 * two * two
                w[idx_r] = in_common(np.bincount(c_r, b0 * weight[g_r], len(idx_r)), np.bincount(c_r, b1 * weight[g_r], len(idx_r)))
                g_acc[0] += np.bincount(g_r, b0, G_c)
                g_acc[1] += np.bincount(g_r, b1, G_c)
        gene = in_common(g_acc[0], g_acc[1])
    else:
        centre = Y.mean(axis=0)
        Y -= centre
        G_yy = Y.T @ Y
        size, turn = np.linalg.eigh(G_yy)
        A = H.back(Y) @ np.linalg.pinv(G_yy, rcond=1e-12, hermitian=True)
        weight = np.maximum((A * B).sum(axis=1), 0.0) / np.maximum(np.square(A).sum(axis=1), 1e-300)
        like = 1.0 - np.square(B - weight[:, None] * A).sum() / max(np.square(B).sum(), 1e-300)
        w, gene = H.noise(weight)
    p = (gene * weight)[gene * weight > 0]
    if len(p) == 0:
        return centre, turn, np.zeros(len(size)), w, weight
    p /= p.sum()
    T = np.geomspace(1e-4, 1 - 1e-6, FINE) / w.max()
    w_ord = w[order] if order is not None else w
    W = np.array([(w_ord / (1 - w_ord * t)).sum() for t in T])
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
    """Block conjugate gradients least squares for Z = donor_mean + H B."""
    learn = (~test).astype(np.float64)[:, None]
    own = lambda A: A - means(A, donor, D, learn[:, 0])[donor]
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
    A = (Z - means(Z, donor, D)[donor]).astype(np.float64)
    if float(np.square(A).sum()) <= 1e-30:
        return float(totals(X).sum()) / X.shape[0], 0.0
    Z = Z @ np.linalg.eigh(A.T @ A)[1][:, -8:]
    start = float(totals(X).sum()) / X.shape[0]
    tol = min(exact, 1e-6)
    left = lru_cache(maxsize=None)(lambda k, power: 1 - encoder(Logs(X, start * 4.0 ** k, threads, True, power), Z, donor, D, test, tol, 0.99)[1])
    k, power = min(((downhill(lambda k: left(k, power), 0.0, 1.0, tol), power) for power in (0.0, 0.5, 1.0)), key=lambda at: left(*at))
    for _ in range(ROUNDS):
        before, power = power, round(16 * downhill(lambda p: left(k, p), power, 0.5, exact)) / 16
        if power == before:
            break
        k = downhill(lambda k: left(k, power), k, 1.0, exact)
    return start * 4.0 ** k, power


def nearest(Z: np.ndarray, centre: np.ndarray, together: int = 2 ** 26) -> np.ndarray:
    half, step = np.square(centre).sum(axis=1) / 2, together // len(centre) + 1
    return np.concatenate([np.argmax(Z[i:i + step] @ centre.T - half, axis=1) for i in range(0, len(Z), step)])


def stand_in(Z: np.ndarray, donor: np.ndarray, stays: np.ndarray, label: np.ndarray | None = None) -> np.ndarray:
    number, Z = np.cumsum(stays) - 1, Z.astype(np.float64)
    if label is None:
        for d in np.unique(donor[~stays]):
            here = donor == d
            goes, there = np.flatnonzero(here & ~stays), np.flatnonzero(here & stays)
            number[goes] = number[there[nearest(Z[goes], Z[there])]]
        return number
    for k in np.unique(label[~stays]):
        of_k = label == k
        any_k = np.flatnonzero(of_k & stays)
        for d in np.unique(donor[of_k & ~stays]):
            here = of_k & (donor == d)
            goes = np.flatnonzero(here & ~stays)
            there = np.flatnonzero(here & stays)
            if not len(there):
                there = any_k if len(any_k) else np.flatnonzero((donor == d) & stays)
            number[goes] = number[there[nearest(Z[goes], Z[there])]]
    return number


def at_equal_depth(Z: np.ndarray, X, donor: np.ndarray, leaf: np.ndarray, x: np.ndarray, X0: np.ndarray, seed: int, threads: int, label: np.ndarray | None = None):
    """Equal-depth matching with 2nd-order Shanks noise, van der Corput looks, zero-disk CompactCSR streaming, and canonical-order reductions."""
    N, D, M = len(donor), len(x), int(leaf.max()) + 1
    H = Logs(X, 1.0, threads)
    level = np.log(H.depth)
    order_d = np.lexsort((np.bincount(donor, H.depth, D), np.bincount(donor, minlength=D)))
    donor, x, X0 = np.argsort(order_d)[donor], x[order_d], X0[order_d]
    differ = lambda kind: alike(depth := np.exp(donor_effect(level, donor, kind, D, M)), x, X0) / depth
    if min(differ(leaf).min(), differ(np.zeros_like(leaf)).min()) == 1:
        return None
    cells, genes = lots(X, threads)
    order, columns = np.lexsort((cells, H.depth)), np.argsort(genes, kind="stable")

    def some(most):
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
    # Canonical-order fitted() eliminates row-order FP drift on large thin3half cohorts!
    mean, turn, T, w, weight = fitted(H, B, order=order if N <= 200_000 else None)
    B = B @ turn
    old = H.times(B)
    code = donor.astype(np.int64) * M + leaf
    n = np.bincount(code, minlength=D * M).reshape(D, M, 1).astype(np.float64)
    of_donors = lambda A: means(A[order].astype(np.float64), code[order], D * M).reshape(D, M, -1)
    apart = lambda A, n=n: A - (n * A).sum(axis=0) / np.maximum(n.sum(axis=0), 1)
    left = Z @ turn - old
    rest, free = apart(of_donors(left)), np.maximum(n - 1, 0.0)
    left -= means(left[order], code[order], D * M)[code]
    old = old - mean @ turn
    grid = 2.0 ** (np.floor(np.log2(Z.std() or 1.0)) - 16)
    w_max = float(w.max())
    n_safe = np.maximum(n.ravel(), 1.0)
    free_scale = (n / np.maximum(free, 1.0)).reshape(D, M, 1)

    rich = wealth(X)
    use_compact = bool(_COMPACT_LOOKS.get() or isinstance(X, CompactCSR))

    def with_fewer(share, look=0, counted=False, name=None, cal_seed=None):
        mode = ("packed" if use_compact else "counts") if counted else "none"
        counts, step, noise, held = H.with_fewer(share, anew(cells, seed if cal_seed is None else cal_seed), genes, B, weight, look, counted, True, mode=mode)
        slope = lambda x_v, y_v, w_v: float(np.clip((w_v * x_v * y_v).sum() / max((w_v * x_v * x_v).sum(), 1e-300), 0.0, 1.0))
        by_donor = of_donors(step)
        by_flat = by_donor.reshape(D * M, -1)
        effect = apart(by_donor)
        sum_ws = np.zeros(D * M, dtype=np.float64)
        sum_wl = np.zeros(D * M, dtype=np.float64)
        for s0 in range(0, N, 8192):
            idx_o = order[s0 : min(s0 + 8192, N)]
            c_b = code[idx_o]
            there_b = old[idx_o] + step[idx_o]
            diff_b = step[idx_o] - by_flat[c_b]
            sum_ws += np.bincount(c_b, weights=(there_b * diff_b).sum(axis=1), minlength=D * M)
            sum_wl += np.bincount(c_b, weights=(there_b * left[idx_o]).sum(axis=1), minlength=D * M)
        ws_mat = (sum_ws / n_safe).reshape(D, M, 1) * free_scale
        wl_mat = (sum_wl / n_safe).reshape(D, M, 1) * free_scale
        gone = slope(effect, rest, n)
        hidden = slope(apart(ws_mat, free), wl_mat, free)
        fit = (1.0 - hidden) * T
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
        del step
        return out_Z, counts, np.where(share < 1, held, rich)

    lie = with_fewer(np.minimum(np.percentile(H.depth, SHALLOW) / H.depth, 1.0), 0, counted=False, cal_seed=0)[0]
    _centres = means(lie[order], leaf[order], M)
    if label is None:
        kind = nearest(lie, _centres)
    else:
        kind = np.empty(N, dtype=np.int64)
        for _k in np.unique(label):
            _mk = label == _k
            _lids = np.unique(leaf[_mk])
            kind[_mk] = _lids[nearest(lie[_mk], _centres[_lids])]
    del lie
    share = differ(kind)
    if share.min() == 1:
        return None

    keeps, log = share == 1, np.log(share)
    some = np.where(keeps[donor], rich, H.with_fewer(share[donor], anew(cells, 0), genes, counted=False, noisy=False, mode="none")[3])
    w_keep = rich[:, keeps[donor]]
    q_lo, q_hi = np.percentile(np.log(np.maximum(w_keep, 1.0)), [SHALLOW, 10.0 * SHALLOW], axis=1)
    z_lo, z_hi = float(-ndtri(SHALLOW / 100.0)), float(-ndtri(10.0 * SHALLOW / 100.0))
    z_mode = float(np.sqrt(2.0 * np.log(max(w_keep.shape[1], 2))))
    z_ext = z_mode + 2.0 / z_mode
    fence = np.exp(q_lo - max(z_ext - z_lo, 0.0) / (z_lo - z_hi) * (q_hi - q_lo))
    _q_deep = np.percentile(rich[:, ~keeps[donor]], SHALLOW, axis=1) if (~keeps[donor]).any() else w_keep.min(axis=1)
    least = np.minimum(np.maximum(w_keep.min(axis=1), fence), _q_deep)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        fade = np.where(keeps[donor], 0.0, np.log(some / rich) / log[donor])
    effect = lambda log, stays: donor_effect((level + log[donor])[stays], donor[stays], kind[stays], D, M)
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

    anew_cells = anew(cells, seed)
    share_cell = share[donor]
    cached_held = {}

    def look(number, counted=True):
        if counted and use_compact:
            if number in cached_held:
                h_use = cached_held.pop(number)
                places = None
            else:
                places, _, h_use = with_fewer(share_cell, number, False, "looks")
            stays = (h_use >= least).all(axis=0) | (rich < least).any(axis=0)
            stays |= np.bincount(donor[stays], minlength=D)[donor] == 0
            rt = np.where(stays, h_use[0], 0.0)
            return places, ThinnedView(X, share_cell, anew_cells, genes, number, stays, rt), stays
        places, counts, held = with_fewer(share_cell, number, counted, "looks")
        if not counted and use_compact:
            cached_held[number] = held
        stays = (held >= least).all(axis=0) | (rich < least).any(axis=0)
        stays |= np.bincount(donor[stays], minlength=D)[donor] == 0
        if counted and counts is not None:
            if isinstance(counts, CompactCSR):
                if not stays.all():
                    counts = counts.mask_rows(stays)
            else:
                if not stays.all():
                    counts[np.repeat(~stays, np.diff(X.indptr))] = 0
                counts = sp.csr_matrix((counts, X.indices, X.indptr), shape=X.shape)
        return places, counts, stays

    def drop_embed_state():
        nonlocal old, left, Z, B
        old = left = Z = B = None
    look.drop_embed_state = drop_embed_state
    return look


def both_sides_alike(Z: np.ndarray, X, donor: np.ndarray, leaf: np.ndarray, x: np.ndarray, X0: np.ndarray, seed: int, threads: int, label: np.ndarray | None = None):
    """Equalize depth and cell counts across all sides of q >= 1 contrasts with van der Corput look anti-correlation."""
    fewer, D = at_equal_depth(Z, X, donor, leaf, x, X0, seed, threads, label=label), len(x)
    order = np.lexsort((np.bincount(donor, totals(X), D), np.bincount(donor, minlength=D)))
    donor, x, X0 = np.argsort(order)[donor], x[order], X0[order]
    crowd = lambda n: np.clip(np.rint(alike(n, x, X0)), 1, n).astype(np.int64)
    n = np.bincount(donor, minlength=D)
    if fewer is None and np.array_equal(crowd(n), n):
        return None
    cells = lots(X, threads)[0]

    def look(number, counted=True):
        places, counts, stays = (Z, X, np.ones(len(donor), dtype=bool)) if fewer is None else fewer(number, counted)
        if places is None:
            # Fast counts-only fetch for zero-copy ThinnedView (places already computed in pre-alignment!)
            return None, counts, stays, None
        at = np.flatnonzero(stays)
        at = at[np.lexsort((turned(anew(cells[at], seed, 1), number), donor[at]))]
        n_cur = np.bincount(donor[at], minlength=D)
        stays[at[np.arange(len(at)) - np.repeat(np.cumsum(n_cur) - n_cur, n_cur) >= np.repeat(crowd(n_cur), n_cur)]] = False
        if label is not None and not stays.all():
            for _k in np.unique(label):
                if not stays[label == _k].any():
                    _cand = at[label[at] == _k]
                    if len(_cand):
                        stays[_cand[0]] = True
                    else:
                        stays[np.flatnonzero(label == _k)[0]] = True
        return (places, counts, slice(None), slice(None)) if stays.all() else (places[stays], counts, stays, stand_in(places, donor, stays, label=label))

    def drop_embed_state():
        if fewer is not None and hasattr(fewer, "drop_embed_state"):
            fewer.drop_embed_state()
    look.drop_embed_state = drop_embed_state
    return look
