"""Lossless 1-byte pair-encoded, flat in-memory CSR container for large single-cell count matrices.

Every positive integer count x in {1..8} with positive sorted column gap 1 <= g <= 2^(8 - x)
is encoded bijectively into a single nonzero byte:

    q = (2 * g - 1) * 2^(x - 1)   in {1..255}

Any entry outside that domain writes sentinel q = 0 and stores the exact signed column delta in
``dc`` and original typed value in ``dx``. Flat single-array storage gives O(1)-dispatch
vectorized row gathers even across 900+ scattered leaves, while pre-allocating ``q`` directly
from backed HDF5 dataset length avoids monolithic concatenation copies (zero temp files,
zero mmap, 100% portable).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import _stream

_X_LUT = np.zeros(256, dtype=np.uint8)
_G_LUT = np.zeros(256, dtype=np.int32)
for _q in range(1, 256):
    _tz = (_q & -_q).bit_length() - 1
    _X_LUT[_q] = _tz + 1
    _G_LUT[_q] = 1 + (_q >> (_tz + 1))

_MAX_GAP = np.array([0, 128, 64, 32, 16, 8, 4, 2, 1], dtype=np.int64)


def _mixed64(z: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer (matches fulcrum.depth.mixed bit-for-bit)."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _delta_dtype(n_cols: int):
    if n_cols < 32767:
        return np.int16
    if n_cols < 2147483647:
        return np.int32
    return np.int64


def pack_csr_arrays(
    indices: np.ndarray,
    data: np.ndarray,
    indptr: np.ndarray,
    n_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Losslessly pack one CSR block (0-based indptr) into (q: uint8, dc, dx)."""
    nnz = int(indptr[-1])
    dc_dtype = _delta_dtype(n_cols)
    if nnz == 0:
        return (
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=dc_dtype),
            np.empty(0, dtype=data.dtype),
        )
    idx = np.asarray(indices, dtype=np.int32 if n_cols < 2147483647 else np.int64)
    gaps = np.empty(nnz, dtype=idx.dtype)
    gaps[0] = idx[0] + 1
    if nnz > 1:
        np.subtract(idx[1:], idx[:-1], out=gaps[1:])
    starts = indptr[:-1]
    nonempty = indptr[1:] > starts
    if nonempty.any():
        row_starts = starts[nonempty]
        gaps[row_starts] = idx[row_starts] + 1

    if np.issubdtype(data.dtype, np.integer):
        fit_x = (data >= 1) & (data <= 8)
        x_int = np.where(fit_x, data, 0).astype(np.int32, copy=False)
    else:
        xf = data.astype(np.float64, copy=False)
        fit_x = np.isfinite(xf) & (xf >= 1.0) & (xf <= 8.0) & (xf == np.floor(xf))
        x_int = np.where(fit_x, xf, 0).astype(np.int32)

    fit = fit_x & (gaps >= 1) & (gaps <= _MAX_GAP[x_int])
    q = np.zeros(nnz, dtype=np.uint8)
    if fit.any():
        gf = gaps[fit].astype(np.uint16, copy=False)
        xf_i = x_int[fit].astype(np.uint16, copy=False)
        q[fit] = (((gf << 1) - 1) << (xf_i - 1)).astype(np.uint8)
    esc = ~fit
    if esc.any():
        dc = gaps[esc].astype(dc_dtype, copy=False)
        dx = data[esc].copy()
    else:
        dc = np.empty(0, dtype=dc_dtype)
        dx = np.empty(0, dtype=data.dtype)
    return q, dc, dx


def unpack_csr_arrays(
    q: np.ndarray,
    dc: np.ndarray,
    dx: np.ndarray,
    indptr: np.ndarray,
    dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast lossless unpack into (indices: int32, data: dtype)."""
    nnz = len(q)
    if nnz == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=dtype)
    gaps = _G_LUT[q].copy()
    vals = _X_LUT[q].astype(dtype)
    esc = q == 0
    if esc.any():
        gaps[esc] = dc.astype(np.int32, copy=False)
        vals[esc] = dx
    starts = indptr[:-1]
    ends = indptr[1:]
    nonempty = ends > starts
    rs = starts[nonempty]
    gaps[rs] -= 1
    if len(rs) > 1:
        cs = np.cumsum(gaps, dtype=np.int64)
        base = np.zeros(len(rs), dtype=np.int64)
        base[1:] = cs[rs[1:] - 1]
        counts = ends[nonempty] - rs
        cs -= np.repeat(base, counts)
        return cs.astype(np.int32, copy=False), vals
    return np.cumsum(gaps, dtype=np.int32), vals


class _ChunkBuilder:
    """Accumulates chunked 1-D NumPy arrays with single final concatenation."""

    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
        self._parts: list[np.ndarray] = []
        self._len = 0

    def append(self, arr: np.ndarray) -> None:
        if len(arr):
            self._parts.append(np.asarray(arr, dtype=self.dtype))
            self._len += len(arr)

    def finish(self) -> np.ndarray:
        if self._len == 0:
            return np.empty(0, dtype=self.dtype)
        if len(self._parts) == 1:
            out = self._parts[0]
            self._parts.clear()
            return out
        out = np.empty(self._len, dtype=self.dtype)
        pos = 0
        for p in self._parts:
            n = len(p)
            out[pos : pos + n] = p
            pos += n
        self._parts.clear()
        return out


def _hdf5_nnz_hint(X) -> int | None:
    """Return exact HDF5 data-array length in O(1) if X is a backed anndata CSRDataset."""
    grp = getattr(X, "group", None)
    if grp is not None and "data" in grp:
        try:
            return int(grp["data"].shape[0])
        except Exception:
            return None
    return None


class CompactCSR:
    """Read-only, lossless 1-byte pair-encoded flat in-memory CSR matrix.

    Single flat (q, dc, dx) arrays give O(1)-dispatch vectorized row gathers across 900+
    scattered leaves with zero per-segment Python loop overhead, zero temp files, and zero mmap.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        dtype,
        indptr: np.ndarray,
        esc_ptr: np.ndarray,
        q: np.ndarray,
        dc: np.ndarray,
        dx: np.ndarray,
        row_totals: np.ndarray,
        row_pos: np.ndarray,
        cell_h0: np.ndarray,
        raw_gene_sum: np.ndarray,
        has_sorted_indices: bool = True,
        row_mask: np.ndarray | None = None,
    ):
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = np.dtype(dtype)
        self._orig_indptr = indptr
        self._orig_esc_ptr = esc_ptr
        self._q = q
        self._dc = dc
        self._dx = dx
        self._row_mask = row_mask
        self.has_sorted_indices = bool(has_sorted_indices)
        self.has_canonical_format = True
        self.row_totals = row_totals
        self.row_pos = row_pos
        self.cell_h0 = cell_h0
        self.raw_gene_sum = raw_gene_sum

        if row_mask is None:
            self.indptr = indptr
            self.nnz = int(indptr[-1])
        else:
            lens = np.where(row_mask, np.diff(indptr), 0)
            self.indptr = np.empty(self.shape[0] + 1, dtype=np.int64)
            self.indptr[0] = 0
            np.cumsum(lens, out=self.indptr[1:])
            self.nnz = int(self.indptr[-1])

    @property
    def nbytes(self) -> int:
        return int(
            self._q.nbytes
            + self._dc.nbytes
            + self._dx.nbytes
            + self._orig_indptr.nbytes
            + self._orig_esc_ptr.nbytes
            + self.row_totals.nbytes
            + self.row_pos.nbytes
            + self.cell_h0.nbytes
            + self.raw_gene_sum.nbytes
        )

    def slice_csr(self, i: int, j: int) -> sp.csr_matrix:
        """Materialize rows [i, j) as an exact canonical sp.csr_matrix."""
        i, j = max(0, int(i)), min(self.shape[0], int(j))
        if j <= i:
            return sp.csr_matrix((0, self.shape[1]), dtype=self.dtype)
        if _stream.can_read(self):
            return _stream.read(self, np.arange(i, j, dtype=np.int64))
        if self._row_mask is not None:
            mask_sl = self._row_mask[i:j]
            if not mask_sl.any():
                return sp.csr_matrix((j - i, self.shape[1]), dtype=self.dtype)
            if not mask_sl.all():
                active = np.flatnonzero(mask_sl) + i
                sub = self._gather_unmasked(active)
                lens = np.zeros(j - i, dtype=np.int64)
                lens[mask_sl] = np.diff(sub.indptr)
                new_indptr = np.empty(j - i + 1, dtype=np.int64)
                new_indptr[0] = 0
                np.cumsum(lens, out=new_indptr[1:])
                out = sp.csr_matrix((sub.data, sub.indices, new_indptr), shape=(j - i, self.shape[1]))
                out.has_sorted_indices = self.has_sorted_indices
                return out
        a, b = int(self._orig_indptr[i]), int(self._orig_indptr[j])
        ea, eb = int(self._orig_esc_ptr[i]), int(self._orig_esc_ptr[j])
        loc_ind = self._orig_indptr[i : j + 1] - a
        idx, vals = unpack_csr_arrays(self._q[a:b], self._dc[ea:eb], self._dx[ea:eb], loc_ind, self.dtype)
        out = sp.csr_matrix((vals, idx, loc_ind), shape=(j - i, self.shape[1]))
        out.has_sorted_indices = self.has_sorted_indices
        return out

    def _gather_unmasked(self, rows: np.ndarray) -> sp.csr_matrix:
        """Single-shot vectorized gather across arbitrary row indices (zero segment loops!)."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size:
            if (rows < 0).any():
                rows = np.where(rows < 0, rows + self.shape[0], rows)
            if (rows < 0).any() or (rows >= self.shape[0]).any():
                raise IndexError(f"row index out of bounds for axis 0 with size {self.shape[0]}")
        n_rows = len(rows)
        if n_rows == 0:
            return sp.csr_matrix((0, self.shape[1]), dtype=self.dtype)
        starts = self._orig_indptr[rows]
        ends = self._orig_indptr[rows + 1]
        lens = ends - starts
        tot_nnz = int(lens.sum())
        if tot_nnz == 0:
            return sp.csr_matrix((n_rows, self.shape[1]), dtype=self.dtype)
        loc_ind = np.empty(n_rows + 1, dtype=np.int64)
        loc_ind[0] = 0
        np.cumsum(lens, out=loc_ind[1:])

        if n_rows == 1 or np.array_equal(rows[1:], rows[:-1] + 1):
            a, b = int(starts[0]), int(ends[-1])
            ea, eb = int(self._orig_esc_ptr[rows[0]]), int(self._orig_esc_ptr[rows[-1] + 1])
            idx, vals = unpack_csr_arrays(self._q[a:b], self._dc[ea:eb], self._dx[ea:eb], loc_ind, self.dtype)
            out = sp.csr_matrix((vals, idx, loc_ind), shape=(n_rows, self.shape[1]))
            out.has_sorted_indices = self.has_sorted_indices
            return out

        nz_m = lens > 0
        nz_s, nz_l = starts[nz_m], lens[nz_m]
        q_off = np.repeat(nz_s, nz_l) + (np.arange(tot_nnz, dtype=np.int64) - np.repeat(loc_ind[:-1][nz_m], nz_l))
        q_sub = self._q[q_off]

        es = self._orig_esc_ptr[rows]
        el = self._orig_esc_ptr[rows + 1] - es
        tot_e = int(el.sum())
        if tot_e > 0:
            enz = el > 0
            ecum = np.cumsum(el[enz]) - el[enz]
            e_off = np.repeat(es[enz], el[enz]) + (np.arange(tot_e, dtype=np.int64) - np.repeat(ecum, el[enz]))
            dc_sub, dx_sub = self._dc[e_off], self._dx[e_off]
        else:
            dc_sub = np.empty(0, dtype=self._dc.dtype)
            dx_sub = np.empty(0, dtype=self._dx.dtype)

        idx, vals = unpack_csr_arrays(q_sub, dc_sub, dx_sub, loc_ind, self.dtype)
        out = sp.csr_matrix((vals, idx, loc_ind), shape=(n_rows, self.shape[1]))
        out.has_sorted_indices = self.has_sorted_indices
        return out

    def gather_csr(self, rows: np.ndarray) -> sp.csr_matrix:
        """Materialize arbitrary row indices respecting any active row_mask."""
        rows = np.asarray(rows, dtype=np.int64)
        if _stream.can_read(self):
            return _stream.read(self, rows)
        if rows.size:
            if (rows < 0).any():
                rows = np.where(rows < 0, rows + self.shape[0], rows)
            if (rows < 0).any() or (rows >= self.shape[0]).any():
                raise IndexError(f"row index out of bounds for axis 0 with size {self.shape[0]}")
        if self._row_mask is None:
            return self._gather_unmasked(rows)
        keep = self._row_mask[rows]
        if keep.all():
            return self._gather_unmasked(rows)
        if not keep.any():
            return sp.csr_matrix((len(rows), self.shape[1]), dtype=self.dtype)
        sub = self._gather_unmasked(rows[keep])
        lens = np.zeros(len(rows), dtype=np.int64)
        lens[keep] = np.diff(sub.indptr)
        new_indptr = np.empty(len(rows) + 1, dtype=np.int64)
        new_indptr[0] = 0
        np.cumsum(lens, out=new_indptr[1:])
        out = sp.csr_matrix((sub.data, sub.indices, new_indptr), shape=(len(rows), self.shape[1]))
        out.has_sorted_indices = self.has_sorted_indices
        return out

    def sum(self, axis=None):
        """CSR-compatible sum (axis=1 is O(1) from precomputed row_totals; axis=0 is chunked)."""
        if axis is None:
            return float(self.row_totals.sum())
        if axis in (1, -1):
            return self.row_totals[:, None].copy()
        if axis == 0:
            acc = np.zeros(self.shape[1], dtype=np.float64)
            for i in range(0, self.shape[0], 16384):
                sub = self.slice_csr(i, min(i + 16384, self.shape[0]))
                if sub.nnz > 0:
                    acc += np.asarray(sub.sum(axis=0)).ravel()
            return acc[None, :]
        raise ValueError(f"Unsupported axis={axis}")

    def tocsr(self) -> sp.csr_matrix:
        return self.slice_csr(0, self.shape[0])

    def toarray(self) -> np.ndarray:
        return self.tocsr().toarray()

    def copy(self) -> CompactCSR:
        return CompactCSR(
            shape=self.shape, dtype=self.dtype,
            indptr=self._orig_indptr.copy(), esc_ptr=self._orig_esc_ptr.copy(),
            q=self._q.copy(), dc=self._dc.copy(), dx=self._dx.copy(),
            row_totals=self.row_totals.copy(), row_pos=self.row_pos.copy(),
            cell_h0=self.cell_h0.copy(), raw_gene_sum=self.raw_gene_sum.copy(),
            has_sorted_indices=self.has_sorted_indices,
            row_mask=None if self._row_mask is None else self._row_mask.copy(),
        )

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            if step == 1:
                return self.slice_csr(start, stop)
            return self.gather_csr(np.arange(start, stop, step, dtype=np.int64))
        if isinstance(key, tuple) and len(key) == 2:
            r_key, c_key = key
            return self[r_key][:, c_key]
        arr = np.asarray(key)
        if arr.dtype == bool:
            return self.gather_csr(np.flatnonzero(arr))
        if arr.ndim == 0:
            idx = int(arr)
            if idx < 0:
                idx += self.shape[0]
            if idx < 0 or idx >= self.shape[0]:
                raise IndexError(f"row index {int(arr)} out of bounds for axis 0 with size {self.shape[0]}")
            return self.slice_csr(idx, idx + 1)
        return self.gather_csr(arr)

    def mask_rows(self, stays: np.ndarray) -> CompactCSR:
        """Return a lightweight masked CompactCSR (O(dropped nnz), zero full-matrix copy) with exact uint64 raw_gene_sum."""
        stays = np.asarray(stays, dtype=bool)
        new_mask = stays.copy() if self._row_mask is None else (self._row_mask & stays)
        if new_mask.all():
            return self
        dropped = np.flatnonzero(~stays) if self._row_mask is None else np.flatnonzero(self._row_mask & ~stays)
        new_totals = self.row_totals.copy()
        new_pos = self.row_pos.copy()
        new_h0 = self.cell_h0.copy()
        new_gene_sum = self.raw_gene_sum.copy()
        if len(dropped) > 0:
            new_totals[dropped] = 0.0
            new_pos[dropped] = 0
            new_h0[dropped] = np.uint64(0)
            for s0 in range(0, len(dropped), 8192):
                dr = dropped[s0 : s0 + 8192]
                sub = self._gather_unmasked(dr)
                if sub.nnz > 0:
                    h_dr = self.cell_h0[dr]
                    sub_u64 = sp.csr_matrix((sub.data.astype(np.uint64), sub.indices, sub.indptr), shape=sub.shape)
                    new_gene_sum = (new_gene_sum - (sub_u64.T @ h_dr)).astype(np.uint64, copy=False)
        return CompactCSR(
            shape=self.shape, dtype=self.dtype,
            indptr=self._orig_indptr, esc_ptr=self._orig_esc_ptr,
            q=self._q, dc=self._dc, dx=self._dx,
            row_totals=new_totals, row_pos=new_pos,
            cell_h0=new_h0, raw_gene_sum=new_gene_sum,
            has_sorted_indices=self.has_sorted_indices,
            row_mask=new_mask,
        )

    @classmethod
    def ingest_backed(cls, X, chunk_rows: int = 16384) -> tuple[CompactCSR | None, bool, str]:
        """Single-pass streaming validation + canonicalization + flat 1-byte packing (pre-allocates q from HDF5 nnz!)."""
        N, G = int(X.shape[0]), int(X.shape[1])
        probe = sp.csr_matrix(X[0 : min(N, 64)])
        base_dt = np.dtype(probe.dtype)
        target_dt = np.dtype(np.int32) if (np.issubdtype(base_dt, np.integer) and base_dt.itemsize < 4) else base_dt

        nnz_hint = _hdf5_nnz_hint(X)
        q_pre = np.empty(nnz_hint, dtype=np.uint8) if (nnz_hint is not None and nnz_hint >= 0) else None
        q_b = None if q_pre is not None else _ChunkBuilder(np.uint8)
        dc_b = _ChunkBuilder(_delta_dtype(G))
        dx_b = _ChunkBuilder(target_dt)

        indptr = np.empty(N + 1, dtype=np.int64)
        esc_ptr = np.empty(N + 1, dtype=np.int64)
        indptr[0] = 0
        esc_ptr[0] = 0
        row_totals = np.zeros(N, dtype=np.float64)
        row_pos = np.zeros(N, dtype=np.int32)
        cell_h0 = np.zeros(N, dtype=np.uint64)
        raw_gene_sum = np.zeros(G, dtype=np.uint64)
        ones_g = np.ones(G, dtype=np.uint64)

        lo, hi = np.inf, -np.inf
        max_val = 0.0
        nnz_acc = 0
        esc_acc = 0
        for r0 in range(0, N, chunk_rows):
            r1 = min(r0 + chunk_rows, N)
            blk = sp.csr_matrix(X[r0:r1])
            arr = np.asarray(blk.data)
            if np.issubdtype(arr.dtype, np.floating) and not (
                np.isfinite(arr).all() and (arr >= 0).all() and np.array_equal(arr, np.floor(arr))
            ):
                return None, True, "expression matrix contains non-integer or negative values"
            nz = arr[arr != 0]
            if nz.size > 0:
                c_lo, c_hi = float(np.min(nz)), float(np.max(nz))
                lo = min(lo, c_lo)
                hi = max(hi, c_hi)
                max_val = max(max_val, c_hi)
            if lo < 0.0:
                return None, True, "expression matrix contains negative values"

            if blk.dtype != target_dt:
                blk = blk.astype(target_dt, copy=False)
            if not blk.has_canonical_format:
                blk.sum_duplicates()
            if np.count_nonzero(blk.data) < blk.nnz:
                blk.eliminate_zeros()
            if not blk.has_sorted_indices:
                blk.sort_indices()

            m = r1 - r0
            c_ind = np.asarray(blk.indptr, dtype=np.int64)
            c_idx = np.asarray(blk.indices, dtype=np.int32)
            c_dat = np.asarray(blk.data, dtype=target_dt)
            c_nnz = int(c_ind[-1])
            indptr[r0 + 1 : r1 + 1] = nnz_acc + c_ind[1:]

            if c_nnz > 0:
                some = np.diff(c_ind) > 0
                if some.any():
                    row_totals[r0:r1][some] = np.add.reduceat(c_dat, c_ind[:-1][some], dtype=np.float64)
                    row_pos[r0:r1][some] = np.add.reduceat((c_dat > 0).astype(np.int32), c_ind[:-1][some], dtype=np.int32)
                direct = q_pre is not None and nnz_acc + c_nnz <= len(q_pre)
                if _stream.can_pack(c_dat, G):
                    q_c = q_pre[nnz_acc : nnz_acc + c_nnz] if direct else np.empty(c_nnz, np.uint8)
                    dc_c, dx_c, offsets = _stream.pack(
                        c_ind, c_idx, c_dat, q_c, cell_h0[r0:r1], raw_gene_sum, _delta_dtype(G)
                    )
                else:
                    u_dat = c_dat.astype(np.uint64)
                    h0 = _mixed64(sp.csr_matrix((_mixed64(u_dat), c_idx, c_ind), shape=(m, G)) @ ones_g)
                    cell_h0[r0:r1] = h0
                    raw_gene_sum = (raw_gene_sum + (sp.csr_matrix((u_dat, c_idx, c_ind), shape=(m, G)).T @ h0)).astype(np.uint64, copy=False)
                    q_c, dc_c, dx_c = pack_csr_arrays(c_idx, c_dat, c_ind, G)
                    if direct:
                        q_pre[nnz_acc : nnz_acc + c_nnz] = q_c
                    e_cnt = np.zeros(m, dtype=np.int64)
                    if some.any():
                        e_cnt[some] = np.add.reduceat((q_c == 0).astype(np.int64), c_ind[:-1][some])
                    offsets = np.cumsum(e_cnt)
                if not direct:
                    if q_pre is not None:
                        q_b = _ChunkBuilder(np.uint8)
                        q_b.append(q_pre[:nnz_acc].copy())
                        q_pre = None
                    q_b.append(q_c)
                dc_b.append(dc_c)
                dx_b.append(dx_c)
                esc_ptr[r0 + 1 : r1 + 1] = offsets + esc_acc
                esc_acc = int(esc_ptr[r1])
            else:
                esc_ptr[r0 + 1 : r1 + 1] = esc_acc
            nnz_acc += c_nnz

        if lo == 1.0 and hi == 1.0:
            return None, True, "expression matrix is strictly binary (0/1 only)"

        q_arr = q_pre[:nnz_acc] if q_pre is not None else q_b.finish()
        dc_arr = dc_b.finish()
        dx_arr = dx_b.finish()
        final_dt = target_dt
        if np.issubdtype(target_dt, np.integer) and target_dt.itemsize < 8 and max_val * max(N, 1) > float(np.iinfo(np.int32).max):
            final_dt = np.dtype(np.int64)
            dx_arr = dx_arr.astype(final_dt, copy=False)

        return (
            cls(
                shape=(N, G), dtype=final_dt, indptr=indptr, esc_ptr=esc_ptr,
                q=q_arr, dc=dc_arr, dx=dx_arr, row_totals=row_totals, row_pos=row_pos,
                cell_h0=cell_h0, raw_gene_sum=raw_gene_sum, has_sorted_indices=True,
            ),
            False,
            "",
        )


class ThinnedView:
    """Zero-copy on-the-fly thinned view over a base CSR or CompactCSR matrix (0 B duplicate count buffer!).

    Applies exact binomial thinning kept(x, share[row], uniform(cells[row], genes[col], look)) inside each
    bounded-nnz slice_csr / gather_csr window — bit-identical to pre-materializing a thinned copy while
    eliminating the entire second count matrix (~1.8 GiB at 1.26M cells / 1B nnz).
    """

    def __init__(
        self,
        base,
        share: np.ndarray,
        cells: np.ndarray,
        genes: np.ndarray,
        look: int,
        stays: np.ndarray,
        row_totals: np.ndarray,
    ):
        self.base = base
        self.shape = base.shape
        self.dtype = base.dtype
        self.indptr = base.indptr
        self.nnz = int(base.nnz)
        self.share = np.asarray(share, dtype=np.float64)
        self.cells = np.asarray(cells, dtype=np.uint64)
        self.genes = np.asarray(genes, dtype=np.uint64)
        self.look = int(look)
        self.stays = np.asarray(stays, dtype=bool)
        self.row_totals = np.asarray(row_totals, dtype=np.float64)
        self.has_sorted_indices = True

    def _thin_sub(self, sub: sp.csr_matrix, orig_rows: np.ndarray) -> sp.csr_matrix:
        if sub.nnz == 0:
            return sub
        from .depth import kept, uniform
        lens = np.diff(sub.indptr)
        m = len(orig_rows)
        row_rel = np.repeat(np.arange(m, dtype=np.int64), lens)
        abs_rows = orig_rows[row_rel]
        data = sub.data.copy()
        st_nz = self.stays[abs_rows]
        if not st_nz.all():
            data[~st_nz] = 0
        cut = np.flatnonzero(st_nz & (self.share[abs_rows] < 1.0))
        if len(cut) > 0:
            r_c = abs_rows[cut]
            data[cut] = kept(data[cut], self.share[r_c], uniform(self.cells[r_c], self.genes[sub.indices[cut]], self.look))
        nz = data != 0
        if nz.all():
            return sp.csr_matrix((data, sub.indices, sub.indptr), shape=sub.shape)
        c_dat = data[nz]
        c_idx = sub.indices[nz]
        row_nz = np.bincount(row_rel[nz], minlength=m)
        c_ind = np.empty(m + 1, dtype=np.int64)
        c_ind[0] = 0
        np.cumsum(row_nz, out=c_ind[1:])
        return sp.csr_matrix((c_dat, c_idx, c_ind), shape=sub.shape)

    def slice_csr(self, start: int, stop: int, dtype=None) -> sp.csr_matrix:
        if 0 <= start <= stop <= self.shape[0] and _stream.can_read(self.base):
            return _stream.thin(self, np.arange(start, stop, dtype=np.int64), dtype)
        if isinstance(self.base, CompactCSR):
            sub = self.base.slice_csr(start, stop)
        else:
            a, b = int(self.base.indptr[start]), int(self.base.indptr[stop])
            sub = sp.csr_matrix((self.base.data[a:b], self.base.indices[a:b], self.base.indptr[start:stop + 1] - a), shape=(stop - start, self.shape[1]))
        out = self._thin_sub(sub, np.arange(start, stop, dtype=np.int64))
        return out if dtype is None or out.dtype == dtype else out.astype(dtype, copy=False)

    def gather_csr(self, rows: np.ndarray, dtype=None) -> sp.csr_matrix:
        rows = np.asarray(rows, dtype=np.int64)
        if _stream.can_read(self.base):
            return _stream.thin(self, rows, dtype)
        if isinstance(self.base, CompactCSR):
            sub = self.base.gather_csr(rows)
        else:
            sub = self.base[rows]
        out = self._thin_sub(sub, rows)
        return out if dtype is None or out.dtype == dtype else out.astype(dtype, copy=False)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            if step == 1:
                return self.slice_csr(start, stop)
            return self.gather_csr(np.arange(start, stop, step, dtype=np.int64))
        arr = np.asarray(key)
        if arr.dtype == bool:
            return self.gather_csr(np.flatnonzero(arr))
        if arr.ndim == 0:
            idx = int(arr)
            if idx < 0:
                idx += self.shape[0]
            return self.slice_csr(idx, idx + 1)
        return self.gather_csr(arr.astype(np.int64, copy=False))
