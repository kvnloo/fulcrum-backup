"""Sparse count execution. Without the optional extension, use the same NumPy operators."""
from __future__ import annotations

from importlib import import_module

import numpy as np
import scipy.sparse as sp

try:
    kernel = import_module("._trellis", __package__)
except ModuleNotFoundError as exc:
    if exc.name != __package__ + "._trellis":
        raise
    kernel = None

_COUNTS = (np.int32, np.int64, np.float32, np.float64)


def _buffer(a):
    return a.ndim == 1 and a.flags.c_contiguous and a.flags.aligned


def can_read(x):
    """Test the buffer layout, not the size, density or statistics of the assay."""
    from ._packed import CompactCSR
    if kernel is None or x.dtype not in _COUNTS:
        return False
    if isinstance(x, CompactCSR):
        return (x._dx.dtype == x.dtype and x._dc.dtype in (np.int16, np.int32, np.int64)
                and all(_buffer(a) for a in (x._q, x._dc, x._dx)))
    return (sp.isspmatrix_csr(x) and x.indices.dtype in (np.int32, np.int64)
            and _buffer(x.indices) and _buffer(x.data))


def can_pack(data, cols):
    # In particular never cast a float outside the uint64 hash domain in C.
    if kernel is None or data.dtype not in _COUNTS or not _buffer(data) or cols >= 2**31:
        return False
    return data.dtype.kind != "f" or data.size == 0 or (bool(np.isfinite(data).all()) and float(data.max()) < 2.**64)


def pack(ptr, col, data, code, cells, genes, delta_type):
    """Write the encoded stream directly, then allocate only the escapes."""
    ptr = np.require(ptr, np.int64, ["C", "A"])
    col = np.require(col, requirements=["C", "A"])
    offsets = np.empty(len(ptr), np.int64)
    size = kernel.encode(ptr, col, data, code, offsets, cells, genes)
    dc, dx = np.empty(size, delta_type), np.empty(size, data.dtype)
    if size and kernel.exceptions(ptr, col, data, code, dc, dx) != size:
        raise RuntimeError("inconsistent escape count")
    return dc, dx, offsets[1:]


def _starts(p):
    from .depth import MANY
    # Keep NumPy power even for the first term: a one-bit change can cross a quantile.
    r = np.minimum(p, 1. - p)
    return (1. - r[:, None]) ** np.arange(MANY + 1, dtype=np.float64)


def read(base, rows, *, share=None, cells=None, genes=None, look=0, stays=None, paired=False):
    """Read a row selection, optionally thinning once, with two possible outputs.

    The paired form preserves coordinates even when the second count is zero,
    to measure the change of a log count. A normal thinned gather drops zeros.
    """
    from . import depth
    from ._packed import CompactCSR, _G_LUT, _X_LUT

    n_rows, n_cols = base.shape
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1:
        raise IndexError("row array must be one-dimensional")
    if rows.size and rows.min() < 0:
        rows = np.where(rows < 0, rows + n_rows, rows)
    if rows.size and (rows.min() < 0 or rows.max() >= n_rows):
        raise IndexError(f"row index out of bounds for axis 0 with size {n_rows}")

    packed = isinstance(base, CompactCSR)
    short, escape, code = np.empty(0, np.int16), np.empty(0, np.int64), np.empty(0, np.uint8)
    if packed:
        ptr = base._orig_indptr
        escape = np.asarray(base._orig_esc_ptr[rows], dtype=np.int64)
        code, col, raw = base._q, base._dc, base._dx
        if col.dtype == np.int16:
            short, col = col, np.empty(0, np.int32)
    else:
        ptr, col, raw = base.indptr, base.indices, base.data
    starts = np.asarray(ptr[rows], dtype=np.int64)
    ends = np.asarray(ptr[rows + 1], dtype=np.int64)
    if packed and base._row_mask is not None:
        ends = np.where(base._row_mask[rows], ends, starts)
    if stays is not None:
        ends = np.where(stays[rows], ends, starts)

    capacity = int((ends - starts).sum())
    y = np.empty(capacity, base.dtype)
    old = np.empty(capacity if paired else 0, base.dtype)
    indices = np.empty(capacity, col.dtype)
    indptr = np.empty(len(rows) + 1, np.int64)
    indptr[0] = 0
    moving = share is not None
    phase = depth.turned(np.zeros(1, np.uint64), look)[0] if moving else 0
    width = max(len(rows), 1)
    if moving:
        # One table row per distinct probability; bound space even if all are distinct.
        width = max(1, depth.LEAST // (depth.MANY + 1))
        genes = np.require(genes, requirements=["A", "C"])
    else:
        p, loc, first = np.empty(0), np.empty(0, np.int64), np.empty((0, 0))
        cell = genes = np.empty(0, np.uint64)

    n = extra = 0
    for i in range(0, len(rows), width):
        j = min(i + width, len(rows))
        if moving:
            p, cell = share[rows[i:j]], cells[rows[i:j]]
            probabilities, loc = np.unique(p, return_inverse=True)
            loc = loc.ravel().astype(np.int64, copy=False)
            first = _starts(probabilities)
        count, tail = kernel.scan(
            starts[i:j], ends[i:j], escape[i:j], code, short, col, raw, _G_LUT, _X_LUT,
            p, loc, first, cell, genes, phase, n_cols, y[n:], indices[n:], indptr[i:j + 1],
            old[n:], packed, moving, not paired,
        )
        indptr[i:j + 1] += n
        n += count
        extra += tail

    if extra:
        # Above MANY the choice of recurrence or normal expansion depends on both
        # the row and the count. Evaluate exactly the existing law on these entries.
        pos = np.flatnonzero(y[:n] > depth.MANY)
        row = rows[np.searchsorted(indptr, pos, side="right") - 1]
        active = share[row] < 1.
        pos, row = pos[active], row[active]
        if len(pos) != extra:
            raise ValueError("invalid count")
        u = depth.uniform(cells[row], genes[indices[pos]], look)
        y[pos] = depth.kept(y[pos], share[row], u)
    if paired:
        return old[:n], y[:n], indices[:n], indptr
    out = sp.csr_matrix((y[:n], indices[:n], indptr), shape=(len(rows), n_cols))
    if extra:
        out.eliminate_zeros()
    if packed and not moving:
        out.has_sorted_indices = base.has_sorted_indices
    return out


def thin(view, rows, dtype):
    out = read(view.base, rows, share=view.share, cells=view.cells, genes=view.genes,
               look=view.look, stays=view.stays)
    return out if dtype is None else out.astype(dtype, copy=False)


def _logs(count, scale, lift):
    return np.log1p(scale * count) * lift


def _differences(count, scale, lift):
    from .depth import _last
    # These are sparse entries before and after thinning, so a zero is possible.
    one, two = np.zeros(len(count)), np.zeros(len(count))
    i = np.flatnonzero(count > 0)
    one[i] = _last(count[i], scale[i], lift[i])
    i = np.flatnonzero(count > 1)
    two[i] = one[i] - _last(count[i] - 1, scale[i], lift[i])
    return one, two


def _tables(count, scale, lift, large, owner):
    from .depth import SMALL, _increments
    x = np.arange(SMALL + 1, dtype=count.dtype)
    h = _logs(x, scale[:, None], lift[:, None])
    y = count[large]
    z = _logs(y, scale[owner], lift[owner])
    s, l = scale.astype(np.float64), lift.astype(np.float64)
    return (h, *_increments(s, l)), (z, *_differences(y, s[owner], l[owner]))


def change(H, share, cells, genes, B, weight, look, noisy):
    """with_fewer without a separate count matrix, for the non-materializing looks."""
    from .depth import SMALL
    N, G = H.X.shape
    step = None if B is None else np.zeros((N, B.shape[1]), dtype=np.float64)
    noise, held = np.zeros((N, 2)), np.zeros((2, N))
    w = np.require(weight, np.float32, ["C", "A"]) if noisy and weight is not None else np.empty(0, np.float32)

    def one(k):
        i, j = H.pieces[k]
        rows = np.flatnonzero(share[i:j] < 1.) + i
        if not len(rows):
            return
        x, y, col, ptr = read(H.X, rows, share=share, cells=cells, genes=genes, look=look, paired=True)
        some = np.flatnonzero(np.diff(ptr))
        if not len(some):
            return
        starts = ptr[some]
        held[0, rows[some]] = np.add.reduceat(y, starts, dtype=np.float64)
        held[1, rows[some]] = np.add.reduceat(y > 0, starts, dtype=np.float64)
        if B is None:
            return

        before, after = H.depth[rows], np.maximum(held[0, rows], 1.)
        sc_a, lf_a = (H.scale / before).astype(np.float32), (before ** H.power).astype(np.float32)
        sc_b, lf_b = (H.scale / after).astype(np.float32), (after ** H.power).astype(np.float32)
        large = np.flatnonzero(x > SMALL)
        owner = np.searchsorted(ptr, large, side="right") - 1
        old, old_tail = _tables(x, sc_a, lf_a, large, owner)
        new, new_tail = _tables(y, sc_b, lf_b, large, owner)
        values = (np.asarray(x, np.float64) for x in (*old, *new, *old_tail, *new_tail))
        diff = np.empty(len(y), np.float32)
        err = np.empty((len(rows), 2))
        if kernel.moments(x, y, col, ptr, w, *values, err, diff) != len(large):
            raise RuntimeError("inconsistent large count traversal")
        noise[rows] = err
        step[rows] = sp.csr_matrix((diff, col, ptr), shape=(len(rows), G)) @ B
        if H.power:
            step[rows] -= np.outer(lf_b - lf_a, H.centre @ B)

    H.over(one)
    return None, step, noise, held


def noise(H, weight):
    """The same two moments as Logs.noise, without a row-index array per molecule."""
    from .depth import SMALL, _increments, bounded_map, in_common, worker_pool
    out = np.zeros(H.X.shape[0])
    weight = np.require(weight, np.float64, ["C", "A"])
    total = np.zeros((2, H.X.shape[1]))

    def one(k):
        i, j = H.pieces[k]
        x, col, ptr = H._raw_slice(i, j)
        ptr = np.require(ptr, np.int64, ["C", "A"])
        scale, lift = H.scale / H.depth[i:j], H.lift[i:j]
        last, two = _increments(scale, lift)
        a = np.arange(SMALL + 1, dtype=x.dtype)[None, :]
        first, second = a * last * last, a * (a - 1.) / 2. * two * two
        large = np.flatnonzero(x > SMALL)
        row = np.searchsorted(ptr, large, side="right") - 1
        y = x[large]
        u, v = _differences(y, scale[row], lift[row])
        columns = np.zeros_like(total)
        count = kernel.noise(x, col, ptr, weight, first, second,
                             y * u * u, y * (y - 1.) / 2. * v * v, out[i:j], columns)
        if count != len(large):
            raise RuntimeError("inconsistent large count traversal")
        return columns

    with worker_pool(H.threads) as pool:
        for part in bounded_map(pool, H.threads, one, range(len(H.pieces))):
            total += part
    return out, in_common(*total)
