"""Compare the installed count reader and the NumPy reader on identical data."""
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp

from fulcrum import _stream, depth
from fulcrum._packed import CompactCSR, ThinnedView


def _strided(x):
    a = np.empty((len(x), 3), dtype=x.dtype)
    a[:, 1] = x
    a.flags.writeable = False
    return a[:, 1]


def _exact(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    assert x.tobytes() == y.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("packed", [False, True])
def test_count_order_precision_and_layout(dtype, packed):
    """At float32 precision two decrements by one need not equal one decrement by two."""
    rng = np.random.default_rng(526)
    n, g = 51, 37
    y = rng.poisson(2., (n, g)).astype(dtype)
    y[:4, :] = 0
    y[4:17, :] = rng.integers(2 ** 23, 2 ** 29, (13, g))
    y[4:17, 0] = np.resize([2 ** 24 + 2, 2 ** 25, 2 ** 25 + 4], 13)
    x = sp.csr_matrix(y)
    x.data[::43] = 0
    x.indices = x.indices.astype(np.int64)  # column width independent of pointer width
    old = x.copy()
    cells, genes = map(_strided, depth.lots(x, 1))
    share = _strided(np.resize([0., .45, .5, .9, np.nextafter(1., 0.), 1.], n))
    B = rng.normal(size=(g, 7))
    weight = _strided(rng.lognormal(size=g).astype(np.float32))
    mask, stays = rng.random(n) > .25, rng.random(n) > .1
    rows = np.r_[rng.permutation(n), -1, -n, 6, 6]

    def run():
        a = CompactCSR.ingest_backed(x, chunk_rows=11)[0].mask_rows(mask) if packed else x
        H = depth.Logs(a, 1.e4, threads=2, power=.5)
        H.pieces = [(i, min(i + 13, n)) for i in range(0, n, 13)]
        step, noise, held = H.with_fewer(share, cells, genes, B, weight, look=3, counted=False)[1:]
        v = ThinnedView(a, share, cells, genes, 3, stays, H.depth).gather_csr(rows)
        return step, noise, held, *H.noise(weight), v.indptr, v.indices, v.data

    with patch.object(_stream, "kernel", None):
        expected = run()
    for a, b in zip(expected, run()):
        _exact(a, b)
    _exact(old.data, x.data)
    np.testing.assert_array_equal(old.indices, x.indices)
    np.testing.assert_array_equal(old.indptr, x.indptr)


def test_repeated_and_empty_rows_preserve_original_int64_values():
    # None of these integers is representable as a double.
    x = sp.csr_matrix(np.array([[0, 0], [2**53 + 1, 0], [0, 2**60 - 1], [2**62 + 5, 1]], np.int64))
    p = np.ones(x.shape[0])
    mask = p.astype(bool)
    rows = np.array([0, 2, -1, 1, 1, 0])
    for a in (x, CompactCSR.ingest_backed(x, chunk_rows=1)[0]):
        v = ThinnedView(a, p, *depth.lots(x, 1), 2, mask, depth.totals(x))
        _exact(v.gather_csr(rows).toarray(), x[rows].toarray())
        for bad in ([len(p)], [-len(p) - 1]):
            with pytest.raises(IndexError):
                v.gather_csr(bad)


@pytest.mark.parametrize("bad", [-1., .5, np.inf, np.nan])
def test_noncounts_in_a_later_sparse_chunk_are_not_encoded(bad):
    x = sp.csr_matrix([[1., 2.], [1., 1.], [bad, 0.]])
    value, invalid, _ = CompactCSR.ingest_backed(x, chunk_rows=2)
    assert invalid and value is None
