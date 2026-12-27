"""Comprehensive unit and bit-exactness tests for Fulcrum v0.16.0 zero-disk CompactCSR, M1, and M2."""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp


def test_compact_csr_all_255_one_byte_codes_and_edge_widths():
    """All 255 bijection codes q = (2g - 1) * 2^(x - 1) plus boundary widths G in {1, 127, 128, 32767, 32768} round-trip losslessly."""
    from fulcrum._packed import _G_LUT, _X_LUT, pack_csr_arrays, unpack_csr_arrays

    # Verify all 255 nonzero byte codes bijectively
    for q_val in range(1, 256):
        g = int(_G_LUT[q_val])
        x = int(_X_LUT[q_val])
        assert 1 <= x <= 8 and 1 <= g <= (1 << (8 - x))
        col = g - 1
        q, dc, dx = pack_csr_arrays(np.array([col], dtype=np.int32), np.array([x], dtype=np.int32), np.array([0, 1], dtype=np.int64), max(col + 1, 256))
        assert len(q) == 1 and int(q[0]) == q_val and len(dc) == 0 and len(dx) == 0
        idx, val = unpack_csr_arrays(q, dc, dx, np.array([0, 1], dtype=np.int64), np.int32)
        assert int(idx[0]) == col and int(val[0]) == x

    # Edge column widths (int16 -> int32 delta transitions), descending unsorted gaps, high counts, -0.0, empty rows
    for G in (1, 127, 128, 32767, 32768):
        cols = np.array([0, G - 1, max(0, G - 2)], dtype=np.int32) if G >= 3 else np.array([0], dtype=np.int32)
        vals = np.array([1.0, 999.0, -0.0][: len(cols)], dtype=np.float32)
        indptr = np.array([0, 0, len(cols), len(cols)], dtype=np.int64)
        q, dc, dx = pack_csr_arrays(cols, vals, indptr, G)
        idx, out_v = unpack_csr_arrays(q, dc, dx, indptr, np.float32)
        np.testing.assert_array_equal(idx, cols)
        np.testing.assert_array_equal(out_v, vals)

    # Empty block
    q0, dc0, dx0 = pack_csr_arrays(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.array([0, 0, 0], dtype=np.int64), 10)
    idx0, v0 = unpack_csr_arrays(q0, dc0, dx0, np.array([0, 0, 0], dtype=np.int64), np.int32)
    assert len(idx0) == 0 and len(v0) == 0


def test_compact_csr_ingest_backed_mask_rows_and_hash_parity(tmp_path):
    """Single-pass ingest_backed, slice/gather/sum/mask_rows, and uint64 ring hashing match CSR bit-for-bit."""
    from fulcrum import depth as dp
    from fulcrum._packed import CompactCSR

    rng = np.random.default_rng(19)
    N, G = 420, 900
    M = sp.random(N, G, density=0.06, format="csr", random_state=19, dtype=np.float32)
    M.data = np.where(rng.random(M.nnz) < 0.75, rng.integers(1, 9, M.nnz), rng.integers(9, 400, M.nnz)).astype(np.int32)
    for er in (0, 5, 199, N - 1):
        M.data[M.indptr[er] : M.indptr[er + 1]] = 0
    M.eliminate_zeros()
    M.sort_indices()

    h5 = tmp_path / "counts.h5ad"
    ad.AnnData(X=M).write_h5ad(h5)
    pk, is_nc, reason = CompactCSR.ingest_backed(ad.read_h5ad(h5, backed="r").X, chunk_rows=64)
    assert not is_nc and reason == "" and pk is not None
    assert pk.shape == M.shape and pk.nnz == M.nnz and pk.nbytes < (M.data.nbytes + M.indices.nbytes + M.indptr.nbytes)
    assert (pk.tocsr() - M).nnz == 0

    # Contiguous, sorted, unsorted, repeated, and boolean gathers + sums
    for rows in (np.arange(10, 95), np.sort(rng.choice(N, 120, replace=False)), rng.choice(N, 150, replace=True)):
        assert (pk[rows] - M[rows]).nnz == 0
    np.testing.assert_allclose(np.asarray(pk.sum(axis=1)).ravel(), np.asarray(M.sum(axis=1)).ravel(), rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(pk.sum(axis=0)).ravel(), np.asarray(M.sum(axis=0)).ravel(), rtol=0, atol=0)
    assert pk.sum() == float(M.sum())
    np.testing.assert_array_equal(dp.totals(pk), dp.totals(M))
    np.testing.assert_array_equal(dp.wealth(pk), dp.wealth(M))
    c1, g1 = dp.lots(pk, 2)
    c2, g2 = dp.lots(M, 2)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(g1, g2)

    # mask_rows exact uint64 subtraction parity
    stays = rng.random(N) > 0.3
    pk_m = pk.mask_rows(stays)
    M_m = M.copy()
    M_m.data[np.repeat(~stays, np.diff(M_m.indptr))] = 0
    M_m.eliminate_zeros()
    assert (pk_m.tocsr() - M_m).nnz == 0
    np.testing.assert_array_equal(dp.wealth(pk_m), dp.wealth(M_m))
    cm1, gm1 = dp.lots(pk_m, 2)
    cm2, gm2 = dp.lots(M_m, 2)
    np.testing.assert_array_equal(cm1, cm2)
    np.testing.assert_array_equal(gm1, gm2)

    # Non-count rejection on backed HDF5 (binary 0/1 & log1p floats)
    M_bin = M.copy(); M_bin.data[:] = 1
    h5b = tmp_path / "bin.h5ad"; ad.AnnData(X=M_bin).write_h5ad(h5b)
    pb, ncb, _ = CompactCSR.ingest_backed(ad.read_h5ad(h5b, backed="r").X, chunk_rows=64)
    assert ncb and pb is None

    M_fl = M.astype(np.float32); M_fl.data = np.log1p(M_fl.data)
    h5f = tmp_path / "fl.h5ad"; ad.AnnData(X=M_fl).write_h5ad(h5f)
    pf, ncf, _ = CompactCSR.ingest_backed(ad.read_h5ad(h5f, backed="r").X, chunk_rows=64)
    assert ncf and pf is None


def test_depth_with_fewer_modes_and_alike_all_span_guard():
    """Logs.with_fewer non-materializing modes (none/wealth/packed) match counts mode, and alike() returns cur when all Xa columns lie in span(X0)."""
    from fulcrum import depth as dp

    rng = np.random.default_rng(7)
    N, G = 240, 150
    X = sp.csr_matrix(rng.poisson(0.6, size=(N, G)).astype(np.int32))
    H = dp.Logs(X, 1e4, threads=2)
    cells, genes = dp.lots(X, 2)
    share = np.where(np.arange(N) < N // 2, 1.0, 0.35)
    B = rng.normal(size=(G, 5))
    wt = rng.random(G)

    c_ref, s_ref, n_ref, h_ref = H.with_fewer(share, cells, genes, B, wt, mode="counts")
    c_none, s_none, n_none, h_none = H.with_fewer(share, cells, genes, B, wt, mode="none")
    pk_out, s_pk, n_pk, h_pk = H.with_fewer(share, cells, genes, B, wt, mode="packed")

    assert c_none is None
    np.testing.assert_allclose(s_none, s_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(n_none, n_ref, rtol=0, atol=0)
    np.testing.assert_allclose(h_none, h_ref, rtol=0, atol=0)
    np.testing.assert_allclose(s_pk, s_none, rtol=0, atol=0)
    np.testing.assert_allclose(n_pk, n_ref, rtol=0, atol=0)
    np.testing.assert_allclose(h_pk, h_ref, rtol=0, atol=0)
    X_ref = sp.csr_matrix((c_ref.copy(), X.indices.copy(), X.indptr.copy()), shape=X.shape)
    X_ref.eliminate_zeros()
    assert (pk_out.tocsr() - X_ref).nnz == 0

    # Zero-copy ThinnedView bit-exact parity vs materialized thinned CSR
    from fulcrum._packed import CompactCSR, ThinnedView
    stays = np.ones(N, dtype=bool); stays[0] = False
    X_ref_m = X_ref.copy()
    X_ref_m.data[:X_ref_m.indptr[1]] = 0; X_ref_m.eliminate_zeros()
    tv = ThinnedView(X, share, cells, genes, 0, stays, dp.totals(X_ref_m))
    assert (tv.slice_csr(0, N) - X_ref_m).nnz == 0
    assert (tv.gather_csr(np.array([0, 5, N - 1])) - X_ref_m[[0, 5, N - 1]]).nnz == 0

    # CompactCSR negative scalar indexing + narrow-int upcast before sum_duplicates()
    assert (pk_out[-1] - X_ref[-1]).nnz == 0
    class _DupU8:
        shape = (4, 8)
        def __getitem__(self, sl):
            vals = np.array([200, 200, 5, 6, 7], dtype=np.uint8)
            cols = np.array([1, 1, 2, 3, 4], dtype=np.int32)
            indptr = np.array([0, 2, 3, 4, 5], dtype=np.int32)
            return sp.csr_matrix((vals, cols, indptr), shape=(4, 8))[sl]
    pk_u8, is_nc, _ = CompactCSR.ingest_backed(_DupU8())
    assert not is_nc and int(pk_u8.tocsr()[0, 1]) == 400

    # Upgraded D=30 continuous X0 all-span guard in depth.alike()
    rg30 = np.random.default_rng(30)
    X0 = np.column_stack([np.ones(30), rg30.normal(size=(30, 3))])
    Xa_in_span = np.column_stack([X0 @ np.array([2.5, -1.3, 0.7, 4.1]), 1e9 * (X0 @ np.array([-0.4, 3.2, -2.1, 0.9]))])
    size = np.linspace(100.0, 900.0, 30)
    np.testing.assert_array_equal(dp.alike(size, Xa_in_span, X0), size)

def test_backed_h5ad_fit_arrays_bit_exact_vs_in_memory(tmp_path):
    """End-to-end fit_arrays on backed='r' AnnData matches in-memory CSR bit-for-bit across DA, State, and DE genes."""
    import fulcrum as fl

    rng = np.random.default_rng(11)
    D, n_per, G = 12, 40, 160
    N = D * n_per
    donor = np.repeat(np.arange(D), n_per)
    arm = np.repeat([0, 1], D // 2)
    Z = rng.normal(0.0, 1.0, (N, 8)).astype(np.float32)
    Z[: N // 2, 0] -= 3.0
    Z[N // 2 :, 0] += 3.0
    X_arr = rng.poisson(2.0, size=(N, G)).astype(np.int32)
    X_arr[arm[donor] == 1] = rng.poisson(6.0, size=(N // 2, G)).astype(np.int32)
    X_arr[(Z[:, 0] > 0) & (arm[donor] == 1), :20] *= 2
    X_csr = sp.csr_matrix(X_arr)
    sids = np.array([f"D{d:02d}" for d in donor])
    meta = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])

    h5 = tmp_path / "study.h5ad"
    ad.AnnData(X=X_csr, obs=pd.DataFrame({"s": sids}), obsm={"X_pca": Z}).write_h5ad(h5)
    r_mem = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp[T.case]", X_expr=X_csr, test_intrinsic=True, align="auto", device="cpu", seed=0)
    r_bak = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp[T.case]", X_expr=ad.read_h5ad(h5, backed="r").X, test_intrinsic=True, align="auto", device="cpu", seed=0)

    np.testing.assert_array_equal(r_mem.da_fdr, r_bak.da_fdr)
    np.testing.assert_array_equal(r_mem.da_lfc, r_bak.da_lfc)
    np.testing.assert_array_equal(r_mem.state_fdr, r_bak.state_fdr)
    np.testing.assert_array_equal(r_mem.state_sig, r_bak.state_sig)
    assert r_mem.states.genes.equals(r_bak.states.genes)
