"""Mutant-proof verification suite for Fulcrum v0.17.0 (5-stage selective rebuild onto v0.16.0 CompactCSR).

Every test exercises a concrete v0.17.0 mathematical or systems upgrade and is mechanically verified
to FAIL on live v0.16.0 (b14f9496) and PASS on v0.17.0.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp

import fulcrum as fl
from fulcrum import depth as dp
from fulcrum import expression as ex
from fulcrum.gauge import compute_heat_trace_weights


def test_v0170_two_walker_collision_gauge_default():
    """compute_heat_trace_weights defaults to walkers=2 (Simpson two-walker collision probability), suppressing sub-leaf vote inflation."""
    M = 12
    G = np.zeros((M, M), dtype=np.float64)
    G[:10, :10] = 0.08
    np.fill_diagonal(G[:10, :10], 0.10)
    G[10, 10] = 0.10
    G[11, 11] = 0.10
    masses = np.diag(G) / np.diag(G).sum()
    w2, ev, vec, tau = compute_heat_trace_weights(G, masses, n_eff_donor=500.0)
    w1, _, _, _ = compute_heat_trace_weights(G, masses, n_eff_donor=500.0, walkers=1)
    assert float(w2[:10].sum()) < float(w1[:10].sum()) - 0.05
    ref2 = ((vec * vec) @ np.exp(-2.0 * tau * ev)) * (1.0 - np.exp(-500.0 * masses))
    np.testing.assert_allclose(w2, ref2 / ref2.sum(), rtol=1e-12, atol=1e-12)


def test_v0170_hierarchy_and_expression_spill_cure():
    """Hierarchy returns 3-tuple (e, u, as_first), expression.of_others excludes self-row outliers."""
    from fulcrum.hierarchy import lone_share, overlap_tree, resolution_posterior, stopping_prior

    G = np.eye(4) * 0.25 + 0.02
    merges = overlap_tree(G, np.eye(4), np.ones(4))
    parent, stop = stopping_prior(merges)
    lbf = np.zeros((5, 6))
    lbf[0, 0] = 12.0
    out = resolution_posterior(merges, parent, stop, np.ones((5, 3)), lbf, np.ones_like(lbf), lone_share(4))
    assert len(out) == 3

    exc = np.zeros((4, 10))
    exc[0] = 100.0
    exc[1:] = 1.0
    cnt, med = ex.of_others(exc)
    assert int(cnt[0, 0]) == 30 and abs(float(med[0, 0]) - 1.0) < 1e-12


def test_v0170_second_order_shanks_noise_and_van_der_corput_turned():
    """depth.rises / in_common implement 2nd-order Last-Penrose-Shanks covariance and turned() shifts by van der Corput fractions."""
    z = np.array([0, 123456789], dtype=np.uint64)
    t0, t1, t2 = dp.turned(z, 0), dp.turned(z, 1), dp.turned(z, 2)
    assert np.array_equal(t0, z)
    assert int(t1[0] - z[0]) == (1 << 63)
    assert int(t2[0] - z[0]) == (1 << 62)

    x = np.array([10.0, 20.0])
    c = np.array([0, 1], dtype=np.int64)
    a1, a2 = dp.rises(x, c, np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    f1 = x * a1 * a1
    f2 = x * (x - 1.0) / 2.0 * a2 * a2
    shanks = dp.in_common(f1, f2)
    assert np.all(f2 > 0) and np.all(shanks < f1)


def test_v0170_abundance_contrast_weighted_completion_and_ridge_side_scatter():
    """Abundance uses exact contrast-weighted variance completion (E[v]==1) and strictly positive Ridge-deconvolved side_scatter (safe at s2=0)."""
    from fulcrum.abundance import side_scatter

    rng = np.random.default_rng(7)
    D, M = 16, 6
    z = rng.normal(size=(M, D))
    W = np.ones((M, D))
    s2 = np.zeros(M)
    X0 = np.ones((D, 1))
    x = np.r_[-np.ones(8), np.ones(8)][:, None]
    side = side_scatter(z, W, s2, X0, x, np.ones(M) / M, 4.0)
    assert np.all(np.isfinite(side)) and np.all(side > 0.0)
    np.testing.assert_allclose(side.mean(), 1.0, rtol=1e-12)

    share = np.r_[np.full(3, 10.0 / 33.0), np.full(30, 1.0 / 330.0)]
    hold = np.r_[np.full(3, 1.0 / 3.0), np.full(30, 1.0 / 30.0)]
    part = share * (1.0 + hold) + share * (share * hold * hold).sum() / max((share * (1.0 - hold)).sum(), 1e-12)
    np.testing.assert_allclose((part * (1.0 - hold)).sum(), 1.0, rtol=1e-14)
    assert float((part[:3] * (1.0 - hold[:3])).sum()) > 0.89


def test_v0170_singleton_arm_abstains_while_3v3_calls():
    """1v15 singleton arm abstains with 0 false calls (even under 3x wide scatter), while 3v3 with strong effect calls cleanly with warning."""
    rng = np.random.default_rng(17)
    cents = np.eye(6, dtype=np.float32) * 5.0
    Zl, dl = [], []
    for d in range(16):
        logits = rng.normal(0.0, 0.9 if d == 0 else 0.3, 6)
        p = np.exp(logits - logits.max()); p /= p.sum()
        Zl.append((cents[rng.choice(6, 200, p=p)] + rng.normal(0, 0.6, (200, 6))).astype(np.float32))
        dl.append(np.full(200, f"D{d:02d}"))
    meta15 = pd.DataFrame({"arm": pd.Categorical(["case"] + ["ctrl"] * 15, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(16)])
    with warnings.catch_warnings(record=True) as w15:
        warnings.simplefilter("always")
        r15 = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta15, design="~ arm", contrast="arm[T.case]", align="none", device="cpu", seed=0)
    assert not r15.da_sig.any() and r15.n_draws_used == 0 and r15.design_underpowered_for_alpha
    assert any("singleton arm" in str(x.message).lower() or "p_min_attainable" in str(x.message) for x in w15)

    Zl3, dl3 = [], []
    for d in range(6):
        p = np.ones(6); p[0] *= 5.0 if d >= 3 else 1.0; p /= p.sum()
        Zl3.append((cents[rng.choice(6, 300, p=p)] + rng.normal(0, 0.5, (300, 6))).astype(np.float32))
        dl3.append(np.full(300, f"D{d:02d}"))
    meta3 = pd.DataFrame({"arm": pd.Categorical(["ctrl"] * 3 + ["case"] * 3, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(6)])
    with warnings.catch_warnings(record=True) as w3:
        warnings.simplefilter("always")
        r3 = fl.fit_arrays(np.vstack(Zl3), np.concatenate(dl3), meta3, design="~ arm", contrast="arm[T.case]", align="none", device="cpu", seed=0)
    assert r3.design_underpowered_for_alpha and r3.da_sig.any() and r3.n_draws_used >= 256
    assert any("p_min_attainable" in str(x.message) for x in w3)


def test_v0170_degenerate_eigenspace_rotation_exact_invariance():
    """_by_content canonical frame gives exact 0-flip invariance under O(K) rotations of repeated-eigenspace embeddings."""
    rng = np.random.default_rng(42)
    D, per = 12, 120
    Z = rng.normal(0.0, 1.0, (D * per, 6)).astype(np.float64)
    Z[: D * per // 2, :2] += 3.0
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    sids = np.repeat([f"D{i:02d}" for i in range(D)], per)
    meta = pd.DataFrame({"arm": pd.Categorical(["a"] * 6 + ["b"] * 6, categories=["a", "b"])}, index=[f"D{i:02d}" for i in range(D)])
    r1 = fl.fit_arrays(Z, sids, meta, design="~ arm", contrast="arm[T.b]", align="none", device="cpu", seed=0)
    r2 = fl.fit_arrays(Z @ Q, sids, meta, design="~ arm", contrast="arm[T.b]", align="none", device="cpu", seed=0)
    assert np.array_equal(r1.da_sig, r2.da_sig)
    np.testing.assert_allclose(r1.da_lfc, r2.da_lfc, atol=1e-9, rtol=1e-9)


def test_v0170_thinned_view_zero_copy_bit_exact():
    """Zero-copy on-the-fly ThinnedView matches materialized thinned CSR identically across slice_csr, gather_csr, and lots()."""
    from fulcrum._packed import CompactCSR, ThinnedView

    rng = np.random.default_rng(99)
    N, G = 160, 120
    X = sp.csr_matrix(rng.poisson(1.2, size=(N, G)).astype(np.int32))
    H = dp.Logs(X, 1e4, threads=2)
    cells, genes = dp.lots(X, 2)
    share = np.where(np.arange(N) < N // 2, 1.0, 0.33)
    c_raw, _, _, held = H.with_fewer(share, cells, genes, mode="counts")
    stays = np.ones(N, dtype=bool); stays[[3, 17, 159]] = False
    X_mat = sp.csr_matrix((c_raw.copy(), X.indices.copy(), X.indptr.copy()), shape=X.shape)
    for r_i in (3, 17, 159):
        X_mat.data[X_mat.indptr[r_i] : X_mat.indptr[r_i + 1]] = 0
    X_mat.eliminate_zeros()

    pk_base, _, _, _ = H.with_fewer(np.ones(N, dtype=np.float64), cells, genes, mode="packed")
    tv = ThinnedView(pk_base, share, cells, genes, 0, stays, np.where(stays, held[0], 0.0))
    assert (tv.slice_csr(0, N) - X_mat).nnz == 0
    c_m, g_m = dp.lots(X_mat, 2)
    c_v, g_v = dp.lots(tv, 2)
    assert np.array_equal(c_m, c_v) and np.array_equal(g_m, g_v)


def test_v0170_majority_gt50_two_walker_resolution():
    """With walkers=2 and 32-tree Forest, a >50% majority expansion (55%->80% of cells in 1 elongated manifold vs 4 compact unchanged types) keeps the unchanged reference anchored."""
    rng = np.random.default_rng(314)
    D, K = 16, 8
    cents = np.zeros((4, K), dtype=np.float32)
    for c in range(4):
        cents[c, c] = 8.0
    Zl, dl, is_exp = [], [], []
    for d in range(D):
        n_tot = 400
        n_exp = int(round(n_tot * (0.48 if d < 8 else 0.78)))
        n_u = (n_tot - n_exp) // 4
        for c in range(4):
            Zl.append(cents[c] + rng.normal(0, 0.5, (n_u, K)).astype(np.float32))
            dl.append(np.full(n_u, f"D{d:02d}"))
            is_exp.append(np.zeros(n_u, dtype=bool))
        rem = n_tot - 4 * n_u
        t = rng.uniform(-7.0, 7.0, rem).astype(np.float32)
        z_e = rng.normal(0, 0.5, (rem, K)).astype(np.float32)
        z_e[:, 4] = t; z_e[:, 5] = 8.0
        Zl.append(z_e); dl.append(np.full(rem, f"D{d:02d}")); is_exp.append(np.ones(rem, dtype=bool))
    Z, sids, exp_m = np.vstack(Zl), np.concatenate(dl), np.concatenate(is_exp)
    meta = pd.DataFrame({"arm": pd.Categorical(["ctrl"] * 8 + ["case"] * 8, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    r = fl.fit_arrays(Z, sids, meta, design="~ arm", contrast="arm[T.case]", align="none", device="cpu", seed=0)
    assert float(r.da_lfc[exp_m].mean()) > 1.0
    assert abs(float(r.da_lfc[~exp_m].mean())) < 0.45
    assert float(r.da_sig[exp_m].mean()) > 0.85 and float(r.da_sig[~exp_m].mean()) < 0.05
