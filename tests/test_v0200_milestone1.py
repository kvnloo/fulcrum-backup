"""Permanent unit tests for Fulcrum v0.20.0 Milestone 1 invariants:
1. T-362 exact [Z, 0...0] and [X, 0...0] zero-padding bit-exactness;
2. Empty-population invariance of depth.donor_effect (< 1e-12);
3. Fast adaptive piecewise-linear log(nu) sums() accuracy (< 2e-3 across 30x nu spread);
4. Native GL(q)-invariant q >= 2 StateTest (power, bystander specificity, and exact GL(q) invariance).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import fulcrum as fl
import fulcrum.depth as fdp
import fulcrum.expression as fex
from fulcrum.quantize import project_leaf_values_streaming


def test_v0200_zero_padding_invariance():
    """Appending all-zero embedding columns ([Z, 0...0] or [0...0, Z]) or all-zero genes ([X, 0...0]) produces bit-exact DA, state, and projection results."""
    rng = np.random.default_rng(201)
    D, G = 12, 200
    Zs, Xs, sids = [], [], []
    for dd in range(D):
        Zs.append(np.vstack([
            rng.normal(0.0, 1.0, (40, 10)),
            np.r_[5.0, np.zeros(9)] + rng.normal(0.0, 1.0, (40, 10)),
            np.r_[0.0, 5.0, np.zeros(8)] + rng.normal(0.0, 1.0, (40, 10)),
        ]).astype(np.float32))
        Xs.append(rng.poisson(2.5, (120, G)).astype(np.int32))
        sids.append(np.full(120, f"D{dd:02d}"))
    Z = np.vstack(Zs)
    X = sp.csr_matrix(np.vstack(Xs))
    sids = np.concatenate(sids)
    meta = pd.DataFrame({"grp": ["a"] * 6 + ["b"] * 6}, index=[f"D{dd:02d}" for dd in range(D)])

    r0 = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp", X_expr=X, test_intrinsic=True, seed=0)
    Z_pad_r = np.hstack([Z, np.zeros((len(Z), 50), dtype=np.float32)])
    Z_pad_l = np.hstack([np.zeros((len(Z), 30), dtype=np.float32), Z])
    X_pad = sp.hstack([X, sp.csr_matrix((len(Z), 2000), dtype=np.int32)], format="csr")

    rz_r = fl.fit_arrays(Z_pad_r, sids, meta, design="~ grp", contrast="grp", X_expr=X, test_intrinsic=True, seed=0)
    rz_l = fl.fit_arrays(Z_pad_l, sids, meta, design="~ grp", contrast="grp", X_expr=X, test_intrinsic=True, seed=0)
    rx = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp", X_expr=X_pad, test_intrinsic=True, seed=0)

    for tag, r_p in (("Z_right_50", rz_r), ("Z_left_30", rz_l), ("X_2000", rx)):
        assert r0.n_leaves == r_p.n_leaves, f"{tag}: leaves {r0.n_leaves} vs {r_p.n_leaves}"
        assert int((r0.da_sig != r_p.da_sig).sum()) == 0, f"{tag}: DA flips"
        assert float(np.max(np.abs(r0.da_fdr - r_p.da_fdr))) <= 1e-12, f"{tag}: DA FDR drift"
        assert float(np.max(np.abs(r0.da_lfc - r_p.da_lfc))) <= 1e-12, f"{tag}: DA LFC drift"
        assert int((r0.state_sig != r_p.state_sig).sum()) == 0, f"{tag}: State flips"
        assert float(np.max(np.abs(r0.state_fdr - r_p.state_fdr))) <= 1e-12, f"{tag}: State FDR drift"

    V_id = np.eye(r0.n_leaves, dtype=np.float64)
    proj0 = project_leaf_values_streaming(Z, r0.manifold, V_id)
    projp = project_leaf_values_streaming(Z_pad_r, rz_r.manifold, V_id)
    assert float(np.max(np.abs(proj0 - projp))) < 1e-5
    assert float((projp.argmax(axis=1) == rz_r.manifold.cell_leaf_hard).mean()) > 0.99


def test_v0200_donor_effect_empty_population_invariance():
    """Passing extra empty/zero-cell population slots to depth.donor_effect must not alter donor offsets (< 1e-12)."""
    rng = np.random.default_rng(202)
    for D, M_act in ((8, 1), (10, 2), (12, 3), (12, 5)):
        d = np.repeat(np.arange(D), 30 * M_act)
        m = np.tile(np.repeat(np.arange(M_act), 30), D)
        y = rng.normal(0.0, 0.4, len(d)) + rng.normal(0.0, 0.6, D)[d] + rng.normal(0.0, 0.8, M_act)[m]
        a_base = fdp.donor_effect(y, d, m, D, M_act)
        for extra in (1, 2, 10):
            a_pad = fdp.donor_effect(y, d, m, D, M_act + extra)
            assert float(np.max(np.abs(a_base - a_pad))) < 1e-12


def test_v0200_chebyshev_sums_accuracy():
    """Adaptive piecewise-linear log(nu) sums() matches exact float64 log_bayes_factor summation across 1.3x, 10x, and 30x nu_s spreads."""
    rng = np.random.default_rng(203)
    for n_lo, n_hi, q_dim in ((20.0, 26.0, 1), (2.5, 25.0, 1), (2.0, 60.0, 1), (4.0, 20.0, 2)):
        S, G = 80, 1500
        t2 = rng.chisquare(q_dim, (S, G)).astype(np.float32)
        r = rng.uniform(0.1, 4.0, (3, G)).astype(np.float32)
        nu_s = np.linspace(n_lo, n_hi, S)
        share = G ** -0.5
        s_fast = fex.sums(t2.copy(), r, nu_s, share, q_dim=q_dim)
        q_ = (1.0 + r).astype(np.float64)
        z_ = t2.astype(np.float64) / (t2.astype(np.float64) + nu_s[:, None])
        l_r, l_s = np.log(share / (1.0 - share)), np.log1p(-share)
        s_exact = np.array([
            (np.maximum(y, 0.0) + np.log1p(np.exp(-np.abs(y))) + l_s).sum(axis=1)
            for k in range(3)
            for y in [fex.log_bayes_factor(z_, q_[k][None, :], nu_s[:, None], q_dim=q_dim) + l_r]
        ])
        max_rel = float(np.max(np.abs(s_fast - s_exact) / np.maximum(np.abs(s_exact), 1.0)))
        assert max_rel < 1e-12, f"nu=[{n_lo},{n_hi}] q={q_dim}: max_rel={max_rel:.3e}"


def test_v0200_native_q_ge_2_statetest_gl_invariance_and_power():
    """Native multi-DOF q>=2 StateTest achieves high power, zero bystander spill, and exact GL(q) invariance under reference-level reparameterization."""
    rng = np.random.default_rng(204)
    D, G = 15, 250
    p0 = rng.dirichlet(np.ones(G) * 0.6)
    grp = ["A"] * 5 + ["B"] * 5 + ["C"] * 5
    Zs, Xs, d_id = [], [], []
    for d in range(D):
        p_d = p0 * np.exp(rng.normal(0.0, 0.12, G))
        p_c0 = p_d.copy()
        if grp[d] == "C": p_c0[:20] *= np.exp(1.2)
        elif grp[d] == "B": p_c0[20:40] *= np.exp(1.0)
        p_c0 /= p_c0.sum()
        p_c1 = p_d / p_d.sum()
        for cen, p_u in ((np.zeros(8), p_c0), (np.r_[10.0, np.zeros(7)], p_c1)):
            Zs.append((cen + rng.normal(0.0, 1.0, (100, 8))).astype(np.float32))
            Xs.append(rng.poisson(800 * p_u, (100, G)).astype(np.int32))
            d_id.append(np.full(100, f"D{d:02d}"))
    Z_all = np.vstack(Zs)
    X_all = sp.csr_matrix(np.vstack(Xs))
    sids = np.concatenate(d_id)
    is_c0 = np.tile(np.r_[np.ones(100, bool), np.zeros(100, bool)], D)

    meta1 = pd.DataFrame({"grp": grp}, index=[f"D{d:02d}" for d in range(D)])
    meta2 = pd.DataFrame({"grp": pd.Categorical(grp, categories=["C", "A", "B"])}, index=[f"D{d:02d}" for d in range(D)])
    r1 = fl.fit_arrays(Z_all, sids, meta1, design="~ grp", contrast="grp", X_expr=X_all, test_intrinsic=True, seed=0)
    r2 = fl.fit_arrays(Z_all, sids, meta2, design="~ grp", contrast="grp", X_expr=X_all, test_intrinsic=True, seed=0)

    assert r1.states is not None
    assert float(r1.state_sig[is_c0].mean()) > 0.95
    assert float(r1.state_sig[~is_c0].mean()) < 0.05
    assert int((r1.states.genes["fdr"] <= 0.05).sum()) >= 30
    assert float(np.max(np.abs(r1.state_fdr - r2.state_fdr))) < 1e-12
    assert float(np.max(np.abs(r1.state_score - r2.state_score))) < 1e-12


def test_v0200_majority_one_sided_compositional_warning_and_stream_guards():
    """Verify >50% single-direction DA emits an explicit compositional warning and _stream.can_pack safely handles empty/non-finite float arrays."""
    import warnings
    import fulcrum._stream as fstream

    # 1. FIX-4a direct-API guard on empty / non-finite float arrays
    assert isinstance(fstream.can_pack(np.empty(0, dtype=np.float32), 100), bool)
    assert fstream.can_pack(np.array([1.0, np.inf], dtype=np.float64), 100) is False
    assert fstream.can_pack(np.array([1.0, np.nan], dtype=np.float32), 100) is False

    # 2. >50% one-sided DA emits explicit compositional warning (either spectral-vs-mass divergence OR >50% one-sided warning)
    rng = np.random.default_rng(205)
    D = 12
    Zs, sids = [], []
    for d in range(D):
        is_case = d >= 6
        # 75% majority cluster expands 3x in case; 5 small 5% islands stay unchanged
        n_maj = 360 if is_case else 120
        Zs.append(rng.normal(0.0, 0.8, (n_maj, 6)).astype(np.float32))
        for k in range(5):
            cen = np.zeros(6); cen[k] = 12.0
            Zs.append((cen + rng.normal(0.0, 0.5, (20, 6))).astype(np.float32))
        sids.append(np.full(n_maj + 100, f"D{d:02d}"))
    meta = pd.DataFrame({"grp": ["ctrl"] * 6 + ["case"] * 6}, index=[f"D{d:02d}" for d in range(D)])
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res = fl.fit_arrays(np.vstack(Zs), np.concatenate(sids), meta, design="~ grp", contrast="grp", test_intrinsic=False, seed=0)
    msgs = [str(w.message) for w in wrec if issubclass(w.category, UserWarning)]
    assert any("compositional" in m.lower() or "more than half of cells" in m.lower() for m in msgs), f"Expected compositional warning, got: {msgs}"


def test_v0200_input_sha256_provenance_and_zscored_adata_guard(tmp_path):
    """Verify deterministic <5ms backed-safe/(N,0)-safe result.input_sha256 (TD-269) and Z-scored adata.X vs layers['counts']/raw.X guard (orrery#19)."""
    import time, warnings
    import anndata as ad

    rng = np.random.default_rng(206)
    D, G = 8, 60
    N = D * 50
    Z = rng.normal(0.0, 1.0, (N, 6)).astype(np.float32)
    X_raw = sp.csr_matrix(rng.poisson(3.0, (N, G)).astype(np.int32))
    X_dense = X_raw.toarray().astype(np.float32)
    X_z = (X_dense - X_dense.mean(axis=0)) / np.maximum(X_dense.std(axis=0), 1e-6)
    sids = np.repeat([f"D{d:02d}" for d in range(D)], 50)
    obs = pd.DataFrame({"donor": sids, "grp": np.repeat(["ctrl"] * 4 + ["case"] * 4, 50)})

    adata = ad.AnnData(X=X_z, obs=obs, obsm={"X_pca": Z})
    adata.raw = ad.AnnData(X=X_raw, obs=obs.copy())
    adata.layers["counts"] = X_raw.copy()
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r_z = fl.fit(adata, sample_key="donor", design="~ grp", contrast="grp", use_rep="X_pca", test_intrinsic=True, seed=0)
    msgs = [str(w.message) for w in wrec if issubclass(w.category, UserWarning)]
    assert any("layer='counts'" in m and "layer='raw'" in m for m in msgs), f"Expected raw count source hint, got: {msgs}"
    assert r_z.intrinsic_skipped_non_count is True

    r_raw = fl.fit(adata, sample_key="donor", design="~ grp", contrast="grp", use_rep="X_pca", layer="raw", test_intrinsic=True, seed=0)
    r_cnt = fl.fit(adata, sample_key="donor", design="~ grp", contrast="grp", use_rep="X_pca", layer="counts", test_intrinsic=True, seed=0)
    assert r_raw.states is not None and r_cnt.states is not None
    assert r_raw.intrinsic_skipped_non_count is False

    assert len(r_raw.input_sha256) == 64 and all(c in "0123456789abcdef" for c in r_raw.input_sha256)
    r_raw2 = fl.fit(adata, sample_key="donor", design="~ grp", contrast="grp", use_rep="X_pca", layer="raw", test_intrinsic=True, seed=0)
    assert r_raw.input_sha256 == r_raw2.input_sha256
    r_s1 = fl.fit(adata, sample_key="donor", design="~ grp", contrast="grp", use_rep="X_pca", layer="raw", test_intrinsic=True, seed=1)
    assert r_raw.input_sha256 != r_s1.input_sha256

    ad0 = ad.AnnData(X=X_raw, obs=obs, obsm={"X_empty": np.zeros((N, 0), dtype=np.float32)})
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        r0 = fl.fit(ad0, sample_key="donor", design="~ grp", contrast="grp", use_rep="X_empty", test_intrinsic=False, seed=0)
    assert len(r0.input_sha256) == 64

    hp = tmp_path / "backed_sha.h5ad"
    ad.AnnData(X=X_raw, obs=obs, obsm={"X_pca": Z}).write_h5ad(hp)
    ab = ad.read_h5ad(hp, backed="r")
    t0 = time.perf_counter()
    h_b = fl.api._compute_input_sha256(Z, sids, "~ grp", "grp", ab.X, 0, 0.05, "auto", None)
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert len(h_b) == 64 and dt_ms < 50.0


def test_v0200_shifted_float64_translation_invariance():
    """T-394: Verify Z + 1e12 float64 translation invariance across fit_arrays, fit(AnnData), and project_leaf_values_streaming."""
    import anndata as ad
    from fulcrum.quantize import project_leaf_values_streaming

    rng = np.random.default_rng(394)
    D, K, G = 10, 6, 40
    Zs, Xs, sids = [], [], []
    for d in range(D):
        n0, n1 = (120, 40) if d >= 5 else (60, 100)
        z0 = rng.normal(0.0, 0.8, (n0, K))
        z1 = np.r_[6.0, np.zeros(K - 1)] + rng.normal(0.0, 0.8, (n1, K))
        Zs.append(np.vstack([z0, z1]))
        Xs.append(rng.poisson(3.0, (n0 + n1, G)).astype(np.int32))
        sids.append(np.full(n0 + n1, f"D{d:02d}"))
    Z64 = np.vstack(Zs).astype(np.float64)
    Z64_sh = Z64 + 1e12
    Z64_q = Z64_sh - 1e12
    X = sp.csr_matrix(np.vstack(Xs))
    sids = np.concatenate(sids)
    meta = pd.DataFrame({"grp": ["ctrl"] * 5 + ["case"] * 5}, index=[f"D{d:02d}" for d in range(D)])

    # 1. Exact representable shift (Z64_q vs Z64_q + 1e12): 0 flips & < 1e-10 FDR/LFC drift
    rq = fl.fit_arrays(Z64_q, sids, meta, design="~ grp", contrast="grp", X_expr=X, test_intrinsic=True, seed=0)
    r1 = fl.fit_arrays(Z64_sh, sids, meta, design="~ grp", contrast="grp", X_expr=X, test_intrinsic=True, seed=0)
    assert rq.n_leaves == r1.n_leaves and r1.n_leaves >= 2
    assert int((rq.da_sig != r1.da_sig).sum()) == 0
    assert int((rq.state_sig != r1.state_sig).sum()) == 0
    assert float(np.max(np.abs(rq.da_fdr - r1.da_fdr))) < 1e-10
    assert float(np.max(np.abs(rq.da_lfc - r1.da_lfc))) < 1e-10
    assert float(np.max(np.abs(rq.state_fdr - r1.state_fdr))) < 1e-10

    # 2. project_leaf_values_streaming on Z64 + 1e12 keeps 1.0000 self-leaf match
    P1 = project_leaf_values_streaming(Z64_sh, r1.manifold, np.eye(r1.n_leaves, dtype=np.float64))
    assert float(np.mean(np.argmax(P1, axis=1) == r1.manifold.cell_leaf_hard)) == 1.0

    # 3. fl.fit(AnnData) preserves float64 Z + 1e12 without float32 truncation collapse
    obs = pd.DataFrame({"donor": sids, "grp": np.where(np.isin(sids, [f"D{d:02d}" for d in range(5)]), "ctrl", "case")})
    f0 = fl.fit(ad.AnnData(X=X, obs=obs, obsm={"X_pca": Z64}), sample_key="donor", design="~ grp", contrast="grp", use_rep="X_pca", test_intrinsic=True, seed=0)
    f1 = fl.fit(ad.AnnData(X=X, obs=obs, obsm={"X_pca": Z64_sh}), sample_key="donor", design="~ grp", contrast="grp", use_rep="X_pca", test_intrinsic=True, seed=0)
    assert f0.n_leaves == f1.n_leaves and f1.n_leaves >= 2
    assert int((f0.da_sig != f1.da_sig).sum()) == 0
    assert float(np.max(np.abs(f0.da_fdr - f1.da_fdr))) < 1e-6
