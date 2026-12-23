"""Regression tests for ultra-low-count donor collapse (openevidence/fulcrum#14)."""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score

import fulcrum as fl
from fulcrum.quantize import build_quantized_manifold


def _make_100_cluster(counts: list[int], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_cl, K = 100, 10
    centers = rng.normal(0.0, 1.0, (n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 15.0
    Zl, dl = [], []
    for d, nd in enumerate(counts):
        cl = rng.integers(0, n_cl, size=nd)
        Zl.append((centers[cl] + rng.normal(0.0, 0.5, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
    return np.vstack(Zl), np.concatenate(dl)


def _make_rare_with_tiny_donor(extra_tiny: int, seed: int = 300) -> tuple[ad.AnnData, np.ndarray]:
    rng = np.random.default_rng(seed)
    K, n_cl = 20, 10
    centers = rng.normal(0.0, 1.0, (n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 8.0
    rare_dir = rng.normal(0.0, 1.0, K)
    rare_dir /= np.linalg.norm(rare_dir)
    rare_center = centers[0] + 3.0 * rare_dir

    rare_frac = 0.0075
    abs_ctrl = np.full(n_cl + 1, 0.10, dtype=np.float64)
    abs_ctrl[0] = 0.10 - rare_frac
    abs_ctrl[n_cl] = rare_frac
    abs_case = abs_ctrl.copy()
    abs_case[n_cl] = 5.0 * rare_frac

    d_counts = [1500] * 16 + [extra_tiny]
    d_conds = ["ctrl"] * 8 + ["case"] * 9
    Zl, dl, cl, bl, is_rare = [], [], [], [], []
    for d, (nd, cond) in enumerate(zip(d_counts, d_conds)):
        p = (abs_case if cond == "case" else abs_ctrl) * np.exp(rng.normal(0.0, 0.18, n_cl + 1))
        p /= p.sum()
        ass = rng.choice(n_cl + 1, size=nd, p=p)
        emb = np.vstack([centers, rare_center[None, :]])[ass] + rng.normal(0.0, 1.0, (nd, K))
        Zl.append(emb.astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, cond))
        bl.append(np.full(nd, f"B{d % 2}"))
        is_rare.append(ass == n_cl)

    obs = pd.DataFrame({
        "donor": np.concatenate(dl),
        "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
        "batch": pd.Categorical(np.concatenate(bl)),
    })
    adata = ad.AnnData(X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs)
    adata.obsm["X_pca"] = np.vstack(Zl)
    return adata, np.concatenate(is_rare)


def _make_asym_arm(
    seed: int,
    n_small: int = 100,
    n_big: int = 2000,
    n_small_donors: int = 4,
    n_big_donors: int = 4,
    expand_ct0: float = 1.0,
) -> tuple[ad.AnnData, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_cl, K = 8, 10
    centers = rng.normal(0.0, 1.0, (n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 6.0
    abs_ctrl = np.full(n_cl, 1.0 / n_cl, dtype=np.float64)
    abs_case = abs_ctrl.copy()
    abs_case[0] *= expand_ct0
    counts = [n_small] * n_small_donors + [n_big] * n_big_donors
    conds = ["ctrl"] * n_small_donors + ["case"] * n_big_donors
    Zl, dl, cl, is_ct0 = [], [], [], []
    for d, (nd, cond) in enumerate(zip(counts, conds)):
        p = (abs_case if cond == "case" else abs_ctrl) * np.exp(rng.normal(0.0, 0.18, n_cl))
        p /= p.sum()
        ass = rng.choice(n_cl, size=nd, p=p)
        Zl.append((centers[ass] + rng.normal(0.0, 1.0, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, cond))
        is_ct0.append(ass == 0)
    obs = pd.DataFrame({
        "donor": np.concatenate(dl),
        "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
    })
    adata = ad.AnnData(X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs)
    adata.obsm["X_pca"] = np.vstack(Zl)
    return adata, np.concatenate(is_ct0)


def _make_intrinsic_cohort(seed: int, extra_tiny: int | None = None, asym: bool = False) -> tuple[ad.AnnData, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_cl, K, G = 4, 8, 200
    centers = rng.normal(0.0, 1.0, (n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 6.0
    if asym:
        counts = [100] * 4 + [2000] * 4
        conds = ["ctrl"] * 4 + ["case"] * 4
    else:
        counts = [400] * 8 + ([extra_tiny] if extra_tiny is not None else [])
        conds = ["ctrl"] * 4 + ["case"] * (4 + (1 if extra_tiny is not None else 0))
    de_genes = np.zeros(G, dtype=bool)
    de_genes[:20] = True
    base_lam = np.exp(rng.normal(0.5, 0.4, (n_cl, G)))
    Xl, Zl, dl, cl, bl = [], [], [], [], []
    for d, (nd, cond) in enumerate(zip(counts, conds)):
        ass = rng.integers(0, n_cl, size=nd)
        lam = base_lam[ass].copy()
        if cond == "case":
            lam[ass == 0, :20] *= 3.0
        lam *= np.exp(rng.normal(0.0, 0.1, G))[None, :]
        lib = rng.lognormal(0.0, 0.25, size=(nd, 1))
        Xl.append(rng.poisson(lam * lib).astype(np.float32))
        Zl.append((centers[ass] + rng.normal(0.0, 0.8, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, cond))
        bl.append(np.full(nd, f"B{d % 2}"))
    obs = pd.DataFrame({
        "donor": np.concatenate(dl),
        "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
        "batch": pd.Categorical(np.concatenate(bl)),
    })
    adata = ad.AnnData(
        X=sp.csr_matrix(np.vstack(Xl)),
        obs=obs,
        var=pd.DataFrame(index=[f"G{g:03d}" for g in range(G)]),
    )
    adata.obsm["X_pca"] = np.vstack(Zl)
    return adata, de_genes


def test_single_tiny_donor_does_not_collapse_100_clusters_or_downstream_prior():
    base = [5483, 3887, 4432, 4999, 7682, 3862, 2428, 27656]
    prev_w_out = 0.0
    for n_out in (0, 1, 8, 16, 64, 128):
        counts = base if n_out == 0 else base + [n_out]
        Z, dl = _make_100_cluster(counts, seed=0)
        qm = build_quantized_manifold(Z, dl, device="cpu")
        assert len(qm.leaf_masses) >= 100
        assert qm.n_eff_donor >= 3600.0
        assert qm.mass_cut >= 0.999
        assert float(np.max(qm.leaf_masses)) <= 0.03
        assert min(n.n_cells for n in qm.nodes if n.left == -1 and n.right == -1) >= 2
        assert np.isclose(qm.mass_cut, 1.0 - 1.0 / max(qm.n_eff_donor, 2.0), rtol=0.0, atol=1e-14)
        if n_out > 0:
            donor_mass = np.bincount(qm.donor_codes, weights=qm.cell_weights, minlength=len(counts))
            w_out = float(donor_mass[-1])
            assert w_out > prev_w_out
            prev_w_out = w_out


def test_bimodal_outlier_and_deepening_donor_monotonicity():
    # Bimodal 4:1, 10:1, and 100:1 cohorts with a single tiny outlier stay uncollapsed
    # (main drops to M=44/7/1 and n_eff_donor=66.7/8.9/8.7).
    for counts, min_leaves, min_neff in (
        ([500] * 4 + [2000] * 4 + [8], 100, 700.0),
        ([300] * 4 + [3000] * 4 + [1], 100, 500.0),
        ([100] * 4 + [10000] * 4 + [1], 85, 180.0),
    ):
        Z, dl = _make_100_cluster(counts, seed=0)
        qm = build_quantized_manifold(Z, dl, device="cpu")
        assert len(qm.leaf_masses) >= min_leaves
        assert qm.n_eff_donor >= min_neff
        assert float(np.max(qm.leaf_masses)) <= 0.03

    # Deepening three healthy donors tightens outlier damping instead of collapsing back.
    qm_base = build_quantized_manifold(*_make_100_cluster([1] + [1000] * 7, seed=0), device="cpu")
    qm_deep = build_quantized_manifold(*_make_100_cluster([1] + [1000] * 4 + [10000] * 3, seed=0), device="cpu")
    assert qm_base.n_eff_donor >= 990.0
    assert qm_deep.n_eff_donor > qm_base.n_eff_donor
    assert len(qm_deep.leaf_masses) >= 100
    assert float(np.max(qm_deep.leaf_masses)) <= 0.03


def test_rare_population_preserved_with_single_1cell_or_8cell_donor():
    # Test both align="none" and default align="auto" (covering wfr.py's m_d-weighted barycenter on clipped cohorts).
    for extra in (8, 1):
        for align in ("none", "auto"):
            adata, rm = _make_rare_with_tiny_donor(extra_tiny=extra, seed=300)
            res = fl.fit(
                adata, design="~ condition + batch", sample_key="donor", contrast="condition",
                align=align, alpha=0.05, seed=0, device="cpu", copy=True,
            )
            assert res.n_leaves >= 10
            assert res.did_align == (align == "auto")
            assert average_precision_score(rm, res.da_score) >= 0.80
            tp, fp = float(res.da_sig[rm].sum()), float(res.da_sig[~rm].sum())
            assert tp / max(float(rm.sum()), 1.0) >= 0.30
            assert fp / max(tp + fp, 1.0) <= 0.05


def test_balanced_scale_invariance_and_minority_arm_parity():
    # Balanced cohorts stay exact equal-donor / equal-cell with n_eff_donor == n.
    for D in (2, 4, 8):
        Z, dl = _make_100_cluster([50] * D, seed=0)
        qm = build_quantized_manifold(Z, dl, device="cpu")
        assert np.allclose(qm.cell_weights, np.full(len(dl), 1.0 / len(dl)), rtol=0.0, atol=0.0)
        assert np.isclose(qm.n_eff_donor, 50.0, rtol=1e-14, atol=0.0)

    # End-to-end scale invariance on both 2-arm unbalanced and single-outlier cohorts.
    for base_counts in ([10] * 4 + [200] * 4, [250] * 8 + [1]):
        Z1, dl1 = _make_100_cluster(base_counts, seed=1)
        Z10, dl10 = _make_100_cluster([c * 10 for c in base_counts], seed=1)
        qm1 = build_quantized_manifold(Z1, dl1, device="cpu")
        qm10 = build_quantized_manifold(Z10, dl10, device="cpu")
        D = len(base_counts)
        W1 = np.bincount(qm1.donor_codes, weights=qm1.cell_weights, minlength=D)
        W10 = np.bincount(qm10.donor_codes, weights=qm10.cell_weights, minlength=D)
        assert np.allclose(W1, W10, rtol=0.0, atol=1e-13)
        assert np.isclose(qm10.n_eff_donor / qm1.n_eff_donor, 10.0, rtol=1e-12, atol=0.0)
        assert np.isclose((1.0 - qm1.mass_cut) / (1.0 - qm10.mass_cut), 10.0, rtol=1e-12, atol=0.0)
        if base_counts[0] == 10:
            assert np.allclose(W10, np.full(D, 1.0 / float(D)), rtol=0.0, atol=1e-14)
        else:
            assert float(np.max(qm10.leaf_masses)) < 0.03

    # Exact tight gauge consistency (atol=1e-12) on well-separated 4-cluster unbalanced 2-arm cohort.
    rng_g = np.random.default_rng(7)
    cg = np.eye(4, dtype=np.float32) * 30.0
    Zg, dlg = [], []
    for d, nd in enumerate([100] * 4 + [1000] * 4):
        cl = rng_g.integers(0, 4, size=nd)
        Zg.append((cg[cl] + rng_g.normal(0.0, 0.3, (nd, 4))).astype(np.float32))
        dlg.append(np.full(nd, f"D{d:02d}"))
    qm_g = build_quantized_manifold(np.vstack(Zg), np.concatenate(dlg), device="cpu")
    P_dm_g = qm_g.C_leaf / qm_g.donor_counts.astype(np.float64)[:, None]
    assert np.allclose(np.mean(P_dm_g, axis=0), qm_g.leaf_masses, rtol=0.0, atol=1e-12)

    # Shallow minority arms (< 25% of donors) remain strictly unclipped (1 / (D * n_d)) and label-symmetric.
    from fulcrum.quantize import _donor_weights_and_neff
    for n_small, n_big in ((20, 2000), (100, 2000), (100, 10000)):
        dc = np.array([n_small] * 4 + [n_big] * 13, dtype=np.float64)
        w_pd, neff = _donor_weights_and_neff(dc)
        assert np.allclose(w_pd, 1.0 / (float(len(dc)) * dc), rtol=0.0, atol=0.0)
        assert np.isclose(neff, float(len(dc) / np.sum(1.0 / dc)), rtol=0.0, atol=0.0)

    a_min, _ = _make_asym_arm(7, n_small=100, n_big=2000, n_small_donors=4, n_big_donors=13, expand_ct0=2.5)
    a_min_rev = a_min.copy()
    swap = {"ctrl": "case", "case": "ctrl"}
    a_min_rev.obs["condition"] = pd.Categorical(a_min_rev.obs["condition"].astype(str).map(swap), categories=["ctrl", "case"])
    r_mf = fl.fit(a_min, design="~ condition", sample_key="donor", contrast="condition", align="auto", alpha=0.05, seed=0, device="cpu", copy=True)
    r_mr = fl.fit(a_min_rev, design="~ condition", sample_key="donor", contrast="condition", align="auto", alpha=0.05, seed=0, device="cpu", copy=True)
    assert r_mf.did_align is True
    assert int(r_mf.da_sig.sum()) > 0
    dc_min = r_mf.manifold.donor_counts.astype(np.float64)
    assert np.allclose(r_mf.manifold.cell_weights, 1.0 / (float(len(dc_min)) * dc_min[r_mf.manifold.donor_codes]), rtol=0.0, atol=0.0)
    assert np.array_equal(r_mf.da_sig, r_mr.da_sig)
    assert np.allclose(r_mf.da_lfc, -r_mr.da_lfc, rtol=1e-8, atol=1e-8)


def test_asymmetric_arm_symmetry_power_and_intrinsic_state_shift():
    a_fwd, m0_f = _make_asym_arm(2000, n_small=100, n_big=2000, expand_ct0=2.5)
    a_rev = a_fwd.copy()
    swap = {"ctrl": "case", "case": "ctrl"}
    a_rev.obs["condition"] = pd.Categorical(a_rev.obs["condition"].astype(str).map(swap), categories=["ctrl", "case"])
    r_fwd = fl.fit(a_fwd, design="~ condition", sample_key="donor", contrast="condition", align="none", alpha=0.05, seed=0, device="cpu", copy=True)
    r_rev = fl.fit(a_rev, design="~ condition", sample_key="donor", contrast="condition", align="none", alpha=0.05, seed=0, device="cpu", copy=True)
    assert int(r_fwd.da_sig.sum()) > 0
    assert np.array_equal(r_fwd.da_sig, r_rev.da_sig)
    assert np.allclose(r_fwd.da_fdr, r_rev.da_fdr, rtol=1e-8, atol=1e-8)
    assert np.allclose(r_fwd.da_lfc, -r_rev.da_lfc, rtol=1e-8, atol=1e-8)
    assert average_precision_score(m0_f, r_fwd.da_score) >= 0.85

    for extra, asym, design in ((8, False, "~ condition + batch"), (None, True, "~ condition")):
        a_i, de_g = _make_intrinsic_cohort(42, extra_tiny=extra, asym=asym)
        r_i = fl.fit(
            a_i, design=design, sample_key="donor", contrast="condition",
            align="none", test_intrinsic=True, alpha=0.05, seed=0, device="cpu", copy=True,
        )
        assert r_i.intrinsic is not None
        gs = r_i.intrinsic.gene_fdr <= 0.05
        assert int(gs[de_g].sum()) >= 15
        assert int(gs[~de_g].sum()) <= 2


def test_donor_weights_helper_exact_literals_bounds_and_precision():
    from fulcrum.quantize import _donor_weights_and_neff
    # Hand-computed literal for [1, 1000, 1000, 1000, 1000]:
    # D = 5, mean_{e != 0}(1 / n_e) = 1 / 1000 -> m = [0.005, 1, 1, 1, 1], sum(m) = 4.005.
    w_5, ne_5 = _donor_weights_and_neff(np.array([1, 1000, 1000, 1000, 1000], dtype=np.float64))
    assert np.allclose(w_5 * np.array([1.0, 1000.0, 1000.0, 1000.0, 1000.0]), np.array([0.005, 1.0, 1.0, 1.0, 1.0]) / 4.005, rtol=0.0, atol=1e-14)
    assert np.isclose(ne_5, (4.0 + 0.005**2) / (4.0 / 1000.0 + 0.005**2), rtol=1e-13, atol=0.0)

    # Degenerate D=0, D=1, and D=2 boundary (clips at D=2 iff n_max > 2 * n_min).
    w_empty, ne_empty = _donor_weights_and_neff(np.zeros(0, dtype=np.float64))
    assert len(w_empty) == 0 and ne_empty == 0.0
    w_one, ne_one = _donor_weights_and_neff(np.array([42], dtype=np.float64))
    assert np.allclose(w_one, np.array([1.0 / 42.0]), rtol=0.0, atol=0.0) and ne_one == 42.0
    for counts in ([100, 150], [100, 200]):
        dc = np.array(counts, dtype=np.float64)
        w_pd, neff = _donor_weights_and_neff(dc)
        assert np.allclose(w_pd, 1.0 / (2.0 * dc), rtol=0.0, atol=0.0)
        assert np.isclose(neff, float(2.0 / np.sum(1.0 / dc)), rtol=0.0, atol=0.0)
    w_2c, _ = _donor_weights_and_neff(np.array([100, 300], dtype=np.float64))
    assert np.allclose(w_2c * np.array([100.0, 300.0]), np.array([2.0 / 3.0, 1.0]) / (5.0 / 3.0), rtol=0.0, atol=1e-14)

    # Cancellation-free prefix/suffix leave-one-out sum stays exact at extreme dynamic range (1 vs 1e18 and 1e200).
    for hi in (1e18, 1e200):
        dc_ext = np.array([1.0, hi, hi], dtype=np.float64)
        w_ext, _ = _donor_weights_and_neff(dc_ext)
        m0_exp = 3.0 / hi
        assert np.isclose(float(w_ext[0]), m0_exp / (2.0 + m0_exp), rtol=1e-13, atol=0.0)

    # Non-uniform background deepening-donor monotonicity: increasing any other donor tightens clipping.
    from fulcrum.quantize import _donor_leverage_mult
    m_nu_lo = _donor_leverage_mult(np.array([1, 1000, 2000, 5000], dtype=np.float64))
    m_nu_hi = _donor_leverage_mult(np.array([1, 1000, 2000, 50000], dtype=np.float64))
    assert float(m_nu_hi[0]) < float(m_nu_lo[0]) < 1.0
    assert np.all(m_nu_lo[1:] == 1.0) and np.all(m_nu_hi[1:] == 1.0)

    # Capped, near-equal, 2-arm unbalanced, 3-vs-10 minority, small paired arm [100, 150]+13x10k, and Perez worst-case stay unclipped.
    for counts in (
        [5000] * 12 + [4000, 3000, 2500],
        [999] + [1000] * 4,
        [100] * 4 + [10000] * 4,
        [100] * 4 + [2000] * 4,
        [500] * 3 + [5000] * 10,
        [100, 150] + [10000] * 13,
        [456] + [13540] * 260,
        [8] * 5 + [5000],
    ):
        dc = np.array(counts, dtype=np.float64)
        w_pd, neff = _donor_weights_and_neff(dc)
        assert np.allclose(w_pd, 1.0 / (float(len(dc)) * dc), rtol=0.0, atol=0.0)
        assert np.isclose(neff, float(len(dc) / np.sum(1.0 / dc)), rtol=1e-14, atol=0.0)

    # Smooth transition across the exact clipping hinge (n_max == D * n_min at D = 2).
    w_lo, ne_lo = _donor_weights_and_neff(np.array([100, 199], dtype=np.float64))
    w_hi, ne_hi = _donor_weights_and_neff(np.array([100, 200], dtype=np.float64))
    w_cl, ne_cl = _donor_weights_and_neff(np.array([100, 201], dtype=np.float64))
    assert ne_lo < ne_hi < ne_cl
    assert np.allclose(w_lo * np.array([100.0, 199.0]), np.array([0.5, 0.5]), rtol=0.0, atol=0.0)
    assert np.allclose(w_hi * np.array([100.0, 200.0]), np.array([0.5, 0.5]), rtol=0.0, atol=0.0)
    m_cl = 200.0 / 201.0
    assert np.allclose(w_cl * np.array([100.0, 201.0]), np.array([m_cl, 1.0]) / (1.0 + m_cl), rtol=0.0, atol=1e-14)

    # Documented trade-off: two simultaneous 1-cell donors mask each other, while mixed [1, 8] clips the 1-cell donor.
    tnbc = [5483, 3887, 4432, 4999, 7682, 3862, 2428, 27656]
    w_11, ne_11 = _donor_weights_and_neff(np.array(tnbc + [1, 1], dtype=np.float64))
    assert np.allclose(w_11 * np.array(tnbc + [1, 1], dtype=np.float64), np.full(10, 0.1), rtol=0.0, atol=1e-14)
    assert ne_11 < 6.0
    _, ne_18 = _donor_weights_and_neff(np.array(tnbc + [1, 8], dtype=np.float64))
    assert ne_18 > 45.0

    # Empty-latent (N, 0) path shares _donor_weights_and_neff identically.
    counts_0 = [40] * 8 + [1]
    dl0 = np.concatenate([np.full(c, f"D{i:02d}") for i, c in enumerate(counts_0)])
    meta0 = pd.DataFrame({"condition": ["ctrl"] * 4 + ["case"] * 5}, index=[f"D{i:02d}" for i in range(len(counts_0))])
    r0 = fl.fit_arrays(
        Z=np.zeros((len(dl0), 0), dtype=np.float32),
        sample_ids=dl0, sample_meta=meta0, design="~ condition", contrast="condition", align="none", device="cpu",
    )
    w0_exp, ne0_exp = _donor_weights_and_neff(np.array(counts_0, dtype=np.float64))
    assert np.isclose(r0.manifold.n_eff_donor, ne0_exp, rtol=1e-14, atol=0.0)
    assert np.isclose(r0.manifold.mass_cut, 1.0 - 1.0 / max(ne0_exp, 2.0), rtol=0.0, atol=1e-14)
    assert np.allclose(
        np.bincount(r0.manifold.donor_codes, weights=r0.manifold.cell_weights, minlength=len(counts_0)),
        w0_exp * np.array(counts_0, dtype=np.float64),
        rtol=0.0, atol=1e-14,
    )


def test_gauge_2sample_paired_stratum_and_heat_trace_not_contaminated():
    import warnings
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets

    # Non-tautological 3-sample stratum [1000, 1000, n_tiny] with skewed tiny donor counts:
    # unweighted baseline + median shifts healthy donors by 0.0086; weighted reduces n=1 shift to ~0.0004.
    probs = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    vt = np.full(4, 0.25, dtype=np.float64)
    strata3 = np.zeros(3, dtype=np.int32)
    for n_tiny, cap in ((1, 0.004), (8, 0.007)):
        rng = np.random.default_rng(12)
        c_h0 = rng.multinomial(1000, probs).astype(np.float64)
        c_h1 = rng.multinomial(1000, probs).astype(np.float64)
        C_clean = np.vstack([c_h0, c_h1])
        dc_clean = np.array([1000.0, 1000.0])
        o_clean = stage1_cauchy_donor_offsets(C_clean, dc_clean, np.mean(C_clean / 1000.0, axis=0), vt, batch_strata=np.zeros(2, dtype=np.int32))
        c_tiny = np.array([float(n_tiny), 0.0, 0.0, 0.0], dtype=np.float64)
        C3 = np.vstack([c_h0, c_h1, c_tiny])
        dc3 = np.array([1000.0, 1000.0, float(n_tiny)])
        o3 = stage1_cauchy_donor_offsets(C3, dc3, np.mean(C3 / dc3[:, None], axis=0), vt, batch_strata=strata3)
        assert float(np.max(np.abs(o3[:2] - o_clean))) < cap

    # 2-sample paired stratum [1000, n_tiny]: healthy donor stays anchored near log(1000)
    # (main shifts o[0] by 0.354 / 0.331); relative offset o[1] - o[0] stays finite.
    strata2 = np.zeros(2, dtype=np.int32)
    for n_tiny in (1, 8):
        errs = []
        for s in range(40):
            rng = np.random.default_rng(s)
            dc = np.array([1000, n_tiny], dtype=np.float64)
            C = np.vstack([rng.multinomial(1000, probs), rng.multinomial(n_tiny, probs)]).astype(np.float64)
            lm = np.mean(C / dc[:, None], axis=0)
            o = stage1_cauchy_donor_offsets(C, dc, lm, vt, batch_strata=strata2)
            assert np.all(np.isfinite(o)) and np.isfinite(o[1] - o[0])
            errs.append(abs(float(o[0] - np.log(1000.0))))
        assert max(errs) < 0.05

    # Continuous windowed weighted median: equals np.median on equal weights, continuous across the
    # [100, 200] -> [100, 201] hinge, immune to an interior tiny donor, continuous across healthy values,
    # and invariant to tie ordering.
    from fulcrum.gauge import _weighted_median_interp
    assert np.isclose(_weighted_median_interp(np.array([1.0, 5.0]), np.array([1.0, 1.0])), 3.0, atol=1e-14)
    assert np.isclose(_weighted_median_interp(np.array([1.0, 4.0, 9.0]), np.array([1.0, 1.0, 1.0])), 4.0, atol=1e-14)
    v_hinge = _weighted_median_interp(np.array([0.0, 1.0]), np.array([200.0 / 201.0, 1.0]))
    assert 0.5 < v_hinge < 0.505
    m_lo = _weighted_median_interp(np.array([-10.0, 0.0, 1.0]), np.array([0.003, 1.0, 1.0]))
    m_hi = _weighted_median_interp(np.array([0.0, 1.0, 10.0]), np.array([1.0, 1.0, 0.003]))
    assert abs(m_hi - m_lo) < 0.005
    m_mid = _weighted_median_interp(np.array([0.0, 0.1, 1.0]), np.array([1.0, 0.003, 1.0]))
    assert 0.49 < m_mid < 0.51
    m_cross_l = _weighted_median_interp(np.array([-1e-4, 0.0, 1.0]), np.array([0.003, 1.0, 1.0]))
    m_cross_r = _weighted_median_interp(np.array([0.0, 1e-4, 1.0]), np.array([1.0, 0.003, 1.0]))
    assert abs(m_cross_r - m_cross_l) < 1e-5
    t0 = _weighted_median_interp(np.array([0.0, 1.0, 1.0]), np.array([1.0, 0.003, 1.0]))
    t1 = _weighted_median_interp(np.array([0.0, 1.0, 1.0]), np.array([1.0, 1.0, 0.003]))
    t2 = _weighted_median_interp(np.array([1.0, 0.0, 1.0]), np.array([0.003, 1.0, 1.0]))
    assert np.isclose(t0, t1, rtol=0.0, atol=1e-14) and np.isclose(t1, t2, rtol=0.0, atol=1e-14)
    assert np.isnan(_weighted_median_interp(np.array([0.0, np.nan, 1.0]), np.array([1.0, 1.0, 1.0])))

    # Healthy leaf containing one cell from a clipped 1-cell donor must not lose heat-trace weight
    # (main crushes vt[0] / median(vt[1:]) to 0.084).
    C_dr = np.full((17, 100), 15.0, dtype=np.float64)
    C_dr[16, :] = 0.0
    C_dr[16, 0] = 1.0
    dc_dr = np.array([1500] * 16 + [1], dtype=np.int64)
    G_dr = np.eye(100, dtype=np.float64) + 0.01
    lm_dr = np.full(100, 0.01, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        vt_dr, _, _, _ = compute_heat_trace_weights(G_dr, lm_dr, 1500.0, C_leaf=C_dr, donor_counts=dc_dr)
    assert float(vt_dr[0] / np.median(vt_dr[1:])) >= 0.90

    # Zero-support leaf under a clipped cohort emits no RuntimeWarning and stays finite.
    C_z = np.array([[50.0, 50.0, 0.0], [50.0, 50.0, 0.0], [50.0, 50.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    dc_z = np.array([100, 100, 100, 1], dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        vt_z, _, _, _ = compute_heat_trace_weights(
            np.diag([1.0, 1.0, 0.0]), np.array([0.5, 0.5, 0.0]), 90.0, C_leaf=C_z, donor_counts=dc_z
        )
    assert np.all(np.isfinite(vt_z)) and vt_z[2] == 0.0


def test_wfr_macro_barycenter_and_paired_stratum_resist_single_1cell_donor():
    from fulcrum.gauge import compute_heat_trace_weights
    from fulcrum.wfr import normal_bundle_macro_wfr_pullback

    # A single 1-cell donor displaced slightly inside a shared cluster must barely perturb healthy donors'
    # macro-WFR alignment in both unstratified and 2-sample paired stratum [500, 1] settings (and with blocks).
    # (main pulls healthy donors by 1.3441 unstratified and 2.0269 in the paired stratum.)
    rng = np.random.default_rng(19)
    n_cl, K = 4, 6
    centers = np.eye(n_cl, K, dtype=np.float64) * 12.0
    Zl, dl = [], []
    for d in range(8):
        cl = np.repeat(np.arange(n_cl), 125)
        Zl.append((centers[cl] + rng.normal(0.0, 0.5, (500, K))).astype(np.float32))
        dl.append(np.full(500, f"D{d:02d}"))
    N0 = 8 * 500
    outlier_pt = (centers[0] + np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0])).astype(np.float32)[None, :]
    Z_ext = np.vstack(Zl + [outlier_pt])
    dl_ext = np.concatenate(dl + [np.array(["D08"])])
    qm = build_quantized_manifold(Z_ext, dl_ext, device="cpu")
    _, evL, evecL, tau = compute_heat_trace_weights(
        qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts
    )

    # Unstratified pullback: healthy donors in cluster 0 stay nearly unpulled despite D08 offset +4.0.
    _, _, ndisp_u = normal_bundle_macro_wfr_pullback(Z_ext, qm, evL, evecL, tau, device="cpu")
    assert np.all(np.isfinite(ndisp_u))
    assert float(np.max(ndisp_u[:N0])) < 0.25

    # Paired 2-sample stratum putting D08 with D00, while remaining donors share strata of size 2.
    # Also cover sample_blocks path with the clipped outlier donor.
    strata = np.array([0, 1, 1, 2, 2, 3, 3, 4, 0], dtype=np.int32)
    blocks = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
    Z_s, birth_s, ndisp_s = normal_bundle_macro_wfr_pullback(
        Z_ext, qm, evL, evecL, tau, batch_strata=strata, sample_blocks=blocks, device="cpu"
    )
    assert np.all(np.isfinite(Z_s)) and np.all(np.isfinite(birth_s)) and np.all(np.isfinite(ndisp_s))
    d00_mask = qm.donor_codes == 0
    assert float(np.max(ndisp_s[d00_mask])) < 0.15

    # Direct helper invariants: exact ones when unclipped, degenerate D=0/1, exact clipping when outlier exists.
    from fulcrum.quantize import _donor_leverage_mult
    assert len(_donor_leverage_mult(np.zeros(0, dtype=np.float64))) == 0
    assert np.array_equal(_donor_leverage_mult(np.array([42])), np.array([1.0]))
    assert np.array_equal(_donor_leverage_mult(np.array([100] * 4 + [2000] * 4)), np.ones(8))
    assert np.array_equal(_donor_leverage_mult(np.array([456] + [13540] * 260)), np.ones(261))
    assert np.array_equal(_donor_leverage_mult(np.array([100, 150] + [10000] * 13)), np.ones(15))
    m_clip = _donor_leverage_mult(np.array([1, 1000, 1000, 1000, 1000]))
    assert np.isclose(float(m_clip[0]), 0.005, rtol=1e-14, atol=0.0) and np.all(m_clip[1:] == 1.0)


def test_small_heterogeneous_two_donor_arm_align_auto_no_spurious_clip():
    # Regressed on v5 (747d6d98): uniform-D LOO clipped D00 (100 cells) to m_0=0.8536 against D01 (150),
    # flipping seed 94 under align="auto" from 0 calls on main to a 15,492-cell whole-cluster FP.
    rng = np.random.default_rng(94)
    n_cl, K = 8, 10
    centers = rng.normal(0.0, 1.0, (n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 6.0
    counts = [100, 150] + [10000] * 13
    conds = ["ctrl"] * 2 + ["case"] * 13
    Zl, dl, cl = [], [], []
    for d, (nd, cond) in enumerate(zip(counts, conds)):
        p = np.full(n_cl, 1.0 / n_cl, dtype=np.float64) * np.exp(rng.normal(0.0, 0.18, n_cl))
        p /= p.sum()
        ass = rng.choice(n_cl, size=nd, p=p)
        Zl.append((centers[ass] + rng.normal(0.0, 1.0, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, cond))
    obs = pd.DataFrame({
        "donor": np.concatenate(dl),
        "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
    })
    a94 = ad.AnnData(X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs)
    a94.obsm["X_pca"] = np.vstack(Zl)
    r94 = fl.fit(a94, design="~ condition", sample_key="donor", contrast="condition", align="auto", alpha=0.05, seed=0, device="cpu", copy=True)
    dc = r94.manifold.donor_counts.astype(np.float64)
    assert np.allclose(r94.manifold.cell_weights, 1.0 / (float(len(dc)) * dc[r94.manifold.donor_codes]), rtol=0.0, atol=0.0)
    assert int(r94.da_sig.sum()) == 0
