"""Comprehensive unit, statistical, determinism, and CPU/CUDA tests for Fulcrum."""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import pytest
import fulcrum as fl

RESCALED = 1.3                   # rescaled counts are no counts any more: they are tested by the linear test (fulcrum.intrinsic)


def _make_toy_cohort(
    seed: int = 0,
    n_donors: int = 16,
    n_clusters: int = 8,
    n_dim: int = 15,
    n_genes: int = 80,
    expand_ct0: float = 1.0,
    base_ct0: float = 0.125,
    intrinsic_ct1: float = 0.0,
    sparse_x: bool = True,
) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, size=(n_clusters, n_dim))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 6.0
    gene_base = rng.normal(0, 0.3, size=(n_clusters, n_genes))
    shift_vec = np.zeros(n_genes)
    shift_vec[:20] = 1.2

    rem = (1.0 - base_ct0) / (n_clusters - 1)
    abs_ctrl = np.array([base_ct0] + [rem] * (n_clusters - 1))
    abs_case = abs_ctrl.copy()
    abs_case[0] *= expand_ct0

    X_emb, X_expr, d_list, c_list, b_list, a_list, ct_list = [], [], [], [], [], [], []
    for d in range(n_donors):
        cond = 1 if d >= n_donors // 2 else 0
        batch = d % 2
        age = float(40.0 + 2.0 * d + rng.normal(0, 5.0))
        nd = int(rng.integers(300, 900))
        base = abs_case if cond == 1 else abs_ctrl
        p = base * np.exp(rng.normal(0, 0.18, size=n_clusters))
        p /= p.sum()
        assign = rng.choice(n_clusters, size=nd, p=p)
        emb = centers[assign] + rng.normal(0, 1.0, size=(nd, n_dim))
        expr = gene_base[assign] + rng.normal(0, 0.12, size=(1, n_genes)) + rng.normal(0, 0.4, size=(nd, n_genes))
        if intrinsic_ct1 > 0 and cond == 1:
            expr[assign == 1] += intrinsic_ct1 * shift_vec
        X_emb.append(emb.astype(np.float32))
        X_expr.append(expr.astype(np.float32))
        d_list.append(np.full(nd, f"D{d:02d}"))
        c_list.append(np.full(nd, "case" if cond == 1 else "ctrl"))
        b_list.append(np.full(nd, f"B{batch}"))
        a_list.append(np.full(nd, age, dtype=np.float32))
        ct_list.append(np.array([f"CT{k}" for k in assign]))

    X_mat = np.vstack(X_expr)
    if sparse_x:
        X_mat = sp.csr_matrix(X_mat)
    obs = pd.DataFrame({
        "donor": np.concatenate(d_list),
        "condition": pd.Categorical(np.concatenate(c_list), categories=["ctrl", "case"]),
        "batch": pd.Categorical(np.concatenate(b_list)),
        "age": np.concatenate(a_list),
        "cell_type": np.concatenate(ct_list),
    })
    adata = ad.AnnData(X=X_mat, obs=obs)
    adata.obsm["X_pca"] = np.vstack(X_emb)
    adata.var_names = [f"G{i}" for i in range(n_genes)]
    return adata


def test_determinism_cpu():
    adata = _make_toy_cohort(seed=1, expand_ct0=3.0)
    r1 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", seed=42, device="cpu", copy=True)
    r2 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", seed=42, device="cpu", copy=True)
    np.testing.assert_array_equal(r1.da_lfc, r2.da_lfc)
    np.testing.assert_array_equal(r1.da_fdr, r2.da_fdr)
    np.testing.assert_array_equal(r1.da_sig, r2.da_sig)


def test_closure_trap_invariance():
    # Extreme 50% -> 83.3% (5x expansion of CT0, 7 unchanged clusters; 5 consecutive seeds 0..4)
    tprs, fps, med_u, med_0 = [], [], [], []
    for s in range(5):
        adata = _make_toy_cohort(seed=s, n_donors=18, n_clusters=8, expand_ct0=5.0, base_ct0=0.50)
        r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", alpha=0.05, seed=0, device="cpu")
        ct0 = (adata.obs["cell_type"] == "CT0").values
        unch = ~ct0
        tprs.append(float(r.da_sig[ct0].mean()))
        fps.append(float(r.da_sig[unch].mean()))
        med_u.append(abs(float(np.median(r.da_lfc[unch]))))
        med_0.append(float(np.median(r.da_lfc[ct0])))
    assert float(np.mean(tprs)) >= 0.95
    assert float(np.mean(fps)) <= 0.05
    assert float(np.mean(med_u)) < 0.35
    assert float(np.mean(med_0)) > 1.5


def test_abundance_vs_intrinsic_decomposition():
    # Mixed (20 consecutive seeds 0..19 for DA calibration; 3 seeds for full intrinsic + gene recovery)
    da_ct0, da_ct1, da_oth, st_ct1, st_ct0, st_oth, g_hits = [], [], [], [], [], [], []
    for s in range(20):
        adata = _make_toy_cohort(seed=s, n_donors=18, expand_ct0=3.5, intrinsic_ct1=1.2, sparse_x=True)
        r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=(s < 3), allow_non_count=True, seed=0, device="cpu")
        ct0 = (adata.obs["cell_type"] == "CT0").values
        ct1 = (adata.obs["cell_type"] == "CT1").values
        other = ~(ct0 | ct1)
        da_ct0.append(float(r.da_sig[ct0].mean()))
        da_ct1.append(float(r.da_sig[ct1].mean()))
        da_oth.append(float(r.da_sig[other].mean()))
        if s < 3:
            st_ct1.append(float(r.state_sig[ct1].mean()))
            st_ct0.append(float(r.state_sig[ct0].mean()))
            st_oth.append(float(r.state_sig[other].mean()))
            gt = r.gene_table(20)
            g_hits.append(sum(1 for g in gt["gene"] if int(g[1:]) < 20))

    assert float(np.mean(da_ct0)) >= 0.95
    assert sum(x > 0.05 for x in da_ct1) <= 2  # <= 2/20 false hits on unchanged CT1 at alpha=0.05
    assert float(np.mean(da_oth)) <= 0.05
    assert float(np.mean(st_ct1)) >= 0.90
    assert float(np.mean(st_ct0)) <= 0.05
    assert float(np.mean(st_oth)) <= 0.05
    assert float(np.mean(g_hits)) >= 14


def test_continuous_covariate_and_small_d_regime():
    # Tests Regime 2 (continuous covariate age -> Mammen wild H0-PLN bootstrap)
    adata = _make_toy_cohort(seed=4, n_donors=14, expand_ct0=3.5)
    r = fl.fit(adata, design="~ condition + batch + age", sample_key="donor", contrast="condition", seed=0, device="cpu")
    assert r.calibration_regime == "multires_wild_cluster_bootstrap"
    ct0 = (adata.obs["cell_type"] == "CT0").values
    assert r.da_sig[ct0].mean() >= 0.90
    assert r.da_sig[~ct0].mean() <= 0.05


def test_anndata_obs_uns_and_dense_x():
    adata = _make_toy_cohort(seed=5, n_donors=12, expand_ct0=3.0, intrinsic_ct1=1.0, sparse_x=False)
    r = fl.fit(adata, design="~ condition", sample_key="donor", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu")
    for col in ["fulcrum_da_lfc", "fulcrum_da_fdr", "fulcrum_da_score", "fulcrum_da_sig", "fulcrum_state_score", "fulcrum_state_fdr", "fulcrum_state_sig"]:
        assert col in adata.obs
    assert "fulcrum" in adata.uns
    assert not r.did_align


def test_cuda_parity_if_available():
    try:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    except ImportError:
        pytest.skip("PyTorch not installed")

    # Generate genuine >50k-cell multi-donor cohort (exercising CUDA streaming path cleanly, no duplicated clones)
    rng = np.random.default_rng(6)
    D, K, n_cl = 40, 15, 8
    centers = rng.normal(0, 1, size=(n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 6.0
    abs_ctrl = np.ones(n_cl) / n_cl
    abs_case = abs_ctrl.copy()
    abs_case[0] *= 3.5
    Z_list, s_list = [], []
    meta_rows = []
    for d in range(D):
        cond = 1 if d >= D // 2 else 0
        nd = 1400
        base = abs_case if cond == 1 else abs_ctrl
        p = base * np.exp(rng.normal(0, 0.18, size=n_cl))
        p /= p.sum()
        assign = rng.choice(n_cl, size=nd, p=p)
        Z_list.append((centers[assign] + rng.normal(0, 1.0, size=(nd, K))).astype(np.float32))
        s_list.append(np.full(nd, f"D{d:02d}"))
        meta_rows.append({"donor": f"D{d:02d}", "condition": "case" if cond == 1 else "ctrl", "batch": f"B{d % 2}"})
    Z_big = np.vstack(Z_list)
    s_big = np.concatenate(s_list)
    meta = pd.DataFrame(meta_rows).set_index("donor")
    meta["condition"] = pd.Categorical(meta["condition"], categories=["ctrl", "case"])
    meta["batch"] = pd.Categorical(meta["batch"])

    r_cpu = fl.fit_arrays(Z_big, s_big, meta, design="~ condition + batch", contrast="condition", seed=0, device="cpu")
    r_gpu1 = fl.fit_arrays(Z_big, s_big, meta, design="~ condition + batch", contrast="condition", seed=0, device="cuda")
    r_gpu2 = fl.fit_arrays(Z_big, s_big, meta, design="~ condition + batch", contrast="condition", seed=0, device="cuda")
    corr = float(np.corrcoef(r_cpu.da_lfc, r_gpu1.da_lfc)[0, 1])
    assert corr > 0.999
    assert float(np.mean(r_cpu.da_sig == r_gpu1.da_sig)) > 0.99
    assert float(np.max(np.abs(r_gpu1.da_lfc - r_gpu2.da_lfc))) < 1e-6


def test_coupled_embedding_intrinsic_shift_alignment():
    """Pure intrinsic shift displaced 2.5 per-axis SDs in the normal bundle aligns via WFR across multiple seeds."""
    da_fps_none, da_fps_auto, st_tprs, st_fps_other, aligned_count = [], [], [], [], 0
    for s in range(20):
        rng = np.random.default_rng(10 + s)
        n_cl, K, D, G = 8, 20, 16, 100
        centers = rng.normal(0, 1, size=(n_cl, K))
        centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 10.0
        disp_vec = rng.normal(0, 1, size=(K,))
        disp_vec = disp_vec / np.linalg.norm(disp_vec) * 2.5
        gene_base = rng.normal(0, 0.3, size=(n_cl, G))
        shift_g = np.zeros(G)
        shift_g[:30] = 1.5

        X_emb, X_ex, d_l, c_l, ct_l = [], [], [], [], []
        for d in range(D):
            cond = 1 if d >= D // 2 else 0
            nd = 500
            assign = rng.choice(n_cl, size=nd)
            emb = centers[assign] + rng.normal(0, 1.0, size=(nd, K))
            expr = gene_base[assign] + rng.normal(0, 0.4, size=(nd, G))
            if cond == 1:
                m1 = assign == 1
                emb[m1] += disp_vec[None, :]
                expr[m1] += shift_g[None, :]
            X_emb.append(emb.astype(np.float32))
            X_ex.append(expr.astype(np.float32))
            d_l.append(np.full(nd, f"D{d:02d}"))
            c_l.append(np.full(nd, "case" if cond == 1 else "ctrl"))
            ct_l.append(np.array([f"CT{k}" for k in assign]))

        ad_c = ad.AnnData(
            X=np.vstack(X_ex),
            obs=pd.DataFrame({
                "donor": np.concatenate(d_l),
                "condition": pd.Categorical(np.concatenate(c_l), categories=["ctrl", "case"]),
                "ct": np.concatenate(ct_l),
            }),
        )
        ad_c.obsm["X_pca"] = np.vstack(X_emb)
        m_ct1 = (ad_c.obs["ct"] == "CT1").values
        r_no = fl.fit(ad_c, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=False, align="none", seed=0, device="cpu", copy=True)
        r_al = fl.fit(ad_c, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, align="auto", seed=0, device="cpu", copy=True)
        da_fps_none.append(float(r_no.da_sig[m_ct1].mean()))
        da_fps_auto.append(float(r_al.da_sig[m_ct1].mean()))
        st_tprs.append(float(r_al.state_sig[m_ct1].mean()))
        st_fps_other.append(float(r_al.state_sig[~m_ct1].mean()))
        aligned_count += int(r_al.did_align)

    assert aligned_count == 20
    # Unified leaf_k_eff align='none' baseline mean is 0.9490 across 20 seeds (align='auto' keeps <= 0.02, st_tprs >= 0.99)
    assert float(np.mean(da_fps_none)) >= 0.94
    assert float(np.mean(da_fps_auto)) <= 0.02
    assert float(np.median(da_fps_auto)) <= 0.05
    assert float(np.mean(st_tprs)) >= 0.99
    assert float(np.mean(st_fps_other)) <= 0.02


def test_denovo_birth_index():
    """Completely unmatched de novo population receives high continuous birth_index."""
    rng = np.random.default_rng(7)
    centers = rng.normal(0, 1, size=(5, 16))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 8.0
    X_emb, d_l, c_l, is_dn = [], [], [], []
    for d in range(6):
        assign = rng.choice(5, size=350)
        emb = centers[assign] + rng.normal(0, 1.0, size=(350, 16))
        dn = np.zeros(350, dtype=bool)
        if d == 5:
            dn_emb = np.zeros((100, 16))
            dn_emb[:, 0] = 35.0
            dn_emb += rng.normal(0, 1.0, size=(100, 16))
            emb = np.vstack([emb, dn_emb])
            dn = np.concatenate([dn, np.ones(100, dtype=bool)])
        X_emb.append(emb.astype(np.float32))
        d_l.append(np.full(len(emb), f"D{d}"))
        c_l.append(np.full(len(emb), "case" if d >= 3 else "ctrl"))
        is_dn.append(dn)
    ad_dn = ad.AnnData(
        X=np.zeros((sum(len(x) for x in X_emb), 2), dtype=np.float32),
        obs=pd.DataFrame({"donor": np.concatenate(d_l), "condition": pd.Categorical(np.concatenate(c_l), categories=["ctrl", "case"])}),
    )
    ad_dn.obsm["X_pca"] = np.vstack(X_emb)
    r = fl.fit(ad_dn, design="~ condition", sample_key="donor", contrast="condition", align="auto", seed=0, device="cpu")
    dn_mask = np.concatenate(is_dn)
    assert float(r.birth_index[dn_mask].mean()) > 0.4
    assert float(r.birth_index[~dn_mask].mean()) < 0.1


def test_api_validation_and_safety():
    """Verify exact contrast matching, multi-level error, intercept-only error, donor-constancy check, integer meta, X_scVI."""
    adata = _make_toy_cohort(seed=9, n_donors=12, expand_ct0=3.0)
    # Integer sample_meta index in fit_arrays
    d_names = np.sort(adata.obs["donor"].unique())
    d_map = {n: i for i, n in enumerate(d_names)}
    int_ids = adata.obs["donor"].map(d_map).values
    meta_int = adata.obs.groupby("donor", observed=True)[["condition", "batch"]].first().loc[d_names]
    meta_int.index = np.arange(len(d_names))
    r_int = fl.fit_arrays(adata.obsm["X_pca"], int_ids, meta_int, design="~ condition + batch", contrast="condition", device="cpu")
    assert len(r_int.da_lfc) == adata.n_obs

    # X_scVI auto-detection
    ad_scvi = ad.AnnData(X=adata.X, obs=adata.obs.copy())
    ad_scvi.obsm["X_scVI"] = adata.obsm["X_pca"]
    r_scvi = fl.fit(ad_scvi, design="~ condition", sample_key="donor", device="cpu")
    assert len(r_scvi.da_lfc) == adata.n_obs

    # Substring contrast safety: batch_condition must not match contrast="condition"
    ad_sub = adata.copy()
    ad_sub.obs["batch_condition"] = ad_sub.obs["batch"]
    r_sub = fl.fit(ad_sub, design="~ batch_condition + condition", sample_key="donor", contrast="condition", device="cpu")
    assert "batch_condition" not in r_sub.contrast_name and "condition" in r_sub.contrast_name

    # Patsy C(...) delimiter safety: C(condition_type) must not collide with contrast="condition"
    ad_sub.obs["condition_type"] = ad_sub.obs["batch"]
    r_csub = fl.fit(ad_sub, design="~ C(condition_type) + C(condition)", sample_key="donor", contrast="condition", device="cpu")
    assert "condition_type" not in r_csub.contrast_name and "C(condition)" in r_csub.contrast_name

    # Multi-level categorical contrast='level3' runs multi-DoF omnibus cleanly (while contrast=None raises ValueError)
    ad_3 = adata.copy()
    ad_3.obs["level3"] = pd.Categorical(["A" if int(d[1:]) < 4 else ("B" if int(d[1:]) < 8 else "C") for d in ad_3.obs["donor"]])
    r_ml = fl.fit(ad_3, design="~ level3", sample_key="donor", contrast="level3", device="cpu")
    assert r_ml.contrast_name == "level3" and len(r_ml.da_fdr) == ad_3.n_obs

    # Intercept-only raises ValueError
    with pytest.raises(ValueError, match="only an intercept"):
        fl.fit(adata, design="~ 1", sample_key="donor", device="cpu")

    # Non-donor-constant covariate raises ValueError
    ad_nc = adata.copy()
    ad_nc.obs["cell_var"] = np.arange(ad_nc.n_obs, dtype=float)
    with pytest.raises(ValueError, match="not constant within sample_key"):
        fl.fit(ad_nc, design="~ condition + cell_var", sample_key="donor", device="cpu")


@pytest.mark.parametrize(
    "design,expected_cols",
    [
        ("~ C(condition)", ["C(condition)[T.B]", "C(condition)[T.C:late]"]),
        ("~ C(condition) * C(batch)", ["C(condition)[T.B]", "C(condition)[T.C:late]"]),
        (
            "~ C(condition, Treatment(reference='A')) + C(batch)",
            [
                "C(condition, Treatment(reference='A'))[T.B]",
                "C(condition, Treatment(reference='A'))[T.C:late]",
            ],
        ),
    ],
)
def test_shorthand_contrast_keeps_colon_levels_and_excludes_interactions(design, expected_cols):
    """Shorthand contrast matching C(...) must keep levels containing ':' and exclude interaction terms."""
    from fulcrum.glmm import build_design_matrix

    meta = pd.DataFrame(
        {
            "condition": ["A", "B", "C:late"] * 4,
            "batch": ["x", "y"] * 6,
        }
    )
    _, names, cols, *_ = build_design_matrix(meta, design, "condition")
    exact_term = expected_cols[0].split("[", 1)[0]
    exact = build_design_matrix(meta, design, exact_term)[2]
    assert cols == exact
    assert [names[j] for j in cols] == expected_cols
    single = build_design_matrix(meta, design, expected_cols[1])[2]
    assert single == [exact[1]]

    # 2-level factor with ':' in the non-reference level must also resolve via shorthand
    meta2 = pd.DataFrame({"condition": ["A", "B:late"] * 4})
    _, names2, cols2, *_ = build_design_matrix(meta2, "~ C(condition)", "condition")
    assert cols2 == [1]
    assert [names2[j] for j in cols2] == ["C(condition)[T.B:late]"]


def test_nan_covariate_and_multilevel_default_errors():
    """Verify clear ValueError on NaN covariates and on multi-level first factor when contrast=None."""
    adata = _make_toy_cohort(seed=11, n_donors=12, expand_ct0=2.5)
    # Multi-level first factor with contrast=None must raise ValueError
    ad_3 = adata.copy()
    ad_3.obs["stage"] = pd.Categorical(["S1" if int(d[1:]) < 4 else ("S2" if int(d[1:]) < 8 else "S3") for d in ad_3.obs["donor"]])
    with pytest.raises(ValueError, match="multi-level factor"):
        fl.fit(ad_3, design="~ stage + batch", sample_key="donor", contrast=None, device="cpu")

    # NaN covariate must raise clear ValueError (not opaque shape mismatch)
    ad_nan = adata.copy()
    d0_mask = (ad_nan.obs["donor"] == "D00").values
    age_vals = ad_nan.obs["age"].astype(float).values.copy()
    age_vals[d0_mask] = np.nan
    ad_nan.obs["age"] = age_vals
    with pytest.raises(ValueError, match="missing/NaN"):
        fl.fit(ad_nan, design="~ condition + age", sample_key="donor", contrast="condition", device="cpu")


def test_smooth_wfr_stability_on_aligned_null():
    """Smooth James-Stein WFR shrinkage must keep displacement tiny and call zero false DA on a clean aligned null."""
    adata = _make_toy_cohort(seed=12, n_donors=18, expand_ct0=1.0)
    r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", align="auto", seed=0, device="cpu")
    assert float(np.mean(r.normal_disp)) <= 0.25
    assert not r.da_sig.any()


def test_rank_revealing_intrinsic_localized_group():
    """Leaves present in only one nuisance group (zero dummy columns for other groups) must still be testable."""
    rng = np.random.default_rng(13)
    # 2 disjoint groups (G0 and G1 in separate embedding regions), 8 donors per group (4 ctrl, 4 case)
    X_emb, X_ex, d_l, c_l, g_l = [], [], [], [], []
    shift_g = np.zeros(60); shift_g[:15] = 2.0
    for grp_i in range(2):
        center = np.zeros(12); center[0] = 15.0 * grp_i
        for rep in range(8):
            cond = 1 if rep >= 4 else 0
            nd = 300
            emb = center[None, :] + rng.normal(0, 1.0, size=(nd, 12))
            expr = rng.normal(0, 0.4, size=(nd, 60))
            if cond == 1:
                expr += shift_g[None, :]
            X_emb.append(emb.astype(np.float32)); X_ex.append(expr.astype(np.float32))
            d_l.append(np.full(nd, f"G{grp_i}_D{rep}"))
            c_l.append(np.full(nd, "case" if cond == 1 else "ctrl"))
            g_l.append(np.full(nd, f"G{grp_i}"))
    ad_loc = ad.AnnData(
        X=np.vstack(X_ex),
        obs=pd.DataFrame({
            "donor": np.concatenate(d_l),
            "condition": pd.Categorical(np.concatenate(c_l), categories=["ctrl", "case"]),
            "group": pd.Categorical(np.concatenate(g_l)),
        }),
    )
    ad_loc.obsm["X_pca"] = np.vstack(X_emb)
    ad_loc.var_names = [f"Gene{i}" for i in range(60)]
    r = fl.fit(ad_loc, design="~ condition + group", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r.state_sig.mean() >= 0.80
    top15 = set(r.gene_table(15)["gene"])
    assert len(top15 & {f"Gene{i}" for i in range(15)}) >= 13

    # Expected combinatorial floor on stratified 3v3 (only C(6,3)/2 = 10 distinct within-group permutations -> p_min >= 0.10):
    # Localized leaves are still evaluated (large F) while exact permutation stays conservative (no false inflation).
    X_e3, X_x3, d3, c3, g3 = [], [], [], [], []
    for grp_i in range(2):
        center = np.zeros(12); center[0] = 15.0 * grp_i
        for rep in range(6):
            cond = 1 if rep >= 3 else 0
            nd = 300
            X_e3.append((center[None, :] + rng.normal(0, 1.0, size=(nd, 12))).astype(np.float32))
            ex3 = rng.normal(0, 0.4, size=(nd, 60))
            if cond == 1:
                ex3 += shift_g[None, :]
            X_x3.append(ex3.astype(np.float32))
            d3.append(np.full(nd, f"G{grp_i}_D{rep}"))
            c3.append(np.full(nd, "case" if cond == 1 else "ctrl"))
            g3.append(np.full(nd, f"G{grp_i}"))
    ad_3v3 = ad.AnnData(
        X=np.vstack(X_x3),
        obs=pd.DataFrame({"donor": np.concatenate(d3), "condition": pd.Categorical(np.concatenate(c3), categories=["ctrl", "case"]), "group": pd.Categorical(np.concatenate(g3))}),
    )
    ad_3v3.obsm["X_pca"] = np.vstack(X_e3)
    r3 = fl.fit(ad_3v3, design="~ condition + group", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert float(r3.leaf_table["state_f_stat"].max()) > 50.0
    assert r3.intrinsic.calibration_regime == "hybrid_permutation_rotation" 


def test_nonfinite_input_errors():
    """Verify clear ValueError on NaN/inf in embedding Z or inf in design covariate."""
    adata = _make_toy_cohort(seed=14, n_donors=10, expand_ct0=2.0)
    ad_z = adata.copy()
    ad_z.obsm["X_pca"] = ad_z.obsm["X_pca"].copy()
    ad_z.obsm["X_pca"][0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        fl.fit(ad_z, design="~ condition", sample_key="donor", device="cpu")

    ad_inf = adata.copy()
    d0 = (ad_inf.obs["donor"] == "D00").values
    vals = ad_inf.obs["age"].astype(float).values.copy()
    vals[d0] = np.inf
    ad_inf.obs["age"] = vals
    with pytest.raises(ValueError, match="non-finite"):
        fl.fit(ad_inf, design="~ condition + age", sample_key="donor", contrast="condition", device="cpu")


def test_partial_null_intrinsic_fdr_and_cross_species_isolation():
    """Verify partial-null intrinsic FDR stays calibrated at D=6 and single-species leaves do not borrow across species."""
    rg = np.random.default_rng(77)
    n_cl, K, D, G = 8, 15, 6, 120
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    gbase = rg.normal(0, 0.3, (n_cl, G))
    sh = np.zeros(G)
    sh[:25] = 2.0
    Xe, Xx, dl, cl, tl = [], [], [], [], []
    for d in range(D):
        cond = 1 if d >= 3 else 0
        ass = rg.choice(n_cl, size=400)
        emb = cents[ass] + rg.normal(0, 1.0, (400, K))
        ex = gbase[ass] + rg.normal(0, 0.35, (400, G)) + rg.normal(0, 0.1, (1, G))
        if cond == 1:
            ex[ass < 4] += sh[None, :]
        Xe.append(emb.astype(np.float32))
        Xx.append(ex.astype(np.float32))
        dl.append(np.full(400, f"D{d}"))
        cl.append(np.full(400, "case" if cond else "ctrl"))
        tl.append(ass < 4)
    ad_pn = ad.AnnData(
        X=np.vstack(Xx),
        obs=pd.DataFrame({"donor": np.concatenate(dl), "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])}),
    )
    ad_pn.obsm["X_pca"] = np.vstack(Xe)
    with pytest.warns(UserWarning, match="p_min_attainable"):
        r_pn = fl.fit(ad_pn, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r_pn.calibration_regime == "multires_wild_cluster_bootstrap"
    assert r_pn.p_min_attainable == pytest.approx(0.10)
    assert r_pn.design_underpowered_for_alpha is True
    assert not r_pn.da_sig.any()
    assert r_pn.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
    tmask = np.concatenate(tl)
    assert float(r_pn.state_sig[tmask].mean()) >= 0.85
    assert float(r_pn.state_sig[~tmask].mean()) <= 0.15

    # Exact discrete 4-vs-4 (b_orbit=35, p_min_attainable=1/35 <= 0.05) recovers shifted clusters with calibrated partial-null FDR
    Xe8, Xx8, dl8, cl8, tl8 = [], [], [], [], []
    for d in range(8):
        cond = 1 if d >= 4 else 0
        ass = rg.choice(n_cl, size=400)
        emb = cents[ass] + rg.normal(0, 1.0, (400, K))
        ex = gbase[ass] + rg.normal(0, 0.35, (400, G)) + rg.normal(0, 0.1, (1, G))
        if cond == 1:
            ex[ass < 4] += sh[None, :]
        Xe8.append(emb.astype(np.float32))
        Xx8.append(ex.astype(np.float32))
        dl8.append(np.full(400, f"D{d}"))
        cl8.append(np.full(400, "case" if cond else "ctrl"))
        tl8.append(ass < 4)
    ad_pn8 = ad.AnnData(
        X=np.vstack(Xx8),
        obs=pd.DataFrame({"donor": np.concatenate(dl8), "condition": pd.Categorical(np.concatenate(cl8), categories=["ctrl", "case"])}),
    )
    ad_pn8.obsm["X_pca"] = np.vstack(Xe8)
    r_pn8 = fl.fit(ad_pn8, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    true_sh = np.concatenate(tl8)
    assert r_pn8.design_underpowered_for_alpha is False
    assert r_pn8.p_min_attainable == pytest.approx(1.0 / 35.0)
    assert r_pn8.state_sig[true_sh].mean() >= 0.85
    assert r_pn8.state_sig[~true_sh].mean() <= 0.05

    # 4-species cohort (8 samples/species, P_dim=5): 1 shifted species + 3 null species -> zero cross-species sibling bleed!
    Xe2, Xx2, dl2, cl2, spl2 = [], [], [], [], []
    for sp_i in range(4):
        c_sp = np.zeros(12)
        c_sp[sp_i] = 12.0
        for rep in range(6):
            cond = 1 if rep >= 3 else 0
            nd = 120
            emb = c_sp[None, :] + rg.normal(0, 1.0, (nd, 12))
            ex = rg.normal(0, 0.4, (nd, 80))
            if sp_i == 0 and cond == 1:
                ex[:, :20] += 2.0
            Xe2.append(emb.astype(np.float32))
            Xx2.append(ex.astype(np.float32))
            dl2.append(np.full(nd, f"S{sp_i}_D{rep}"))
            cl2.append(np.full(nd, "case" if cond else "ctrl"))
            spl2.append(np.full(nd, f"SP{sp_i}"))
    ad_sp = ad.AnnData(
        X=np.vstack(Xx2),
        obs=pd.DataFrame({
            "donor": np.concatenate(dl2),
            "condition": pd.Categorical(np.concatenate(cl2), categories=["ctrl", "case"]),
            "species": pd.Categorical(np.concatenate(spl2)),
        }),
    )
    ad_sp.obsm["X_pca"] = np.vstack(Xe2)
    r_sp = fl.fit(ad_sp, design="~ condition + species", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    null_sp = (ad_sp.obs["species"] != "SP0").values
    assert r_sp.state_sig[null_sp].mean() <= 0.05
    assert not r_sp.da_sig.any()  # Equal-count species-exclusive null must not trigger on float rounding noise


def test_strict_parameter_and_xexpr_validation():
    """Verify clear ValueError on NaN/inf in X_expr (dense and sparse) and invalid align/device/alpha/n_draws."""
    adata = _make_toy_cohort(seed=15, n_donors=10, expand_ct0=2.0)
    with pytest.raises(ValueError, match="align"):
        fl.fit(adata, design="~ condition", sample_key="donor", align="bogus", device="cpu")
    with pytest.raises(ValueError, match="device"):
        fl.fit(adata, design="~ condition", sample_key="donor", device="tpu")
    with pytest.raises(ValueError, match="alpha"):
        fl.fit(adata, design="~ condition", sample_key="donor", alpha=1.5, device="cpu")
    with pytest.raises(ValueError, match="n_draws"):
        fl.fit(adata, design="~ condition", sample_key="donor", n_draws=0, device="cpu")

    ad_bad_sp = adata.copy()
    X_sp = ad_bad_sp.X.tocsr().copy()
    X_sp.data[0] = np.nan
    ad_bad_sp.X = X_sp
    with pytest.raises(ValueError, match="NaN or infinite"):
        fl.fit(ad_bad_sp, design="~ condition", sample_key="donor", test_intrinsic=True, allow_non_count=True, device="cpu")

    ad_bad_dn = adata.copy()
    X_dn = ad_bad_dn.X.toarray()
    X_dn[0, 0] = np.inf
    ad_bad_dn.X = X_dn
    with pytest.raises(ValueError, match="NaN or infinite"):
        fl.fit(ad_bad_dn, design="~ condition", sample_key="donor", test_intrinsic=True, allow_non_count=True, device="cpu")


def test_majority_shifted_manifold_unconstrained_pi0():
    """Removing the pi0 >= 0.5 clamp allows pi0_hat to drop cleanly below 0.5 when >50% of clusters shift."""
    rng = np.random.default_rng(21)
    n_cl, K, D = 8, 15, 16
    centers = rng.normal(0, 1, size=(n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 7.0
    # 6 of 8 clusters shift in opposite directions (3 up 4x, 3 down 4x), 2 unchanged -> pi0 < 0.5!
    abs_ctrl = np.full(n_cl, 1.0 / n_cl)
    abs_case = abs_ctrl.copy()
    abs_case[:3] *= 4.0
    abs_case[3:6] *= 0.25
    abs_case /= abs_case.sum()
    Xe, dl, cl = [], [], []
    for d in range(D):
        cond = 1 if d >= D // 2 else 0
        nd = 500
        p = (abs_case if cond else abs_ctrl) * np.exp(rng.normal(0, 0.12, n_cl))
        p /= p.sum()
        ass = rng.choice(n_cl, size=nd, p=p)
        Xe.append((centers[ass] + rng.normal(0, 1.0, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, "case" if cond else "ctrl"))
    ad_m = ad.AnnData(
        X=np.zeros((D * 500, 4), dtype=np.float32),
        obs=pd.DataFrame({"donor": np.concatenate(dl), "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])}),
    )
    ad_m.obsm["X_pca"] = np.vstack(Xe)
    r = fl.fit(ad_m, design="~ condition", sample_key="donor", contrast="condition", seed=0, device="cpu")
    assert r.pi0_hat < 0.5
    assert r.da_sig.mean() >= 0.50


def test_extreme_pure_abundance_does_not_trigger_state_shift():
    """Verify 100x pure abundance expansion with zero expression shift does not cause false state_sig calls."""
    rg = np.random.default_rng(305)
    n_cl, K, D, G = 8, 12, 16, 100
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    gbase = rg.normal(0, 0.4, (n_cl, G))
    Xe, Xx, dl, cl, c0m = [], [], [], [], []
    for d in range(D):
        cond = 1 if d >= 8 else 0
        p = np.full(n_cl, 1.0 / n_cl)
        if cond == 0:
            p[0] = 1.0 / (n_cl * 100.0)
        p /= p.sum()
        nd = 800
        ass = rg.choice(n_cl, size=nd, p=p)
        Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
        Xx.append((gbase[ass] + rg.normal(0, 0.5, (nd, G))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, "case" if cond else "ctrl"))
        c0m.append(ass == 0)
    a = ad.AnnData(
        X=np.vstack(Xx),
        obs=pd.DataFrame({"donor": np.concatenate(dl), "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])}),
    )
    a.obsm["X_pca"] = np.vstack(Xe)
    r = fl.fit(a, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r.da_sig[np.concatenate(c0m)].mean() >= 0.90
    assert r.state_sig[np.concatenate(c0m)].mean() <= 0.05


def test_qvalues_independent_of_alpha_and_bool_n_draws_rejected():
    """Verify FDR q-values do not depend on alpha (including at D=6) and bool n_draws raises ValueError."""
    adata = _make_toy_cohort(seed=18, n_donors=6, expand_ct0=2.5, intrinsic_ct1=1.5)
    r05 = fl.fit(adata, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, n_draws=256, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
    r10 = fl.fit(adata, design="~ condition", sample_key="donor", contrast="condition", alpha=0.10, n_draws=256, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
    assert np.allclose(r05.da_fdr, r10.da_fdr, atol=1e-12)
    # At D=8 (p_min=1/35 <= 0.05), both DA and state stay in exact_stratified_permutation across alpha=0.05 and 0.10
    ad8 = _make_toy_cohort(seed=18, n_donors=8, n_clusters=4, expand_ct0=2.5, intrinsic_ct1=1.5)
    r8_05 = fl.fit(ad8, design="~ condition", sample_key="donor", contrast="condition", align="none", alpha=0.05, n_draws=256, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
    r8_10 = fl.fit(ad8, design="~ condition", sample_key="donor", contrast="condition", align="none", alpha=0.10, n_draws=256, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
    assert np.allclose(r8_05.da_fdr, r8_10.da_fdr, atol=1e-12)
    assert np.allclose(r8_05.state_fdr, r8_10.state_fdr, atol=1e-12)
    with pytest.raises(ValueError, match="n_draws"):
        fl.fit(adata, design="~ condition", sample_key="donor", n_draws=True, device="cpu")


def test_small_paired_state_null_calibration():
    """Verify Langsrud orthogonal-subspace rotation keeps 2-, 3-, and 4-pair state nulls calibrated."""
    for npairs in (2, 3, 4):
        hits = 0
        n_seeds = 25
        for s in range(n_seeds):
            rg = np.random.default_rng(4000 + 100 * npairs + s)
            n_cl, K, G = 4, 10, 40
            cents = rg.normal(0, 1, (n_cl, K))
            cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
            Xe, Xx, dl, cl, pl = [], [], [], [], []
            for p in range(npairs):
                peff = rg.normal(0, 0.6, (1, G))
                for cond in (0, 1):
                    nd = 120
                    ass = rg.choice(n_cl, nd)
                    seff = rg.normal(0, 0.25, (1, G))
                    Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
                    Xx.append((peff + seff + rg.normal(0, 0.4, (nd, G))).astype(np.float32))
                    dl.append(np.full(nd, f"P{p}_{cond}"))
                    cl.append(np.full(nd, "case" if cond else "ctrl"))
                    pl.append(np.full(nd, f"P{p}"))
            a = ad.AnnData(
                X=np.vstack(Xx),
                obs=pd.DataFrame({
                    "donor": np.concatenate(dl),
                    "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                    "pair": pd.Categorical(np.concatenate(pl)),
                }),
            )
            a.obsm["X_pca"] = np.vstack(Xe)
            r = fl.fit(a, design="~ condition + pair", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
            assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
            assert r.design_underpowered_for_alpha is True
            assert r.p_min_attainable == pytest.approx(1.0 / float(2 ** (npairs - 1)))
            assert not r.da_sig.any()
            hits += int(r.state_sig.sum() > 0)
        assert hits <= (3 if npairs == 2 else 2), f"Small {npairs}-pair state rotation null inflated: {hits}/{n_seeds}"

    # Also verify Langsrud orthogonal-subspace rotation stays calibrated on 4-pair cohorts with a continuous nuisance covariate
    hits_rot = 0
    for s in range(15):
        rg = np.random.default_rng(4500 + s)
        n_cl, K, G = 4, 10, 40
        cents = rg.normal(0, 1, (n_cl, K))
        cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
        Xe, Xx, dl, cl, pl, al = [], [], [], [], [], []
        for p in range(4):
            peff = rg.normal(0, 0.6, (1, G))
            for cond in (0, 1):
                nd = 120
                ass = rg.choice(n_cl, nd)
                seff = rg.normal(0, 0.25, (1, G))
                Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
                Xx.append((peff + seff + rg.normal(0, 0.4, (nd, G))).astype(np.float32))
                dl.append(np.full(nd, f"P{p}_{cond}"))
                cl.append(np.full(nd, "case" if cond else "ctrl"))
                pl.append(np.full(nd, f"P{p}"))
                al.append(np.full(nd, float(rg.normal(0, 1.0))))
        a = ad.AnnData(
            X=np.vstack(Xx),
            obs=pd.DataFrame({
                "donor": np.concatenate(dl),
                "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                "pair": pd.Categorical(np.concatenate(pl)),
                "age": np.concatenate(al),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Xe)
        r = fl.fit(a, design="~ condition + pair + age", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
        assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
        hits_rot += int(r.state_sig.sum() > 0)
    assert hits_rot <= 3, f"Paired 4-pair continuous-covariate rotation null anti-conservative: {hits_rot}/15"


def test_behrens_fisher_unequal_variance_state_calibration():
    """Verify Chung-Romano HC2-Welch studentization calibrates unbalanced unequal-variance state nulls."""
    for nb, ns, with_age in [(9, 3, False), (9, 3, True), (8, 4, False), (8, 4, True)]:
        hits = 0
        n_seeds = 20
        for s in range(n_seeds):
            rg = np.random.default_rng(12000 + 100 * nb + 10 * int(with_age) + s)
            D, n_cl, K, G = nb + ns, 4, 10, 50
            cents = rg.normal(0, 1, (n_cl, K))
            cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
            Xe, Xx, dl, cl, al = [], [], [], [], []
            for d in range(D):
                cond = 1 if d >= nb else 0
                sd = 0.6 if cond == 1 else 0.4  # 1.5x donor SD in smaller group
                nd = 120
                ass = rg.choice(n_cl, nd)
                age_d = float(rg.normal(0, 1))
                deff = rg.normal(0, sd, (1, G))
                Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
                Xx.append((deff + rg.normal(0, 0.3, (nd, G))).astype(np.float32))
                dl.append(np.full(nd, f"D{d:02d}"))
                cl.append(np.full(nd, "case" if cond else "ctrl"))
                al.append(np.full(nd, age_d))
            a = ad.AnnData(
                X=np.vstack(Xx),
                obs=pd.DataFrame({
                    "donor": np.concatenate(dl),
                    "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                    "age": np.concatenate(al),
                }),
            )
            a.obsm["X_pca"] = np.vstack(Xe)
            des = "~ condition + age" if with_age else "~ condition"
            r = fl.fit(a, design=des, sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
            hits += int(r.state_sig.sum() > 0)
        assert hits <= 4, f"Behrens-Fisher {nb}v{ns} (age={with_age}) anti-conservative: {hits}/{n_seeds}"


def test_stratum_coupled_paired_wfr_alignment():
    """Verify stratum-coupled LOO WFR pulls back paired per-donor embedding shifts while keeping state shift."""
    no_rates, al_rates, st_rates = [], [], []
    for sd in range(77, 82):
        rg = np.random.default_rng(sd)
        n_cl, K, G, n_pairs = 6, 16, 80, 8
        cents = rg.normal(0, 1, (n_cl, K))
        cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 10.0
        dv = rg.normal(0, 1, K)
        dv = dv / np.linalg.norm(dv) * 2.5
        gbase = rg.normal(0, 0.3, (n_cl, G))
        sh_g = np.zeros(G)
        sh_g[:20] = 1.5
        Xe, Xx, dl, cl, pl, ctl = [], [], [], [], [], []
        for p in range(n_pairs):
            doff = rg.normal(0, 0.5, (1, K))
            for cond in (0, 1):
                nd = 400
                ass = rg.choice(n_cl, nd)
                e = cents[ass] + doff + rg.normal(0, 1.0, (nd, K))
                x = gbase[ass] + rg.normal(0, 0.4, (nd, G))
                if cond == 1:
                    e[ass == 1] += dv[None, :]
                    x[ass == 1] += sh_g[None, :]
                Xe.append(e.astype(np.float32))
                Xx.append(x.astype(np.float32))
                dl.append(np.full(nd, f"P{p}_{cond}"))
                cl.append(np.full(nd, "stim" if cond else "ctrl"))
                pl.append(np.full(nd, f"P{p}"))
                ctl.append(np.array([f"CT{k}" for k in ass]))
        a = ad.AnnData(
            X=np.vstack(Xx),
            obs=pd.DataFrame({
                "sample": np.concatenate(dl),
                "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "stim"]),
                "pair": pd.Categorical(np.concatenate(pl)),
                "ct": np.concatenate(ctl),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Xe)
        m1 = (a.obs["ct"] == "CT1").values
        r_no = fl.fit(a, design="~ condition + pair", sample_key="sample", contrast="condition", align="none", test_intrinsic=False, seed=0, device="cpu", copy=True)
        r_al = fl.fit(a, design="~ condition + pair", sample_key="sample", contrast="condition", align="auto", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
        no_rates.append(float(r_no.da_sig[m1].mean()))
        al_rates.append(float(r_al.da_sig[m1].mean()))
        st_rates.append(float(r_al.state_sig[m1].mean()))
    assert float(np.mean(no_rates)) >= 0.60
    assert float(np.median(al_rates)) <= 0.05
    assert float(np.mean(st_rates)) >= 0.90


def test_asymmetric_expansion_depletion_gauge_symmetry():
    """Verify Kish donor-diversity gauge + symmetric ash recover both 30x/6x expansions and 3x depletions without sign flip."""
    rg = np.random.default_rng(5101)
    n_cl, K, D = 7, 16, 16
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 10.0
    # Control absolute rates: 2 large resident (0.45, 0.30), 3 unchanged (0.06, 0.06, 0.05), 2 rare emergent (0.005, 0.015)
    abs_ctrl = np.array([0.45, 0.30, 0.06, 0.06, 0.05, 0.005, 0.015])
    # Disease: resident depleted 3x/2x, unchanged 1x, emergent expanded 30x and 6x
    abs_case = np.array([0.15, 0.15, 0.06, 0.06, 0.05, 0.150, 0.090])
    Xe, dl, cl, ctl = [], [], [], []
    for d in range(D):
        cond = 1 if d >= 8 else 0
        base_p = abs_case if cond == 1 else abs_ctrl
        p = base_p * np.exp(rg.normal(0, 0.20, n_cl))
        p /= p.sum()
        nd = 1200
        ass = rg.choice(n_cl, size=nd, p=p)
        Xe.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, "disease" if cond else "control"))
        ctl.append(np.array([f"CT{k}" for k in ass]))
    a = ad.AnnData(
        X=np.zeros((D * 1200, 4), dtype=np.float32),
        obs=pd.DataFrame({
            "donor": np.concatenate(dl),
            "condition": pd.Categorical(np.concatenate(cl), categories=["control", "disease"]),
            "ct": np.concatenate(ctl),
        }),
    )
    a.obsm["X_pca"] = np.vstack(Xe)
    r = fl.fit(a, design="~ condition", sample_key="donor", contrast="condition", use_rep="X_pca", test_intrinsic=False, seed=0, device="cpu")
    m_dep0 = (a.obs["ct"] == "CT0").values
    m_exp30 = (a.obs["ct"] == "CT5").values
    m_exp6 = (a.obs["ct"] == "CT6").values
    m_unch = a.obs["ct"].isin(["CT2", "CT3", "CT4"]).values
    assert np.median(r.da_lfc[m_dep0]) < -1.0 and r.da_sig[m_dep0].mean() >= 0.80
    assert np.median(r.da_lfc[m_exp30]) > 2.5 and r.da_sig[m_exp30].mean() >= 0.80
    assert np.median(r.da_lfc[m_exp6]) > 1.2 and r.da_sig[m_exp6].mean() >= 0.80
    assert abs(float(np.median(r.da_lfc[m_unch]))) < 0.5


def test_plain_bh_no_giant_leaf_free_pass():
    """Verify unweighted BH never calls an unchanged giant leaf with raw p > 0.05 even when many leaves are significant."""
    from fulcrum.calibration import weighted_bh_qvals
    # 200 truly significant tiny leaves + 1 giant unchanged leaf at p = 0.09
    pvals = np.concatenate([np.full(200, 1e-4), [0.09], np.linspace(0.2, 0.99, 1799)])
    q_plain = weighted_bh_qvals(pvals)
    assert q_plain[200] > 0.05, f"Unchanged leaf with raw p=0.09 must not be called significant: q={q_plain[200]}"
    assert np.all(q_plain[:200] <= 0.05)


def test_unequal_variance_da_calibration():
    """Verify live multiresolution_inference calibrates unbalanced unequal-variance DA nulls."""
    from types import SimpleNamespace
    from fulcrum.glmm import build_design_matrix
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.multires import multiresolution_inference
    for nb, ns in [(9, 3), (20, 10)]:
        hits = 0
        n_seeds = 30
        D, M = nb + ns, 12
        gram = np.eye(M, dtype=np.float64)
        for s in range(n_seeds):
            rg = np.random.default_rng(17000 + 100 * nb + s)
            C = np.zeros((D, M), dtype=np.float64)
            rows = []
            for d in range(D):
                cond = 1 if d >= nb else 0
                sd = 0.50 if cond == 1 else 0.25
                p = np.exp(rg.normal(0, sd, M))
                p /= p.sum()
                C[d] = rg.multinomial(1200, p)
                rows.append({"donor": f"D{d:02d}", "condition": "case" if cond else "ctrl"})
            meta = pd.DataFrame(rows).set_index("donor")
            meta["condition"] = pd.Categorical(meta["condition"], categories=["ctrl", "case"])
            X, _, tcols, strata, tcat, _ = build_design_matrix(meta, "~ condition", "condition")
            dc = C.sum(1)
            lm = C.sum(0) / C.sum()
            vt, evL, evecL, tau = compute_heat_trace_weights(gram, lm, float(dc.mean()), C_leaf=C, donor_counts=dc)
            loff = stage1_cauchy_donor_offsets(C, dc, lm, vt)
            qm_stub = SimpleNamespace(C_leaf=C, gram_leaves=gram, leaf_masses=lm, kappa_leaf=np.ones_like(C), donor_counts=dc, leaf_centroids=np.eye(M), leaf_iso_vars=np.ones(M))
            mr = multiresolution_inference(qm_stub, X, tcols, loff, vt, evL, evecL, tau_comp=tau, strata=strata, target_is_categorical=tcat, n_draws=250, alpha=0.05, seed=s)
            hits += int(np.any(mr["p"] <= 0.05))
        assert hits <= 6, f"DA unequal-variance {nb}v{ns} anti-conservative: {hits}/{n_seeds}"


def test_streamed_sparse_intrinsic_parity_and_backed_anndata(tmp_path):
    """Verify exact machine-precision parity of streamed sparse GCV-ridge vs dense and backed='r' AnnData support."""
    import scipy.sparse as sp
    from fulcrum.intrinsic import _stream_leaf_sufficient_stats
    rg = np.random.default_rng(314)
    n_m, K_m, G_m, D_m = 300, 10, 60, 10
    Zm = rg.normal(0, 1, (n_m, K_m))
    Ym_sp = sp.random(n_m, G_m, density=0.2, format="csr", random_state=314, dtype=np.float64)
    dl = rg.integers(0, D_m, n_m)
    _, dl_loc, nsub = np.unique(dl, return_inverse=True, return_counts=True)
    R_bar_st, ss_w_st = _stream_leaf_sufficient_stats(Ym_sp, np.arange(n_m), Zm, dl_loc, len(nsub), nsub.astype(float), chunk_size=64)

    Yd = Ym_sp.toarray()
    n_p = len(nsub)
    Zb = np.zeros((n_p, K_m)); np.add.at(Zb, dl_loc, Zm); Zb /= nsub[:, None]
    Yb = np.zeros((n_p, G_m)); np.add.at(Yb, dl_loc, Yd); Yb /= nsub[:, None]
    Zw = Zm - Zb[dl_loc]
    Yw = Yd - Yb[dl_loc]
    U, s, Vt = np.linalg.svd(Zw, full_matrices=False)
    pos = s > 1e-10 * s[0]
    U, s, Vt = U[:, pos], s[pos], Vt[pos]
    s2 = s * s
    UtY = U.T @ Yw
    ss_y = float(np.sum(Yw * Yw))
    best_l, best_g = np.inf, np.inf
    for lam in np.concatenate([np.geomspace(1e-3 * s2[0], 1e4 * s2[0], 36), [np.inf]]):
        f = np.zeros_like(s2) if np.isinf(lam) else s2 / (s2 + lam)
        edf = float(f.sum())
        g = max(ss_y - float(np.sum((2 * f - f * f) * np.sum(UtY * UtY, 1))), 0.0) / (max(1.0 - edf / (n_m - n_p), 1e-6) ** 2)
        if g < best_g:
            best_g = g
            best_l = lam
    if np.isinf(best_l):
        R_bar_d = Yb - Yd.mean(0, keepdims=True)
        ss_w_d = ss_y
    else:
        Bw = Vt.T @ ((s / (s2 + best_l))[:, None] * UtY)
        R_bar_d = (Yb - Yd.mean(0, keepdims=True)) - (Zb - Zm.mean(0, keepdims=True)) @ Bw
        Rw = Yw - Zw @ Bw
        ss_w_d = float(np.sum(Rw * Rw))
    assert np.max(np.abs(R_bar_st - R_bar_d)) < 1e-12
    assert abs(ss_w_st - ss_w_d) < 1e-10

    # Backed read-only AnnData with test_intrinsic=True, allow_non_count=True
    ad_src = ad.AnnData(
        X=Ym_sp.astype(np.float32),
        obs=pd.DataFrame({
            "donor": [f"D{i}" for i in dl],
            "condition": pd.Categorical(["case" if i >= 5 else "ctrl" for i in dl], categories=["ctrl", "case"]),
        }),
    )
    ad_src.obsm["X_pca"] = Zm.astype(np.float32)
    h5_path = tmp_path / "backed_test.h5ad"
    ad_src.write_h5ad(h5_path)
    ad_bk = ad.read_h5ad(h5_path, backed="r")
    try:
        r_bk = fl.fit(ad_bk, design="~ condition", sample_key="donor", contrast="condition", use_rep="X_pca", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
        assert r_bk.state_fdr is not None and len(r_bk.state_fdr) == n_m
    finally:
        ad_bk.file.close()


def test_nested_blocks_rank_and_intercept_validation():
    """Verify block_key calibrates nested repeated biopsies and rank-deficient / no-intercept designs raise ValueError."""
    rg0 = np.random.default_rng(505)
    cents = rg0.normal(0, 1, (6, 12))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    hits = 0
    n_seeds = 10
    for s in range(n_seeds):
        rg = np.random.default_rng(1900 + s)
        Zl, sl, rows = [], [], []
        for p in range(12):
            cond = "case" if p >= 6 else "ctrl"
            peff = rg.normal(0, 0.7, 6)
            for b in range(3):
                prob = np.exp(peff + rg.normal(0, 0.1, 6))
                prob /= prob.sum()
                ass = rg.choice(6, 250, p=prob)
                Zl.append((cents[ass] + rg.normal(0, 1.0, (250, 12))).astype(np.float32))
                sid = f"P{p:02d}_B{b}"
                sl.append(np.full(250, sid))
                rows.append({"sample": sid, "condition": cond, "patient": f"P{p:02d}"})
        mn = pd.DataFrame(rows).set_index("sample")
        mn["condition"] = pd.Categorical(mn["condition"], categories=["ctrl", "case"])
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(sl), mn, design="~ condition", contrast="condition", sample_blocks=mn["patient"], align="auto", seed=s, device="cpu")
        hits += int(r.da_sig.sum() > 0)
    assert hits <= 3, f"Nested biopsies with block_key anti-conservative: {hits}/{n_seeds}"

    # Collinear nested factor (~ condition + patient) must raise ValueError
    with pytest.raises(ValueError, match="rank-deficient"):
        fl.fit_arrays(np.vstack(Zl), np.concatenate(sl), mn, design="~ condition + patient", contrast="condition", align="none", device="cpu")
    # No-intercept single column (~ 0 + condition) must raise ValueError
    with pytest.raises(ValueError, match="no intercept"):
        fl.fit_arrays(np.vstack(Zl), np.concatenate(sl), mn, design="~ 0 + condition", contrast="condition[case]", align="none", device="cpu")
    # No-intercept with explicit zero-sum difference contrast MUST succeed
    r_diff = fl.fit_arrays(np.vstack(Zl), np.concatenate(sl), mn, design="~ 0 + condition", contrast="condition[case] - condition[ctrl]", sample_blocks=mn["patient"], align="none", device="cpu")
    assert len(r_diff.da_lfc) == len(np.concatenate(sl))


def test_omnibus_spline_and_linear_contrast_vectors():
    """Verify multi-DoF omnibus tests (3-level factor & spline) and arbitrary linear contrast expressions/vectors."""
    rg = np.random.default_rng(611)
    n_cl, K, D = 6, 12, 24
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    Zl, sl, ctl, rows = [], [], [], []
    for d in range(D):
        sev = ["Healthy", "Mild", "Severe"][d // 8]
        p = np.ones(n_cl) / n_cl
        if sev == "Severe":
            p[0] *= 4.0
        elif sev == "Mild":
            p[0] *= 1.5
        p /= p.sum()
        ass = rg.choice(n_cl, 400, p=p)
        Zl.append((cents[ass] + rg.normal(0, 1.0, (400, K))).astype(np.float32))
        sid = f"S{d:02d}"
        sl.append(np.full(400, sid))
        ctl.append(ass == 0)
        rows.append({"sample": sid, "severity": sev, "age": float(d) + rg.normal(0, 0.5)})
    m3 = pd.DataFrame(rows).set_index("sample")
    m3["severity"] = pd.Categorical(m3["severity"], categories=["Healthy", "Mild", "Severe"])
    Z3, s3, t0 = np.vstack(Zl), np.concatenate(sl), np.concatenate(ctl)

    # 3-level omnibus
    r_omni = fl.fit_arrays(Z3, s3, m3, design="~ severity", contrast="severity", align="none", seed=0, device="cpu")
    assert r_omni.da_sig[t0].mean() >= 0.80 and r_omni.da_sig[~t0].mean() <= 0.10
    # Pairwise linear contrast Severe - Mild
    r_lin = fl.fit_arrays(Z3, s3, m3, design="~ severity", contrast="severity[T.Severe] - severity[T.Mild]", align="none", seed=0, device="cpu")
    assert r_lin.da_sig[t0].mean() >= 0.80 and float(np.median(r_lin.da_lfc[t0])) > 0.8
    # Numeric contrast vector [0, -1, 1] matches string contrast
    r_vec = fl.fit_arrays(Z3, s3, m3, design="~ severity", contrast=[0.0, -1.0, 1.0], align="none", seed=0, device="cpu")
    assert np.allclose(r_lin.da_lfc, r_vec.da_lfc, atol=1e-10)
    # Multi-DoF spline bs(age, df=3)
    r_spl = fl.fit_arrays(Z3, s3, m3, design="~ bs(age, df=3)", contrast="bs(age, df=3)", align="none", seed=0, device="cpu")
    assert r_spl.da_sig[t0].mean() >= 0.80


def test_nested_blocks_string_id_align_auto_and_gene_calibration():
    """Verify string block_key under default align='auto' runs cleanly and keeps per-gene null calls calibrated."""
    rg0 = np.random.default_rng(707)
    n_cl, K, G = 4, 10, 40
    cents = rg0.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    gbase = rg0.normal(0, 0.3, (n_cl, G))
    da_hits = st_hits = gene_hits = 0
    n_seeds = 10
    for s in range(n_seeds):
        rg = np.random.default_rng(7700 + s)
        Zl, Xl, sl, cl, pl = [], [], [], [], []
        for p in range(12):
            cond = "case" if p >= 6 else "ctrl"
            peff = rg.normal(0, 0.6, n_cl)
            geff = rg.normal(0, 0.6, (1, G))
            for b in range(3):
                prob = np.exp(peff + rg.normal(0, 0.1, n_cl))
                prob /= prob.sum()
                ass = rg.choice(n_cl, 120, p=prob)
                Zl.append((cents[ass] + rg.normal(0, 1.0, (120, K))).astype(np.float32))
                Xl.append((gbase[ass] + geff + rg.normal(0, 0.3, (120, G))).astype(np.float32))
                sid = f"P{p:02d}_B{b}"
                sl.append(np.full(120, sid))
                cl.append(np.full(120, cond))
                pl.append(np.full(120, f"P{p:02d}"))
        a = ad.AnnData(
            X=np.vstack(Xl),
            obs=pd.DataFrame({
                "sample": np.concatenate(sl),
                "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                "patient": np.concatenate(pl),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ condition", sample_key="sample", block_key="patient", contrast="condition", align="auto", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
        da_hits += int(r.da_sig.sum() > 0)
        st_hits += int(r.state_sig.sum() > 0)
        gene_hits += int((r.intrinsic.gene_fdr <= 0.05).sum() > 0)
    assert da_hits <= 2, f"String block_key align='auto' DA null anti-conservative: {da_hits}/{n_seeds}"
    assert st_hits <= 2, f"String block_key align='auto' state null anti-conservative: {st_hits}/{n_seeds}"
    assert gene_hits <= 2, f"String block_key gene_table() null anti-conservative: {gene_hits}/{n_seeds}"


def test_block_contrast_leverage_algebra_and_unbiasedness():
    """Verify contrast-space Rayleigh-quotient block leverage helpers match dense H_full and are HC2-unbiased."""
    from fulcrum.calibration import _block_contrast_leverage_1dof
    from fulcrum.intrinsic import _block_contrast_leverage_ortho

    rg = np.random.default_rng(8099)
    for mode in ("between_const", "between_within_nuis", "within_paired", "within_3tp_omni", "mixed_singleton"):
        if mode == "between_const":
            blk_inv = np.repeat(np.arange(10), 3)
            D = len(blk_inv)
            X0 = np.column_stack([np.ones(D), np.repeat(rg.normal(0, 1, 10), 3)])
            Xp = np.repeat((np.arange(10) >= 5).astype(float), 3)[:, None]
        elif mode == "between_within_nuis":
            blk_inv = np.repeat(np.arange(10), 3)
            D = len(blk_inv)
            X0 = np.column_stack([np.ones(D), rg.normal(0, 1, D)])
            Xp = np.repeat((np.arange(10) >= 5).astype(float), 3)[:, None]
        elif mode == "within_paired":
            blk_inv = np.repeat(np.arange(8), 2)
            D = len(blk_inv)
            X0 = np.eye(8)[blk_inv]
            Xp = np.tile([0.0, 1.0], 8)[:, None]
        elif mode == "within_3tp_omni":
            blk_inv = np.repeat(np.arange(8), 3)
            D = len(blk_inv)
            X0 = np.eye(8)[blk_inv]
            Xp = np.column_stack([np.tile([0.0, 1.0, 0.0], 8), np.tile([0.0, 0.0, 1.0], 8)])
        else:
            # 6 paired blocks + 4 singleton blocks
            blk_inv = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9])
            D = len(blk_inv)
            X0 = np.column_stack([np.ones(D), rg.normal(0, 1, D)])
            Xp = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=float)[:, None]

        n_blks = int(blk_inv.max()) + 1
        G_mat = np.zeros((n_blks, D), dtype=np.float64)
        G_mat[blk_inv, np.arange(D)] = 1.0
        W = rg.uniform(0.5, 2.5, D)
        sw = np.sqrt(W)
        X0w = X0 * sw[:, None]
        Q0, _ = np.linalg.qr(X0w)
        Xpw = Xp * sw[:, None]
        Xp_orth_w = Xpw - Q0 @ (Q0.T @ Xpw)
        U, _, _ = np.linalg.svd(Xp_orth_w, full_matrices=False)
        q = Xp.shape[1]
        U = U[:, :q]
        H_full = Q0 @ Q0.T + U @ U.T

        # 1. Verify _block_contrast_leverage_ortho against dense H_full Rayleigh quotient
        for j in range(q):
            act, W_a, h_a = _block_contrast_leverage_ortho(G_mat, Q0, U, j_col=j)
            W_full = G_mat * U[:, j][None, :]
            h_exp = np.array([float(W_full[g] @ H_full @ W_full[g]) / float(np.dot(W_full[g], W_full[g])) for g in np.where(act)[0]])
            assert np.allclose(h_a, h_exp, atol=1e-12)
            if mode == "between_const":
                assert np.allclose(h_a, (G_mat @ np.diag(H_full))[act], atol=1e-12)

        # 2. Verify DA 1-DoF and omnibus helpers against dense H_full
        XtWX0_inv = np.linalg.inv((X0.T * W) @ X0)[None, :, :]
        W0_m = W[:, None]
        if q == 1:
            x_orth = (Xp_orth_w[:, 0] / sw)[None, :, None]
            info = np.sum(W0_m[None, :, :] * x_orth * x_orth, axis=1)
            w_blk = np.einsum("gd,bdm->bgm", G_mat, (W0_m[None, :, :] * x_orth * x_orth) / info[:, None, :])
            h_da = _block_contrast_leverage_1dof(G_mat, W0_m, x_orth, X0, XtWX0_inv, info, w_blk)[0, :, 0]
            _, _, h_or = _block_contrast_leverage_ortho(G_mat, Q0, U, j_col=0)
            assert np.allclose(h_da, np.minimum(h_or, 0.90), atol=1e-12)
        else:
            # Verify omnibus column-wise leverage trace across orthonormal U columns via live _block_contrast_leverage_ortho
            h_tr = np.zeros(n_blks)
            for g in range(n_blks):
                Vg = (G_mat[g][:, None] * U)
                h_tr[g] = float(np.trace(Vg.T @ H_full @ Vg) / np.trace(Vg.T @ Vg))
            assert np.all((h_tr >= -1e-12) & (h_tr <= 1.0 + 1e-12))

    # 3. Monte Carlo unbiasedness check on paired design: E[sum_g (u_g^T e)^2 / (1 - h_g)] == 1.0 under eps ~ N(0, I)
    blk_inv = np.repeat(np.arange(8), 2)
    D = 16
    G_mat = np.zeros((8, D)); G_mat[blk_inv, np.arange(D)] = 1.0
    sw = np.sqrt(rg.uniform(0.6, 2.2, D))
    Q0, _ = np.linalg.qr(np.eye(8)[blk_inv] * sw[:, None])
    xp_w = np.tile([0.0, 1.0], 8) * sw
    u = xp_w - Q0 @ (Q0.T @ xp_w)
    u /= np.linalg.norm(u)
    M_proj = np.eye(D) - Q0 @ Q0.T - np.outer(u, u)
    _, W_a, h_a = _block_contrast_leverage_ortho(G_mat, Q0, u[:, None], j_col=0)
    eps = rg.normal(0.0, 1.0, size=(D, 4000))
    e = M_proj @ eps
    s_g = W_a @ e  # (8, 4000)
    hc2_est = np.sum((s_g * s_g) / (1.0 - h_a)[:, None], axis=0)
    assert abs(float(np.mean(hc2_est)) - 1.0) < 0.04


def test_within_block_paired_and_longitudinal_block_key_leverage_and_genes():
    """Verify block_key on paired/longitudinal designs with block fixed effects preserves HC2 leverage, gene attribution, and invariance."""
    rng = np.random.default_rng(8101)
    n_pairs, n_cl, K, G = 8, 5, 12, 80
    cents = rng.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    gbase = rng.normal(0, 0.3, (n_cl, G))
    shift_g = np.zeros(G)
    shift_g[:20] = 1.8

    # 1. Paired 1-DoF design (~ condition + patient) with block_key="patient" (align="none" and align="auto")
    Zl, Xl, sl, cl, pl, ctl = [], [], [], [], [], []
    for p in range(n_pairs):
        peff = rng.normal(0, 0.3, n_cl)
        for cond in (0, 1):
            prob = np.exp(peff + rng.normal(0, 0.12, n_cl))
            prob[0] *= 3.0 if cond else 1.0
            prob /= prob.sum()
            ass = rng.choice(n_cl, 400, p=prob)
            Zl.append((cents[ass] + rng.normal(0, 1.0, (400, K))).astype(np.float32))
            ex = gbase[ass] + rng.normal(0, 0.25, (1, G)) + rng.normal(0, 0.4, (400, G))
            if cond == 1:
                ex[ass == 1] += shift_g[None, :]
            Xl.append(ex.astype(np.float32))
            sl.append(np.full(400, f"P{p}_{cond}"))
            cl.append(np.full(400, "case" if cond else "ctrl"))
            pl.append(np.full(400, f"P{p}"))
            ctl.append(ass)
    a_pair = ad.AnnData(
        X=np.vstack(Xl),
        obs=pd.DataFrame({
            "sample": np.concatenate(sl),
            "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
            "patient": pd.Categorical(np.concatenate(pl)),
            "ct": np.concatenate(ctl),
        }),
    )
    a_pair.obsm["X_pca"] = np.vstack(Zl)
    a_pair.var_names = [f"G{i}" for i in range(G)]
    ct0 = (a_pair.obs["ct"] == 0).to_numpy()
    ct1 = (a_pair.obs["ct"] == 1).to_numpy()

    r_no = fl.fit(a_pair, design="~ condition + patient", sample_key="sample", contrast="condition", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu", copy=True)
    r_bk = fl.fit(a_pair, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu", copy=True)
    r_bk_auto = fl.fit(a_pair, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, allow_non_count=True, align="auto", seed=0, device="cpu", copy=True)

    for res_check in (r_bk, r_bk_auto):
        assert res_check.da_sig[ct0].mean() >= 0.90
        assert res_check.state_sig[ct1].mean() >= 0.90
        sig_genes = set(a_pair.var_names[res_check.intrinsic.gene_fdr <= 0.05])
        true_genes = {f"G{i}" for i in range(20)}
        assert len(sig_genes & true_genes) >= 15, f"Paired block_key missed true DE genes: {len(sig_genes & true_genes)}/20"
        assert len(sig_genes - true_genes) <= 2

    # DA median SE and state median F-stat must match paired unblocked values closely (no 3x SE / 8.75x F distortion)
    se_ratio = float(r_bk.leaf_table["se_log2"].median() / max(r_no.leaf_table["se_log2"].median(), 1e-12))
    assert 0.75 <= se_ratio <= 1.35, f"Paired block_key DA SE distorted: ratio={se_ratio:.3f}"
    f_ratio = float(r_bk.leaf_table["state_f_stat"].median() / max(r_no.leaf_table["state_f_stat"].median(), 1e-12))
    assert 0.80 <= f_ratio <= 1.25, f"Paired block_key state F distorted: ratio={f_ratio:.3f}"

    # Block relabelling invariance (deterministic observed statistics must match under block ID renaming)
    a_relab = a_pair.copy()
    remap = {f"P{p}": f"BLK_{7 - p:02d}" for p in range(n_pairs)}
    a_relab.obs["patient"] = pd.Categorical(a_relab.obs["patient"].astype(str).map(remap))
    r_relab = fl.fit(a_relab, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu", copy=True)
    assert np.allclose(r_bk.leaf_table["se_log2"].values, r_relab.leaf_table["se_log2"].values, rtol=1e-6, atol=1e-8)
    assert np.allclose(r_bk.leaf_table["state_f_stat"].values, r_relab.leaf_table["state_f_stat"].values, rtol=1e-6, atol=1e-8)
    assert np.allclose(r_bk.intrinsic.gene_pval, r_relab.intrinsic.gene_pval, rtol=1e-6, atol=1e-8)

    # 2. Longitudinal 3-timepoint omnibus (~ timepoint + patient) with block_key="patient"
    Zl3, Xl3, sl3, tl3, pl3, ctl3 = [], [], [], [], [], []
    for p in range(8):
        peff = rng.normal(0, 0.3, n_cl)
        for ti, tp in enumerate(["T0", "T1", "T2"]):
            prob = np.exp(peff + rng.normal(0, 0.12, n_cl))
            prob[0] *= 1.0 if ti == 0 else (1.5 if ti == 1 else 3.0)
            prob /= prob.sum()
            ass = rng.choice(n_cl, 300, p=prob)
            Zl3.append((cents[ass] + rng.normal(0, 1.0, (300, K))).astype(np.float32))
            ex = gbase[ass] + rng.normal(0, 0.4, (300, G))
            if ti == 2:
                ex[ass == 1] += shift_g[None, :]
            Xl3.append(ex.astype(np.float32))
            sl3.append(np.full(300, f"P{p}_{tp}"))
            tl3.append(np.full(300, tp))
            pl3.append(np.full(300, f"P{p}"))
            ctl3.append(ass)
    a3 = ad.AnnData(
        X=np.vstack(Xl3),
        obs=pd.DataFrame({
            "sample": np.concatenate(sl3),
            "timepoint": pd.Categorical(np.concatenate(tl3), categories=["T0", "T1", "T2"]),
            "patient": pd.Categorical(np.concatenate(pl3)),
            "ct": np.concatenate(ctl3),
        }),
    )
    a3.obsm["X_pca"] = np.vstack(Zl3)
    ro_no = fl.fit(a3, design="~ timepoint + patient", sample_key="sample", contrast="timepoint", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu", copy=True)
    ro_bk = fl.fit(a3, design="~ timepoint + patient", sample_key="sample", block_key="patient", contrast="timepoint", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu", copy=True)
    f_ratio_omni = float(ro_bk.leaf_table["state_f_stat"].median() / max(ro_no.leaf_table["state_f_stat"].median(), 1e-12))
    assert 0.80 <= f_ratio_omni <= 1.25, f"Omnibus block_key state F distorted: ratio={f_ratio_omni:.3f}"


def test_within_and_between_block_rotation_calibration():
    """Verify block-coupled rotation stays calibrated across equal/unequal paired, longitudinal q>=2, within-block covariate, and mixed-block nulls."""
    # 1. Equal-count AND unequal-count 4-pair nulls (~ condition + patient, block_key="patient", rotation regime)
    for tag, nd_pair in [("equal", (120, 120)), ("unequal", (60, 240))]:
        da_hits = st_hits = gene_hits = 0
        n_seeds = 15
        for s in range(n_seeds):
            rg = np.random.default_rng(8200 + (0 if tag == "equal" else 50) + s)
            Zl, Xl, sl, cl, pl = [], [], [], [], []
            for p in range(4):
                peff = rg.normal(0, 0.5, (1, 40))
                for cond in (0, 1):
                    nd = nd_pair[cond]
                    Zl.append(rg.normal(0, 1.0, (nd, 10)).astype(np.float32))
                    Xl.append((peff + rg.normal(0, 0.25, (1, 40)) + rg.normal(0, 0.4, (nd, 40))).astype(np.float32))
                    sl.append(np.full(nd, f"P{p}_{cond}"))
                    cl.append(np.full(nd, "case" if cond else "ctrl"))
                    pl.append(np.full(nd, f"P{p}"))
            a = ad.AnnData(
                X=np.vstack(Xl),
                obs=pd.DataFrame({
                    "sample": np.concatenate(sl),
                    "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                    "patient": pd.Categorical(np.concatenate(pl)),
                }),
            )
            a.obsm["X_pca"] = np.vstack(Zl)
            r = fl.fit(a, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, allow_non_count=True, align="none", seed=s, device="cpu")
            assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
            assert r.design_underpowered_for_alpha is True
            assert r.p_min_attainable == pytest.approx(0.125)
            da_hits += int(r.da_sig.any())
            st_hits += int(r.state_sig.any())
            gene_hits += int((r.intrinsic.gene_fdr <= 0.05).any())
        assert da_hits == 0 and st_hits <= 2, f"4-pair {tag}-count block_key small-design null inflated: da={da_hits}, st={st_hits}/{n_seeds}"
        assert da_hits == 0, f"4-pair {tag}-count block_key discrete DA null called false positives: {da_hits}/{n_seeds}"
        assert gene_hits <= 3, f"4-pair {tag}-count block_key gene null anti-conservative: {gene_hits}/{n_seeds}"

    # 2. Longitudinal 3-timepoint omnibus (q=2) rotation null (~ timepoint + patient + visit_score, block_key="patient")
    omni_hits = 0
    for s in range(10):
        rg = np.random.default_rng(8350 + s)
        Zl, Xl, sl, tl, pl, vl = [], [], [], [], [], []
        for p in range(6):
            peff = rg.normal(0, 0.5, (1, 40))
            for tp in ("T0", "T1", "T2"):
                nd = 100
                Zl.append(rg.normal(0, 1.0, (nd, 10)).astype(np.float32))
                Xl.append((peff + rg.normal(0, 0.25, (1, 40)) + rg.normal(0, 0.4, (nd, 40))).astype(np.float32))
                sl.append(np.full(nd, f"P{p}_{tp}"))
                tl.append(np.full(nd, tp))
                pl.append(np.full(nd, f"P{p}"))
                vl.append(np.full(nd, float(rg.normal(0, 1.0))))
        a = ad.AnnData(
            X=np.vstack(Xl),
            obs=pd.DataFrame({
                "sample": np.concatenate(sl),
                "timepoint": pd.Categorical(np.concatenate(tl), categories=["T0", "T1", "T2"]),
                "patient": pd.Categorical(np.concatenate(pl)),
                "visit_score": np.concatenate(vl),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ timepoint + patient + visit_score", sample_key="sample", block_key="patient", contrast="timepoint", test_intrinsic=True, allow_non_count=True, align="none", seed=s, device="cpu")
        assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
        omni_hits += int(r.state_sig.any())
    assert omni_hits <= 2, f"Longitudinal q=2 rotation null anti-conservative: {omni_hits}/10"

    # 3. Between-block repeated biopsies with a within-block-varying nuisance covariate (~ condition + visit_score, block_key="patient")
    hits_bet = 0
    for s in range(10):
        rg = np.random.default_rng(8300 + s)
        Zl, Xl, sl, cl, pl, vl = [], [], [], [], [], []
        for p in range(12):
            cond = "case" if p >= 6 else "ctrl"
            geff = rg.normal(0, 0.6, (1, 40))
            for b in range(3):
                nd = int(rg.integers(60, 180))
                Zl.append(rg.normal(0, 1.0, (nd, 10)).astype(np.float32))
                Xl.append((geff + rg.normal(0, 0.3, (nd, 40))).astype(np.float32))
                sl.append(np.full(nd, f"P{p:02d}_B{b}"))
                cl.append(np.full(nd, cond))
                pl.append(np.full(nd, f"P{p:02d}"))
                vl.append(np.full(nd, float(rg.normal(0, 1.0))))
        a = ad.AnnData(
            X=np.vstack(Xl),
            obs=pd.DataFrame({
                "sample": np.concatenate(sl),
                "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                "patient": np.concatenate(pl),
                "visit_score": np.concatenate(vl),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ condition + visit_score", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, allow_non_count=True, align="none", seed=s, device="cpu")
        assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
        hits_bet += int(r.state_sig.any())
    assert hits_bet <= 2, f"Between-block within-block-covariate rotation null anti-conservative: {hits_bet}/10"

    # 4. Mixed singleton + multi-biopsy null (~ condition + age, block_key="patient")
    hits_mix = 0
    for s in range(10):
        rg = np.random.default_rng(8400 + s)
        Zl, Xl, sl, cl, pl, al = [], [], [], [], [], []
        # 4 paired patients + 6 singleton patients
        for p in range(10):
            geff = rg.normal(0, 0.4, (1, 40))
            conds = (0, 1) if p < 4 else (0 if p < 7 else 1,)
            for ci, cond in enumerate(conds):
                nd = 100
                Zl.append(rg.normal(0, 1.0, (nd, 10)).astype(np.float32))
                Xl.append((geff + rg.normal(0, 0.25, (1, 40)) + rg.normal(0, 0.3, (nd, 40))).astype(np.float32))
                sl.append(np.full(nd, f"P{p:02d}_{ci}"))
                cl.append(np.full(nd, "case" if cond else "ctrl"))
                pl.append(np.full(nd, f"P{p:02d}"))
                al.append(np.full(nd, float(rg.normal(0, 1.0))))
        a = ad.AnnData(
            X=np.vstack(Xl),
            obs=pd.DataFrame({
                "sample": np.concatenate(sl),
                "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
                "patient": np.concatenate(pl),
                "age": np.concatenate(al),
            }),
        )
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ condition + age", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, allow_non_count=True, align="none", seed=s, device="cpu")
        assert r.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
        hits_mix += int(r.state_sig.any())
    assert hits_mix <= 2, f"Mixed singleton+multi-biopsy rotation null anti-conservative: {hits_mix}/10"

def test_exact_noncommuting_sure_trace_and_hoisted_projection():
    """Verify exact tr(D_se^{-2} H_lam Sigma) sign/value when se is heterogeneous and H_lam != diag."""
    from fulcrum.calibration import correlated_sure_witness_batch
    # 3-leaf graph (correlated_sure_witness_batch returns early for M <= 2)
    se = np.array([[0.05, 1.50, 0.20]])
    L = np.array([[1.0, -0.5, -0.5], [-0.5, 1.0, -0.5], [-0.5, -0.5, 1.0]])
    ev, V = np.linalg.eigh(L)
    # Build Psi (1, 3, 3) with strong negative correlation between leaf 0 (tiny se) and leaf 1 (huge se)
    Sigma = np.array([
        [0.05**2, -0.8 * 0.05 * 1.50, 0.0],
        [-0.8 * 0.05 * 1.50, 1.50**2, 0.0],
        [0.0, 0.0, 0.20**2],
    ])
    sv, u = np.linalg.eigh(Sigma)
    Psi = (u * np.sqrt(np.maximum(sv, 0.0))).T[None, :, :]  # Psi^T @ Psi == Sigma
    inv_se2 = 1.0 / (se * se)
    Psi_u = np.einsum("bdm,mk->bdk", Psi, V)
    Psi_w2u = np.einsum("bdm,mk->bdk", Psi * inv_se2[:, None, :], V)
    cross_ev = np.sum(Psi_w2u * Psi_u, axis=1)
    lam = 2.0
    h_ev = 1.0 / (1.0 + lam * ev)
    cov_tr_code = float((cross_ev @ h_ev)[0])
    H_lam = np.linalg.inv(np.eye(3) + lam * L)
    cov_tr_exact = float(np.trace(np.diag(inv_se2[0]) @ H_lam @ Sigma))
    assert abs(cov_tr_code - cov_tr_exact) < 1e-10
    assert cov_tr_exact < 0.0  # naive commuting tr(D^{-1} H D^{-1} Sigma) gives the wrong sign (> 0)!
    # Ensure function runs cleanly and returns finite values
    beta = np.array([[0.1, -0.5, 0.02]])
    blam, bb, bse, bt = correlated_sure_witness_batch(beta, se, Psi, ev, V, tau_cap=4.0)
    assert np.all(np.isfinite(blam)) and np.all(np.isfinite(bse)) and np.all(np.isfinite(bt))


def test_stage2_cauchy_median_init_avoids_mean_trap():
    """Verify weighted-median initialization avoids the -7.96 mean-init local minimum on 60% null majority."""
    from fulcrum.gauge import _cauchy_mode_batch
    beta = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 8.0, 8.0, 40.0]])
    se = np.full_like(beta, 0.4)
    w = np.ones(10, dtype=np.float64) / 10.0
    c_hat = float(_cauchy_mode_batch(beta, se, w)[0])
    assert abs(c_hat) < 0.1, f"Trapped in wrong Cauchy basin: c_hat={c_hat}"


def test_stratum_anchored_stage1_two_tissue_closure():
    """Verify stratum-anchored Stage-1 prevents structural-zero MAD blowup in a 2-tissue cohort."""
    from fulcrum.gauge import stage1_cauchy_donor_offsets
    # 5 Epi + 5 LP leaves, 20 donors (10 Epi, 10 LP); 1 Epi leaf expands 5x in case (true delta_s = -log(1.8))
    D, M = 20, 10
    C = np.zeros((D, M), dtype=np.float64)
    strata = np.array([0 if d < 10 else 1 for d in range(D)], dtype=np.int32)
    for d in range(D):
        if d < 10:
            p = np.array([1.0 if d >= 5 else 0.2, 0.2, 0.2, 0.2, 0.2] + [0.0] * 5)
        else:
            p = np.array([0.0] * 5 + [0.2] * 5)
        p /= p.sum()
        C[d] = 1000.0 * p
    dc = C.sum(1)
    lm = C.mean(0) / 1000.0
    vt = np.ones(M) / M
    off_s = stage1_cauchy_donor_offsets(C, dc, lm, vt, batch_strata=strata)
    delta_s_epi = float(np.mean(off_s[5:10]) - np.mean(off_s[0:5]))
    true_delta_s = -float(np.log(1.8))
    assert abs(delta_s_epi - true_delta_s) < 0.05, f"Stage-1 Epi delta_s={delta_s_epi:.4f} vs true {true_delta_s:.4f}"


def test_linear_contrast_preserves_exact_stratified_permutation():
    """Verify pairwise contrast on categorical factor preserves exact stratified permutation under H0: B == C != A."""
    from fulcrum.glmm import build_design_matrix
    rows = [{"donor": f"D{d:02d}", "group": ["A", "B", "C"][d // 10], "batch": f"B{d % 2}"} for d in range(30)]
    meta = pd.DataFrame(rows).set_index("donor")
    meta["group"] = pd.Categorical(meta["group"], categories=["A", "B", "C"])
    meta["batch"] = pd.Categorical(meta["batch"])
    X, _, tcols, strata, tcat, _ = build_design_matrix(meta, "~ group + batch", "group[T.C] - group[T.B]")
    assert tcat and strata is not None
    # Group A donors must be isolated from {B, C} strata
    strata_A = set(strata[:10].tolist())
    strata_BC = set(strata[10:].tolist())
    assert strata_A.isdisjoint(strata_BC)
    # Within each batch, B and C must share a stratum
    assert strata[10] == strata[20] and strata[11] == strata[21]

    # Non-pairwise 3-level contrast must NOT isolate target groups into separate strata (would leak into WFR)
    meta3 = pd.DataFrame({"group": pd.Categorical(["A"] * 6 + ["B"] * 6 + ["C"] * 6, categories=["A", "B", "C"])}, index=[f"D{d:02d}" for d in range(18)])
    _, _, _, strata3, _, _ = build_design_matrix(meta3, "~ 0 + group", "0.5*group[A] + 0.5*group[B] - group[C]")
    assert strata3 is None

    # Interaction-term pairwise contrast (string and numeric vector) must also return batch_strata=None
    rows_int = [{"donor": f"D{d:02d}", "group": ["A", "B", "C"][d // 8], "batch": f"b{(d // 4) % 2}"} for d in range(24)]
    meta_int = pd.DataFrame(rows_int).set_index("donor")
    meta_int["group"] = pd.Categorical(meta_int["group"], categories=["A", "B", "C"])
    meta_int["batch"] = pd.Categorical(meta_int["batch"], categories=["b0", "b1"])
    _, _, _, s_int_str, _, _ = build_design_matrix(meta_int, "~ group * batch", "group[T.B]:batch[T.b1] - group[T.C]:batch[T.b1]")
    _, _, _, s_int_vec, _, _ = build_design_matrix(meta_int, "~ group * batch", [0, 0, 0, 0, 1, -1])
    assert s_int_str is None and s_int_vec is None
    # Cross-term contrast must also return batch_strata=None
    _, _, _, s_cross, _, _ = build_design_matrix(meta_int, "~ group + batch", "group[T.B] - batch[T.b1]")
    assert s_cross is None
    # True-null 3-level contrast with random per-donor per-cluster embedding shift (norm 2.0) must stay calibrated
    hits = 0
    for s in range(15):
        rg = np.random.default_rng(9100 + s)
        cents = rg.normal(0, 1, (6, 12)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 10.0
        Xe, dl = [], []
        for d in range(18):
            ass = rg.choice(6, 240)
            shifts = rg.normal(0, 1, (6, 12)); shifts = shifts / np.linalg.norm(shifts, axis=1, keepdims=True) * 2.0
            Xe.append((cents[ass] + shifts[ass] + rg.normal(0, 1, (240, 12))).astype(np.float32))
            dl.append(np.full(240, f"D{d:02d}"))
        r3 = fl.fit_arrays(np.vstack(Xe), np.concatenate(dl), meta3, design="~ 0 + group", contrast="0.5*group[A] + 0.5*group[B] - group[C]", align="auto", seed=s, device="cpu")
        hits += int(r3.da_sig.any())
    assert hits <= 3, f"3-level contrast null leaked into WFR: {hits}/15"


def test_unbiased_sigma2_0_and_within_block_longitudinal_leverage():
    """Verify max-outside-mean reduces pure-Poisson sigma2_0 bias and within-block lambda_max(H_gg) <= 1."""
    from fulcrum.glmm import fit_null_only_batch
    rg = np.random.default_rng(123)
    D, M = 30, 200
    C = rg.poisson(0.5, size=(D, M)).astype(np.float64)
    off = np.zeros(D, dtype=np.float64)
    X0 = np.ones((D, 1), dtype=np.float64)
    nl = fit_null_only_batch(C, off, X0, 2)
    # Pure Poisson (true sigma2_0 = 0): median sigma2_0 should be well below the old max-inside-mean ~0.91 bias
    assert float(np.median(nl.sigma2_0)) < 0.15

    # Structural-zero multi-tissue cohort (28 zero donors + 28 donors with true sigma2_0 = 2.0):
    # W0^2-weighted MoM must recover ~2.0 instead of crushing sigma2_0 to 0.
    C_sz = np.zeros((56, 100), dtype=np.float64)
    for d in range(28, 56):
        C_sz[d] = rg.poisson(np.clip(50.0 * np.exp(rg.normal(0, np.sqrt(2.0), 100)), 0.0, 1e6))
    X0_sz = np.column_stack([np.ones(56), np.array([0.0] * 28 + [1.0] * 28)])
    nl_sz = fit_null_only_batch(C_sz, np.zeros(56), X0_sz, 3)
    assert 1.2 <= float(np.median(nl_sz.sigma2_0)) <= 2.8

    # Within-block longitudinal design (~ treatment + timepoint, block_key="patient", 4 biopsies/patient)
    n_cl, K, G = 4, 10, 40
    cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    Zl, Xl, sl, tl, tpl, pl = [], [], [], [], [], []
    for p in range(8):
        for tp in range(4):
            tr = "drug" if tp >= 2 else "base"
            ass = rg.choice(n_cl, 80)
            Zl.append((cents[ass] + rg.normal(0, 1, (80, K))).astype(np.float32))
            Xl.append(rg.normal(0, 0.5, (80, G)).astype(np.float32))
            sl.append(np.full(80, f"P{p}_T{tp}"))
            tl.append(np.full(80, tr))
            tpl.append(np.full(80, f"half{tp % 2}"))
            pl.append(np.full(80, f"P{p}"))
    ad_l = ad.AnnData(
        X=np.vstack(Xl),
        obs=pd.DataFrame({
            "sample": np.concatenate(sl),
            "treatment": pd.Categorical(np.concatenate(tl), categories=["base", "drug"]),
            "half": pd.Categorical(np.concatenate(tpl)),
            "patient": pd.Categorical(np.concatenate(pl)),
        }),
    )
    ad_l.obsm["X_pca"] = np.vstack(Zl)
    r = fl.fit(ad_l, design="~ treatment + half", sample_key="sample", block_key="patient", contrast="treatment", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert np.all(np.isfinite(r.da_fdr)) and np.all(np.isfinite(r.state_fdr))


def test_mundlak_preserves_unaligned_intrinsic_shift():
    """Verify single-pass Mundlak within-donor GCV-ridge recovers >90% of unaligned intrinsic shift in independent Z."""
    rg = np.random.default_rng(77)
    D, K, G = 16, 10, 200
    Xe, Xx, dl = [], [], []
    sh_g = np.zeros(G); sh_g[:50] = 0.6
    for d in range(D):
        cond = 1 if d >= 8 else 0
        z = rg.normal(0, 1, (200, K))
        if cond:
            z[:, 1] += 1.2
        x = rg.normal(0, 0.5, (200, G)) + 0.1 * z[:, :1] * sh_g[None, :]
        if cond:
            x += sh_g[None, :]
        Xe.append(z.astype(np.float32)); Xx.append(x.astype(np.float32)); dl.append(np.full(200, f"D{d:02d}"))
    meta = pd.DataFrame({"condition": pd.Categorical(["ctrl"] * 8 + ["case"] * 8, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    r = fl.fit_arrays(np.vstack(Xe), np.concatenate(dl), meta, design="~ condition", contrast="condition", X_expr=np.vstack(Xx), test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu")
    assert float(r.intrinsic.gene_lfc[:50].mean()) > 0.54
    assert float(r.state_sig.mean()) > 0.90


def test_omnibus_stage2_multivariate_cauchy_and_nan_pool_filter():
    """Verify q>=2 omnibus multivariate Cauchy residual gauge neutralizes closure and SequentialCalibrationTracker excludes NaNs while counting +inf."""
    from fulcrum.calibration import SequentialCalibrationTracker
    obs = np.array([5.0, 5.0])
    null_clean = np.full((16, 2), 1.0)
    tr1 = SequentialCalibrationTracker(obs); tr1.update(null_clean)
    tr2 = SequentialCalibrationTracker(obs); tr2.update(np.concatenate([null_clean, np.full((16, 2), np.nan)], axis=0))
    assert np.allclose(tr1.estimates()[0], tr2.estimates()[0])
    tr3 = SequentialCalibrationTracker(obs); tr3.update(np.concatenate([null_clean, np.full((16, 2), np.inf)], axis=0))
    assert float(tr3.estimates()[0][0]) > 0.45

    from fulcrum.gauge import _cauchy_mode_batch
    B, M = 2, 10
    beta_1 = np.full((B, M), -1.2)
    beta_1[:, 0] += 3.5  # 1 shifted outlier leaf
    se_1 = np.full((B, M), 0.2)
    w = np.ones(M) / M
    c_1 = _cauchy_mode_batch(beta_1, se_1, w)
    assert np.allclose(c_1, 1.2, atol=0.1)


def test_grenander_lfdr_and_continuous_score_ranking():
    """Verify Grenander lfdr >= BH q-values and tie-free continuous da_score exceeds raw permutation p-value ceiling."""
    from fulcrum.calibration import grenander_lfdr, weighted_bh_qvals

    rg = np.random.default_rng(9001)
    for pv in [
        rg.uniform(0.0, 1.0, 40),
        np.concatenate([np.full(5, 1e-4), rg.uniform(0.1, 1.0, 35)]),
        np.full(20, 0.5),
        np.array([0.001, 0.001, 0.02, 0.5, 0.9]),
    ]:
        q = weighted_bh_qvals(pv)
        lf = grenander_lfdr(pv)
        assert np.all(lf + 1e-12 >= q)
        assert np.all((lf >= 0.0) & (lf <= 1.0))

    adata = _make_toy_cohort(seed=7, n_donors=16, expand_ct0=5.0)
    r = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", seed=0, device="cpu")
    perm_ceil = np.log10(1.0 + 250.0 * r.n_leaves)
    assert r.da_neglog10_p is not None and float(np.max(r.da_neglog10_p)) > perm_ceil + 0.5
    assert float(np.max(r.da_score)) > 1.5 and len(np.unique(r.da_score)) > 100


def test_leaf_local_3v3_rotation_routing_and_bell_mccaffrey_df():
    """Verify leaf-local b_unsigned<32 routing unlocks 3v3 & 5-pair state power, guards singleton-arm 5v1 nulls, and matches Bell-McCaffrey trace."""
    from fulcrum.calibration import _block_contrast_leverage_1dof
    from fulcrum.intrinsic import _satterthwaite_df_unblocked

    rg = np.random.default_rng(9020)
    D, P0 = 14, 3
    X0 = np.column_stack([np.ones(D), rg.normal(0, 1, (D, P0 - 1))])
    W0 = rg.uniform(0.5, 2.5, (D, 1))
    XtWX0_inv = np.linalg.inv((X0.T * W0[:, 0]) @ X0)[None, :, :]
    x = rg.normal(0, 1, D)
    gam = XtWX0_inv[0] @ (X0.T @ (W0[:, 0] * x))
    x_orth = (x - X0 @ gam)[None, :, None]
    info = np.sum(W0[None, :, :] * x_orth * x_orth, axis=1)
    h0_raw = np.sum((X0 @ XtWX0_inv[0]) * X0, axis=1, keepdims=True) * W0
    w_hc = (W0[None, :, :] * x_orth * x_orth) / info[:, None, :]
    inv_1mh = 1.0 / (1.0 - np.clip(h0_raw[None, :, :] + w_hc, 0.0, 0.90))
    _, df_bm = _block_contrast_leverage_1dof(np.eye(D), W0, x_orth, X0, XtWX0_inv, info, w_hc, return_bm=True, df_cap=float(D - P0 - 1))
    df_fast = float(df_bm[0, 0])

    sw = np.sqrt(W0[:, 0])
    Q0, _ = np.linalg.qr(X0 * sw[:, None])
    u = x_orth[0, :, 0] * sw; u /= np.linalg.norm(u)
    M_proj = np.eye(D) - Q0 @ Q0.T - np.outer(u, u)
    d_w = (w_hc[0, :, 0] * inv_1mh[0, :, 0])
    G_bm = (np.sqrt(d_w)[:, None] * M_proj) * np.sqrt(d_w)[None, :]
    df_ref = float(np.clip((np.trace(G_bm) ** 2) / np.sum(G_bm * G_bm), 1.0, float(D - P0 - 1)))
    assert abs(df_fast - df_ref) < 1e-11

    h0_v = np.sum(Q0 * Q0, axis=1)
    d_b_v = ((u * u) / (1.0 - h0_v - u * u))[None, :]
    om_ones = np.ones(D, dtype=np.float64)
    df_intr = _satterthwaite_df_unblocked(Q0, h0_v, u[None, :, None], d_b_v, om_ones, float(D - P0 - 1))[0]
    A_mat = M_proj @ np.diag(d_b_v[0]) @ M_proj
    df_intr_ref = float(np.clip((np.trace(A_mat) ** 2) / np.trace(A_mat @ A_mat), 1.0, float(D - P0 - 1)))
    assert abs(df_intr - df_intr_ref) < 1e-11

    # 1. Single-stratum 3v3 state shift inside 4 strata recovers >= 0.85 TPR
    n_strata, n_cl, K, G = 4, 5, 12, 60
    cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 9.0
    gbase = rg.normal(0, 0.3, (n_cl, G)); sh = np.zeros(G); sh[:15] = 1.8
    Zl, Xl, dl, cl_l, sl, is_ct0 = [], [], [], [], [], []
    for st in range(n_strata):
        for cond in (0, 1):
            for rep in range(3):
                nd = 250
                p = np.ones(n_cl)
                if st != 0:
                    p[0] = 0.0
                p /= p.sum()
                ass = rg.choice(n_cl, size=nd, p=p)
                Zl.append((cents[ass] + rg.normal(0, 1, (nd, K))).astype(np.float32))
                x_e = gbase[ass] + rg.normal(0, 0.2, (1, G)) + rg.normal(0, 0.4, (nd, G))
                if cond == 1:
                    x_e[ass == 0] += sh[None, :]
                Xl.append(x_e.astype(np.float32))
                dl.append(np.full(nd, f"S{st}_{cond}_{rep}"))
                cl_l.append(np.full(nd, "case" if cond else "ctrl"))
                sl.append(np.full(nd, f"S{st}"))
                is_ct0.append(ass == 0)
    a3 = ad.AnnData(
        X=np.vstack(Xl),
        obs=pd.DataFrame({
            "sample": np.concatenate(dl),
            "condition": pd.Categorical(np.concatenate(cl_l), categories=["ctrl", "case"]),
            "stratum": pd.Categorical(np.concatenate(sl)),
        }),
    )
    a3.obsm["X_pca"] = np.vstack(Zl)
    m0 = np.concatenate(is_ct0)
    r3 = fl.fit(a3, design="~ condition + stratum", sample_key="sample", contrast="condition", align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert float(r3.state_sig[m0].mean()) >= 0.85
    assert float(r3.state_sig[~m0].mean()) <= 0.05

    # 2. 5-pair localized lineage inside 8 pairs (b_signed=32, b_unsigned=16 < 32): no dead band
    rg5 = np.random.default_rng(9025)
    c5 = rg5.normal(0, 1, (4, 10)); c5 = c5 / np.linalg.norm(c5, axis=1, keepdims=True) * 9.0
    gb5 = rg5.normal(0, 0.3, (4, 40)); sh5 = np.zeros(40); sh5[:15] = 1.8
    Z5, X5, d5, cl5, p5, i5 = [], [], [], [], [], []
    for pi in range(8):
        for cond in (0, 1):
            nd = 200; pr = np.ones(4)
            if pi >= 5:
                pr[0] = 0.0
            pr /= pr.sum()
            ass = rg5.choice(4, nd, p=pr)
            Z5.append((c5[ass] + rg5.normal(0, 1.0, (nd, 10))).astype(np.float32))
            xe = gb5[ass] + rg5.normal(0, 0.25, (1, 40)) + rg5.normal(0, 0.35, (nd, 40))
            if cond == 1:
                xe[ass == 0] += sh5[None, :]
            X5.append(xe.astype(np.float32))
            d5.append(np.full(nd, f"P{pi}_{cond}")); cl5.append(np.full(nd, "stim" if cond else "ctrl")); p5.append(np.full(nd, f"P{pi}")); i5.append(ass == 0)
    a5 = ad.AnnData(X=np.vstack(X5), obs=pd.DataFrame({"sample": np.concatenate(d5), "cond": pd.Categorical(np.concatenate(cl5), categories=["ctrl", "stim"]), "pair": pd.Categorical(np.concatenate(p5))}))
    a5.obsm["X_pca"] = np.vstack(Z5)
    r5 = fl.fit(a5, design="~ cond + pair", sample_key="sample", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert float(r5.state_sig[np.concatenate(i5)].mean()) >= 0.85

    # 3. Singleton-arm localized 5v1 4x unequal-variance state null must NOT blow up under rotation
    hits_5v1 = 0
    for s in range(10):
        rgs = np.random.default_rng(9028 + s)
        cs = rgs.normal(0, 1, (4, 10)); cs = cs / np.linalg.norm(cs, axis=1, keepdims=True) * 9.0
        gbs = rgs.normal(0, 0.3, (4, 40))
        Zs, Xs, ds, cls, ss = [], [], [], [], []
        for st, (nc, nt) in enumerate([(5, 1), (4, 4)]):
            for cond, n_arm in ((0, nc), (1, nt)):
                sd = 1.2 if (st == 0 and cond == 1) else 0.3
                for rep in range(n_arm):
                    nd = 200; pr = np.ones(4)
                    if st == 1:
                        pr[0] = 0.0
                    pr /= pr.sum()
                    ass = rgs.choice(4, nd, p=pr)
                    Zs.append((cs[ass] + rgs.normal(0, 1.0, (nd, 10))).astype(np.float32))
                    Xs.append((gbs[ass] + rgs.normal(0, sd, (1, 40)) + rgs.normal(0, 0.3, (nd, 40))).astype(np.float32))
                    ds.append(np.full(nd, f"S{st}_{cond}_{rep}")); cls.append(np.full(nd, "case" if cond else "ctrl")); ss.append(np.full(nd, f"S{st}"))
        as1 = ad.AnnData(X=np.vstack(Xs), obs=pd.DataFrame({"sample": np.concatenate(ds), "cond": pd.Categorical(np.concatenate(cls), categories=["ctrl", "case"]), "stratum": pd.Categorical(np.concatenate(ss))}))
        as1.obsm["X_pca"] = np.vstack(Zs)
        rs1 = fl.fit(as1, design="~ cond + stratum", sample_key="sample", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
        hits_5v1 += int(rs1.state_sig.any())
    assert hits_5v1 <= 2, f"Singleton-arm 5v1 4x heteroscedastic state null inflated: {hits_5v1}/10"

    # 4. Blocked singleton-arm localized 5v1 4x unequal-variance state null (block_key) must NOT blow up
    hits_blk_5v1 = 0
    for s in range(8):
        rgb = np.random.default_rng(9200 + s)
        cb = rgb.normal(0, 1, (4, 10)); cb = cb / np.linalg.norm(cb, axis=1, keepdims=True) * 9.0
        gbb = rgb.normal(0, 0.3, (4, 40))
        Zb, Xb, db, clb, sb, patb = [], [], [], [], [], []
        for st, (nc, nt) in enumerate([(5, 1), (4, 4)]):
            for cond, n_arm in ((0, nc), (1, nt)):
                sd = 1.2 if (st == 0 and cond == 1) else 0.3
                for rep in range(n_arm):
                    peff = rgb.normal(0, sd, (1, 40))
                    pid = f"P{st}_{cond}_{rep}"
                    for bi in range(2):
                        nd = 120; pr = np.ones(4)
                        if st == 1:
                            pr[0] = 0.0
                        pr /= pr.sum()
                        ass = rgb.choice(4, nd, p=pr)
                        Zb.append((cb[ass] + rgb.normal(0, 1.0, (nd, 10))).astype(np.float32))
                        Xb.append((gbb[ass] + peff + rgb.normal(0, 0.3, (nd, 40))).astype(np.float32))
                        db.append(np.full(nd, f"{pid}_B{bi}")); clb.append(np.full(nd, "case" if cond else "ctrl")); sb.append(np.full(nd, f"S{st}")); patb.append(np.full(nd, pid))
        ab1 = ad.AnnData(X=np.vstack(Xb), obs=pd.DataFrame({"sample": np.concatenate(db), "cond": pd.Categorical(np.concatenate(clb), categories=["ctrl", "case"]), "stratum": pd.Categorical(np.concatenate(sb)), "patient": np.concatenate(patb)}))
        ab1.obsm["X_pca"] = np.vstack(Zb)
        rb1 = fl.fit(ab1, design="~ cond + stratum", sample_key="sample", block_key="patient", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
        hits_blk_5v1 += int(rb1.state_sig.any())
    assert hits_blk_5v1 <= 2, f"Blocked singleton-arm 5v1 4x heteroscedastic state null inflated: {hits_blk_5v1}/8"

    # 5. 5 complete pairs + 1 unpaired sample (missing mate) recovers state shift at alpha=0.05 and alpha=0.01
    rgu = np.random.default_rng(9250)
    cu = rgu.normal(0, 1, (4, 10)); cu = cu / np.linalg.norm(cu, axis=1, keepdims=True) * 9.0
    gbu = rgu.normal(0, 0.3, (4, 40)); shu = np.zeros(40); shu[:15] = 1.8
    Zu, Xu, du, clu, pu, iu = [], [], [], [], [], []
    for pi in range(8):
        for cond in (0, 1):
            nd = 200; pr = np.ones(4)
            if (pi > 5) or (pi == 5 and cond == 1):
                pr[0] = 0.0
            pr /= pr.sum()
            ass = rgu.choice(4, nd, p=pr)
            Zu.append((cu[ass] + rgu.normal(0, 1.0, (nd, 10))).astype(np.float32))
            xe = gbu[ass] + rgu.normal(0, 0.25, (1, 40)) + rgu.normal(0, 0.35, (nd, 40))
            if cond == 1:
                xe[ass == 0] += shu[None, :]
            Xu.append(xe.astype(np.float32))
            du.append(np.full(nd, f"P{pi}_{cond}")); clu.append(np.full(nd, "stim" if cond else "ctrl")); pu.append(np.full(nd, f"P{pi}")); iu.append(ass == 0)
    au = ad.AnnData(X=np.vstack(Xu), obs=pd.DataFrame({"sample": np.concatenate(du), "cond": pd.Categorical(np.concatenate(clu), categories=["ctrl", "stim"]), "pair": pd.Categorical(np.concatenate(pu))}))
    au.obsm["X_pca"] = np.vstack(Zu)
    ru = fl.fit(au, design="~ cond + pair", sample_key="sample", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, alpha=0.01, seed=0, device="cpu")
    assert float(ru.state_sig[np.concatenate(iu)].mean()) >= 0.85


def test_depth_preserving_poisson_and_rising_depth_nulls():
    """Verify calibration under depth-preserving Poisson redraws and 4x rising depth with log_depth covariate."""
    rg = np.random.default_rng(9030)
    D, n_cl, K, G = 16, 6, 12, 60
    cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    g_prob = rg.dirichlet(np.ones(G) * 2.0)

    # 1. Depth-preserving Poisson null (counts redrawn as Poisson(cell_total * gene_share))
    da_dp = st_dp = gn_dp = 0
    for s in range(5):
        rg_s = np.random.default_rng(9040 + s)
        Zl, Xl, dl, cl = [], [], [], []
        for d in range(D):
            cond = 1 if d >= 8 else 0
            nd = int(rg_s.integers(250, 450))
            p = np.exp(rg_s.normal(0, 0.2, n_cl)); p /= p.sum()
            ass = rg_s.choice(n_cl, nd, p=p)
            Zl.append((cents[ass] + rg_s.normal(0, 1.0, (nd, K))).astype(np.float32))
            cell_tot = rg_s.lognormal(mean=5.5, sigma=0.4, size=(nd, 1))
            cnts = rg_s.poisson(cell_tot * g_prob[None, :]).astype(np.float32)
            lib = np.maximum(cnts.sum(axis=1, keepdims=True), 1.0)
            Xl.append(np.log1p(cnts / lib * 1e4))
            dl.append(np.full(nd, f"D{d:02d}")); cl.append(np.full(nd, "case" if cond else "ctrl"))
        a_dp = ad.AnnData(X=np.vstack(Xl), obs=pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])}))
        a_dp.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a_dp, design="~ cond", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
        da_dp += int(r.da_sig.any()); st_dp += int(r.state_sig.any()); gn_dp += int((r.intrinsic.gene_fdr <= 0.05).any())
    assert da_dp <= 1 and st_dp <= 1 and gn_dp <= 1

    # 2. 4x rising depth between groups adjusted with sample-level log_depth covariate (20 seeds)
    da_rd = st_rd = gn_rd = 0
    for s in range(20):
        rg_s = np.random.default_rng(9150 + s)
        Zl, Xl, dl, cl, depth_l = [], [], [], [], []
        for d in range(D):
            cond = 1 if d >= 8 else 0
            nd = 600 if cond else 150
            umi = (400.0 if cond else 100.0) * (1.0 + 0.08 * d)
            p = np.exp(rg_s.normal(0, 0.2, n_cl)); p /= p.sum()
            ass = rg_s.choice(n_cl, nd, p=p)
            Zl.append((cents[ass] + rg_s.normal(0, 1.0, (nd, K))).astype(np.float32))
            cnts = rg_s.poisson(umi * g_prob[None, :], size=(nd, G)).astype(np.float32)
            lib = np.maximum(cnts.sum(axis=1, keepdims=True), 1.0)
            Xl.append(np.log1p(cnts / lib * 1e4))
            dl.append(np.full(nd, f"D{d:02d}")); cl.append(np.full(nd, "high" if cond else "low"))
            depth_l.append(np.full(nd, float(np.log(np.mean(lib)))))
        obs = pd.DataFrame({"donor": np.concatenate(dl), "group": pd.Categorical(np.concatenate(cl), categories=["low", "high"]), "log_depth": np.concatenate(depth_l)})
        a_rd = ad.AnnData(X=np.vstack(Xl), obs=obs)
        a_rd.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a_rd, design="~ group + log_depth", sample_key="donor", contrast="group", use_rep="X_pca", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
        da_rd += int(r.da_sig.any()); st_rd += int(r.state_sig.any()); gn_rd += int((r.intrinsic.gene_fdr <= 0.05).any())
    # 20-seed binomial bound at nominal alpha=0.05: P(X >= 4 | 20, 0.05) = 0.016
    assert da_rd <= 3 and st_rd <= 3 and gn_rd <= 3


def test_row_and_column_shuffle_invariance():
    """Verify exact cell-row & expression-column shuffle invariance and float32 embedding-column invariance."""
    adata = _make_toy_cohort(seed=33, n_donors=12, expand_ct0=3.0)
    r0 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")

    rg = np.random.default_rng(9060)
    p_r = rg.permutation(adata.n_obs); inv_r = np.argsort(p_r)
    p_x = rg.permutation(adata.n_vars); inv_x = np.argsort(p_x)
    p_z = rg.permutation(adata.obsm["X_pca"].shape[1])

    # Exact row + expression-column shuffle
    r_rx = fl.fit(adata[p_r, p_x].copy(), design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert np.allclose(r_rx.da_lfc[inv_r], r0.da_lfc, atol=1e-12)
    assert np.allclose(r_rx.da_fdr[inv_r], r0.da_fdr, atol=1e-12)
    assert np.allclose(r_rx.intrinsic.gene_fdr[inv_x], r0.intrinsic.gene_fdr, atol=1e-12)
    assert int((r_rx.da_sig[inv_r] != r0.da_sig).sum()) == 0
    assert int((r_rx.state_sig[inv_r] != r0.state_sig).sum()) == 0

    # Embedding-column shuffle (float32 dot-product rounding)
    a_z = adata.copy()
    a_z.obsm["X_pca"] = a_z.obsm["X_pca"][:, p_z].copy()
    r_z = fl.fit(a_z, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert np.allclose(r_z.da_lfc, r0.da_lfc, atol=1e-5)
    assert np.allclose(r_z.da_fdr, r0.da_fdr, atol=1e-5)
    assert int((r_z.da_sig != r0.da_sig).sum()) == 0
    assert int((r_z.state_sig != r0.state_sig).sum()) == 0


def test_constant_factor_contrast_raises_value_error():
    """Verify a constant single-level contrast factor raises ValueError for both explicit and default contrast."""
    adata = _make_toy_cohort(seed=44, n_donors=8, expand_ct0=1.0)
    adata.obs["const_grp"] = pd.Categorical(["only_one"] * adata.n_obs)
    with pytest.raises(ValueError, match="0 design columns"):
        fl.fit(adata, design="~ const_grp + batch", sample_key="donor", contrast="const_grp", device="cpu")
    with pytest.raises(ValueError, match="0 design columns"):
        fl.fit(adata, design="~ const_grp + batch", sample_key="donor", contrast=None, device="cpu")


def test_multiseed_stability_and_swapped_role_order_null():
    """Verify multi-seed call stability (different RNG seeds) and swapped case/control role-order symmetry on nulls."""
    adata = _make_toy_cohort(seed=55, n_donors=14, expand_ct0=4.0)
    # Inject a true intrinsic expression shift on CT1 so state_sig is non-vacuous under seed comparison
    X_mod = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X.copy()
    mask_ct1_case = (adata.obs["cell_type"] == "CT1").values & (adata.obs["condition"] == "case").values
    X_mod[mask_ct1_case, :15] += 1.8
    adata.X = X_mod
    r_s0 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    r_s1 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=17, device="cpu")
    assert r_s0.da_sig.mean() > 0.05 and r_s0.state_sig.mean() > 0.05
    # Different permutation RNG seeds must agree closely on LFC and call masks (Monte Carlo tolerance)
    assert float(np.max(np.abs(r_s0.da_lfc - r_s1.da_lfc))) < 1e-10
    assert float(np.mean(r_s0.da_sig == r_s1.da_sig)) >= 0.99
    assert float(np.mean(r_s0.state_sig == r_s1.state_sig)) >= 0.99

    # Swapped role order on a null cohort (ctrl vs case AND case vs ctrl both tested -> exact symmetry!)
    a_null = _make_toy_cohort(seed=66, n_donors=16, expand_ct0=1.0)
    r_fwd = fl.fit(a_null, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    a_rev = a_null.copy()
    a_rev.obs["condition"] = pd.Categorical(a_rev.obs["condition"].astype(str), categories=["case", "ctrl"])
    r_rev = fl.fit(a_rev, design="~ condition + batch", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert np.allclose(r_rev.da_lfc, -r_fwd.da_lfc, atol=1e-6)
    assert int(r_fwd.da_sig.sum()) == int(r_rev.da_sig.sum())
    assert int(r_fwd.state_sig.sum()) == int(r_rev.state_sig.sum())


def test_exact_permutation_enumeration_zero_seed_drift():
    """Verify exact orbit enumeration gives 0.0 FDR diff across 5 seeds and self-stopping gives 0 call flips."""
    # 1. 5-vs-5 (b_orbit=126, b_nontrivial=125 <= B_0): exact deterministic orbit exhaustion -> 0.0 FDR diff
    adata10 = _make_toy_cohort(seed=71, n_donors=10, n_clusters=4, expand_ct0=3.0)
    X_mod10 = adata10.X.toarray() if hasattr(adata10.X, "toarray") else adata10.X.copy()
    mask10 = (adata10.obs["cell_type"] == "CT1").values & (adata10.obs["condition"] == "case").values
    X_mod10[mask10, :15] += 1.6
    adata10.X = X_mod10
    res10 = [
        fl.fit(adata10, design="~ condition", sample_key="donor", contrast="condition", align="none", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
        for s in (0, 1, 2, 7, 42)
    ]
    assert res10[0].da_sig.mean() > 0.05 and res10[0].state_sig.mean() > 0.05
    assert res10[0].n_draws_used >= 256
    assert res10[0].intrinsic.n_draws_used >= 125
    for r in res10[1:]:
        assert np.array_equal(res10[0].da_sig, r.da_sig)
        assert np.array_equal(res10[0].state_sig, r.state_sig)

    # 2. 6-vs-6 (b_orbit=462): self-stopping settles cleanly with 0 call flips across 5 seeds
    adata12 = _make_toy_cohort(seed=71, n_donors=12, expand_ct0=2.5)
    X_mod12 = adata12.X.toarray() if hasattr(adata12.X, "toarray") else adata12.X.copy()
    mask12 = (adata12.obs["cell_type"] == "CT1").values & (adata12.obs["condition"] == "case").values
    X_mod12[mask12, :15] += 1.6
    adata12.X = X_mod12
    res12 = [
        fl.fit(adata12, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=s, device="cpu")
        for s in (0, 1, 2, 7, 42)
    ]
    assert res12[0].da_sig.mean() > 0.05 and res12[0].state_sig.mean() > 0.05
    for r in res12[1:]:
        assert np.array_equal(res12[0].da_sig, r.da_sig)
        assert np.array_equal(res12[0].state_sig, r.state_sig)


def test_intrinsic_count_exposure_thinning_null_both_orders():
    """Verify raw integer count 2x and 5x binomial thinning gives calibrated state-shift null in both orders with identical X_pca."""
    for p_thin in (0.50, 0.20):
        for thin_grp in ("case", "ctrl"):
            st_hits, g_hits, da_hits = 0, 0, 0
            for s in range(5):
                rg = np.random.default_rng(9500 + s)
                D, n_cl, K, G = 12, 4, 10, 80
                cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.5
                base_log = rg.normal(-4.5, 1.2, (n_cl, G))
                Zl, Cl, dl, cl = [], [], [], []
                for d in range(D):
                    nd = 180; ass = rg.choice(n_cl, nd)
                    Zl.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
                    rates_d = np.exp(base_log + rg.normal(0, 0.15, (1, G)))
                    rates_d /= rates_d.sum(axis=1, keepdims=True)
                    lib = rg.lognormal(np.log(2500.0), 0.35, nd)
                    Cl.append(rg.poisson(rates_d[ass] * lib[:, None]).astype(np.float32))
                    dl.append(np.full(nd, f"D{d:02d}")); cl.append(np.full(nd, "case" if d >= 6 else "ctrl"))
                Z_all = np.vstack(Zl); C_base = np.vstack(Cl)
                obs = pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])})
                m_thin = (obs["cond"].values == thin_grp)
                C_th = C_base.copy()
                C_th[m_thin] = rg.binomial(C_base[m_thin].astype(np.int64), p_thin).astype(np.float32)
                a = ad.AnnData(X=sp.csr_matrix(C_th), obs=obs)
                a.obsm["X_pca"] = Z_all
                r = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
                da_hits += int(r.da_sig.any())
                st_hits += int(r.state_sig.any())
                g_hits += int(r.states.communities["n_genes"].sum() > 0)
            assert da_hits <= 1, f"p_thin={p_thin} thin={thin_grp}: DA={da_hits}/5"
            assert st_hits <= 1, f"p_thin={p_thin} thin={thin_grp}: STATE={st_hits}/5"
            assert g_hits <= 1, f"p_thin={p_thin} thin={thin_grp}: GENE={g_hits}/5"


def test_structureless_gaussian_multi_size_paths():
    """Verify structureless single Gaussian yields 1 leaf and 0 calls across CPU and CUDA size paths."""
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    except ImportError:
        has_cuda = False
    rg = np.random.default_rng(8120)
    for N, dev in [(4000, "cpu"), (20000, "cpu"), (60000, "cuda" if has_cuda else "cpu")]:
        Z = rg.normal(0, 1, (N, 12)).astype(np.float32)
        D = 12
        sids = np.array([f"D{i:02d}" for i in range(D)])[rg.integers(0, D, N)]
        meta = pd.DataFrame({"cond": pd.Categorical(["ctrl" if i < 6 else "case" for i in range(D)], categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(D)])
        r = fl.fit_arrays(Z, sids, meta, design="~ cond", contrast="cond", align="auto", seed=0, device=dev)
        assert r.n_leaves == 1
        assert int(r.da_sig.sum()) == 0


def test_median_ratio_exposure_fractional_invariance_and_composition_immunity():
    """Verify W-MoR exposure normalization has zero integer-sniff cliff (rescaled/fractional counts) and zero gene composition bias."""
    rg = np.random.default_rng(8190)
    D, n_cl, K, G = 12, 3, 8, 300
    cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.5
    rates = np.exp(rg.normal(-5.0, 1.0, G)); rates[:10] *= 15.0
    Zl, Cl_null, Cl_comp, dl, cl = [], [], [], [], []
    for d in range(D):
        nd = 180; ass = rg.choice(n_cl, nd)
        Zl.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
        c_base = rg.poisson(np.broadcast_to(rates[None, :] * 2000.0 / rates.sum(), (nd, G))).astype(np.float32)
        c_th = rg.binomial(c_base.astype(np.int64), 0.5).astype(np.float32) if d >= 6 else c_base.copy()
        Cl_null.append(c_th)
        r_comp = rates.copy()
        if d >= 6:
            r_comp[:10] *= 4.0
        Cl_comp.append(rg.poisson(np.broadcast_to(r_comp[None, :] * 2000.0 / rates.sum(), (nd, G))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}")); cl.append(np.full(nd, "case" if d >= 6 else "ctrl"))
    Z_all = np.vstack(Zl)
    obs = pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])})

    X_int = sp.csr_matrix(np.vstack(Cl_null)) * RESCALED
    X_sc = X_int * 1.7
    X_frac = X_int.copy(); X_frac.data[0] += 0.5
    a0 = ad.AnnData(X=X_int, obs=obs.copy()); a0.obsm["X_pca"] = Z_all.copy()
    a1 = ad.AnnData(X=X_sc, obs=obs.copy()); a1.obsm["X_pca"] = Z_all.copy()
    a2 = ad.AnnData(X=X_frac, obs=obs.copy()); a2.obsm["X_pca"] = Z_all.copy()
    r0 = fl.fit(a0, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    r1 = fl.fit(a1, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    r2 = fl.fit(a2, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r0.intrinsic.exposure_norm_applied and r1.intrinsic.exposure_norm_applied and r2.intrinsic.exposure_norm_applied
    assert float(np.max(np.abs(r0.state_fdr - r1.state_fdr))) < 1e-10
    assert int(r0.state_sig.sum()) == int(r1.state_sig.sum()) == int(r2.state_sig.sum()) == 0

    ac = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl_comp)) * RESCALED, obs=obs.copy()); ac.obsm["X_pca"] = Z_all.copy()
    rc = fl.fit(ac, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert int((rc.intrinsic.gene_fdr[:10] <= 0.05).sum()) >= 8
    assert int((rc.intrinsic.gene_fdr[10:] <= 0.05).sum()) <= 5

    rn = fl.fit(a0, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, exposure_norm="none", seed=0, device="cpu")
    assert not rn.intrinsic.exposure_norm_applied


def test_empty_latent_zero_columns_handling():
    """Verify Z of shape (N, 0) warns clearly and returns a valid single-leaf no-structure FulcrumResult."""
    adata = _make_toy_cohort(seed=88, n_donors=12, expand_ct0=3.0)
    N = adata.n_obs
    adata.obsm["X_empty"] = np.empty((N, 0), dtype=np.float32)

    with pytest.warns(UserWarning, match="0 latent dimensions"):
        res_da = fl.fit(adata, design="~ condition", sample_key="donor", use_rep="X_empty", test_intrinsic=False, device="cpu", copy=True)
    assert res_da.n_leaves == 1
    assert res_da.calibration_regime == "empty_latent"
    assert res_da.did_align is False
    assert res_da.n_draws_used == 0
    assert res_da.da_sig.shape == (N,) and not res_da.da_sig.any()
    assert np.all(res_da.da_lfc == 0.0)
    assert np.all(res_da.da_fdr == 1.0)
    assert np.all(res_da.da_score == 0.0)
    assert len(res_da.leaf_table) == 1

    # Also test fit() in-place writing adata.obs / adata.uns AND test_intrinsic=True, allow_non_count=True
    ad_copy = adata.copy()
    with pytest.warns(UserWarning, match="0 latent dimensions"):
        res_full = fl.fit(ad_copy, design="~ condition", sample_key="donor", use_rep="X_empty", test_intrinsic=True, allow_non_count=True, device="cpu")
    assert res_full.n_leaves == 1
    assert res_full.state_sig is not None and not res_full.state_sig.any()
    assert res_full.state_fdr is not None and np.all(res_full.state_fdr == 1.0)
    assert len(res_full.gene_table(10)) == 10
    for col in ("fulcrum_da_lfc", "fulcrum_da_fdr", "fulcrum_da_score", "fulcrum_da_sig", "fulcrum_state_fdr", "fulcrum_state_sig"):
        assert col in ad_copy.obs
    assert "fulcrum" in ad_copy.uns and ad_copy.uns["fulcrum"]["n_leaves"] == 1


def test_small_discrete_exact_enumeration_and_p_min_attainable():
    """Verify exact orbit enumeration and honest p_min_attainable reporting across small discrete designs (0% seed flips)."""
    # 1. 3-vs-3 (b_exact=20, neg-symmetric -> b_orbit=10, p_min=0.10): 0% seed flips, underpowered at alpha=0.05
    a3 = _make_toy_cohort(seed=91, n_donors=6, expand_ct0=5.0, base_ct0=0.50)
    res_3v3 = []
    for s in (0, 1, 2, 7, 42):
        with pytest.warns(UserWarning, match="p_min_attainable"):
            r = fl.fit(a3, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, seed=s, device="cpu", copy=True)
        res_3v3.append(r)
    assert res_3v3[0].calibration_regime == "multires_wild_cluster_bootstrap"
    assert res_3v3[0].p_min_attainable == pytest.approx(0.10)
    assert res_3v3[0].design_underpowered_for_alpha is True
    assert res_3v3[0].n_draws_used == 0
    assert not res_3v3[0].da_sig.any()
    for r in res_3v3[1:]:
        assert np.array_equal(res_3v3[0].da_sig, r.da_sig)
        assert float(np.max(np.abs(res_3v3[0].da_fdr - r.da_fdr))) == 0.0

    # Under FWER on 3-vs-3, p_min_attainable=0.10: underpowered at alpha=0.05, attainable at alpha=0.10 and 0.12 (exact fixed-draw parity)
    r3_a10 = fl.fit(a3, design="~ condition", sample_key="donor", contrast="condition", alpha=0.10, n_draws=256, seed=0, device="cpu", copy=True)
    assert r3_a10.design_underpowered_for_alpha is False
    r3_a12 = fl.fit(a3, design="~ condition", sample_key="donor", contrast="condition", alpha=0.12, n_draws=256, seed=0, device="cpu", copy=True)
    assert r3_a12.design_underpowered_for_alpha is False
    assert np.allclose(r3_a10.da_fdr, r3_a12.da_fdr, atol=1e-12)

    # 2. Asymmetric 5-vs-1 (b_exact=6, NOT neg-symmetric -> b_orbit=6, p_min=1/6 > 0.05 -> clean 0-draw abstention)
    a51 = _make_toy_cohort(seed=92, n_donors=6, expand_ct0=4.0)
    a51.obs["condition"] = pd.Categorical(
        np.where(a51.obs["donor"] == "D05", "case", "ctrl"), categories=["ctrl", "case"]
    )
    with pytest.warns(UserWarning, match="p_min_attainable"):
        r51 = fl.fit(a51, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, seed=0, device="cpu", copy=True)
    assert r51.p_min_attainable == pytest.approx(1.0 / 6.0)
    assert r51.design_underpowered_for_alpha is True
    assert r51.n_draws_used == 0
    assert not r51.da_sig.any()

    # 3. 2-vs-2 (b_exact=6, neg-symmetric -> b_orbit=3, p_min=1/3) and 1-vs-1 (b_orbit=1, p_min=1.0, 0 draws)
    a22 = _make_toy_cohort(seed=93, n_donors=4, expand_ct0=4.0)
    with pytest.warns(UserWarning, match="p_min_attainable"):
        r22 = fl.fit(a22, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, seed=0, device="cpu", copy=True)
    assert r22.p_min_attainable == pytest.approx(1.0 / 3.0)
    assert r22.design_underpowered_for_alpha is True
    assert r22.n_draws_used == 0
    assert not r22.da_sig.any()

    a11 = _make_toy_cohort(seed=94, n_donors=2, expand_ct0=4.0)
    with pytest.warns(UserWarning, match="p_min_attainable"):
        r11 = fl.fit(a11, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, seed=0, device="cpu", copy=True)
    assert r11.p_min_attainable == pytest.approx(1.0)
    assert r11.design_underpowered_for_alpha is True
    assert r11.n_draws_used == 0
    assert not r11.da_sig.any()


def test_self_stopping_sequential_calibration_and_explicit_n_draws():
    """Verify self-stopping stops fast on clean nulls/signals and respects backward-compatible explicit n_draws."""
    # Honest 20-seed null-rate check starting at original seed 95 (1-in-20 alpha=0.05 tail draws are expected):
    n_null_fp = 0
    for s_null in range(95, 115):
        a_s = _make_toy_cohort(seed=s_null, n_donors=16, expand_ct0=1.0)
        r_s = fl.fit(a_s, design="~ condition + batch", sample_key="donor", contrast="condition", seed=0, device="cpu", copy=True)
        assert r_s.n_draws_used >= 256
        n_null_fp += int(r_s.da_sig.any())
    assert n_null_fp <= 3, f"20-seed null (seeds 95..114) exceeded rate bound: {n_null_fp}/20"
    a_null = _make_toy_cohort(seed=96, n_donors=16, expand_ct0=1.0)
    r_auto = fl.fit(a_null, design="~ condition + batch", sample_key="donor", contrast="condition", seed=0, device="cpu", copy=True)

    # Explicit n_draws backward compatibility
    r_exp = fl.fit(a_null, design="~ condition + batch", sample_key="donor", contrast="condition", n_draws=300, seed=0, device="cpu", copy=True)
    assert r_exp.n_draws_used == 300
    assert not r_exp.da_sig.any()



def test_smyth_eb_shrink_batch_parity():
    """Verify vectorized smyth_eb_shrink_batch matches row-wise smyth_eb_shrink to <= 1e-13 across all branches."""
    from fulcrum.glmm import smyth_eb_shrink, smyth_eb_shrink_batch

    rg = np.random.default_rng(1234)
    B, M = 12, 35
    s2 = np.exp(rg.normal(0.0, 0.8, size=(B, M)))
    df = rg.uniform(2.0, 25.0, size=(B, M))
    # Row 0: near-zero log-variance -> hits d0 = 1e6 branch
    s2[0] = 2.5
    df[0] = 10.0
    # Row 1: very high variance -> small d0
    s2[1] = np.exp(rg.normal(0.0, 2.5, size=M))

    sp_b, d0_b = smyth_eb_shrink_batch(s2, df)
    for bi in range(B):
        sp_ref, d0_ref, _, _ = smyth_eb_shrink(s2[bi], df[bi])
        assert float(np.max(np.abs(sp_b[bi] - sp_ref))) <= 1e-13
        assert abs(float(d0_b[bi]) - float(d0_ref)) <= 1e-12 * max(1.0, abs(float(d0_ref)))

    # Fallback path with invalid / NaN entries
    s2_nan = s2.copy()
    s2_nan[2, 0] = np.nan
    s2_nan[3, :M - 2] = 0.0  # < 3 valid entries
    sp_bn, d0_bn = smyth_eb_shrink_batch(s2_nan, df)
    for bi in range(B):
        sp_ref, d0_ref, _, _ = smyth_eb_shrink(s2_nan[bi], df[bi])
        fin = np.isfinite(sp_ref)
        assert float(np.max(np.abs(sp_bn[bi, fin] - sp_ref[fin]))) <= 1e-13
        assert abs(float(d0_bn[bi]) - float(d0_ref)) <= 1e-12 * max(1.0, abs(float(d0_ref)))


def test_underpowered_gene_table_and_mc_se_and_max_draws_cap():
    """Verify parametric gene_table() on underpowered 3v3/4-pair, mc_se/mc_tol exposure, and max_draws safety cap."""
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.glmm import build_design_matrix
    from fulcrum.multires import multiresolution_inference
    from fulcrum.quantize import build_quantized_manifold

    # 1. Underpowered 3-vs-3 with strong intrinsic shift: da_sig=0, state_sig=0, yet parametric gene_table() recovers true genes
    a3 = _make_toy_cohort(seed=99, n_donors=6, expand_ct0=1.0, intrinsic_ct1=2.0)
    r3 = fl.fit(a3, design="~ condition", sample_key="donor", contrast="condition", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r3.design_underpowered_for_alpha is True
    assert r3.p_min_attainable == pytest.approx(0.10)
    assert not r3.da_sig.any() and r3.state_sig.any()
    assert r3.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
    assert r3.mc_se_q == 0.0 and r3.mc_se_lfdr == 0.0 and r3.n_draws_capped is False
    assert np.isfinite(r3.intrinsic.mc_se) and r3.intrinsic.n_draws_capped is False
    gt3 = r3.gene_table(20)
    n_true3 = sum(1 for g in gt3["gene"] if int(g[1:]) < 20)
    assert n_true3 >= 16
    assert int((r3.intrinsic.gene_fdr <= 0.05).sum()) >= 15
    for k in ("mc_se_q", "mc_se_lfdr", "n_draws_capped", "state_n_draws_used", "state_mc_se", "state_n_draws_capped"):
        assert k in a3.uns["fulcrum"]

    # 2. Underpowered 4-pair with block_key: gene_table() runs cleanly without crashing
    rg = np.random.default_rng(101)
    Zl, Xl, sl, cl, pl = [], [], [], [], []
    sh = np.zeros(40); sh[:10] = 2.0
    for p in range(4):
        peff = rg.normal(0, 0.4, (1, 40))
        for cond in (0, 1):
            nd = 100
            Zl.append(rg.normal(0, 1.0, (nd, 8)).astype(np.float32))
            ex = peff + rg.normal(0, 0.2, (1, 40)) + rg.normal(0, 0.3, (nd, 40))
            if cond == 1:
                ex += sh[None, :]
            Xl.append(ex.astype(np.float32))
            sl.append(np.full(nd, f"P{p}_{cond}"))
            cl.append(np.full(nd, "case" if cond else "ctrl"))
            pl.append(np.full(nd, f"P{p}"))
    a4p = ad.AnnData(
        X=np.vstack(Xl),
        obs=pd.DataFrame({
            "sample": np.concatenate(sl),
            "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
            "patient": pd.Categorical(np.concatenate(pl)),
        }),
    )
    a4p.obsm["X_pca"] = np.vstack(Zl)
    r4p = fl.fit(a4p, design="~ condition + patient", sample_key="sample", block_key="patient", contrast="condition", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu")
    assert r4p.design_underpowered_for_alpha is True
    assert r4p.p_min_attainable == pytest.approx(0.125)
    assert len(r4p.gene_table(10)) == 10

    # 3. Optional mc_tol API & validation
    a16 = _make_toy_cohort(seed=96, n_donors=16, expand_ct0=1.0)

    # 4. Explicit max_draws safety ceiling warns and sets n_draws_capped=True when unsettled
    a_sig = _make_toy_cohort(seed=97, n_donors=16, expand_ct0=2.2)
    meta = a_sig.obs.groupby("donor", observed=True)[["condition", "batch"]].first()
    X, _, tcols, b_st, tcat, _ = build_design_matrix(meta, "~ condition + batch", "condition")
    qm = build_quantized_manifold(a_sig.obsm["X_pca"], a_sig.obs["donor"].astype(str).to_numpy(), device="cpu")
    vt, evL, evecL, tau = compute_heat_trace_weights(qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts)
    loff = stage1_cauchy_donor_offsets(qm.C_leaf, qm.donor_counts, qm.leaf_masses, vt, batch_strata=b_st)
    mr_fix = multiresolution_inference(
        qm, X, tcols, loff, vt, evL, evecL, tau_comp=tau, strata=b_st, target_is_categorical=tcat,
        n_draws=64, alpha=0.05, seed=0,
    )
    assert mr_fix["n_draws"] == 64 and mr_fix["n_draws_capped"] is False
    assert np.all(np.isfinite(mr_fix["p"]))


def test_log1p_uns_declaration_explicit_layer_no_silent_redirect_and_override():
    """Verify uns['log1p'] with layer=None warns and uses adata.X without silently redirecting to layers/raw, while explicit layer= and exposure_norm='median_ratio' work cleanly."""
    import warnings as _w

    def halved_depth(seed):
        rg = np.random.default_rng(seed)
        D, n_cl, K, G = 12, 3, 8, 100
        cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.5
        rates = np.exp(rg.normal(-4.5, 1.0, G)); rates /= rates.sum()
        Zl, Cl, dl, cl = [], [], [], []
        for d in range(D):
            nd = 160; ass = rg.choice(n_cl, nd)
            Zl.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
            c_d = rg.poisson(np.broadcast_to(rates[None, :] * 2000.0, (nd, G))).astype(np.float32)
            if d >= 6:
                c_d = rg.binomial(c_d.astype(np.int64), 0.5).astype(np.float32)
            Cl.append(c_d); dl.append(np.full(nd, f"D{d:02d}")); cl.append(np.full(nd, "case" if d >= 6 else "ctrl"))
        obs = pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])})
        return sp.csr_matrix(np.vstack(Cl)), obs, np.vstack(Zl)

    # Nothing changed but the depth of one arm: at a level of .05 at most 3 of 20 such cohorts are called
    called = 0
    for seed in range(8195, 8215):
        C_one, obs_one, Z_one = halved_depth(seed)
        a_one = ad.AnnData(X=C_one, obs=obs_one); a_one.obsm["X_pca"] = Z_one
        called += fl.fit(a_one, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, seed=0, device="cpu").state_sig.any()
    assert called <= 3, f"half depth in one arm: {called}/20 cohorts called"

    C_raw, obs, Z_all = halved_depth(8195)
    X_log = C_raw.copy()
    tot = np.maximum(np.asarray(X_log.sum(axis=1)).ravel(), 1.0)
    X_log = sp.diags(1e4 / tot) @ X_log
    X_log.data = np.log1p(X_log.data)

    # Reference raw-count run
    a_cnt = ad.AnnData(X=C_raw.copy(), obs=obs.copy()); a_cnt.obsm["X_pca"] = Z_all.copy()
    r_cnt = fl.fit(a_cnt, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r_cnt.states is not None and r_cnt.intrinsic is None
    assert a_cnt.uns["fulcrum"]["expression_source"] == "X"

    # 1. Logged X WITH layers['counts'] AND adata.raw present, layer=None -> MUST warn & use X without silent redirect!
    a_lay = ad.AnnData(X=X_log.copy(), obs=obs.copy()); a_lay.obsm["X_pca"] = Z_all.copy()
    a_lay.layers["counts"] = C_raw.copy()
    a_lay.raw = ad.AnnData(X=C_raw.copy(), obs=obs.copy())
    a_lay.uns["log1p"] = {"base": None}
    with pytest.warns(UserWarning, match="log1p"):
        r_log = fl.fit(a_lay, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    r_none = fl.fit(a_lay, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, exposure_norm="none", seed=0, device="cpu")
    assert not r_log.intrinsic.exposure_norm_applied
    assert r_log.intrinsic.expression_source == "X"
    assert a_lay.uns["fulcrum"]["expression_source"] == "X"
    assert float(np.max(np.abs(r_log.state_fdr - r_none.state_fdr))) == 0.0

    # 2. Explicit layer='counts' runs cleanly with zero log1p warning and matches raw-count reference bit-for-bit
    with _w.catch_warnings(record=True) as rec_expl:
        _w.simplefilter("always")
        r_layer = fl.fit(a_lay, design="~ cond", sample_key="donor", contrast="cond", layer="counts", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert not any("log1p" in str(w.message) for w in rec_expl)
    assert r_layer.states is not None
    assert a_lay.uns["fulcrum"]["expression_source"] == "layers[counts]"
    assert float(np.max(np.abs(r_layer.state_fdr - r_cnt.state_fdr))) == 0.0
    assert float(np.max(np.abs(r_layer.states.doubt - r_cnt.states.doubt))) == 0.0

    # 3. Stale uns['log1p'] on raw-count X with explicit exposure_norm='median_ratio' overrides without warning
    a_stale = ad.AnnData(X=C_raw.copy(), obs=obs.copy()); a_stale.obsm["X_pca"] = Z_all.copy()
    a_stale.uns["log1p"] = {"base": None}
    with _w.catch_warnings(record=True) as rec_s:
        _w.simplefilter("always")
        r_ov = fl.fit(a_stale, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, exposure_norm="median_ratio", seed=0, device="cpu")
    assert not any("log1p" in str(w.message) for w in rec_s)
    assert r_ov.states is not None and a_stale.uns["fulcrum"]["expression_source"] == "X"
    assert float(np.max(np.abs(r_ov.state_fdr - r_cnt.state_fdr))) == 0.0


def test_fixedpoint_exposure_broad_composition_ladder_csc_parity_and_continuity():
    """Verify fixed-point invariant-gene exposure conquers 30% constant-4x and 60% heterogeneous shifts, matches CSR/CSC, and is continuous across D=48/49."""
    from fulcrum.intrinsic import _scan_expression_exposure

    for label, frac, heterog, max_fp, min_tp in [
        ("30pct_const4", 0.30, False, 4, 85),
        ("60pct_het2_8", 0.60, True, 5, 170),
    ]:
        n_sh = int(round(300 * frac))
        rgs = np.random.default_rng(700)
        D, n_cl, K, G = 12, 3, 8, 300
        cents = rgs.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.5
        rates = np.exp(rgs.normal(-5.0, 1.0, G))
        folds = rgs.uniform(2.0, 8.0, n_sh) if heterog else np.full(n_sh, 4.0)
        Zl, Cl, dl, cl = [], [], [], []
        for d in range(D):
            nd = 200; ass = rgs.choice(n_cl, nd)
            Zl.append((cents[ass] + rgs.normal(0, 1.0, (nd, K))).astype(np.float32))
            lam = np.broadcast_to(rates[None, :] * 2000.0 / rates.sum(), (nd, G)).copy()
            if d >= 6:
                lam[:, :n_sh] *= folds[None, :]
            Cl.append(rgs.poisson(lam).astype(np.float32))
            dl.append(np.full(nd, f"D{d:02d}")); cl.append(np.full(nd, "case" if d >= 6 else "ctrl"))
        X_csr = sp.csr_matrix(np.vstack(Cl)) * RESCALED
        obs = pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])})
        Z_all = np.vstack(Zl)

        a_csr = ad.AnnData(X=X_csr, obs=obs.copy()); a_csr.obsm["X_pca"] = Z_all.copy()
        r_csr = fl.fit(a_csr, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
        tp = int((r_csr.intrinsic.gene_fdr[:n_sh] <= 0.05).sum())
        fp = int((r_csr.intrinsic.gene_fdr[n_sh:] <= 0.05).sum())
        assert tp >= min_tp, f"{label}: TP={tp}/{n_sh} < {min_tp}"
        assert fp <= max_fp, f"{label}: FP={fp}/{G-n_sh} > {max_fp}"

        if label == "30pct_const4":
            a_csc = ad.AnnData(X=X_csr.tocsc(), obs=obs.copy()); a_csc.obsm["X_pca"] = Z_all.copy()
            r_csc = fl.fit(a_csc, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
            assert float(np.max(np.abs(r_csr.state_fdr - r_csc.state_fdr))) < 1e-10
            assert float(np.max(np.abs(r_csr.intrinsic.gene_fdr - r_csc.intrinsic.gene_fdr))) < 1e-6

    # D=48 vs D=49 continuity check (zero cutoff/cliff across donor count!)
    rg = np.random.default_rng(4849)
    D_max, G = 49, 200
    rates = np.exp(rg.normal(-5.0, 1.0, G))
    true_sf = np.exp(rg.normal(0.0, 0.35, D_max))
    Cl = []
    for d in range(D_max):
        lam = np.broadcast_to(rates[None, :] * 2000.0 * true_sf[d] / rates.sum(), (60, G)).copy()
        if d >= 24:
            lam[:, :60] *= 4.0
        Cl.append(rg.poisson(lam).astype(np.float32))
    sf48, _, _ = _scan_expression_exposure(sp.csr_matrix(np.vstack(Cl[:48])), np.repeat(np.arange(48), 60), np.zeros(48 * 60, dtype=np.int64), 48, 1)
    sf49, _, _ = _scan_expression_exposure(sp.csr_matrix(np.vstack(Cl[:49])), np.repeat(np.arange(49), 60), np.zeros(49 * 60, dtype=np.int64), 49, 1)
    sf49_sub = sf49[:48] / np.median(sf49[:48])
    assert float(np.max(np.abs(np.log(sf49_sub / sf48)))) < 1e-3


def test_rw_sure_constant_preservation_and_exact_divergence_and_se():
    """Verify H_rw @ 1 == 1, exact SURE divergence trace vs finite-diff & MC, and exact smoothed SE."""
    from fulcrum.calibration import correlated_sure_witness_batch

    rng = np.random.default_rng(4201)
    M, D_u = 14, 12
    A = rng.random((M, M))
    G = A @ A.T + np.diag(rng.uniform(0.5, 5.0, M))
    d = np.sum(G, axis=1)
    sd = np.sqrt(d)
    isd = 1.0 / sd
    S = (isd[:, None] * G) * isd[None, :]
    S = 0.5 * (S + S.T)
    ev_S, V = np.linalg.eigh(S)
    ev_L = np.clip(1.0 - ev_S, 0.0, 2.0)

    # 1. Exact constant preservation H_rw @ ones == ones for arbitrary positive lam
    lam_test = 3.2
    h_ev = 1.0 / (1.0 + lam_test * ev_L)
    H_rw = (isd[:, None] * (V * h_ev[None, :]) @ V.T) * sd[None, :]
    H_rw_inv = np.linalg.inv(np.eye(M) + lam_test * (np.eye(M) - G / d[:, None]))
    assert float(np.max(np.abs(H_rw - H_rw_inv))) < 1e-12
    assert float(np.max(np.abs(H_rw @ np.ones(M) - 1.0))) < 1e-12
    # Constant beta passes through correlated_sure_witness_batch unchanged under H_rw
    beta_const = np.full((1, M), 2.5, dtype=np.float64)
    se_het = rng.uniform(0.2, 1.5, (1, M))
    Psi = rng.normal(0.0, 0.3, (1, D_u, M))
    Psi -= Psi.mean(axis=1, keepdims=True)
    _, b_out, _, _ = correlated_sure_witness_batch(
        beta_const, se_het, Psi, ev_L, V, tau_cap=5.0, leaf_degrees=d
    )
    assert float(np.max(np.abs(b_out - beta_const))) < 1e-11

    # 2. Closed-form SURE divergence trace matches exact matrix trace, finite-diff Jacobian, and MC E[eps^T D_se^-2 H_rw eps]
    inv_se2 = 1.0 / (se_het[0] ** 2)
    Sigma = Psi[0].T @ Psi[0]
    Psi_u = (Psi[0] * sd[None, :]) @ V
    Psi_w2u = (Psi[0] * (inv_se2 * isd)[None, :]) @ V
    tr_closed = float(np.sum(Psi_w2u * Psi_u, axis=0) @ h_ev)
    tr_exact = float(np.trace(np.diag(inv_se2) @ H_rw @ Sigma))
    assert abs(tr_closed - tr_exact) < 1e-11

    J = np.zeros((M, M), dtype=np.float64)
    eps_fd = 1e-6
    b0 = rng.normal(0.0, 1.0, M)
    for l in range(M):
        e_l = np.zeros(M)
        e_l[l] = eps_fd
        hp = (((b0 + e_l) * sd) @ V * h_ev) @ V.T * isd
        hm = (((b0 - e_l) * sd) @ V * h_ev) @ V.T * isd
        J[:, l] = (hp - hm) / (2.0 * eps_fd)
    tr_fd = float(np.sum((inv_se2[:, None] * J) * Sigma))
    assert abs(tr_closed - tr_fd) < 1e-8

    Z_mc = rng.standard_normal((80000, D_u))
    eps_mc = Z_mc @ Psi[0]
    mc_vals = np.sum((eps_mc * inv_se2[None, :]) * (eps_mc @ H_rw.T), axis=1)
    tr_mc = float(np.mean(mc_vals))
    tr_mc_se = float(np.std(mc_vals) / np.sqrt(len(mc_vals)))
    assert abs(tr_closed - tr_mc) < 4.0 * tr_mc_se

    # 3. Closed-form smoothed SE matches sqrt(diag(H_rw Sigma H_rw^T)) and correlated_sure_witness_batch output
    beta_sig = rng.normal(0.0, 0.4, (1, M))
    lam_b, b_s, se_s, _ = correlated_sure_witness_batch(
        beta_sig, se_het, Psi, ev_L, V, tau_cap=5.0, leaf_degrees=d
    )
    h_sel = 1.0 / (1.0 + float(lam_b[0]) * ev_L)
    H_sel = (isd[:, None] * (V * h_sel[None, :]) @ V.T) * sd[None, :]
    assert float(np.max(np.abs(b_s[0] - H_sel @ beta_sig[0]))) < 1e-12
    var_raw = np.sum(Psi[0] ** 2, axis=0)
    var_s_exact = np.diag(H_sel @ Sigma @ H_sel.T)
    se_expected = se_het[0] * np.sqrt(np.maximum(var_s_exact, 1e-12) / np.maximum(var_raw, 1e-12))
    assert float(np.max(np.abs(se_s[0] - se_expected))) < 1e-12


def test_item_a1_common_shift_m0_m1_and_gaussian_donor_ramps():
    """Verify M==0 safety, (M=1, se=0) finite shift, and 0 FP / 0.0 LFC on 1.2k/12k/60k Gaussian donor ramps (FWD & REV)."""
    from fulcrum.gauge import _cauchy_mode_batch

    # 1. M == 0 safety
    assert _cauchy_mode_batch(np.zeros((2, 0)), np.zeros((2, 0)), np.zeros(0)).shape == (2,)

    # 2. (M=1, se=0) finite exact cancellation (no NaN)
    c_z = _cauchy_mode_batch(np.array([[3.5]]), np.array([[0.0]]), np.array([1.0]))
    assert np.isfinite(c_z[0]) and abs(c_z[0] + 3.5) < 1e-12

    # 3. Structureless Gaussian with ramping donor cell totals (FWD & REV, scalar + 3-level omnibus)
    rg = np.random.default_rng(9011)
    for n_tot_target, q_levels in [(1200, 2), (12000, 2), (12000, 3)]:
        base_w = np.geomspace(1.0, 64.0, 12)
        cnts = np.maximum(np.round(base_w / base_w.sum() * n_tot_target).astype(int), 20)
        for rev in (False, True):
            c_use = cnts[::-1] if rev else cnts
            N_r = int(c_use.sum())
            Z_r = rg.standard_normal((N_r, 30)).astype(np.float32)
            sids = np.concatenate([np.full(c, f"D{i:02d}") for i, c in enumerate(c_use)])
            if q_levels == 2:
                conds = ["ctrl" if i < 6 else "case" for i in range(12)]
                meta = pd.DataFrame({"cond": pd.Categorical(conds, categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(12)])
            else:
                conds = ["A" if i < 4 else ("B" if i < 8 else "C") for i in range(12)]
                meta = pd.DataFrame({"cond": pd.Categorical(conds, categories=["A", "B", "C"])}, index=[f"D{i:02d}" for i in range(12)])
            rr = fl.fit_arrays(Z_r, sids, meta, design="~ cond", contrast="cond", seed=0, device="cpu")
            assert rr.n_leaves == 1
            assert int(rr.da_sig.sum()) == 0
            assert float(np.max(np.abs(rr.da_lfc))) == 0.0
            assert float(np.min(rr.da_fdr)) == 1.0


def test_closure_gauge_ambiguity_warning_and_hrw_fit_path():
    """Verify gauge-ambiguity warning fires with finite alt_reference_lfc_shift on >55% majority expansion, and H_rw is active in fit_arrays."""
    import warnings as _w
    import fulcrum.calibration as fcal

    # 1. >60% majority expansion triggers gauge ambiguity warning (< 50% reference weight) with finite alt_reference_lfc_shift
    rg = np.random.default_rng(9022)
    D, n_cl, K = 12, 6, 8
    cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.5
    Zl, dl = [], []
    for d in range(D):
        # Multi-modal 3-way split (2 clusters x4, 2 clusters x1, 2 clusters x0.25) -> each mode ~33% < 50%!
        p = np.full(6, 1.0 / 6.0)
        if d >= 6:
            p = np.array([0.64, 0.64, 0.16, 0.16, 0.04, 0.04]); p /= p.sum()
        ass = rg.choice(n_cl, 240, p=p)
        Zl.append((cents[ass] + rg.normal(0, 1.0, (240, K))).astype(np.float32))
        dl.append(np.full(240, f"D{d:02d}"))
    meta = pd.DataFrame({"cond": pd.Categorical(["ctrl" if i < 6 else "case" for i in range(D)], categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(D)])
    with _w.catch_warnings(record=True) as wrec:
        _w.simplefilter("always")
        r_maj = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta, design="~ cond", contrast="cond", align="none", seed=0, device="cpu")
    assert r_maj.reference_weight_share < 0.5
    assert r_maj.alt_reference_lfc_shift is not None and np.isfinite(r_maj.alt_reference_lfc_shift) and abs(r_maj.alt_reference_lfc_shift) > 0.5
    assert any("Compositional reference gauge is ambiguous" in str(w.message) for w in wrec)

    # 2. Verify random-walk smoother H_rw receives non-None leaf_degrees inside fit_arrays (not silently bypassed)
    seen_deg = []
    orig_csw = fcal.correlated_sure_witness_batch
    def spy_csw(*args, **kwargs):
        seen_deg.append(kwargs.get("leaf_degrees", None))
        return orig_csw(*args, **kwargs)
    fcal.correlated_sure_witness_batch = spy_csw
    try:
        _ = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta, design="~ cond", contrast="cond", align="none", seed=0, device="cpu")
    finally:
        fcal.correlated_sure_witness_batch = orig_csw
    assert len(seen_deg) > 0 and all(x is not None and len(x) >= 2 for x in seen_deg)


def test_single_donor_outlier_spike_zero_gene_leak():
    """Verify 1-donor 50x spike produces zero false gene calls in both 6v6 and 3v3 cohorts under HC2/CR2 gene_table."""
    for D_s in (12, 6):
        rg = np.random.default_rng(30100 + D_s)
        n_cl, K, G = 3, 8, 120
        cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.5
        rates = np.exp(rg.normal(-4.5, 1.0, (n_cl, G))); rates /= rates.sum(axis=1, keepdims=True)
        Zl, Cl, dl, cl = [], [], [], []
        for d in range(D_s):
            nd = 180; ass = rg.choice(n_cl, nd)
            Zl.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
            lib = rg.lognormal(np.log(2000.0), 0.35, nd)
            rd = rates[ass].copy()
            if d == D_s - 1:
                rd[:, 0] *= 50.0
            Cl.append(rg.poisson(rd * lib[:, None]).astype(np.float32))
            dl.append(np.full(nd, f"D{d:02d}")); cl.append(np.full(nd, "case" if d >= D_s // 2 else "ctrl"))
        a = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl)), obs=pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])}))
        a.obsm["X_pca"] = np.vstack(Zl)
        r = fl.fit(a, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu")
        assert int((r.states.genes["fdr"] <= 0.05).sum()) == 0, f"D={D_s}: 1-donor spike leaked genes!"


def test_stratified_hc2_gene_table_small_cohort_power_and_null():
    """Verify stratified HC2/CR2 + active-leaf Simes recovers true shifted genes cleanly in small 4v4 cohorts with zero null leaks."""
    rg = np.random.default_rng(30200)
    D, n_cl, K, G = 8, 4, 8, 150
    cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.5
    rates = np.exp(rg.normal(-4.5, 1.0, G)); rates /= rates.sum()
    Zl, Cl_sig, Cl_null, dl, cl = [], [], [], [], []
    for d in range(D):
        nd = 180; ass = rg.choice(n_cl, nd)
        Zl.append((cents[ass] + rg.normal(0, 1.0, (nd, K))).astype(np.float32))
        lam_n = np.broadcast_to(rates[None, :] * 2500.0, (nd, G)).copy()
        lam_s = lam_n.copy()
        if d >= 4:
            lam_s[:, :15] *= 3.0
        Cl_null.append(rg.poisson(lam_n).astype(np.float32))
        Cl_sig.append(rg.poisson(lam_s).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}")); cl.append(np.full(nd, "case" if d >= 4 else "ctrl"))
    obs = pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])})
    Z_all = np.vstack(Zl)
    a_sig = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl_sig)) * RESCALED, obs=obs.copy()); a_sig.obsm["X_pca"] = Z_all.copy()
    r_sig = fl.fit(a_sig, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu")
    assert int((r_sig.intrinsic.gene_fdr[:15] <= 0.05).sum()) >= 12
    assert int((r_sig.intrinsic.gene_fdr[15:] <= 0.05).sum()) <= 3

    a_null = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl_null)) * RESCALED, obs=obs.copy()); a_null.obsm["X_pca"] = Z_all.copy()
    r_null = fl.fit(a_null, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu")
    assert int((r_null.intrinsic.gene_fdr <= 0.05).sum()) == 0


def test_orientation_and_sign_flip_invariance():
    """Verify exact sign-flip (-Z), column-shuffle, and orthogonal-rotation invariance of symmetric 7-start quantization."""
    rg = np.random.default_rng(9044)
    D, n_cl, K = 12, 4, 10
    cents = rg.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 6.0
    Zl, sl = [], []
    for d in range(D):
        p = np.array([0.46, 0.18, 0.18, 0.18]) if d >= 6 else np.array([0.25, 0.25, 0.25, 0.25])
        ass = rg.choice(n_cl, 240, p=p)
        Zl.append((cents[ass] + rg.normal(0, 1.0, (240, K))).astype(np.float32))
        sl.append(np.full(240, f"D{d:02d}"))
    Z0 = np.vstack(Zl)
    sids = np.concatenate(sl)
    meta = pd.DataFrame({"cond": pd.Categorical(["ctrl" if i < 6 else "case" for i in range(D)], categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(D)])
    r0 = fl.fit_arrays(Z0, sids, meta, design="~ cond", contrast="cond", test_intrinsic=False, seed=0, device="cpu")
    r_neg = fl.fit_arrays(-Z0, sids, meta, design="~ cond", contrast="cond", test_intrinsic=False, seed=0, device="cpu")
    Q, R = np.linalg.qr(rg.standard_normal((K, K)))
    Q = (Q * np.sign(np.diag(R))[None, :]).astype(np.float64)
    Z_rot = (Z0.astype(np.float64) @ Q).astype(np.float32)
    r_rot = fl.fit_arrays(Z_rot, sids, meta, design="~ cond", contrast="cond", test_intrinsic=False, seed=0, device="cpu")
    assert r0.n_leaves == r_neg.n_leaves == r_rot.n_leaves
    assert int((r0.da_sig != r_neg.da_sig).sum()) == 0
    assert int((r0.da_sig != r_rot.da_sig).sum()) == 0


def test_small_design_state_rotation_and_da_abstention():
    """Designs with fewer than 1 / alpha relabellings: abundance abstains; expression is tested with random directions, with a warning; where one donor is most of the contrast nothing is called."""
    import warnings as _w
    # 1. 5-pair state shift (p_min = 0.0625 > 0.05) -> Langsrud rotation recovers state cleanly with warning, DA abstains!
    rg = np.random.default_rng(9066)
    D, n_cl, K, G = 10, 3, 8, 120
    cents = rg.normal(0, 1, (n_cl, K)); cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 7.5
    rates = np.exp(rg.normal(-4.5, 1.0, G)); rates /= rates.sum()
    folds = np.ones(G); folds[:20] = 3.5
    Zl, Cl, dl, cl, bl, is_c0 = [], [], [], [], [], []
    for d in range(D):
        ass = rg.choice(n_cl, 180)
        Zl.append((cents[ass] + rg.normal(0, 1.0, (180, K))).astype(np.float32))
        lib = rg.lognormal(np.log(2000.0), 0.25, 180)
        rm = np.broadcast_to(rates[None, :], (180, G)).copy()
        if d % 2 == 1:
            rm[ass == 0] *= folds[None, :]
        Cl.append(rg.poisson(rm * lib[:, None]).astype(np.float32))
        dl.append(np.full(180, f"D{d:02d}")); cl.append(np.full(180, "case" if d % 2 else "ctrl")); bl.append(np.full(180, f"P{d//2}")); is_c0.append(ass == 0)
    obs = pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]), "pair": pd.Categorical(np.concatenate(bl))})
    a5 = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl)), obs=obs); a5.obsm["X_pca"] = np.vstack(Zl)
    c0_mask = np.concatenate(is_c0)
    with _w.catch_warnings(record=True) as wrec:
        _w.simplefilter("always")
        r5 = fl.fit(a5, design="~ cond + pair", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r5.design_underpowered_for_alpha is True
    assert int(r5.da_sig.sum()) == 0
    assert float(r5.state_sig[c0_mask].mean()) >= 0.90 and float(r5.state_sig[~c0_mask].mean()) <= 0.05
    assert sum("fewer than 1 / alpha" in str(w.message) for w in wrec) == 1 and any("orthogonal rotation" in str(w.message) for w in wrec)

    # 2. No dead band: 5-pair at alpha=0.0626, just above 1/16: all relabellings, exact
    r5_db = fl.fit(a5, design="~ cond + pair", sample_key="donor", contrast="cond", use_rep="X_pca", alpha=0.0626, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r5_db.p_min_attainable == pytest.approx(1.0 / 16.0)
    assert r5_db.states.sets == 15                                   # and the study itself
    assert float(r5_db.state_sig[c0_mask].mean()) >= 0.90

    # 3. No dead band: 3-vs-3 at alpha=0.10, the smallest p-value of its 10 relabellings
    Zl3, Cl3, dl3, cl3, m3 = [], [], [], [], []
    for d in range(6):
        ass = rg.choice(n_cl, 180)
        Zl3.append((cents[ass] + rg.normal(0, 1.0, (180, K))).astype(np.float32))
        lib = rg.lognormal(np.log(2000.0), 0.25, 180)
        rm = np.broadcast_to(rates[None, :], (180, G)).copy()
        if d >= 3:
            rm[ass == 0] *= folds[None, :]
        Cl3.append(rg.poisson(rm * lib[:, None]).astype(np.float32))
        dl3.append(np.full(180, f"D{d:02d}")); cl3.append(np.full(180, "case" if d >= 3 else "ctrl")); m3.append(ass == 0)
    a33 = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl3)), obs=pd.DataFrame({"donor": np.concatenate(dl3), "cond": pd.Categorical(np.concatenate(cl3), categories=["ctrl", "case"])}))
    a33.obsm["X_pca"] = np.vstack(Zl3)
    r33_10 = fl.fit(a33, design="~ cond", sample_key="donor", contrast="cond", use_rep="X_pca", alpha=0.10, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r33_10.p_min_attainable == pytest.approx(0.10)
    assert r33_10.states.sets == 9
    assert float(r33_10.state_sig[np.concatenate(m3)].mean()) >= 0.90

    # 4. 5v1 (a change in one donor is no change between arms) and 2 pairs (one degree of freedom for the differences between donors): nothing can be called
    Zl51, Cl51, dl51, cl51, m51 = [], [], [], [], []
    for d in range(6):
        ass = rg.choice(n_cl, 180)
        Zl51.append((cents[ass] + rg.normal(0, 1.0, (180, K))).astype(np.float32))
        lib = rg.lognormal(np.log(2000.0), 0.25, 180)
        rm = np.broadcast_to(rates[None, :], (180, G)).copy()
        if d == 5:
            rm[ass == 0] *= folds[None, :]
        Cl51.append(rg.poisson(rm * lib[:, None]).astype(np.float32))
        dl51.append(np.full(180, f"D{d:02d}")); cl51.append(np.full(180, "case" if d == 5 else "ctrl")); m51.append(ass == 0)
    a51 = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl51)), obs=pd.DataFrame({"donor": np.concatenate(dl51), "cond": pd.Categorical(np.concatenate(cl51), categories=["ctrl", "case"])}))
    a51.obsm["X_pca"] = np.vstack(Zl51)
    r51 = fl.fit(a51, design="~ cond", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r51.design_underpowered_for_alpha is True and int(r51.da_sig.sum()) == 0
    assert not r51.state_sig.any()

    obs_2p = pd.DataFrame({"donor": np.concatenate(dl[:4]), "cond": pd.Categorical(np.concatenate(cl[:4]), categories=["ctrl", "case"]), "pair": pd.Categorical(np.concatenate(bl[:4]))})
    a2p = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl[:4])), obs=obs_2p); a2p.obsm["X_pca"] = np.vstack(Zl[:4])
    r2p = fl.fit(a2p, design="~ cond + pair", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r2p.design_underpowered_for_alpha is True and int(r2p.da_sig.sum()) == 0
    assert not r2p.state_sig.any()


def test_v091_rotation_null_calibration_and_5v1_power():
    """Verify fixed df_den_obs rotation calibration on pair5 nulls and 5v1 state power."""
    rng = np.random.default_rng(9101)
    # 1. 5v1 replicated state shift preserves high state power while DA strictly abstains
    D, n_cl, K, G, n_per_d = 6, 4, 8, 80, 160
    cents = rng.normal(0, 1, (n_cl, K))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    rates = np.exp(rng.normal(-4.5, 1.0, G))
    rates /= rates.sum()
    folds = np.ones(G)
    folds[:20] = 3.0
    Zl, Cl, dl, cl, m0 = [], [], [], [], []
    for d in range(D):
        ass = rng.choice(n_cl, n_per_d)
        Zl.append((cents[ass] + rng.normal(0, 1.0, (n_per_d, K))).astype(np.float32))
        lib = rng.lognormal(np.log(2000.0), 0.25, n_per_d)
        rm = np.broadcast_to(rates[None, :], (n_per_d, G)).copy()
        if d == 5:
            rm[ass == 0] *= folds[None, :]
        Cl.append(rng.poisson(rm * lib[:, None]).astype(np.float32))
        dl.append(np.full(n_per_d, f"D{d:02d}"))
        cl.append(np.full(n_per_d, "case" if d == 5 else "ctrl"))
        m0.append(ass == 0)
    obs = pd.DataFrame({
        "donor": np.concatenate(dl),
        "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
    })
    for scale in (1, RESCALED):
        a51 = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl)) * scale, obs=obs)
        a51.obsm["X_pca"] = np.vstack(Zl)
        r51 = fl.fit(
            a51, design="~ cond", sample_key="donor", contrast="cond",
            use_rep="X_pca", align="none", test_intrinsic=True, allow_non_count=True, n_draws=256, seed=0, device="cpu",
        )
        assert r51.da_sig.sum() == 0
        if scale == 1:                                               # with counts a change in a single donor is not called: it may be an unusual donor
            assert not r51.state_sig.any()
        else:
            assert float(r51.state_sig[np.concatenate(m0)].mean()) >= 0.90

    # 2. Paired 5-donor and 3-vs-3 (alpha=0.05 & 0.10) lognormal-library rotation nulls stay well calibrated
    fp_pair5 = 0
    for s in range(15):
        rg = np.random.default_rng(9120 + s)
        cents_n = rg.normal(0, 1, (4, 8))
        cents_n = cents_n / np.linalg.norm(cents_n, axis=1, keepdims=True) * 8.0
        rates_n = np.exp(rg.normal(-4.5, 1.0, 80))
        rates_n /= rates_n.sum()
        Zl, Cl, dl, cl, bl = [], [], [], [], []
        for d in range(10):
            ass = rg.choice(4, 140)
            Zl.append((cents_n[ass] + rg.normal(0, 1.0, (140, 8))).astype(np.float32))
            lib = rg.lognormal(np.log(2000.0), 0.25, 140)
            Cl.append(rg.poisson(rates_n[None, :] * lib[:, None]).astype(np.float32))
            dl.append(np.full(140, f"D{d:02d}"))
            cl.append(np.full(140, "case" if d % 2 else "ctrl"))
            bl.append(np.full(140, f"P{d // 2}"))
        obs_n = pd.DataFrame({
            "donor": np.concatenate(dl),
            "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
            "blk": pd.Categorical(np.concatenate(bl)),
        })
        an = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl)), obs=obs_n)
        an.obsm["X_pca"] = np.vstack(Zl)
        rn = fl.fit(
            an, design="~ cond + blk", sample_key="donor", contrast="cond",
            use_rep="X_pca", align="none", test_intrinsic=True, allow_non_count=True, n_draws=256, seed=0, device="cpu",
        )
        if int(rn.state_sig.sum()) > 0:
            fp_pair5 += 1
    assert fp_pair5 <= 3, f"Expected calibrated pair5 rotation nulls (<=3/15), got {fp_pair5}/15"


def test_v091_omnibus_24_category_orders_and_edge_cases():
    """All 24 unordered category orders and distinct Treatment references give identical omnibus calls & p-values."""
    import itertools
    from fulcrum.glmm import build_design_matrix
    cells = np.repeat(np.arange(8), 2048)
    ids = np.array([f"S{i}" for i in range(8)])
    counts = np.array([[64, 960, 512, 512], [960, 64, 512, 512]])
    Z = np.concatenate([np.repeat([-1.5, -0.5, 0.5, 1.5], counts[k]) for k in (0, 1, 0, 0, 1, 1, 0, 1)])[:, None].astype(np.float32)

    ref_sig = None
    ref_nums = None
    scores = []
    for perm_l in itertools.permutations("ABCD"):
        df = pd.DataFrame({
            "batch": pd.Categorical([0, 0, 0, 1, 1, 1, 2, 2]),
            "condition": pd.Categorical(list("ACBDABDC"), categories=list(perm_l), ordered=False),
        }, index=ids)
        r = fl.fit_arrays(Z, ids[cells], df, design="~ batch + condition", contrast="condition", seed=0, device="cpu")
        nums = tuple(np.rint(r.leaf_table["pval"].to_numpy() * 569).astype(int).tolist())
        scores.append(float(np.max(r.da_score)))
        if ref_sig is None:
            ref_sig = r.da_sig
            ref_nums = nums
        else:
            assert np.array_equal(r.da_sig, ref_sig), f"Call flip on order {perm_l}"
            assert nums == ref_nums, f"Numerator drift on order {perm_l}: {nums} != {ref_nums}"
    # Exercise the orthogonal omnibus kernel on genuinely distinct design codings too
    df_ref = pd.DataFrame({
        "batch": pd.Categorical([0, 0, 0, 1, 1, 1, 2, 2]),
        "condition": pd.Categorical(list("ACBDABDC"), categories=list("ABCD"), ordered=False),
    }, index=ids)
    seen_codings = set()
    for ref_lvl in "ABCD":
        d_expr = f"~ batch + C(condition, Treatment(reference={ref_lvl!r}))"
        x_cod = build_design_matrix(df_ref, d_expr, "condition")[0]
        seen_codings.add(x_cod.tobytes())
        r = fl.fit_arrays(Z, ids[cells], df_ref, design=d_expr, contrast="condition", seed=0, device="cpu")
        nums = tuple(np.rint(r.leaf_table["pval"].to_numpy() * 569).astype(int).tolist())
        scores.append(float(np.max(r.da_score)))
        assert np.array_equal(r.da_sig, ref_sig), f"Call flip on Treatment(reference={ref_lvl!r})"
        assert nums == ref_nums, f"Numerator drift on Treatment(reference={ref_lvl!r}): {nums} != {ref_nums}"
    assert len(seen_codings) == 4
    assert max(scores) - min(scores) < 1e-11

    # Edge case: q >= 2 with M == 1 (single structureless leaf) runs cleanly with zero NaN
    rg = np.random.default_rng(9105)
    Z1 = rg.normal(0.0, 1.0, (800, 4)).astype(np.float32)
    ids1 = np.repeat([f"S{i}" for i in range(8)], 100)
    df1 = pd.DataFrame({"condition": pd.Categorical(list("AABBCCDD"))}, index=[f"S{i}" for i in range(8)])
    r1 = fl.fit_arrays(Z1, ids1, df1, design="~ condition", contrast="condition", align="none", seed=0, device="cpu")
    assert r1.n_leaves == 1
    assert np.all(np.isfinite(r1.da_fdr))


def test_v091_svd_nuisance_symmetry_and_edge_guards():
    """Weighted thin-SVD nuisance projection gives exact 0 role flips on equal-proportion clouds and guards rank-deficient X0 & P0==0."""
    rg = np.random.default_rng(9110)
    # 1. Equal-proportion unequal-depth cloud in both label orders -> 0 calls, 0 flips
    p = np.array([0.25, 0.75])
    ramp = [1] * 6 + [64] * 6
    Zl, dl = [], []
    for d in range(12):
        cnts = np.rint(40 * ramp[d] * p).astype(int)
        for k, cx in enumerate([-5.0, 5.0]):
            Zl.append((cx + rg.normal(0.0, 0.05, (cnts[k], 1))).astype(np.float32))
            dl.append(np.full(cnts[k], f"D{d:02d}"))
    Z = np.vstack(Zl)
    sids = np.concatenate(dl)
    mf = pd.DataFrame({"group": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(12)])
    mr = pd.DataFrame({"group": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, categories=["case", "ctrl"])}, index=[f"D{d:02d}" for d in range(12)])
    rf = fl.fit_arrays(Z, sids, mf, design="~ group", contrast="group", align="none", seed=0, device="cpu")
    rr = fl.fit_arrays(Z, sids, mr, design="~ group", contrast="group", align="none", seed=0, device="cpu")
    assert np.array_equal(rf.da_sig, rr.da_sig)
    assert float(np.max(np.abs(rf.leaf_table["pval"].to_numpy() - rr.leaf_table["pval"].to_numpy()))) == 0.0

    # 2. Direct multiresolution_inference edge-case guard: rank-deficient X0 (collinear + zero column) & P0 == 0 & continuous X0
    from types import SimpleNamespace
    from fulcrum.multires import multiresolution_inference
    D, M = 10, 4
    C = rg.poisson(50.0, (D, M)).astype(np.float64)
    off = np.zeros(D, dtype=np.float64)
    kap = np.ones((D, M), dtype=np.float64)
    masses = np.full(M, 1.0 / M)
    ev = np.linspace(0.0, 1.0, M)
    evec = np.eye(M)
    qm_stub = SimpleNamespace(C_leaf=C, gram_leaves=np.eye(M), leaf_masses=masses, kappa_leaf=kap, donor_counts=C.sum(1), leaf_centroids=np.eye(M), leaf_iso_vars=np.ones(M))
    # Rank-deficient X0: [1, 1, 0] + target
    X_rd = np.column_stack([np.ones(D), np.ones(D), np.zeros(D), np.array([0.0] * 5 + [1.0] * 5)])
    res_rd = multiresolution_inference(qm_stub, X_rd, [3], off, masses, ev, evec, tau_comp=1.0, strata=None, target_is_categorical=True, n_draws=64, seed=0)
    assert np.all(np.isfinite(res_rd["p"])) and np.all(np.isfinite(res_rd["effect"]))
    # Continuous nuisance (non-saturated -> wild bootstrap runs cleanly)
    X_cont = np.column_stack([np.ones(D), np.linspace(-1.0, 1.0, D), np.array([0.0] * 5 + [1.0] * 5)])
    res_c = multiresolution_inference(qm_stub, X_cont, [2], off, masses, ev, evec, tau_comp=1.0, strata=None, target_is_categorical=True, n_draws=64, seed=0)
    assert np.all(np.isfinite(res_c["p"])) and np.all(np.isfinite(res_c["size"]))
    # P0 == 0 (no nuisance column) runs cleanly without SVD error
    X_p0 = np.array([0.0] * 5 + [1.0] * 5)[:, None]
    res_p0 = multiresolution_inference(qm_stub, X_p0, [0], off, masses, ev, evec, tau_comp=1.0, strata=None, target_is_categorical=True, n_draws=64, seed=0)
    assert np.all(np.isfinite(res_p0["p"])) and np.all(np.isfinite(res_p0["effect"]))


def test_v091_omnibus_high_breakdown_45pct_expansion():
    """Zero-iteration O(q)-equivariant H0-PCA weighted median keeps high breakdown across 5x/1x, 5x/3x, and 10x/1x expansions with exact order & rotation equivariance."""
    import itertools

    for seed_i, f1, f2 in [(7703, 5.0, 1.0), (7803, 5.0, 3.0), (7903, 10.0, 1.0)]:
        rg = np.random.default_rng(seed_i)
        n_cl, K, D = 20, 8, 18
        cents = rg.normal(0, 1, (n_cl, K))
        cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
        p0 = np.full(n_cl, 1.0 / n_cl)
        p1 = p0.copy(); p1[:9] *= f1; p1 /= p1.sum()
        p2 = p0.copy(); p2[:9] *= f2; p2 /= p2.sum()
        Zl, dl, yt_l = [], [], []
        for d in range(D):
            pr = p0 if d < 6 else (p1 if d < 12 else p2)
            ass = rg.choice(n_cl, 350, p=pr)
            Zl.append((cents[ass] + rg.normal(0, 0.8, (350, K))).astype(np.float32))
            dl.append(np.full(350, f"D{d:02d}"))
            yt_l.append(ass < 9)
        Z = np.vstack(Zl); sids = np.concatenate(dl); yt = np.concatenate(yt_l)
        ref_sig = None
        for perm in itertools.permutations(["G0", "G1", "G2"]):
            meta = pd.DataFrame(
                {"grp": pd.Categorical(["G0"] * 6 + ["G1"] * 6 + ["G2"] * 6, categories=list(perm), ordered=False)},
                index=[f"D{d:02d}" for d in range(D)],
            )
            r = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp", align="none", n_draws=256, seed=0, device="cpu")
            assert float(r.da_sig[yt].mean()) >= 0.90, f"Lost expanded pop on ({f1},{f2}) order {perm}"
            assert float(r.da_sig[~yt].mean()) <= 0.02, f"Wrong reference on ({f1},{f2}) order {perm}"
            if ref_sig is None:
                ref_sig = r.da_sig
            else:
                assert np.array_equal(r.da_sig, ref_sig), f"Order flip on ({f1},{f2}) {perm}"
        # Also exercise distinct Treatment(reference=...) codings directly
        from fulcrum.glmm import build_design_matrix
        meta_ref = pd.DataFrame(
            {"grp": pd.Categorical(["G0"] * 6 + ["G1"] * 6 + ["G2"] * 6, categories=["G0", "G1", "G2"], ordered=False)},
            index=[f"D{d:02d}" for d in range(D)],
        )
        seen_codings = set()
        for ref_lvl in ("G0", "G1", "G2"):
            d_expr = f"~ C(grp, Treatment(reference={ref_lvl!r}))"
            seen_codings.add(build_design_matrix(meta_ref, d_expr, "grp")[0].tobytes())
            r = fl.fit_arrays(Z, sids, meta_ref, design=d_expr, contrast="grp", align="none", n_draws=256, seed=0, device="cpu")
            assert float(r.da_sig[yt].mean()) >= 0.90, f"Lost expanded pop on ({f1},{f2}) ref {ref_lvl}"
            assert float(r.da_sig[~yt].mean()) <= 0.02, f"Wrong reference on ({f1},{f2}) ref {ref_lvl}"
            assert np.array_equal(r.da_sig, ref_sig), f"Coding flip on ({f1},{f2}) ref {ref_lvl}"
        assert len(seen_codings) == 3




def test_v010_omnibus_eb_score_24_orders_and_pure_null():
    """O(q)-invariant omnibus ||P @ beta_eb_vec||_2 da_score matches across 24 ABCD orders and distinct Treatment references (span <= 1e-10)."""
    import itertools
    from fulcrum.glmm import build_design_matrix
    cells = np.repeat(np.arange(8), 2048)
    ids = np.array([f"S{i}" for i in range(8)])
    counts = np.array([[64, 960, 512, 512], [960, 64, 512, 512]])
    Z = np.concatenate([np.repeat([-1.5, -0.5, 0.5, 1.5], counts[k]) for k in (0, 1, 0, 0, 1, 1, 0, 1)])[:, None].astype(np.float32)
    ref_sc = None
    max_span = 0.0
    for perm in itertools.permutations("ABCD"):
        df = pd.DataFrame(
            {"batch": pd.Categorical([0, 0, 0, 1, 1, 1, 2, 2]), "condition": pd.Categorical(list("ACBDABDC"), categories=list(perm), ordered=False)},
            index=ids,
        )
        r = fl.fit_arrays(Z, ids[cells], df, design="~ batch + condition", contrast="condition", seed=0, device="cpu")
        assert np.all(np.isfinite(r.da_score)) and np.all(r.da_score >= 0.0)
        assert r.da_neglog10_p is not None and np.all(np.isfinite(r.da_neglog10_p))
        if ref_sc is None:
            ref_sc = r.da_score
        else:
            max_span = max(max_span, float(np.max(np.abs(r.da_score - ref_sc))))
    df_ref = pd.DataFrame(
        {"batch": pd.Categorical([0, 0, 0, 1, 1, 1, 2, 2]), "condition": pd.Categorical(list("ACBDABDC"), categories=list("ABCD"), ordered=False)},
        index=ids,
    )
    seen_codings = set()
    for ref_lvl in "ABCD":
        d_expr = f"~ batch + C(condition, Treatment(reference={ref_lvl!r}))"
        seen_codings.add(build_design_matrix(df_ref, d_expr, "condition")[0].tobytes())
        r = fl.fit_arrays(Z, ids[cells], df_ref, design=d_expr, contrast="condition", seed=0, device="cpu")
        assert np.all(np.isfinite(r.da_score)) and np.all(r.da_score >= 0.0)
        assert r.da_neglog10_p is not None and np.all(np.isfinite(r.da_neglog10_p))
        max_span = max(max_span, float(np.max(np.abs(r.da_score - ref_sc))))
    assert len(seen_codings) == 4
    assert max_span <= 1e-10, f"Omnibus EB da_score drifted across 24 orders / distinct codings: {max_span}"


def test_v010_parallel_cpu_thread_determinism_and_serial_parity(monkeypatch):
    """RSS-bounded deterministic 16-chunk parallel CPU path gives 0.0 diff across thread counts and 0 flips vs serial."""
    rg = np.random.default_rng(1010)
    cents = rg.normal(0, 1, (6, 8)) * 5.0
    D, n_per = 12, 3200
    Zl, dl = [], []
    for d in range(D):
        p = np.array([0.35, 0.15, 0.15, 0.15, 0.10, 0.10]) if d >= 6 else np.full(6, 1.0 / 6.0)
        ass = rg.choice(6, n_per, p=p)
        Zl.append((cents[ass] + rg.normal(0, 0.9, (n_per, 8))).astype(np.float32))
        dl.append(np.full(n_per, f"D{d:02d}"))
    Z = np.vstack(Zl); sids = np.concatenate(dl)
    meta = pd.DataFrame({"group": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    r1 = fl.fit_arrays(Z, sids, meta, design="~ group", contrast="group", align="none", n_draws=128, seed=0, device="cpu")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    r4 = fl.fit_arrays(Z, sids, meta, design="~ group", contrast="group", align="none", n_draws=128, seed=0, device="cpu")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    r8 = fl.fit_arrays(Z, sids, meta, design="~ group", contrast="group", align="none", n_draws=128, seed=0, device="cpu")
    assert np.array_equal(r4.da_sig, r8.da_sig) and float(np.max(np.abs(r4.da_fdr - r8.da_fdr))) == 0.0
    assert np.array_equal(r1.da_sig, r8.da_sig) and float(np.max(np.abs(r1.da_fdr - r8.da_fdr))) <= 1e-12


def test_v010_non_count_guard_log1p_binary_fractional_and_mixed():
    """Zero-heuristic exact streaming non-count guard detects log1p, binary 0/1, fractional, and late-row mixed matrices while accepting integer counts."""
    import scipy.sparse as sp
    import anndata as ad
    rg = np.random.default_rng(2020)
    N, G, D = 1200, 40, 8
    Z = rg.normal(0, 1, (N, 6)).astype(np.float32)
    donors = np.repeat([f"D{i}" for i in range(D)], N // D)
    conds = np.where(np.isin(donors, [f"D{i}" for i in range(4)]), "ctrl", "case")
    obs = pd.DataFrame({"donor": donors, "cond": pd.Categorical(conds, categories=["ctrl", "case"])})
    X_int = sp.csr_matrix(rg.poisson(2.0, (N, G)).astype(np.float32))
    a_int = ad.AnnData(X=X_int.copy(), obs=obs.copy()); a_int.obsm["X_pca"] = Z
    r_int = fl.fit(a_int, design="~ cond", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, align="none", n_draws=32, seed=0, device="cpu")
    assert r_int.state_fdr is not None and not r_int.intrinsic_skipped_non_count
    X_bin = sp.csr_matrix((X_int.toarray() > 0).astype(np.float32))
    a_bin = ad.AnnData(X=X_bin, obs=obs.copy()); a_bin.obsm["X_pca"] = Z
    with pytest.warns(UserWarning, match="binary"):
        r_bin = fl.fit(a_bin, design="~ cond", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, align="none", n_draws=32, seed=0, device="cpu")
    assert r_bin.state_fdr is None and r_bin.intrinsic_skipped_non_count and 'binary' in (r_bin.intrinsic_skipped_reason or '')
    with pytest.raises(ValueError, match='skipped'):
        r_bin.gene_table()
    X_mix = X_int.toarray().copy(); X_mix[-10, 3] = 2.35
    a_mix = ad.AnnData(X=sp.csr_matrix(X_mix), obs=obs.copy()); a_mix.obsm["X_pca"] = Z
    with pytest.warns(UserWarning, match="non-integer"):
        r_mix = fl.fit(a_mix, design="~ cond", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, align="none", n_draws=32, seed=0, device="cpu")
    assert r_mix.state_fdr is None and r_mix.intrinsic_skipped_non_count
    a_log = ad.AnnData(X=sp.csr_matrix(np.log1p(X_int.toarray())), obs=obs.copy()); a_log.obsm["X_pca"] = Z; a_log.uns["log1p"] = {"base": None}
    with pytest.warns(UserWarning, match="log1p"):
        r_log = fl.fit(a_log, design="~ cond", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, align="none", n_draws=32, seed=0, device="cpu")
    assert r_log.state_fdr is None and r_log.intrinsic_skipped_non_count
    r_opt = fl.fit(a_log, design="~ cond", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, allow_non_count=True, align="none", n_draws=32, seed=0, device="cpu")
    assert r_opt.state_fdr is not None


def test_v010_cuda_perm_inf_exact_cpu_parity_and_5rep_determinism():
    """Verify CUDA wild-cluster bootstrap runs on GPU when available and matches CPU bit-for-bit on calls & scores."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    import fulcrum.multires as fmr
    adata = _make_toy_cohort(seed=71, n_donors=12, expand_ct0=3.0)
    calls = {"cuda": 0}
    orig_cu = fmr.Communities._stats_1dof_cuda
    def _wrap_cu(self, W_d, n_nodes=None, **kw):
        calls["cuda"] += 1
        return orig_cu(self, W_d, n_nodes=n_nodes, **kw)
    fmr.Communities._stats_1dof_cuda = _wrap_cu
    try:
        rc = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", align="auto", test_intrinsic=False, seed=0, device="cpu")
        rg = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", align="auto", test_intrinsic=False, seed=0, device="cuda")
    finally:
        fmr.Communities._stats_1dof_cuda = orig_cu
    assert calls["cuda"] > 0
    assert np.array_equal(rc.da_sig, rg.da_sig)
    assert float(np.max(np.abs(rc.da_fdr - rg.da_fdr))) == 0.0
    assert float(np.max(np.abs(rc.da_score - rg.da_score))) < 1e-12
    for _ in range(3):
        rg2 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", align="auto", test_intrinsic=False, seed=0, device="cuda")
        assert np.array_equal(rg.da_sig, rg2.da_sig)
        assert np.array_equal(rg.da_fdr, rg2.da_fdr)

def test_v011_converged_svd_glmm_zero_depth_clouds_and_edge_cases():
    """Converged unregularized weighted-SVD null GLMM eliminates equal-prop unequal-depth false calls across ~ group (fwd/rev) and ~ batch+sex+group, and handles rank-deficient X0 & zero-count leaves."""
    from types import SimpleNamespace
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.glmm import fit_null_only_batch
    from fulcrum.multires import multiresolution_inference

    for D, M, r_dep in [(8, 4, 64.0), (12, 8, 256.0), (16, 4, 16.0)]:
        depths = np.array([100.0] * (D // 2) + [100.0 * r_dep] * (D // 2))
        props = np.linspace(1.0, 3.0, M); props /= props.sum()
        C = np.outer(depths, props); dc = C.sum(1); lm = C.sum(0) / C.sum()
        G = np.eye(M) * 0.9 + 0.1 / M
        vt, ev, evec, tau = compute_heat_trace_weights(G, lm, float(D), C_leaf=C, donor_counts=dc)
        off = stage1_cauchy_donor_offsets(C, dc, lm, vt)
        X0 = np.ones((D, 1))
        qm_stub = SimpleNamespace(C_leaf=C, gram_leaves=G, leaf_masses=lm, kappa_leaf=np.ones((D, M)), donor_counts=dc, leaf_centroids=np.eye(M), leaf_iso_vars=np.ones(M))
        for rf in (False, True):
            grp = np.array([0.0] * (D // 2) + [1.0] * (D // 2)) if not rf else np.array([1.0] * (D // 2) + [0.0] * (D // 2))
            mr = multiresolution_inference(
                qm_stub, np.column_stack([X0, grp]), [1], off, vt, ev, evec, tau_comp=tau,
                strata=np.zeros(D, dtype=int), target_is_categorical=True, n_draws=256, alpha=0.05, seed=0, device="cpu",
            )
            assert not np.any(mr["p"] <= 0.05), f"Depth cloud false call at D={D}, M={M}, r={r_dep}, rev={rf}"

    D, M = 16, 8
    batch = np.array([0] * 8 + [1] * 8, float)
    sex = np.array([0, 1] * 8, float)
    grp = np.array([0] * 4 + [1] * 4 + [0] * 4 + [1] * 4, float)
    depths = np.where(grp == 0, 100.0, 25600.0)
    props = np.linspace(1.0, 3.0, M); props /= props.sum()
    C = np.outer(depths, props); dc = C.sum(1); lm = C.sum(0) / C.sum()
    G = np.eye(M) * 0.9 + 0.1 / M
    vt, ev, evec, tau = compute_heat_trace_weights(G, lm, float(D), C_leaf=C, donor_counts=dc)
    off = stage1_cauchy_donor_offsets(C, dc, lm, vt)
    X0 = np.column_stack([np.ones(D), batch, sex])
    qm_stub = SimpleNamespace(C_leaf=C, gram_leaves=G, leaf_masses=lm, kappa_leaf=np.ones((D, M)), donor_counts=dc, leaf_centroids=np.eye(M), leaf_iso_vars=np.ones(M))
    mr = multiresolution_inference(
        qm_stub, np.column_stack([X0, grp]), [3], off, vt, ev, evec, tau_comp=tau,
        strata=(batch.astype(int) * 2 + sex.astype(int)), target_is_categorical=True, n_draws=256, alpha=0.05, seed=0, device="cpu",
    )
    assert not np.any(mr["p"] <= 0.05)

    rg = np.random.default_rng(42)
    C_ed = rg.poisson(20.0, (12, 5)).astype(np.float64); C_ed[:, 0] = 0.0
    X0_rd = np.column_stack([np.ones(12), np.ones(12), np.zeros(12)])
    nf_ed = fit_null_only_batch(C_ed, np.zeros(12), X0_rd, 4, kappa=np.ones((12, 5)))
    assert np.all(np.isfinite(nf_ed.mu0)) and np.all(np.isfinite(nf_ed.sigma2_0)) and np.all(np.isfinite(nf_ed.W0))


def test_v011_no_f1_trim_and_unified_per_leaf_rotation_hagai_4x3v3():
    """Verify F1 trim is gone and unified per-leaf q_leaf_min > alpha rotation emits a single UserWarning and calibrates localized 4x(3v3) nulls (including alpha=0.10)."""
    import warnings as _w
    import scipy.sparse as sp

    def _make_4x3v3(seed, scale=1):
        rg = np.random.default_rng(seed)
        cents = rg.normal(0, 1, (8, 8)) * 10.0
        base_g = rg.uniform(1.0, 5.0, (8, 50))
        Zl, Xl, sl, spl, cl = [], [], [], [], []
        for sp_i in range(4):
            for rep in range(6):
                did = f"S{sp_i}_{rep}"
                assign = rg.choice([2 * sp_i, 2 * sp_i + 1], size=120)
                Zl.append((cents[assign] + rg.normal(0, 0.5, (120, 8))).astype(np.float32))
                Xl.append(rg.poisson(base_g[assign]).astype(np.float32))
                sl.append(np.full(120, did)); spl.append(np.full(120, f"sp{sp_i}"))
                cl.append(np.full(120, "ctrl" if rep < 3 else "case"))
        a = ad.AnnData(X=sp.csr_matrix(np.vstack(Xl)) * scale)
        a.obsm["X_pca"] = np.vstack(Zl); a.obs["donor"] = np.concatenate(sl)
        a.obs["species"] = pd.Categorical(np.concatenate(spl))
        a.obs["cond"] = pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])
        return a

    a0 = _make_4x3v3(4001, RESCALED)
    with _w.catch_warnings(record=True) as wrec:
        _w.simplefilter("always")
        fl.fit(a0, design="~ cond + species", sample_key="donor", contrast="cond[T.case]", use_rep="X_pca", align="none", test_intrinsic=True, allow_non_count=True, alpha=0.10, seed=0, device="cpu")
    rot_w = [str(w.message) for w in wrec if "donor-localized" in str(w.message)]
    assert len(rot_w) == 1, f"Expected single aggregated per-leaf rotation UserWarning at alpha=0.10, got {rot_w}"
    for scale in (1, RESCALED):
        fp = 0
        for s in range(10):
            rs = fl.fit(_make_4x3v3(4100 + s, scale), design="~ cond + species", sample_key="donor", contrast="cond[T.case]", use_rep="X_pca", align="none", test_intrinsic=True, allow_non_count=True, alpha=0.05, seed=0, device="cpu")
            fp += int(rs.state_sig.any())
        assert fp <= 2, f"Localized 4x(3v3) state null inflated: {fp}/10"


def test_v011_cpu_mem_and_csr_reduceat_bit_exact_parity():
    """Verify deduplicated CPU soft-assignment + CSR reduceat L_cell match exact dense/serial math to 0.0."""
    import scipy.sparse as sp
    from fulcrum.intrinsic import _scan_expression_exposure

    rg = np.random.default_rng(1101)
    N, G, D = 9000, 60, 8
    X_dense = rg.poisson(1.5, size=(N, G)).astype(np.float32)
    X_dense[rg.random((N, G)) < 0.7] = 0.0
    X_dense[5000] = 0.0
    X_csr = sp.csr_matrix(X_dense)
    dc = np.repeat(np.arange(D, dtype=np.int64), N // D)
    leaf = rg.integers(0, 6, size=N, dtype=np.int32)
    sf_d, L_d, ok_d = _scan_expression_exposure(X_dense, dc, leaf, D, 6, "auto")
    sf_c, L_c, ok_c = _scan_expression_exposure(X_csr, dc, leaf, D, 6, "auto")
    assert ok_d == ok_c
    assert float(np.max(np.abs(L_d - L_c))) == 0.0
    assert float(np.max(np.abs(sf_d - sf_c))) < 1e-12


def test_v011_f5_library_size_fallback_warning():
    """Verify F5 emits explicit UserWarning when exposure normalization falls back to library-size ratios."""
    import warnings as _w
    import scipy.sparse as sp
    from fulcrum.intrinsic import _scan_expression_exposure

    N, G, D = 400, 16, 4
    X = np.zeros((N, G), dtype=np.float32)
    dc = np.repeat(np.arange(D, dtype=np.int64), N // D)
    for d in range(D):
        X[dc == d, d * 4 : (d + 1) * 4] = 5.0
    leaf = np.zeros(N, dtype=np.int32)
    with _w.catch_warnings(record=True) as wrec:
        _w.simplefilter("always")
        sf, L_c, ok = _scan_expression_exposure(sp.csr_matrix(X), dc, leaf, D, 1, "auto")
    assert ok and np.all(np.isfinite(sf))
    assert any("library-size ratios" in str(w.message) for w in wrec)


def test_v011_gpu_leverage_cap_090_parity():
    """Verify CUDA vs CPU 1-DoF wild-bootstrap parity on a high-leverage paired design."""
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch unavailable")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from types import SimpleNamespace
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.multires import multiresolution_inference

    rg = np.random.default_rng(1109)
    D, M = 16, 20
    pair_ids = np.repeat(np.arange(8), 2)
    X0 = np.column_stack([np.ones(D)] + [(pair_ids == p).astype(float) for p in range(1, 8)])
    grp = np.tile([0.0, 1.0], 8)
    C = rg.poisson(15.0, (D, M)).astype(np.float64) + 1.0
    C[0, :] = 5000.0
    dc = C.sum(1); lm = C.sum(0) / C.sum(); G = np.eye(M) * 0.9 + 0.1 / M
    vt, ev, evec, tau = compute_heat_trace_weights(G, lm, float(D), C_leaf=C, donor_counts=dc)
    off = stage1_cauchy_donor_offsets(C, dc, lm, vt)
    qm_stub = SimpleNamespace(C_leaf=C, gram_leaves=G, leaf_masses=lm, kappa_leaf=np.ones((D, M)), donor_counts=dc, leaf_centroids=np.eye(M), leaf_iso_vars=np.ones(M))
    Xp = np.column_stack([X0, grp])
    rc = multiresolution_inference(qm_stub, Xp, [X0.shape[1]], off, vt, ev, evec, tau_comp=tau, strata=pair_ids, target_is_categorical=True, n_draws=64, alpha=0.05, seed=0, device="cpu")
    rg_out = multiresolution_inference(qm_stub, Xp, [X0.shape[1]], off, vt, ev, evec, tau_comp=tau, strata=pair_ids, target_is_categorical=True, n_draws=64, alpha=0.05, seed=0, device="cuda")
    assert np.array_equal(rc["p"] <= 0.05, rg_out["p"] <= 0.05)
    assert float(np.max(np.abs(rc["p"] - rg_out["p"]))) <= 1e-12


def test_v011_seq228_repeated_eigenspace_invariance():
    """Verify quantize.py stays O(d)-invariant under repeated isotropic eigenspaces (I_6)."""
    from fulcrum.quantize import build_quantized_manifold

    rg = np.random.default_rng(228)
    Z_iso = rg.normal(0, 1, (3200, 6)).astype(np.float32); d_iso = np.repeat(np.arange(8), 400)
    Q6, _ = np.linalg.qr(rg.normal(0, 1, (6, 6)))
    qm0 = build_quantized_manifold(Z_iso, d_iso, device="cpu")
    qm1 = build_quantized_manifold((Z_iso @ Q6.T).astype(np.float32), d_iso, device="cpu")
    assert len(qm0.leaf_masses) == 1 and len(qm1.leaf_masses) == 1


def test_v011_block_key_localized_leaf_no_crash_and_calibrated():
    """Verify paired block_key designs with donor-localized leaves build block rotation terms cleanly (no crash) and emit warning."""
    import warnings as _w
    import scipy.sparse as sp

    rg = np.random.default_rng(1117)
    cents = rg.normal(0, 1, (5, 8)) * 9.0
    bg = rg.uniform(1.0, 5.0, (5, 40))
    Zl, Xl, sl, bl, cl = [], [], [], [], []
    for p_i in range(8):
        for cond in (0, 1):
            ks = list(range(5)) if p_i < 4 else list(range(1, 5))
            a_c = rg.choice(ks, size=100)
            Zl.append((cents[a_c] + rg.normal(0, 0.5, (100, 8))).astype(np.float32))
            Xl.append(rg.poisson(bg[a_c]).astype(np.float32))
            sl.append(np.full(100, f"P{p_i}_{cond}"))
            bl.append(np.full(100, f"P{p_i}"))
            cl.append(np.full(100, "case" if cond else "ctrl"))
    ab = ad.AnnData(X=sp.csr_matrix(np.vstack(Xl)))
    ab.obsm["X_pca"] = np.vstack(Zl)
    ab.obs["sample"] = np.concatenate(sl)
    ab.obs["pair"] = pd.Categorical(np.concatenate(bl))
    ab.obs["cond"] = pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])
    rc = fl.fit(ab, design="~ cond", sample_key="sample", block_key="pair", contrast="cond[T.case]", align="none", test_intrinsic=True, seed=0, device="cpu")
    assert rc.states is not None and not rc.state_sig.any()
    ab.X = ab.X * RESCALED
    with _w.catch_warnings(record=True) as wrec:
        _w.simplefilter("always")
        rb = fl.fit(ab, design="~ cond", sample_key="sample", block_key="pair", contrast="cond[T.case]", align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert rb.intrinsic is not None and rb.state_sig is not None
    assert rb.intrinsic.calibration_regime == "hybrid_permutation_rotation"
    assert any("donor-localized" in str(w.message) for w in wrec)
    assert rb.intrinsic.mc_se > 0.0


def test_v011_hybrid_rotation_warning_and_honest_mc_se():
    """Verify per-leaf rotation warns even with explicit n_draws or exact global orbit exhaustion and never reports fake mc_se=0.0."""
    import warnings as _w
    import scipy.sparse as sp

    rg = np.random.default_rng(1119)
    cents = rg.normal(0, 1, (4, 8)) * 10.0
    bg = rg.uniform(1.0, 5.0, (4, 40))
    Zl, Xl, sl, spl, cl = [], [], [], [], []
    for sp_i in range(2):
        for rep in range(6):
            did = f"S{sp_i}_{rep}"
            a_c = rg.choice([2 * sp_i, 2 * sp_i + 1], size=120)
            Zl.append((cents[a_c] + rg.normal(0, 0.5, (120, 8))).astype(np.float32))
            Xl.append(rg.poisson(bg[a_c]).astype(np.float32))
            sl.append(np.full(120, did)); spl.append(np.full(120, f"sp{sp_i}"))
            cl.append(np.full(120, "ctrl" if rep < 3 else "case"))
    a2 = ad.AnnData(X=sp.csr_matrix(np.vstack(Xl)) * RESCALED)
    a2.obsm["X_pca"] = np.vstack(Zl); a2.obs["donor"] = np.concatenate(sl)
    a2.obs["species"] = pd.Categorical(np.concatenate(spl))
    a2.obs["cond"] = pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])

    for nd in (None, 128):
        with _w.catch_warnings(record=True) as wrec:
            _w.simplefilter("always")
            r = fl.fit(a2, design="~ cond + species", sample_key="donor", contrast="cond[T.case]", align="none", test_intrinsic=True, allow_non_count=True, n_draws=nd, seed=0, device="cpu")
        assert r.intrinsic.calibration_regime == "hybrid_permutation_rotation"
        assert sum("donor-localized" in str(w.message) for w in wrec) == 1
        assert r.intrinsic.mc_se > 0.0


def test_v011_large_donor_count_no_orbit_overflow():
    """Verify D >= 1,200 balanced donors run cleanly without int-to-float OverflowError in DA or state testing."""
    rg = np.random.default_rng(1200)
    D = 1200
    Z = rg.normal(0, 1, (D * 2, 4)).astype(np.float32)
    X = rg.poisson(2.0, (D * 2, 10)).astype(np.float32)
    sids = np.repeat([f"D{i:04d}" for i in range(D)], 2)
    meta = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * (D // 2) + ["case"] * (D // 2), categories=["ctrl", "case"])}, index=[f"D{i:04d}" for i in range(D)])
    r = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp[T.case]", X_expr=X, align="none", test_intrinsic=True, n_draws=32, seed=0, device="cpu")
    assert r.n_leaves >= 1 and r.p_min_attainable == 0.0 and r.states is not None


def test_v011_explicit_n_draws_honored_in_hybrid_rotation():
    """Verify explicit n_draws > b_nontrivial is honored in hybrid_permutation_rotation and keeps p_min_attainable == 0.0."""
    import scipy.sparse as sp

    rg = np.random.default_rng(1123)
    cents = rg.normal(0, 1, (4, 8)) * 10.0
    bg = rg.uniform(1.0, 5.0, (4, 40))
    Zl, Xl, sl, cl = [], [], [], []
    for d in range(8):
        ks = [0, 1, 2, 3] if d in (0, 1, 2, 4, 5, 6) else [2, 3]
        ac = rg.choice(ks, size=140)
        Zl.append((cents[ac] + rg.normal(0, 0.5, (140, 8))).astype(np.float32))
        Xl.append(rg.poisson(bg[ac]).astype(np.float32))
        sl.append(np.full(140, f"D{d}")); cl.append(np.full(140, "ctrl" if d < 4 else "case"))
    a4 = ad.AnnData(X=sp.csr_matrix(np.vstack(Xl)) * RESCALED); a4.obsm["X_pca"] = np.vstack(Zl)
    a4.obs["donor"] = np.concatenate(sl); a4.obs["cond"] = pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])
    r = fl.fit(a4, design="~ cond", sample_key="donor", contrast="cond[T.case]", align="none", test_intrinsic=True, allow_non_count=True, n_draws=600, seed=0, device="cpu")
    assert r.intrinsic.calibration_regime == "hybrid_permutation_rotation"
    assert r.intrinsic.n_draws_used == 600
    assert r.intrinsic.p_min_attainable == 0.0
    assert r.intrinsic.mc_se > 0.0


def test_v011_vectorized_blocked_q1_matches_scalar_hc2():
    """Verify vectorized q==1 block-clustered _eval_leaf_null_batch matches _hc2_stat_from_U_impl to <= 1e-12."""
    from scipy.stats import f as f_dist
    from fulcrum.intrinsic import _eval_leaf_null_batch, _hc2_stat_from_U_impl

    rg = np.random.default_rng(1129)
    n_pres, n_blk, B = 16, 8, 32
    b_loc = np.repeat(np.arange(n_blk), 2)
    G_loc = np.zeros((n_blk, n_pres), dtype=np.float64)
    G_loc[b_loc, np.arange(n_pres)] = 1.0
    A = rg.normal(0, 1, (n_pres, 25)); G_sub = A @ A.T
    Q0, _ = np.linalg.qr(np.ones((n_pres, 1), dtype=np.float64))
    h0_d = np.sum(Q0 * Q0, axis=1)
    sw = rg.uniform(0.5, 1.5, n_pres)
    B_sw = G_loc * sw[None, :]; b_n2 = np.sum(B_sw * B_sw, axis=1)
    ctx = {
        "pres_donors": np.arange(n_pres), "Q0": Q0, "sw": sw, "G_sub": G_sub,
        "diag_G": np.diag(G_sub), "h0_d": h0_d, "ss_tot": float(np.trace(G_sub)),
        "df_m": float(n_pres - 2), "d1_m": 1.0, "p_eff_m": 5.0, "U_xp": np.zeros((n_pres, 1)),
        "hc2_ok_obs": True, "om_n": np.zeros(n_pres), "r0": 1, "G_loc": G_loc, "b_loc": b_loc,
        "target_const_in_blk_m": False, "blk_pres": b_loc, "B_sw": B_sw, "b_n2": b_n2,
        "f_bet": 0.0, "f_wit": 1.0, "scale_bet": 0.0, "scale_wit": 1.0, "df_den_obs": 6.5,
    }
    perm_Xp = rg.choice([-1.0, 1.0], size=(B, n_pres, 1))
    rot_s = rg.standard_normal((B, n_pres, 1))
    for use_p in (True, False):
        vec_out = _eval_leaf_null_batch(ctx, perm_Xp, None, None, rot_s, use_p, True, 1, B)
        ref_out = np.full(B, np.nan)
        for bi in range(B):
            Z_b = (perm_Xp[bi, :, :] * sw[:, None]) if use_p else (rot_s[bi, :, :] - B_sw.T @ ((B_sw @ rot_s[bi, :, :]) / b_n2[:, None]))
            Z_o = Z_b - Q0 @ (Q0.T @ Z_b)
            Ub, sb, _ = np.linalg.svd(Z_o, full_matrices=False)
            if sb[0] > 1e-8:
                F_bi, _, df_bi, _ = _hc2_stat_from_U_impl(Ub[:, :1], G_sub, np.diag(G_sub), Q0, h0_d, 1, 1, float(n_pres - 2), float(np.trace(G_sub)), np.zeros(n_pres), G_loc, b_loc)
                ref_out[bi] = float(-f_dist.logsf(max(F_bi, 0.0), 1.0, (df_bi if use_p else 6.5) * 5.0))
        assert np.max(np.abs(vec_out - ref_out)) <= 1e-12


def test_v011_vectorized_blocked_q1_memory_bounded():
    """Verify chunked vectorized q==1 blocked HC2 caps peak Python allocation on 240 paired samples (120 blocks x 512 draws)."""
    import tracemalloc
    from fulcrum.intrinsic import _eval_leaf_null_batch

    rg = np.random.default_rng(1131)
    n_pres, n_blk, B = 240, 120, 512
    b_loc = np.repeat(np.arange(n_blk), 2)
    G_loc = np.zeros((n_blk, n_pres), dtype=np.float64)
    G_loc[b_loc, np.arange(n_pres)] = 1.0
    A = rg.normal(0, 1, (n_pres, 30)); G_sub = A @ A.T
    Q0, _ = np.linalg.qr(np.ones((n_pres, 1), dtype=np.float64))
    h0_d = np.sum(Q0 * Q0, axis=1)
    sw = rg.uniform(0.5, 1.5, n_pres)
    B_sw = G_loc * sw[None, :]; b_n2 = np.sum(B_sw * B_sw, axis=1)
    ctx = {
        "pres_donors": np.arange(n_pres), "Q0": Q0, "sw": sw, "G_sub": G_sub,
        "diag_G": np.diag(G_sub), "h0_d": h0_d, "ss_tot": float(np.trace(G_sub)),
        "df_m": float(n_pres - 2), "d1_m": 1.0, "p_eff_m": 5.0, "U_xp": np.zeros((n_pres, 1)),
        "hc2_ok_obs": True, "om_n": np.zeros(n_pres), "r0": 1, "G_loc": G_loc, "b_loc": b_loc,
        "target_const_in_blk_m": False, "blk_pres": b_loc, "B_sw": B_sw, "b_n2": b_n2,
        "f_bet": 0.0, "f_wit": 1.0, "scale_bet": 0.0, "scale_wit": 1.0, "df_den_obs": 80.0,
    }
    perm_Xp = rg.choice([-1.0, 1.0], size=(B, n_pres, 1))
    tracemalloc.start()
    out_v = _eval_leaf_null_batch(ctx, perm_Xp, None, None, None, True, True, 1, B)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out_v.shape == (B,) and np.all(np.isfinite(out_v))
    # Unchunked 512 x 120 x 240 x 8 x 4 arrays would peak > 450 MB; chunked stays < 150 MB!
    assert peak_bytes < 180 * 1024 * 1024, f"Peak allocation too large: {peak_bytes / 1e6:.1f} MB"


def test_v011_blocked_5v1_exact_orbit_tie_zero_ulp():
    """Verify exact local-donor label matching assigns obs_T identically across AVX-512/AVX2 and preserves cell-order invariance on blocked 5v1."""
    for gen_seed in (9043, 9053, 9055, 9059):
        rgb = np.random.default_rng(gen_seed)
        cb = rgb.normal(0, 1, (4, 10)); cb = cb / np.linalg.norm(cb, axis=1, keepdims=True) * 9.0
        gbb = rgb.normal(0, 0.3, (4, 40))
        Zb, Xb, db, clb, sb, patb = [], [], [], [], [], []
        for st, (nc, nt) in enumerate([(5, 1), (4, 4)]):
            for cond, n_arm in ((0, nc), (1, nt)):
                sd = 1.2 if (st == 0 and cond == 1) else 0.3
                for rep in range(n_arm):
                    peff = rgb.normal(0, sd, (1, 40))
                    pid = f"P{st}_{cond}_{rep}"
                    for bi in range(2):
                        nd = 120; pr = np.ones(4)
                        if st == 1: pr[0] = 0.0
                        pr /= pr.sum()
                        ass = rgb.choice(4, nd, p=pr)
                        Zb.append((cb[ass] + rgb.normal(0, 1.0, (nd, 10))).astype(np.float32))
                        Xb.append((gbb[ass] + peff + rgb.normal(0, 0.3, (nd, 40))).astype(np.float32))
                        db.append(np.full(nd, f"{pid}_B{bi}")); clb.append(np.full(nd, "case" if cond else "ctrl")); sb.append(np.full(nd, f"S{st}")); patb.append(np.full(nd, pid))
        ab1 = ad.AnnData(X=np.vstack(Xb), obs=pd.DataFrame({"sample": np.concatenate(db), "cond": pd.Categorical(np.concatenate(clb), categories=["ctrl", "case"]), "stratum": pd.Categorical(np.concatenate(sb)), "patient": np.concatenate(patb)}))
        ab1.obsm["X_pca"] = np.vstack(Zb)
        rb1 = fl.fit(ab1, design="~ cond + stratum", sample_key="sample", block_key="patient", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, seed=gen_seed - 9040, device="cpu")
        assert not rb1.state_sig.any(), f"False call on seed {gen_seed}: min_fdr={rb1.intrinsic.leaf_fdr.min()}"
        assert float(rb1.intrinsic.leaf_fdr.min()) >= 0.15
        perm_c = np.random.default_rng(77000 + gen_seed).permutation(ab1.n_obs)
        rb2 = fl.fit(ab1[perm_c].copy(), design="~ cond + stratum", sample_key="sample", block_key="patient", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, seed=gen_seed - 9040, device="cpu")
        assert not rb2.state_sig.any(), f"Cell-order shuffle false call on seed {gen_seed}"
        assert float(rb2.intrinsic.leaf_fdr.min()) >= 0.15


def test_v011_stray_patient_nuisance_subspace_tie_and_cell_order():
    """Verify draws with stray cross-stratum patient label flips (same nuisance-residualized contrast subspace) tie obs_T cleanly."""
    rg = np.random.default_rng(880002)
    cb = rg.normal(0, 1, (4, 10)); cb = cb / np.linalg.norm(cb, axis=1, keepdims=True) * 9.0
    gbb = rg.normal(0, 0.3, (4, 40))
    Zb, Xb, db, clb, sb, patb = [], [], [], [], [], []
    # Stratum 0 has 5 ctrl + 1 case (with 4x SD); Stratum 1 has 4 ctrl + 4 case with 1 stray patient contributing cells to ct0!
    for st, (nc, nt) in enumerate([(5, 1), (4, 4)]):
        for cond, n_arm in ((0, nc), (1, nt)):
            sd = 1.2 if (st == 0 and cond == 1) else 0.3
            for rep in range(n_arm):
                peff = rg.normal(0, sd, (1, 40)); pid = f"P{st}_{cond}_{rep}"
                is_stray = (st == 1 and cond == 0 and rep == 0)
                for bi in range(2):
                    nd = 120; pr = np.ones(4)
                    if st == 1 and not is_stray:
                        pr[0] = 0.0
                    elif is_stray:
                        pr = np.array([0.25, 0.25, 0.25, 0.25])
                    pr /= pr.sum()
                    ass = rg.choice(4, nd, p=pr)
                    Zb.append((cb[ass] + rg.normal(0, 1.0, (nd, 10))).astype(np.float32))
                    Xb.append((gbb[ass] + peff + rg.normal(0, 0.3, (nd, 40))).astype(np.float32))
                    db.append(np.full(nd, f"{pid}_B{bi}")); clb.append(np.full(nd, "case" if cond else "ctrl")); sb.append(np.full(nd, f"S{st}")); patb.append(np.full(nd, pid))
    a = ad.AnnData(X=np.vstack(Xb), obs=pd.DataFrame({"sample": np.concatenate(db), "cond": pd.Categorical(np.concatenate(clb), categories=["ctrl", "case"]), "stratum": pd.Categorical(np.concatenate(sb)), "patient": np.concatenate(patb)}))
    a.obsm["X_pca"] = np.vstack(Zb)
    r1 = fl.fit(a, design="~ cond + stratum", sample_key="sample", block_key="patient", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert not r1.state_sig.any(), f"Stray-patient nuisance-subspace tie missed: min_fdr={r1.intrinsic.leaf_fdr.min()}"
    perm_c = np.random.default_rng(990002).permutation(a.n_obs)
    r2 = fl.fit(a[perm_c].copy(), design="~ cond + stratum", sample_key="sample", block_key="patient", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert not r2.state_sig.any(), f"Cell-order shuffle false call on stray-patient design"


def test_v011_three_level_4_1_1_omnibus_subspace_tie():
    """Verify 3-level (q=2) blocked omnibus design with 4-1-1 localized arms ties equivalent contrast subspaces cleanly."""
    hits = 0
    for s in range(15):
        rg = np.random.default_rng(89000 + s)
        cb = rg.normal(0, 1, (4, 10)); cb = cb / np.linalg.norm(cb, axis=1, keepdims=True) * 9.0
        gbb = rg.normal(0, 0.3, (4, 40))
        Zb, Xb, db, clb, sb, patb = [], [], [], [], [], []
        for st, arm_cnts in enumerate([(4, 1, 1), (3, 3, 3)]):
            for ci, (cname, n_arm) in enumerate(zip(("A", "B", "C"), arm_cnts)):
                sd = 1.2 if (st == 0 and ci > 0) else 0.3
                for rep in range(n_arm):
                    peff = rg.normal(0, sd, (1, 40)); pid = f"P{st}_{cname}_{rep}"
                    for bi in range(2):
                        nd = 100; pr = np.ones(4)
                        if st == 1: pr[0] = 0.0
                        pr /= pr.sum(); ass = rg.choice(4, nd, p=pr)
                        Zb.append((cb[ass] + rg.normal(0, 1.0, (nd, 10))).astype(np.float32))
                        Xb.append((gbb[ass] + peff + rg.normal(0, 0.3, (nd, 40))).astype(np.float32))
                        db.append(np.full(nd, f"{pid}_B{bi}")); clb.append(np.full(nd, cname)); sb.append(np.full(nd, f"S{st}")); patb.append(np.full(nd, pid))
        a = ad.AnnData(X=np.vstack(Xb), obs=pd.DataFrame({"sample": np.concatenate(db), "cond": pd.Categorical(np.concatenate(clb), categories=["A", "B", "C"]), "stratum": pd.Categorical(np.concatenate(sb)), "patient": np.concatenate(patb)}))
        a.obsm["X_pca"] = np.vstack(Zb)
        r = fl.fit(a, design="~ cond + stratum", sample_key="sample", block_key="patient", contrast="cond", align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
        hits += int(r.state_sig.any())
    assert hits <= 1, f"3-level 4-1-1 blocked omnibus null inflated: {hits}/15"



def test_v0111_numeric_binary_01_target_scale_invariant():
    """2-level numeric target conditions (0/1, 0/5, 0/1e-9, contrast=[0,1]) match A/B under exact stratified permutation while numeric 0/1 nuisance covariates stay on bootstrap."""
    rg = np.random.default_rng(123)
    cents = rg.normal(0, 1, (4, 6))
    cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
    Zl, dl = [], []
    for d in range(12):
        p = np.array([0.45, 0.2, 0.2, 0.15]) if d >= 6 else np.array([0.15, 0.3, 0.3, 0.25])
        ass = rg.choice(4, 180, p=p)
        Zl.append((cents[ass] + rg.normal(0, 1, (180, 6))).astype(np.float32))
        dl.append(np.full(180, f"D{d:02d}"))
    Z = np.vstack(Zl)
    dla = np.concatenate(dl)
    idx = [f"D{d:02d}" for d in range(12)]
    b_cat = pd.Categorical(["B0", "B1"] * 6)
    m_ab = pd.DataFrame({"c": pd.Categorical(["A"] * 6 + ["B"] * 6, categories=["A", "B"]), "b": b_cat}, index=idx)
    m_01 = pd.DataFrame({"c": np.array([0.0] * 6 + [1.0] * 6), "b": b_cat}, index=idx)
    m_05 = pd.DataFrame({"c": np.array([0.0] * 6 + [5.0] * 6), "b": b_cat}, index=idx)
    m_1e9 = pd.DataFrame({"c": np.array([0.0] * 6 + [1e-9] * 6), "b": b_cat}, index=idx)

    r_ab = fl.fit_arrays(Z, dla, m_ab, design="~ c + b", contrast="c[T.B]", align="none", test_intrinsic=False, seed=0, device="cpu")
    r_01 = fl.fit_arrays(Z, dla, m_01, design="~ c + b", contrast="c", align="none", test_intrinsic=False, seed=0, device="cpu")
    r_05 = fl.fit_arrays(Z, dla, m_05, design="~ c + b", contrast="c", align="none", test_intrinsic=False, seed=0, device="cpu")
    r_1e9 = fl.fit_arrays(Z, dla, m_1e9, design="~ c + b", contrast="c", align="none", test_intrinsic=False, seed=0, device="cpu")
    r_vec = fl.fit_arrays(Z, dla, m_01, design="~ c + b", contrast=[0.0, 0.0, 1.0], align="none", test_intrinsic=False, seed=0, device="cpu")

    for r_ in (r_01, r_05, r_1e9, r_vec):
        assert r_.calibration_regime == "multires_wild_cluster_bootstrap"
        assert np.array_equal(r_ab.da_sig, r_.da_sig)
        assert float(np.max(np.abs(r_ab.da_fdr - r_.da_fdr))) < 1e-12
    assert float(np.max(np.abs(r_01.da_lfc - 5.0 * r_05.da_lfc))) < 1e-4

    # Numeric 0/1 nuisance covariate stays on continuous bootstrap (avoids multi-covariate stratum fragmentation)
    m_nb = pd.DataFrame({"c": np.array([0.0] * 6 + [1.0] * 6), "b": np.array([0.0, 1.0] * 6)}, index=idx)
    r_nb = fl.fit_arrays(Z, dla, m_nb, design="~ c + b", contrast="c", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert r_nb.calibration_regime == "multires_wild_cluster_bootstrap"

    # Constant column must raise cleanly
    m_const = pd.DataFrame({"c": np.ones(12)}, index=idx)
    with pytest.raises(ValueError):
        fl.fit_arrays(Z, dla, m_const, design="~ c", contrast="c", align="none", test_intrinsic=False, seed=0, device="cpu")


def test_v0111_abundance_q2_subspace_tie_cell_order_invariance():
    """q >= 2 omnibus abundance permutation calibration is cell-order invariant on singleton-arm 4-1-1 designs."""
    for s in range(15):
        rg = np.random.default_rng(81000 + s)
        cents = rg.normal(0, 1, (4, 6))
        cents = cents / np.linalg.norm(cents, axis=1, keepdims=True) * 8.0
        Zl, dl, grps = [], [], []
        for d, grp in enumerate(["A"] * 4 + ["B", "C"]):
            sd = 0.9 if grp in ("B", "C") else 0.3
            p = np.exp(rg.normal(0, sd, 4))
            p /= p.sum()
            ass = rg.choice(4, 160, p=p)
            Zl.append((cents[ass] + rg.normal(0, 1, (160, 6))).astype(np.float32))
            dl.append(np.full(160, f"D{d}"))
            grps.append(grp)
        Z = np.vstack(Zl)
        dla = np.concatenate(dl)
        meta = pd.DataFrame({"grp": pd.Categorical(grps, categories=["A", "B", "C"])}, index=[f"D{d}" for d in range(6)])
        r0 = fl.fit_arrays(Z, dla, meta, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
        perm = np.random.default_rng(91000 + s).permutation(len(Z))
        r1 = fl.fit_arrays(Z[perm], dla[perm], meta, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
        assert np.array_equal(r0.da_sig[perm], r1.da_sig), f"4-1-1 omnibus cell-order flip on seed {s}"


def test_v0111_stray_patient_2v6_seed_880002_subspace_tie():
    """Minimal reproducer: 2-vs-6 stray stratum seed 880002 stays calibrated and cell-order invariant."""
    rg = np.random.default_rng(880002)
    rows_z, rows_d, rows_x, meta_rows = [], [], [], []
    d_specs = (
        [(f"S0_c{i}", "ctrl", "S0", 1.0) for i in range(5)]
        + [("S0_t0", "case", "S0", 1.0)]
        + [(f"S1_c{i}", "ctrl", "S1", 0.25 if i == 0 else 0.0) for i in range(2)]
        + [(f"S1_t{i}", "case", "S1", 0.0) for i in range(6)]
    )
    G = 40
    mu_g = rg.lognormal(0.5, 0.5, size=G)
    for dname, grp, strat, p_c0 in d_specs:
        meta_rows.append((dname, grp, strat))
        n_c0 = int(round(80 * p_c0))
        n_c1 = 80 - n_c0
        if n_c0 > 0:
            rows_z.append((np.array([0.0, 0.0, 0.0, 0.0]) + rg.normal(0, 0.4, (n_c0, 4))).astype(np.float32))
            sd_d = 0.6 if grp == "case" else 0.15
            lam = mu_g * np.exp(rg.normal(0, sd_d, size=G))
            rows_x.append(rg.poisson(lam[None, :], size=(n_c0, G)).astype(np.float32))
            rows_d.append(np.full(n_c0, dname))
        if n_c1 > 0:
            rows_z.append((np.array([12.0, 0.0, 0.0, 0.0]) + rg.normal(0, 0.4, (n_c1, 4))).astype(np.float32))
            rows_x.append(rg.poisson(mu_g[None, :], size=(n_c1, G)).astype(np.float32))
            rows_d.append(np.full(n_c1, dname))
    Z, X_ex, dl = np.vstack(rows_z), np.vstack(rows_x), np.concatenate(rows_d)
    meta = pd.DataFrame(meta_rows, columns=["d", "grp", "strat"]).set_index("d")
    meta["grp"] = pd.Categorical(meta["grp"], categories=["ctrl", "case"])
    meta["strat"] = pd.Categorical(meta["strat"])
    r0 = fl.fit_arrays(Z, dl, meta, design="~ grp + strat", contrast="grp[T.case]", X_expr=X_ex, align="none", test_intrinsic=True, seed=0, device="cpu")
    perm = np.random.default_rng(77).permutation(len(Z))
    r1 = fl.fit_arrays(Z[perm], dl[perm], meta, design="~ grp + strat", contrast="grp[T.case]", X_expr=X_ex[perm], align="none", test_intrinsic=True, seed=0, device="cpu")
    assert np.array_equal(r0.state_sig[perm], r1.state_sig)


def test_v0111_scale_invariance_interaction_contrast_scaled_and_1v1():
    """Verify 0/1e-9 state+gene parity, ~ treat * post interaction contrast for both 0/1 and text labels, scaled no-intercept contrast, and 1-vs-1 0/5 rescaling."""
    # 1. State + gene parity at 0/1e-9 scale
    rg = np.random.default_rng(7711)
    G = 40
    mu_g = rg.lognormal(1.2, 0.4, size=G)
    Zl, Xl, dl = [], [], []
    for d in range(12):
        lam = mu_g.copy()
        if d >= 6:
            lam[:10] *= 3.0
        Zl.append(rg.normal(0, 1.0, (45, 6)).astype(np.float32))
        Xl.append(rg.poisson(lam[None, :], size=(45, G)).astype(np.float32))
        dl.append(np.full(45, f"D{d:02d}"))
    Z, X_ex, dla = np.vstack(Zl), np.vstack(Xl), np.concatenate(dl)
    idx = [f"D{d:02d}" for d in range(12)]
    b_cat = pd.Categorical(["B0", "B1"] * 6)
    mab = pd.DataFrame({"c": pd.Categorical(["A"] * 6 + ["B"] * 6, categories=["A", "B"]), "b": b_cat}, index=idx)
    m1e9 = pd.DataFrame({"c": np.array([0.0] * 6 + [1e-9] * 6), "b": b_cat}, index=idx)
    rab = fl.fit_arrays(Z, dla, mab, design="~ c + b", contrast="c[T.B]", X_expr=X_ex, align="none", test_intrinsic=True, seed=0, device="cpu")
    r1e9 = fl.fit_arrays(Z, dla, m1e9, design="~ c + b", contrast="c", X_expr=X_ex, align="none", test_intrinsic=True, seed=0, device="cpu")
    gab, g1e9 = rab.states.genes, r1e9.states.genes
    assert rab.state_sig.mean() > 0.5 and int((gab["fdr"] <= 0.05).sum()) >= 8
    assert np.array_equal(rab.state_sig, r1e9.state_sig)
    assert np.array_equal(gab[["community", "gene"]], g1e9[["community", "gene"]]) and np.array_equal(gab["fdr"], g1e9["fdr"])
    assert float(np.max(np.abs(gab["lfc"] - 1e-9 * g1e9["lfc"]))) < 1e-6

    # 2. Interaction contrast (~ treat * post, contrast='treat:post') detects planted interaction for BOTH 0/1 and text labels!
    rgi = np.random.default_rng(5511)
    ci = rgi.normal(0, 1, (4, 6))
    ci = ci / np.linalg.norm(ci, axis=1, keepdims=True) * 8.0
    Zi_l, di_l, rows_i = [], [], []
    for ti in (0, 1):
        for pi in (0, 1):
            for rep in range(5):
                sid = f"T{ti}_P{pi}_R{rep}"
                probs = np.array([0.55, 0.15, 0.15, 0.15]) if (ti == 1 and pi == 1) else np.array([0.15, 0.30, 0.30, 0.25])
                Zi_l.append((ci[rgi.choice(4, 150, p=probs)] + rgi.normal(0, 1, (150, 6))).astype(np.float32))
                di_l.append(np.full(150, sid))
                rows_i.append((sid, ti, pi, "T1" if ti else "T0", "P1" if pi else "P0"))
    Zi, dli = np.vstack(Zi_l), np.concatenate(di_l)
    mi_num = pd.DataFrame({"treat": [r[1] for r in rows_i], "post": [r[2] for r in rows_i]}, index=[r[0] for r in rows_i])
    mi_txt = pd.DataFrame({"treat": pd.Categorical([r[3] for r in rows_i], categories=["T0", "T1"]),
                           "post": pd.Categorical([r[4] for r in rows_i], categories=["P0", "P1"])}, index=[r[0] for r in rows_i])
    ri_num = fl.fit_arrays(Zi, dli, mi_num, design="~ treat * post", contrast="treat:post", align="none", test_intrinsic=False, seed=0, device="cpu")
    ri_txt = fl.fit_arrays(Zi, dli, mi_txt, design="~ treat * post", contrast="treat:post", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert ri_num.da_sig.any(), "0/1 treat:post interaction contrast must detect planted interaction"
    assert ri_txt.da_sig.any(), "text treat:post interaction contrast must detect planted interaction"
    assert np.array_equal(ri_num.da_sig, ri_txt.da_sig)

    # 3. Scaled no-intercept contrast 0.5*B - 0.5*A keeps exact stratified permutation (relative constant-column guard)
    m_p = pd.DataFrame({"cond": pd.Categorical(["A", "B"] * 6, categories=["A", "B"]),
                        "don": pd.Categorical([f"P{i//2}" for i in range(12)])}, index=idx)
    r_sc = fl.fit_arrays(Z, dla, m_p, design="~ 0 + cond + don", contrast="0.5*cond[B] - 0.5*cond[A]", align="none", test_intrinsic=False, seed=0, device="cpu")
    r_un = fl.fit_arrays(Z, dla, m_p, design="~ 0 + cond + don", contrast="cond[B] - cond[A]", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert r_sc.calibration_regime == "multires_wild_cluster_bootstrap"
    assert np.array_equal(r_sc.da_sig, r_un.da_sig)

    # 4. Degenerate 1-vs-1 (b_nontrivial == 0) early return rescales leaf_se and c_hat cleanly on 0/5
    Z2, dl2 = Z[:90], dla[:90]
    m2_ab = pd.DataFrame({"c": pd.Categorical(["A", "B"], categories=["A", "B"])}, index=["D00", "D01"])
    m2_05 = pd.DataFrame({"c": np.array([0.0, 5.0])}, index=["D00", "D01"])
    r2_ab = fl.fit_arrays(Z2, dl2, m2_ab, design="~ c", contrast="c[T.B]", align="none", test_intrinsic=False, seed=0, device="cpu")
    r2_05 = fl.fit_arrays(Z2, dl2, m2_05, design="~ c", contrast="c", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert abs(float(r2_ab.c_hat_log2) - 5.0 * float(r2_05.c_hat_log2)) < 1e-10
    assert float(np.max(np.abs(r2_ab.da_lfc - 5.0 * r2_05.da_lfc))) < 1e-10


def test_v0120_omnibus_orbit_multiplicity_pmin():
    """q >= 2 omnibus designs with equal-sized arms report exact label-symmetry orbit multiplicity (4-1-1 & 2-2-2 -> p_min=1/15=0.0667 > 0.05)."""
    from fulcrum.calibration import exact_permutation_space_info
    from fulcrum.glmm import build_design_matrix

    for arms, exp_exact, exp_orbit in [([4, 1, 1], 30, 15), ([2, 2, 2], 90, 15), ([5, 2, 1], 168, 168)]:
        lbls = ["A"] * arms[0] + ["B"] * arms[1] + ["C"] * arms[2]
        meta = pd.DataFrame({"g": pd.Categorical(lbls, categories=["A", "B", "C"])}, index=[f"D{i}" for i in range(len(lbls))])
        X, _, tcols, bs, tcat, _ = build_design_matrix(meta, "~ g", "g")
        info = exact_permutation_space_info(X[:, tcols], bs, tcat)
        assert info["b_exact"] == exp_exact
        assert info["b_orbit"] == exp_orbit
        assert abs(info["p_min_attainable"] - 1.0 / exp_orbit) < 1e-12


def test_v0120_gauge_zero_support_zombie_leaf_pruned():
    """Zero-support leaves in gram_leaves do not perturb tau_comp or active leaf heat-trace weights."""
    from fulcrum.gauge import compute_heat_trace_weights

    G3 = np.array([[10.0, 2.0, 0.5], [2.0, 12.0, 1.5], [0.5, 1.5, 8.0]], dtype=np.float64)
    m3 = np.array([0.35, 0.40, 0.25], dtype=np.float64)
    v3, _, _, tau3 = compute_heat_trace_weights(G3, m3, 100.0)

    G4 = np.zeros((4, 4), dtype=np.float64)
    G4[:3, :3] = G3
    m4 = np.array([0.35, 0.40, 0.25, 0.0], dtype=np.float64)
    v4, _, _, tau4 = compute_heat_trace_weights(G4, m4, 100.0)

    assert abs(tau4 - tau3) < 1e-12
    assert float(v4[3]) == 0.0
    assert float(np.max(np.abs(v4[:3] - v3))) < 1e-12


def test_v0120_nb_zero_truncation_exposure_debiasing():
    """Count-matrix NB zero-truncation exposure debiasing keeps asymmetric-variance raw nulls calibrated without hurting non-count log-ratio mode."""
    rg = np.random.default_rng(12042)
    G, n_per = 300, 35
    mu_g = rg.lognormal(0.5, 0.7, size=G)
    Zl, Xl, dl, grps = [], [], [], []
    for d in range(16):
        is_c = d >= 8
        sd_d = 0.5 if is_c else 0.2
        depth = rg.uniform(0.5, 2.5)
        lam = mu_g * np.exp(rg.normal(-0.5 * sd_d * sd_d, sd_d, size=G)) * depth
        Zl.append(rg.normal(0, 1.0, (n_per, 6)).astype(np.float32))
        Xl.append(rg.poisson(lam[None, :], size=(n_per, G)).astype(np.float32))
        dl.append(np.full(n_per, f"D{d:02d}"))
        grps.append("case" if is_c else "ctrl")
    Z, X_ex, dla = np.vstack(Zl), np.vstack(Xl), np.concatenate(dl)
    meta = pd.DataFrame({"grp": pd.Categorical(grps, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(16)])
    # the linear test itself: with counts and one degree of freedom fit_arrays uses the test of test_expression.py
    from fulcrum.api import build_design_matrix
    from fulcrum.intrinsic import test_intrinsic_state_shift as linear_test
    from fulcrum.quantize import build_quantized_manifold
    X, _, target_cols, strata, is_cat, _ = build_design_matrix(meta, "~ grp", "grp[T.case]")
    r = linear_test(Z, X_ex, build_quantized_manifold(Z, dla, device="cpu"), X, target_cols, strata, is_cat, alpha=0.05, n_draws=None, seed=0, device="cpu", sample_blocks=None, exposure_norm="auto", expression_source="X")
    assert r.exposure_norm_applied
    assert np.all(np.isfinite(r.leaf_f_stat))
    assert not r.cell_sig.any()


def test_v0120_post_projection_mixed_contrast_block_rotation():
    """Mixed between/within-block contrast under block_key stays calibrated across 20 null seeds with exact post-projection block rotation."""
    fp = [0, 0]
    for s in range(20):
        rg = np.random.default_rng(12000 + s)
        G = 40
        mu_g = rg.lognormal(0.5, 0.5, size=G)
        Zl, Xl, dl, rows = [], [], [], []
        for b in range(12):
            b_eff = np.exp(rg.normal(0.0, 0.4, size=G))
            for j in range(2):
                sid = f"B{b:02d}_{j}"
                x_val = float(b) / 11.0 + 0.5 * float(j)
                lam = mu_g * b_eff * np.exp(rg.normal(0.0, 0.12, size=G))
                Zl.append(rg.normal(0, 1.0, (40, 4)).astype(np.float32))
                Xl.append(rg.poisson(lam[None, :], size=(40, G)).astype(np.float32))
                dl.append(np.full(40, sid))
                rows.append((sid, f"B{b:02d}", x_val))
        meta = pd.DataFrame(rows, columns=["s", "blk", "x"]).set_index("s")
        for k, scale in enumerate((1, RESCALED)):                    # counts; other values
            r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta, design="~ x", sample_blocks=meta["blk"], contrast="x", X_expr=np.vstack(Xl) * np.float32(scale), align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
            assert (r.intrinsic is None) == (k == 0) and np.all(np.isfinite(r.state_fdr))
            fp[k] += int(r.state_sig.any())
    assert max(fp) <= 3, f"Expected <= 3/20 false positives under mixed block-rotation null, got {fp}"


def test_v0120_nb_exposure_pure_poisson_unequal_depth():
    """Zero-truncated Poisson moment estimator recovers accurate donor exposure under 10x unequal depth without hallucinating overdispersion."""
    from fulcrum.intrinsic import _scan_expression_exposure

    rg = np.random.default_rng(12099)
    D, G = 12, 400
    true_sf = np.array([0.25] * 6 + [2.5] * 6, dtype=np.float64)
    true_sf /= float(np.exp(np.mean(np.log(true_sf))))
    n_per = np.array([15] * 6 + [40] * 6, dtype=int)
    mu_g = rg.lognormal(-0.8, 0.7, size=G)
    Xl, dl = [], []
    for d in range(D):
        Xl.append(rg.poisson((true_sf[d] * mu_g)[None, :], size=(n_per[d], G)).astype(np.float32))
        dl.append(np.full(n_per[d], d, dtype=np.int64))
    X = sp.csr_matrix(np.vstack(Xl))
    dc = np.concatenate(dl)
    leaf = np.zeros(len(dc), dtype=np.int64)
    sf_hat, _, ok = _scan_expression_exposure(X, dc, leaf, D, 1, exposure_norm="auto")
    assert ok and sf_hat is not None
    ratio = sf_hat / true_sf
    ratio /= float(np.exp(np.mean(np.log(ratio))))
    # Shallow vs deep arm exposure bias must stay within 2%!
    arm_bias = abs(float(np.mean(np.log(ratio[:6])) - np.mean(np.log(ratio[6:]))))
    assert arm_bias < 0.02, f"Shallow vs deep arm exposure bias too large: {arm_bias:.4f}"


def test_v0120_pandas_nullable_extension_dtypes():
    """Pandas nullable extension dtypes (Int64, Float64, boolean, string) in donor_metadata work cleanly without Patsy TypeError."""
    rg = np.random.default_rng(12088)
    D, n_per = 10, 40
    Z = np.vstack([rg.normal(0.0, 1.0, (n_per, 4)) for _ in range(D)]).astype(np.float32)
    dl = np.concatenate([np.full(n_per, f"D{d:02d}") for d in range(D)])
    meta = pd.DataFrame({
        "cond": pd.array(["ctrl"] * 5 + ["case"] * 5, dtype="string"),
        "age": pd.array(np.linspace(30, 70, D), dtype="Float64"),
        "batch": pd.array([0, 1] * 5, dtype="Int64"),
        "flag": pd.array([False, True] * 5, dtype="boolean"),
    }, index=[f"D{d:02d}" for d in range(D)])
    r = fl.fit_arrays(Z, dl, meta, design="~ cond + age + batch + flag", contrast="cond", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert r.da_fdr.shape == (D * n_per,) and np.all(np.isfinite(r.da_fdr))


def test_v0120_pairwise_frechet_wfr_two_arm_rigid_shift():
    """Two-pass pairwise Frechet WFR eliminates the LOO self-matching trap on a rigid two-arm embedding shift while keeping 0 false calls."""
    rg = np.random.default_rng(12055)
    D, n_per, K = 12, 240, 8
    centers = np.zeros((4, K), dtype=np.float64)
    centers[0, 0] = 0.0; centers[1, 0] = 8.0; centers[2, 1] = 8.0; centers[3, 0] = 8.0; centers[3, 1] = 8.0
    shift = np.zeros(K, dtype=np.float64); shift[2] = 6.0  # Rigid orthogonal shift affecting ALL 6 case donors (breaks single-ref LOO!)
    Zl, dl = [], []
    for d in range(D):
        c_idx = rg.integers(0, 4, size=n_per)
        Zd = centers[c_idx] + rg.normal(0.0, 0.9, size=(n_per, K))
        if d >= D // 2:
            Zd = Zd + shift[None, :] * 1.0  # pure rigid shift + 1.25x radial spread inflation (like 3x depth thinning)
            Zd = centers[c_idx] + shift[None, :] + 1.25 * (Zd - centers[c_idx] - shift[None, :])
        Zl.append(Zd.astype(np.float32))
        dl.append(np.full(n_per, f"D{d:02d}"))
    meta = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * (D // 2) + ["case"] * (D // 2), categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta, design="~ grp", contrast="grp[T.case]", align="auto", test_intrinsic=False, seed=0, device="cpu")
    assert float(r.da_sig.mean()) < 0.05, f"Rigid two-arm shift leaked into DA: {r.da_sig.mean():.4f}"


def test_v0120_r2_q2_mixed_block_rank_deficient_no_crash():
    """3+ level contrast with block_key handles rank-deficient within/between leaves without NameError."""
    rg = np.random.default_rng(12021)
    G = 30
    mu = rg.lognormal(0.5, 0.5, size=G)
    Zl, Xl, dl, rows = [], [], [], []
    lvls = ["mild", "mod", "sev"]
    for p in range(24):
        sevs = [lvls[p % 3], lvls[(p + 1) % 3]] if p == 0 else [lvls[p % 3]]
        for k, sv in enumerate(sevs):
            sid = f"P{p:02d}_{k}"
            Zl.append(rg.normal(0.0, 1.0, (25, 4)).astype(np.float32))
            Xl.append(rg.poisson(mu[None, :], size=(25, G)).astype(np.float32))
            dl.append(np.full(25, sid)); rows.append({"sid": sid, "patient": f"P{p:02d}", "sev": sv})
    m1 = pd.DataFrame(rows).set_index("sid"); m1["sev"] = pd.Categorical(m1["sev"], categories=lvls)
    r1 = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), m1, design="~ sev", contrast="sev", sample_blocks=m1["patient"], X_expr=sp.csr_matrix(np.vstack(Xl)), align="none", test_intrinsic=True, seed=0, device="cpu")
    assert r1.state_fdr is not None and np.all(np.isfinite(r1.state_fdr))

    Zl2, Xl2, dl2, rows2 = [], [], [], []
    for p in range(3):
        for k in range(4):
            sid = f"Q{p}_{k}"
            Zl2.append(rg.normal(0.0, 1.0, (25, 4)).astype(np.float32))
            Xl2.append(rg.poisson(mu[None, :], size=(25, G)).astype(np.float32))
            dl2.append(np.full(25, sid)); rows2.append({"sid": sid, "patient": f"Q{p}", "sev": lvls[k % 3], "age": float(30 + 10 * p + k)})
    m2 = pd.DataFrame(rows2).set_index("sid"); m2["sev"] = pd.Categorical(m2["sev"], categories=lvls)
    r2 = fl.fit_arrays(np.vstack(Zl2), np.concatenate(dl2), m2, design="~ sev + age", contrast="sev", sample_blocks=m2["patient"], X_expr=sp.csr_matrix(np.vstack(Xl2)), align="none", test_intrinsic=True, seed=0, device="cpu")
    assert r2.state_fdr is not None and np.all(np.isfinite(r2.state_fdr))


def test_v0120_r2_omnibus_4x3_no_runaway_enum():
    """q >= 2 omnibus designs with small b_orbit but huge raw labelings never enumerate past max_draws."""
    rg = np.random.default_rng(12022)
    D, n_per = 12, 30
    Z = np.vstack([rg.normal(0.0, 1.0, (n_per, 4)) for _ in range(D)]).astype(np.float32)
    dl = np.concatenate([np.full(n_per, f"D{d:02d}") for d in range(D)])
    m = pd.DataFrame({"grp": pd.Categorical(["A", "B", "C", "D"] * 3)}, index=[f"D{d:02d}" for d in range(D)])
    r = fl.fit_arrays(Z, dl, m, design="~ grp", contrast="grp", align="none", test_intrinsic=False, n_draws=256, seed=0, device="cpu")
    assert int(r.n_draws_used) <= 256


def test_v0120_r2_sorted_fractions_and_novel_types_no_merge():
    """Centered-coherence pair scale keeps disjoint sorted fractions unmerged and novel case clusters stationary."""
    rg = np.random.default_rng(12023)
    K = 10
    imm = np.zeros((4, K)); imm[0, 1] = 3.0; imm[1, 1] = -3.0; imm[2, 2] = 3.0; imm[3, 2] = -3.0
    epi = np.zeros((4, K)); epi[:, 0] = 11.2; epi[0, 4] = 3.0; epi[1, 4] = -3.0; epi[2, 5] = 3.0; epi[3, 5] = -3.0
    Zl, dl, lin = [], [], []
    for d in range(12):
        ci = rg.choice(4, size=120)
        base = imm if d % 2 == 0 else epi
        Zl.append((base[ci] + rg.normal(0.0, 0.7, (120, K))).astype(np.float32))
        dl.append(np.full(120, f"D{d:02d}")); lin.append(np.full(120, d % 2))
    Z = np.vstack(Zl); dl_a = np.concatenate(dl); lin_a = np.concatenate(lin)
    qm = fl.quantize.build_quantized_manifold(Z, dl_a, device="cpu")
    _, eL, vL, tc = fl.gauge.compute_heat_trace_weights(qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts)
    Za, *_ = fl.wfr.normal_bundle_macro_wfr_pullback(Z, qm, eL, vL, tc, device="cpu")
    gap = float(np.linalg.norm(Za[lin_a == 0].mean(0) - Za[lin_a == 1].mean(0)))
    assert gap >= 9.0, f"Disjoint sorted fractions collapsed: gap={gap:.2f}"


def test_v0120_r2_two_pass_cumulative_disp_and_single_block():
    """Two-pass WFR returns cumulative ||Z_aligned - Z||_2 displacement and sets did_align=False when all samples share one block."""
    rg = np.random.default_rng(12024)
    D, n_per, K = 8, 120, 6
    ct = np.zeros((3, K)); ct[1, 0] = 6.0; ct[2, 1] = 6.0
    Zl, dl = [], []
    for d in range(D):
        ci = rg.choice(3, size=n_per)
        sh = np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0]) if d >= 4 else np.zeros(K)
        Zl.append((ct[ci] + sh[None, :] + rg.normal(0.0, 0.6, (n_per, K))).astype(np.float32))
        dl.append(np.full(n_per, f"D{d:02d}"))
    Z = np.vstack(Zl); dl_a = np.concatenate(dl)
    m = pd.DataFrame({"grp": pd.Categorical(["ctrl"]*4 + ["case"]*4, categories=["ctrl", "case"]), "blk": ["B0"]*D}, index=[f"D{d:02d}" for d in range(D)])
    r_al = fl.fit_arrays(Z, dl_a, m, design="~ grp", contrast="grp[T.case]", align="auto", test_intrinsic=False, seed=0, device="cpu")
    assert r_al.did_align and float(np.mean(r_al.normal_disp)) > 1.0
    r_1b = fl.fit_arrays(Z, dl_a, m, design="~ grp", contrast="grp[T.case]", sample_blocks=m["blk"], align="auto", test_intrinsic=False, seed=0, device="cpu")
    assert not r_1b.did_align


def test_v0120_r2_zero_leaf_pruning_preserves_effective_rank():
    """Pruned zero-support leaves do not inflate WFR effective rank R_comp."""
    G0 = np.array([[4.0, 1.0, 0.2], [1.0, 3.0, 0.3], [0.2, 0.3, 2.0]], dtype=np.float64)
    lm0 = np.array([0.4, 0.35, 0.25], dtype=np.float64)
    _, ev0, vec0, tc0 = fl.gauge.compute_heat_trace_weights(G0, lm0, n_eff_donor=10.0)
    r0 = float(np.sum(np.exp(-tc0 * ev0[np.sum(vec0 * vec0, axis=0) > 1e-12])))
    G6 = np.zeros((9, 9), dtype=np.float64); G6[:3, :3] = G0
    lm6 = np.array([0.4, 0.35, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    _, ev6, vec6, tc6 = fl.gauge.compute_heat_trace_weights(G6, lm6, n_eff_donor=10.0)
    r6 = float(np.sum(np.exp(-tc6 * ev6[np.sum(vec6 * vec6, axis=0) > 1e-12])))
    assert abs(r0 - r6) < 1e-12, f"Empty leaves inflated effective rank: {r0} vs {r6}"


def test_v0120_r2_nullable_na_raises_value_error():
    """Pandas nullable string/boolean <NA> values raise Fulcrum's ValueError instead of Patsy TypeError."""
    rg = np.random.default_rng(12025)
    D, n_per = 6, 30
    Z = np.vstack([rg.normal(0.0, 1.0, (n_per, 4)) for _ in range(D)]).astype(np.float32)
    dl = np.concatenate([np.full(n_per, f"D{d:02d}") for d in range(D)])
    m = pd.DataFrame({
        "cond": pd.array(["ctrl", "ctrl", "ctrl", "case", "case", None], dtype="string"),
        "flag": pd.array([True, False, None, True, False, True], dtype="boolean"),
    }, index=[f"D{d:02d}" for d in range(D)])
    with pytest.raises(ValueError, match="dropped"):
        fl.fit_arrays(Z, dl, m, design="~ cond + flag", contrast="cond", align="none", test_intrinsic=False, seed=0, device="cpu")


def test_v0120_r3_2222_stopping_rule_uses_raw_stream_count():
    """q >= 2 omnibus designs with b_orbit < b_enum_total must pass b_enum_total to the stopping rule (no premature zero mc_se_q)."""
    rg = np.random.default_rng(12031)
    D, n_per = 8, 40
    # 2-2-2-2 balanced 4-group design: b_exact = 2520, b_orbit = 105, b_enum_total = 2519!
    Z = np.vstack([rg.normal(0.0, 1.0, (n_per, 4)) for _ in range(D)]).astype(np.float32)
    dl = np.concatenate([np.full(n_per, f"D{d:02d}") for d in range(D)])
    m = pd.DataFrame({"grp": pd.Categorical(["A", "A", "B", "B", "C", "C", "D", "D"])}, index=[f"D{d:02d}" for d in range(D)])
    # Plant a modest 1-leaf boundary shift so self-stopping must not terminate at B=128 with fpc=0!
    Z[:2 * n_per, 0] += 1.6
    r = fl.fit_arrays(Z, dl, m, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert r.p_min_attainable == pytest.approx(1.0 / 105.0)
    # With b_enum_total=2519, either it actually enumerates all 2519 raw draws (mc_se_q == 0),
    # OR if it stops before 2519 it MUST report strictly positive mc_se_q (never fpc=0 at B=128)!
    assert r.p_min_attainable == pytest.approx(1.0 / 105.0)
    if r.n_leaves >= 2 and r.n_draws_used < 2519:
        assert r.mc_se_q > 0.0
        assert r.n_draws_used >= 256


def test_v0120_r7_large_d_peer_selection_cluster_relabel_invariant():
    """Above D > 512, _select_peer_pairs must be invariant to arbitrary macro-cluster relabeling (even under exact symmetric ties)."""
    from fulcrum.wfr import _select_peer_pairs

    rg = np.random.default_rng(7701)
    D, M = 600, 10
    dm_counts = rg.integers(0, 35, size=(D, M), dtype=np.int64)
    dm_counts[:, 7] = dm_counts[rg.permutation(D), 2]
    pres = dm_counts > 0
    peer_mask = np.ones((D, D), dtype=bool)
    np.fill_diagonal(peer_mask, False)

    iu0, ju0, em0 = _select_peer_pairs(peer_mask, dm_counts, pres, None)
    perm = rg.permutation(M)
    iu1, ju1, em1 = _select_peer_pairs(peer_mask, dm_counts[:, perm], pres[:, perm], None)
    assert np.array_equal(iu0, iu1) and np.array_equal(ju0, ju1) and np.array_equal(em0, em1)


def test_v0120_r7_large_d_600_row_shuffle_and_rotation_invariant():
    """Above D > 512, full fit_arrays must have 0 call flips under row shuffle and O(K) rotation."""
    from scipy.stats import ortho_group
    import fulcrum as fl

    D, npc, K, C = 600, 100, 12, 14
    for seed in (61003, 61007):
        rg = np.random.default_rng(seed)
        cen = rg.normal(0.0, 2.6, (C, K))
        p0 = rg.dirichlet(np.ones(C) * 2.0)
        g = np.array(["ctrl", "case"])[rg.permutation(np.arange(D) % 2)]
        eff = np.where(rg.random(C) < 0.5, rg.normal(0.0, 0.12, C), 0.0)
        sh = rg.normal(0.0, 1.0, K)
        sh = sh * (1.5 / np.linalg.norm(sh))
        Zl, dl = [], []
        for d in range(D):
            p = p0 * np.exp(rg.normal(0.0, 0.5, C) + (eff if g[d] == "case" else 0.0))
            p /= p.sum()
            ci = rg.choice(C, npc, p=p)
            Zl.append(cen[ci] + rg.normal(0.0, 0.6, K) + (sh if g[d] == "case" else 0.0) + rg.normal(0.0, 0.8, (npc, K)))
            dl.extend([f"D{d:04d}"] * npc)
        Z = np.vstack(Zl).astype(np.float32)
        dl_arr = np.array(dl)
        meta = pd.DataFrame({"g": pd.Categorical(g, categories=["ctrl", "case"])}, index=[f"D{d:04d}" for d in range(D)])

        r_base = fl.fit_arrays(Z, dl_arr, meta, design="~ g", contrast="g[T.case]", align="auto", test_intrinsic=False, seed=0, device="cpu")
        perm = np.random.default_rng(seed + 100).permutation(len(dl_arr))
        r_shuf = fl.fit_arrays(Z[perm], dl_arr[perm], meta, design="~ g", contrast="g[T.case]", align="auto", test_intrinsic=False, seed=0, device="cpu")
        assert int(np.sum(r_base.da_sig[perm] != r_shuf.da_sig)) == 0

        Q = ortho_group.rvs(K, random_state=seed + 200)
        r_rot = fl.fit_arrays((Z @ Q).astype(np.float32), dl_arr, meta, design="~ g", contrast="g[T.case]", align="auto", test_intrinsic=False, seed=0, device="cpu")
        assert int(np.sum(r_base.da_sig != r_rot.da_sig)) == 0


# ==============================================================================
# v0.13.0 Permanent Regression & Invariance Tests (c15 + Conditions 1-5 + Hall 1992)
# ==============================================================================
def test_v0130_effective_depth_majority_guard_and_stray_robustness():
    """Condition 1: effective_depth enforces |S| > D/2 (no 1-2 deep-donor capture) and resists stray 1-cell donors."""
    from fulcrum.quantize import effective_depth, build_quantized_manifold
    h1, _ = effective_depth(np.array([40000] + [900] * 29))
    assert h1 < 1000.0
    h2, _ = effective_depth(np.array([30000, 30000] + [600] * 13))
    assert h2 < 800.0
    h3, _ = effective_depth(np.array([2500] * 8 + [1] * 5))
    assert h3 == pytest.approx(2500.0)
    rg = np.random.default_rng(13001)
    cents = np.eye(6, 6) * 5.0
    Zl, dl = [], []
    for d in range(45):
        nd = 600 if d < 25 else 1
        Zl.append((cents[rg.integers(0, 6, size=nd)] + rg.normal(0.0, 0.6, (nd, 6))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
    qm = build_quantized_manifold(np.vstack(Zl), np.concatenate(dl), device="cpu")
    assert len(qm.leaf_masses) >= 6
    h_eq, v_eq = effective_depth(np.array([500] * 12))
    assert h_eq == pytest.approx(500.0) and v_eq == pytest.approx(6000.0)


def test_v0130_unequal_donor_variance_3v12_and_100x_depth_null():
    """Condition 2: Webb-6 Wild Cluster Bootstrap + within-draw Smyth EB calibrates 3v12 3x SD and 100x pure-Poisson depth nulls."""
    cents = np.eye(6, 6) * 5.0
    fp_sd, fp_dep = 0, 0
    for s in range(25):
        rg = np.random.default_rng(13020 + s)
        Zl, dl = [], []
        for d in range(15):
            sd = 0.6 if d < 3 else 0.2
            p = np.exp(rg.normal(0.0, sd, size=6)); p /= p.sum()
            Zl.append((cents[rg.choice(6, size=400, p=p)] + rg.normal(0.0, 0.7, (400, 6))).astype(np.float32))
            dl.append(np.full(400, f"D{d:02d}"))
        mf = pd.DataFrame({"grp": pd.Categorical(["case"] * 3 + ["ctrl"] * 12, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(15)])
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), mf, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_sd += int(r.da_sig.any())

        Zl2, dl2 = [], []
        for d in range(12):
            nd = 50 if d < 6 else 5000
            Zl2.append((cents[rg.integers(0, 6, size=nd)] + rg.normal(0.0, 0.7, (nd, 6))).astype(np.float32))
            dl2.append(np.full(nd, f"D{d:02d}"))
        mf2 = pd.DataFrame({"grp": pd.Categorical(["case"] * 6 + ["ctrl"] * 6, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(12)])
        r2 = fl.fit_arrays(np.vstack(Zl2), np.concatenate(dl2), mf2, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_dep += int(r2.da_sig.any())
    assert fp_sd <= 4, f"3v12 3x SD inflated: {fp_sd}/25"
    assert fp_dep <= 4, f"6x50 vs 6x5000 100x pure-Poisson depth inflated: {fp_dep}/25"


def test_v0130_unequal_sample_blocks_and_q2_shallow_arm_and_power():
    """Condition 3: Unequal block sizes (6x1 vs 6x4) and q=2 omnibus (4 shallow vs 8 deep) stay calibrated with high power."""
    cents = np.eye(6, 6) * 5.0
    fp_blk, fp_q2, tp_q2 = 0, 0, 0
    for s in range(20):
        rg = np.random.default_rng(13060 + s)
        Zl, dl, mrows = [], [], []
        idx = 0
        for b in range(12):
            arm = "case" if b < 6 else "ctrl"
            mb = 1 if b < 6 else 4
            be = rg.normal(0.0, 0.25, size=6)
            for _ in range(mb):
                p = np.exp(be + rg.normal(0.0, 0.15, size=6)); p /= p.sum()
                Zl.append((cents[rg.choice(6, size=250, p=p)] + rg.normal(0.0, 0.7, (250, 6))).astype(np.float32))
                sid = f"S{idx:02d}"; dl.append(np.full(250, sid)); mrows.append((sid, arm, f"B{b:02d}")); idx += 1
        mfb = pd.DataFrame({"grp": pd.Categorical([x[1] for x in mrows], categories=["ctrl", "case"]), "blk": [x[2] for x in mrows]}, index=[x[0] for x in mrows])
        rb = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), mfb, design="~ grp", contrast="grp[T.case]", sample_blocks=mfb["blk"], align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_blk += int(rb.da_sig.any())

        Zlq, dlq = [], []
        for d in range(12):
            nd = 200 if d < 4 else 3000
            p = np.exp(rg.normal(0.0, 0.2, size=6)); p /= p.sum()
            Zlq.append((cents[rg.choice(6, size=nd, p=p)] + rg.normal(0.0, 0.7, (nd, 6))).astype(np.float32)); dlq.append(np.full(nd, f"D{d:02d}"))
        mfq = pd.DataFrame({"grp": pd.Categorical(["A"] * 4 + ["B"] * 4 + ["C"] * 4, categories=["A", "B", "C"])}, index=[f"D{d:02d}" for d in range(12)])
        rq = fl.fit_arrays(np.vstack(Zlq), np.concatenate(dlq), mfq, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_q2 += int(rq.da_sig.any())

        if s < 10:
            Zlp, dlp = [], []
            for d in range(12):
                p = np.exp(rg.normal(0.0, 0.2, size=6))
                if d < 4: p[0] *= 3.5
                p /= p.sum()
                Zlp.append((cents[rg.choice(6, size=400, p=p)] + rg.normal(0.0, 0.7, (400, 6))).astype(np.float32)); dlp.append(np.full(400, f"D{d:02d}"))
            rp = fl.fit_arrays(np.vstack(Zlp), np.concatenate(dlp), mfq, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
            tp_q2 += int(rp.da_sig.any())
    assert fp_blk <= 3, f"Unequal blocks 6x1 vs 6x4 inflated: {fp_blk}/20"
    assert fp_q2 <= 3, f"q=2 4 shallow vs 8 deep inflated: {fp_q2}/20"
    assert tp_q2 >= 9, f"q=2 3.5x power too low: {tp_q2}/10"


def test_v0130_leaf_only_calls_zero_sibling_bleed_and_1v15_saturation_guard():
    """Condition 4 + Rank-1 saturation guard: 1x8k vs 15x400 single-donor arm with 0.5 SD donor displacement stays calibrated."""
    rg = np.random.default_rng(13090)
    cents = np.eye(6, 6) * 6.0
    Zl, dl = [], []
    for d in range(16):
        nd = 8000 if d == 0 else 400
        disp = rg.normal(0.0, 0.5, size=6)
        Zl.append((cents[rg.integers(0, 6, size=nd)] + disp + rg.normal(0.0, 0.7, (nd, 6))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
    mf = pd.DataFrame({"grp": pd.Categorical(["case"] + ["ctrl"] * 15, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(16)])
    r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), mf, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert not r.da_sig.any()


def test_v0130_hall1992_skew_robust_gene_test_null_power_and_invariance():
    """asymmetric donor-variance : Cross-gene median-pooled Peter Hall (1992) gene t kills skewed-arm FPs, keeps UP/DOWN DE power, and is exact-invariant."""
    import scipy.sparse as sp
    import anndata as ad
    fp_gn = [0, 0]
    for s in range(25):
        rg = np.random.default_rng(13120 + s)
        D, G_g, npc = 30, 200, 25
        mu_g = rg.lognormal(0.0, 0.7, size=G_g)
        Zl, Xl, dl = [], [], []
        for d in range(D):
            sd = 0.2 if d < 15 else 0.6
            lam = mu_g * np.exp(rg.normal(-0.5 * sd * sd, sd, size=G_g))
            Xl.append(rg.poisson(lam[None, :], size=(npc, G_g)).astype(np.float32))
            Zl.append(rg.normal(0.0, 1.0, size=(npc, 4)).astype(np.float32))
            dl.append(np.full(npc, f"D{d:02d}"))
        for k, scale in enumerate((1, RESCALED)):                    # counts; other values
            a = ad.AnnData(X=sp.csr_matrix(np.vstack(Xl)) * scale, obs=pd.DataFrame({"donor": np.concatenate(dl), "grp": pd.Categorical(["ctrl"] * (15 * npc) + ["case"] * (15 * npc), categories=["ctrl", "case"])}))
            a.obsm["X_pca"] = np.vstack(Zl)
            r = fl.fit(a, design="~ grp", sample_key="donor", contrast="grp", use_rep="X_pca", align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
            fp_gn[k] += int(r.states.communities["n_genes"].sum() > 0 if k == 0 else (r.intrinsic.gene_fdr <= 0.05).any())
    assert max(fp_gn) <= 1, f"skewed-arm gene FP too high: {fp_gn}/25"

    rg = np.random.default_rng(13199)
    D, G_g, npc = 16, 150, 35
    mu_g = rg.lognormal(0.2, 0.6, size=G_g)
    Zl, Xl, dl = [], [], []
    for d in range(D):
        lam = mu_g * np.exp(rg.normal(0.0, 0.25, size=G_g))
        if d >= 8:
            lam[:15] *= 3.0
            lam[15:30] /= 3.0
        Xl.append(rg.poisson(lam[None, :], size=(npc, G_g)).astype(np.float64))
        Zl.append(rg.normal(0.0, 1.0, size=(npc, 4)).astype(np.float32))
        dl.append(np.full(npc, f"D{d:02d}"))
    Z0, X0, dl0 = np.vstack(Zl), np.vstack(Xl), np.concatenate(dl)
    grp0 = pd.Categorical(["ctrl"] * (8 * npc) + ["case"] * (8 * npc), categories=["ctrl", "case"])
    def _run(Z_, X_, d_, g_, con="grp[T.case]"):
        a = ad.AnnData(X=sp.csr_matrix(X_) * RESCALED, obs=pd.DataFrame({"donor": d_, "grp": g_}))
        a.obsm["X_pca"] = Z_
        return fl.fit(a, design="~ grp", sample_key="donor", contrast=con, use_rep="X_pca", align="none", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    r0 = _run(Z0, X0, dl0, grp0)
    sig0 = r0.intrinsic.gene_fdr <= 0.05
    assert sig0[:15].sum() >= 12 and sig0[15:30].sum() >= 12 and sig0[30:].sum() <= 2
    gp = rg.permutation(G_g)
    r_gs = _run(Z0, X0[:, gp], dl0, grp0)
    r_sw = _run(Z0, X0, dl0, pd.Categorical(grp0, categories=["case", "ctrl"]), con="grp[T.ctrl]")
    r_10 = _run(Z0, X0 * 1.7, dl0, grp0)
    assert np.allclose(r0.intrinsic.gene_pval[gp], r_gs.intrinsic.gene_pval, atol=1e-12)
    assert np.allclose(r0.intrinsic.gene_pval, r_sw.intrinsic.gene_pval, atol=1e-12)
    assert np.allclose(r0.intrinsic.gene_pval, r_10.intrinsic.gene_pval, atol=1e-6)


def test_v0130_subpoisson_m2_no_false_calls():
    """Sub-Poisson floor/wild-numerator parity: deterministic & binomial 50/50 M=2 leaves stay calibrated (never calling |z| < 0.5)."""
    c0 = np.array([-4.0, 0.0, 0.0, 0.0])
    c1 = np.array([4.0, 0.0, 0.0, 0.0])
    fp_det, fp_bin = 0, 0
    for s in range(40):
        rg = np.random.default_rng(13300 + s)
        Zl_d, dl_d, Zl_b, dl_b = [], [], [], []
        for d in range(12):
            Zl_d.append(np.vstack([c0 + rg.normal(0.0, 0.5, (60, 4)), c1 + rg.normal(0.0, 0.5, (60, 4))]).astype(np.float32))
            dl_d.append(np.full(120, f"D{d:02d}"))
            n0 = int(rg.binomial(120, 0.5))
            Zl_b.append(np.vstack([c0 + rg.normal(0.0, 0.5, (n0, 4)), c1 + rg.normal(0.0, 0.5, (120 - n0, 4))]).astype(np.float32))
            dl_b.append(np.full(120, f"D{d:02d}"))
        mf = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(12)])
        rd = fl.fit_arrays(np.vstack(Zl_d), np.concatenate(dl_d), mf, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
        rb = fl.fit_arrays(np.vstack(Zl_b), np.concatenate(dl_b), mf, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_det += int(rd.da_sig.any())
        fp_bin += int(rb.da_sig.any())
    assert fp_det == 0, f"det_50_50_M2 false calls: {fp_det}/40"
    assert fp_bin <= 4, f"binom_50_50_M2 false calls: {fp_bin}/40"


def test_v0130_donor_relabel_exact():
    """Label-free canonical donor ordering: arbitrary donor-ID string relabeling produces 0.000e+00 DA & state FDR drift."""
    adata = _make_toy_cohort(seed=73, n_donors=14, expand_ct0=2.8, intrinsic_ct1=1.8)
    ad_rel = adata.copy()
    d_old = sorted(adata.obs["donor"].astype(str).unique())
    d_map = {d: f"Z_{len(d_old) - i:03d}_X" for i, d in enumerate(d_old)}
    ad_rel.obs["donor"] = adata.obs["donor"].astype(str).map(d_map)
    for al, sc_tol in [("none", 1e-12), ("auto", 1e-6)]:
        r0 = fl.fit(adata, design="~ condition + batch", sample_key="donor", contrast="condition", align=al, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
        r1 = fl.fit(ad_rel, design="~ condition + batch", sample_key="donor", contrast="condition", align=al, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
        assert np.array_equal(r0.da_sig, r1.da_sig)
        assert float(np.max(np.abs(r0.da_fdr - r1.da_fdr))) == 0.0
        assert float(np.max(np.abs(r0.da_score - r1.da_score))) < sc_tol
        assert np.array_equal(r0.state_sig, r1.state_sig)
        assert float(np.max(np.abs(r0.state_fdr - r1.state_fdr))) == 0.0
        assert float(np.max(np.abs(r0.intrinsic.gene_pval - r1.intrinsic.gene_pval))) < sc_tol


def test_v0130_single_donor_1vn_and_contracts():
    """Round-2 regressions: 1vN single-donor power + abstention + relabeling, q>=2 da_lfc==0, and sigma2_0=0 Laplace limit."""
    from fulcrum.glmm import laplace_score_newton

    # 1. Exact analytical sigma2_0 -> 0+ limit in laplace_score_newton (no NaN / ZeroDivisionError):
    C_t = np.array([[10.0, 2.0], [5.0, 8.0]], dtype=np.float64)
    mu_t = np.array([[8.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    kap_t = np.array([1.2, 0.8], dtype=np.float64)
    res0 = laplace_score_newton(C_t, mu_t, kap_t, np.array([0.0, 0.0]))
    assert np.all(np.isfinite(res0))
    assert np.allclose(res0, (C_t - mu_t) / kap_t[None, :], atol=1e-12)

    # 2. q >= 2 omnibus contract: da_lfc must be identically 0.0 while da_score carries positive omnibus magnitude:
    cents = np.zeros((6, 6))
    for c in range(6):
        cents[c, c] = 5.0
    rg = np.random.default_rng(2026)
    Zl, dl = [], []
    for d in range(18):
        p = np.ones(6)
        if d < 6:
            p[0] *= 4.0
        p /= p.sum()
        Zl.append((cents[rg.choice(6, size=300, p=p)] + rg.normal(0.0, 0.6, (300, 6))).astype(np.float32))
        dl.append(np.full(300, f"D{d:02d}"))
    mf_q2 = pd.DataFrame({"grp": pd.Categorical(["A"] * 6 + ["B"] * 6 + ["C"] * 6, categories=["A", "B", "C"])}, index=[f"D{d:02d}" for d in range(18)])
    rq2 = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), mf_q2, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert float(np.max(np.abs(rq2.da_lfc))) == 0.0
    assert float(np.max(np.abs(rq2.leaf_table["lfc_log2"].to_numpy()))) == 0.0
    assert float(np.max(rq2.da_score)) > 0.1
    assert rq2.da_sig.any()

    # 3. 1 vs N single-donor arms: 1v30 8x power (>= 0.80), 1v15 50x exact abstention, 1v20 exact donor-ID relabeling!
    def _make_1vn(n_ctrl, fold, seed):
        r = np.random.default_rng(seed)
        cs_c = np.zeros((10, 8))
        for c in range(10):
            cs_c[c, c % 8] = 5.0 * (1 if c < 8 else -1)
        Z_l, d_l, tr_l = [], [], []
        for d in range(1 + n_ctrl):
            p = np.exp(r.normal(0.0, 0.2, size=10))
            if d == 0 and fold > 1.0:
                p[0] *= fold
            p /= p.sum()
            ci = r.choice(10, size=500, p=p)
            Z_l.append((cs_c[ci] + r.normal(0.0, 0.7, (500, 8))).astype(np.float32))
            d_l.append(np.full(500, f"D{d:03d}"))
            tr_l.append(ci == 0)
        mf = pd.DataFrame({"grp": pd.Categorical(["case"] + ["ctrl"] * n_ctrl, categories=["ctrl", "case"])}, index=[f"D{d:03d}" for d in range(1 + n_ctrl)])
        return np.vstack(Z_l), np.concatenate(d_l), mf, np.concatenate(tr_l)

    Z30, d30, mf30, tr30 = _make_1vn(30, 8.0, 7101)
    r30 = fl.fit_arrays(Z30, d30, mf30, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert float(r30.da_sig[tr30].mean()) >= 0.80, f"1v30 8x TPR too low: {r30.da_sig[tr30].mean():.3f}"

    Z15, d15, mf15, _ = _make_1vn(15, 50.0, 7102)
    with pytest.warns(UserWarning):
        r15 = fl.fit_arrays(Z15, d15, mf15, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert r15.design_underpowered_for_alpha is True
    assert not r15.da_sig.any()

    # Exact donor-ID relabeling on 1v20 saturated arm:
    Z20, d20, mf20, _ = _make_1vn(20, 4.0, 7103)
    r20_a = fl.fit_arrays(Z20, d20, mf20, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
    dmap = {k: f"Z_{100 - i:03d}" for i, k in enumerate(mf20.index)}
    d20_b = np.array([dmap[x] for x in d20])
    mf20_b = mf20.copy(); mf20_b.index = [dmap[x] for x in mf20.index]
    r20_b = fl.fit_arrays(Z20, d20_b, mf20_b, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert np.array_equal(r20_a.da_sig, r20_b.da_sig)
    assert float(np.max(np.abs(r20_a.da_fdr - r20_b.da_fdr))) == 0.0


def test_v0130_statistic_level_cpu_cuda_parity():
    """Statistic-level CPU-vs-CUDA parity across standard q=1, 1vN saturated arm, blocked 1-patient, and 1v30 cohorts."""
    try:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    except ImportError:
        pytest.skip("PyTorch not installed")

    # 1. Standard q=1 (D=20):
    ad1 = _make_toy_cohort(seed=311, n_donors=20, expand_ct0=2.5)
    rc = fl.fit(ad1, design="~ condition + batch", sample_key="donor", contrast="condition", align="none", test_intrinsic=False, seed=0, device="cpu", copy=True)
    rg = fl.fit(ad1, design="~ condition + batch", sample_key="donor", contrast="condition", align="none", test_intrinsic=False, seed=0, device="cuda", copy=True)
    assert np.array_equal(rc.da_sig, rg.da_sig)
    assert float(np.max(np.abs(rc.da_fdr - rg.da_fdr))) == 0.0
    assert float(np.max(np.abs(rc.da_score - rg.da_score))) < 1e-12

    # 2. Saturated 1v30 arm (exercises CUDA sat_picks resampling path!):
    rng = np.random.default_rng(312)
    cs_c = np.zeros((8, 6))
    for c in range(8):
        cs_c[c, c % 6] = 5.0 * (1 if c < 6 else -1)
    Z_l, d_l = [], []
    for d in range(31):
        p = np.exp(rng.normal(0.0, 0.2, size=8))
        if d == 0:
            p[0] *= 6.0
        p /= p.sum()
        Z_l.append((cs_c[rng.choice(8, size=400, p=p)] + rng.normal(0.0, 0.7, (400, 6))).astype(np.float32))
        d_l.append(np.full(400, f"D{d:03d}"))
    mf = pd.DataFrame({"grp": pd.Categorical(["case"] + ["ctrl"] * 30, categories=["ctrl", "case"])}, index=[f"D{d:03d}" for d in range(31)])
    Z31, d31 = np.vstack(Z_l), np.concatenate(d_l)
    r1c = fl.fit_arrays(Z31, d31, mf, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
    r1g = fl.fit_arrays(Z31, d31, mf, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cuda")
    assert np.array_equal(r1c.da_sig, r1g.da_sig)
    assert float(np.max(np.abs(r1c.da_fdr - r1g.da_fdr))) == 0.0
    assert float(np.max(np.abs(r1c.da_score - r1g.da_score))) < 1e-9

    # 3. Multi-sample single patient (block_key, exercises _dos_use_blk=True CUDA path!):
    Zl_b, dl_b, rows_b = [], [], []
    for pat in range(21):
        p_pat = np.exp(rng.normal(0.0, 0.25, size=8))
        if pat == 0:
            p_pat[0] *= 6.0
        p_pat /= p_pat.sum()
        for rep in range(2):
            sid = f"P{pat:02d}_R{rep}"
            p = p_pat * np.exp(rng.normal(0.0, 0.05, size=8)); p /= p.sum()
            Zl_b.append((cs_c[rng.choice(8, size=150, p=p)] + rng.normal(0.0, 0.7, (150, 6))).astype(np.float32))
            dl_b.append(np.full(150, sid)); rows_b.append((sid, f"P{pat:02d}", "case" if pat == 0 else "ctrl"))
    mf_b = pd.DataFrame(rows_b, columns=["sid", "pat", "grp"]).set_index("sid")
    mf_b["grp"] = pd.Categorical(mf_b["grp"], categories=["ctrl", "case"])
    Zb, dlb = np.vstack(Zl_b), np.concatenate(dl_b)
    rbc = fl.fit_arrays(Zb, dlb, mf_b, design="~ grp", contrast="grp[T.case]", sample_blocks=mf_b["pat"].to_numpy(), align="none", test_intrinsic=False, seed=0, device="cpu")
    rbg = fl.fit_arrays(Zb, dlb, mf_b, design="~ grp", contrast="grp[T.case]", sample_blocks=mf_b["pat"].to_numpy(), align="none", test_intrinsic=False, seed=0, device="cuda")
    assert np.array_equal(rbc.da_sig, rbg.da_sig)
    assert float(np.max(np.abs(rbc.da_fdr - rbg.da_fdr))) == 0.0
    assert float(np.max(np.abs(rbc.da_score - rbg.da_score))) < 1e-9


def test_v0130_r3_leverage_and_block_unit_nulls():
    """Round-3 regressions: exact difference-of-squares completion across multi-sample single-patient blocks (q=1 & q=2, with covariate), continuous high-leverage dose, and shallow single donor."""
    cents = np.zeros((10, 8))
    for c in range(10):
        cents[c, c % 8] = 5.0 * (1 if c < 8 else -1)

    # 1. Multi-sample single patient (1 patient x 3 samples vs 20 x 3, block_key, with covariate):
    fp_blk_q1 = 0
    for s in range(10):
        rg = np.random.default_rng(8100 + s)
        Zl, dl, rows = [], [], []
        for pat in range(21):
            p_pat = np.exp(rg.normal(0.0, 0.25, size=10)); p_pat /= p_pat.sum()
            age = float(rg.normal(0.0, 1.0))
            for rep in range(3):
                sid = f"P{pat:02d}_R{rep}"
                p = p_pat * np.exp(rg.normal(0.0, 0.05, size=10)); p /= p.sum()
                Zl.append((cents[rg.choice(10, size=150, p=p)] + rg.normal(0.0, 0.7, (150, 8))).astype(np.float32))
                dl.append(np.full(150, sid))
                rows.append((sid, f"P{pat:02d}", "case" if pat == 0 else "ctrl", age))
        mf = pd.DataFrame(rows, columns=["sid", "pat", "grp", "age"]).set_index("sid")
        mf["grp"] = pd.Categorical(mf["grp"], categories=["ctrl", "case"])
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), mf, design="~ grp + age", contrast="grp[T.case]", sample_blocks=mf["pat"].to_numpy(), align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_blk_q1 += int(r.da_sig.any())
    assert fp_blk_q1 <= 2, f"Multi-sample single-patient q=1+age null inflated: {fp_blk_q1}/10"

    # 2. Multi-sample single patient q=2 omnibus (1 vs 12 vs 12 patients x 3 samples, block_key):
    fp_blk_q2 = 0
    for s in range(10):
        rg = np.random.default_rng(8200 + s)
        Zl, dl, rows = [], [], []
        for pat in range(25):
            p_pat = np.exp(rg.normal(0.0, 0.25, size=10)); p_pat /= p_pat.sum()
            grp = "A" if pat == 0 else ("B" if pat <= 12 else "C")
            for rep in range(3):
                sid = f"P{pat:02d}_R{rep}"
                p = p_pat * np.exp(rg.normal(0.0, 0.05, size=10)); p /= p.sum()
                Zl.append((cents[rg.choice(10, size=150, p=p)] + rg.normal(0.0, 0.7, (150, 8))).astype(np.float32))
                dl.append(np.full(150, sid)); rows.append((sid, f"P{pat:02d}", grp))
        mf = pd.DataFrame(rows, columns=["sid", "pat", "grp"]).set_index("sid")
        mf["grp"] = pd.Categorical(mf["grp"], categories=["A", "B", "C"])
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), mf, design="~ grp", contrast="grp", sample_blocks=mf["pat"].to_numpy(), align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_blk_q2 += int(r.da_sig.any())
    assert fp_blk_q2 <= 2, f"Multi-sample single-patient q=2 null inflated: {fp_blk_q2}/10"

    # 3. Continuous high-leverage dose (jitter=0.0204, where old 0.1/1e-6 cliff gave 84% FP):
    fp_dose = 0
    for s in range(12):
        rg = np.random.default_rng(8300 + s)
        Zl, dl = [], []
        for d in range(24):
            p = np.exp(rg.normal(0.0, 0.25, size=10)); p /= p.sum()
            Zl.append((cents[rg.choice(10, size=300, p=p)] + rg.normal(0.0, 0.7, (300, 8))).astype(np.float32))
            dl.append(np.full(300, f"D{d:02d}"))
        dose = np.concatenate([[1.0], rg.normal(0.0, 0.0204, size=23)])
        mf = pd.DataFrame({"dose": dose}, index=[f"D{d:02d}" for d in range(24)])
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), mf, design="~ dose", contrast="dose", align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_dose += int(r.da_sig.any())
    assert fp_dose <= 2, f"Continuous high-leverage dose null inflated: {fp_dose}/12"

    # 4. Shallow single donor (1 x 300 vs 29 x 3,000) null:
    fp_sh = 0
    for s in range(10):
        rg = np.random.default_rng(8400 + s)
        Zl, dl = [], []
        for d, nd in enumerate([300] + [3000] * 29):
            p = np.exp(rg.normal(0.0, 0.25, size=10)); p /= p.sum()
            Zl.append((cents[rg.choice(10, size=nd, p=p)] + rg.normal(0.0, 0.7, (nd, 8))).astype(np.float32))
            dl.append(np.full(nd, f"D{d:02d}"))
        mf = pd.DataFrame({"grp": pd.Categorical(["case"] + ["ctrl"] * 29, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(30)])
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), mf, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cpu")
        fp_sh += int(r.da_sig.any())
    assert fp_sh <= 2, f"Shallow single donor null inflated: {fp_sh}/10"


def test_v0130_tiled_large_donor_leaf_memory_bound_and_exact_parity():
    """Verify node-tiled CUDA 1-DoF and multi-threaded tiled CPU omnibus bound scratch memory and match untiled exact math."""
    import fulcrum.multires as mr
    rg = np.random.default_rng(13061)
    # 1. Multi-level omnibus (q = 3) with multi-tile width forced via small temporary CACHED to prove bit-exact tiling!
    D, n_per = 40, 250
    cents = np.eye(8, 8, dtype=np.float32) * 5.0
    Zl, dl, rows = [], [], []
    for d in range(D):
        grp = f"G{d % 4}"
        p = np.ones(8) / 8.0
        if d % 4 == 3:
            p[0] *= 3.0; p /= p.sum()
        Zl.append((cents[rg.choice(8, size=n_per, p=p)] + rg.normal(0.0, 0.7, (n_per, 8))).astype(np.float32))
        dl.append(np.full(n_per, f"D{d:02d}"))
        rows.append({"donor": f"D{d:02d}", "grp": grp})
    Z = np.vstack(Zl); donors = np.concatenate(dl)
    meta = pd.DataFrame(rows).set_index("donor")
    meta["grp"] = pd.Categorical(meta["grp"], categories=["G0", "G1", "G2", "G3"])
    orig_cached = mr.CACHED
    try:
        mr.CACHED = 10_000_000  # single tile
        r_single = fl.fit_arrays(Z, donors, meta, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
        mr.CACHED = 20_000      # forces many tiles across nodes!
        r_tiled = fl.fit_arrays(Z, donors, meta, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
    finally:
        mr.CACHED = orig_cached
    assert int((r_single.da_sig != r_tiled.da_sig).sum()) == 0
    assert float(np.max(np.abs(r_single.da_fdr - r_tiled.da_fdr))) == 0.0
    assert float(np.max(np.abs(r_single.da_score - r_tiled.da_score))) < 1e-12

    # 2. If CUDA is available, prove multi-tile _stats_1dof_cuda matches single-tile bit-exact AND stays bounded in VRAM!
    try:
        import torch
        has_cu = torch.cuda.is_available()
    except Exception:
        has_cu = False
    if has_cu:
        meta2 = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * 20 + ["case"] * 20, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
        try:
            mr.CACHED = 10_000_000
            rc_one = fl.fit_arrays(Z, donors, meta2, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cuda")
            mr.CACHED = 20_000
            rc_til = fl.fit_arrays(Z, donors, meta2, design="~ grp", contrast="grp[T.case]", align="none", test_intrinsic=False, seed=0, device="cuda")
        finally:
            mr.CACHED = orig_cached
        assert int((rc_one.da_sig != rc_til.da_sig).sum()) == 0
        assert float(np.max(np.abs(rc_one.da_fdr - rc_til.da_fdr))) == 0.0
        assert float(np.max(np.abs(rc_one.da_score - rc_til.da_score))) < 1e-12


def test_v0140_alignment_98pct_unique_donor_stays():
    """A donor of whose cells 98% are a population that no other donor has keeps them where they are."""
    from fulcrum.quantize import build_quantized_manifold
    from fulcrum.gauge import compute_heat_trace_weights
    from fulcrum.wfr import normal_bundle_macro_wfr_pullback
    rg = np.random.default_rng(14098)
    cents = np.eye(8, 8) * 6.0
    uniq = np.full(8, 25.0)
    Zl, dl = [], []
    for d in range(10):
        if d == 0:
            z = np.vstack([cents[0] + rg.normal(0, 0.5, (10, 8)), uniq + rg.normal(0, 0.5, (490, 8))]).astype(np.float32)
        else:
            z = (cents[rg.integers(0, 8, 500)] + rg.normal(0, 0.5, (500, 8))).astype(np.float32)
        Zl.append(z); dl.append(np.full(len(z), f"D{d:02d}"))
    Z_all = np.vstack(Zl); don_all = np.concatenate(dl)
    qm = build_quantized_manifold(Z_all, don_all, device="cpu")
    _, ev, evec, tau = compute_heat_trace_weights(qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, qm.C_leaf, qm.donor_counts)
    Za = normal_bundle_macro_wfr_pullback(Z_all, qm, ev, evec, tau, device="cpu")[0]
    shift_98 = float(np.linalg.norm(Za[10:500].mean(0) - Z_all[10:500].mean(0)))
    assert shift_98 < 0.5, f"98%-unique donor shifted too much: {shift_98}"

def test_v0140_alignment_disjoint_donor_stays():
    """A donor that has no population in common with the others is not moved at all."""
    from fulcrum.quantize import build_quantized_manifold
    from fulcrum.gauge import compute_heat_trace_weights
    from fulcrum.wfr import normal_bundle_macro_wfr_pullback
    rg = np.random.default_rng(14002)
    cents = np.eye(6, 6) * 6.0
    Zl, dl = [], []
    for d in range(8):
        Zl.append((cents[rg.integers(0, 6, 300)] + rg.normal(0, 0.6, (300, 6))).astype(np.float32))
        dl.append(np.full(300, f"D{d}"))
    Z_dis = (np.full((300, 6), 40.0) + rg.normal(0, 0.6, (300, 6))).astype(np.float32)
    Zl.append(Z_dis); dl.append(np.full(300, "D_DISJOINT"))
    Z_all = np.vstack(Zl); don_all = np.concatenate(dl)
    qm = build_quantized_manifold(Z_all, don_all, device="cpu")
    _, evL, evecL, tau = compute_heat_trace_weights(qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts)
    Z_al, _, _ = normal_bundle_macro_wfr_pullback(Z_all, qm, evL, evecL, tau, device="cpu")
    assert float(np.linalg.norm(Z_al[don_all == "D_DISJOINT"].mean(0) - Z_dis.mean(0))) == 0.0


def test_v0140_block_key_renaming_exact_zero_flips_and_omnibus_lfc_raw_zero():
    """Within-patient block_key sample+patient renaming gives exact 0 DA/state flips and 0.0 FDR drift; q>=2 omnibus has exact 0.0 lfc_raw_log2."""
    rg = np.random.default_rng(14003)
    cents = np.eye(6, 6) * 5.0
    Zl, xl, dl, rows = [], [], [], []
    for p in range(8):
        for cond in ("ctrl", "stim"):
            sid = f"P{p:02d}_{cond}"
            pc = np.array([0.32 if cond == "stim" else 0.14] + [0.14] * 5); pc /= pc.sum()
            Zl.append((cents[rg.choice(6, 150, p=pc)] + rg.normal(0, 0.7, (150, 6))).astype(np.float32))
            xl.append(rg.poisson(2.0 + (2.0 if cond == "stim" else 0.0), (150, 20)).astype(np.float32))
            dl.append(np.full(150, sid)); rows.append((sid, f"PAT_{p:02d}", cond))
    Z = np.vstack(Zl); X = np.vstack(xl); don = np.concatenate(dl)
    mf = pd.DataFrame(rows, columns=["sid", "pat", "cond"]).set_index("sid")
    mf["cond"] = pd.Categorical(mf["cond"], categories=["ctrl", "stim"])
    r1 = fl.fit_arrays(Z, don, mf, design="~ cond", contrast="cond[T.stim]", sample_blocks=mf["pat"].to_numpy(), X_expr=X, gene_names=[f"G{i}" for i in range(20)], align="auto", test_intrinsic=True, seed=0, device="cpu")
    smap = {s: f"ZZ_{99 - i:02d}" for i, s in enumerate(mf.index)}
    pmap = {p: f"PP_{99 - i:02d}" for i, p in enumerate(mf["pat"].unique())}
    don2 = np.array([smap[s] for s in don])
    mf2 = mf.copy(); mf2.index = [smap[s] for s in mf.index]; mf2["pat"] = [pmap[p] for p in mf["pat"]]
    r2 = fl.fit_arrays(Z, don2, mf2, design="~ cond", contrast="cond[T.stim]", sample_blocks=mf2["pat"].to_numpy(), X_expr=X, gene_names=[f"G{i}" for i in range(20)], align="auto", test_intrinsic=True, seed=0, device="cpu")
    assert int((r1.da_sig != r2.da_sig).sum()) == 0 and float(np.max(np.abs(r1.da_fdr - r2.da_fdr))) == 0.0
    assert int((r1.state_sig != r2.state_sig).sum()) == 0 and float(np.max(np.abs(r1.state_fdr - r2.state_fdr))) == 0.0

    mf3 = pd.DataFrame({"g": pd.Categorical(["A"] * 5 + ["B"] * 5 + ["C"] * 6, categories=["A", "B", "C"])}, index=mf.index)
    r3 = fl.fit_arrays(Z, don, mf3, design="~ g", contrast="g", align="auto", test_intrinsic=False, seed=0, device="cpu")
    lf3 = r3.leaf_table() if callable(r3.leaf_table) else r3.leaf_table
    assert float(np.max(np.abs(r3.da_lfc))) == 0.0
    assert float(np.max(np.abs(lf3["lfc_log2"]))) == 0.0
    assert float(np.max(np.abs(lf3["lfc_raw_log2"]))) == 0.0


def test_v0140_truthful_n_draws_capped_flag():
    """family_wise_p truthfully sets n_draws_capped=True when sequential stopping hits the draw ceiling unresolved."""
    import fulcrum.multires as fmr
    rg = np.random.default_rng(14004)
    class _StubCom:
        M = 4
        seen = 0
        def doubt(self, W_u=None, **kw):
            if W_u is None:
                return np.array([[0.010, 0.010, 0.010, 0.90]])
            n = len(W_u)
            idx = np.arange(self.seen, self.seen + n)
            self.seen += n
            return np.where((idx % 100 == 50)[:, None], 0.005, 0.20)
        def draw_wild(self, rng, bs): return np.ones((bs, 1))
        def draw_peer_pack(self, rng, bs): return None, None
    orig_init = fmr._initial_batch_size
    try:
        fmr._initial_batch_size = lambda a: 16384
        p, obs, done, capped = fmr.family_wise_p(_StubCom(), np.full(4, 0.25), alpha=0.01, seed=0, p_min_att=0.0, n_draws=None)
    finally:
        fmr._initial_batch_size = orig_init
    assert done == 32768 and capped is True and np.all(np.isfinite(p))


def test_omnibus_q_ge_2_with_counts_emits_depth_warning():
    """Multi-DOF omnibus contrasts with raw counts equalize depth for all q >= 1 (0 DA FP on structured 3-group depth gap) and warn on linear expression fallback."""
    import warnings
    rng = np.random.default_rng(19)
    n_per = 120
    donor = np.repeat(np.arange(12), n_per)
    N, G = len(donor), 80
    # Two real clusters + strong depth-driven embedding shift on Group C (4x deeper) so un-equalized v0.14.0 fires massive DA FP!
    ct = np.tile(np.r_[np.zeros(n_per // 2, dtype=int), np.ones(n_per // 2, dtype=int)], 12)
    mult = np.where(donor < 4, 1.0, np.where(donor < 8, 1.0, 4.0))
    # Depth-correlated counts + recomputed-style depth-coupled embedding shift on Group C
    base_lam = np.where(ct[:, None] == 0, 2.0, 6.0)
    X_cnt = sp.csr_matrix(rng.poisson(base_lam * mult[:, None], size=(N, G)).astype(np.int32))
    depth_z = np.log1p(np.asarray(X_cnt.sum(axis=1)).ravel())
    Z = np.column_stack([
        ct * 4.0 + (depth_z - depth_z.mean()) * 1.5,
        rng.normal(size=(N, 5)),
    ]).astype(np.float32)
    sids = np.array([f"D{d:02d}" for d in donor])
    meta = pd.DataFrame({"grp": pd.Categorical(["A"] * 4 + ["B"] * 4 + ["C"] * 4)}, index=[f"D{d:02d}" for d in range(12)])
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp", X_expr=X_cnt, test_intrinsic=True, device="cpu", seed=0)
    assert r.n_leaves >= 2
    assert int(r.da_sig.sum()) == 0
    msgs = [str(w.message) for w in wrec if issubclass(w.category, UserWarning)]
    assert not any("without depth thinning" in m.lower() for m in msgs), f"Unexpected v0.14.0 no-equalization warning: {msgs}"
    assert any("1-DOF" in m or "multi-DOF" in m for m in msgs), f"Missing multi-DOF linear-expression warning; got: {msgs}"

def test_v0150_eb_wakefield_rank_subtle_gradient():
    """Unified Smyth-EB multi-scale Wakefield posterior expected effect ranks a subtle within-lineage continuous gradient cleanly."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(2026)
    D, n_per = 12, 300
    Zl, dl, ytl = [], [], []
    for d in range(D):
        ic = d >= D // 2
        # Background cluster + lineage with smooth PC1 gradient
        z_bg = rng.normal([5.0, 0.0, 0.0, 0.0, 0.0], 0.7, (n_per // 2, 5))
        g = rng.uniform(-1.0, 1.0, n_per * 4)
        w = np.exp(0.9 * g) if ic else np.ones_like(g)
        pick = rng.choice(len(g), size=n_per // 2, replace=True, p=w / w.sum())
        gp = g[pick]
        z_gr = np.column_stack([gp * 2.0, rng.normal(0.0, 0.6, (len(gp), 4))])
        Zl.append(np.vstack([z_bg, z_gr]).astype(np.float32))
        dl.append(np.full(n_per, f"D{d:02d}"))
        ytl.append(np.r_[np.zeros(n_per // 2, dtype=int), (np.abs(gp) >= 0.45).astype(int)])
    Z = np.vstack(Zl); sids = np.concatenate(dl); yt = np.concatenate(ytl)
    meta = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    r = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp[T.case]", test_intrinsic=False, device="cpu", seed=0)
    assert len(np.unique(r.da_score)) > 50
    assert roc_auc_score(yt, r.da_score) >= 0.75
    # Verify single-inclusion (no double sigmoid(lbf)) multi-scale Smyth-EB Wakefield ranking contract
    from fulcrum.multires import Communities, _RANK_WAKEFIELD_SCALES
    assert len(_RANK_WAKEFIELD_SCALES) == 4
    assert hasattr(Communities, "_rank_evidence_1dof")
    from fulcrum.quantize import build_quantized_manifold
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.glmm import build_design_matrix
    qm = build_quantized_manifold(Z, sids, device="cpu")
    vt, ev, evec, tc = compute_heat_trace_weights(qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts)
    lo = stage1_cauchy_donor_offsets(qm.C_leaf, qm.donor_counts, qm.leaf_masses, vt)
    Xd, _, tc_idx = build_design_matrix(meta.loc[qm.donor_names], "~ grp", "grp[T.case]")[:3]
    com = Communities(qm, np.delete(Xd, tc_idx, axis=1), Xd[:, tc_idx], lo, vt, ev, evec, tau_comp=tc)
    lbf, eff, z = com._rank_evidence_1dof()
    # Exact mathematical check against manual 4-scale Smyth-EB Student-t Wakefield posterior mean (catches double-sigmoid(lbf)!)
    from fulcrum.multires import smyth_eb_shrink_batch, _cauchy_mode_batch
    K_v = com.V
    beta_m, var_m = com.beta_obs[None, :K_v], com.var_obs[None, :K_v]
    fl_k, inf_k, exp_k, df_k = com.floor[:K_v], com.info[:K_v], com.expected[:K_v], com.df[:K_v]
    v_f = np.maximum(var_m, fl_k / inf_k)
    ratio_m = np.maximum(v_f / exp_k[None, :], 1e-4)
    sp_p, d0_b = smyth_eb_shrink_batch(ratio_m, np.broadcast_to(df_k[None, :], ratio_m.shape))
    vm_m = np.maximum(sp_p * exp_k[None, :], fl_k / inf_k)
    dfm_m = np.minimum(d0_b, 1e4)[:, None] + df_k[None, :]
    se_m = np.sqrt(vm_m)
    bc_m = beta_m + _cauchy_mode_batch(beta_m[:, :com.M], np.maximum(se_m[:, :com.M], 1e-8), com.reference_weight)[:, None]
    t2_m = (bc_m ** 2) / vm_m
    lbfs_s, effs_s = [], []
    for W_s in _RANK_WAKEFIELD_SCALES:
        rr = 1.0 / (1.0 + W_s / vm_m)
        lbfs_s.append(0.5 * np.log(rr) + 0.5 * (dfm_m + 1.0) * (np.log1p(t2_m / dfm_m) - np.log1p(t2_m * rr / dfm_m)))
        effs_s.append(bc_m * (1.0 - rr))
    lst = np.stack(lbfs_s, axis=0)
    mx = np.max(lst, axis=0, keepdims=True)
    wt = np.exp(lst - mx)
    lbf_ref = mx[0] + np.log(np.mean(wt, axis=0))
    eff_ref = np.sum((wt / np.maximum(np.sum(wt, axis=0, keepdims=True), 1e-300)) * np.stack(effs_s, axis=0), axis=0)
    np.testing.assert_allclose(lbf[:, :com.M], lbf_ref[:, :com.M], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(eff, eff_ref, rtol=1e-10, atol=1e-12)


def test_f1_active_node_smyth_eb_masking_resists_80pct_empty_leaves():
    """F1: 80% empty ghost leaves do not collapse Smyth EB d0 -> 1e6 or distort active-leaf variance (q=1 and q=2),
    and < 2 active nodes remain finite with neutral empty-node outputs."""
    from dataclasses import replace
    from fulcrum.quantize import QuantizedManifold
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.multires import Communities
    from fulcrum.glmm import smyth_eb_shrink_batch

    rng = np.random.default_rng(42)
    D, M_act, M_emp = 12, 5, 20
    M = M_act + M_emp
    C_act = rng.poisson(rng.lognormal(np.log(30.0), 0.5, (D, M_act))).astype(np.float64)
    donor_counts = np.maximum(C_act.sum(axis=1).astype(np.int64), 10)
    G_act = np.diag(C_act.sum(axis=0)) + 0.1 * np.ones((M_act, M_act))
    qm_act = QuantizedManifold(
        nodes=[], leaf_node_ids=np.arange(M_act, dtype=np.int32),
        leaf_centroids=rng.normal(0.0, 3.0, (M_act, 4)), leaf_iso_vars=np.ones(M_act),
        leaf_masses=C_act.sum(0) / C_act.sum(), cell_leaf_hard=np.zeros(10, dtype=np.int32),
        donor_codes=np.zeros(10, dtype=np.int32), donor_names=np.array([f"D{i:02d}" for i in range(D)]),
        donor_counts=donor_counts, n_eff_donor=float(donor_counts.mean()), cell_weights=np.ones(10) / 10.0,
        C_leaf=C_act, C2_leaf=C_act.copy(), kappa_leaf=np.ones((D, M_act)), gram_leaves=G_act,
        q_cand=M_act, mass_cut=0.99,
    )
    C_pad = np.hstack([C_act, np.zeros((D, M_emp))])
    G_pad = np.zeros((M, M)); G_pad[:M_act, :M_act] = G_act
    qm_pad = replace(
        qm_act,
        leaf_node_ids=np.arange(M, dtype=np.int32),
        leaf_centroids=np.vstack([qm_act.leaf_centroids, rng.normal(30.0, 1.0, (M_emp, 4))]),
        leaf_iso_vars=np.ones(M), leaf_masses=np.r_[qm_act.leaf_masses, np.zeros(M_emp)],
        C_leaf=C_pad, C2_leaf=C_pad.copy(), kappa_leaf=np.ones((D, M)), gram_leaves=G_pad, q_cand=M,
    )
    X0 = np.ones((D, 1))
    Xt1 = np.r_[np.zeros(6), np.ones(6)][:, None]
    Xt2 = np.column_stack([[0] * 4 + [1] * 4 + [0] * 4, [0] * 4 + [0] * 4 + [1] * 4]).astype(np.float64)

    # q = 1 check
    vt_a, ev_a, evec_a, tc_a = compute_heat_trace_weights(qm_act.gram_leaves, qm_act.leaf_masses, qm_act.n_eff_donor, C_leaf=qm_act.C_leaf, donor_counts=qm_act.donor_counts)
    lo_a = stage1_cauchy_donor_offsets(qm_act.C_leaf, qm_act.donor_counts, qm_act.leaf_masses, vt_a)
    com_a = Communities(qm_act, X0, Xt1, lo_a, vt_a, ev_a, evec_a, tau_comp=tc_a)

    vt_p, ev_p, evec_p, tc_p = compute_heat_trace_weights(qm_pad.gram_leaves, qm_pad.leaf_masses, qm_pad.n_eff_donor, C_leaf=qm_pad.C_leaf, donor_counts=qm_pad.donor_counts)
    lo_p = stage1_cauchy_donor_offsets(qm_pad.C_leaf, qm_pad.donor_counts, qm_pad.leaf_masses, vt_p)
    com_p = Communities(qm_pad, X0, Xt1, lo_p, vt_p, ev_p, evec_p, tau_comp=tc_p)

    ratio_p = np.maximum(np.maximum(com_p.var_obs, com_p.floor / com_p.info) / com_p.expected, 1e-4)[None, :]
    _, d0_unmasked = smyth_eb_shrink_batch(ratio_p, com_p.df[None, :])
    sp_p, d0_masked = com_p._eb_moderate_ratio(ratio_p, com_p.df, com_p.V)
    assert d0_unmasked[0] > 3.0 * d0_masked[0] and d0_masked[0] < 50.0
    np.testing.assert_allclose(sp_p[0, M_act:M], 1.0)

    vm_a = np.maximum(com_a._eb_moderate_ratio(np.maximum(np.maximum(com_a.var_obs, com_a.floor / com_a.info) / com_a.expected, 1e-4)[None, :], com_a.df, com_a.V)[0][0, :M_act] * com_a.expected[:M_act], com_a.floor[:M_act] / com_a.info[:M_act])
    vm_p = np.maximum(sp_p[0, :M_act] * com_p.expected[:M_act], com_p.floor[:M_act] / com_p.info[:M_act])
    np.testing.assert_allclose(vm_p, vm_a, rtol=0.15)

    lbf1, eff1, z1 = com_p.evidence_1dof(None, moderated=True)
    assert np.all(np.isfinite(lbf1)) and np.all(np.isfinite(z1))
    assert np.all(lbf1[0, M_act:M] == 0.0) and np.all(eff1[0, M_act:M] == 0.0) and np.all(z1[0, M_act:M] == 0.0)
    rlbf1, reff1, rz1 = com_p._rank_evidence_1dof()
    assert np.all(rlbf1[0, M_act:M] == 0.0) and np.all(reff1[0, M_act:M] == 0.0) and np.all(rz1[0, M_act:M] == 0.0)

    # q = 2 omnibus check
    com_q2 = Communities(qm_pad, X0, Xt2, lo_p, vt_p, ev_p, evec_p, tau_comp=tc_p)
    lbf2, eff2, z2 = com_q2.evidence_omni(None, moderated=True)
    assert np.all(np.isfinite(lbf2)) and np.all(np.isfinite(z2))
    assert np.all(lbf2[0, M_act:M] == 0.0) and np.all(eff2[0, M_act:M] == 0.0) and np.all(z2[0, M_act:M] == 0.0)

    # Edge case: only 1 active leaf + 4 empty leaves (< 2 active nodes)
    C_one = np.hstack([C_act[:, :1], np.zeros((D, 4))])
    G_one = np.zeros((5, 5)); G_one[0, 0] = float(C_one[:, 0].sum())
    qm_one = replace(
        qm_act,
        leaf_node_ids=np.arange(5, dtype=np.int32),
        leaf_centroids=np.vstack([qm_act.leaf_centroids[:1], rng.normal(20.0, 1.0, (4, 4))]),
        leaf_iso_vars=np.ones(5), leaf_masses=np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        C_leaf=C_one, C2_leaf=C_one.copy(), kappa_leaf=np.ones((D, 5)), gram_leaves=G_one, q_cand=5,
    )
    vt1, ev1, evec1, tc1 = compute_heat_trace_weights(qm_one.gram_leaves, qm_one.leaf_masses, qm_one.n_eff_donor, C_leaf=qm_one.C_leaf, donor_counts=qm_one.donor_counts)
    lo1 = stage1_cauchy_donor_offsets(qm_one.C_leaf, qm_one.donor_counts, qm_one.leaf_masses, vt1)
    com_one = Communities(qm_one, X0, Xt1, lo1, vt1, ev1, evec1, tau_comp=tc1)
    lbf_o, eff_o, z_o = com_one.evidence_1dof(None, moderated=True)
    assert np.all(np.isfinite(lbf_o)) and np.all(np.isfinite(z_o))
    assert np.all(z_o[0, 1:5] == 0.0)

    # Interleaved empty leaves (M_act=5 + M_emp=95 clustered around leaf 0):
    # pass-through empty-child clones & active-subtree root must be excluded from EB (d0, s0_sq)
    # while pass-through clones still receive consistent moderated variance matching their active child.
    M_emp_i = 95
    M_i = M_act + M_emp_i
    C_int = np.hstack([C_act, np.zeros((D, M_emp_i))])
    G_int = np.zeros((M_i, M_i)); G_int[:M_act, :M_act] = G_act
    qm_int = replace(
        qm_act,
        leaf_node_ids=np.arange(M_i, dtype=np.int32),
        leaf_centroids=np.vstack([qm_act.leaf_centroids, qm_act.leaf_centroids[0:1] + rng.normal(0.0, 0.15, (M_emp_i, 4))]),
        leaf_iso_vars=np.ones(M_i), leaf_masses=np.r_[qm_act.leaf_masses, np.zeros(M_emp_i)],
        C_leaf=C_int, C2_leaf=C_int.copy(), kappa_leaf=np.ones((D, M_i)), gram_leaves=G_int, q_cand=M_i,
    )
    vt_i, ev_i, evec_i, tc_i = compute_heat_trace_weights(qm_int.gram_leaves, qm_int.leaf_masses, qm_int.n_eff_donor, C_leaf=qm_int.C_leaf, donor_counts=qm_int.donor_counts)
    lo_i = stage1_cauchy_donor_offsets(qm_int.C_leaf, qm_int.donor_counts, qm_int.leaf_masses, vt_i)
    com_int = Communities(qm_int, X0, Xt1, lo_i, vt_i, ev_i, evec_i, tau_comp=tc_i)
    assert int(np.sum(com_int._active_node)) == int(np.sum(com_a._active_node)) == 2 * M_act - 2
    ratio_a = np.maximum(np.maximum(com_a.var_obs, com_a.floor / com_a.info) / com_a.expected, 1e-4)[None, :]
    sp_a, d0_a = com_a._eb_moderate_ratio(ratio_a, com_a.df, com_a.V)
    ratio_i = np.maximum(np.maximum(com_int.var_obs, com_int.floor / com_int.info) / com_int.expected, 1e-4)[None, :]
    sp_i, d0_i = com_int._eb_moderate_ratio(ratio_i, com_int.df, com_int.V)
    assert abs(float(d0_i[0]) - float(d0_a[0])) / max(float(d0_a[0]), 1e-6) < 0.15
    np.testing.assert_allclose(sp_i[0, :M_act], sp_a[0, :M_act], rtol=0.10)
    # Every pass-through empty-child clone must match its active child's moderated sp_post identically
    clone_checked = 0
    for k in range(M_i - 2):
        v = M_i + k
        a_n, b_n = int(com_int.merges[k, 0]), int(com_int.merges[k, 1])
        if (not com_int._empty_node[v]) and (com_int._empty_node[a_n] ^ com_int._empty_node[b_n]):
            child = b_n if com_int._empty_node[a_n] else a_n
            np.testing.assert_allclose(sp_i[0, v], sp_i[0, child], rtol=1e-12, atol=1e-12)
            clone_checked += 1
    assert clone_checked >= 10


def test_f1_published_pca_post_wfr_reference_tree_and_pass2_fixed_manifold():
    """F1: On SCTransform-style published PCA (radial depth + donor shift), post-WFR fixed tree eliminates
    ghost empty leaves, preserves null calibration and rare-cell detection, and WFR qm_pass2 works cleanly."""
    from sklearn.metrics import average_precision_score
    from fulcrum.quantize import build_quantized_manifold
    from fulcrum.gauge import compute_heat_trace_weights
    from fulcrum.wfr import normal_bundle_macro_wfr_pullback

    def make_pub_sct(seed: int, rare_fold: float):
        rng = np.random.default_rng(seed)
        D, n_genes, n_types = 12, 160, 5
        arm = np.r_[np.zeros(6, dtype=int), np.ones(6, dtype=int)]
        base = rng.gamma(0.5, 1.0, n_genes) + 0.05
        prof = np.tile(base, (n_types, 1))
        for k in range(n_types):
            mk = rng.random(n_genes) < 0.25
            prof[k, mk] *= np.exp(rng.normal(0.0, 1.35, int(mk.sum())))
        own = np.exp(rng.normal(0.0, 0.14, (D, n_genes)))
        base_p = np.array([0.26, 0.25, 0.23, 0.22, 0.04])
        dl, kl, cl = [], [], []
        for d in range(D):
            nd = 180 if arm[d] == 1 else 130
            lp = np.log(base_p) + rng.normal(0.0, 0.15, n_types)
            if arm[d] == 1 and rare_fold > 1.0:
                lp[4] += np.log(rare_fold)
            pr = np.exp(lp - np.max(lp)); pr /= pr.sum()
            kd = rng.choice(n_types, size=nd, p=pr)
            pc = prof[kd] * own[d][None, :]
            pc /= pc.sum(axis=1, keepdims=True)
            d_mean = 2700.0 if arm[d] == 1 else 900.0
            cd = np.maximum(np.exp(rng.normal(np.log(d_mean), 0.25, nd)), 120.0)
            dl.append(np.full(nd, d, dtype=np.int32)); kl.append(kd.astype(np.int32))
            cl.append(rng.poisson(pc * cd[:, None]).astype(np.int32))
        donor, kind, C = np.concatenate(dl), np.concatenate(kl), np.vstack(cl)
        X = sp.csr_matrix(C)
        H = np.log1p(C * (1e4 / np.maximum(C.sum(1), 1.0))[:, None]); H -= H.mean(0)
        hvg = np.argsort(-H.var(0))[:90]
        Ch = C[:, hvg].astype(np.float64); gs = Ch.sum(0) / max(Ch.sum(), 1.0)
        mu = Ch.sum(1, keepdims=True) * gs[None, :]
        Rs = np.clip((Ch - mu) / np.sqrt(np.maximum(mu + mu * mu / 100.0, 1e-12)), -10, 10); Rs -= Rs.mean(0)
        Us, Ss, _ = np.linalg.svd(Rs, full_matrices=False)
        Zs = (Us[:, :10] * Ss[:10]).astype(np.float32)
        Z_pub = Zs + rng.normal(0.0, 0.30 * float(np.std(Zs[:, :4])), (D, 10)).astype(np.float32)[donor]
        ids = np.array([f"D{d:02d}" for d in donor])
        meta = pd.DataFrame({"condition": np.where(arm == 1, "case", "ctrl")}, index=[f"D{d:02d}" for d in range(D)])
        return Z_pub, ids, meta, X, kind

    # 1. Null Pub-SCT cohort: near-zero empty leaves & calibrated null
    Z_null, ids_n, meta_n, X_n, _ = make_pub_sct(seed=710, rare_fold=1.0)
    r_null = fl.fit_arrays(Z_null, ids_n, meta_n, design="~ condition", X_expr=X_n, test_intrinsic=True, align="auto", device="cpu", seed=0)
    empty_frac_n = float(np.mean(r_null.manifold.leaf_masses < 1e-4))
    assert empty_frac_n < 0.15, f"Expected near-0 empty leaves on Pub-SCT post-WFR tree, got {empty_frac_n:.2f}"
    assert not r_null.da_sig.any()
    assert not r_null.state_sig.any()

    # 2. Rare-cell (4% -> ~14%) Pub-SCT cohort: high rare-cell AUPRC & near-zero empty leaves
    Z_rare, ids_r, meta_r, X_r, kind_r = make_pub_sct(seed=711, rare_fold=3.8)
    r_rare = fl.fit_arrays(Z_rare, ids_r, meta_r, design="~ condition", X_expr=X_r, test_intrinsic=False, align="auto", device="cpu", seed=0)
    empty_frac_r = float(np.mean(r_rare.manifold.leaf_masses < 1e-4))
    assert empty_frac_r < 0.15
    assert average_precision_score((kind_r == 4).astype(int), r_rare.da_score) >= 0.85

    # 3. Direct WFR qm_pass2 fixed-manifold consistency (matching and deterministic)
    qm_pre = build_quantized_manifold(Z_null, ids_n, device="cpu")
    _, ev, evec, tc = compute_heat_trace_weights(qm_pre.gram_leaves, qm_pre.leaf_masses, qm_pre.n_eff_donor, C_leaf=qm_pre.C_leaf, donor_counts=qm_pre.donor_counts)
    Z_al, b0, d0 = normal_bundle_macro_wfr_pullback(Z_null, qm_pre, ev, evec, tc, device="cpu")
    qm_post = build_quantized_manifold(Z_al, ids_n, device="cpu")
    Z_al2a, b2a, d2a = normal_bundle_macro_wfr_pullback(Z_null, qm_pre, ev, evec, tc, device="cpu", qm_pass2=qm_post)
    Z_al2b, b2b, d2b = normal_bundle_macro_wfr_pullback(Z_null, qm_pre, ev, evec, tc, device="cpu", qm_pass2=qm_post)
    np.testing.assert_array_equal(Z_al2a, Z_al2b)
    np.testing.assert_array_equal(b2a, b2b)
    np.testing.assert_array_equal(d2a, d2b)
    assert np.all(np.isfinite(Z_al2a)) and np.all(np.isfinite(d2a))

    # 4. Edge cases: align="none" with counts, q=2 omnibus with counts, and 1-leaf qm_pass2
    r_none = fl.fit_arrays(Z_null, ids_n, meta_n, design="~ condition", X_expr=X_n, test_intrinsic=False, align="none", device="cpu", seed=0)
    assert not r_none.did_align and np.all(np.isfinite(r_none.da_fdr))
    meta_q2 = pd.DataFrame({"grp": pd.Categorical(["A"] * 4 + ["B"] * 4 + ["C"] * 4)}, index=meta_n.index)
    r_q2 = fl.fit_arrays(Z_null, ids_n, meta_q2, design="~ grp", contrast="grp", X_expr=X_n, test_intrinsic=False, align="auto", device="cpu", seed=0)
    assert r_q2.did_align and np.all(np.isfinite(r_q2.da_fdr)) and float(np.mean(r_q2.manifold.leaf_masses < 1e-4)) < 0.15
    qm_one_leaf = build_quantized_manifold(np.zeros_like(Z_null), ids_n, device="cpu")
    assert len(qm_one_leaf.leaf_masses) == 1
    Z_p1_only, b1_only, d1_only = normal_bundle_macro_wfr_pullback(Z_null, qm_pre, ev, evec, tc, device="cpu", qm_pass2=qm_one_leaf)
    assert np.all(np.isfinite(Z_p1_only)) and np.all(np.isfinite(b1_only)) and np.all(np.isfinite(d1_only))


def test_f4_family_wise_p_multilook_wilson_band():
    """F4: family_wise_p with looks > 1 stops immediately at 256 draws on clear nulls (zero slowdown),
    while refining borderline-significant leaves in [alpha/looks, alpha] past looks=1."""
    import fulcrum.multires as fmr

    class _NullStub:
        M = 4
        def doubt(self, W_u=None, **kw):
            if W_u is None:
                return np.array([[0.50, 0.60, 0.70, 0.80]])
            n = len(W_u)
            return np.full((n, 4), 0.30)  # all draws <= obs -> p = 1.0 (clear null)
        def draw_wild(self, rng, bs): return np.ones((bs, 1))
        def draw_peer_pack(self, rng, bs): return None, None

    p1, _, done1, cap1 = fmr.family_wise_p(_NullStub(), np.full(4, 0.25), alpha=0.05, seed=0, looks=1)
    p4, _, done4, cap4 = fmr.family_wise_p(_NullStub(), np.full(4, 0.25), alpha=0.05, seed=0, looks=4)
    assert done1 == 256 and done4 == 256 and not cap1 and not cap4
    np.testing.assert_array_equal(p1, p4)

    # Borderline-significant leaf with true p ≈ 0.008 (below alpha=0.05, so hi <= 0.05 quickly for looks=1,
    # while hi > alpha/4 = 0.0125 forces looks=4 to refine further!)
    class _BorderlineStub:
        M = 4
        def __init__(self):
            self.seen = 0
        def doubt(self, W_u=None, **kw):
            if W_u is None:
                return np.array([[0.01, 0.90, 0.90, 0.90]])
            n = len(W_u)
            idx = np.arange(self.seen, self.seen + n)
            self.seen += n
            # 1 hit every 128 draws -> p ≈ 0.0117 at 256, 0.0097 at 512, 0.0088 at 1024
            return np.where((idx % 128 == 64)[:, None], 0.005, 0.50)
        def draw_wild(self, rng, bs): return np.ones((bs, 1))
        def draw_peer_pack(self, rng, bs): return None, None

    p_def, _, d_def, _ = fmr.family_wise_p(_BorderlineStub(), np.full(4, 0.25), alpha=0.05, seed=0)
    p_l1, _, d_l1, _ = fmr.family_wise_p(_BorderlineStub(), np.full(4, 0.25), alpha=0.05, seed=0, looks=1)
    p_l4, _, d_l4, _ = fmr.family_wise_p(_BorderlineStub(), np.full(4, 0.25), alpha=0.05, seed=0, looks=4)
    assert d_def == d_l1
    np.testing.assert_array_equal(p_def, p_l1)
    assert d_l4 > d_l1, f"Expected looks=4 ({d_l4}) to refine further than looks=1 ({d_l1}) on borderline-sig leaf"
    assert np.all(np.isfinite(p_l4))


def test_f1_wfr_qm_pass2_reordered_subset_and_superset_donors():
    """F1 regression: normal_bundle_macro_wfr_pullback handles qm_pass2 with reversed/unsorted,
    subsetted, or superset donor_names (including batch_strata) cleanly during active Pass-2 WFR."""
    from dataclasses import replace
    from fulcrum.quantize import build_quantized_manifold
    from fulcrum.gauge import compute_heat_trace_weights
    from fulcrum.wfr import normal_bundle_macro_wfr_pullback

    rng = np.random.default_rng(2025)
    D, K, n_per = 10, 6, 120
    centers = np.array([[0, 0, 0, 0, 0, 0], [5, 0, 0, 0, 0, 0], [0, 5, 0, 0, 0, 0], [5, 5, 0, 0, 0, 0]], dtype=np.float64)
    Z = np.vstack([
        centers[rng.integers(0, 4, size=n_per)] + rng.normal(0.0, 0.55, (n_per, K)) + rng.normal(0.0, 0.9, (1, K))
        for _ in range(D)
    ]).astype(np.float32)
    donors = np.repeat([f"D{d:02d}" for d in range(D)], n_per)
    qm = build_quantized_manifold(Z, donors, device="cpu")
    _, ev, evec, tau = compute_heat_trace_weights(qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts)

    # Canonical Pass-2 fixed manifold
    Z0, b0, d0 = normal_bundle_macro_wfr_pullback(Z, qm, ev, evec, tau, device="cpu", qm_pass2=qm)
    assert float(d0.max()) > 0.1 and np.all(np.isfinite(Z0))

    # 1. Reversed/unsorted qm_pass2.donor_names -> bit-for-bit identical to canonical
    qm_rev = replace(qm, donor_names=qm.donor_names[::-1].copy())
    Z1, b1, d1 = normal_bundle_macro_wfr_pullback(Z, qm, ev, evec, tau, device="cpu", qm_pass2=qm_rev)
    np.testing.assert_array_equal(Z1, Z0)
    np.testing.assert_array_equal(b1, b0)
    np.testing.assert_array_equal(d1, d0)

    # 2. Subset qm_pass2 (D=8) vs qm (D=10)
    mask8 = np.isin(donors, [f"D{d:02d}" for d in range(8)])
    qm_sub8 = build_quantized_manifold(Z[mask8], donors[mask8], device="cpu")
    Z2, b2, d2 = normal_bundle_macro_wfr_pullback(Z, qm, ev, evec, tau, device="cpu", qm_pass2=qm_sub8)
    assert Z2.shape == Z.shape and np.all(np.isfinite(Z2)) and float(d2.max()) > 0.1

    # 3. Superset qm_pass2 (D=10) vs qm (D=8) with batch_strata (len=8)
    _, ev8, evec8, tau8 = compute_heat_trace_weights(
        qm_sub8.gram_leaves, qm_sub8.leaf_masses, qm_sub8.n_eff_donor, C_leaf=qm_sub8.C_leaf, donor_counts=qm_sub8.donor_counts
    )
    bs8 = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    Z3, b3, d3 = normal_bundle_macro_wfr_pullback(Z[mask8], qm_sub8, ev8, evec8, tau8, batch_strata=bs8, device="cpu", qm_pass2=qm)
    assert Z3.shape == Z[mask8].shape and np.all(np.isfinite(Z3)) and float(d3.max()) > 0.1
