"""Comprehensive unit, statistical, determinism, and CPU/CUDA tests for Fulcrum."""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import pytest
import fulcrum as fl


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
    assert r.calibration_regime == "latent_wild_mammen_pln_bootstrap"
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
    assert r_pn.calibration_regime == "exact_stratified_permutation"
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
    r05 = fl.fit(adata, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
    r10 = fl.fit(adata, design="~ condition", sample_key="donor", contrast="condition", alpha=0.10, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
    assert np.allclose(r05.da_fdr, r10.da_fdr, atol=1e-12)
    # At D=8 (p_min=1/35 <= 0.05), both DA and state stay in exact_stratified_permutation across alpha=0.05 and 0.10
    ad8 = _make_toy_cohort(seed=18, n_donors=8, n_clusters=4, expand_ct0=2.5, intrinsic_ct1=1.5)
    r8_05 = fl.fit(ad8, design="~ condition", sample_key="donor", contrast="condition", align="none", alpha=0.05, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
    r8_10 = fl.fit(ad8, design="~ condition", sample_key="donor", contrast="condition", align="none", alpha=0.10, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu", copy=True)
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
    """Verify Smyth-HC2 + Welch-Satterthwaite DA score calibrates unbalanced unequal-variance DA nulls."""
    from fulcrum.glmm import build_design_matrix, fit_null_only_batch
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.calibration import run_exchangeable_da_inference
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
            X0 = np.delete(X, tcols, axis=1)
            dc = C.sum(1)
            lm = C.sum(0) / C.sum()
            vt, evL, evecL, tau = compute_heat_trace_weights(gram, lm, float(dc.mean()), C_leaf=C, donor_counts=dc)
            loff = stage1_cauchy_donor_offsets(C, dc, lm, vt)
            nl = fit_null_only_batch(C, loff, X0, X.shape[1])
            da = run_exchangeable_da_inference(nl, C, loff, np.ones_like(C), X, tcols, strata, tcat, lm, vt, evL, evecL, tau, n_draws=250, alpha=0.05, seed=s)
            hits += int(np.any(da["leaf_sig"]))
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
    from fulcrum.calibration import _block_contrast_leverage_1dof, _block_contrast_leverage_omnibus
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
            Xp_o = (Xp_orth_w / sw[:, None])[None, :, :, None]
            Info_m = np.einsum("dm,bdjm,bdkm->bmjk", W0_m, Xp_o, Xp_o)
            Info_inv = np.linalg.inv(Info_m)
            Ix = np.einsum("bmjk,bdkm->bdjm", Info_inv, Xp_o)
            h_p = W0_m[None, :, :] * np.einsum("bdjm,bdjm->bdm", Xp_o, Ix)
            w_g = np.einsum("gd,bdm->bgm", G_mat, h_p / float(q))
            h_omni = _block_contrast_leverage_omnibus(G_mat, W0_m, Xp_o, X0, XtWX0_inv, Info_inv, w_g)[0, :, 0]
            # Trace-averaged Rayleigh quotient across orthonormal U columns
            h_tr = np.zeros(n_blks)
            for g in range(n_blks):
                Vg = (G_mat[g][:, None] * U)
                h_tr[g] = float(np.trace(Vg.T @ H_full @ Vg) / np.trace(Vg.T @ Vg))
            assert np.allclose(h_omni, np.minimum(h_tr, 0.90), atol=1e-12)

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

    from fulcrum.gauge import _multivariate_cauchy_mode_residual_batch
    B, M, q = 2, 10, 2
    beta_v = np.zeros((B, M, q))
    beta_v[:, :, 0] -= 1.2
    beta_v[:, :, 1] += 0.8
    beta_v[:, 0, :] += np.array([3.5, -2.0])  # 1 shifted outlier leaf
    Info = np.broadcast_to(np.eye(q)[None, None, :, :] * 25.0, (B, M, q, q)).copy()
    Tf = np.einsum("bmij,bmj->bmi", Info, beta_v)
    f0_n2 = np.einsum("bmi,bmi->bm", beta_v, Tf) + 1.0
    w = np.ones(M) / M
    c_q = _multivariate_cauchy_mode_residual_batch(Info, Tf, f0_n2, w)
    assert np.allclose(c_q[:, 0], 1.2, atol=0.1)
    assert np.allclose(c_q[:, 1], -0.8, atol=0.1)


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
    from fulcrum.calibration import _bell_mccaffrey_df_wls_1dof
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
    df_fast = _bell_mccaffrey_df_wls_1dof(W0, x_orth, X0, XtWX0_inv, info, h0_raw, w_hc, inv_1mh, float(D - P0 - 1))[0, 0]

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
    assert res10[0].n_draws_used == 125
    assert res10[0].intrinsic.n_draws_used == 125
    for r in res10[1:]:
        assert np.array_equal(res10[0].da_sig, r.da_sig)
        assert np.array_equal(res10[0].state_sig, r.state_sig)
        assert float(np.max(np.abs(res10[0].da_fdr - r.da_fdr))) == 0.0
        assert float(np.max(np.abs(res10[0].state_fdr - r.state_fdr))) == 0.0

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
                g_hits += int((r.intrinsic.gene_fdr <= 0.05).any())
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

    X_int = sp.csr_matrix(np.vstack(Cl_null))
    X_sc = X_int * 1.3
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

    ac = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl_comp)), obs=obs.copy()); ac.obsm["X_pca"] = Z_all.copy()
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
    assert res_3v3[0].calibration_regime == "exact_stratified_permutation"
    assert res_3v3[0].p_min_attainable == pytest.approx(0.10)
    assert res_3v3[0].design_underpowered_for_alpha is True
    assert res_3v3[0].n_draws_used == 9
    assert not res_3v3[0].da_sig.any()
    for r in res_3v3[1:]:
        assert np.array_equal(res_3v3[0].da_sig, r.da_sig)
        assert float(np.max(np.abs(res_3v3[0].da_fdr - r.da_fdr))) == 0.0

    # Alpha-independence on 3-vs-3 (at alpha=0.10 design is NOT underpowered, yet da_fdr is bit-for-bit identical)
    with pytest.warns(UserWarning, match="q_min_attainable"):
        r3_a10 = fl.fit(a3, design="~ condition", sample_key="donor", contrast="condition", alpha=0.10, seed=0, device="cpu", copy=True)
    # Exact pooled BH q_min = M / (1 + 9*M) > 0.10 on 3-vs-3 (underpowered at 0.10, powered at 0.12)
    assert r3_a10.design_underpowered_for_alpha is True
    r3_a12 = fl.fit(a3, design="~ condition", sample_key="donor", contrast="condition", alpha=0.12, seed=0, device="cpu", copy=True)
    assert r3_a12.design_underpowered_for_alpha is False
    assert float(np.max(np.abs(res_3v3[0].da_fdr - r3_a12.da_fdr))) == 0.0
    assert np.allclose(res_3v3[0].da_fdr, r3_a10.da_fdr, atol=1e-12)

    # 2. Asymmetric 5-vs-1 (b_exact=6, NOT neg-symmetric -> b_orbit=6, p_min=1/6)
    a51 = _make_toy_cohort(seed=92, n_donors=6, expand_ct0=4.0)
    a51.obs["condition"] = pd.Categorical(
        np.where(a51.obs["donor"] == "D05", "case", "ctrl"), categories=["ctrl", "case"]
    )
    with pytest.warns(UserWarning, match="p_min_attainable"):
        r51 = fl.fit(a51, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, seed=0, device="cpu", copy=True)
    assert r51.p_min_attainable == pytest.approx(1.0 / 6.0)
    assert r51.design_underpowered_for_alpha is True
    assert r51.n_draws_used == 5
    assert not r51.da_sig.any()

    # 3. 2-vs-2 (b_exact=6, neg-symmetric -> b_orbit=3, p_min=1/3) and 1-vs-1 (b_orbit=1, p_min=1.0, 0 draws)
    a22 = _make_toy_cohort(seed=93, n_donors=4, expand_ct0=4.0)
    with pytest.warns(UserWarning, match="p_min_attainable"):
        r22 = fl.fit(a22, design="~ condition", sample_key="donor", contrast="condition", alpha=0.05, seed=0, device="cpu", copy=True)
    assert r22.p_min_attainable == pytest.approx(1.0 / 3.0)
    assert r22.design_underpowered_for_alpha is True
    assert r22.n_draws_used == 2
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
    a_null = _make_toy_cohort(seed=95, n_donors=16, expand_ct0=1.0)
    r_auto = fl.fit(a_null, design="~ condition + batch", sample_key="donor", contrast="condition", seed=0, device="cpu", copy=True)
    assert r_auto.n_draws_used == 256
    assert not r_auto.da_sig.any()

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
    from fulcrum.calibration import run_exchangeable_da_inference
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.glmm import build_design_matrix, fit_null_only_batch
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
    nuis = [j for j in range(X.shape[1]) if j not in set(tcols)]
    nl = fit_null_only_batch(qm.C_leaf, loff, X[:, nuis], X.shape[1], kappa=qm.kappa_leaf)
    with pytest.warns(UserWarning, match="max_draws=32"):
        da_cap = run_exchangeable_da_inference(
            nl, qm.C_leaf, loff, qm.kappa_leaf, X, tcols, b_st, tcat, qm.leaf_masses, vt, evL, evecL, tau,
            n_draws=None, alpha=0.05, seed=0, mc_tol=1e-6, max_draws=32,
        )
    assert da_cap["n_draws_capped"] is True
    assert da_cap["n_draws_used"] == 32
    assert da_cap["mc_se_q"] > 0.0


def test_log1p_uns_declaration_explicit_layer_no_silent_redirect_and_override():
    """Verify uns['log1p'] with layer=None warns and uses adata.X without silently redirecting to layers/raw, while explicit layer= and exposure_norm='median_ratio' work cleanly."""
    import warnings as _w
    rg = np.random.default_rng(8195)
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
    C_raw = sp.csr_matrix(np.vstack(Cl))
    X_log = C_raw.copy()
    tot = np.maximum(np.asarray(X_log.sum(axis=1)).ravel(), 1.0)
    X_log = sp.diags(1e4 / tot) @ X_log
    X_log.data = np.log1p(X_log.data)
    obs = pd.DataFrame({"donor": np.concatenate(dl), "cond": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])})
    Z_all = np.vstack(Zl)

    # Reference raw-count run
    a_cnt = ad.AnnData(X=C_raw.copy(), obs=obs.copy()); a_cnt.obsm["X_pca"] = Z_all.copy()
    r_cnt = fl.fit(a_cnt, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r_cnt.intrinsic.exposure_norm_applied
    assert r_cnt.intrinsic.expression_source == "X"
    assert a_cnt.uns["fulcrum"]["expression_source"] == "X"
    assert int(r_cnt.state_sig.sum()) == 0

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
    assert r_layer.intrinsic.exposure_norm_applied
    assert r_layer.intrinsic.expression_source == "layers[counts]"
    assert a_lay.uns["fulcrum"]["expression_source"] == "layers[counts]"
    assert int(r_layer.state_sig.sum()) == 0
    assert float(np.max(np.abs(r_layer.state_fdr - r_cnt.state_fdr))) == 0.0
    assert float(np.max(np.abs(r_layer.intrinsic.gene_fdr - r_cnt.intrinsic.gene_fdr))) == 0.0

    # 3. Stale uns['log1p'] on raw-count X with explicit exposure_norm='median_ratio' overrides without warning
    a_stale = ad.AnnData(X=C_raw.copy(), obs=obs.copy()); a_stale.obsm["X_pca"] = Z_all.copy()
    a_stale.uns["log1p"] = {"base": None}
    with _w.catch_warnings(record=True) as rec_s:
        _w.simplefilter("always")
        r_ov = fl.fit(a_stale, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, exposure_norm="median_ratio", seed=0, device="cpu")
    assert not any("log1p" in str(w.message) for w in rec_s)
    assert r_ov.intrinsic.exposure_norm_applied
    assert r_ov.intrinsic.expression_source == "X"
    assert int(r_ov.state_sig.sum()) == 0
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
        X_csr = sp.csr_matrix(np.vstack(Cl))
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
    from fulcrum.gauge import _cauchy_mode_batch, _multivariate_cauchy_mode_residual_batch, stage2_asymmetric_eb_gauge_batch

    # 1. M == 0 safety
    assert _cauchy_mode_batch(np.zeros((2, 0)), np.zeros((2, 0)), np.zeros(0)).shape == (2,)
    assert _multivariate_cauchy_mode_residual_batch(
        np.zeros((2, 0, 2, 2)), np.zeros((2, 0, 2)), np.ones((2, 0)), np.zeros(0)
    ).shape == (2, 2)
    c0, pi0, pm0 = stage2_asymmetric_eb_gauge_batch(np.zeros((2, 0)), np.zeros((2, 0)), np.zeros(0), np.zeros(0))
    assert c0.shape == (2,) and pi0.shape == (2,) and pm0.shape == (2, 0)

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
        assert int((r.intrinsic.gene_fdr <= 0.05).sum()) == 0, f"D={D_s}: 1-donor spike leaked genes!"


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
    a_sig = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl_sig)), obs=obs.copy()); a_sig.obsm["X_pca"] = Z_all.copy()
    r_sig = fl.fit(a_sig, design="~ cond", sample_key="donor", contrast="cond", test_intrinsic=True, allow_non_count=True, align="none", seed=0, device="cpu")
    assert int((r_sig.intrinsic.gene_fdr[:15] <= 0.05).sum()) >= 12
    assert int((r_sig.intrinsic.gene_fdr[15:] <= 0.05).sum()) <= 3

    a_null = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl_null)), obs=obs.copy()); a_null.obsm["X_pca"] = Z_all.copy()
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
    """Verify Small-design rule: derived p_min > alpha routes small replicated state designs (5-pair, 3v3) to Langsrud rotation with warning while DA abstains strictly, and 5v1 singleton arm stays safe."""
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
    assert r5.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
    assert float(r5.state_sig[c0_mask].mean()) >= 0.90
    assert any("orthogonal rotation" in str(w.message) for w in wrec)

    # 2. No dead band: 5-pair at alpha=0.0626 (between 1/16=0.0625 and pooled q_min) still rotates & keeps full state power!
    r5_db = fl.fit(a5, design="~ cond + pair", sample_key="donor", contrast="cond", use_rep="X_pca", alpha=0.0626, test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r5_db.design_underpowered_for_alpha is True
    assert r5_db.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
    assert float(r5_db.state_sig[c0_mask].mean()) >= 0.90

    # 3. No dead band: 3-vs-3 at alpha=0.10 (between 1/10=0.10 and pooled q_min > 0.10) rotates cleanly & keeps full state power!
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
    assert r33_10.design_underpowered_for_alpha is True
    assert r33_10.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
    assert float(r33_10.state_sig[np.concatenate(m3)].mean()) >= 0.90

    # 4. 5v1 singleton-arm (only donor 5 shifted!) and 2-pair (df_resid >= 1) both rotate & recover planted state shifts while DA abstains strictly!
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
    assert r51.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
    assert float(r51.state_sig[np.concatenate(m51)].mean()) >= 0.80

    obs_2p = pd.DataFrame({"donor": np.concatenate(dl[:4]), "cond": pd.Categorical(np.concatenate(cl[:4]), categories=["ctrl", "case"]), "pair": pd.Categorical(np.concatenate(bl[:4]))})
    a2p = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl[:4])), obs=obs_2p); a2p.obsm["X_pca"] = np.vstack(Zl[:4])
    r2p = fl.fit(a2p, design="~ cond + pair", sample_key="donor", contrast="cond", use_rep="X_pca", test_intrinsic=True, allow_non_count=True, seed=0, device="cpu")
    assert r2p.design_underpowered_for_alpha is True and int(r2p.da_sig.sum()) == 0
    assert r2p.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation"
    assert float(r2p.state_sig[np.concatenate(is_c0[:4])].mean()) >= 0.80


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
    a51 = ad.AnnData(X=sp.csr_matrix(np.vstack(Cl)), obs=obs)
    a51.obsm["X_pca"] = np.vstack(Zl)
    r51 = fl.fit(
        a51, design="~ cond", sample_key="donor", contrast="cond",
        use_rep="X_pca", align="none", test_intrinsic=True, allow_non_count=True, n_draws=256, seed=0, device="cpu",
    )
    assert r51.da_sig.sum() == 0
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

    # 2. Direct calibration.py edge-case guard: rank-deficient X0 (collinear + zero column) & P0 == 0 & non-saturated continuous X0
    from fulcrum.calibration import run_exchangeable_da_inference
    from fulcrum.glmm import fit_null_only_batch
    D, M = 10, 4
    C = rg.poisson(50.0, (D, M)).astype(np.float64)
    off = np.zeros(D, dtype=np.float64)
    kap = np.ones((D, M), dtype=np.float64)
    masses = np.full(M, 1.0 / M)
    ev = np.linspace(0.0, 1.0, M)
    evec = np.eye(M)
    # Rank-deficient X0: [1, 1, 0] + target
    X_rd = np.column_stack([np.ones(D), np.ones(D), np.zeros(D), np.array([0.0] * 5 + [1.0] * 5)])
    nf_rd = fit_null_only_batch(C, off, X_rd[:, :3], X_rd.shape[1], kappa=kap)
    res_rd = run_exchangeable_da_inference(nf_rd, C, off, kap, X_rd, [3], None, True, masses, masses, ev, evec, 1.0, n_draws=64, seed=0)
    assert np.all(np.isfinite(res_rd["leaf_pval"])) and np.all(np.isfinite(res_rd["leaf_fdr"]))
    # Continuous nuisance (non-saturated -> wild bootstrap runs cleanly)
    X_cont = np.column_stack([np.ones(D), np.linspace(-1.0, 1.0, D), np.array([0.0] * 5 + [1.0] * 5)])
    nf_c = fit_null_only_batch(C, off, X_cont[:, :2], X_cont.shape[1], kappa=kap)
    res_c = run_exchangeable_da_inference(nf_c, C, off, kap, X_cont, [2], None, True, masses, masses, ev, evec, 1.0, n_draws=64, seed=0)
    assert res_c["calibration_regime"] == "latent_wild_mammen_pln_bootstrap"
    assert np.all(np.isfinite(res_c["leaf_pval"]))
    # P0 == 0 (no nuisance column) runs cleanly without SVD error
    X_p0 = np.array([0.0] * 5 + [1.0] * 5)[:, None]
    res_p0 = run_exchangeable_da_inference(nf_rd, C, off, kap, X_p0, [0], None, True, masses, masses, ev, evec, 1.0, n_draws=64, seed=0)
    assert np.all(np.isfinite(res_p0["leaf_pval"])) and np.all(np.isfinite(res_p0["leaf_fdr"]))


def test_v091_omnibus_high_breakdown_45pct_expansion():
    """Zero-iteration O(q)-equivariant H0-PCA weighted median keeps high breakdown across 5x/1x, 5x/3x, and 10x/1x expansions with exact order & rotation equivariance."""
    import itertools
    from fulcrum.gauge import _multivariate_cauchy_mode_residual_batch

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

    # Direct O(q) rotation equivariance check on live _multivariate_cauchy_mode_residual_batch
    rg_r = np.random.default_rng(42)
    beta_t = rg_r.normal(size=(8, 25, 3))
    beta_t[:, :11, :] += 5.0
    A_t = rg_r.normal(size=(8, 25, 3, 3))
    Info_t = np.einsum("bmik,bmjk->bmij", A_t, A_t) + np.eye(3)
    phi_t = rg_r.uniform(0.5, 2.0, size=(8, 25))
    Info_phi = Info_t / phi_t[:, :, None, None]
    Tf_phi = np.einsum("bmij,bmj->bmi", Info_phi, beta_t)
    f0_n2 = np.einsum("bmi,bmi->bm", beta_t, Tf_phi) + 1.0
    w_t = rg_r.uniform(0.2, 1.0, size=25)
    Q_rot, _ = np.linalg.qr(rg_r.normal(size=(3, 3)))
    c_base = _multivariate_cauchy_mode_residual_batch(Info_phi, Tf_phi, f0_n2, w_t)
    c_rot = _multivariate_cauchy_mode_residual_batch(
        np.einsum("ij,bmjk,lk->bmil", Q_rot, Info_phi, Q_rot),
        np.einsum("ij,bmj->bmi", Q_rot, Tf_phi),
        f0_n2, w_t,
    )
    assert float(np.max(np.abs(c_rot - (c_base @ Q_rot.T)))) < 1e-10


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


def _capture_cuda_vs_cpu_stats(fn, cal):
    real_t = cal.student_t
    out, logs, calls = {}, {}, {"n": 0}
    orig = cal._cauchy_mode_batch_cuda

    class _T:
        def __getattr__(self, k):
            return getattr(real_t, k)

        def logsf(self, x, df=None, *a, **k):
            xx = np.asarray(x)
            if xx.ndim == 2:
                cur.append((xx.copy(), np.broadcast_to(np.asarray(df), xx.shape).copy()))
            return real_t.logsf(x, df)

    def _spy(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    cal.student_t = _T()
    cal._cauchy_mode_batch_cuda = _spy
    try:
        for dev in ("cpu", "cuda"):
            cur = []
            calls["n"] = 0
            out[dev] = fn(dev)
            logs[dev] = cur
            out[dev + "_kernel_calls"] = calls["n"]
    finally:
        cal.student_t = real_t
        cal._cauchy_mode_batch_cuda = orig
    assert len(logs["cpu"]) == len(logs["cuda"]) > 0
    dt = max(float(np.abs(a[0] - b[0]).max()) for a, b in zip(logs["cpu"], logs["cuda"]))
    ddf = max(float(np.abs(a[1] - b[1]).max()) for a, b in zip(logs["cpu"], logs["cuda"]))
    return out, dt, ddf


def test_v010_cuda_perm_inf_exact_cpu_parity_and_5rep_determinism():
    """Mutation-verified M>=20 & P0=70 CUDA 1-DoF perm_inf matches CPU on every draw statistic and df, plus 5-rep 0.0 determinism."""
    try:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    except ImportError:
        pytest.skip("PyTorch not installed")
    from fulcrum import calibration as cal, gauge as fg, glmm as fgl

    # Part 1: uneven leaf sizes -> uneven leaf SEs (exercises 0.25*se_med^2 floor & unclamped SURE ratio)
    rg = np.random.default_rng(7)
    n, D = 60000, 20
    don = rg.integers(0, D, n)
    sizes = np.array([0.30, 0.20, 0.14, 0.10, 0.08, 0.06, 0.04, 0.03, 0.02, 0.012, 0.008, 0.005, 0.003, 0.002])
    sizes = sizes / sizes.sum()
    cl = rg.choice(len(sizes), n, p=sizes)
    sw = (cl == 0) & (don >= 10) & (rg.random(n) < 0.35)
    cl[sw] = 5
    cen = rg.normal(0, 4, (len(sizes), 10))
    Z = (cen[cl] + rg.normal(0, 1, (n, 10))).astype(np.float32)
    ids = np.array([f"D{i:02d}" for i in don])
    meta = pd.DataFrame({"group": pd.Categorical(["ctrl"] * 10 + ["case"] * 10, categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(D)])
    o, dt, ddf = _capture_cuda_vs_cpu_stats(
        lambda dev: fl.fit_arrays(Z, ids, meta, design="~ group", contrast="group[T.case]", align="none", n_draws=128, seed=0, device=dev),
        cal,
    )
    assert o["cuda"].n_leaves >= 16 and o["cuda_kernel_calls"] > 0 and o["cpu_kernel_calls"] == 0
    assert dt <= 1e-9 and ddf <= 1e-6, (dt, ddf)
    assert int((o["cpu"].da_sig != o["cuda"].da_sig).sum()) == 0
    assert float(np.max(np.abs(o["cpu"].da_fdr - o["cuda"].da_fdr))) <= 1e-12

    # Part 1b: 24-cluster fixture statistic parity + 5-repeat H100 bit-identity
    rg2 = np.random.default_rng(77)
    n_k, n_d = 24, 16
    cents = rg2.normal(0, 1, (n_k, 10)) * 7.0
    Zl, sl = [], []
    for d in range(n_d):
        p = np.ones(n_k, dtype=np.float64)
        if d >= n_d // 2:
            p[:4] *= 3.5
        p /= p.sum()
        idx_k = rg2.choice(n_k, size=480, p=p)
        Zl.append((cents[idx_k] + rg2.normal(0, 0.45, (480, 10))).astype(np.float32))
        sl.append(np.full(480, f"D{d:02d}"))
    Zb = np.vstack(Zl); sb = np.concatenate(sl)
    mb = pd.DataFrame({"group": pd.Categorical(["ctrl"] * 8 + ["case"] * 8, categories=["ctrl", "case"])}, index=[f"D{i:02d}" for i in range(n_d)])
    ob, dtb, ddfb = _capture_cuda_vs_cpu_stats(
        lambda dev: fl.fit_arrays(Zb, sb, mb, design="~ group", contrast="group[T.case]", align="none", n_draws=128, seed=0, device=dev),
        cal,
    )
    assert ob["cuda"].n_leaves >= 16 and ob["cuda_kernel_calls"] > 0
    assert dtb <= 1e-9 and ddfb <= 1e-6, (dtb, ddfb)
    r_g = ob["cuda"]
    for _ in range(4):
        r_g2 = fl.fit_arrays(Zb, sb, mb, design="~ group", contrast="group[T.case]", align="none", n_draws=128, seed=0, device="cuda")
        assert int((r_g2.da_sig != r_g.da_sig).sum()) == 0
        assert float(np.max(np.abs(r_g2.da_fdr - r_g.da_fdr))) == 0.0

    # Part 2: 70 pairs (P0 = 70, X0_pairs is None), exact stratified permutation regime with pair strata!
    D70, M24 = 140, 24
    C70 = rg.poisson(35.0, size=(D70, M24)).astype(np.float64)
    C70[70:, :3] = rg.poisson(80.0, size=(70, 3)).astype(np.float64)
    dc70 = C70.sum(axis=1); lm70 = C70.sum(axis=0) / C70.sum()
    G70 = np.eye(M24) * 0.8 + 0.2 / M24
    vt70, ev70, evec70, tau70 = fg.compute_heat_trace_weights(G70, lm70, float(D70), C_leaf=C70, donor_counts=dc70)
    off70 = fg.stage1_cauchy_donor_offsets(C70, dc70, lm70, vt70)
    X0_70 = np.zeros((D70, 70), dtype=np.float64)
    for i in range(70):
        X0_70[i, i] = 1.0; X0_70[70 + i, i] = 1.0
    Xp70 = np.column_stack([X0_70, np.concatenate([np.zeros(70), np.ones(70)])])
    strata70 = np.concatenate([np.arange(70), np.arange(70)])
    nf70 = fgl.fit_null_only_batch(C70, off70, X0_70, 71, kappa=np.ones((D70, M24)))
    o70, dt70, ddf70 = _capture_cuda_vs_cpu_stats(
        lambda dev: cal.run_exchangeable_da_inference(
            nf70, C70, off70, np.ones((D70, M24)), Xp70, [70], strata70, True, lm70, vt70, ev70, evec70, tau70,
            n_draws=64, alpha=0.05, seed=0, leaf_degrees=np.sum(G70, axis=1), device=dev,
        ),
        cal,
    )
    assert o70["cuda"]["calibration_regime"] == "exact_stratified_permutation"
    assert o70["cuda_kernel_calls"] > 0 and o70["cpu_kernel_calls"] == 0
    assert dt70 <= 1e-9 and ddf70 <= 1e-6, (dt70, ddf70)
    assert np.array_equal(o70["cpu"]["leaf_sig"], o70["cuda"]["leaf_sig"])
    assert float(np.max(np.abs(o70["cpu"]["leaf_pval"] - o70["cuda"]["leaf_pval"]))) <= 1e-12


def test_v011_converged_svd_glmm_zero_depth_clouds_and_edge_cases():
    """Converged unregularized weighted-SVD null GLMM eliminates equal-prop unequal-depth false calls across ~ group (fwd/rev) and ~ batch+sex+group, and handles rank-deficient X0 & zero-count leaves."""
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.glmm import fit_null_only_batch
    from fulcrum.calibration import run_exchangeable_da_inference

    for D, M, r_dep in [(8, 4, 64.0), (12, 8, 256.0), (16, 4, 16.0)]:
        depths = np.array([100.0] * (D // 2) + [100.0 * r_dep] * (D // 2))
        props = np.linspace(1.0, 3.0, M); props /= props.sum()
        C = np.outer(depths, props); dc = C.sum(1); lm = C.sum(0) / C.sum()
        G = np.eye(M) * 0.9 + 0.1 / M
        vt, ev, evec, tau = compute_heat_trace_weights(G, lm, float(D), C_leaf=C, donor_counts=dc)
        off = stage1_cauchy_donor_offsets(C, dc, lm, vt)
        X0 = np.ones((D, 1))
        for rf in (False, True):
            grp = np.array([0.0] * (D // 2) + [1.0] * (D // 2)) if not rf else np.array([1.0] * (D // 2) + [0.0] * (D // 2))
            nf = fit_null_only_batch(C, off, X0, 2, kappa=np.ones((D, M)))
            da = run_exchangeable_da_inference(
                nf, C, off, np.ones((D, M)), np.column_stack([X0, grp]), [1],
                np.zeros(D, dtype=int), True, lm, vt, ev, evec, tau,
                n_draws=256, alpha=0.05, seed=0, leaf_degrees=np.sum(G, axis=1), device="cpu",
            )
            assert not np.any(da["leaf_sig"]), f"Depth cloud false call at D={D}, M={M}, r={r_dep}, rev={rf}"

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
    nf = fit_null_only_batch(C, off, X0, 4, kappa=np.ones((D, M)))
    da = run_exchangeable_da_inference(
        nf, C, off, np.ones((D, M)), np.column_stack([X0, grp]), [3],
        (batch.astype(int) * 2 + sex.astype(int)), True, lm, vt, ev, evec, tau,
        n_draws=256, alpha=0.05, seed=0, leaf_degrees=np.sum(G, axis=1), device="cpu",
    )
    assert not np.any(da["leaf_sig"])

    rg = np.random.default_rng(42)
    C_ed = rg.poisson(20.0, (12, 5)).astype(np.float64); C_ed[:, 0] = 0.0
    X0_rd = np.column_stack([np.ones(12), np.ones(12), np.zeros(12)])
    nf_ed = fit_null_only_batch(C_ed, np.zeros(12), X0_rd, 4, kappa=np.ones((12, 5)))
    assert np.all(np.isfinite(nf_ed.mu0)) and np.all(np.isfinite(nf_ed.sigma2_0)) and np.all(np.isfinite(nf_ed.W0))


def test_v011_no_f1_trim_and_unified_per_leaf_rotation_hagai_4x3v3():
    """Verify F1 trim is gone and unified per-leaf q_leaf_min > alpha rotation emits a single UserWarning and calibrates localized 4x(3v3) nulls (including alpha=0.10)."""
    import warnings as _w
    import scipy.sparse as sp

    def _make_4x3v3(seed):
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
        a = ad.AnnData(X=sp.csr_matrix(np.vstack(Xl)))
        a.obsm["X_pca"] = np.vstack(Zl); a.obs["donor"] = np.concatenate(sl)
        a.obs["species"] = pd.Categorical(np.concatenate(spl))
        a.obs["cond"] = pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])
        return a

    a0 = _make_4x3v3(4001)
    with _w.catch_warnings(record=True) as wrec:
        _w.simplefilter("always")
        fl.fit(a0, design="~ cond + species", sample_key="donor", contrast="cond[T.case]", use_rep="X_pca", align="none", test_intrinsic=True, alpha=0.10, seed=0, device="cpu")
    rot_w = [str(w.message) for w in wrec if "donor-localized" in str(w.message)]
    assert len(rot_w) == 1, f"Expected single aggregated per-leaf rotation UserWarning at alpha=0.10, got {rot_w}"
    fp = 0
    for s in range(10):
        rs = fl.fit(_make_4x3v3(4100 + s), design="~ cond + species", sample_key="donor", contrast="cond[T.case]", use_rep="X_pca", align="none", test_intrinsic=True, alpha=0.05, seed=0, device="cpu")
        if rs.state_sig is not None and rs.state_sig.any():
            fp += 1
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
    """Verify CUDA vs CPU 1-DoF permutation parity on a high-leverage design where h_full >= 0.90 binds."""
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch unavailable")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from fulcrum.glmm import fit_null_only_batch
    from fulcrum.gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
    from fulcrum.calibration import run_exchangeable_da_inference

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
    nf = fit_null_only_batch(C, off, X0, X0.shape[1] + 1, kappa=np.ones((D, M)))
    Xp = np.column_stack([X0, grp])
    rc = run_exchangeable_da_inference(nf, C, off, np.ones((D, M)), Xp, [X0.shape[1]], pair_ids, True, lm, vt, ev, evec, tau, n_draws=64, alpha=0.05, seed=0, leaf_degrees=np.sum(G, axis=1), device="cpu")
    rg_out = run_exchangeable_da_inference(nf, C, off, np.ones((D, M)), Xp, [X0.shape[1]], pair_ids, True, lm, vt, ev, evec, tau, n_draws=64, alpha=0.05, seed=0, leaf_degrees=np.sum(G, axis=1), device="cuda")
    assert np.array_equal(rc["leaf_sig"], rg_out["leaf_sig"])
    assert float(np.max(np.abs(rc["leaf_pval"] - rg_out["leaf_pval"]))) <= 1e-12


def test_v011_seq228_repeated_eigenspace_invariance():
    """Verify gauge.py multivariate Cauchy & quantize.py stay O(q)-equivariant under repeated eigenspaces (I_4, 0.4J+0.6I, I_6)."""
    from fulcrum.gauge import _multivariate_cauchy_mode_residual_batch
    from fulcrum.quantize import build_quantized_manifold

    rg = np.random.default_rng(228)
    B, M, q = 3, 12, 4
    for H_base in (np.eye(q), 0.4 * np.ones((q, q)) + 0.6 * np.eye(q)):
        Info_phi = np.broadcast_to(H_base[None, None, :, :], (B, M, q, q)).copy()
        beta_t = rg.normal(0, 1.0, (B, M, q))
        Tf_phi = np.einsum("bmij,bmj->bmi", Info_phi, beta_t)
        f0_n2 = np.einsum("bmi,bmi->bm", beta_t, Tf_phi) + 1.0
        w_n = np.full(M, 1.0 / M)
        c0 = _multivariate_cauchy_mode_residual_batch(Info_phi, Tf_phi, f0_n2, w_n)
        for _ in range(5):
            Q_rot, _ = np.linalg.qr(rg.normal(0, 1, (q, q)))
            c_r = _multivariate_cauchy_mode_residual_batch(
                np.einsum("ip,bmpq,jq->bmij", Q_rot, Info_phi, Q_rot),
                np.einsum("ip,bmp->bmi", Q_rot, Tf_phi),
                f0_n2, w_n,
            )
            assert float(np.max(np.abs(np.einsum("ip,bp->bi", Q_rot.T, c_r) - c0))) < 1e-11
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
    with _w.catch_warnings(record=True) as wrec:
        _w.simplefilter("always")
        rb = fl.fit(ab, design="~ cond", sample_key="sample", block_key="pair", contrast="cond[T.case]", align="none", test_intrinsic=True, seed=0, device="cpu")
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
    a2 = ad.AnnData(X=sp.csr_matrix(np.vstack(Xl)))
    a2.obsm["X_pca"] = np.vstack(Zl); a2.obs["donor"] = np.concatenate(sl)
    a2.obs["species"] = pd.Categorical(np.concatenate(spl))
    a2.obs["cond"] = pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])

    for nd in (None, 128):
        with _w.catch_warnings(record=True) as wrec:
            _w.simplefilter("always")
            r = fl.fit(a2, design="~ cond + species", sample_key="donor", contrast="cond[T.case]", align="none", test_intrinsic=True, n_draws=nd, seed=0, device="cpu")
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
    assert r.n_leaves >= 1 and r.p_min_attainable == 0.0 and r.intrinsic is not None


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
    a4 = ad.AnnData(X=sp.csr_matrix(np.vstack(Xl))); a4.obsm["X_pca"] = np.vstack(Zl)
    a4.obs["donor"] = np.concatenate(sl); a4.obs["cond"] = pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"])
    r = fl.fit(a4, design="~ cond", sample_key="donor", contrast="cond[T.case]", align="none", test_intrinsic=True, n_draws=600, seed=0, device="cpu")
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
        assert r_.calibration_regime == "exact_stratified_permutation"
        assert np.array_equal(r_ab.da_sig, r_.da_sig)
        assert float(np.max(np.abs(r_ab.da_fdr - r_.da_fdr))) < 1e-12
    assert float(np.max(np.abs(r_01.da_lfc - 5.0 * r_05.da_lfc))) < 1e-4

    # Numeric 0/1 nuisance covariate stays on continuous bootstrap (avoids multi-covariate stratum fragmentation)
    m_nb = pd.DataFrame({"c": np.array([0.0] * 6 + [1.0] * 6), "b": np.array([0.0, 1.0] * 6)}, index=idx)
    r_nb = fl.fit_arrays(Z, dla, m_nb, design="~ c + b", contrast="c", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert r_nb.calibration_regime == "latent_wild_mammen_pln_bootstrap"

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
    assert rab.state_sig.mean() > 0.5 and int((rab.intrinsic.gene_fdr <= 0.05).sum()) >= 8
    assert np.array_equal(rab.state_sig, r1e9.state_sig)
    assert np.array_equal(rab.intrinsic.gene_fdr <= 0.05, r1e9.intrinsic.gene_fdr <= 0.05)
    assert float(np.max(np.abs(rab.intrinsic.gene_lfc - 1e-9 * r1e9.intrinsic.gene_lfc))) < 1e-6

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
    assert r_sc.calibration_regime == "exact_stratified_permutation"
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
    r = fl.fit_arrays(Z, dla, meta, design="~ grp", contrast="grp[T.case]", X_expr=X_ex, align="none", test_intrinsic=True, seed=0, device="cpu")
    assert r.intrinsic is not None and r.intrinsic.exposure_norm_applied
    assert np.all(np.isfinite(r.intrinsic.leaf_f_stat))
    assert not r.state_sig.any()


def test_v0120_post_projection_mixed_contrast_block_rotation():
    """Mixed between/within-block contrast under block_key stays calibrated across 20 null seeds with exact post-projection block rotation."""
    fp = 0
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
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta, design="~ x", sample_blocks=meta["blk"], contrast="x", X_expr=np.vstack(Xl), align="none", test_intrinsic=True, seed=0, device="cpu")
        assert r.intrinsic is not None and np.all(np.isfinite(r.intrinsic.leaf_f_stat))
        fp += int(r.state_sig.any())
    assert fp <= 3, f"Expected <= 3/20 false positives under mixed block-rotation null, got {fp}"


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
    Za, _, _ = fl.wfr.normal_bundle_macro_wfr_pullback(Z, qm, eL, vL, tc, device="cpu")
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
    """q >= 2 omnibus designs deduplicate canonical orbits cleanly: exact exhaustion gives mc_se_q == 0 and partial budgets keep mc_se_q > 0."""
    rg = np.random.default_rng(12031)
    D, n_per = 8, 40
    # 2-2-2-2 balanced 4-group design: b_exact = 2520, label_sym_size = 24, b_orbit = 105, b_nontrivial = 104.
    Z = np.vstack([rg.normal(0.0, 1.0, (n_per, 4)) for _ in range(D)]).astype(np.float32)
    dl = np.concatenate([np.full(n_per, f"D{d:02d}") for d in range(D)])
    m = pd.DataFrame({"grp": pd.Categorical(["A", "A", "B", "B", "C", "C", "D", "D"])}, index=[f"D{d:02d}" for d in range(D)])
    Z[:2 * n_per, 0] += 1.6
    r = fl.fit_arrays(Z, dl, m, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert r.p_min_attainable == pytest.approx(1.0 / 105.0)
    # Default budget (B_0=128 > 104 // 2) exhausts all 104 non-trivial canonical orbits exactly.
    assert r.n_draws_used == 104
    assert r.mc_se_q == 0.0
    # Partial budget strictly below exact exhaustion must report strictly positive mc_se_q.
    r_sub = fl.fit_arrays(Z, dl, m, design="~ grp", contrast="grp", align="none", test_intrinsic=False, n_draws=32, seed=0, device="cpu")
    assert r_sub.n_draws_used == 32
    assert r_sub.mc_se_q > 0.0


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
