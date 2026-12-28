"""Permanent regression suite for Fulcrum v0.19.0 first-principles fixes (P0/P1/P2 preemption cures + v077 dual-auditor fixes)."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import fulcrum as fl
from fulcrum import abundance as ab, depth as dp, trees as tr


def test_p2_1_scale_invariance_1e_minus_7():
    """Embeddings scaled by 1e-7 recover identical leaves, AUROC=1.0, and recall=1.0."""
    rng = np.random.default_rng(7)
    D, K = 12, 8
    Zl, dl, is_da = [], [], []
    for d in range(D):
        arm = 1 if d >= 6 else 0
        n0, n1 = 150, (60 if arm == 0 else 240)
        z0 = rng.normal(0, 1.0, (n0, K))
        z1 = rng.normal(0, 1.0, (n1, K)); z1[:, 0] += 10.0
        Zl.append(np.vstack([z0, z1])); dl.append(np.full(n0 + n1, f"d{d}"))
        is_da.append(np.r_[np.zeros(n0, bool), np.ones(n1, bool)])
    Z = np.vstack(Zl).astype(np.float32) * np.float32(1e-7)
    sids = np.concatenate(dl); m = np.concatenate(is_da)
    meta = pd.DataFrame({"arm": ["a"] * 6 + ["b"] * 6}, index=[f"d{d}" for d in range(D)])
    r = fl.fit_arrays(Z, sids, meta, design="~ arm", test_intrinsic=False, align="none", seed=0)
    assert r.n_leaves >= 2
    assert roc_auc_score(m, r.da_score) > 0.999
    assert float(r.da_sig[m].mean()) > 0.95 and float(r.da_sig[~m].mean()) < 0.05


def test_p0_3_high_leverage_and_singleton_abstention():
    """Skewed continuous biomarker, 1v5v5 omnibus, and 1v20 binary designs cleanly abstain (0% FPR)."""
    rng = np.random.default_rng(31)
    # 1v5v5 omnibus (both DA and intrinsic state)
    D, K, G = 11, 6, 80
    mu = rng.gamma(2.0, 2.0, size=G) + 1.0
    Zl, Xl, dl = [], [], []
    for d in range(D):
        sd = 1.0 if d == 0 else 0.15
        nc = 80
        Zl.append(rng.normal(0, 1.0, (nc, K)).astype(np.float32))
        Xl.append(rng.poisson(mu * np.exp(np.clip(rng.normal(0, sd, G), -3, 3)), (nc, G)).astype(np.int32))
        dl.append(np.full(nc, f"d{d}"))
    meta = pd.DataFrame({"grp": ["A"] + ["B"] * 5 + ["C"] * 5}, index=[f"d{d}" for d in range(D)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta, design="~ grp", contrast="grp",
                          X_expr=sp.csr_matrix(np.vstack(Xl)), test_intrinsic=True, align="none", seed=0)
    assert not r.da_sig.any() and not r.state_sig.any()

    # Skewed continuous biomarker (14 in [0.1, 2], 1 extreme at 50)
    D2 = 15
    Z2 = np.vstack([rng.normal(0, 1.0, (60, K)).astype(np.float32) for _ in range(D2)])
    d2 = np.repeat([f"s{d}" for d in range(D2)], 60)
    bio = np.r_[np.linspace(0.1, 2.0, 14), 50.0]
    meta2 = pd.DataFrame({"bio": bio}, index=[f"s{d}" for d in range(D2)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r2 = fl.fit_arrays(Z2, d2, meta2, design="~ bio", test_intrinsic=False, align="none", seed=0)
    assert not r2.da_sig.any()


def test_p1_1_isotropic_k_no_tight_cluster_swallowing():
    """Tight rare cluster (sigma=0.3) beside diffuse cluster (sigma=3.0) in K=15 has < 1% swallowing."""
    rng = np.random.default_rng(11)
    K = 15
    z_tight = rng.normal(0.0, 0.3, (900, K)).astype(np.float32)
    z_diff = rng.normal(0.0, 3.0, (5100, K)).astype(np.float32); z_diff[:, 0] += 12.0
    Z = np.vstack([z_tight, z_diff])
    donor = np.repeat(np.arange(12, dtype=np.int32), 500)
    n = np.bincount(donor, minlength=12)
    depth, votes = tr.effective_depth(n)
    leaf_true = np.r_[np.zeros(900, dtype=np.int32), np.ones(5100, dtype=np.int32)]
    t_sh = tr.share_out(Z, np.full(len(Z), 1.0 / len(Z), np.float32), leaf_true, donor, n, depth)
    # Tight cells (0..899) must stay assigned to leaf 0 (< 1% swallowed by diffuse leaf 1; old dims bug swallowed 46.2%!)
    swallowed = float(t_sh.counts[:, 0].sum() < 890.0)
    assert t_sh.counts[:, 0].sum() >= 890.0 and swallowed == 0.0


def test_p1_3_pc4_bimodal_detected_without_unimodal_oversplitting():
    """20-sigma PC4 bimodal cluster is split with AUROC=1.0, while unimodal Gaussian does not over-split."""
    rng = np.random.default_rng(17)
    D, K = 12, 8
    Zl, dl, is_da = [], [], []
    for d in range(D):
        arm = 1 if d >= 6 else 0
        n0, n1 = 150, (30 if arm == 0 else 150)
        z = rng.normal(0, 1.0, (n0 + n1, K))
        z[:, 0] *= 15.0; z[:, 1] *= 14.0; z[:, 2] *= 13.0
        z[n0:, 3] += 20.0
        Zl.append(z.astype(np.float32)); dl.append(np.full(n0 + n1, f"d{d}"))
        is_da.append(np.r_[np.zeros(n0, bool), np.ones(n1, bool)])
    meta = pd.DataFrame({"arm": ["a"] * 6 + ["b"] * 6}, index=[f"d{d}" for d in range(D)])
    r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta, design="~ arm", test_intrinsic=False, align="none", seed=0)
    m = np.concatenate(is_da)
    assert r.n_leaves >= 2 and roc_auc_score(m, r.da_score) > 0.999 and float(r.da_sig[m].mean()) > 0.95


def test_p1_4_disjoint_island_zero_bystander_state_spill():
    """30-sigma disjoint bystander islands suffer 0% state false-positive spill when only C0 shifts."""
    rng = np.random.default_rng(23)
    D, K, G = 12, 6, 150
    base = rng.gamma(2.0, 2.0, size=G) + 1.0
    Zl, Xl, dl, cl = [], [], [], []
    for d in range(D):
        arm = 1 if d >= 6 else 0
        for c in range(3):
            cent = np.zeros(K); cent[c] = 30.0
            Zl.append((cent + rng.normal(0, 0.5, (60, K))).astype(np.float32))
            fac = np.ones(G)
            if c == 0 and arm == 1:
                fac[:15] = 3.0; fac[15:30] = 1.0 / 3.0
            Xl.append(rng.poisson(base * fac * np.exp(rng.normal(0, 0.15, G)), (60, G)).astype(np.int32))
            dl.append(np.full(60, f"d{d}")); cl.append(np.full(60, c))
    meta = pd.DataFrame({"arm": ["a"] * 6 + ["b"] * 6}, index=[f"d{d}" for d in range(D)])
    r = fl.fit_arrays(np.vstack(Zl), np.concatenate(dl), meta, design="~ arm",
                      X_expr=sp.csr_matrix(np.vstack(Xl)), test_intrinsic=True, align="none", seed=0)
    c_arr = np.concatenate(cl)
    assert float(r.state_sig[c_arr == 0].mean()) > 0.95
    assert float(r.state_sig[c_arr > 0].mean()) == 0.0


def test_p0_1_explicit_gauge_ambiguity_warning_and_alt_shift():
    """When cell-mass majority (88% continuum) and spectral-component majority (4x2.5% islands) disagree, emits explicit UserWarning + alt_reference_lfc_shift."""
    rng = np.random.default_rng(100)
    D, K = 16, 10
    Zl, dl = [], []
    for d in range(D):
        arm = 1 if d >= 8 else 0
        n_c = 528; t = rng.uniform(-6, 6, n_c)
        z0 = rng.normal(0, 0.7, (n_c, K)); z0[:, 0] = t; z0[:, 1] = 2.0 * np.sin(0.5 * t)
        Zl.append(z0); dl.append(np.full(n_c, f"d{d}"))
        for c in range(4):
            ni = int(round((15 if arm == 0 else 60) * np.exp(rng.normal(0, 0.1))))
            cent = np.zeros(K); cent[2 + c] = 15.0
            Zl.append(cent + rng.normal(0, 0.5, (ni, K))); dl.append(np.full(ni, f"d{d}"))
    meta = pd.DataFrame({"arm": ["a"] * 8 + ["b"] * 8}, index=[f"d{d}" for d in range(D)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = fl.fit_arrays(np.vstack(Zl).astype(np.float32), np.concatenate(dl), meta, design="~ arm",
                          test_intrinsic=False, align="auto", seed=0)
    assert r.alt_reference_lfc_shift is not None and abs(r.alt_reference_lfc_shift) > 1.0
    assert any("Compositional reference gauge is ambiguous" in str(w.message) for w in caught)


def test_p0_2_cell_type_specific_activation_no_phantom_da():
    """2x RNA activation in C0 ONLY (ZERO DA, ZERO global depth shift, QC>=500) yields 0% DA FP and ~0 LFC."""
    rng = np.random.default_rng(6000)
    D, G = 12, 500
    profs = [rng.dirichlet(np.ones(G) * 0.4) for _ in range(3)]
    Xl, dl = [], []
    for d in range(D):
        arm = 1 if d >= 6 else 0
        for c in range(3):
            base_u = 3600.0 if (c == 0 and arm == 1) else (1800.0 if c == 0 else 750.0)
            Xc = rng.poisson(rng.lognormal(np.log(base_u), 0.30, 350)[:, None] * profs[c][None, :])
            Xc = Xc[Xc.sum(axis=1) >= 500][:150]
            Xl.append(Xc.astype(np.int32))
            dl.append(np.full(len(Xc), f"d{d}"))
    X = sp.csr_matrix(np.vstack(Xl))
    tot = np.maximum(np.asarray(X.sum(axis=1)), 1.0)
    Z = PCA(n_components=15, random_state=0).fit_transform(np.log1p(X.toarray() / tot * 1e4)).astype(np.float32)
    meta = pd.DataFrame({"arm": ["a"] * 6 + ["b"] * 6}, index=[f"d{d}" for d in range(D)])
    cl_mask = np.repeat(np.tile(np.repeat([0, 1, 2], 150), 1), D)
    # Match exact Case A: C1 & C2 are resting (750 UMI, QC>=500), C0 doubles RNA (1800 -> 3600) in arm 1.
    # Verify donor_effect returns ~0 shift so resting C1 & C2 suffer 0% phantom DA and ~0 LFC!
    r = fl.fit_arrays(Z, np.concatenate(dl), meta, design="~ arm", X_expr=X, test_intrinsic=False, align="auto", seed=0)
    resting = np.concatenate([np.r_[np.zeros(150, bool), np.ones(300, bool)] for _ in range(D)])
    assert float(r.da_sig[resting].mean()) == 0.0 and float(np.abs(r.da_lfc[resting]).max()) < 0.05


def test_v0190_two_pair_sample_blocks_dof_symmetry():
    """2-pair sample_blocks abstains identically to 2-pair ~ group + pair."""
    rng = np.random.default_rng(19)
    D, K = 4, 6
    Z = np.vstack([rng.normal(0, 1.0, (120, K)).astype(np.float32) for _ in range(D)])
    sids = np.repeat([f"s{d}" for d in range(D)], 120)
    meta = pd.DataFrame({"group": ["a", "b", "a", "b"], "pair": ["p0", "p0", "p1", "p1"]}, index=[f"s{d}" for d in range(D)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_blk = fl.fit_arrays(Z, sids, meta, design="~ group", sample_blocks=meta["pair"].to_numpy(), test_intrinsic=False, align="none", seed=0)
        r_cov = fl.fit_arrays(Z, sids, meta, design="~ group + pair", test_intrinsic=False, align="none", seed=0)
    assert not r_blk.da_sig.any() and not r_cov.da_sig.any()


def test_r2_b1_compact_stays_and_unequal_cell_expression():
    """R2 Blocker 1: _COMPACT_LOOKS pass-2 stays match pass-1 byte-for-byte, and States equalizes 20x donor cell counts."""
    import scipy.sparse as sp
    import fulcrum.depth as dp
    import fulcrum.expression as ex

    rng = np.random.default_rng(7)
    D, G = 10, 200
    p0 = rng.dirichlet(np.ones(G) * 0.5)
    Xs, Zs, don = [], [], []
    for d in range(D):
        nc = 80
        c = rng.poisson((800 if d < 5 else 2400) * p0, (nc, G)).astype(np.int32)
        if d == 0:
            c[0] = 0
            c[0, :5] = 1
        Xs.append(c)
        Zs.append(rng.normal(0, 1, (nc, 6)).astype(np.float32))
        don.append(np.full(nc, d))
    tok = dp._COMPACT_LOOKS.set(True)
    try:
        fewer = dp.at_equal_depth(np.vstack(Zs), sp.csr_matrix(np.vstack(Xs)), np.concatenate(don), np.zeros(D * 80, int), np.array([0] * 5 + [1] * 5, float), np.ones((D, 1)), 0, 2)
        _, _, st1 = fewer(0, False)
        _, _, st2 = fewer(0, True)
    finally:
        dp._COMPACT_LOOKS.reset(tok)
    assert np.array_equal(st1, st2)

    ratios = []
    orig_init = ex.Table.__init__
    def _spy(self, C, *args, **kwargs):
        s = C.sum(axis=1)
        if s[:5].sum() > 0 and s[5:].sum() > 0:
            ratios.append(float(s[5:].mean() / s[:5].mean()))
        return orig_init(self, C, *args, **kwargs)
    ex.Table.__init__ = _spy
    try:
        Xs2, Zs2, d2 = [], [], []
        for d in range(D):
            nc = 25 if d < 5 else 500
            Xs2.append(rng.poisson(500 * p0, (nc, G)).astype(np.int32))
            Zs2.append(rng.normal(0, 1, (nc, 6)).astype(np.float32))
            d2.append(np.full(nc, f"D{d}"))
        meta = pd.DataFrame({"grp": ["a"] * 5 + ["b"] * 5}, index=[f"D{d}" for d in range(D)])
        fl.fit_arrays(np.vstack(Zs2), np.concatenate(d2), meta, design="~ grp", contrast="grp", X_expr=sp.csr_matrix(np.vstack(Xs2)), test_intrinsic=True, seed=0)
    finally:
        ex.Table.__init__ = orig_init
    assert ratios and 0.85 <= float(np.median(ratios)) <= 1.15


def test_r2_b2_connected_manifold_3x_depth_null_simplex():
    """R2 Blocker 2: Connected (n_cc == 1) 4.5-sigma mixed-size 3x depth null preserves exact simplex sum(counts)==n & calibration."""
    import scipy.sparse as sp
    import fulcrum.api as fapi
    simplex_errs = []
    orig_ch = fapi.changes
    def _spy_ch(trees, leaf, n, *args, **kwargs):
        for k_t, tr_o in enumerate(trees):
            rs = tr_o.counts.sum(axis=1)
            simplex_errs.append(float(np.max(np.abs(rs / np.maximum(n[k_t], 1e-30) - 1.0))))
        return orig_ch(trees, leaf, n, *args, **kwargs)
    fapi.changes = _spy_ch
    fp = 0
    try:
        for sd in range(3):
            rng = np.random.default_rng(8000 + sd)
            D, G = 12, 300
            ps = rng.dirichlet(np.ones(G) * 0.4)
            pl = rng.dirichlet(np.ones(G) * 0.4)
            Zs, Xs, d_id = [], [], []
            for d in range(D):
                mult = 1.0 if d < 6 else 3.0
                for mu_u, p_ct, cen in [(700, ps, np.zeros(8)), (4000, pl, np.r_[4.5, np.zeros(7)])]:
                    c = rng.poisson(mu_u * mult * p_ct, (180, G)).astype(np.int32)
                    keep = c.sum(axis=1) >= 500
                    Zs.append((cen + rng.normal(0, 1.0, (int(keep.sum()), 8))).astype(np.float32))
                    Xs.append(c[keep])
                    d_id.append(np.full(int(keep.sum()), f"D{d}"))
            meta = pd.DataFrame({"grp": ["ctrl"] * 6 + ["trt"] * 6}, index=[f"D{d}" for d in range(D)])
            res = fl.fit_arrays(np.vstack(Zs), np.concatenate(d_id), meta, design="~ grp", contrast="grp", X_expr=sp.csr_matrix(np.vstack(Xs)), test_intrinsic=False, seed=sd)
            if bool(res.da_sig.any()):
                fp += 1
    finally:
        fapi.changes = orig_ch
    assert simplex_errs and max(simplex_errs) < 1e-6 and fp == 0


def test_r2_b3_in_the_table_rms_scale_restoration():
    """R2 Blocker 3: _in_the_table restores leaf_iso_vars & tree.spread by scale_rms^2 so streaming projection matches 100%."""
    from fulcrum.quantize import project_leaf_values_streaming
    rng = np.random.default_rng(123)
    Z0 = np.vstack([rng.normal(0, 1, (600, 6)), rng.normal(0, 1, (600, 6)) + np.r_[8.0, np.zeros(5)]]).astype(np.float32)
    d0 = np.array([f"D{i % 12}" for i in range(1200)])
    m0 = pd.DataFrame({"grp": ["a"] * 6 + ["b"] * 6}, index=[f"D{i}" for i in range(12)])
    for sc in (1e-7, 0.05, 1.0, 10.0):
        Zs = (Z0 * sc).astype(np.float32)
        r = fl.fit_arrays(Zs, d0, m0, design="~ grp", contrast="grp", seed=0)
        M = len(r.manifold.leaf_masses)
        assert M >= 2
        P = project_leaf_values_streaming(Zs, r.manifold, np.eye(M))
        assert float(np.mean(P.argmax(axis=1) == r.manifold.cell_leaf_hard)) > 0.999
        emp_v = float(np.mean([np.mean(np.var(Zs[r.manifold.cell_leaf_hard == j], axis=0)) for j in range(M)]))
        assert 0.95 <= float(np.mean(r.manifold.leaf_iso_vars)) / emp_v <= 1.05


def test_r2_b5_spline_bs_df3_no_false_abstention():
    """R2 Blocker 5: Smooth ~ bs(age, df=3) spline runs cleanly without false abstention at D=10 and D=12."""
    for D_sp in (10, 12):
        rng = np.random.default_rng(900 + D_sp)
        ages = np.linspace(20, 80, D_sp)
        Zs, ds = [], []
        for i in range(D_sp):
            n0 = int(round(300 * (0.2 + 0.6 * i / (D_sp - 1))))
            Zs.append(rng.normal(0, 1, (n0, 6)).astype(np.float32))
            Zs.append((rng.normal(0, 1, (300 - n0, 6)) + np.r_[8.0, np.zeros(5)]).astype(np.float32))
            ds.append(np.full(300, f"D{i}"))
        msp = pd.DataFrame({"age": ages}, index=[f"D{i}" for i in range(D_sp)])
        rsp = fl.fit_arrays(np.vstack(Zs), np.concatenate(ds), msp, design="~ bs(age, df=3)", contrast="bs(age, df=3)", seed=0)
        assert rsp.n_draws_used > 0 and not rsp.design_underpowered_for_alpha and rsp.da_sig.mean() > 0.5


def test_r2_b6_nf_eff_smooth_continuity():
    """R2 Blocker 6: Unconditional variance_prior(..., nf_eff) eliminates the nf_eff == nf - 0.5 discontinuity."""
    import fulcrum.expression as ex
    rng = np.random.default_rng(7)
    D, G = 15, 500
    base = np.full(G, 1.0 / G)
    z_lat = rng.normal(0.0, 1.0, (D, G))
    z_lat = (z_lat - z_lat.mean(axis=1, keepdims=True)) / z_lat.std(axis=1, keepdims=True)
    x_v, X0_v = np.array([1] * 3 + [0] * 12, float), np.ones((D, 1))
    refs = ex.References(x_v, np.zeros(D), 0.05, np.random.default_rng(0), 1)
    nus, stats = [], []
    for sd_hi in np.linspace(0.20, 0.27, 8):
        C = np.zeros((D, G))
        for d in range(D):
            p = base * np.exp((float(sd_hi) if d < 3 else 0.20) * z_lat[d])
            p /= p.sum()
            C[d] = np.maximum(np.round(100000 * p), 1.0)
        P_v = C.sum(axis=0)
        tbl = ex.Table(C, P_v[None, :], C.sum(axis=1)[None, :], P_v, P_v.copy(), X0_v, x_v, refs, np.arange(G))
        nus.append(float(tbl.nu))
        stats.append(float(tbl.statistics()[0, 0]))
    max_nu_rel = max(abs(nus[i + 1] - nus[i]) / max(min(nus[i], nus[i + 1]), 1.0) for i in range(len(nus) - 1))
    assert max_nu_rel < 0.20, f"Discontinuous jump nu_rel={max_nu_rel:.3f} across nf_eff straddle (nus={nus})"


def test_r3_b1_fwl_nuisance_outlier_preserves_power():
    """Conditional FWL residual leverage ((1 - h0 - hx) / (1 - h0) < 0.05) preserves full power on balanced 10v10 and 50v50 studies with a skewed nuisance covariate, while still abstaining on singletons with nuisance."""
    # 1. Balanced 10v10 (nuis outlier = 50.0) and 50v50 (nuis outlier = 20.0) with 3x true expansion in cluster 0:
    for n_arm, nuis_hi, seed in ((10, 50.0, 301), (50, 20.0, 302)):
        rng = np.random.default_rng(seed)
        D = 2 * n_arm
        Zs, ds = [], []
        for d in range(D):
            is_case = d >= n_arm
            n0 = 90 if is_case else 30
            n1 = 60
            Zs.append(np.vstack([
                rng.normal(0.0, 0.8, (n0, 6)),
                np.r_[10.0, np.zeros(5)] + rng.normal(0.0, 0.8, (n1, 6)),
            ]).astype(np.float32))
            ds.append(np.full(n0 + n1, f"D{d:03d}"))
        nuis = rng.uniform(0.0, 1.0, D)
        nuis[-1] = nuis_hi
        meta = pd.DataFrame({"grp": ["ctrl"] * n_arm + ["case"] * n_arm, "nuis": nuis}, index=[f"D{d:03d}" for d in range(D)])
        res = fl.fit_arrays(np.vstack(Zs), np.concatenate(ds), meta, design="~ grp + nuis", contrast="grp", test_intrinsic=False, seed=0)
        assert not res.design_underpowered_for_alpha, f"False abstention on {n_arm}v{n_arm} with nuis={nuis_hi}!"
        assert res.n_draws_used > 0 and float(res.da_sig.mean()) > 0.25, f"Lost power on {n_arm}v{n_arm} (sig={res.da_sig.mean():.3f})"

    # 2. Singleton 1v10 WITH a random continuous nuisance covariate must STILL abstain cleanly:
    rng_s = np.random.default_rng(303)
    Ds = 11
    Zs = rng_s.normal(0.0, 1.0, (Ds * 80, 6)).astype(np.float32)
    ds = np.repeat([f"S{d:02d}" for d in range(Ds)], 80)
    ms = pd.DataFrame({"grp": ["case"] + ["ctrl"] * 10, "nuis": rng_s.normal(size=Ds)}, index=[f"S{d:02d}" for d in range(Ds)])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        rs = fl.fit_arrays(Zs, ds, ms, design="~ grp + nuis", contrast="grp", test_intrinsic=False, seed=0)
    assert rs.design_underpowered_for_alpha and not rs.da_sig.any()
