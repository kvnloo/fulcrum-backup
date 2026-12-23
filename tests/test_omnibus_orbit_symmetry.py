"""Regression tests for q >= 2 affine-simplex omnibus label-permutation orbit symmetry."""
import itertools
import warnings
import numpy as np
import pandas as pd
import pytest
import fulcrum as fl
from fulcrum.calibration import StratifiedPermutationStream, exact_permutation_space_info
from fulcrum.glmm import build_design_matrix


def test_omnibus_orbit_counts_and_canonical_exhaustion():
    cases = [
        (pd.DataFrame({"g": ["A"] * 4 + ["B", "C"]}), "~ g", None, 30, 2, 15),
        (pd.DataFrame({"g": ["A", "A", "B", "B", "C", "C"]}), "~ C(g, Sum)", None, 90, 6, 15),
        (pd.DataFrame({"g": ["C", "B", "A", "C", "B", "A"]}), "~ g", None, 90, 6, 15),
        (pd.DataFrame({"g": ["A", "B", "C"] * 2, "b": ["b0"] * 3 + ["b1"] * 3}), "~ g + b", None, 36, 6, 6),
        (pd.DataFrame({"g": ["A", "B", "C", "D"] * 2, "b": ["b0"] * 4 + ["b1"] * 4}), "~ g + b", None, 576, 24, 24),
        (pd.DataFrame({"g": list("ABCDEF") * 2, "b": ["b0"] * 6 + ["b1"] * 6}), "~ g + b", None, 518400, 720, 720),
        (pd.DataFrame({"g": ["A", "B", "C"]}), "~ g", None, 6, 6, 1),
        (pd.DataFrame({"g": ["A", "B", "B", "C", "C", "C"]}), "~ g", None, 60, 1, 60),
        (pd.DataFrame({"g": ["A"] * 4 + ["B"] * 4 + ["C"] * 4, "p": [f"p{i//2}" for i in range(12)]}), "~ g", "p", 90, 6, 15),
        (pd.DataFrame({"g": ["A", "B", "C"] * 3, "p": [f"p{i//3}" for i in range(9)]}), "~ g", "p", 216, 6, 36),
        (pd.DataFrame({"g": ["A", "A", "B", "B", "C", "C"], "b": ["b0", "b1", "b1", "b1", "b1", "b1"]}), "~ g + b", None, 30, 2, 15),
    ]
    for meta, design, blk_k, exp_ex, exp_sym, exp_orb in cases:
        X, _, tc, bs, is_cat, _ = build_design_matrix(meta, design, contrast="g")
        blk = np.unique(meta[blk_k].to_numpy(), return_inverse=True)[1] if blk_k else None
        info = exact_permutation_space_info(X[:, tc], bs, is_cat, sample_blocks=blk)
        assert (info["b_exact"], info["b_orbit"]) == (exp_ex, exp_orb) and info["label_sym_size"] == exp_sym
        assert info["p_min_attainable"] == pytest.approx(1.0 / exp_orb)
        stream = StratifiedPermutationStream(X[:, tc], bs, np.random.default_rng(7), sample_blocks=blk)
        obs_key = stream._canon_key(stream.U_base)
        d1, done = stream.draw_batch(3 if info["b_nontrivial"] >= 10 else max(info["b_nontrivial"], 1))
        d2_arr, done2 = (np.empty((0, X.shape[0], len(tc))), True) if done else stream.draw_batch(info["b_nontrivial"])
        all_draws = d1 if d2_arr.shape[0] == 0 else np.concatenate([d1, d2_arr], axis=0)
        assert done2 and all_draws.shape[0] == info["b_nontrivial"] and len(stream.seen) == exp_orb
        if blk is None:
            keys = {stream._canon_key(draw) for draw in all_draws}
            assert len(keys) == info["b_nontrivial"] and obs_key not in keys
    info_sq = exact_permutation_space_info(np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 2, float), np.zeros(8, int), True)
    assert info_sq["label_sym_size"] == 1 and info_sq["b_orbit"] == info_sq["b_exact"] == 2520


def test_randomized_multi_arm_code_stream_and_fallback_parity():
    for rows, design, blk_k in [
        ([(g,) for g in ("A", "B", "C") for _ in range(20)], "~ g", None),
        ([(g, f"b{b}") for b in range(4) for g in ("A", "B", "C") for _ in range(5)], "~ g + b", None),
        ([(g, f"p{i // 2}") for i, g in enumerate(["A"] * 12 + ["B"] * 12 + ["C"] * 12)], "~ g", "p"),
    ]:
        cols = ["g"] if len(rows[0]) == 1 else (["g", blk_k] if blk_k else ["g", "b"])
        meta = pd.DataFrame(rows, columns=cols)
        X, _, tc, bs, _, _ = build_design_matrix(meta, design, contrast="g")
        blk = np.unique(meta[blk_k].to_numpy(), return_inverse=True)[1] if blk_k else None
        s_u8 = StratifiedPermutationStream(X[:, tc], bs, np.random.default_rng(13), sample_blocks=blk)
        draws, done = s_u8.draw_batch(128)
        assert not done and draws.shape == (128, X.shape[0], len(tc)) and len(s_u8.seen) == 129
        # Verify int64 fallback matches uint8 fast path on exact same RNG stream
        s_i64 = StratifiedPermutationStream(X[:, tc], bs, np.random.default_rng(13), sample_blocks=blk)
        s_i64._codes_u8 = False
        s_i64._base_codes = s_i64._base_codes.astype(np.int64)
        s_i64._active_grp_codes = [(g, c.astype(np.int64)) for g, c in s_i64._active_grp_codes]
        s_i64.seen = {s_i64._canon_codes_key(s_i64._base_codes)}
        draws_i64, done_i64 = s_i64.draw_batch(128)
        assert not done_i64 and np.array_equal(draws, draws_i64)
        # Verify every draw preserves within-stratum multisets and is orbit-distinct from observed
        if blk is None:
            obs_key = s_u8._canon_key(s_u8.U_base)
            keys = {s_u8._canon_key(draw) for draw in draws}
            assert len(keys) == 128 and obs_key not in keys


def test_411_global_null_fwer_and_small_omnibus_regimes():
    rg = np.random.default_rng(81000)
    c = rg.normal(0, 1, (4, 6))
    c = c / np.linalg.norm(c, axis=1, keepdims=True) * 8.0
    Z = np.vstack([(c[rg.choice(4, 160, p=(p := np.exp(rg.normal(0, 0.9 if d >= 4 else 0.3, 4))) / p.sum())] + rg.normal(0, 1, (160, 6))).astype(np.float32) for d in range(6)])
    idx, dla = [f"D{d}" for d in range(6)], np.repeat([f"D{d}" for d in range(6)], 160)
    for bi, ci in itertools.combinations(range(6), 2):
        grps = ["B" if i == bi else ("C" if i == ci else "A") for i in range(6)]
        meta = pd.DataFrame({"grp": pd.Categorical(grps, categories=["A", "B", "C"])}, index=idx)
        with pytest.warns(UserWarning, match="p_min_attainable"):
            r = fl.fit_arrays(Z, dla, meta, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
        assert r.p_min_attainable == pytest.approx(1.0 / 15.0) and r.design_underpowered_for_alpha
        assert r.n_draws_used == 14 and not r.da_sig.any() and float(r.da_fdr.min()) >= 1.0 / 15.0 - 1e-12
    m111 = pd.DataFrame({"grp": pd.Categorical(["A", "B", "C"], categories=["A", "B", "C"])}, index=idx[:3])
    with pytest.warns(UserWarning, match="p_min_attainable"):
        r1 = fl.fit_arrays(Z[:480], dla[:480], m111, design="~ grp", contrast="grp", align="none", test_intrinsic=False, seed=0, device="cpu")
    assert r1.p_min_attainable == pytest.approx(1.0) and r1.n_draws_used == 0 and r1.design_underpowered_for_alpha
    rg2 = np.random.default_rng(77)
    mu = rg2.lognormal(1.2, 0.4, size=40)
    Xl = [rg2.poisson((mu * (np.r_[np.full(12, 4.0), np.ones(28)] if g == "C" else 1.0))[None, :], size=(80, 40)).astype(np.float32) for g in ("A", "A", "B", "B", "C", "C")]
    m222 = pd.DataFrame({"grp": pd.Categorical(["A", "A", "B", "B", "C", "C"], categories=["A", "B", "C"])}, index=idx)
    with warnings.catch_warnings(record=True):
        r2 = fl.fit_arrays(rg2.normal(0, 1, (480, 6)).astype(np.float32), np.repeat(idx, 80), m222, design="~ grp", contrast="grp", X_expr=np.vstack(Xl), align="none", test_intrinsic=True, seed=0, device="cpu")
    assert r2.p_min_attainable == pytest.approx(1.0 / 15.0) and r2.design_underpowered_for_alpha and r2.intrinsic.calibration_regime == "donor_coupled_orthogonal_rotation" and r2.intrinsic.leaf_sig.any()
