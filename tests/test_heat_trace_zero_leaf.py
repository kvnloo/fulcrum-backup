"""Regression tests for zero-support leaves in compute_heat_trace_weights."""
from __future__ import annotations

import warnings
import numpy as np

from fulcrum.gauge import compute_heat_trace_weights


def test_heat_trace_weights_zero_and_tiny_leaf_no_warning():
    """Zero or sub-threshold leaf support must not emit RuntimeWarning during division."""
    gram = np.diag([12.0, 8.0, 0.0, 1e-32])
    # Leaf 3 has positive mass so v_tilde[3] == 0.0 depends on donor_rep_w masking s2 <= 1e-30,
    # while leaf 2 tests the s2 == 0.0 (0/0) eager-division RuntimeWarning.
    masses = np.array([0.5, 0.4, 0.0, 0.1], dtype=np.float64)
    C_leaf = np.array([
        [6.0, 4.0, 0.0, 1e-15],
        [6.0, 4.0, 0.0, 1e-15],
    ], dtype=np.float64)
    donor_counts = np.array([10, 10], dtype=np.int64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        v_tilde, eigvals_L, eigvecs, tau_comp = compute_heat_trace_weights(
            gram, masses, n_eff_donor=10.0, C_leaf=C_leaf, donor_counts=donor_counts
        )

    assert np.all(np.isfinite(v_tilde))
    assert np.all(np.isfinite(eigvals_L))
    assert np.all(np.isfinite(eigvecs))
    assert np.isfinite(tau_comp)
    assert v_tilde[2] == 0.0
    assert v_tilde[3] == 0.0
    assert np.isclose(float(np.sum(v_tilde)), 1.0, atol=1e-12)


def test_heat_trace_weights_all_zero_leaves_uniform_fallback_no_warning():
    """When every leaf has zero donor support, fall back cleanly to uniform weights without warnings."""
    gram = np.zeros((3, 3), dtype=np.float64)
    masses = np.zeros(3, dtype=np.float64)
    C_leaf = np.zeros((4, 3), dtype=np.float64)
    donor_counts = np.array([20, 20, 20, 20], dtype=np.int64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        v_tilde, _, _, _ = compute_heat_trace_weights(
            gram, masses, n_eff_donor=20.0, C_leaf=C_leaf, donor_counts=donor_counts
        )

    assert np.allclose(v_tilde, np.full(3, 1.0 / 3.0), atol=0.0)


def test_heat_trace_weights_normal_leaves_bit_exact():
    """Positive-support leaves match the unguarded Kish expression bit-for-bit."""
    rng = np.random.default_rng(7)
    D, M = 6, 8
    C_leaf = rng.uniform(5.0, 120.0, size=(D, M))
    donor_counts = np.ceil(C_leaf.sum(axis=1)).astype(np.int64)
    A = rng.normal(0.0, 1.0, size=(M, M))
    gram = A @ A.T + np.eye(M)
    masses = C_leaf.sum(axis=0)
    masses /= masses.sum()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        v_new, eigvals_L, eigvecs, tau_comp = compute_heat_trace_weights(
            gram, masses, n_eff_donor=float(donor_counts.mean()), C_leaf=C_leaf, donor_counts=donor_counts
        )

    # Recompute exact reference expression from pre-fix formula.
    P_dm = C_leaf / donor_counts.astype(np.float64)[:, None]
    s1 = np.sum(P_dm, axis=0)
    s2 = np.sum(P_dm * P_dm, axis=0)
    donor_rep_ref = (s1 * s1) / (float(D) * s2)
    diag_ht = (eigvecs * eigvecs) @ np.exp(-2.0 * tau_comp * eigvals_L)
    pois_w = 1.0 - np.exp(-float(donor_counts.mean()) * masses)
    v_ref = diag_ht * pois_w * donor_rep_ref
    v_ref /= float(np.sum(v_ref))

    assert np.array_equal(v_new, v_ref)
    v_w1, _, _, _ = compute_heat_trace_weights(gram, masses, n_eff_donor=float(donor_counts.mean()), C_leaf=C_leaf, donor_counts=donor_counts, walkers=1)
    v_ref1 = ((eigvecs * eigvecs) @ np.exp(-tau_comp * eigvals_L)) * pois_w * donor_rep_ref
    assert np.array_equal(v_w1, v_ref1 / float(np.sum(v_ref1)))
