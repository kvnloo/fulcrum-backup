"""Streamed Sparse Sufficient-Statistic Intrinsic Transcriptional State-Shift & Gene Attribution."""
from __future__ import annotations
from dataclasses import dataclass
import math
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t, f as f_dist
from .quantize import QuantizedManifold, project_leaf_values_streaming
from .glmm import smyth_eb_shrink
from .calibration import (
    _encode_target_rows,
    exact_permutation_space_info,
    StratifiedPermutationStream,
    SequentialCalibrationTracker,
    _initial_batch_size,
    weighted_bh_qvals,
)


def _block_contrast_leverage_ortho(
    G_loc: np.ndarray,
    Q0: np.ndarray,
    U_mat: np.ndarray,
    j_col: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Contrast-space Rayleigh-quotient block leverage for orthonormal residualized basis U_mat.

    For direction U_mat[:, j_col], let w_g = G_loc[g] * U_mat[:, j_col]. Under H_full = Q0 Q0^T + U U^T:
      h_g = (||Q0^T w_g||^2 + ||U_mat^T w_g||^2) / ||w_g||^2 in [0, 1].
    Returns (active_mask, W_active, h_active) restricted to blocks with ||w_g||^2 > 1e-12.
    """
    W_g = G_loc * U_mat[:, j_col][None, :]
    w_n2 = np.sum(W_g * W_g, axis=1)
    act = w_n2 > 1e-12
    if not np.any(act):
        return act, W_g[:0], np.empty(0, dtype=np.float64)
    W_a = W_g[act]
    Q0W = W_a @ Q0
    UW = W_a @ U_mat
    h_a = np.clip((np.sum(Q0W * Q0W, axis=1) + np.sum(UW * UW, axis=1)) / w_n2[act], 0.0, 1.0)
    return act, W_a, h_a


def _satterthwaite_df_unblocked(
    Q0: np.ndarray,
    h0_d: np.ndarray,
    U_b: np.ndarray,
    d_b: np.ndarray,
    om_n: np.ndarray,
    df_m: float,
) -> np.ndarray:
    """
    Exact Bell-McCaffrey / Satterthwaite df = tr(A)^2 / tr(A^2) for A = M D M Omega,
    where M = I - Q0 Q0^T - U U^T, D = diag(d), Omega = diag(om_n) is strictly contrast-blind.
    Reduces identically to homoscedastic Bell-McCaffrey (2002) when om_n = 1 and to Welch's
    Satterthwaite df under two-sample heteroscedasticity, evaluated in O(B * n * (r0 + q)^2).
    """
    B_n, n_p, n_q = U_b.shape
    r0 = Q0.shape[1]
    r = r0 + n_q
    out = np.empty(B_n, dtype=np.float64)
    b_step = max(1, int(4_000_000 // max(n_p * max(r * r, n_p), 1)))
    for b0 in range(0, B_n, b_step):
        b1 = min(b0 + b_step, B_n)
        nb = b1 - b0
        u_s = U_b[b0:b1]
        d_s = d_b[b0:b1]
        Q_s = np.empty((nb, n_p, r), dtype=np.float64)
        if r0 > 0:
            Q_s[:, :, :r0] = Q0[None, :, :]
        Q_s[:, :, r0:] = u_s
        h_s = h0_d[None, :] + np.sum(u_s * u_s, axis=2)
        dw = d_s * om_n[None, :]
        Qt = np.swapaxes(Q_s, 1, 2)
        Ed = np.matmul(Qt, d_s[:, :, None] * Q_s)
        Ew = np.matmul(Qt, om_n[None, :, None] * Q_s)
        F_m = np.matmul(Qt, dw[:, :, None] * Q_s)
        Ed2w = np.matmul(Qt, (d_s * dw)[:, :, None] * Q_s)
        Edw2 = np.matmul(Qt, (om_n[None, :] * dw)[:, :, None] * Q_s)
        EdEw = np.matmul(Ed, Ew)
        t1 = np.sum(dw * (1.0 - 2.0 * h_s), axis=1) + np.sum(Ed * Ew, axis=(1, 2))
        t2 = (
            np.sum(dw * dw * (1.0 - 4.0 * h_s), axis=1)
            + 2.0 * (
                np.sum(Ed2w * Ew, axis=(1, 2))
                + np.sum(Ed * Edw2, axis=(1, 2))
                + np.sum(F_m * F_m, axis=(1, 2))
            )
            - 4.0 * np.sum(F_m * EdEw, axis=(1, 2))
            + np.sum(EdEw * np.swapaxes(EdEw, 1, 2), axis=(1, 2))
        )
        out[b0:b1] = np.clip((t1 * t1) / np.maximum(t2, 1e-30), 1.0, df_m)
    return out


def _satterthwaite_df_blocked(
    G_loc: np.ndarray,
    Q_full: np.ndarray,
    ell_v: np.ndarray,
    om_n: np.ndarray,
    df_m: float,
) -> float:
    """
    Exact Bell-McCaffrey / Pustejovsky-Tipton Satterthwaite df = tr(K)^2 / tr(K^2)
    for cluster-robust 1-DoF CR2 Gram matrix K = (M L)^T diag(om_n) (M L), where
    M = I - Q_full Q_full^T and block column b of L equals G_loc[b] * ell_v.
    Evaluated in O(n_p * r + n_bl * r^2) without forming n_bl x n_bl matrices.
    """
    sw = G_loc @ (om_n * ell_v * ell_v)
    A = G_loc @ (Q_full * (om_n * ell_v)[:, None])
    B = G_loc @ (Q_full * ell_v[:, None])
    C = (Q_full * om_n[:, None]).T @ Q_full
    BC = B @ C
    ab = np.sum(A * B, axis=1)
    bcb = np.sum(BC * B, axis=1)
    tr1 = float(np.sum(sw) - 2.0 * np.sum(ab) + np.sum(bcb))
    if tr1 <= 0.0:
        return 1.0
    BtA = B.T @ A
    AtA = A.T @ A
    BtB = B.T @ B
    BtBC = BtB @ C
    tr2 = float(
        np.sum(sw * (sw - 4.0 * ab + 2.0 * bcb))
        + 2.0 * np.sum(BtA * BtA.T)
        + 2.0 * np.sum(AtA * BtB)
        - 4.0 * np.sum(BtA * BtBC.T)
        + np.sum(BtBC * BtBC.T)
    )
    return float(np.clip((tr1 * tr1) / max(tr2, 1e-30), 1.0, df_m))


def _contrast_blind_donor_variance(
    R_tilde: np.ndarray,
    h0_d: np.ndarray,
    ss_tot_g: np.ndarray,
    df0: float,
    act_idx: np.ndarray,
    h_tol: float = 1e-4,
) -> np.ndarray:
    """
    Strictly contrast-blind, scale-invariant per-sample working variance profile:
      omega_d = mean_{g in act_idx} [ R_tilde_{d,g}^2 / ((1 - h0_d) * ss_tot_g / df0) ].
    Each gene's summand is bounded in [0, df0] by orthogonal-projection Cauchy-Schwarz,
    so a single outlier gene cannot dominate omega_d.
    """
    inv_v = float(df0) / np.maximum(ss_tot_g[act_idx], 1e-30)
    R_act = R_tilde[:, act_idx]
    mean_sq = ((R_act * R_act) @ inv_v) / float(len(act_idx))
    one_m_h0 = 1.0 - h0_d
    return np.where(one_m_h0 > h_tol, mean_sq / np.maximum(one_m_h0, h_tol), 0.0)


def _hc2_gene_test(
    R_tilde: np.ndarray,
    Q0: np.ndarray,
    h0_d: np.ndarray,
    u_xp: np.ndarray,
    nrm_x: float,
    df_m: float,
    G_loc: np.ndarray | None = None,
    b_loc: np.ndarray | None = None,
    h_tol: float = 1e-4,
    eb_min_genes: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    1-DoF HC2/CR2 per-gene test with exact Bell-McCaffrey / Pustejovsky-Tipton
    Satterthwaite degrees of freedom (accounting for contrast-blind donor-level
    heteroscedasticity) and one-sided Smyth EB variance moderation floored at
    the raw HC2/CR2 variance (preventing tiny-denominator inflation without ever
    shrinking heavy-tailed or single-donor outlier variances downward).

    Returns (p_g, t_g, beta_g, active_g, estimable).
    """
    n_p, n_g = R_tilde.shape
    p_g = np.ones(n_g, dtype=np.float64)
    t_g = np.zeros(n_g, dtype=np.float64)
    beta_g = np.zeros(n_g, dtype=np.float64)
    active_g = np.zeros(n_g, dtype=bool)
    if n_g == 0 or df_m < 1.0:
        return p_g, t_g, beta_g, active_g, False

    r0 = Q0.shape[1]
    if G_loc is not None and b_loc is not None:
        act_j, W_act, h_g_act = _block_contrast_leverage_ortho(G_loc, Q0, u_xp[:, None], j_col=0)
        if len(h_g_act) < 3 or float(np.max(h_g_act)) >= 1.0 - h_tol:
            return p_g, t_g, beta_g, active_g, False
        inv_1mh = 1.0 / (1.0 - h_g_act)
        inv_sq = np.zeros(G_loc.shape[0], dtype=np.float64)
        inv_sq[act_j] = np.sqrt(inv_1mh)
        ell_v = u_xp * inv_sq[b_loc]
        Q_full = np.hstack([Q0, u_xp[:, None]]) if r0 > 0 else u_xp[:, None]
        act_units = np.isin(b_loc, act_j)
        d_w = None
    else:
        u2 = u_xp * u_xp
        act_u = u2 > 1e-12
        h_full = h0_d + u2
        if (not np.any(act_u)) or float(np.max(h_full[act_u])) >= 1.0 - h_tol:
            return p_g, t_g, beta_g, active_g, False
        d_w = np.where(act_u, u2 / np.maximum(1.0 - h_full, h_tol), 0.0)
        act_units = act_u
        inv_1mh = None
        W_act = None
        ell_v = None
        Q_full = None

    ss_tot_g = np.sum(R_tilde * R_tilde, axis=0)
    active_g = ss_tot_g > 1e-12
    proj_g = u_xp @ R_tilde
    beta_g = proj_g / max(nrm_x, 1e-12)
    if not np.any(active_g):
        return p_g, t_g, beta_g, active_g, True

    e_mat = R_tilde - np.outer(u_xp, proj_g)
    if G_loc is not None and b_loc is not None:
        We = W_act @ e_mat
        s2_hc2 = inv_1mh @ (We * We)
    else:
        s2_hc2 = d_w @ (e_mat * e_mat)

    valid_var = active_g & (s2_hc2 > 1e-12 * np.maximum(ss_tot_g, 1e-12))
    act_idx = np.flatnonzero(valid_var)
    if len(act_idx) == 0:
        return p_g, t_g, beta_g, active_g, True

    om_ones = np.ones(n_p, dtype=np.float64)
    if G_loc is not None and b_loc is not None:
        df_hom = _satterthwaite_df_blocked(G_loc, Q_full, ell_v, om_ones, df_m)
    else:
        df_hom = float(_satterthwaite_df_unblocked(Q0, h0_d, u_xp[None, :, None], d_w[None, :], om_ones, df_m)[0])

    df_bm = df_hom
    df0 = float(n_p - r0)
    if len(act_idx) >= eb_min_genes and df0 >= 1.0 and np.any(act_units):
        om_n = _contrast_blind_donor_variance(R_tilde, h0_d, ss_tot_g, df0, act_idx, h_tol=h_tol)
        om_m = float(np.mean(om_n[act_units]))
        if np.isfinite(om_m) and om_m > 0.0:
            om_scaled = om_n / om_m
            if G_loc is not None and b_loc is not None:
                df_het = _satterthwaite_df_blocked(G_loc, Q_full, ell_v, om_scaled, df_m)
            else:
                df_het = float(
                    _satterthwaite_df_unblocked(Q0, h0_d, u_xp[None, :, None], d_w[None, :], om_scaled, df_m)[0]
                )
            df_bm = min(df_hom, df_het)

    s2_act = s2_hc2[act_idx]
    if df_bm >= 1.0 and len(act_idx) >= eb_min_genes:
        s2_post, _, _, _ = smyth_eb_shrink(s2_act, np.full(len(act_idx), df_bm, dtype=np.float64))
        s2_mod = np.maximum(s2_post, s2_act)
    else:
        s2_mod = s2_act

    t_raw = proj_g[act_idx] / np.sqrt(np.maximum(s2_mod, 1e-30))
    # Cross-gene median-pooled conservative Peter Hall (1992, Ann. Stat. 20:675-694) monotone skewness adjustment:
    # Exact signed HC2/CR2 unit influence z_ug -> k3 = sum(z_ug^3), gamma = k3 / s2_mod^(3/2);
    # reduces identically to t_raw on symmetric data (gamma = 0) and eliminates one-sided skewed-tail false genes.
    if G_loc is not None and b_loc is not None:
        z_ug = np.sqrt(inv_1mh)[:, None] * We[:, act_idx]
    else:
        z_ug = np.where(act_u, u_xp / np.sqrt(np.maximum(1.0 - h_full, h_tol)), 0.0)[:, None] * e_mat[:, act_idx]
    k3_g = np.sum(z_ug * z_ug * z_ug, axis=0)
    gam_raw = k3_g / np.maximum(s2_mod, 1e-30) ** 1.5
    gam_g = np.full_like(gam_raw, float(np.median(gam_raw))) if len(act_idx) >= eb_min_genes else gam_raw
    t_hall = t_raw + (gam_g / 6.0) * (1.0 + 2.0 * t_raw * t_raw) + ((gam_g * gam_g) / 27.0) * (t_raw * t_raw * t_raw)
    t_eff = np.where(t_raw * t_hall > 0.0, np.minimum(np.abs(t_raw), np.abs(t_hall)), 0.0)
    t_g[act_idx] = t_raw
    p_g[act_idx] = np.clip(2.0 * student_t.sf(t_eff, df=df_bm), 1e-300, 1.0)
    return p_g, t_g, beta_g, active_g, True



@dataclass
class IntrinsicShiftResult:
    """Result of intrinsic transcriptional state-shift testing conditioned on the manifold."""
    leaf_f_stat: np.ndarray        # (M,) observed full-spectrum HC2-studentized leaf statistic
    leaf_pval: np.ndarray          # (M,) pooled empirical p-value
    leaf_fdr: np.ndarray           # (M,) BH FDR per leaf
    leaf_sig: np.ndarray           # (M,) bool significant leaves
    leaf_shift_mag: np.ndarray     # (M,) RMS residualized expression shift magnitude
    cell_score: np.ndarray         # (N,) smooth -log10(p) cell score
    cell_fdr: np.ndarray           # (N,) exact MAP-leaf BH q-value
    cell_sig: np.ndarray           # (N,) bool significant cells
    cell_shift_mag: np.ndarray     # (N,) smooth expression shift magnitude
    gene_tstat: np.ndarray         # (G,) peak signed moderated LOO+HC3 t-statistic across active leaves
    gene_lfc: np.ndarray           # (G,) contrast expression shift at peak leaf
    gene_pval: np.ndarray          # (G,) Simes combined p-value across active leaves and pooled donor-level meta-test
    gene_fdr: np.ndarray           # (G,) BH FDR across genes
    q_star: float                  # significance threshold alpha
    calibration_regime: str        # exact_stratified_permutation, hybrid_permutation_rotation, or donor_coupled_orthogonal_rotation
    exposure_norm_applied: bool = False  # True when median-of-ratios donor exposure normalization ran
    p_min_attainable: float = 0.0  # Exact combinatorial minimum attainable permutation p-value
    design_underpowered_for_alpha: bool = False  # True when p_min_attainable > alpha
    n_draws_used: int = 0          # Exact number of null draws evaluated
    mc_se: float = 0.0             # Achieved worst-case Monte Carlo SE on leaf BH q-values (0.0 on exact enum)
    n_draws_capped: bool = False   # True if sequential self-stopping reached max_draws ceiling
    expression_source: str = "X"   # Matrix source used ("X", "layers[counts]", "raw", etc.)


def _binned_gaussian_mode(x: np.ndarray, bw: float) -> float:
    """
    Exact continuous Gaussian kernel mode of 1D vector x at bandwidth bw > 0:
      1. O(n) fine-binned histogram convolution to locate the global density peak
         (avoids suboptimal local modes even under >50% heterogeneous one-sided shifts).
      2. Continuous mean-shift refinement from the global argmax bin to stationary precision.
    Strictly translation-equivariant, permutation-invariant, and O(n).
    """
    n = len(x)
    if n == 0:
        return 0.0
    if n == 1:
        return float(x[0])
    h = max(float(bw), 1e-6)
    xmin, xmax = float(np.min(x)), float(np.max(x))
    if xmax - xmin <= 1e-10:
        return float(np.mean(x))
    lo = float(np.percentile(x, 1.0)) if n >= 20 else xmin
    hi = float(np.percentile(x, 99.0)) if n >= 20 else xmax
    if hi - lo <= 1e-10:
        lo, hi = xmin, xmax
    step = max(h * 0.25, (hi - lo) / 512.0)
    n_bins = max(int(math.ceil((hi - lo) / step)) + 1, 3)
    in_rng = (x >= lo) & (x <= hi)
    xr = x[in_rng] if np.any(in_rng) else x
    idx = np.clip(((xr - lo) / step).astype(np.int64), 0, n_bins - 1)
    hist = np.bincount(idx, minlength=n_bins).astype(np.float64)
    sig_b = h / step
    rad = min(max(int(math.ceil(4.0 * sig_b)), 1), n_bins)
    k_grid = np.arange(-rad, rad + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (k_grid / max(sig_b, 1e-6)) ** 2)
    dens = np.convolve(hist, kern, mode="same")
    c = lo + (float(np.argmax(dens)) + 0.5) * step
    inv_h2 = 1.0 / (h * h)
    for _ in range(10):
        d = x - c
        w = np.exp(-0.5 * np.minimum(d * d * inv_h2, 700.0))
        sw = float(np.sum(w))
        if sw <= 1e-30:
            break
        c_new = float(np.dot(w, x) / sw)
        if abs(c_new - c) < 1e-7 * max(h, 1.0):
            c = c_new
            break
        c = c_new
    return c


def _fit_nnls_2param(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """
    Exact closed-form weighted non-negative least squares for y ~ phi * x + bio (phi >= 0, bio >= 0).
    Strictly scale-equivariant: scaling x -> x / c scales phi -> c * phi so phi * x is invariant.
    """
    sw = float(np.sum(w))
    if sw <= 1e-30:
        return 0.0, max(float(np.median(y)), 1e-8)
    s_x = float(np.dot(w, x))
    s_y = float(np.dot(w, y))
    s_xx = float(np.dot(w, x * x))
    s_xy = float(np.dot(w, x * y))
    det = sw * s_xx - s_x * s_x
    if det > 1e-24 * max(sw * s_xx, 1.0):
        phi = (sw * s_xy - s_x * s_y) / det
        bio = (s_xx * s_y - s_x * s_xy) / det
        if phi >= 0.0 and bio >= 0.0:
            return phi, bio
    bio_only = max(s_y / sw, 0.0)
    r_bio = float(np.dot(w, (y - bio_only) ** 2))
    phi_only = max(s_xy / max(s_xx, 1e-30), 0.0)
    r_phi = float(np.dot(w, (y - phi_only * x) ** 2))
    if r_phi < r_bio:
        return phi_only, 0.0
    return 0.0, bio_only


def _scan_expression_exposure(
    X_expr,
    donor_codes: np.ndarray,
    cell_leaf_hard: np.ndarray,
    D: int,
    M: int,
    exposure_norm: str = "auto",
    chunk_size: int = 8192,
) -> tuple[np.ndarray | None, np.ndarray, bool]:
    """
    Streamed O(nnz) scan over X_expr (backed-AnnData & CSR/CSC/dense safe) with unified
    O(M * D * G) bounded-memory, contrast-blind, scale-invariant fixed-point invariant-gene
    donor exposure estimation:
      1. Validates finiteness & non-negativity and computes per-cell total L_cell[i] = sum_g X[i, g].
         For CSC matrices, batches leaves into <= 16 MB native-dtype CSC@CSC slabs to avoid O(M * nnz) scans.
      2. Unified O(n_p * n_pos) per-leaf Gaussian-kernel mode initialization (anchored by exact
         nearest-neighbor within-state donor MAD noise SD s_m, with zero D-size branching or pair
         concatenation) aligned globally across leaves via weighted median alignment.
      3. Alternating fixed-point refinement (max|Delta log sf| < 1e-6) using a self-calibrating
         scale-invariant Poisson+biological chi^2_{D_m - 1} Empirical Bayes scale-mixture to weight
         invariant genes and solve the exact connected-graph donor Laplacian.
    Strictly contrast-blind, donor-exchangeable, and invariant to X_expr -> c * X_expr (c > 0).
    Returns (donor_sf_or_None (D,), L_cell (N,), exposure_norm_applied).
    """
    N, G = int(X_expr.shape[0]), int(X_expr.shape[1])
    L_cell = np.zeros(N, dtype=np.float64)
    if exposure_norm == "none":
        return None, L_cell, False

    min_val = np.inf
    q_pos_min = np.inf
    any_nonzero = False
    if sp.issparse(X_expr):
        if X_expr.nnz > 0:
            dat_raw = X_expr.data
            if not np.all(np.isfinite(dat_raw)):
                raise ValueError("X_expr contains NaN or infinite values.")
            min_val = float(np.min(dat_raw))
            _pos_d = dat_raw[dat_raw > 0]
            if _pos_d.size > 0:
                q_pos_min = float(np.min(_pos_d))
            any_nonzero = True
        if sp.isspmatrix_csc(X_expr):
            nnz_tot = int(X_expr.nnz)
            step_nz = 1_000_000
            for p0 in range(0, nnz_tot, step_nz):
                p1 = min(p0 + step_nz, nnz_tot)
                L_cell += np.bincount(
                    X_expr.indices[p0:p1],
                    weights=np.asarray(X_expr.data[p0:p1], dtype=np.float64),
                    minlength=N,
                )
        else:
            if sp.isspmatrix_csr(X_expr):
                indptr = X_expr.indptr
                data_arr = X_expr.data
                for r0 in range(0, N, 4096):
                    r1 = min(r0 + 4096, N)
                    p0, p1 = int(indptr[r0]), int(indptr[r1])
                    if p1 > p0:
                        rel = indptr[r0:r1] - p0
                        nz_rows = indptr[r0 + 1 : r1 + 1] > indptr[r0:r1]
                        if np.any(nz_rows):
                            L_cell[r0:r1][nz_rows] = np.add.reduceat(
                                np.asarray(data_arr[p0:p1], dtype=np.float64), rel[nz_rows]
                            )
            else:
                L_cell = np.asarray(X_expr.sum(axis=1, dtype=np.float64), dtype=np.float64).ravel()
    elif isinstance(X_expr, np.ndarray):
        if X_expr.size > 0:
            if not np.all(np.isfinite(X_expr)):
                raise ValueError("X_expr contains NaN or infinite values.")
            min_val = float(np.min(X_expr))
            _pos_d = X_expr[X_expr > 0]
            if _pos_d.size > 0:
                q_pos_min = float(np.min(_pos_d))
            any_nonzero = bool(np.any(X_expr != 0.0))
        L_cell = np.sum(X_expr, axis=1, dtype=np.float64)
    else:
        for c0 in range(0, N, chunk_size):
            c1 = min(c0 + chunk_size, N)
            blk = X_expr[c0:c1]
            if sp.issparse(blk):
                if not sp.isspmatrix_csr(blk):
                    blk = blk.tocsr()
                if blk.nnz > 0:
                    dat = blk.data
                    if not np.all(np.isfinite(dat)):
                        raise ValueError("X_expr contains NaN or infinite values.")
                    min_val = min(min_val, float(np.min(dat)))
                    _pos_d = dat[dat > 0]
                    if _pos_d.size > 0:
                        q_pos_min = min(q_pos_min, float(np.min(_pos_d)))
                    any_nonzero = True
                L_cell[c0:c1] = np.asarray(blk.sum(axis=1, dtype=np.float64), dtype=np.float64).ravel()
            else:
                arr = np.asarray(blk, dtype=np.float64)
                if arr.size > 0:
                    if not np.all(np.isfinite(arr)):
                        raise ValueError("X_expr contains NaN or infinite values.")
                    min_val = min(min_val, float(np.min(arr)))
                    _pos_d = arr[arr > 0]
                    if _pos_d.size > 0:
                        q_pos_min = min(q_pos_min, float(np.min(_pos_d)))
                    if np.any(arr != 0.0):
                        any_nonzero = True
                L_cell[c0:c1] = np.sum(arr, axis=1)

    if not any_nonzero or float(np.sum(L_cell)) <= 0.0:
        return None, L_cell, False
    if min_val < -1e-7:
        warnings.warn(
            f"exposure_norm={exposure_norm!r} skipped because X_expr contains negative values "
            "(pass exposure_norm='none' to silence this warning for centered/signed expression).",
            UserWarning,
            stacklevel=3,
        )
        return None, L_cell, False

    leaf_order = np.argsort(cell_leaf_hard, kind="mergesort")
    leaf_sorted = cell_leaf_hard[leaf_order]
    leaf_starts = np.searchsorted(leaf_sorted, np.arange(M), side="left")
    leaf_ends = np.searchsorted(leaf_sorted, np.arange(M), side="right")

    max_rows_per_batch = max(1, int(16_000_000 // max(G * 8, 1)))
    mats: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]] = []

    def _process_leaf_S(pres_d: np.ndarray, n_sub_i: np.ndarray, S_don: np.ndarray) -> None:
        Y_don = S_don / np.maximum(n_sub_i.astype(np.float64)[:, None], 1.0)
        all_pos = np.all(Y_don > 1e-12, axis=0)
        n_pos = int(np.sum(all_pos))
        if n_pos < 2:
            return
        S_pos = S_don[:, all_pos]
        log_Y = np.log(Y_don[:, all_pos])
        n_p = len(pres_d)
        inv_s_raw = np.mean(1.0 / np.maximum(S_pos, 1e-12), axis=0)
        inv_s_g = inv_s_raw / max(float(np.median(inv_s_raw)), 1e-30)

        # Unified O(n_p * n_pos) nearest-neighbor within-state donor MAD (zero D-size branching!)
        L_c = log_Y - np.mean(log_Y, axis=1, keepdims=True)
        G_nn = L_c @ L_c.T
        sq = np.diag(G_nn)
        dist2 = sq[:, None] + sq[None, :] - 2.0 * G_nn
        np.fill_diagonal(dist2, np.inf)
        nn_idx = np.argmin(dist2, axis=1)
        nn_mads = np.empty(n_p, dtype=np.float64)
        for i in range(n_p):
            df_i = L_c[i] - L_c[nn_idx[i]]
            nn_mads[i] = float(np.median(np.abs(df_i - np.median(df_i))) * 1.4826)
        s_m = max(float(np.median(nn_mads)), 1e-4)

        # Unified O(n_p * n_pos) per-leaf Gaussian-kernel mode init (O(n_p) scalar storage, zero pair_diffs!)
        ref_g = np.median(log_Y, axis=0)
        bw_m = s_m * math.sqrt(float(n_p - 1) / (2.0 * float(n_p)))
        alpha_m = np.empty(n_p, dtype=np.float64)
        for i in range(n_p):
            alpha_m[i] = _binned_gaussian_mode(log_Y[i] - ref_g, bw_m)
        alpha_m -= float(np.median(alpha_m))
        w_m = float(n_pos) * float(np.sum(n_sub_i))
        mats.append((pres_d, log_Y.astype(np.float32), inv_s_g.astype(np.float32), s_m, alpha_m, w_m, n_sub_i.astype(np.float64)))

    if sp.isspmatrix_csc(X_expr):
        batch_meta: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        batch_rows: list[np.ndarray] = []
        batch_cols: list[np.ndarray] = []
        row_cursor = 0

        def _flush_csc() -> None:
            nonlocal batch_meta, batch_rows, batch_cols, row_cursor
            if row_cursor == 0:
                return
            r_all = np.concatenate(batch_rows)
            c_all = np.concatenate(batch_cols)
            sc_dt = X_expr.dtype if X_expr.dtype in (np.float32, np.float64) else np.float64
            Sc = sp.csc_matrix(
                (np.ones(len(r_all), dtype=sc_dt), (r_all, c_all)),
                shape=(row_cursor, N),
            )
            S_blk = np.asarray((Sc @ X_expr).toarray(), dtype=np.float64)
            for r0, r1, pd_b, ns_b in batch_meta:
                _process_leaf_S(pd_b, ns_b, S_blk[r0:r1])
            del S_blk, Sc
            batch_meta, batch_rows, batch_cols, row_cursor = [], [], [], 0

        for m in range(M):
            ls, le = int(leaf_starts[m]), int(leaf_ends[m])
            if le - ls < 2:
                continue
            idx_m = leaf_order[ls:le]
            pres_d, d_loc, n_sub_i = np.unique(donor_codes[idx_m], return_inverse=True, return_counts=True)
            if len(pres_d) < 2:
                continue
            if row_cursor > 0 and row_cursor + len(pres_d) > max_rows_per_batch:
                _flush_csc()
            r0 = row_cursor
            r1 = r0 + len(pres_d)
            batch_meta.append((r0, r1, pres_d, n_sub_i))
            batch_rows.append(d_loc + r0)
            batch_cols.append(idx_m)
            row_cursor = r1
        _flush_csc()
    else:
        for m in range(M):
            ls, le = int(leaf_starts[m]), int(leaf_ends[m])
            if le - ls < 2:
                continue
            idx_m = leaf_order[ls:le]
            pres_d, d_loc, n_sub_i = np.unique(donor_codes[idx_m], return_inverse=True, return_counts=True)
            if len(pres_d) < 2:
                continue
            order_m = np.argsort(idx_m, kind="mergesort")
            idx_ms = idx_m[order_m]
            dl_ms = d_loc[order_m]
            S_don = np.zeros((len(pres_d), G), dtype=np.float64)
            for c0 in range(0, len(idx_ms), chunk_size):
                c1 = min(c0 + chunk_size, len(idx_ms))
                blk = X_expr[idx_ms[c0:c1]]
                dc = dl_ms[c0:c1]
                if sp.issparse(blk):
                    if not sp.isspmatrix_csr(blk):
                        blk = blk.tocsr()
                    sc_dt = blk.dtype if blk.dtype in (np.float32, np.float64) else np.float64
                    Sc = sp.csr_matrix(
                        (np.ones(c1 - c0, dtype=sc_dt), (dc, np.arange(c1 - c0, dtype=np.int32))),
                        shape=(len(pres_d), c1 - c0),
                    )
                    res_s = Sc @ blk
                    S_don += np.asarray(res_s.toarray() if sp.issparse(res_s) else res_s, dtype=np.float64)
                else:
                    np.add.at(S_don, dc, np.asarray(blk, dtype=np.float64))
            _process_leaf_S(pres_d, n_sub_i, S_don)

    E_global = np.zeros(D, dtype=np.float64)
    N_global = np.zeros(D, dtype=np.float64)
    np.add.at(E_global, donor_codes, L_cell)
    np.add.at(N_global, donor_codes, 1.0)
    E_mean = E_global / np.maximum(N_global, 1.0)
    pos_e = E_mean > 1e-12
    e_med = float(np.median(E_mean[pos_e])) if np.any(pos_e) else 1.0

    if not mats:
        warnings.warn(
            "No leaf had >= 2 genes positive across all present donors for exposure normalization; "
            "falling back to donor mean library-size ratios.",
            UserWarning,
            stacklevel=3,
        )
        sf = np.where(pos_e, E_mean / max(e_med, 1e-12), 1.0)
        pos_sf = sf > 1e-12
        if np.any(pos_sf):
            sf /= max(float(np.median(sf[pos_sf])), 1e-12)
        return np.maximum(sf, 1e-6), L_cell, True

    # Step 1: O(M * D) Robust Median Alignment of per-leaf mode vectors -> global alpha^(0)
    alpha = np.zeros(D, dtype=np.float64)
    act_d = np.zeros(D, dtype=bool)
    for pres_d, _, _, _, _, _, _ in mats:
        act_d[pres_d] = True
    for _ in range(10):
        don_vals: list[list[float]] = [[] for _ in range(D)]
        don_wts: list[list[float]] = [[] for _ in range(D)]
        for pres_d, _, _, _, alpha_m, w_m, _ in mats:
            off_m = float(np.median(alpha[pres_d] - alpha_m))
            adj_m = alpha_m + off_m
            for li, d_id in enumerate(pres_d):
                don_vals[int(d_id)].append(float(adj_m[li]))
                don_wts[int(d_id)].append(w_m)
        alpha_n = alpha.copy()
        for d in range(D):
            if don_vals[d]:
                vals = np.array(don_vals[d], dtype=np.float64)
                wts = np.array(don_wts[d], dtype=np.float64)
                ord_v = np.argsort(vals, kind="stable")
                cw = np.cumsum(wts[ord_v])
                alpha_n[d] = float(vals[ord_v[min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(vals) - 1)]])
        if np.any(act_d):
            alpha_n[act_d] -= float(np.median(alpha_n[act_d]))
        if float(np.max(np.abs(alpha_n - alpha))) < 1e-6:
            alpha = alpha_n
            break
        alpha = alpha_n

    # Step 2: Self-Calibrating Scale-Invariant Poisson+Bio chi^2_{D_m-1} EB Fixed Point (warm-started)
    n_slabs = 10
    n_mats = len(mats)
    warm_v0: list[np.ndarray | None] = [None] * n_mats
    warm_pi: list[np.ndarray | None] = [None] * n_mats

    for it in range(30):
        Lap_it = np.zeros((D, D), dtype=np.float64)
        rhs_it = np.zeros(D, dtype=np.float64)
        for mi, (pres_d, log_Y32, inv_s32, s_m, _, _, n_sub_m) in enumerate(mats):
            log_Y = log_Y32.astype(np.float64, copy=False)
            inv_s_g = inv_s32.astype(np.float64, copy=False)
            n_p, n_g = log_Y.shape
            df_g = float(n_p - 1)
            L_adj = log_Y - alpha[pres_d][:, None]
            mu_g = np.mean(L_adj, axis=0)
            r = L_adj - mu_g[None, :]
            v_g = np.sum(r * r, axis=0) / max(df_g, 1.0)

            pos_v = v_g > 1e-14
            if int(np.sum(pos_v)) < 2:
                gamma_g = np.ones(n_g, dtype=np.float64)
                v0_g = np.full(n_g, max(0.5 * s_m * s_m, 1e-8), dtype=np.float64)
            else:
                if it <= 1:
                    # Re-anchor v0_g from the fresh mode on it=0 and once after alpha updates on it=1
                    # (prevents iterative right-tail truncation collapse of v0_g across 30 outer iterations)
                    z_log = np.log(v_g[pos_v] / inv_s_g[pos_v])
                    bw_z = math.sqrt(2.0 / max(df_g, 1.0))
                    phi_m = math.exp(_binned_gaussian_mode(z_log, bw_z))
                    v0_g = np.maximum(phi_m * inv_s_g, 1e-10)
                    pi = np.full(n_slabs, 0.5 / (n_slabs - 1), dtype=np.float64)
                    pi[0] = 0.5
                    for _em_out in range(3):
                        ratio = v_g / v0_g
                        k_max = max(4.0, float(np.max(ratio)))
                        kappas = np.geomspace(1.0, k_max, n_slabs)
                        log_kap = np.log(kappas)
                        ll = -0.5 * df_g * (log_kap[None, :] + ratio[:, None] / kappas[None, :])
                        ll -= np.max(ll, axis=1, keepdims=True)
                        L_mat = np.exp(ll)
                        for _ in range(12):
                            post = L_mat * pi[None, :]
                            post /= np.maximum(np.sum(post, axis=1, keepdims=True), 1e-300)
                            pi = np.maximum(np.mean(post, axis=0), 1e-6)
                            pi /= np.sum(pi)
                        post = L_mat * pi[None, :]
                        post /= np.maximum(np.sum(post, axis=1, keepdims=True), 1e-300)
                        gamma_g = post[:, 0]
                        if float(np.sum(gamma_g)) < 2.0:
                            break
                        w_gls = gamma_g / np.maximum(v0_g * v0_g, 1e-16)
                        phi_new, bio_new = _fit_nnls_2param(inv_s_g, v_g, w_gls)
                        v0_new = np.maximum(phi_new * inv_s_g + bio_new, 1e-10)
                        if float(np.max(np.abs(v0_new - v0_g) / v0_g)) < 1e-3:
                            v0_g = v0_new
                            break
                        v0_g = v0_new
                    warm_v0[mi] = v0_g
                    warm_pi[mi] = pi
                else:
                    v0_g = warm_v0[mi]
                    pi = warm_pi[mi]
                    ratio = v_g / v0_g
                    k_max = max(4.0, float(np.max(ratio)))
                    kappas = np.geomspace(1.0, k_max, n_slabs)
                    log_kap = np.log(kappas)
                    ll = -0.5 * df_g * (log_kap[None, :] + ratio[:, None] / kappas[None, :])
                    ll -= np.max(ll, axis=1, keepdims=True)
                    post = np.exp(ll) * pi[None, :]
                    post /= np.maximum(np.sum(post, axis=1, keepdims=True), 1e-300)
                    gamma_g = post[:, 0]
            v0_med = float(np.median(v0_g))
            w_g = gamma_g / np.maximum(v0_g, 0.25 * v0_med)
            W_m = float(np.sum(w_g))
            if W_m <= 1e-12:
                continue
            # Unified scale-invariant Negative-Binomial zero-truncation debiasing (quantum-normalized by q_pos_min -> exact X -> c*X invariance):
            # E[S * P(S > 0) | S > 0] = E[S] = lam; reduces smoothly to Poisson (1 - exp(-lam)) as v_bio -> 0 and to pure arithmetic ratio as lam -> inf.
            q_unit = q_pos_min if (math.isfinite(q_pos_min) and q_pos_min > 0.0) else 1.0
            Y_lin = np.exp(log_Y)
            s_cur = np.exp(np.clip(alpha[pres_d], -20.0, 20.0))
            mu_a = np.maximum(np.mean(Y_lin / s_cur[:, None], axis=0), 1e-30)
            for _ in range(2):
                lam_hat = np.maximum((s_cur[:, None] * n_sub_m[:, None] * mu_a[None, :]) / q_unit, 1e-12)
                p_pois = -np.expm1(-np.minimum(lam_hat, 50.0))
                Z_pois = (Y_lin * p_pois) / (s_cur[:, None] * mu_a[None, :])
                v_z = np.var(Z_pois, axis=0, ddof=1) if n_p >= 2 else np.zeros(Z_pois.shape[1], dtype=np.float64)
                v_bio = np.maximum(v_z - np.mean(np.maximum(p_pois / lam_hat + p_pois - 1.0, 0.0), axis=0), 0.0)
                log_p0 = np.where(v_bio[None, :] > 1e-6, -np.log1p(v_bio[None, :] * lam_hat) / np.maximum(v_bio[None, :], 1e-6), -lam_hat)
                p_pos = -np.expm1(np.maximum(log_p0, -50.0))
                mu_a = np.maximum(np.mean((Y_lin * p_pos) / s_cur[:, None], axis=0), 1e-30)
            lam_hat = np.maximum((s_cur[:, None] * n_sub_m[:, None] * mu_a[None, :]) / q_unit, 1e-12)
            p_pois = -np.expm1(-np.minimum(lam_hat, 50.0))
            Z_pois = (Y_lin * p_pois) / (s_cur[:, None] * mu_a[None, :])
            v_z = np.var(Z_pois, axis=0, ddof=1) if n_p >= 2 else np.zeros(Z_pois.shape[1], dtype=np.float64)
            v_bio = np.maximum(v_z - np.mean(np.maximum(p_pois / lam_hat + p_pois - 1.0, 0.0), axis=0), 0.0)
            log_p0 = np.where(v_bio[None, :] > 1e-6, -np.log1p(v_bio[None, :] * lam_hat) / np.maximum(v_bio[None, :], 1e-6), -lam_hat)
            p_pos = -np.expm1(np.maximum(log_p0, -50.0))
            a_arith = np.log(np.maximum((((Y_lin * p_pos) / mu_a[None, :]) @ w_g) / W_m, 1e-30))
            Lw = W_m * a_arith
            Lw_c = Lw - float(np.mean(Lw))
            Lap_it[np.ix_(pres_d, pres_d)] -= (W_m / float(n_p))
            Lap_it[pres_d, pres_d] += W_m
            rhs_it[pres_d] += Lw_c

        act_it = np.diag(Lap_it) > 1e-12
        if not np.any(act_it):
            break
        sub_idx = np.flatnonzero(act_it)
        d_sc = max(float(np.mean(np.diag(Lap_it)[sub_idx])), 1.0)
        a_sub = np.linalg.solve(
            Lap_it[np.ix_(sub_idx, sub_idx)] + (1e-10 * d_sc) * np.eye(len(sub_idx)),
            rhs_it[sub_idx],
        )
        a_sub -= float(np.median(a_sub))
        alpha_new = alpha.copy()
        alpha_new[sub_idx] = a_sub
        if float(np.max(np.abs(alpha_new - alpha))) < 1e-6:
            alpha = alpha_new
            break
        alpha = alpha_new

    sf = np.exp(np.clip(alpha, -10.0, 10.0))
    n_mixed = 0
    for d in range(D):
        if not act_d[d] and E_mean[d] > 1e-12:
            sf[d] = E_mean[d] / max(e_med, 1e-12)
            n_mixed += 1
    if n_mixed > 0:
        warnings.warn(
            f"{n_mixed} donor(s) lacked shared positive genes for exposure normalization and used mean library-size ratios.",
            UserWarning,
            stacklevel=3,
        )
    pos_sf = sf > 1e-12
    if np.any(pos_sf):
        sf /= max(float(np.median(sf[pos_sf])), 1e-12)
    return np.maximum(sf, 1e-6), L_cell, True


def _stream_leaf_sufficient_stats(
    X_expr,
    idx_m: np.ndarray,
    Z_m: np.ndarray,
    d_local: np.ndarray,
    n_pres: int,
    n_sub: np.ndarray,
    chunk_size: int = 8192,
    donor_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Exact streamed sparse sufficient-statistic GCV-ridge residualization & donor means.
    NEVER materializes a dense (n_m, G) array — peak memory is O((K + n_pres) * G) even at N=10M x 30k!
    Zero-copy donor scaling multiplies the small (nc, r_k) factor Uc and aggregation matrix S_ch
    rather than duplicating sparse expression blocks in float64.
    Supports scipy.sparse CSR/CSC, dense np.ndarray, and backed ('r') AnnData/h5py datasets.
    Returns:
      R_bar:     (n_pres, G) exact donor-level residualized expression means
      ss_within: float exact total within-donor residual sum-of-squares across all cells & genes
    """
    n_m, K = Z_m.shape
    G = int(X_expr.shape[1])
    S_don_Z = np.zeros((n_pres, K), dtype=np.float64)
    np.add.at(S_don_Z, d_local, Z_m)
    Z_bar = S_don_Z / np.maximum(n_sub[:, None], 1.0)
    zbar = np.sum(S_don_Z, axis=0) / float(n_m)
    Zw = Z_m - Z_bar[d_local]
    U, s, Vt = np.linalg.svd(Zw, full_matrices=False)
    s2 = s * s
    r_k = len(s2)

    order = np.argsort(idx_m, kind="mergesort")
    idx_sorted = idx_m[order]
    U_sorted = U[order]
    d_sorted = d_local[order]

    sum_y2 = 0.0
    UtY_raw = np.zeros((r_k, G), dtype=np.float64)
    S_don_Y = np.zeros((n_pres, G), dtype=np.float64)

    for c0 in range(0, n_m, chunk_size):
        c1 = min(c0 + chunk_size, n_m)
        sl_idx = idx_sorted[c0:c1]
        Uc = U_sorted[c0:c1]
        dc = d_sorted[c0:c1]
        nc = c1 - c0
        blk = X_expr[sl_idx]
        if sp.issparse(blk):
            if blk.nnz > 0 and not np.all(np.isfinite(blk.data)):
                raise ValueError("X_expr contains NaN or infinite values.")
            is_csc = sp.isspmatrix_csc(blk)
            if not is_csc and not sp.isspmatrix_csr(blk):
                blk = blk.tocsr()
            blk_dt = blk.dtype if blk.dtype in (np.float32, np.float64) else np.float64
            if donor_scale is not None:
                sc_c = donor_scale[dc]
                if blk.nnz > 0:
                    d64 = blk.data.astype(np.float64, copy=False)
                    if is_csc:
                        sc_nnz = sc_c[blk.indices]
                    else:
                        sc_nnz = np.repeat(sc_c, np.diff(blk.indptr))
                    sum_y2 += float(np.dot(sc_nnz * sc_nnz, d64 * d64))
                if r_k > 0:
                    UtY_raw += np.asarray((Uc * sc_c[:, None]).T @ blk, dtype=np.float64)
                sc_w = sc_c.astype(blk_dt, copy=False)
                if is_csc:
                    S_ch = sp.csc_matrix(
                        (sc_w, (dc, np.arange(nc, dtype=np.int32))),
                        shape=(n_pres, nc),
                    )
                else:
                    S_ch = sp.csr_matrix(
                        (sc_w, (dc, np.arange(nc, dtype=np.int32))),
                        shape=(n_pres, nc),
                    )
            else:
                if blk.nnz > 0:
                    d64 = blk.data.astype(np.float64, copy=False)
                    sum_y2 += float(np.dot(d64, d64))
                if r_k > 0:
                    UtY_raw += np.asarray(Uc.T @ blk, dtype=np.float64)
                if is_csc:
                    S_ch = sp.csc_matrix(
                        (np.ones(nc, dtype=blk_dt), (dc, np.arange(nc, dtype=np.int32))),
                        shape=(n_pres, nc),
                    )
                else:
                    S_ch = sp.csr_matrix(
                        (np.ones(nc, dtype=blk_dt), (dc, np.arange(nc, dtype=np.int32))),
                        shape=(n_pres, nc),
                    )
            res_s = S_ch @ blk
            S_don_Y += np.asarray(res_s.toarray() if sp.issparse(res_s) else res_s, dtype=np.float64)
        else:
            arr = np.asarray(blk, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError("X_expr contains NaN or infinite values.")
            if donor_scale is not None:
                arr = arr * donor_scale[dc, None]
            sum_y2 += float(np.sum(arr * arr))
            if r_k > 0:
                UtY_raw += Uc.T @ arr
            np.add.at(S_don_Y, dc, arr)

    y_sum = np.sum(S_don_Y, axis=0)
    ybar = y_sum / float(n_m)
    Y_bar = S_don_Y / np.maximum(n_sub[:, None], 1.0)
    ss_y_within = max(sum_y2 - float(np.sum(n_sub[:, None] * (Y_bar * Y_bar))), 0.0)

    if r_k == 0 or s2[0] <= 1e-12 or n_m <= n_pres + 1:
        return Y_bar - ybar[None, :], ss_y_within

    pos_s = s > 1e-10 * s[0]
    if not np.any(pos_s):
        return Y_bar - ybar[None, :], ss_y_within
    s_p = s[pos_s]
    s2_p = s2[pos_s]
    Vt_p = Vt[pos_s]
    S_don_Up = np.zeros((n_pres, int(np.sum(pos_s))), dtype=np.float64)
    np.add.at(S_don_Up, d_local, U[:, pos_s])
    UtYw = UtY_raw[pos_s] - S_don_Up.T @ Y_bar
    proj_ss = np.sum(UtYw * UtYw, axis=1)

    df_w_tot = float(n_m - n_pres)
    lams = np.concatenate([np.geomspace(1e-3 * s2_p[0], 1e4 * s2_p[0], 36), [np.inf]])
    best_lam = np.inf
    best_gcv = np.inf
    for lam in lams:
        if np.isinf(lam):
            filt = np.zeros_like(s2_p)
            eff_df = 0.0
        else:
            filt = s2_p / (s2_p + lam)
            eff_df = float(np.sum(filt))
        rss = max(ss_y_within - float(np.sum((2.0 * filt - filt * filt) * proj_ss)), 0.0)
        denom = max(1.0 - eff_df / df_w_tot, 1e-6)
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = float(lam)

    if np.isinf(best_lam):
        return Y_bar - ybar[None, :], ss_y_within

    filt = s2_p / (s2_p + best_lam)
    coef_s = s_p / (s2_p + best_lam)
    Z_bar_proj = ((Z_bar - zbar[None, :]) @ Vt_p.T) * coef_s[None, :]
    R_bar = (Y_bar - ybar[None, :]) - Z_bar_proj @ UtYw
    ss_within = max(ss_y_within - float(np.sum((2.0 * filt - filt * filt) * proj_ss)), 0.0)
    return R_bar, ss_within


def _hc2_stat_from_U_impl(
    U_mat: np.ndarray,
    G_sub: np.ndarray,
    diag_G: np.ndarray,
    Q0: np.ndarray,
    h0_d: np.ndarray,
    r0: int,
    q: int,
    df_m: float,
    ss_tot: float,
    om_n: np.ndarray,
    G_loc: np.ndarray | None,
    b_loc: np.ndarray | None,
) -> tuple[float, float, float, bool]:
    """Compute exact (cluster-robust when G_loc is not None) Chung-Romano HC2 leaf F-stat for basis U_mat."""
    GU = G_sub @ U_mat  # (n_pres, q)
    ss_c = max(float(np.sum(U_mat * GU)), 0.0)
    h_p = np.sum(U_mat * U_mat, axis=1)
    h_f = h0_d + h_p
    if G_loc is not None and b_loc is not None:
        UG = U_mat.T @ G_sub
        UtGU = UG @ U_mat
        E_sub = G_sub - U_mat @ UG - GU @ U_mat.T + (U_mat @ UtGU) @ U_mat.T
        v_sum = 0.0
        inv_sq_caps = np.zeros((G_loc.shape[0], q), dtype=np.float64)
        has_any_blk = False
        max_h_blk = 0.0
        for j_q in range(q):
            act_j, W_a, h_a = _block_contrast_leverage_ortho(G_loc, Q0, U_mat, j_col=j_q)
            if len(h_a) == 0:
                continue
            has_any_blk = True
            max_h_blk = max(max_h_blk, float(np.max(h_a)))
            h_cap = np.minimum(h_a, 0.90)
            inv_1mh = 1.0 / (1.0 - h_cap)
            inv_sq_caps[act_j, j_q] = np.sqrt(inv_1mh)
            diag_w = np.sum((W_a @ E_sub) * W_a, axis=1)
            v_sum += float(np.sum(np.maximum(diag_w, 0.0) * inv_1mh))
        if v_sum > 0.0:
            v_eff = max(v_sum, 1e-12 * ss_tot)
        else:
            v_eff = max((ss_tot - ss_c) * float(q) / df_m, 1e-12 * ss_tot)
        if has_any_blk:
            Q_full = np.hstack([Q0, U_mat]) if r0 > 0 else U_mat
            L_all = U_mat * inv_sq_caps[b_loc]
            if q == 1:
                ell_v = L_all[:, 0]
                QL_b = G_loc @ (Q_full * ell_v[:, None])
                s_g = G_loc @ (ell_v * ell_v)
                q_g = np.sum(QL_b * QL_b, axis=1)
                tr_bm = float(np.sum(np.maximum(s_g - q_g, 0.0)))
                FQ = QL_b.T @ QL_b
                tr2_bm = float(np.sum(s_g * (s_g - 2.0 * q_g)) + np.sum(FQ * FQ))
            else:
                tr_l2 = 0.0
                tr_s2 = 0.0
                tr_sq = 0.0
                FQ = np.zeros((r0 + q, r0 + q), dtype=np.float64)
                for g_i in range(G_loc.shape[0]):
                    if not np.any(inv_sq_caps[g_i] > 0.0):
                        continue
                    idx_g = b_loc == g_i
                    Lg = L_all[idx_g]
                    Sg = Lg.T @ Lg
                    QLg = Q_full[idx_g].T @ Lg
                    tr_l2 += float(np.trace(Sg))
                    tr_s2 += float(np.sum(Sg * Sg))
                    tr_sq += float(np.sum(Sg * (QLg.T @ QLg)))
                    FQ += QLg @ QLg.T
                tr_bm = max(tr_l2 - float(np.trace(FQ)), 0.0)
                tr2_bm = tr_s2 - 2.0 * tr_sq + float(np.sum(FQ * FQ))
            df_den_l = float(np.clip((tr_bm * tr_bm) / max(tr2_bm, 1e-30), 1.0, df_m))
            hc2_ok_l = max_h_blk < (1.0 - 1e-4)
        else:
            df_den_l = 1.0
            hc2_ok_l = False
    else:
        act_u = h_p > 1e-12
        good_h = bool(np.any(act_u)) and (float(np.max(h_f[act_u])) < 1.0 - 1e-4)
        if good_h:
            UtGU = U_mat.T @ GU
            e2_d = np.maximum(
                diag_G - 2.0 * np.sum(U_mat * GU, axis=1) + np.sum((U_mat @ UtGU) * U_mat, axis=1),
                0.0,
            )
            d_w = np.where(act_u, h_p / np.maximum(1.0 - h_f, 1e-4), 0.0)
            v_eff = max(float(np.sum(d_w * e2_d)), 1e-12 * ss_tot)
            df_den_l = float(_satterthwaite_df_unblocked(Q0, h0_d, U_mat[None, :, :], d_w[None, :], om_n, df_m)[0])
            hc2_ok_l = True
        else:
            v_eff = max((ss_tot - ss_c) * float(q) / df_m, 1e-12 * ss_tot)
            df_den_l = 1.0
            hc2_ok_l = False
    return ss_c / v_eff, ss_c, df_den_l, hc2_ok_l


def _eval_leaf_null_batch(
    ctx: dict,
    perm_Xp_blk: np.ndarray | None,
    rot_mat_blk: np.ndarray | None,
    rot_blk_units_blk: np.ndarray | None,
    rot_samp_raw_blk: np.ndarray | None,
    use_perm: bool,
    has_blocks: bool,
    q: int,
    B_blk: int,
) -> np.ndarray:
    """Evaluate a batch of B_blk null draws for a single active leaf context -> (B_blk,) with NaN for skipped draws."""
    out = np.full(B_blk, np.nan, dtype=np.float64)
    if B_blk == 0:
        return out
    pres_donors = ctx["pres_donors"]
    Q0 = ctx["Q0"]
    sw = ctx["sw"]
    G_sub = ctx["G_sub"]
    diag_G = ctx["diag_G"]
    h0_d = ctx["h0_d"]
    ss_tot = ctx["ss_tot"]
    df_m = ctx["df_m"]
    d1_m = ctx["d1_m"]
    p_eff_m = ctx["p_eff_m"]
    U_xp = ctx["U_xp"]
    hc2_ok_obs = ctx["hc2_ok_obs"]
    om_n = ctx["om_n"]
    r0 = ctx["r0"]
    G_loc = ctx["G_loc"]
    b_loc = ctx["b_loc"]

    if q == 1:
        if use_perm:
            assert perm_Xp_blk is not None
            Z_b = perm_Xp_blk[:, pres_donors, 0] * sw[None, :]
        elif has_blocks and G_loc is not None:
            target_const_in_blk_m = ctx["target_const_in_blk_m"]
            blk_pres = ctx["blk_pres"]
            B_sw = ctx["B_sw"]
            b_n2 = ctx["b_n2"]
            f_bet = ctx["f_bet"]
            f_wit = ctx["f_wit"]
            scale_bet = ctx["scale_bet"]
            scale_wit = ctx["scale_wit"]
            if target_const_in_blk_m or f_bet >= 1.0 - 1e-6:
                assert rot_blk_units_blk is not None
                Z_b = rot_blk_units_blk[:, blk_pres, 0] * sw[None, :]
            elif f_wit >= 1.0 - 1e-6:
                assert rot_samp_raw_blk is not None
                Z_r = rot_samp_raw_blk[:, pres_donors, 0]
                Z_b = Z_r - ((Z_r @ B_sw.T) / b_n2[None, :]) @ B_sw
            else:
                # Exact post-projection orthonormal mixed-contrast block-rotation null (exact f_bet / f_wit energy split after Q0)
                assert rot_blk_units_blk is not None and rot_samp_raw_blk is not None
                Z_bet = rot_blk_units_blk[:, blk_pres, 0] * sw[None, :]
                Z_r = rot_samp_raw_blk[:, pres_donors, 0]
                Z_wit = Z_r - ((Z_r @ B_sw.T) / b_n2[None, :]) @ B_sw
                Z_bo = Z_bet - (Z_bet @ Q0) @ Q0.T
                Z_wo = Z_wit - (Z_wit @ Q0) @ Q0.T
                nb_o = np.linalg.norm(Z_bo, axis=1, keepdims=True)
                U_bo = np.where(nb_o > 1e-8, Z_bo / np.maximum(nb_o, 1e-30), 0.0)
                Z_wo = Z_wo - np.sum(Z_wo * U_bo, axis=1, keepdims=True) * U_bo
                nw_o = np.linalg.norm(Z_wo, axis=1, keepdims=True)
                U_wo = np.where(nw_o > 1e-8, Z_wo / np.maximum(nw_o, 1e-30), 0.0)
                Z_b = math.sqrt(f_bet) * U_bo + math.sqrt(f_wit) * U_wo
        elif rot_mat_blk is not None:
            Z_b = rot_mat_blk[:, pres_donors, 0]
        else:
            assert rot_samp_raw_blk is not None
            Z_b = rot_samp_raw_blk[:, pres_donors, 0]

        Z_o = Z_b - (Z_b @ Q0) @ Q0.T
        nrm = np.linalg.norm(Z_o, axis=1)
        valid_b = nrm > 1e-8
        if np.any(valid_b):
            U_b = Z_o[valid_b] / nrm[valid_b, None]
            GU_b = U_b @ G_sub
            ss_c_b = np.maximum(np.sum(U_b * GU_b, axis=1), 0.0)
            if G_loc is not None and b_loc is not None:
                # Memory-bounded vectorized cluster-robust Chung-Romano HC2/CR2 for q == 1 (<= ~32 MB slab per slice, algebraically identical to _hc2_stat_from_U_impl)
                n_bv = len(U_b)
                b_step = max(1, 4_000_000 // max(G_loc.shape[0] * G_loc.shape[1], 1))
                out_v = np.empty(n_bv, dtype=np.float64)
                for c0 in range(0, n_bv, b_step):
                    c1 = min(c0 + b_step, n_bv)
                    Uc = U_b[c0:c1]
                    GUc = GU_b[c0:c1]
                    ss_c = ss_c_b[c0:c1]
                    W = Uc[:, None, :] * G_loc[None, :, :]  # (bc, n_blk, n_pres)
                    w_n2 = np.sum(W * W, axis=2)  # (bc, n_blk)
                    act_g = w_n2 > 1e-12
                    WQ0 = W @ Q0  # (bc, n_blk, r0)
                    h_num = np.sum(WQ0 * WQ0, axis=2) + w_n2 * w_n2
                    h_a = np.where(act_g, np.clip(h_num / np.maximum(w_n2, 1e-30), 0.0, 1.0), 0.0)
                    h_cap = np.minimum(h_a, 0.90)
                    inv_1mh = np.where(act_g, 1.0 / (1.0 - h_cap), 0.0)
                    WG = W @ G_sub  # (bc, n_blk, n_pres)
                    W_GU = np.sum(W * GUc[:, None, :], axis=2)
                    diag_w = np.sum(WG * W, axis=2) - 2.0 * w_n2 * W_GU + (w_n2 * w_n2) * ss_c[:, None]
                    v_sum = np.sum(np.maximum(diag_w, 0.0) * inv_1mh, axis=1)
                    v_pool_c = np.maximum(ss_tot - ss_c, 1e-12 * ss_tot) / df_m
                    v_eff_c = np.where(v_sum > 0.0, np.maximum(v_sum, 1e-12 * ss_tot), v_pool_c)
                    F_c = ss_c / v_eff_c
                    if use_perm:
                        has_any = np.any(act_g, axis=1)
                        inv_sq = np.sqrt(inv_1mh)  # (bc, n_blk)
                        ell_c = Uc * inv_sq[:, b_loc]  # (bc, n_pres)
                        W_ell = ell_c[:, None, :] * G_loc[None, :, :]  # (bc, n_blk, n_pres)
                        s_g = np.sum(W_ell * W_ell, axis=2)  # (bc, n_blk)
                        QL0 = W_ell @ Q0  # (bc, n_blk, r0)
                        QLu = np.sum(W_ell * Uc[:, None, :], axis=2, keepdims=True)  # (bc, n_blk, 1)
                        QL_c = np.concatenate([QL0, QLu], axis=2) if r0 > 0 else QLu  # (bc, n_blk, r0+1)
                        q_g = np.sum(QL_c * QL_c, axis=2)
                        tr_bm = np.sum(np.maximum(s_g - q_g, 0.0), axis=1)
                        FQ = np.einsum("bgi,bgj->bij", QL_c, QL_c)
                        tr2_bm = np.sum(s_g * (s_g - 2.0 * q_g), axis=1) + np.sum(FQ * FQ, axis=(1, 2))
                        df_den_c = np.where(has_any, np.clip((tr_bm * tr_bm) / np.maximum(tr2_bm, 1e-30), 1.0, df_m), 1.0)
                        out_v[c0:c1] = -f_dist.logsf(np.maximum(F_c, 0.0), d1_m, df_den_c * p_eff_m)
                    else:
                        out_v[c0:c1] = -f_dist.logsf(np.maximum(F_c, 0.0), d1_m, ctx["df_den_obs"] * p_eff_m)
                out[valid_b] = out_v
            else:
                u2 = U_b * U_b
                h_f_b = h0_d[None, :] + u2
                act_b = u2 > 1e-12
                good_h = np.max(np.where(act_b, h_f_b, 0.0), axis=1) < (1.0 - 1e-4)
                e2_b = np.maximum(diag_G[None, :] - 2.0 * U_b * GU_b + u2 * ss_c_b[:, None], 0.0)
                d_b = np.where(act_b, u2 / np.maximum(1.0 - h_f_b, 1e-4), 0.0)
                v_hc2_b = np.sum(d_b * e2_b, axis=1)
                v_pool_b = np.maximum(ss_tot - ss_c_b, 1e-12 * ss_tot) / df_m
                v_eff_b = np.where(good_h, np.maximum(v_hc2_b, 1e-12 * ss_tot), v_pool_b)
                F_b = ss_c_b / v_eff_b
                if use_perm:
                    df_den_b = np.ones(len(U_b), dtype=np.float64)
                    if np.any(good_h):
                        df_den_b[good_h] = _satterthwaite_df_unblocked(
                            Q0, h0_d, U_b[good_h, :, None], d_b[good_h], om_n, df_m
                        )
                    out[valid_b] = -f_dist.logsf(np.maximum(F_b, 0.0), d1_m, df_den_b * p_eff_m)
                else:
                    out[valid_b] = -f_dist.logsf(np.maximum(F_b, 0.0), d1_m, ctx["df_den_obs"] * p_eff_m)
        if use_perm and "obs_T" in ctx and np.any(valid_b) and U_xp.shape[1] >= 1:
            # Match exact nuisance-residualized contrast subspace span(U_b) == span(U_xp) up to sign
            same_sub = np.abs(U_b @ U_xp[:, 0]) >= 1.0 - 1e-10
            if np.any(same_sub):
                out_v = out[valid_b]
                out_v[same_sub] = ctx["obs_T"]
                out[valid_b] = out_v
        return out

    # General multi-DoF (q >= 2) or block-clustered HC2 null draws
    target_const_in_blk_m = ctx["target_const_in_blk_m"]
    blk_pres = ctx["blk_pres"]
    B_sw = ctx["B_sw"]
    b_n2 = ctx["b_n2"]
    f_bet = ctx["f_bet"]
    f_wit = ctx["f_wit"]
    scale_bet = ctx["scale_bet"]
    scale_wit = ctx["scale_wit"]
    for bi in range(B_blk):
        if use_perm:
            assert perm_Xp_blk is not None
            Z_b = perm_Xp_blk[bi, pres_donors, :] * sw[:, None]
        elif has_blocks and G_loc is not None:
            if target_const_in_blk_m:
                assert rot_blk_units_blk is not None
                Z_b = rot_blk_units_blk[bi, blk_pres, :] * sw[:, None]
            elif f_wit >= 1.0 - 1e-6:
                assert rot_samp_raw_blk is not None
                Z_r = rot_samp_raw_blk[bi, pres_donors, :]
                Z_b = Z_r - B_sw.T @ ((B_sw @ Z_r) / b_n2[:, None])
            elif f_bet >= 1.0 - 1e-6:
                assert rot_blk_units_blk is not None
                Z_b = rot_blk_units_blk[bi, blk_pres, :] * sw[:, None]
            else:
                assert rot_blk_units_blk is not None and rot_samp_raw_blk is not None
                n_p_loc = len(pres_donors)
                c_bet_q = ctx["c_bet"]
                s_wit_q = ctx["s_wit"]
                Z_bet = rot_blk_units_blk[bi, blk_pres, :] * sw[:, None]
                Z_r = rot_samp_raw_blk[bi, pres_donors, :]
                Z_wit = Z_r - B_sw.T @ ((B_sw @ Z_r) / b_n2[:, None])
                Z_bo = Z_bet - Q0 @ (Q0.T @ Z_bet)
                Z_wo = Z_wit - Q0 @ (Q0.T @ Z_wit)
                idx_bet = np.flatnonzero(c_bet_q > 1e-8)
                idx_wit = np.flatnonzero(s_wit_q > 1e-8)
                Q_bo = np.zeros((n_p_loc, q), dtype=np.float64)
                Q_wo = np.zeros((n_p_loc, q), dtype=np.float64)
                if len(idx_bet) > 0:
                    U_bo, s_bo, _ = np.linalg.svd(Z_bo, full_matrices=False)
                    r_bo = int(np.sum(s_bo > 1e-8))
                    k_b = min(len(idx_bet), r_bo)
                    if k_b > 0:
                        Q_bo[:, idx_bet[:k_b]] = U_bo[:, :k_b]
                        Z_wo = Z_wo - U_bo[:, :k_b] @ (U_bo[:, :k_b].T @ Z_wo)
                if len(idx_wit) > 0:
                    U_wo, s_wo, _ = np.linalg.svd(Z_wo, full_matrices=False)
                    r_wo = int(np.sum(s_wo > 1e-8))
                    k_w = min(len(idx_wit), r_wo)
                    if k_w > 0:
                        Q_wo[:, idx_wit[:k_w]] = U_wo[:, :k_w]
                Z_b = Q_bo * c_bet_q[None, :] + Q_wo * s_wit_q[None, :]
        elif rot_mat_blk is not None:
            Z_b = rot_mat_blk[bi, pres_donors, :]
        else:
            assert rot_samp_raw_blk is not None
            Z_b = rot_samp_raw_blk[bi, pres_donors, :]
        Z_o = Z_b - Q0 @ (Q0.T @ Z_b)
        Ub_i, sb_i, _ = np.linalg.svd(Z_o, full_matrices=False)
        if len(sb_i) >= q and float(sb_i[-1]) > 1e-8:
            Ub_q = Ub_i[:, :q]
            if use_perm and "obs_T" in ctx and U_xp.shape[1] == q:
                if float(np.sum((Ub_q.T @ U_xp) ** 2)) >= float(q) - 1e-10:
                    out[bi] = ctx["obs_T"]
                    continue
            F_bi, _, df_den_bi, _ = _hc2_stat_from_U_impl(
                Ub_q, G_sub, diag_G, Q0, h0_d, r0, q, df_m, ss_tot, om_n, G_loc, b_loc
            )
            df_use = df_den_bi if use_perm else ctx["df_den_obs"]
            out[bi] = float(-f_dist.logsf(max(F_bi, 0.0), d1_m, df_use * p_eff_m))
    return out


def test_intrinsic_state_shift(
    Z: np.ndarray,
    X_expr,
    qm: QuantizedManifold,
    X_design: np.ndarray,
    target_cols: int | list[int],
    batch_strata: np.ndarray | None,
    target_is_categorical: bool,
    alpha: float = 0.05,
    n_draws: int | None = None,
    seed: int = 0,
    device: str = "auto",
    sample_blocks: np.ndarray | None = None,
    exposure_norm: str = "auto",
    expression_source: str = "X",
    mc_tol: float | None = None,
    max_draws: int = 32768,
) -> IntrinsicShiftResult:
    """
    Streamed Sparse Sufficient-Statistic Intrinsic State-Shift & Gene Attribution:
      - Pure mathematical regime split: exact stratified permutation whenever a discrete exchangeable
        group exists (b_exact > 0), with unified per-leaf attainable-q Langsrud rotation on donor-localized leaves (zero null-pool trimming),
        and donor-coupled orthogonal rotation for continuous/unstratifiable covariates.
      - Exact sequential self-stopping when n_draws=None with memory-bounded (<= 128 MB) Gram caching.
      - Plain unweighted Benjamini-Hochberg q-values floored at exact combinatorial p_min_attainable.
      - Zero (n_m, G) dense materialization, backed AnnData safe, full sample_blocks & multi-DoF support.
    """
    N, G = int(X_expr.shape[0]), int(X_expr.shape[1])
    M = len(qm.leaf_masses)
    D = len(qm.donor_names)
    tcols = [target_cols] if isinstance(target_cols, (int, np.integer)) else list(target_cols)
    q = len(tcols)
    tset = set(tcols)
    nuis_cols = [j for j in range(X_design.shape[1]) if j not in tset]
    X0 = X_design[:, nuis_cols]
    if X0.shape[1] > 0:
        _x0_m = np.max(np.abs(X0), axis=0)
        _x0_s = np.where((_x0_m > 0.0) & (_x0_m != 1.0), _x0_m, 1.0)
        if np.any(_x0_s != 1.0):
            X0 = X0 / _x0_s[None, :]
    Xp_obs = X_design[:, tcols]  # (D, q)
    x_scale_1dof = 1.0
    if q == 1:
        _xsp = float(np.max(Xp_obs[:, 0]) - np.min(Xp_obs[:, 0]))
        if _xsp > 0.0 and _xsp != 1.0:
            x_scale_1dof = _xsp
            Xp_obs = Xp_obs / x_scale_1dof

    has_blocks = sample_blocks is not None
    if has_blocks:
        _, blk_inv_all = np.unique(np.asarray(sample_blocks), return_inverse=True)
        n_blks_all = int(blk_inv_all.max()) + 1
        t_codes_all = _encode_target_rows(Xp_obs[:, 0] if q == 1 else Xp_obs)
        target_const_in_blk = all(
            len(np.unique(t_codes_all[blk_inv_all == g])) == 1 for g in range(n_blks_all)
        )
    else:
        blk_inv_all = np.arange(D, dtype=np.int64)
        n_blks_all = D
        t_codes_all = _encode_target_rows(Xp_obs[:, 0] if q == 1 else Xp_obs)
        target_const_in_blk = False

    rng = np.random.default_rng(seed + 17)
    x_target_for_perm = Xp_obs[:, 0] if q == 1 else Xp_obs
    perm_info = exact_permutation_space_info(
        x_target_for_perm, batch_strata, target_is_categorical, sample_blocks=sample_blocks
    )
    b_orbit = int(perm_info["b_orbit"])
    b_nontrivial = int(perm_info["b_nontrivial"])
    p_min_attainable = float(perm_info["p_min_attainable"])
    # Exact pooled-leaf minimum attainable BH q-value across M leaves and b_orbit orbits:
    # M / (1 + (b_orbit - 1) * M) avoids any dead band between 1 / b_orbit and attainable BH q.
    def _q_min_from_orbit(b_orb: int, b_ex: int) -> float:
        if b_ex <= 0 or b_orb > 10**18:
            return 0.0
        if M > 0 and b_orb > 1:
            return float(M) / (1.0 + float(b_orb - 1) * float(M))
        return 1.0

    q_min_attainable = _q_min_from_orbit(b_orbit, int(perm_info["b_exact"]))
    perm_underpowered = bool(perm_info["b_exact"] > 0 and q_min_attainable > float(alpha))
    df_resid_all = int(D - int(np.linalg.matrix_rank(X_design)))
    # Derived small-design rule: when exact stratified permutations cannot reach alpha
    # (q_min_attainable > alpha) and a non-zero residual subspace exists (df_resid >= 1),
    # fall back to donor-coupled Langsrud orthogonal rotation with a clear UserWarning.
    if perm_underpowered and df_resid_all >= 1:
        warnings.warn(
            f"Exact stratified permutations yield minimum attainable BH q-value {q_min_attainable:.4g} > alpha={alpha}; "
            f"falling back to donor-coupled Langsrud orthogonal rotation for intrinsic state-shift testing.",
            UserWarning,
            stacklevel=3,
        )
        use_perm = False
        b_nontrivial = 0
        p_min_attainable = 0.0
        design_underpowered = False
    else:
        use_perm = perm_info["b_exact"] > 0
        design_underpowered = bool(use_perm and q_min_attainable > float(alpha))
    regime = "exact_stratified_permutation" if use_perm else "donor_coupled_orthogonal_rotation"

    # Label-free canonical donor/block order from soft leaf-mass profile qm.C_leaf (independent of string IDs!)
    _C_ref = np.asarray(qm.C_leaf, dtype=np.float64)
    _d_sig = [
        (round(float(np.sum(_C_ref[d])), 4), tuple(np.sort(np.round(_C_ref[d], 5))[::-1].tolist()))
        for d in range(D)
    ]
    _d_ord = np.array(sorted(range(D), key=lambda d: _d_sig[d]), dtype=np.int64)
    if has_blocks:
        assert blk_inv_all is not None
        _Z_blk_i = (blk_inv_all == np.arange(n_blks_all)[:, None]).astype(np.float64)
        _C_blk = _Z_blk_i @ _C_ref
        _b_sig = [
            (round(float(np.sum(_C_blk[b])), 4), tuple(np.sort(np.round(_C_blk[b], 5))[::-1].tolist()))
            for b in range(n_blks_all)
        ]
        _b_ord = np.array(sorted(range(n_blks_all), key=lambda b: _b_sig[b]), dtype=np.int64)
    else:
        _b_ord = None

    def _scatter_cols(arr: np.ndarray, ord_idx: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[:, ord_idx] = arr
        return out

    if use_perm:
        assert batch_strata is not None
        if has_blocks and _b_ord is not None and blk_inv_all is not None:
            _inv_b = np.empty(n_blks_all, dtype=np.int64)
            _inv_b[_b_ord] = np.arange(n_blks_all)
            _sb_ord = _inv_b[blk_inv_all][_d_ord]
        else:
            _sb_ord = None
        perm_stream = StratifiedPermutationStream(x_target_for_perm[_d_ord], batch_strata[_d_ord], rng, sample_blocks=_sb_ord)
    else:
        perm_stream = None

    rng_rot = np.random.default_rng(seed + 19)
    def _draw_null_directions(n_want: int, allow_hybrid_continue: bool = False):
        if use_perm and perm_stream is not None:
            draws, exact_done = perm_stream.draw_batch(n_want)
            nb = int(draws.shape[0])
            if nb == 0 and allow_hybrid_continue and n_want > 0:
                draws = perm_stream.sample_random_batch(n_want)
                nb = int(draws.shape[0])
                exact_done = False
            if nb > 0:
                draws = _scatter_cols(draws, _d_ord)
            perm_Xp = (draws[:, :, None] if q == 1 else draws) if nb > 0 else np.empty((0, D, q), dtype=np.float64)
            if nb == 0:
                return nb, exact_done, perm_Xp, None, None, None
            if has_blocks:
                assert _b_ord is not None
                return nb, exact_done, perm_Xp, None, _scatter_cols(rng_rot.standard_normal((nb, n_blks_all, q)), _b_ord), _scatter_cols(rng_rot.standard_normal((nb, D, q)), _d_ord)
            return nb, exact_done, perm_Xp, _scatter_cols(rng_rot.standard_normal((nb, D, q)), _d_ord), None, None
        nb = int(n_want)
        if has_blocks:
            assert _b_ord is not None
            return nb, False, None, None, _scatter_cols(rng.standard_normal((nb, n_blks_all, q)), _b_ord), _scatter_cols(rng.standard_normal((nb, D, q)), _d_ord)
        return nb, False, None, _scatter_cols(rng.standard_normal((nb, D, q)), _d_ord), None, None

    # Initial batch size (explicit budget if n_draws is provided, else derived Wilson resolution bound)
    cap_draws = max(int(max_draws), 1)
    b1_want = int(n_draws) if n_draws is not None else min(_initial_batch_size(alpha, n_groups=16), cap_draws)
    if use_perm and b_nontrivial == 0:
        B1, exact_done, perm_Xp_1, rot_mat_1, rot_blk_1, rot_samp_1 = 0, True, None, None, None, None
    else:
        B1, exact_done, perm_Xp_1, rot_mat_1, rot_blk_1, rot_samp_1 = _draw_null_directions(b1_want)

    leaf_obs_F = np.zeros(M, dtype=np.float64)
    leaf_obs_T = np.zeros(M, dtype=np.float64)
    leaf_shift_mag = np.zeros(M, dtype=np.float64)
    active_leaves: list[int] = []
    null_T_cols_1: list[np.ndarray] = []

    gene_leaf_pvals: list[np.ndarray] = []
    gene_active_leaf_count = np.zeros(G, dtype=np.int64)
    gene_best_p = np.ones(G, dtype=np.float64)
    gene_best_t = np.zeros(G, dtype=np.float64)
    gene_best_lfc = np.zeros(G, dtype=np.float64)
    gene_best_abs = np.zeros(G, dtype=np.float64)
    R_pool_num = np.zeros((D, G), dtype=np.float64) if (q == 1 and G > 0) else None
    R_pool_den = np.zeros((D, G), dtype=np.float64) if (q == 1 and G > 0) else None

    # Pre-group cell indices by leaf in O(N) once
    leaf_order = np.argsort(qm.cell_leaf_hard, kind="mergesort")
    leaf_sorted = qm.cell_leaf_hard[leaf_order]
    leaf_starts = np.searchsorted(leaf_sorted, np.arange(M), side="left")
    leaf_ends = np.searchsorted(leaf_sorted, np.arange(M), side="right")

    donor_sf, L_cell, exposure_norm_applied = _scan_expression_exposure(
        X_expr, qm.donor_codes, qm.cell_leaf_hard, D, M, exposure_norm=exposure_norm,
    )

    _b_enum_intr = perm_stream.b_enum_total if (use_perm and perm_stream is not None) else 0
    can_cache = (n_draws is None) or (use_perm and _b_enum_intr > 0 and int(n_draws) > _b_enum_intr)
    cache_bytes = 0
    cache_cap_bytes = 128_000_000
    cache_complete = True
    leaf_cache: list[dict] = []

    def _build_leaf_context(m: int, compute_genes: bool) -> dict | None:
        ls, le = int(leaf_starts[m]), int(leaf_ends[m])
        if le - ls < 2:
            return None
        idx_m = leaf_order[ls:le]
        d_m = qm.donor_codes[idx_m]
        pres_donors, d_local, n_sub_int = np.unique(d_m, return_inverse=True, return_counts=True)
        donor_scale = None
        if donor_sf is not None:
            T_don = np.zeros(len(pres_donors), dtype=np.float64)
            np.add.at(T_don, d_local, L_cell[idx_m])
            pos_don = T_don > 1e-12
            if not np.all(pos_don):
                keep_cell = pos_don[d_local]
                idx_m = idx_m[keep_cell]
                if len(idx_m) < 2:
                    return None
                d_m = qm.donor_codes[idx_m]
                pres_donors, d_local, n_sub_int = np.unique(d_m, return_inverse=True, return_counts=True)
            sf_loc = donor_sf[pres_donors]
            donor_scale = float(np.median(sf_loc)) / sf_loc
        n_pres = len(pres_donors)
        if n_pres < q + 2:
            return None
        n_sub = n_sub_int.astype(np.float64)

        U0_raw, s0_raw, _ = np.linalg.svd(X0[pres_donors], full_matrices=False)
        r0_raw = int(np.sum(s0_raw > (1e-10 * float(s0_raw[0]) if len(s0_raw) > 0 else 0.0)))
        if n_pres - r0_raw - q < 1:
            return None

        Z_m = Z[idx_m].astype(np.float64, copy=False)
        R_bar, ss_within = _stream_leaf_sufficient_stats(
            X_expr, idx_m, Z_m, d_local, n_pres, n_sub, donor_scale=donor_scale
        )

        n_prec = (n_sub / donor_scale) if donor_scale is not None else n_sub
        n_cells_m = len(idx_m)
        if n_cells_m > n_pres:
            scale_mean = float(np.sum(n_sub * donor_scale) / float(n_cells_m)) if donor_scale is not None else 1.0
            sum_s2_w = (ss_within / max(scale_mean, 1e-12)) / float(n_cells_m - n_pres)
            sw0 = np.sqrt(n_prec)
            X0_0 = X0[pres_donors] * sw0[:, None]
            U0_0, s0_0, _ = np.linalg.svd(X0_0, full_matrices=False)
            r0_0 = int(np.sum(s0_0 > (1e-10 * float(s0_0[0]) if len(s0_0) > 0 else 0.0)))
            Q0_0 = U0_0[:, :r0_0]
            R_w0 = R_bar * sw0[:, None]
            R_n0 = R_w0 - Q0_0 @ (Q0_0.T @ R_w0)
            ss_n0 = float(np.sum(R_n0 * R_n0))
            df_n0 = max(float(n_pres - r0_0), 1.0)
            tr_n_proj = max(float(np.sum(n_prec)) - float(np.sum((sw0[:, None] * Q0_0) ** 2)), 1.0)
            bio_ratio = max((ss_n0 - df_n0 * sum_s2_w) / max(tr_n_proj * max(sum_s2_w, 1e-12), 1e-12), 0.0)
        else:
            bio_ratio = 0.0
        w_sub = 1.0 / (bio_ratio + 1.0 / n_prec)
        w_sub /= max(float(np.mean(w_sub)), 1e-12)
        sw = np.sqrt(w_sub)

        X0_sub = X0[pres_donors] * sw[:, None]
        U0, s0_sv, _ = np.linalg.svd(X0_sub, full_matrices=False)
        tol_sv = 1e-10 * (float(s0_sv[0]) if len(s0_sv) > 0 else 0.0)
        r0 = int(np.sum(s0_sv > tol_sv))
        df_m = float(n_pres - r0 - q)
        if df_m < 1.0:
            return None

        Q0 = U0[:, :r0]
        Xp_sub = Xp_obs[pres_donors] * sw[:, None]
        Xp_orth = Xp_sub - Q0 @ (Q0.T @ Xp_sub)
        Ux, sx, _ = np.linalg.svd(Xp_orth, full_matrices=False)
        if len(sx) < q or float(sx[-1]) < 1e-8:
            return None
        U_xp = Ux[:, :q]
        # Universal contrast-leverage identifiability guard (matching expression.py:140 & api.py):
        # abstain if any contrast-active donor/block retains < 5% conditional FWL residual leverage ((1 - h0 - hx) / (1 - h0) < 0.05)!
        if has_blocks and target_const_in_blk:
            _, _bi_lev = np.unique(blk_inv_all[pres_donors], return_inverse=True)
            _nb_lev = int(_bi_lev.max()) + 1
            _mb_lev = (_bi_lev[:, None] == np.arange(_nb_lev)).astype(np.float64)
            _xb_lev = (_mb_lev.T @ Xp_obs[pres_donors]) / np.maximum(_mb_lev.sum(axis=0)[:, None], 1.0)
            _x0b_lev = (_mb_lev.T @ X0[pres_donors]) / np.maximum(_mb_lev.sum(axis=0)[:, None], 1.0)
            _u0b, _s0b, _ = np.linalg.svd(_x0b_lev, full_matrices=False)
            _q0b = _u0b[:, _s0b > 1e-10 * (_s0b[0] if len(_s0b) else 1.0)]
            _uxb, _sxb, _ = np.linalg.svd(_xb_lev - _q0b @ (_q0b.T @ _xb_lev), full_matrices=False)
            _bxb = _uxb[:, _sxb > 1e-10 * (_sxb[0] if len(_sxb) else 1.0)]
            _h0_l = np.square(_q0b).sum(axis=1)
            _hx_l = np.square(_bxb).sum(axis=1) if _bxb.size else np.zeros(_nb_lev)
            _active_lev = (_hx_l > 1e-10) & ((1.0 - _h0_l) > 1e-10)
            _min_res_lev = (
                float(np.min(((1.0 - _h0_l - _hx_l) / np.maximum(1.0 - _h0_l, 1e-30))[_active_lev]))
                if np.any(_active_lev) else 0.0
            )
        else:
            _h0_l = np.sum(Q0 * Q0, axis=1)
            _hx_l = np.square(U_xp).sum(axis=1)
            _active_lev = (_hx_l > 1e-10) & ((1.0 - _h0_l) > 1e-10)
            _min_res_lev = (
                float(np.min(((1.0 - _h0_l - _hx_l) / np.maximum(1.0 - _h0_l, 1e-30))[_active_lev]))
                if np.any(_active_lev) else 0.0
            )

        R_w = R_bar * sw[:, None]
        R_tilde = R_w - Q0 @ (Q0.T @ R_w)
        G_sub = R_tilde @ R_tilde.T
        diag_G = np.diag(G_sub)
        h0_d = np.sum(Q0 * Q0, axis=1)
        ss_tot = max(float(np.trace(G_sub)), 1e-12)
        ss_tot_g = np.sum(R_tilde * R_tilde, axis=0)
        act_g_om = np.flatnonzero(ss_tot_g > 1e-12)
        if (not has_blocks) and len(act_g_om) > 0 and (n_pres - r0) >= 2:
            om_n = _contrast_blind_donor_variance(R_tilde, h0_d, ss_tot_g, float(n_pres - r0), act_g_om)
            if not np.any(om_n > 1e-12):
                om_n = np.ones(n_pres, dtype=np.float64)
        else:
            om_n = np.ones(n_pres, dtype=np.float64)

        if has_blocks:
            _, b_loc = np.unique(blk_inv_all[pres_donors], return_inverse=True)
            n_bl = int(b_loc.max()) + 1
            G_loc = np.zeros((n_bl, n_pres), dtype=np.float64)
            G_loc[b_loc, np.arange(n_pres)] = 1.0
        else:
            G_loc = None
            b_loc = None

        df0_m = float(n_pres - r0)
        if df0_m >= 2.0:
            tr1 = float(np.trace(G_sub))
            tr2 = float(np.sum(G_sub * G_sub))
            a1 = tr1 / df0_m
            a2 = max(tr2 - (tr1 * tr1) / df0_m, 0.0) / ((df0_m - 1.0) * (df0_m + 2.0))
            p_eff_m = float(np.clip((a1 * a1) / max(a2, 1e-30), 1.0, float(G))) if a1 > 1e-30 else 1.0
        else:
            p_eff_m = 1.0

        F_m, ss_cond, df_den_obs, hc2_ok_obs = _hc2_stat_from_U_impl(
            U_xp, G_sub, diag_G, Q0, h0_d, r0, q, df_m, ss_tot, om_n, G_loc, b_loc
        )
        d1_m = float(q) * p_eff_m

        # Unified per-leaf attainable-q rotation; requires HC2 estimability (hc2_ok_obs: max h < 1, since h=1 singleton arms have undefined df_den_obs)
        leaf_use_perm = bool(
            use_perm and (
                (not hc2_ok_obs) or (
                    _q_min_from_orbit(
                        int((_li := exact_permutation_space_info(
                            x_target_for_perm[pres_donors], batch_strata[pres_donors], target_is_categorical,
                            sample_blocks=(sample_blocks[pres_donors] if sample_blocks is not None else None),
                        ))["b_orbit"]),
                        int(_li["b_exact"]),
                    ) <= float(alpha)
                )
            )
        )

        # Precompute block rotation decomposition whenever this leaf uses rotation under block_key
        target_const_in_blk_m = target_const_in_blk
        blk_pres = blk_inv_all[pres_donors] if has_blocks else None
        B_sw = b_n2 = None
        f_bet = f_wit = scale_bet = scale_wit = 0.0
        c_bet = np.zeros(q, dtype=np.float64)
        s_wit = np.ones(q, dtype=np.float64)
        if ((not has_blocks) or (not leaf_use_perm)) and _min_res_lev < 0.05:
            return None
        if (not leaf_use_perm) and has_blocks and G_loc is not None and b_loc is not None:
            if not target_const_in_blk_m:
                tc_pres = t_codes_all[pres_donors]
                target_const_in_blk_m = all(len(np.unique(tc_pres[b_loc == g_i])) == 1 for g_i in range(G_loc.shape[0]))
            if not target_const_in_blk_m:
                B_sw = G_loc * sw[None, :]
                b_n2 = np.maximum(np.sum(B_sw * B_sw, axis=1), 1e-30)
                proj_B_xp = (B_sw @ U_xp) / np.sqrt(b_n2)[:, None]
                # Exact principal-angle cosines between col(U_xp) and the between-block subspace (q values in [0, 1])
                c_bet = np.clip(np.linalg.svd(proj_B_xp, compute_uv=False), 0.0, 1.0)
                if len(c_bet) < q:
                    c_bet = np.pad(c_bet, (0, q - len(c_bet)))
                s_wit = np.sqrt(np.maximum(1.0 - c_bet * c_bet, 0.0))
                f_bet = float(np.clip(np.mean(c_bet * c_bet), 0.0, 1.0))
                f_wit = max(1.0 - f_bet, 0.0)
                scale_bet = math.sqrt(f_bet / max(float(np.sum(sw * sw)), 1e-12))
                scale_wit = math.sqrt(f_wit / max(float(n_pres - G_loc.shape[0]), 1.0))

        # Per-gene attribution (1-DoF signed LOO+HC3 + Smyth EB moderation) in Pass 1 only
        if compute_genes and q == 1 and G > 0:
            u_xp = U_xp[:, 0]
            if float(np.dot(u_xp, Xp_orth[:, 0])) < 0.0:
                u_xp = -u_xp
            nrm_x = float(np.linalg.norm(Xp_orth[:, 0]))
            p_g_leaf, t_g, beta_g, active_g, estimable = _hc2_gene_test(
                R_tilde, Q0, h0_d, u_xp, nrm_x, df_m,
                G_loc=G_loc, b_loc=(b_loc if G_loc is not None else None),
            )
            if not estimable:
                active_g = np.sum(R_tilde * R_tilde, axis=0) > 1e-12
            if np.any(active_g):
                one_m_h0 = 1.0 - h0_d
                ok_d = one_m_h0 > 1e-8
                if np.any(ok_d):
                    lmass_m = float(qm.leaf_masses[m])
                    wt_d = np.where(ok_d, lmass_m * w_sub * one_m_h0, 0.0)
                    wt_e = np.where(ok_d, lmass_m * sw * one_m_h0, 0.0)
                    act_cols = np.flatnonzero(active_g)
                    if len(act_cols) == G:
                        R_pool_num[pres_donors] += wt_e[:, None] * R_tilde
                        R_pool_den[pres_donors] += wt_d[:, None]
                    else:
                        R_pool_num[np.ix_(pres_donors, act_cols)] += wt_e[:, None] * R_tilde[:, act_cols]
                        R_pool_den[np.ix_(pres_donors, act_cols)] += wt_d[:, None]
                if estimable:
                    gene_active_leaf_count[:] += active_g.astype(np.int64)
                    p_store = np.where(active_g, p_g_leaf, np.nan)
                    gene_leaf_pvals.append(p_store)
                    abs_t = np.abs(t_g)
                    upd = active_g & (
                        (p_g_leaf < gene_best_p) | ((p_g_leaf == gene_best_p) & (abs_t > gene_best_abs))
                    )
                    gene_best_p[upd] = p_g_leaf[upd]
                    gene_best_abs[upd] = abs_t[upd]
                    gene_best_t[upd] = t_g[upd]
                    gene_best_lfc[upd] = beta_g[upd]

        ctx_out = {
            "m": m,
            "F_m": F_m,
            "obs_T": float(-f_dist.logsf(max(F_m, 0.0), d1_m, df_den_obs * p_eff_m)),
            "shift_mag": math.sqrt(ss_cond / max(float(G), 1.0)),
            "pres_donors": pres_donors,
            "Q0": Q0,
            "sw": sw,
            "G_sub": G_sub,
            "diag_G": diag_G,
            "h0_d": h0_d,
            "ss_tot": ss_tot,
            "df_m": df_m,
            "d1_m": d1_m,
            "p_eff_m": p_eff_m,
            "U_xp": U_xp,
            "hc2_ok_obs": hc2_ok_obs,
            "df_den_obs": df_den_obs,
            "leaf_use_perm": leaf_use_perm,
            "om_n": om_n,
            "r0": r0,
            "G_loc": G_loc,
            "b_loc": b_loc,
            "target_const_in_blk_m": target_const_in_blk_m,
            "blk_pres": blk_pres,
            "B_sw": B_sw,
            "b_n2": b_n2,
            "f_bet": f_bet,
            "f_wit": f_wit,
            "c_bet": c_bet,
            "s_wit": s_wit,
            "scale_bet": scale_bet,
            "scale_wit": scale_wit,
        }
        return ctx_out

    # Pass 1: single O(nnz) streamed scan over X_expr across all M leaves
    n_leaf_rot = 0
    for m in range(M):
        ctx = _build_leaf_context(m, compute_genes=True)
        if ctx is None:
            continue
        if use_perm and (not ctx["leaf_use_perm"]):
            n_leaf_rot += 1
        leaf_obs_F[m] = ctx["F_m"]
        leaf_obs_T[m] = ctx["obs_T"]
        leaf_shift_mag[m] = ctx["shift_mag"]
        active_leaves.append(m)
        if B1 > 0:
            col_1 = _eval_leaf_null_batch(
                ctx, perm_Xp_1, rot_mat_1, rot_blk_1, rot_samp_1, ctx["leaf_use_perm"], has_blocks, q, B1
            )
            null_T_cols_1.append(col_1)
        if can_cache:
            g_bytes = int(ctx["G_sub"].nbytes)
            if cache_bytes + g_bytes <= cache_cap_bytes:
                leaf_cache.append(ctx)
                cache_bytes += g_bytes
            else:
                cache_complete = False
                leaf_cache.clear()
                can_cache = False

    leaf_pval = np.ones(M, dtype=np.float64)
    leaf_fdr = np.ones(M, dtype=np.float64)
    n_draws_used = 0
    mc_se_val = 0.0
    n_draws_capped = False
    has_hybrid_rot = bool(use_perm and n_leaf_rot > 0)
    if has_hybrid_rot:
        regime = "hybrid_permutation_rotation"
        p_min_attainable = 0.0
        warnings.warn(
            f"{n_leaf_rot} of {len(active_leaves)} active donor-localized leaf/leaves have local "
            f"minimum attainable BH q-value > alpha={alpha}; using donor-coupled Langsrud orthogonal rotation on those leaves.",
            UserWarning,
            stacklevel=3,
        )
    if len(active_leaves) > 0 and B1 > 0:
        act_arr = np.array(active_leaves, dtype=np.int64)
        tracker = SequentialCalibrationTracker(
            leaf_obs_T[act_arr],
            p_min_attainable=(0.0 if has_hybrid_rot else p_min_attainable),
            b_nontrivial=(_b_enum_intr if (use_perm and not has_hybrid_rot) else 0),
            n_groups=16,
        )
        null_mat_1 = np.column_stack(null_T_cols_1)  # (B1, M_act)
        tracker.update(null_mat_1)
        del null_T_cols_1, null_mat_1

        exact_eff = bool(exact_done and not has_hybrid_rot)
        if n_draws is None:
            mc_tol_eff = float(mc_tol) if mc_tol is not None else (0.05 * float(alpha))
            stage_k = 1
            while not tracker.is_settled(stage_k, alpha, mc_tol_eff, exact_complete=exact_eff):
                rem_cap = cap_draws - tracker.B_done
                if rem_cap <= 0:
                    n_draws_capped = True
                    warnings.warn(
                        f"Self-stopping intrinsic state-shift calibration reached max_draws={cap_draws} before all "
                        f"boundary leaves settled within mc_tol={mc_tol_eff:.4g} (achieved mc_se={tracker.last_mc_se_q:.4g}).",
                        UserWarning,
                        stacklevel=2,
                    )
                    break
                b_next = min(max(tracker.B_done, b1_want), rem_cap)
                nb_k, exact_done, pXp_k, rmat_k, rblk_k, rsamp_k = _draw_null_directions(b_next, allow_hybrid_continue=has_hybrid_rot)
                exact_eff = bool(exact_done and not has_hybrid_rot)
                if nb_k == 0:
                    break
                if cache_complete and len(leaf_cache) == len(active_leaves):
                    cols_k = [
                        _eval_leaf_null_batch(ctx, pXp_k, rmat_k, rblk_k, rsamp_k, ctx["leaf_use_perm"], has_blocks, q, nb_k)
                        for ctx in leaf_cache
                    ]
                else:
                    cols_k = []
                    for m_act in active_leaves:
                        ctx_m = _build_leaf_context(m_act, compute_genes=False)
                        assert ctx_m is not None
                        cols_k.append(
                            _eval_leaf_null_batch(ctx_m, pXp_k, rmat_k, rblk_k, rsamp_k, ctx_m["leaf_use_perm"], has_blocks, q, nb_k)
                        )
                tracker.update(np.column_stack(cols_k))
                stage_k += 1
        elif has_hybrid_rot and int(n_draws) > tracker.B_done:
            while tracker.B_done < int(n_draws):
                b_next = min(1024, int(n_draws) - tracker.B_done)
                nb_k, exact_done, pXp_k, rmat_k, rblk_k, rsamp_k = _draw_null_directions(b_next, allow_hybrid_continue=True)
                exact_eff = False
                if nb_k == 0:
                    break
                if cache_complete and len(leaf_cache) == len(active_leaves):
                    cols_k = [
                        _eval_leaf_null_batch(ctx, pXp_k, rmat_k, rblk_k, rsamp_k, ctx["leaf_use_perm"], has_blocks, q, nb_k)
                        for ctx in leaf_cache
                    ]
                else:
                    cols_k = []
                    for m_act in active_leaves:
                        ctx_m = _build_leaf_context(m_act, compute_genes=False)
                        assert ctx_m is not None
                        cols_k.append(
                            _eval_leaf_null_batch(ctx_m, pXp_k, rmat_k, rblk_k, rsamp_k, ctx_m["leaf_use_perm"], has_blocks, q, nb_k)
                        )
                tracker.update(np.column_stack(cols_k))

        mc_se_val, _ = tracker.achieved_mc_se(exact_complete=exact_eff)
        p_act, q_act, _ = tracker.estimates()
        leaf_pval[act_arr] = p_act
        leaf_fdr[act_arr] = q_act
        n_draws_used = int(tracker.B_done)

    leaf_cache.clear()

    leaf_sig = leaf_fdr <= alpha
    leaf_score = -np.log10(np.clip(leaf_pval, 1e-16, 1.0))

    proj_mat = np.column_stack([leaf_score, leaf_shift_mag])
    cell_proj = project_leaf_values_streaming(Z, qm, proj_mat, device=device, label=None if qm.tree is None or qm.tree.label is None else qm.tree.label[qm.cell_leaf_hard])
    cell_score = cell_proj[:, 0]
    cell_shift_mag = cell_proj[:, 1]
    cell_fdr = np.clip(leaf_fdr[qm.cell_leaf_hard], 0.0, 1.0)
    cell_sig = cell_fdr <= alpha

    if len(gene_leaf_pvals) > 0:
        P_mat = np.vstack(gene_leaf_pvals)
        n_l = P_mat.shape[0]
        P_sorted = np.sort(P_mat, axis=0)
        ranks = np.arange(1, n_l + 1, dtype=np.float64)[:, None]
        m_g = gene_active_leaf_count[None, :].astype(np.float64)
        with np.errstate(invalid="ignore"):
            ratios = np.where(ranks <= m_g, (m_g / ranks) * P_sorted, 1.0)
        p_leaf = np.where(
            gene_active_leaf_count > 0,
            np.clip(np.min(ratios, axis=0), 1e-300, 1.0),
            1.0,
        )
    else:
        p_leaf = np.ones(G, dtype=np.float64)

    p_meta = np.ones(G, dtype=np.float64)
    t_meta = np.zeros(G, dtype=np.float64)
    lfc_meta = np.zeros(G, dtype=np.float64)
    if R_pool_num is not None and R_pool_den is not None and G > 0:
        pres_mat = R_pool_den > 0.0
        packed = np.packbits(pres_mat.T, axis=1)
        uniq_masks, mask_inv = np.unique(packed, axis=0, return_inverse=True)
        for ui in range(len(uniq_masks)):
            g_idx = np.flatnonzero(mask_inv == ui)
            pmask = pres_mat[:, g_idx[0]]
            n_pg = int(np.sum(pmask))
            if n_pg < 3:
                continue
            U0_g, s0_g, _ = np.linalg.svd(X0[pmask], full_matrices=False)
            r0_g = int(np.sum(s0_g > (1e-10 * float(s0_g[0]) if len(s0_g) > 0 else 0.0)))
            df_g = float(n_pg - r0_g - 1)
            if df_g < 1.0:
                continue
            Q0_g = U0_g[:, :r0_g]
            Xp_g = Xp_obs[pmask, 0]
            Xpo_g = Xp_g - Q0_g @ (Q0_g.T @ Xp_g)
            nrm_g = float(np.linalg.norm(Xpo_g))
            if nrm_g < 1e-8:
                continue
            u_g = Xpo_g / nrm_g
            h0_g = np.sum(Q0_g * Q0_g, axis=1)
            R_sub = R_pool_num[np.ix_(pmask, g_idx)] / R_pool_den[np.ix_(pmask, g_idx)]
            R_tg = R_sub - Q0_g @ (Q0_g.T @ R_sub)
            if has_blocks:
                _, b_g = np.unique(blk_inv_all[pmask], return_inverse=True)
                n_bg = int(b_g.max()) + 1
                G_g = np.zeros((n_bg, n_pg), dtype=np.float64)
                G_g[b_g, np.arange(n_pg)] = 1.0
            else:
                G_g = None
                b_g = None
            pm_s, tm_s, bm_s, _, _ = _hc2_gene_test(
                R_tg, Q0_g, h0_g, u_g, nrm_g, df_g, G_loc=G_g, b_loc=b_g,
            )
            p_meta[g_idx] = pm_s
            t_meta[g_idx] = tm_s
            lfc_meta[g_idx] = bm_s

    if q == 1 and G > 0:
        gene_pval = np.clip(np.minimum(2.0 * np.minimum(p_meta, p_leaf), np.maximum(p_meta, p_leaf)), 1e-300, 1.0)
        gene_fdr = weighted_bh_qvals(gene_pval)
        use_meta = (p_meta < p_leaf) | ((p_meta == p_leaf) & (np.abs(t_meta) > np.abs(gene_best_t)))
        gene_best_t = np.where(use_meta, t_meta, gene_best_t)
        gene_best_lfc = np.where(use_meta, lfc_meta, gene_best_lfc)
    else:
        gene_pval = np.ones(G, dtype=np.float64)
        gene_fdr = np.ones(G, dtype=np.float64)

    return IntrinsicShiftResult(
        leaf_f_stat=leaf_obs_F,
        leaf_pval=leaf_pval,
        leaf_fdr=leaf_fdr,
        leaf_sig=leaf_sig,
        leaf_shift_mag=leaf_shift_mag,
        cell_score=cell_score,
        cell_fdr=cell_fdr,
        cell_sig=cell_sig,
        cell_shift_mag=cell_shift_mag,
        gene_tstat=gene_best_t,
        gene_lfc=(gene_best_lfc / x_scale_1dof if x_scale_1dof != 1.0 else gene_best_lfc),
        gene_pval=gene_pval,
        gene_fdr=gene_fdr,
        q_star=float(alpha),
        calibration_regime=regime,
        exposure_norm_applied=bool(exposure_norm_applied),
        p_min_attainable=p_min_attainable,
        design_underpowered_for_alpha=design_underpowered,
        n_draws_used=n_draws_used,
        mc_se=float(mc_se_val),
        n_draws_capped=bool(n_draws_capped),
        expression_source=expression_source,
    )
