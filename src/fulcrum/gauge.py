"""Closed-Form Spectral Heat-Trace Weights and Two-Stage Unconstrained Symmetric EB Compositional Gauge."""
from __future__ import annotations
import math
import numpy as np
from scipy.special import gammaln
from .quantize import _donor_leverage_mult


def compute_heat_trace_weights(
    gram_leaves: np.ndarray,
    leaf_masses: np.ndarray,
    n_eff_donor: float,
    C_leaf: np.ndarray | None = None,
    donor_counts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Dimension-free, repartition-invariant, strictly label-blind Spectral Heat-Trace weights:
      v_tilde_m(tau_comp) propto (1 - exp(-N_eff * w_m)) * (D_eff(m) / D) * (exp(-tau_comp * L))_{mm},
    where tau_comp = (tr(L) / tr(L^2)) * log(M) is the closed-form spectral relaxation time
    of the symmetric bipartite leaf Laplacian L = I - S, and D_eff(m) / D is generalized via
    _donor_leverage_mult(donor_counts) to min(1, (sum_d m_d p_dm)^2 / (D_m sum_d (m_d p_dm)^2))
    with D_m = (sum_d m_d)^2 / sum_d m_d^2 (strictly label-blind and bit-identical when all m_d == 1).
    """
    M = len(leaf_masses)
    if M <= 1:
        return np.ones(M, dtype=np.float64), np.zeros(M, dtype=np.float64), np.ones((M, M), dtype=np.float64), 1.0

    dm = np.maximum(np.sum(gram_leaves, axis=1), 1e-30)
    inv_sqrt = 1.0 / np.sqrt(dm)
    S = (inv_sqrt[:, None] * gram_leaves) * inv_sqrt[None, :]
    S = 0.5 * (S + S.T)
    eigvals_S, eigvecs = np.linalg.eigh(S)
    eigvals_L = np.clip(1.0 - eigvals_S, 0.0, 2.0)

    tr_L = float(np.sum(eigvals_L))
    tr_L2 = float(np.sum(eigvals_L * eigvals_L))
    tau_comp = (tr_L / tr_L2) * math.log(float(M)) if tr_L2 > 1e-12 else 1.0

    exp_ev = np.exp(-tau_comp * eigvals_L)
    diag_ht = (eigvecs * eigvecs) @ exp_ev
    # Smooth continuous Poisson support weight (1 - exp(-N_eff * w_m)): smoothly vanishes for dust leaves
    pois_w = 1.0 - np.exp(-np.maximum(n_eff_donor * leaf_masses, 0.0))

    # Strictly label-blind Kish donor-replication fraction weighted by _donor_leverage_mult(donor_counts):
    # uses x_dm = m_d * P_dm normalized by D_m = (sum m_d)^2 / sum(m_d^2) so a clipped single-cell
    # donor with P_dm = 1 cannot crush healthy multi-donor leaves; bit-identical when all m_d == 1.
    if C_leaf is not None and donor_counts is not None and C_leaf.shape[0] >= 2:
        m_d = _donor_leverage_mult(donor_counts)
        P_dm = np.maximum(C_leaf, 0.0) / np.maximum(donor_counts.astype(np.float64)[:, None], 1.0)
        if np.all(m_d == 1.0):
            D = float(C_leaf.shape[0])
            s1 = np.sum(P_dm, axis=0)
            s2 = np.sum(P_dm * P_dm, axis=0)
            donor_rep_w = np.zeros(M, dtype=np.float64)
            np.divide(s1 * s1, D * s2, out=donor_rep_w, where=(s2 > 1e-30))
        else:
            x_dm = m_d[:, None] * P_dm
            s1 = np.sum(x_dm, axis=0)
            s2 = np.sum(x_dm * x_dm, axis=0)
            m_sum = float(np.sum(m_d))
            d_m = (m_sum * m_sum) / max(float(np.sum(m_d * m_d)), 1e-30)
            donor_rep_w = np.zeros(M, dtype=np.float64)
            np.divide(s1 * s1, d_m * s2, out=donor_rep_w, where=(s2 > 1e-30))
            np.minimum(donor_rep_w, 1.0, out=donor_rep_w)
    else:
        donor_rep_w = np.ones(M, dtype=np.float64)

    v_tilde = np.maximum(diag_ht * pois_w * donor_rep_w, 0.0)
    s_v = float(np.sum(v_tilde))
    if s_v > 0.0:
        v_tilde /= s_v
    else:
        v_tilde = np.full(M, 1.0 / M, dtype=np.float64)
    return v_tilde, eigvals_L, eigvecs, float(tau_comp)


def _weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = weights[order]
    cw = np.cumsum(w_s)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(v_s[min(idx, len(v_s) - 1)])


def _weighted_median_interp(vals: np.ndarray, weights: np.ndarray) -> float:
    """Continuous, tie-order-invariant weighted quantile average over [0.5 - 1/(2*n_eff), 0.5 + 1/(2*n_eff)].

    Reduces to np.median for equal weights (odd and even n), tapers outlier weight smoothly as w -> 0,
    and avoids central-gap discontinuities when a tiny-weight donor sits between healthy values.
    """
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 0 or np.any(np.isnan(v)) or np.any(np.isnan(w)):
        return float("nan")
    pos = w > 0.0
    if not np.any(pos):
        return float(np.median(v))
    v = v[pos]
    w = w[pos]
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cw = np.concatenate(([0.0], np.cumsum(w_s)))
    w_sum = float(cw[-1])
    cw /= w_sum
    h = 0.5 * float(np.sum(w_s * w_s)) / (w_sum * w_sum)
    ov = np.maximum(np.minimum(cw[1:], 0.5 + h) - np.maximum(cw[:-1], 0.5 - h), 0.0)
    return float((ov @ v_s) / float(np.sum(ov)))


def _nb2_deviance(c: np.ndarray, mu: np.ndarray, bio_cv2: float, phi_d: float) -> np.ndarray:
    """Scaled NB2 deviance (reduces smoothly to quasi-Poisson deviance as bio_cv2 -> 0; diverges at c=0, mu>>0)."""
    mu_s = np.maximum(mu, 1e-12)
    c_s = np.maximum(c, 0.0)
    term1 = np.where(c_s > 0.0, c_s * np.log(np.maximum(c_s, 1e-30) / mu_s), 0.0)
    if bio_cv2 <= 1e-8:
        dev = 2.0 * (term1 - (c_s - mu_s))
    else:
        k = 1.0 / bio_cv2
        dev = 2.0 * (term1 - (c_s + k) * np.log((c_s + k) / (mu_s + k)))
    return np.maximum(dev, 0.0) / max(phi_d, 1.0)


def stage1_cauchy_donor_offsets(
    C_leaf: np.ndarray,
    donor_counts: np.ndarray,
    leaf_masses: np.ndarray,
    v_tilde: np.ndarray,
    batch_strata: np.ndarray | None = None,
) -> np.ndarray:
    """
    Strictly label-blind, stratum-anchored Stage-1 v_tilde-weighted Cauchy donor offsets log(N_d^eff).
    When batch_strata is provided, each donor is anchored against its own nuisance-stratum donor-balanced
    leaf baseline restricted to stratum-active leaves, eliminating structural-zero inflation across tissues/species.
    """
    D, M = C_leaf.shape
    N_d = donor_counts.astype(np.float64)
    if M <= 1:
        return np.log(np.maximum(N_d, 1.0))

    m_d = _donor_leverage_mult(donor_counts)
    all_unif = bool(np.all(m_d == 1.0))
    w_base = v_tilde / max(float(np.sum(v_tilde)), 1e-12)
    P_dm = np.maximum(C_leaf, 0.0) / np.maximum(N_d[:, None], 1.0)

    stratum_omega: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if batch_strata is not None:
        for s_val in np.unique(batch_strata):
            si = int(s_val)
            d_in = np.where(batch_strata == s_val)[0]
            if len(d_in) >= 2:
                if all_unif:
                    om_s = np.mean(P_dm[d_in], axis=0)
                else:
                    ms = m_d[d_in]
                    om_s = (ms / max(float(np.sum(ms)), 1e-30)) @ P_dm[d_in]
                om_sum = float(np.sum(om_s))
                if om_sum > 1e-12:
                    om_s /= om_sum
                    act_s = (om_s > 1e-12) & (w_base > 0.0)
                    if np.any(act_s):
                        w_s = w_base[act_s]
                        w_s = w_s / max(float(np.sum(w_s)), 1e-12)
                        stratum_omega[si] = (act_s, om_s[act_s], w_s)

    act_glob = (leaf_masses > 1e-12) & (w_base > 0.0)
    w_glob = w_base[act_glob] / max(float(np.sum(w_base[act_glob])), 1e-12) if np.any(act_glob) else w_base
    om_glob = leaf_masses[act_glob] if np.any(act_glob) else leaf_masses

    s_hat = np.zeros(D, dtype=np.float64)
    for d in range(D):
        if batch_strata is not None and int(batch_strata[d]) in stratum_omega:
            act_d, om_d, w_d = stratum_omega[int(batch_strata[d])]
            c_d = C_leaf[d, act_d]
        elif np.any(act_glob):
            om_d, w_d = om_glob, w_glob
            c_d = C_leaf[d, act_glob]
        else:
            om_d, w_d = leaf_masses, w_base
            c_d = C_leaf[d]

        pos = (c_d > 0.5) & (om_d > 1e-12) & (w_d > 0.0)
        if np.any(pos):
            lr_init = np.log(c_d[pos] / (N_d[d] * om_d[pos]))
            s = _weighted_median(lr_init, w_d[pos])
        else:
            s = 0.0
        for _ in range(30):
            mu = np.maximum(N_d[d] * om_d * np.exp(np.clip(s, -6.0, 6.0)), 1e-8)
            r = c_d - mu
            r2_std = (r * r) / mu
            phi_d = max(_weighted_median(r2_std, w_d) / 0.4549364, 1.0)
            log_ratio_d = np.log((c_d + 0.5) / (mu + 0.5))
            mad_d = _weighted_median(np.abs(log_ratio_d), w_d) * 1.4826
            bio_cv2 = mad_d * mad_d
            var_d = phi_d * mu + bio_cv2 * (mu * mu)
            z2 = _nb2_deviance(c_d, mu, bio_cv2, phi_d)
            wt = w_d / (1.0 + z2)
            grad = float(np.sum(wt * (r * mu / np.maximum(var_d, 1e-8))))
            hess = float(np.sum(wt * (mu * mu / np.maximum(var_d, 1e-8))))
            step = float(np.clip(grad / max(hess, 1e-12), -1.0, 1.0))
            s = float(np.clip(s + step, -6.0, 6.0))
            if abs(step) < 1e-7:
                break
        s_hat[d] = s

    if batch_strata is not None and len(stratum_omega) > 0:
        for s_val in np.unique(batch_strata):
            d_in = np.where(batch_strata == s_val)[0]
            if len(d_in) >= 2:
                ms = m_d[d_in]
                if all_unif or np.all(ms == ms[0]):
                    s_hat[d_in] -= float(np.median(s_hat[d_in]))
                else:
                    s_hat[d_in] -= _weighted_median_interp(s_hat[d_in], ms)
    else:
        if all_unif or np.all(m_d == m_d[0]):
            s_hat -= float(np.median(s_hat))
        else:
            s_hat -= _weighted_median_interp(s_hat, m_d)
    return np.log(np.maximum(N_d, 1.0)) + s_hat


def _cauchy_mode_batch(beta: np.ndarray, se: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectorized v_tilde-weighted Cauchy MLE for Stage-2 compositional shift across (B, M) with weighted-median init."""
    B, M = beta.shape
    if M == 0:
        return np.zeros(B, dtype=np.float64)
    se2 = se * se
    se_med = np.median(se, axis=1, keepdims=True)
    scale2 = np.maximum(np.maximum(se2, 0.25 * se_med * se_med), 1e-30)

    # Vectorized weighted median initialization per row (immune to non-convex mean-init local minima!)
    order = np.argsort(beta, axis=1)
    b_s = np.take_along_axis(beta, order, axis=1)
    w_s = w[order]
    cw = np.cumsum(w_s, axis=1)
    half = 0.5 * cw[:, -1:]
    med_idx = np.clip(np.sum(cw < half, axis=1), 0, M - 1)
    c = -b_s[np.arange(B), med_idx]  # (B,)

    for _ in range(25):
        x = beta + c[:, None]
        wt = w[None, :] / (scale2 + x * x)
        c_new = c - np.sum(wt * x, axis=1) / np.maximum(np.sum(wt, axis=1), 1e-30)
        if float(np.max(np.abs(c_new - c))) < 1e-7:
            c = c_new
            break
        c = c_new
    return c


def _multivariate_cauchy_mode_residual_batch(
    Info_phi: np.ndarray,      # (B, M, r_q, r_q): T_w^T T_w / phi_post
    Tf_phi: np.ndarray,        # (B, M, r_q): T_w^T f0 / phi_post
    f0_norm2_phi: np.ndarray,  # (B, M): ||f0||^2 / phi_post
    w: np.ndarray,             # (M,)
    q_dof: float | None = None,
) -> np.ndarray:
    """Active-masked O(q)-equivariant residual-form multivariate Cauchy MLE (B, r_q).

    Initializes with zero iteration cap from the exact O(q)-equivariant symmetric weighted median
    along the H0-whitened principal axes of the per-leaf estimates (rank-based 50% breakdown with
    zero internal-scatter bias and exact eigenvector sign-flip invariance), then polishes in exact
    residual form without inverting Info_mat.
    """
    B, M, r_q, _ = Info_phi.shape
    if M == 0 or r_q == 0:
        return np.zeros((B, r_q), dtype=np.float64)
    q_eff = float(r_q) if q_dof is None else float(q_dof)
    w_n = w / max(float(np.sum(w)), 1e-12)
    eye_q = np.eye(r_q, dtype=np.float64)[None, :, :]

    # 1. Zero-iteration O(q)-equivariant H0-whitened principal-axis weighted median start (50% rank breakdown)
    H0 = np.einsum("m,bmjk->bjk", w_n, Info_phi, optimize=True)
    tr0 = np.maximum(np.trace(H0, axis1=1, axis2=2) / float(r_q), 1e-12)
    H0_sym = 0.5 * (H0 + np.swapaxes(H0, 1, 2)) + (1e-12 * tr0)[:, None, None] * eye_q
    eval_h, evec_h = np.linalg.eigh(H0_sym)
    eval_h = np.maximum(eval_h, 1e-15 * tr0[:, None])
    sqrt_h = np.sqrt(eval_h)
    inv_sqrt_h = 1.0 / sqrt_h

    tr_m = np.maximum(np.trace(Info_phi, axis1=2, axis2=3) / float(r_q), 1e-12)
    b_leaf = np.linalg.solve(
        Info_phi + (1e-8 * tr_m)[:, :, None, None] * eye_q[:, None, :, :],
        Tf_phi[:, :, :, None],
    )[:, :, :, 0]
    u = np.einsum("bmj,bjk,bk->bmk", b_leaf, evec_h, sqrt_h, optimize=True)
    u_mean = np.einsum("m,bmj->bj", w_n, u, optimize=True)
    uc = u - u_mean[:, None, :]
    cov_u = np.einsum("m,bmj,bmk->bjk", w_n, uc, uc, optimize=True)
    _, V = np.linalg.eigh(0.5 * (cov_u + np.swapaxes(cov_u, 1, 2)))
    proj = np.einsum("bmj,bjk->bmk", u, V, optimize=True)

    # Exact symmetric midpoint weighted median along each principal axis (strictly odd under sign flip v -> -v)
    ord_p = np.argsort(proj, axis=1)
    p_sorted = np.take_along_axis(proj, ord_p, axis=1)
    w_sorted = w_n[ord_p]
    cs_fwd = np.cumsum(w_sorted, axis=1)
    cs_rev = np.cumsum(w_sorted[:, ::-1, :], axis=1)[:, ::-1, :]
    i_lo = np.argmax(cs_fwd >= 0.5, axis=1)
    i_hi = (M - 1) - np.argmax(cs_rev[:, ::-1, :] >= 0.5, axis=1)
    med_p = 0.5 * (
        np.take_along_axis(p_sorted, i_lo[:, None, :], axis=1)[:, 0, :]
        + np.take_along_axis(p_sorted, i_hi[:, None, :], axis=1)[:, 0, :]
    )
    u_med = np.einsum("bjk,bk->bj", V, med_p, optimize=True)
    c = -np.einsum("bjk,bk,bk->bj", evec_h, inv_sqrt_h, u_med, optimize=True)

    # 2. Active-masked O(q)-equivariant residual-form Cauchy IRLS polish (100-step ceiling, tol=1e-12)
    active = np.ones(B, dtype=bool)
    for _ in range(100):
        ia = np.flatnonzero(active)
        if ia.size == 0:
            break
        ca = c[ia]
        Info_a = Info_phi[ia]
        Tf_a = Tf_phi[ia]
        f02_a = f0_norm2_phi[ia]
        Ic = np.einsum("bmjk,bk->bmj", Info_a, ca, optimize=True)
        d2 = np.maximum(
            f02_a
            + 2.0 * np.einsum("bmj,bj->bm", Tf_a, ca, optimize=True)
            + np.einsum("bmj,bj->bm", Ic, ca, optimize=True),
            0.0,
        )
        wt = w_n[None, :] * ((q_eff + 1.0) / (1.0 + d2))
        H = np.einsum("bm,bmjk->bjk", wt, Info_a, optimize=True)
        tr_h = np.maximum(np.trace(H, axis1=1, axis2=2) / float(r_q), 1e-12)
        rhs = -np.einsum("bm,bmj->bj", wt, Tf_a + Ic, optimize=True)
        step = np.linalg.solve(H + (1e-15 * tr_h)[:, None, None] * eye_q, rhs[:, :, None])[:, :, 0]
        ca_new = ca + step
        c[ia] = ca_new
        done = np.max(np.abs(step), axis=1) < 1e-12 * np.maximum(1.0, np.max(np.abs(ca_new), axis=1))
        if np.any(done):
            active[ia[done]] = False
    return c


def stage2_asymmetric_eb_gauge_batch(
    beta: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    v_tilde: np.ndarray,
    n_em: int = 25,
    return_resp: bool = False,
):
    """
    Row-independent Stage-2 Compositional Gauge & Sign-Preserving Symmetric EB Posterior Mean:
      1. Exact v_tilde-weighted Cauchy/Lorentzian mode MLE c_hat (strictly identifiable without any
         hard pi_0 >= 0.5 majority clamp, and immune to slab-absorption location drift).
      2. Unconstrained convex Empirical Bayes symmetric normal scale-mixture EM (Stephens 2017 ash,
         1 point mass + 10 zero-centered normal slabs) at x = beta + c_hat:
         guarantees exact sign preservation (sign(EB) == sign(x) for every leaf) and exact
         expansion-vs-depletion shrinkage symmetry.
    """
    beta = np.asarray(beta, dtype=np.float64)
    se = np.maximum(np.asarray(se, dtype=np.float64), 1e-8)
    squeeze = beta.ndim == 1
    if squeeze:
        beta = beta[None, :]
        se = se[None, :]
    B, M = beta.shape
    df = np.broadcast_to(np.maximum(np.asarray(df, dtype=np.float64), 2.0), (M,))
    if M == 0:
        z = np.zeros(B, dtype=np.float64)
        o = np.ones(B, dtype=np.float64)
        pm = np.zeros((B, 0), dtype=np.float64)
        rn = np.ones((B, 0), dtype=np.float64)
        if return_resp:
            return (float(z[0]), float(o[0]), pm[0], rn[0]) if squeeze else (z, o, pm, rn)
        return (float(z[0]), float(o[0]), pm[0]) if squeeze else (z, o, pm)

    w = v_tilde / max(float(np.sum(v_tilde)), 1e-12)
    c_opt = _cauchy_mode_batch(beta, se, w)  # (B,)

    x = beta + c_opt[:, None]  # (B, M)
    se_med = np.maximum(np.median(se, axis=1), 1e-4)
    max_abs = np.max(np.abs(x), axis=1)
    n_grid = 10
    exps = np.arange(n_grid, dtype=np.float64)
    s_lo = 2.0 * se_med
    s_hi = np.maximum(4.0 * se_med, max_abs)
    sigmas = s_lo[:, None] * ((s_hi / s_lo)[:, None] ** (exps[None, :] / max(n_grid - 1, 1)))

    t_log_const = gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * np.log(df * np.pi)
    t_exp = -0.5 * (df + 1.0)
    inv_se2 = 1.0 / (se * se)
    inv_df_se2 = inv_se2 / df[None, :]
    log_se = np.log(se)

    se2_3 = (se * se)[:, :, None]
    sig2_3 = (sigmas * sigmas)[:, None, :]
    tot_var_g = se2_3 + sig2_3
    n_comp = 1 + n_grid

    f0 = np.exp(t_log_const[None, :] - log_se + t_exp[None, :] * np.log1p((x * x) * inv_df_se2))
    z2_g = (x[:, :, None] ** 2) / tot_var_g
    fk = np.exp(-0.5 * np.minimum(z2_g, 700.0)) / np.sqrt(2.0 * math.pi * tot_var_g)

    F = np.empty((B, M, n_comp), dtype=np.float64)
    F[:, :, 0] = np.maximum(f0, 1e-300)
    F[:, :, 1:] = np.maximum(fk, 1e-300)

    pi = np.full((B, n_comp), 0.5 / n_grid, dtype=np.float64)
    pi[:, 0] = 0.5
    for _ in range(n_em):
        mix = np.einsum("bmk,bk->bm", F, pi)
        inv_mix = 1.0 / np.maximum(mix, 1e-300)
        resp_w = (F * pi[:, None, :]) * (inv_mix * w[None, :])[:, :, None]
        pi = np.maximum(np.sum(resp_w, axis=1), 1e-12)
        pi /= np.sum(pi, axis=1, keepdims=True)

    mix = np.einsum("bmk,bk->bm", F, pi)
    resp = (F * pi[:, None, :]) / np.maximum(mix[:, :, None], 1e-300)
    shrink_g = sig2_3 / tot_var_g
    eb_post = x * np.sum(resp[:, :, 1:] * shrink_g, axis=2)
    pi0_opt = pi[:, 0]
    resp_null = np.clip(resp[:, :, 0], 0.0, 1.0)
    if return_resp:
        if squeeze:
            return float(c_opt[0]), float(pi0_opt[0]), eb_post[0], resp_null[0]
        return c_opt, pi0_opt, eb_post, resp_null
    if squeeze:
        return float(c_opt[0]), float(pi0_opt[0]), eb_post[0]
    return c_opt, pi0_opt, eb_post


def assess_gauge_ambiguity(
    beta: np.ndarray,
    se: np.ndarray,
    v_tilde: np.ndarray,
    c_opt: float,
    ref_support: np.ndarray,
) -> tuple[float, float | None]:
    """
    Assess compositional reference gauge identifiability from proportions alone.

    Returns:
      - reference_weight_share: normalized spectral heat-trace gauge weight supporting
        the chosen reference mode: sum_m w_m * ref_support_m.
      - alt_reference_lfc_shift: alternative reference shift in log2 units (c_alt - c_opt) / ln(2)
        computed via the same weighted Cauchy mode on residual non-reference weight
        w_m * (1 - ref_support_m) whenever reference_weight_share < 0.5 (0.5 is the exact
        breakdown point of a weighted median), else None.
    """
    b = np.asarray(beta, dtype=np.float64)
    s = np.maximum(np.asarray(se, dtype=np.float64), 1e-8)
    M = len(b)
    if M <= 1:
        return 1.0, None
    w = np.asarray(v_tilde, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return 1.0, None
    w = w / w_sum
    rs = np.clip(np.asarray(ref_support, dtype=np.float64), 0.0, 1.0)
    ref_share = float(np.clip(np.sum(w * rs), 0.0, 1.0))
    # 0.5 is the exact breakdown point of a weighted median: when less than half the gauge weight
    # supports the chosen reference mode, proportions alone cannot distinguish majority expansion
    # from minority depletion, so we report the competing Cauchy mode on the residual weight.
    if ref_share < 0.5:
        w_alt = w * np.maximum(1.0 - rs, 0.0)
        w_alt_sum = float(np.sum(w_alt))
        if w_alt_sum > 1e-12:
            c_alt = float(_cauchy_mode_batch(b[None, :], s[None, :], w_alt / w_alt_sum)[0])
            return ref_share, float((c_alt - float(c_opt)) / math.log(2.0))
    return ref_share, None



def stage2_omnibus_eb_vec(
    Q_draw: np.ndarray,        # (D, r_q): shared orthonormal contrast basis across all M leaves
    r_final: np.ndarray,       # (D, M): f0 + T_w @ c_q = sqrt(W0) * delta_eta
    W0: np.ndarray,            # (D, M): null GLMM weights
    phi_post: np.ndarray,      # (M,)
    v_tilde: np.ndarray,       # (M,)
    q_dof: float,
    n_em: int = 25,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact O(q)-equivariant, inverse-free (cond=1) isotropic EB shrinkage for multi-DoF omnibus contrasts.

    Projects the weighted RMS log-fold residual r_final / sqrt(sum_d W0) onto the shared orthonormal
    contrast basis Q_draw (M, r_q), fits an O(q)-invariant radial scale mixture (1 point mass + 10
    isotropic Gaussian slabs) purely from Mahalanobis energy Q_m = ||r_final||^2 / phi_post and
    effective sampling variance se2_m = phi_post / sum_d W0, and returns (beta_eb_vec, resp_null, pi0).
    Zero matrix inversion -> cond=1.0, shrunk root-mean-square log2 deviation across samples, O(q) invariance to <= 1e-13.
    """
    D_n, r_q = Q_draw.shape
    M = r_final.shape[1]
    if M == 0 or r_q == 0 or D_n == 0:
        return np.zeros((M, r_q), dtype=np.float64), np.ones(M, dtype=np.float64), 1.0

    w_sum = np.maximum(np.sum(W0, axis=0), 1e-12)  # (M,)
    # Shared-basis RMS log-fold shift vector: u_m = Q_draw^T (r_final_m / sqrt(sum_d W0_dm))
    u_vec = (r_final / np.sqrt(w_sum)[None, :]).T @ Q_draw  # (M, r_q), cond = 1.0!

    inv_phi = 1.0 / np.maximum(phi_post, 1e-8)
    Q_m = np.maximum(np.sum(r_final * r_final, axis=0) * inv_phi, 0.0)  # (M,)
    se2_m = np.maximum(phi_post / w_sum, 1e-12)  # (M,)
    u_norm2 = np.maximum(np.sum(u_vec * u_vec, axis=1), 0.0)
    se_med = max(float(np.median(np.sqrt(se2_m))), 1e-4)
    max_norm = max(float(np.sqrt(np.max(u_norm2))), 4.0 * se_med)

    n_grid = 10
    s_lo = 2.0 * se_med
    s_hi = max(4.0 * se_med, max_norm)
    sig2 = (s_lo * ((s_hi / s_lo) ** (np.arange(n_grid, dtype=np.float64) / max(n_grid - 1, 1)))) ** 2

    ratio = se2_m[:, None] / (se2_m[:, None] + sig2[None, :])  # (M, G)
    log_lik = np.empty((M, 1 + n_grid), dtype=np.float64)
    log_lik[:, 0] = -0.5 * Q_m
    log_lik[:, 1:] = 0.5 * float(q_dof) * np.log(np.maximum(ratio, 1e-30)) - 0.5 * Q_m[:, None] * ratio

    w = v_tilde / max(float(np.sum(v_tilde)), 1e-12)
    pi = np.full(1 + n_grid, 0.5 / n_grid, dtype=np.float64)
    pi[0] = 0.5
    for _ in range(n_em):
        lp = log_lik + np.log(np.maximum(pi, 1e-30))[None, :]
        mx = np.max(lp, axis=1, keepdims=True)
        ex = np.exp(lp - mx)
        resp = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-30)
        pi = np.maximum(w @ resp, 1e-12)
        pi /= np.sum(pi)

    lp = log_lik + np.log(np.maximum(pi, 1e-30))[None, :]
    mx = np.max(lp, axis=1, keepdims=True)
    ex = np.exp(lp - mx)
    resp = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-30)
    resp_null = resp[:, 0]
    shrink = np.sum(resp[:, 1:] * (1.0 - ratio), axis=1)
    beta_eb_vec = shrink[:, None] * u_vec
    return beta_eb_vec, resp_null, float(pi[0])
