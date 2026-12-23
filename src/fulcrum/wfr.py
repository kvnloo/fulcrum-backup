"""Smooth Global Leave-One-Sample-Out Macro-WFR Pullback with Exact Trace James-Stein Shrinkage (CPU/CUDA)."""
from __future__ import annotations
import math
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from .quantize import QuantizedManifold, _donor_leverage_mult, _resolve_torch_device
from .gauge import _weighted_median_interp


def _collect_stats_cuda(
    Z32: np.ndarray,
    donor_codes: np.ndarray,
    cell_macro: np.ndarray,
    D: int,
    M_macro: int,
    torch_dev,
    donor_mult: np.ndarray | None = None,
):
    """Exact GPU scatter_add for (D, M_macro) counts, sums, and within-donor macro trace variances."""
    import torch
    N, K = Z32.shape
    DM = D * M_macro
    counts = torch.zeros(DM, dtype=torch.int64, device=torch_dev)
    sums = torch.zeros((DM, K), dtype=torch.float64, device=torch_dev)
    chunk = 262144
    with torch.no_grad():
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            Zc = torch.as_tensor(Z32[s:e], dtype=torch.float64, device=torch_dev)
            dc = torch.as_tensor(donor_codes[s:e], dtype=torch.long, device=torch_dev)
            mc = torch.as_tensor(cell_macro[s:e], dtype=torch.long, device=torch_dev)
            gid = dc * M_macro + mc
            counts.scatter_add_(0, gid, torch.ones_like(gid, dtype=torch.int64))
            sums.index_add_(0, gid, Zc)

        means = sums / torch.clamp(counts.unsqueeze(1).to(torch.float64), min=1.0)
        donor_tot = counts.view(D, M_macro).sum(dim=1, keepdim=True).clamp(min=1).to(torch.float64)
        w_dm = (counts.view(D, M_macro).to(torch.float64) / donor_tot) / torch.clamp(counts.view(D, M_macro).to(torch.float64) - 1.0, min=1.0)
        if donor_mult is not None:
            m_t = torch.as_tensor(donor_mult, dtype=torch.float64, device=torch_dev).unsqueeze(1)
            w_dm = w_dm * m_t
        w_dm = torch.where(counts.view(D, M_macro) >= 2, w_dm, torch.zeros_like(w_dm)).view(DM)

        # We only need tr(Sigma_c) = sum_i w_i ||z_i - mu||^2 (O(N K), ZERO K x K matrix!)
        tr_sums = torch.zeros(M_macro, dtype=torch.float64, device=torch_dev)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            Zc = torch.as_tensor(Z32[s:e], dtype=torch.float64, device=torch_dev)
            dc = torch.as_tensor(donor_codes[s:e], dtype=torch.long, device=torch_dev)
            mc = torch.as_tensor(cell_macro[s:e], dtype=torch.long, device=torch_dev)
            gid = dc * M_macro + mc
            Xc = Zc - means[gid]
            r2 = torch.sum(Xc * Xc, dim=1) * w_dm[gid]
            tr_sums.scatter_add_(0, mc, r2)

    return counts.view(D, M_macro).cpu().numpy(), sums.view(D, M_macro, K).cpu().numpy(), tr_sums.cpu().numpy()


def normal_bundle_macro_wfr_pullback(
    Z: np.ndarray,
    qm: QuantizedManifold,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
    batch_strata: np.ndarray | None = None,
    sample_blocks: np.ndarray | None = None,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth Global Leave-One-Sample-Out Macro-WFR Pullback:
      - Aligns each sample d against the leave-one-sample-out barycenter ref_C^{(-d)} across all
        other samples via converged log-domain KL-UOT Sinkhorn (aligning both nuisance batch effects
        and condition-induced embedding shifts while leaving distant species / de novo births unmatched).
      - Applies exact multivariate positive-part James-Stein shrinkage:
          w_JS = (1 - nu_j) * max(0, 1 - (loo_scale * tr(Sigma_c) / n_dc) / ||v_disp||^2)
      - Pure GPU scatter_add for O(N K) 10M-cell throughput (exact same math!).
    """
    N, K = Z.shape
    D = len(qm.donor_names)
    M = len(qm.leaf_masses)
    if M < 2 or D < 2:
        return Z, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)

    m_d = _donor_leverage_mult(qm.donor_counts)
    all_unif = bool(np.all(m_d == 1.0))

    R_comp = float(np.sum(np.exp(-tau_comp * eigvals_L)))
    M_macro = int(np.clip(round(R_comp), 2, M))

    if M_macro < M:
        Z_spec = eigvecs_L * np.exp(-0.5 * tau_comp * eigvals_L)[None, :]
        Z_spec = Z_spec / np.maximum(np.linalg.norm(Z_spec, axis=1, keepdims=True), 1e-12)
        Z_link = linkage(pdist(Z_spec), method="ward")
        leaf_macro = fcluster(Z_link, t=M_macro, criterion="maxclust") - 1
    else:
        leaf_macro = np.arange(M, dtype=np.int32)
        M_macro = M

    cell_macro = leaf_macro[qm.cell_leaf_hard]
    Z32 = np.asarray(Z, dtype=np.float32)
    torch_dev = _resolve_torch_device(device) if (device == "cuda" or N >= 50000) else None

    if torch_dev is not None:
        dm_counts, dm_sums, tr_sums = _collect_stats_cuda(
            Z32, qm.donor_codes, cell_macro, D, M_macro, torch_dev, donor_mult=None if all_unif else m_d
        )
    else:
        dm_counts = np.zeros((D, M_macro), dtype=np.int64)
        dm_sums = np.zeros((D, M_macro, K), dtype=np.float64)
        tr_sums = np.zeros(M_macro, dtype=np.float64)
        d_order = np.argsort(qm.donor_codes, kind="mergesort")
        d_sorted = qm.donor_codes[d_order]
        d_starts = np.searchsorted(d_sorted, np.arange(D), side="left")
        d_ends = np.searchsorted(d_sorted, np.arange(D), side="right")
        for d in range(D):
            s_i, e_i = int(d_starts[d]), int(d_ends[d])
            nd = e_i - s_i
            if nd == 0:
                continue
            idx_d = d_order[s_i:e_i]
            cm_d = cell_macro[idx_d]
            counts_c = np.bincount(cm_d, minlength=M_macro)
            nz_c = np.where(counts_c > 0)[0]
            ord_c = np.argsort(cm_d, kind="mergesort")
            cm_s = cm_d[ord_c]
            idx_s = idx_d[ord_c]
            c_starts = np.searchsorted(cm_s, nz_c, side="left")
            c_ends = np.searchsorted(cm_s, nz_c, side="right")
            for k_idx, c in enumerate(nz_c):
                cs, ce = int(c_starts[k_idx]), int(c_ends[k_idx])
                nc = ce - cs
                Zc = Z[idx_s[cs:ce]].astype(np.float64, copy=False)
                s_z = np.sum(Zc, axis=0)
                ci = int(c)
                dm_counts[d, ci] = nc
                dm_sums[d, ci] = s_z
                if nc >= 2:
                    mu_c = s_z / float(nc)
                    Xc = Zc - mu_c
                    w_tr = (float(nc) / float(nd)) * (float(np.sum(Xc * Xc)) / float(nc - 1))
                    tr_sums[ci] += w_tr if all_unif else (m_d[d] * w_tr)

    donor_totals = np.maximum(np.sum(dm_counts, axis=1), 1).astype(np.float64)
    if all_unif:
        w_sums = np.sum(np.where(dm_counts >= 2, dm_counts / donor_totals[:, None], 0.0), axis=0)
    else:
        w_sums = np.sum(np.where(dm_counts >= 2, m_d[:, None] * (dm_counts / donor_totals[:, None]), 0.0), axis=0)

    # O(D * M_macro) per-macro-cluster local nearest-neighbor Voronoi radii (replaces O(D * M_macro^2) global list!)
    donor_ids: dict[int, np.ndarray] = {}
    donor_counts_mc: dict[int, np.ndarray] = {}
    orig_cents = np.zeros((D, M_macro, K), dtype=np.float64)
    nn_mat = np.full((D, M_macro), np.nan, dtype=np.float32)

    # Label-blind donor-profile cosine co-occurrence S_co (M_macro, M_macro) in [0, 1]:
    # ~1 for coexisting sister cell types, ~0 for condition-exclusive split states sharing only tail cells.
    w_d_norm_co = (1.0 / donor_totals) if all_unif else (m_d / donor_totals)
    P_mc = dm_counts * w_d_norm_co[:, None]
    p_norms = np.maximum(np.linalg.norm(P_mc, axis=0, keepdims=True), 1e-12)
    P_mc_u = P_mc / p_norms
    S_co2 = np.maximum((P_mc_u.T @ P_mc_u) ** 2, 1e-6)

    for d in range(D):
        nz_c = np.where(dm_counts[d] > 0)[0]
        if len(nz_c) == 0:
            continue
        ncs = dm_counts[d, nz_c]
        cents = dm_sums[d, nz_c] / ncs[:, None].astype(np.float64)
        orig_cents[d, nz_c] = cents
        if len(nz_c) >= 2:
            c2 = np.sum(cents * cents, axis=1)
            d2_loc = np.maximum(c2[:, None] + c2[None, :] - 2.0 * (cents @ cents.T), 0.0)
            d_loc = np.sqrt(d2_loc)
            np.fill_diagonal(d_loc, np.inf)
            # Pick the nearest coexisting neighbor (minimizing d_jk / S_co^2), keeping its true Euclidean distance d_jk
            s_sub = S_co2[np.ix_(nz_c, nz_c)]
            nn_idx = np.argmin(d_loc / s_sub, axis=1)
            nn_d = d_loc[np.arange(len(nz_c)), nn_idx]
            nn_d = np.where((nn_d > 1e-8) & np.isfinite(nn_d), nn_d, np.nan)
            nn_mat[d, nz_c] = nn_d.astype(np.float32)
        donor_ids[d] = nz_c.astype(np.int32)
        donor_counts_mc[d] = ncs

    finite_nn = nn_mat[np.isfinite(nn_mat)]
    if len(finite_nn) == 0:
        return Z, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)

    global_iso = max(float(np.median(qm.leaf_iso_vars)), 1e-12)
    pooled_tr = np.where(w_sums > 1e-12, tr_sums / np.maximum(w_sums, 1e-12), K * global_iso)

    fin_mask = np.isfinite(nn_mat)
    d_nn_global = float(np.median(finite_nn)) if all_unif else _weighted_median_interp(
        nn_mat[fin_mask].astype(np.float64), np.broadcast_to(m_d[:, None], nn_mat.shape)[fin_mask]
    )
    r_cut_vec = np.empty(M_macro, dtype=np.float64)
    for c in range(M_macro):
        col = nn_mat[:, c]
        fin = np.isfinite(col)
        if np.any(fin):
            if all_unif:
                r_cut_vec[c] = 0.5 * float(np.median(col[fin]))
            else:
                ms_c = m_d[fin]
                r_cut_vec[c] = 0.5 * (
                    float(np.median(col[fin])) if np.all(ms_c == ms_c[0]) else _weighted_median_interp(col[fin].astype(np.float64), ms_c)
                )
        else:
            r_cut_vec[c] = 0.5 * d_nn_global
    tau_vec = np.maximum(r_cut_vec * r_cut_vec, 1e-12)
    eps_vec = np.maximum(global_iso, 0.05 * tau_vec)
    rho_vec = tau_vec / (tau_vec + eps_vec)

    # Precompute block and stratum index structures for O(D) LOO barycenter updates
    dm_cnts_w = P_mc
    tot_m_sum = np.sum(dm_cnts_w, axis=0)
    tot_md = float(np.sum(m_d))

    blk_ids = np.arange(D, dtype=np.int64) if sample_blocks is None else np.asarray(sample_blocks)
    uniq_blks, blk_inv = np.unique(blk_ids, return_inverse=True)
    n_blks = len(uniq_blks)
    blk_m_sum = np.zeros((n_blks, M_macro), dtype=np.float64)
    blk_size = np.bincount(blk_inv, minlength=n_blks)
    blk_md = np.bincount(blk_inv, weights=m_d, minlength=n_blks)
    np.add.at(blk_m_sum, blk_inv, dm_cnts_w)

    stratum_donors: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    stratum_blk_donors: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    stratum_md: dict[int, float] = {}
    stratum_blk_md: dict[tuple[int, int], float] = {}
    if batch_strata is not None:
        for s_val in np.unique(batch_strata):
            si = int(s_val)
            d_in_s = np.where(batch_strata == s_val)[0]
            s_blks = np.unique(blk_inv[d_in_s])
            if len(s_blks) >= 2:
                stratum_donors[si] = (d_in_s, np.sum(dm_cnts_w[d_in_s], axis=0))
                stratum_md[si] = float(np.sum(m_d[d_in_s]))
                if sample_blocks is not None:
                    for bi in s_blks:
                        d_sb = d_in_s[blk_inv[d_in_s] == bi]
                        stratum_blk_donors[(si, int(bi))] = (d_sb, np.sum(dm_cnts_w[d_sb], axis=0))
                        stratum_blk_md[(si, int(bi))] = float(np.sum(m_d[d_sb]))

    # Single exact LOO barycenter WFR pullback with true compositional marginals (a_w, ref_w)
    # and local Voronoi-scale entropic kernel (O(D * M_macro) memory).
    cur_sums_w = orig_cents * dm_cnts_w[:, :, None]
    tot_c_sum = np.sum(cur_sums_w, axis=0)
    blk_c_sum = np.zeros((n_blks, M_macro, K), dtype=np.float64)
    np.add.at(blk_c_sum, blk_inv, cur_sums_w)
    stratum_c_sum = {si: np.sum(cur_sums_w[d_in_s], axis=0) for si, (d_in_s, _) in stratum_donors.items()}
    stratum_blk_c_sum = {key: np.sum(cur_sums_w[d_sb], axis=0) for key, (d_sb, _) in stratum_blk_donors.items()}

    pulls_dm = np.zeros((D, M_macro, K), dtype=np.float32)
    birth_dm = np.zeros((D, M_macro), dtype=np.float64)
    ndisp_dm = np.zeros((D, M_macro), dtype=np.float64)

    for d in range(D):
        if d not in donor_ids or len(donor_ids[d]) == 0:
            continue
        pres_ids = donor_ids[d]
        ncs_d = donor_counts_mc[d]
        A_C = orig_cents[d, pres_ids]
        a_w = ncs_d.astype(np.float64) / max(float(np.sum(ncs_d)), 1e-12)
        J = len(pres_ids)
        bi = int(blk_inv[d])

        if batch_strata is not None and int(batch_strata[d]) in stratum_donors:
            si = int(batch_strata[d])
            d_in_s, sm_tot = stratum_donors[si]
            sc_tot = stratum_c_sum[si]
            n_s = len(d_in_s)
            sm_d = stratum_md[si]
            if sample_blocks is not None:
                d_sb, sb_m = stratum_blk_donors[(si, bi)]
                oc_sum = sc_tot - stratum_blk_c_sum[(si, bi)]
                om_sum = np.maximum(sm_tot - sb_m, 0.0)
                if all_unif:
                    loo_scale = float(max(n_s - len(d_sb), 1)) / float(n_s)
                else:
                    loo_scale = max(sm_d - stratum_blk_md[(si, bi)], 0.0) / max(sm_d, 1e-12)
            else:
                oc_sum = sc_tot - cur_sums_w[d]
                om_sum = np.maximum(sm_tot - dm_cnts_w[d], 0.0)
                if all_unif:
                    loo_scale = float(n_s - 1) / float(n_s)
                else:
                    loo_scale = max(sm_d - float(m_d[d]), 0.0) / max(sm_d, 1e-12)
        else:
            if sample_blocks is not None and n_blks >= 2:
                oc_sum = tot_c_sum - blk_c_sum[bi]
                om_sum = np.maximum(tot_m_sum - blk_m_sum[bi], 0.0)
                if all_unif:
                    loo_scale = float(max(D - int(blk_size[bi]), 1)) / float(D)
                else:
                    loo_scale = max(tot_md - float(blk_md[bi]), 0.0) / max(tot_md, 1e-12)
            else:
                oc_sum = tot_c_sum - cur_sums_w[d]
                om_sum = np.maximum(tot_m_sum - dm_cnts_w[d], 0.0)
                if all_unif:
                    loo_scale = float(D - 1) / float(D)
                else:
                    loo_scale = max(tot_md - float(m_d[d]), 0.0) / max(tot_md, 1e-12)
        o_act = om_sum > 1e-12
        if not np.any(o_act):
            continue
        ref_ids = np.where(o_act)[0]
        ref_C = oc_sum[ref_ids] / om_sum[ref_ids][:, None]
        ref_w = om_sum[ref_ids] / np.sum(om_sum[ref_ids])
        M_ref = len(ref_ids)

        D2 = np.sum((A_C[:, None, :] - ref_C[None, :, :]) ** 2, axis=2)
        tau_mat = r_cut_vec[pres_ids][:, None] * r_cut_vec[ref_ids][None, :]
        eps_mat = np.maximum(global_iso, 0.05 * tau_mat)
        log_K = -D2 / np.maximum(eps_mat, 1e-12)
        log_a = np.log(np.maximum(a_w, 1e-300))
        log_b = np.log(np.maximum(ref_w, 1e-300))
        rho_r = rho_vec[pres_ids]
        rho_c = rho_vec[ref_ids]
        f_log = np.zeros(J, dtype=np.float64)
        g_log = np.zeros(M_ref, dtype=np.float64)
        for _ in range(120):
            m1 = log_K + g_log[None, :]
            mx1 = np.max(m1, axis=1)
            lse1 = mx1 + np.log(np.maximum(np.sum(np.exp(m1 - mx1[:, None]), axis=1), 1e-300))
            f_new = rho_r * (log_a - lse1)
            m2 = log_K.T + f_new[None, :]
            mx2 = np.max(m2, axis=1)
            lse2 = mx2 + np.log(np.maximum(np.sum(np.exp(m2 - mx2[:, None]), axis=1), 1e-300))
            g_new = rho_c * (log_b - lse2)
            if float(np.max(np.abs(f_new - f_log))) < 1e-5:
                f_log, g_log = f_new, g_new
                break
            f_log, g_log = f_new, g_new
        Pi = np.exp(np.clip(log_K + f_log[:, None] + g_log[None, :], -700.0, 50.0))
        pi_row = np.sum(Pi, axis=1)
        nu_j = np.clip(1.0 - pi_row / np.maximum(a_w, 1e-12), 0.0, 1.0)

        for j_local, c_id in enumerate(pres_ids):
            ci = int(c_id)
            birth_dm[d, ci] = nu_j[j_local]
            if pi_row[j_local] <= 1e-30:
                continue
            target_j = (Pi[j_local] @ ref_C) / pi_row[j_local]
            v_disp = loo_scale * (A_C[j_local] - target_j)
            norm2 = float(np.dot(v_disp, v_disp))
            if norm2 <= 1e-18:
                continue
            tr_c = max(float(pooled_tr[ci]), K * global_iso * 1e-6)
            noise_var = (loo_scale * tr_c) / max(float(ncs_d[j_local]), 1.0)
            w_js = (1.0 - float(nu_j[j_local])) * max(0.0, 1.0 - noise_var / norm2)
            if w_js > 0.0:
                pull = w_js * v_disp
                pulls_dm[d, ci] = pull.astype(np.float32)
                ndisp_dm[d, ci] = float(np.linalg.norm(pull))

    gid_all = qm.donor_codes * M_macro + cell_macro
    cell_birth = birth_dm.ravel()[gid_all]
    cell_ndisp = ndisp_dm.ravel()[gid_all]
    pulls_flat = pulls_dm.reshape(D * M_macro, K)
    Z_aligned = np.array(Z32, dtype=np.float32, copy=True)
    ch_sub = 262144
    for s in range(0, N, ch_sub):
        e = min(s + ch_sub, N)
        Z_aligned[s:e] -= pulls_flat[gid_all[s:e]]

    return Z_aligned, cell_birth, cell_ndisp
