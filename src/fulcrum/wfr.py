"""Two-Pass Pairwise Wasserstein Frechet Barycenter WFR Pullback with Exact Trace James-Stein Shrinkage (CPU/CUDA)."""
from __future__ import annotations
from dataclasses import replace as _dc_replace
import math
import os
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from .quantize import QuantizedManifold, build_quantized_manifold, reproject_onto_manifold, _resolve_torch_device, worker_pool
from .gauge import compute_heat_trace_weights

# Honest runtime/memory scaling switch for very large donor cohorts (D > 512):
# all cohorts with D <= 512 (including Perez 1.26M, D=274) solve the exact all-pairs D x D graph;
# above D = 512, each donor aligns symmetrically against 64 deterministically stratified peer samples
# so 2,000-5,000+ donor atlases stay O(D * 64 * M_macro^2) and < 1 GB peak RAM on CPU.
_LARGE_D_PEER_CAP = 64
_LARGE_D_THRESHOLD = 512


def _collect_stats_cuda(Z32: np.ndarray, donor_codes: np.ndarray, cell_macro: np.ndarray, D: int, M_macro: int, torch_dev):
    """Exact GPU scatter_add for (D, M_macro) counts, centroids, and per-(donor, cluster) trace variances."""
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
        ssq = torch.zeros(DM, dtype=torch.float64, device=torch_dev)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            Zc = torch.as_tensor(Z32[s:e], dtype=torch.float64, device=torch_dev)
            dc = torch.as_tensor(donor_codes[s:e], dtype=torch.long, device=torch_dev)
            mc = torch.as_tensor(cell_macro[s:e], dtype=torch.long, device=torch_dev)
            gid = dc * M_macro + mc
            Xc = Zc - means[gid]
            ssq.scatter_add_(0, gid, torch.sum(Xc * Xc, dim=1))

    dm_counts = counts.view(D, M_macro).cpu().numpy()
    orig_cents = means.view(D, M_macro, K).cpu().numpy()
    dm_tr = np.where(dm_counts >= 2, ssq.view(D, M_macro).cpu().numpy() / np.maximum(dm_counts - 1, 1), 0.0)
    return dm_counts, orig_cents, dm_tr


def _select_peer_pairs(
    peer_mask: np.ndarray,
    dm_counts: np.ndarray,
    pres: np.ndarray,
    batch_strata: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build undirected upper-triangle peer pairs (all pairs for D <= 512; approximate label-free 64-peer stratified sample for D > 512)."""
    D = peer_mask.shape[0]
    if D <= _LARGE_D_THRESHOLD:
        iu_all, ju_all = np.triu_indices(D, k=1)
        need = peer_mask[iu_all, ju_all] | peer_mask[ju_all, iu_all]
        return iu_all[need], ju_all[need], peer_mask

    eff_mask = np.zeros((D, D), dtype=bool)
    strata = np.zeros(D, dtype=np.int64) if batch_strata is None else np.unique(np.asarray(batch_strata), return_inverse=True)[1]
    cnt = np.asarray(dm_counts, dtype=np.int64)
    M_macro = cnt.shape[1]
    # Canonicalize macro-cluster columns by exact integer count distributions (100% invariant to cluster relabeling, even under exact ties)
    key_groups: dict[tuple[int, int, tuple[int, ...]], list[int]] = {}
    for m in range(M_macro):
        col_m = cnt[:, m]
        km = (int(np.sum(col_m)), int(np.sum(col_m > 0)), tuple(np.sort(col_m)[::-1].tolist()))
        key_groups.setdefault(km, []).append(m)
    sig_cols: list[np.ndarray] = []
    for km in sorted(key_groups):
        grp = key_groups[km]
        if len(grp) == 1:
            sig_cols.append(cnt[:, grp[0]])
        else:
            tied = np.sort(cnt[:, grp], axis=1)[:, ::-1]
            for j in range(tied.shape[1]):
                sig_cols.append(tied[:, j])
    sig_cols.append(np.sum(cnt, axis=1))
    sig_cols.append(np.sum(pres, axis=1).astype(np.int64))
    for st in np.unique(strata):
        idx_st = np.flatnonzero(strata == st)
        if len(idx_st) <= _LARGE_D_PEER_CAP:
            sub = idx_st
        else:
            ord_st = np.lexsort([col[idx_st] for col in sig_cols])
            sorted_st = idx_st[ord_st]
            pick = np.linspace(0, len(sorted_st) - 1, _LARGE_D_PEER_CAP, dtype=np.int64)
            sub = sorted_st[pick]
        for d in idx_st:
            valid_p = sub[peer_mask[d, sub]]
            eff_mask[d, valid_p] = True
    empty_d = np.flatnonzero((np.sum(eff_mask, axis=1) == 0) & (np.sum(peer_mask, axis=1) > 0))
    if len(empty_d) > 0:
        ord_all = np.lexsort([col for col in sig_cols])
        sub_all = ord_all[np.linspace(0, D - 1, min(D, _LARGE_D_PEER_CAP), dtype=np.int64)]
        for d in empty_d:
            valid_p = sub_all[peer_mask[d, sub_all]]
            eff_mask[d, valid_p] = True

    iu_all, ju_all = np.triu_indices(D, k=1)
    need = eff_mask[iu_all, ju_all] | eff_mask[ju_all, iu_all]
    return iu_all[need], ju_all[need], eff_mask


def _solve_pairs_chunk_cpu(
    ia: np.ndarray,
    ib: np.ndarray,
    orig_cents: np.ndarray,
    c2: np.ndarray,
    cent_cents: np.ndarray,
    c2_cent: np.ndarray,
    d_intra_d: np.ndarray,
    pres: np.ndarray,
    W_dm: np.ndarray,
    log_W_all: np.ndarray,
    cur_tr: np.ndarray,
    peer_mask: np.ndarray,
    global_iso: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact symmetric upper-triangle active-pair Sinkhorn KL-UOT with continuous centered-coherence pair scale on CPU."""
    B = len(ia)
    M_macro = orig_cents.shape[1]
    Ca = orig_cents[ia]
    Cb = orig_cents[ib]
    D2 = np.maximum(c2[ia, :, None] + c2[ib, None, :] - 2.0 * np.einsum("bik,bjk->bij", Ca, Cb), 0.0)
    pa = pres[ia]
    pb = pres[ib]
    vp = pa[:, :, None] & pb[:, None, :]
    D2i = np.where(vp, D2, np.inf)
    nn = np.concatenate([np.sqrt(np.min(D2i, axis=2)), np.sqrt(np.min(D2i, axis=1))], axis=1)
    r_raw = np.nanquantile(np.where(np.isfinite(nn), nn, np.nan), 0.25, axis=1)

    Ca_c = cent_cents[ia]
    Cb_c = cent_cents[ib]
    D2c = np.maximum(c2_cent[ia, :, None] + c2_cent[ib, None, :] - 2.0 * np.einsum("bik,bjk->bij", Ca_c, Cb_c), 0.0)
    D2ci = np.where(vp, D2c, np.inf)
    nnc = np.concatenate([np.sqrt(np.min(D2ci, axis=2)), np.sqrt(np.min(D2ci, axis=1))], axis=1)
    r_cent = np.nanquantile(np.where(np.isfinite(nnc), nnc, np.nan), 0.25, axis=1)
    sqrt_iso = math.sqrt(global_iso)
    d_intra_p = np.maximum(0.5 * (d_intra_d[ia] + d_intra_d[ib]), sqrt_iso)
    half_di = 0.5 * d_intra_p
    c_rig = np.maximum(0.0, 1.0 - (r_cent / np.maximum(half_di, 1e-12)) ** 2)
    rp = np.minimum(r_raw, half_di) + c_rig * np.maximum(r_raw - half_di, 0.0)
    rp = np.where(np.isfinite(rp), np.maximum(rp, sqrt_iso), sqrt_iso)

    tp = np.maximum((2.0 * rp) ** 2, 4.0 * global_iso)
    ep = np.maximum(global_iso, 0.1 * tp)
    rho = (tp / (tp + ep))[:, None]
    lK = np.where(vp, -D2 / ep[:, None, None], -1e9)
    la = log_W_all[ia]
    lb = log_W_all[ib]
    f = np.zeros((B, M_macro), dtype=np.float64)
    g = np.zeros((B, M_macro), dtype=np.float64)
    act = np.arange(B)
    for _ in range(100):
        lKa = lK[act]
        fa = f[act]
        ga = g[act]
        paa = pa[act]
        pba = pb[act]
        rhoa = rho[act]
        m1 = lKa + ga[:, None, :]
        mx1 = np.max(m1, axis=2)
        fn = np.where(
            paa,
            rhoa * (la[act] - (mx1 + np.log(np.maximum(np.sum(np.exp(m1 - mx1[:, :, None]), axis=2), 1e-300)))),
            0.0,
        )
        m2 = lKa + fn[:, :, None]
        mx2 = np.max(m2, axis=1)
        gn = np.where(
            pba,
            rhoa * (lb[act] - (mx2 + np.log(np.maximum(np.sum(np.exp(m2 - mx2[:, None, :]), axis=1), 1e-300)))),
            0.0,
        )
        err = np.maximum(np.max(np.abs(fn - fa), axis=1), np.max(np.abs(gn - ga), axis=1))
        f[act] = fn
        g[act] = gn
        still = err >= 1e-6
        if not np.any(still):
            break
        act = act[still]

    Pi = np.where(vp, np.exp(np.clip(lK + f[:, :, None] + g[:, None, :], -700.0, 50.0)), 0.0)
    m_ab = peer_mask[ia, ib][:, None].astype(np.float64)
    pir_a = np.sum(Pi, axis=2)
    nu_a = np.clip(1.0 - pir_a / np.maximum(W_dm[ia], 1e-12), 0.0, 1.0)
    wt_a = np.where((pir_a > 1e-30) & pa, (1.0 - nu_a) * m_ab, 0.0)
    tgt_a = np.einsum("bij,bjk->bik", Pi, Cb) / np.maximum(pir_a, 1e-30)[:, :, None]
    disp_a = (Ca - tgt_a) * wt_a[:, :, None]
    ttr_a = np.einsum("bij,bj->bi", Pi, cur_tr[ib]) / np.maximum(pir_a, 1e-30)
    tr_a = (0.5 * np.log(np.maximum(ttr_a, 1e-12) / np.maximum(cur_tr[ia], 1e-12))) * wt_a

    m_ba = peer_mask[ib, ia][:, None].astype(np.float64)
    pir_b = np.sum(Pi, axis=1)
    nu_b = np.clip(1.0 - pir_b / np.maximum(W_dm[ib], 1e-12), 0.0, 1.0)
    wt_b = np.where((pir_b > 1e-30) & pb, (1.0 - nu_b) * m_ba, 0.0)
    tgt_b = np.einsum("bij,bik->bjk", Pi, Ca) / np.maximum(pir_b, 1e-30)[:, :, None]
    disp_b = (Cb - tgt_b) * wt_b[:, :, None]
    ttr_b = np.einsum("bij,bi->bj", Pi, cur_tr[ia]) / np.maximum(pir_b, 1e-30)
    tr_b = (0.5 * np.log(np.maximum(ttr_b, 1e-12) / np.maximum(cur_tr[ib], 1e-12))) * wt_b
    return disp_a, wt_a, nu_a * m_ab, tr_a, disp_b, wt_b, nu_b * m_ba, tr_b


def _torch_nanquantile_25(arr_t):
    """Exact linear-interpolated 25th percentile over finite entries along dim=1 (matches np.nanquantile(..., 0.25) within ~3e-16)."""
    import torch
    fin_m = torch.isfinite(arr_t)
    n_fin = torch.sum(fin_m, dim=1)
    arr_s, _ = torch.sort(torch.where(fin_m, arr_t, torch.full_like(arr_t, float("inf"))), dim=1)
    pos = 0.25 * torch.clamp(n_fin.to(torch.float64) - 1.0, min=0.0)
    i_lo = torch.floor(pos).to(torch.long)
    i_hi = torch.clamp(torch.ceil(pos).to(torch.long), max=arr_t.shape[1] - 1)
    frac = pos - i_lo.to(torch.float64)
    v_lo = arr_s.gather(1, i_lo.unsqueeze(1)).squeeze(1)
    v_hi = arr_s.gather(1, i_hi.unsqueeze(1)).squeeze(1)
    return torch.where(n_fin > 0, v_lo + frac * (v_hi - v_lo), torch.full_like(v_lo, float("nan")))


def _pairwise_frechet_one_pass(
    Z: np.ndarray,
    qm: QuantizedManifold,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
    batch_strata: np.ndarray | None = None,
    sample_blocks: np.ndarray | None = None,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Single exact symmetric pairwise Wasserstein Frechet barycenter pullback pass (CPU/CUDA)."""
    N, K = Z.shape
    D = len(qm.donor_names)
    M = len(qm.leaf_masses)
    if M < 2 or D < 2:
        return Z, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64), False

    act_e = np.sum(eigvecs_L * eigvecs_L, axis=0) > 1e-12
    R_comp = float(np.sum(np.exp(-tau_comp * eigvals_L[act_e]))) if np.any(act_e) else float(M)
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
    torch_dev = _resolve_torch_device(device) if (device == "cuda" or (device == "auto" and N >= 50000)) else None

    if torch_dev is not None:
        dm_counts, orig_cents, dm_tr = _collect_stats_cuda(Z32, qm.donor_codes, cell_macro, D, M_macro, torch_dev)
    else:
        dm_counts = np.zeros((D, M_macro), dtype=np.int64)
        dm_sums = np.zeros((D, M_macro, K), dtype=np.float64)
        dm_tr = np.zeros((D, M_macro), dtype=np.float64)
        d_order = np.argsort(qm.donor_codes, kind="mergesort")
        d_sorted = qm.donor_codes[d_order]
        d_starts = np.searchsorted(d_sorted, np.arange(D), side="left")
        d_ends = np.searchsorted(d_sorted, np.arange(D), side="right")
        for d in range(D):
            s_i, e_i = int(d_starts[d]), int(d_ends[d])
            if e_i <= s_i:
                continue
            idx_d = d_order[s_i:e_i]
            cm_d = cell_macro[idx_d]
            Zd = np.asarray(Z32[idx_d], dtype=np.float64)
            counts_c = np.bincount(cm_d, minlength=M_macro)
            nz_c = np.where(counts_c > 0)[0]
            ord_c = np.argsort(cm_d, kind="mergesort")
            cm_s = cm_d[ord_c]
            Zd_s = Zd[ord_c]
            c_starts = np.searchsorted(cm_s, nz_c, side="left")
            c_ends = np.searchsorted(cm_s, nz_c, side="right")
            for k_idx, c in enumerate(nz_c):
                cs, ce = int(c_starts[k_idx]), int(c_ends[k_idx])
                nc = ce - cs
                Zc = Zd_s[cs:ce]
                ci = int(c)
                s_z = np.sum(Zc, axis=0)
                dm_counts[d, ci] = nc
                dm_sums[d, ci] = s_z
                if nc >= 2:
                    mu_c = s_z / float(nc)
                    Xc = Zc - mu_c
                    dm_tr[d, ci] = float(np.sum(Xc * Xc)) / float(nc - 1)
        orig_cents = dm_sums / np.maximum(dm_counts[:, :, None], 1).astype(np.float64)

    donor_tot = np.maximum(np.sum(dm_counts, axis=1), 1).astype(np.float64)
    W_dm = dm_counts.astype(np.float64) / donor_tot[:, None]
    pres = dm_counts > 0
    global_iso = max(float(np.median(qm.leaf_iso_vars)), 1e-12)
    sqrt_iso = math.sqrt(global_iso)
    w_tr = np.where(dm_counts >= 2, W_dm, 0.0)
    w_tr_s = np.sum(w_tr, axis=0)
    pooled_tr = np.where(w_tr_s > 1e-12, np.sum(w_tr * dm_tr, axis=0) / np.maximum(w_tr_s, 1e-12), K * global_iso)

    blk_ids = np.arange(D, dtype=np.int64) if sample_blocks is None else np.asarray(sample_blocks)
    _, blk_inv = np.unique(blk_ids, return_inverse=True)
    has_cells = np.sum(dm_counts, axis=1) > 0
    peer_mask = (blk_inv[:, None] != blk_inv[None, :]) & has_cells[None, :] & has_cells[:, None]
    if batch_strata is not None:
        bs_arr = np.asarray(batch_strata)
        same_s = (bs_arr[:, None] == bs_arr[None, :]) & peer_mask
        peer_mask = np.where(np.any(same_s, axis=1, keepdims=True), same_s, peer_mask)

    iu, ju, eff_mask = _select_peer_pairs(peer_mask, dm_counts, pres, batch_strata)
    n_pairs = len(iu)
    if n_pairs == 0:
        return Z32, np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64), False

    n_pres_d = np.maximum(np.sum(pres, axis=1, keepdims=True), 1).astype(np.float64)
    mu_d = np.sum(orig_cents * pres[:, :, None], axis=1) / n_pres_d
    cent_cents = orig_cents - mu_d[:, None, :]
    c2_cent = np.sum(cent_cents * cent_cents, axis=2)
    d_intra_d = np.full(D, sqrt_iso, dtype=np.float64)
    for d in range(D):
        idx_p = np.flatnonzero(pres[d])
        if len(idx_p) >= 2:
            Cd = orig_cents[d, idx_p]
            cd2 = np.sum(Cd * Cd, axis=1)
            Dd = np.sqrt(np.maximum(cd2[:, None] + cd2[None, :] - 2.0 * (Cd @ Cd.T), 0.0))
            np.fill_diagonal(Dd, np.inf)
            d_intra_d[d] = max(float(np.median(np.min(Dd, axis=1))), sqrt_iso)

    cur_tr = np.where(dm_tr > 1e-12, dm_tr, K * global_iso)
    log_W_all = np.where(pres, np.log(np.maximum(W_dm, 1e-300)), -1e9)
    disp_all = np.zeros((D, M_macro, K), dtype=np.float64)
    tr_rat_all = np.zeros((D, M_macro), dtype=np.float64)
    w_match_all = np.zeros((D, M_macro), dtype=np.float64)
    nu_all = np.zeros((D, M_macro), dtype=np.float64)
    n_peer_d = np.sum(eff_mask, axis=1).astype(np.float64)

    ch_cpu = max(1, min(256, int(250_000 // max(M_macro * M_macro, 1))))
    ch = max(1, min(2048, int(2_000_000 // max(M_macro * M_macro, 1)))) if torch_dev is not None else ch_cpu
    if torch_dev is not None:
        import torch
        C_t = torch.as_tensor(orig_cents, dtype=torch.float64, device=torch_dev)
        Cc_t = torch.as_tensor(cent_cents, dtype=torch.float64, device=torch_dev)
        c2c_t = torch.as_tensor(c2_cent, dtype=torch.float64, device=torch_dev)
        di_t = torch.as_tensor(d_intra_d, dtype=torch.float64, device=torch_dev)
        W_t = torch.as_tensor(W_dm, dtype=torch.float64, device=torch_dev)
        P_t = torch.as_tensor(pres, dtype=torch.bool, device=torch_dev)
        lW_t = torch.as_tensor(log_W_all, dtype=torch.float64, device=torch_dev)
        Tr_t = torch.as_tensor(cur_tr, dtype=torch.float64, device=torch_dev)
        PM_t = torch.as_tensor(eff_mask, dtype=torch.bool, device=torch_dev)
        c2_t = torch.sum(C_t * C_t, dim=2)
        with torch.no_grad():
            for p0 in range(0, n_pairs, ch):
                p1 = min(p0 + ch, n_pairs)
                ia_np = iu[p0:p1]
                ib_np = ju[p0:p1]
                ia_t = torch.as_tensor(ia_np, dtype=torch.long, device=torch_dev)
                ib_t = torch.as_tensor(ib_np, dtype=torch.long, device=torch_dev)
                B = p1 - p0
                Ca = C_t[ia_t]
                Cb = C_t[ib_t]
                D2 = torch.clamp(c2_t[ia_t, :, None] + c2_t[ib_t, None, :] - 2.0 * torch.einsum("bik,bjk->bij", Ca, Cb), min=0.0)
                pa = P_t[ia_t]
                pb = P_t[ib_t]
                vp = pa[:, :, None] & pb[:, None, :]
                D2i = torch.where(vp, D2, torch.full_like(D2, float("inf")))
                nn_cat = torch.cat([torch.sqrt(torch.min(D2i, dim=2).values), torch.sqrt(torch.min(D2i, dim=1).values)], dim=1)
                r_raw = _torch_nanquantile_25(nn_cat)

                Ca_c = Cc_t[ia_t]
                Cb_c = Cc_t[ib_t]
                D2c = torch.clamp(c2c_t[ia_t, :, None] + c2c_t[ib_t, None, :] - 2.0 * torch.einsum("bik,bjk->bij", Ca_c, Cb_c), min=0.0)
                D2ci = torch.where(vp, D2c, torch.full_like(D2c, float("inf")))
                nnc_cat = torch.cat([torch.sqrt(torch.min(D2ci, dim=2).values), torch.sqrt(torch.min(D2ci, dim=1).values)], dim=1)
                r_cent = _torch_nanquantile_25(nnc_cat)
                d_intra_p = torch.clamp(0.5 * (di_t[ia_t] + di_t[ib_t]), min=sqrt_iso)
                half_di = 0.5 * d_intra_p
                c_rig = torch.clamp(1.0 - (r_cent / torch.clamp(half_di, min=1e-12)) ** 2, min=0.0)
                rp = torch.minimum(r_raw, half_di) + c_rig * torch.clamp(r_raw - half_di, min=0.0)
                rp = torch.where(torch.isfinite(rp), torch.clamp(rp, min=sqrt_iso), torch.full_like(rp, sqrt_iso))

                tp = torch.clamp((2.0 * rp) ** 2, min=4.0 * global_iso)
                ep = torch.clamp(0.1 * tp, min=global_iso)
                rho = (tp / (tp + ep))[:, None]
                lK = torch.where(vp, -D2 / ep[:, None, None], torch.full_like(D2, -1e9))
                la = lW_t[ia_t]
                lb = lW_t[ib_t]
                f = torch.zeros((B, M_macro), dtype=torch.float64, device=torch_dev)
                g = torch.zeros((B, M_macro), dtype=torch.float64, device=torch_dev)
                act_t = torch.arange(B, dtype=torch.long, device=torch_dev)
                for _ in range(100):
                    lKa = lK[act_t]
                    fa = f[act_t]
                    ga = g[act_t]
                    paa = pa[act_t]
                    pba = pb[act_t]
                    rhoa = rho[act_t]
                    fn = torch.where(paa, rhoa * (la[act_t] - torch.logsumexp(lKa + ga[:, None, :], dim=2)), torch.zeros_like(fa))
                    gn = torch.where(pba, rhoa * (lb[act_t] - torch.logsumexp(lKa + fn[:, :, None], dim=1)), torch.zeros_like(ga))
                    err = torch.maximum(torch.max(torch.abs(fn - fa), dim=1).values, torch.max(torch.abs(gn - ga), dim=1).values)
                    f[act_t] = fn
                    g[act_t] = gn
                    still = err >= 1e-6
                    if not bool(torch.any(still).item()):
                        break
                    act_t = act_t[still]
                Pi = torch.where(vp, torch.exp(torch.clamp(lK + f[:, :, None] + g[:, None, :], -700.0, 50.0)), torch.zeros_like(D2))
                m_ab = PM_t[ia_t, ib_t].to(torch.float64)[:, None]
                pir_a = torch.sum(Pi, dim=2)
                nu_a = torch.clamp(1.0 - pir_a / torch.clamp(W_t[ia_t], min=1e-12), 0.0, 1.0)
                wt_a = torch.where((pir_a > 1e-30) & pa, (1.0 - nu_a) * m_ab, torch.zeros_like(nu_a))
                tgt_a = torch.einsum("bij,bjk->bik", Pi, Cb) / torch.clamp(pir_a, min=1e-30).unsqueeze(2)
                ttr_a = torch.einsum("bij,bj->bi", Pi, Tr_t[ib_t]) / torch.clamp(pir_a, min=1e-30)
                disp_a = ((Ca - tgt_a) * wt_a.unsqueeze(2)).cpu().numpy()
                tr_a = ((0.5 * torch.log(torch.clamp(ttr_a, min=1e-12) / torch.clamp(Tr_t[ia_t], min=1e-12))) * wt_a).cpu().numpy()
                wt_a_np = wt_a.cpu().numpy()
                nu_a_np = (nu_a * m_ab).cpu().numpy()

                m_ba = PM_t[ib_t, ia_t].to(torch.float64)[:, None]
                pir_b = torch.sum(Pi, dim=1)
                nu_b = torch.clamp(1.0 - pir_b / torch.clamp(W_t[ib_t], min=1e-12), 0.0, 1.0)
                wt_b = torch.where((pir_b > 1e-30) & pb, (1.0 - nu_b) * m_ba, torch.zeros_like(nu_b))
                tgt_b = torch.einsum("bij,bik->bjk", Pi, Ca) / torch.clamp(pir_b, min=1e-30).unsqueeze(2)
                ttr_b = torch.einsum("bij,bi->bj", Pi, Tr_t[ia_t]) / torch.clamp(pir_b, min=1e-30)
                disp_b = ((Cb - tgt_b) * wt_b.unsqueeze(2)).cpu().numpy()
                tr_b = ((0.5 * torch.log(torch.clamp(ttr_b, min=1e-12) / torch.clamp(Tr_t[ib_t], min=1e-12))) * wt_b).cpu().numpy()
                wt_b_np = wt_b.cpu().numpy()
                nu_b_np = (nu_b * m_ba).cpu().numpy()

                np.add.at(disp_all, ia_np, disp_a)
                np.add.at(w_match_all, ia_np, wt_a_np)
                np.add.at(nu_all, ia_np, nu_a_np)
                np.add.at(tr_rat_all, ia_np, tr_a)
                np.add.at(disp_all, ib_np, disp_b)
                np.add.at(w_match_all, ib_np, wt_b_np)
                np.add.at(nu_all, ib_np, nu_b_np)
                np.add.at(tr_rat_all, ib_np, tr_b)
    else:
        c2 = np.sum(orig_cents * orig_cents, axis=2)
        chunks = [(iu[p0 : min(p0 + ch, n_pairs)], ju[p0 : min(p0 + ch, n_pairs)]) for p0 in range(0, n_pairs, ch)]
        env_t = os.environ.get("OMP_NUM_THREADS") or os.environ.get("OPENBLAS_NUM_THREADS")
        max_w = min(int(env_t), 8) if (env_t and env_t.isdigit()) else min(os.cpu_count() or 1, 8)
        n_workers = min(max(1, max_w), len(chunks))

        def _accum(ia_c, ib_c, res_tup):
            disp_a, wt_a, nu_a_m, tr_a, disp_b, wt_b, nu_b_m, tr_b = res_tup
            np.add.at(disp_all, ia_c, disp_a)
            np.add.at(w_match_all, ia_c, wt_a)
            np.add.at(nu_all, ia_c, nu_a_m)
            np.add.at(tr_rat_all, ia_c, tr_a)
            np.add.at(disp_all, ib_c, disp_b)
            np.add.at(w_match_all, ib_c, wt_b)
            np.add.at(nu_all, ib_c, nu_b_m)
            np.add.at(tr_rat_all, ib_c, tr_b)

        if n_workers > 1 and n_pairs >= 4096:
            with worker_pool(n_workers) as ex:
                for b0 in range(0, len(chunks), n_workers):
                    sub_ch = chunks[b0 : b0 + n_workers]
                    futs = [
                        ex.submit(
                            _solve_pairs_chunk_cpu,
                            ia_c, ib_c, orig_cents, c2, cent_cents, c2_cent, d_intra_d,
                            pres, W_dm, log_W_all, cur_tr, eff_mask, global_iso,
                        )
                        for ia_c, ib_c in sub_ch
                    ]
                    for (ia_c, ib_c), fut in zip(sub_ch, futs):
                        _accum(ia_c, ib_c, fut.result())
        else:
            for ia_c, ib_c in chunks:
                _accum(
                    ia_c, ib_c,
                    _solve_pairs_chunk_cpu(
                        ia_c, ib_c, orig_cents, c2, cent_cents, c2_cent, d_intra_d,
                        pres, W_dm, log_W_all, cur_tr, eff_mask, global_iso,
                    ),
                )

    loo_d = n_peer_d / np.maximum(n_peer_d + 1.0, 1.0)
    birth_dm = np.where(n_peer_d[:, None] > 0, nu_all / np.maximum(n_peer_d[:, None], 1.0), 0.0)
    denom = np.maximum(w_match_all, 1e-12)
    v_tot = np.where(
        (w_match_all > 1e-12)[:, :, None] & (n_peer_d > 0)[:, None, None],
        (loo_d[:, None] / denom)[:, :, None] * disp_all,
        0.0,
    )
    norm2 = np.sum(v_tot * v_tot, axis=2)
    tr_c = np.maximum(pooled_tr[None, :], K * global_iso * 1e-6)
    noise_v = (loo_d[:, None] * tr_c) / np.maximum(dm_counts.astype(np.float64), 1.0)
    w_js = np.where(pres & (norm2 > 1e-18), (1.0 - birth_dm) * np.maximum(0.0, 1.0 - noise_v / np.maximum(norm2, 1e-18)), 0.0)
    pulls_dm = (w_js[:, :, None] * v_tot).astype(np.float32)
    ndisp_dm = np.linalg.norm(pulls_dm.astype(np.float64), axis=2)

    u_tot = np.where((w_match_all > 1e-12) & (dm_counts >= 4) & (n_peer_d > 0)[:, None], (loo_d[:, None] / denom) * tr_rat_all, 0.0)
    var_u = loo_d[:, None] / (2.0 * np.maximum(dm_counts.astype(np.float64) - 1.0, 1.0))
    w_sc = np.where((dm_counts >= 4) & (dm_tr > 1e-12), (1.0 - birth_dm) * np.maximum(0.0, 1.0 - var_u / np.maximum(u_tot * u_tot, 1e-18)), 0.0)
    scales_dm = np.exp(np.clip(w_sc * u_tot, -1.5, 1.5)).astype(np.float32)

    gid_all = qm.donor_codes * M_macro + cell_macro
    cell_birth = birth_dm.ravel()[gid_all]
    cell_ndisp = ndisp_dm.ravel()[gid_all]
    pulls_flat = pulls_dm.reshape(D * M_macro, K)
    cents_flat = orig_cents.reshape(D * M_macro, K).astype(np.float32)
    scales_flat = scales_dm.ravel()
    Z_aligned = np.array(Z32, dtype=np.float32, copy=True)
    ch_sub = 262144
    for s in range(0, N, ch_sub):
        e = min(s + ch_sub, N)
        g_s = gid_all[s:e]
        mu_s = cents_flat[g_s]
        Z_aligned[s:e] = (mu_s - pulls_flat[g_s]) + scales_flat[g_s, None] * (Z_aligned[s:e] - mu_s)

    return Z_aligned, cell_birth, cell_ndisp, True


def normal_bundle_macro_wfr_pullback(
    Z: np.ndarray,
    qm: QuantizedManifold,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
    batch_strata: np.ndarray | None = None,
    sample_blocks: np.ndarray | None = None,
    device: str = "auto",
    qm_pass2: QuantizedManifold | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Two-Pass Exact Pairwise Wasserstein Frechet Barycenter WFR Pullback:
      - Matches all leave-one-block-out peer donor pairs symmetrically via KL-UOT Sinkhorn with
        a smooth centered-geometry coherence pair scale (all pairs for D <= 512; 64 deterministic
        stratified peer samples per stratum for D > 512 so 5,000+ donors stay < 1 GB on CPU).
      - Applies match-normalized positive-part James-Stein shrinkage for centroid displacement and
        O(K)-invariant isotropic radial log-scale across two refinement passes, returning cumulative
        two-pass displacement ||Z_aligned - Z||_2 and max(birth_pass1, birth_pass2).
      - When qm_pass2 is provided, Pass 2 reprojects Z_p1 onto the fixed post-WFR manifold qm_pass2
        instead of rebuilding a fresh unconstrained tree, eliminating per-look Pass-2 split jitter.
    """
    Z32 = np.asarray(Z, dtype=np.float32)
    Z_p1, birth1, ndisp1, did1 = _pairwise_frechet_one_pass(
        Z32, qm, eigvals_L, eigvecs_L, tau_comp, batch_strata=batch_strata, sample_blocks=sample_blocks, device=device
    )
    if not did1:
        return Z_p1, birth1, ndisp1
    if qm_pass2 is None:
        qm2 = build_quantized_manifold(Z_p1, qm.donor_names[qm.donor_codes], device=device)
    else:
        qm_tpl = qm_pass2 if np.array_equal(qm.donor_names, qm_pass2.donor_names) else _dc_replace(qm_pass2, donor_names=qm.donor_names)
        qm2 = reproject_onto_manifold(Z_p1, qm_tpl, qm.donor_codes, device=device)
    _, eigvals_L2, eigvecs_L2, tau_comp2 = compute_heat_trace_weights(
        qm2.gram_leaves, qm2.leaf_masses, qm2.n_eff_donor, C_leaf=qm2.C_leaf, donor_counts=qm2.donor_counts
    )
    Z_p2, birth2, _, did2 = _pairwise_frechet_one_pass(
        Z_p1, qm2, eigvals_L2, eigvecs_L2, tau_comp2, batch_strata=batch_strata, sample_blocks=sample_blocks, device=device
    )
    if not did2:
        return Z_p1, birth1, ndisp1
    cum_disp = np.empty(Z32.shape[0], dtype=np.float64)
    for s in range(0, Z32.shape[0], 262144):
        e = min(s + 262144, Z32.shape[0])
        diff = Z_p2[s:e].astype(np.float64) - Z32[s:e].astype(np.float64)
        cum_disp[s:e] = np.sqrt(np.sum(diff * diff, axis=1))
    return Z_p2, np.maximum(birth1, birth2), cum_disp
