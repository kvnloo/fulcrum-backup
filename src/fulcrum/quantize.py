"""Deterministic O(N K log M) Schwarz-BIC Ward-PCA quantization with streaming CPU/CUDA acceleration."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import scipy.sparse as sp


def _resolve_torch_device(device: str):
    """Return a torch.device('cuda') if requested/available, else None (pure NumPy CPU)."""
    if device == "cpu":
        return None
    try:
        import torch
        if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
            if torch.cuda.is_available():
                return torch.device("cuda")
    except ImportError:
        pass
    if device == "cuda":
        raise RuntimeError("device='cuda' requested but PyTorch CUDA is unavailable.")
    return None


@dataclass
class TreeNode:
    node_id: int
    parent: int
    indices: np.ndarray | None
    mass: float
    n_eff_node: float
    centroid: np.ndarray
    iso_var: float
    k_eff: float = 1.0
    n_cells: int = 0
    left: int = -1
    right: int = -1
    leaf_id: int = -1


@dataclass
class QuantizedManifold:
    nodes: list[TreeNode]
    leaf_node_ids: np.ndarray
    leaf_centroids: np.ndarray      # (M, K)
    leaf_iso_vars: np.ndarray       # (M,)
    leaf_masses: np.ndarray         # (M,)
    cell_leaf_hard: np.ndarray      # (N,) int32
    donor_codes: np.ndarray         # (N,) int32
    donor_names: np.ndarray         # (D,) str
    donor_counts: np.ndarray        # (D,) int64
    n_eff_donor: float
    cell_weights: np.ndarray        # (N,) float64
    C_leaf: np.ndarray              # (D, M) float64
    C2_leaf: np.ndarray             # (D, M) float64
    kappa_leaf: np.ndarray          # (D, M) float64
    gram_leaves: np.ndarray         # (M, M) float64 = P^T W P
    q_cand: int
    mass_cut: float
    leaf_k_eff: np.ndarray | None = None


def _exact_gmm_bayes_cut(piL: float, mL: float, vL: float, mR: float, vR: float) -> float:
    """Solve the exact closed-form quadratic Bayes decision boundary between N(mL, vL) and N(mR, vR) in [mL, mR]."""
    if mL > mR:
        mL, mR = mR, mL
        vL, vR = vR, vL
        piL = 1.0 - piL
    piR = 1.0 - piL
    # Solve: log(piL) - 0.5*log(vL) - (x-mL)^2/(2*vL) = log(piR) - 0.5*log(vR) - (x-mR)^2/(2*vR)
    a = 0.5 * (1.0 / vR - 1.0 / vL)
    b = mL / vL - mR / vR
    c = (
        0.5 * (mR * mR / vR - mL * mL / vL)
        + math.log(max(piL, 1e-12) / max(piR, 1e-12))
        - 0.5 * math.log(max(vL, 1e-12) / max(vR, 1e-12))
    )
    if abs(a) < 1e-12:
        root = -c / b if abs(b) > 1e-12 else 0.5 * (mL + mR)
        return float(np.clip(root, mL, mR))
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return 0.5 * (mL + mR)
    sq = math.sqrt(disc)
    r1 = (-b + sq) / (2.0 * a)
    r2 = (-b - sq) / (2.0 * a)
    in1 = mL <= r1 <= mR
    in2 = mL <= r2 <= mR
    if in1 and not in2:
        return float(r1)
    if in2 and not in1:
        return float(r2)
    mid = 0.5 * (mL + mR)
    return float(r1 if abs(r1 - mid) <= abs(r2 - mid) else r2)


def _hist_em_3start(
    x: np.ndarray,
    p: np.ndarray,
    v1: float,
    dx: float,
) -> list[tuple[float, float, float, float, float]]:
    """Vectorized deterministic mirror-symmetric 7-start (Ward, q05/q95, q15/q85, q30/q70) 1D 2-GMM EM on <=256 bins."""
    c_p = np.cumsum(p)
    c_px = np.cumsum(p * x)
    tot_x = float(c_px[-1])
    wL_all = c_p[:-1]
    wR_all = 1.0 - wL_all
    valid_w = (wL_all > 1e-12) & (wR_all > 1e-12)
    if not np.any(valid_w):
        return []
    muL_all = np.where(valid_w, c_px[:-1] / np.maximum(wL_all, 1e-30), 0.0)
    muR_all = np.where(valid_w, (tot_x - c_px[:-1]) / np.maximum(wR_all, 1e-30), 0.0)
    bss = np.where(valid_w, wL_all * wR_all * (muL_all - muR_all) ** 2, -1.0)
    i_ward = int(np.argmax(bss))
    t_ward = 0.5 * (float(x[i_ward]) + float(x[i_ward + 1]))
    c_rev = np.cumsum(p[::-1])
    n_b = len(x)
    t_q05 = float(x[min(int(np.searchsorted(c_p, 0.05)), n_b - 1)])
    t_q95 = float(x[n_b - 1 - min(int(np.searchsorted(c_rev, 0.05)), n_b - 1)])
    t_q15 = float(x[min(int(np.searchsorted(c_p, 0.15)), n_b - 1)])
    t_q85 = float(x[n_b - 1 - min(int(np.searchsorted(c_rev, 0.15)), n_b - 1)])
    t_q30 = float(x[min(int(np.searchsorted(c_p, 0.30)), n_b - 1)])
    t_q70 = float(x[n_b - 1 - min(int(np.searchsorted(c_rev, 0.30)), n_b - 1)])
    v_floor = max(0.05 * v1, 4.0 * dx * dx)
    tol_m = 1e-6 * math.sqrt(v1)

    L_all = np.stack(
        (x <= t_ward, x <= t_q05, x < t_q95, x <= t_q15, x < t_q85, x <= t_q30, x < t_q70),
        axis=0,
    )
    pL0 = L_all @ p
    pR0 = 1.0 - pL0
    ok = (pL0 > 1e-5) & (pR0 > 1e-5) & np.any(L_all, axis=1) & np.any(~L_all, axis=1)
    if not np.any(ok):
        return []
    L_ok = L_all[ok]
    pL0 = pL0[ok]
    pR0 = pR0[ok]
    px = p * x
    piL = np.clip(pL0, 1e-3, 1.0 - 1e-3)
    mL = (L_ok @ px) / pL0
    mR = ((~L_ok) @ px) / pR0
    dxL = x[None, :] - mL[:, None]
    dxR = x[None, :] - mR[:, None]
    vL = np.maximum(((L_ok * p[None, :]) * (dxL * dxL)).sum(axis=1) / pL0, v_floor)
    vR = np.maximum((((~L_ok) * p[None, :]) * (dxR * dxR)).sum(axis=1) / pR0, v_floor)
    active = np.ones(len(piL), dtype=bool)
    log2pi = math.log(2.0 * math.pi)
    for _ in range(35):
        ia = np.flatnonzero(active)
        if ia.size == 0:
            break
        pi_a = piL[ia][:, None]
        mL_a = mL[ia][:, None]
        mR_a = mR[ia][:, None]
        vL_a = vL[ia][:, None]
        vR_a = vR[ia][:, None]
        lpL = np.log(pi_a) - 0.5 * (log2pi + np.log(vL_a) + ((x[None, :] - mL_a) ** 2) / vL_a)
        lpR = np.log(1.0 - pi_a) - 0.5 * (log2pi + np.log(vR_a) + ((x[None, :] - mR_a) ** 2) / vR_a)
        mx = np.maximum(lpL, lpR)
        lse = mx + np.log(np.exp(lpL - mx) + np.exp(lpR - mx))
        wL = p[None, :] * np.exp(lpL - lse)
        wR = p[None, :] - wL
        sL = wL.sum(axis=1)
        sR = 1.0 - sL
        good = (sL > 1e-6) & (sR > 1e-6)
        if not np.all(good):
            active[ia[~good]] = False
            if not np.any(good):
                break
            ia = ia[good]
            wL = wL[good]
            wR = wR[good]
            sL = sL[good]
            sR = sR[good]
        piL_n = np.clip(sL, 1e-3, 1.0 - 1e-3)
        mL_n = (wL @ x) / sL
        mR_n = (wR @ x) / sR
        vL_n = np.maximum((wL * ((x[None, :] - mL_n[:, None]) ** 2)).sum(axis=1) / sL, v_floor)
        vR_n = np.maximum((wR * ((x[None, :] - mR_n[:, None]) ** 2)).sum(axis=1) / sR, v_floor)
        move = np.abs(mL_n - mL[ia]) + np.abs(mR_n - mR[ia])
        piL[ia], mL[ia], mR[ia], vL[ia], vR[ia] = piL_n, mL_n, mR_n, vL_n, vR_n
        active[ia[move < tol_m]] = False
    return [(float(piL[i]), float(mL[i]), float(vL[i]), float(mR[i]), float(vR[i])) for i in range(len(piL))]


def _1d_exact_gmm_bic_cpu(
    proj: np.ndarray,
    weights: np.ndarray,
    n_eff_node: float,
    min_child_mass: float,
    n_axes_tested: int,
) -> tuple[float, float] | None:
    """
    Fast 256-bin histogram 3-start EM (0.1 ms) + ONE exact continuous-data log-likelihood evaluation.
    """
    n = len(proj)
    total_w = float(np.sum(weights))
    if n < 4 or total_w < 2.0 * min_child_mass:
        return None
    p_cell = weights / total_w
    mu1 = float(np.sum(p_cell * proj))
    v1 = max(float(np.sum(p_cell * (proj - mu1) ** 2)), 1e-12)
    if v1 <= 1e-12:
        return None
    ll1 = -0.5 * n_eff_node * (1.0 + math.log(2.0 * math.pi * v1))

    lo, hi = float(np.min(proj)), float(np.max(proj))
    if hi - lo <= 1e-12:
        return None
    n_bins = 256
    dx = (hi - lo) / float(n_bins)
    hist, edges = np.histogram(proj, bins=n_bins, range=(lo, hi), weights=p_cell)
    centers = 0.5 * (edges[:-1] + edges[1:])
    nz = hist > 0.0
    if int(np.sum(nz)) < 2:
        return None
    cands = _hist_em_3start(centers[nz], hist[nz] / float(np.sum(hist[nz])), v1, dx)

    best_ll2 = -np.inf
    best_cut = 0.0
    found = False
    for piL, mL, vL, mR, vR in cands:
        gmm_cut = _exact_gmm_bayes_cut(piL, mL, vL, mR, vR)
        left_mask = proj <= gmm_cut
        n_left = int(np.sum(left_mask))
        if n_left < 2 or (n - n_left) < 2:
            continue
        m_left = float(np.sum(weights[left_mask]))
        if m_left < min_child_mass or (total_w - m_left) < min_child_mass:
            continue
        lpL = math.log(piL) - 0.5 * (math.log(2.0 * math.pi * vL) + ((proj - mL) ** 2) / vL)
        lpR = math.log(1.0 - piL) - 0.5 * (math.log(2.0 * math.pi * vR) + ((proj - mR) ** 2) / vR)
        mx = np.maximum(lpL, lpR)
        lse = mx + np.log(np.exp(lpL - mx) + np.exp(lpR - mx))
        ll2 = n_eff_node * float(np.sum(p_cell * lse))
        if ll2 > best_ll2:
            best_ll2 = ll2
            best_cut = gmm_cut
            found = True

    if not found:
        return None
    d_bic = 2.0 * (best_ll2 - ll1) - 3.0 * math.log(max(n_eff_node, 2.0)) - 2.0 * math.log(max(n_axes_tested, 1))
    return float(d_bic), float(best_cut)


def _1d_exact_gmm_bic_cuda(
    Z_gpu,
    w_gpu,
    idx_t,
    cent_t,
    axes_mat: np.ndarray,
    mass: float,
    n_eff_node: float,
    min_child_mass: float,
    torch_dev,
) -> tuple[int, float, float] | None:
    """
    GPU-accelerated exact continuous-data 1D 2-GMM BIC (matches CPU math identically).
    """
    import torch
    n = int(idx_t.shape[0])
    n_axes = axes_mat.shape[1]
    if n < 4 or mass < 2.0 * min_child_mass:
        return None

    best_bic = -np.inf
    best_j = -1
    best_cut = 0.0
    pen = 3.0 * math.log(max(n_eff_node, 2.0)) + 2.0 * math.log(max(n_axes, 1))
    n_bins = 256

    with torch.no_grad():
        w_sub = w_gpu[idx_t]
        p_sub = w_sub / max(mass, 1e-30)
        ax_t64 = torch.as_tensor(axes_mat, dtype=torch.float64, device=torch_dev)
        cent_t64 = cent_t.to(torch.float64)

        for j in range(n_axes):
            ax_j = ax_t64[:, j]
            pj64 = torch.empty(n, dtype=torch.float64, device=torch_dev)
            ch_p = 262144
            for s_p in range(0, n, ch_p):
                e_p = min(s_p + ch_p, n)
                pj64[s_p:e_p] = (Z_gpu[idx_t[s_p:e_p]].to(torch.float64) - cent_t64) @ ax_j
            mu1 = float(torch.dot(p_sub, pj64).item())
            pc64 = pj64 - mu1
            v1 = max(float(torch.dot(p_sub, pc64 * pc64).item()), 1e-12)
            if v1 <= 1e-12:
                continue
            ll1 = -0.5 * n_eff_node * (1.0 + math.log(2.0 * math.pi * v1))
            lo = float(torch.min(pj64).item())
            hi = float(torch.max(pj64).item())
            if hi - lo <= 1e-12:
                continue
            dx = (hi - lo) / float(n_bins)
            b_idx = torch.clamp(((pj64 - lo) / dx).to(torch.long), 0, n_bins - 1)
            hist = torch.bincount(b_idx, weights=p_sub, minlength=n_bins).cpu().numpy()
            centers = lo + (np.arange(n_bins, dtype=np.float64) + 0.5) * dx
            nz = hist > 0.0
            if int(np.sum(nz)) < 2:
                continue
            cands = _hist_em_3start(centers[nz], hist[nz] / float(np.sum(hist[nz])), v1, dx)
            for piL, mL, vL, mR, vR in cands:
                gmm_cut = _exact_gmm_bayes_cut(piL, mL, vL, mR, vR)
                left_mask = pj64 <= gmm_cut
                n_left = int(torch.sum(left_mask).item())
                if n_left < 2 or (n - n_left) < 2:
                    continue
                m_left = float(torch.sum(w_sub[left_mask]).item())
                if m_left < min_child_mass or (mass - m_left) < min_child_mass:
                    continue
                cL = math.log(piL) - 0.5 * math.log(2.0 * math.pi * vL)
                cR = math.log(1.0 - piL) - 0.5 * math.log(2.0 * math.pi * vR)
                lpL = cL - 0.5 * (((pj64 - mL) ** 2) / vL)
                lpR = cR - 0.5 * (((pj64 - mR) ** 2) / vR)
                mx = torch.maximum(lpL, lpR)
                lse = mx + torch.log(torch.exp(lpL - mx) + torch.exp(lpR - mx))
                ll2 = n_eff_node * float(torch.dot(p_sub, lse).item())
                d_bic = 2.0 * (ll2 - ll1) - pen
                if d_bic > best_bic:
                    best_bic = float(d_bic)
                    best_j = j
                    best_cut = gmm_cut

    if best_j < 0:
        return None
    return best_j, best_bic, best_cut




def _soft_assign_chunk_cpu(
    Z_chunk: np.ndarray,
    z_mean: np.ndarray,
    C64: np.ndarray,
    c_norm2: np.ndarray,
    log_prior: np.ndarray,
    inv_2var: np.ndarray,
    q_use: int,
    M: int,
    mass_cut: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Unified CPU truncated soft-posterior kernel using a single in-place logit slab."""
    Zc = Z_chunk.astype(np.float64)
    Zc -= z_mean[None, :]
    nc = Zc.shape[0]
    z_norm2 = np.sum(Zc * Zc, axis=1, keepdims=True)
    full = Zc @ C64.T
    del Zc
    full *= 2.0
    np.subtract(z_norm2 + c_norm2[None, :], full, out=full)
    np.maximum(full, 0.0, out=full)
    full *= inv_2var[None, :]
    np.subtract(log_prior[None, :], full, out=full)
    if q_use < M:
        np.negative(full, out=full)
        cand = np.argpartition(full, q_use - 1, axis=1)[:, :q_use]
        lp = -full[np.arange(nc)[:, None], cand]
        del full
        lp -= np.max(lp, axis=1, keepdims=True)
        probs = np.exp(np.maximum(lp, -50.0)).astype(np.float64)
        del lp
        probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-30)
        ord_p = np.argsort(-probs, axis=1)
        p_sorted = np.take_along_axis(probs, ord_p, axis=1)
        c_sorted = np.take_along_axis(cand, ord_p, axis=1)
        del probs, ord_p
        cs = np.cumsum(p_sorted, axis=1)
        keep = np.zeros_like(p_sorted, dtype=bool)
        keep[:, 0] = True
        keep[:, 1:] = cs[:, :-1] < mass_cut
        p_keep = np.where(keep, p_sorted, 0.0)
        p_keep /= np.maximum(np.sum(p_keep, axis=1, keepdims=True), 1e-30)
        return p_keep, c_sorted, keep, c_sorted[:, 0].astype(np.int32)
    cell_hard = np.argmax(full, axis=1).astype(np.int32)
    full -= np.max(full, axis=1, keepdims=True)
    P_dense = np.exp(np.maximum(full, -50.0)).astype(np.float64)
    del full
    P_dense /= np.maximum(np.sum(P_dense, axis=1, keepdims=True), 1e-30)
    return P_dense, None, None, cell_hard


def _soft_assign_chunk_cuda(
    Zc,
    C_t,
    c_norm2,
    log_prior,
    inv_2var,
    q_use: int,
    M: int,
    mass_cut: float,
):
    """Unified CUDA truncated soft-posterior kernel (shared by accumulate & streaming projection)."""
    import torch
    z_norm2 = torch.sum(Zc * Zc, dim=1, keepdim=True)
    d2 = torch.clamp(z_norm2 + c_norm2.unsqueeze(0) - 2.0 * (Zc @ C_t.T), min=0.0)
    if q_use < M:
        lp_all = log_prior.unsqueeze(0) - d2 * inv_2var.unsqueeze(0)
        lp, cand = torch.topk(lp_all, k=q_use, dim=1, largest=True, sorted=False)
        lp = lp - torch.amax(lp, dim=1, keepdim=True)
        probs = torch.exp(torch.clamp(lp, min=-50.0)).to(torch.float64)
        probs = probs / torch.clamp(torch.sum(probs, dim=1, keepdim=True), min=1e-30)
        p_sorted, ord_p = torch.sort(probs, dim=1, descending=True)
        c_sorted = torch.gather(cand, 1, ord_p)
        cs = torch.cumsum(p_sorted, dim=1)
        keep = torch.zeros_like(p_sorted, dtype=torch.bool)
        keep[:, 0] = True
        keep[:, 1:] = cs[:, :-1] < mass_cut
        p_keep = torch.where(keep, p_sorted, torch.zeros_like(p_sorted))
        p_keep = p_keep / torch.clamp(torch.sum(p_keep, dim=1, keepdim=True), min=1e-30)
        return p_keep, c_sorted, c_sorted[:, 0].to(torch.int32)
    lp = log_prior.unsqueeze(0) - d2 * inv_2var.unsqueeze(0)
    cell_hard = torch.argmax(lp, dim=1).to(torch.int32)
    lp = lp - torch.amax(lp, dim=1, keepdim=True)
    P_dense = torch.exp(torch.clamp(lp, min=-50.0)).to(torch.float64)
    P_dense = P_dense / torch.clamp(torch.sum(P_dense, dim=1, keepdim=True), min=1e-30)
    return P_dense, None, cell_hard


def _streaming_accumulate_cpu_serial(
    Z32: np.ndarray,
    leaf_centroids: np.ndarray,
    leaf_iso_vars: np.ndarray,
    leaf_masses: np.ndarray,
    cell_weights: np.ndarray,
    donor_codes: np.ndarray,
    D: int,
    q_cand: int,
    mass_cut: float,
    leaf_k_eff: np.ndarray | None = None,
    z_mean_pre: np.ndarray | None = None,
    chunk_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass streaming CPU accumulation of C_leaf (D,M), C2_leaf (D,M), and G = P^T W P (M,M)."""
    N, K = Z32.shape
    M = len(leaf_masses)
    C_leaf = np.zeros((D, M), dtype=np.float64)
    C2_leaf = np.zeros((D, M), dtype=np.float64)
    G = np.zeros((M, M), dtype=np.float64)
    cell_map = np.empty(N, dtype=np.int32)

    z_mean = z_mean_pre if z_mean_pre is not None else np.mean(Z32, axis=0, dtype=np.float64)
    C64 = np.asarray(leaf_centroids, dtype=np.float64) - z_mean[None, :]
    c_norm2 = np.sum(C64 * C64, axis=1)
    med_var = max(float(np.median(leaf_iso_vars)), 1e-12)
    vars_safe = np.maximum(leaf_iso_vars, max(med_var * 1e-6, 1e-12))
    inv_2var = 1.0 / (2.0 * vars_safe)
    k_det = leaf_k_eff if leaf_k_eff is not None else float(K)
    log_prior = np.log(np.maximum(leaf_masses, 1e-30)) - 0.5 * k_det * np.log(vars_safe / med_var)

    chunk = int(chunk_size)
    q_use = min(q_cand, M)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        nc = end - start
        wc = cell_weights[start:end]
        dc = donor_codes[start:end]
        p_out, c_sorted, keep, cell_hard = _soft_assign_chunk_cpu(
            Z32[start:end], z_mean, C64, c_norm2, log_prior, inv_2var, q_use, M, mass_cut
        )
        cell_map[start:end] = cell_hard
        if c_sorted is not None and keep is not None:
            # Compact mass-cut CSR Gram + bincount (drops exact 0 entries -> bitwise identical!)
            rows_k, cols_k = np.nonzero(keep)
            p_flat = p_out[rows_k, cols_k]
            idx_flat = c_sorted[rows_k, cols_k].astype(np.int32, copy=False)
            pw_flat = wc[rows_k] * p_flat
            indptr = np.empty(nc + 1, dtype=np.int32)
            indptr[0] = 0
            np.cumsum(keep.sum(axis=1), out=indptr[1:])
            P_csr = sp.csr_matrix((p_flat, idx_flat, indptr), shape=(nc, M))
            Pw_csr = sp.csr_matrix((pw_flat, idx_flat, indptr), shape=(nc, M))
            G += (P_csr.T @ Pw_csr).toarray()
            gid = dc[rows_k].astype(np.int64) * M + idx_flat.astype(np.int64)
            C_leaf += np.bincount(gid, weights=p_flat, minlength=D * M).reshape(D, M)
            C2_leaf += np.bincount(gid, weights=p_flat * p_flat, minlength=D * M).reshape(D, M)
        else:
            G += (p_out.T * wc) @ p_out
            P2 = p_out * p_out
            for d in np.unique(dc):
                md = dc == d
                C_leaf[d] += np.sum(p_out[md], axis=0)
                C2_leaf[d] += np.sum(P2[md], axis=0)

    return C_leaf, C2_leaf, G, cell_map


def _streaming_accumulate_cuda(
    Z_gpu,
    leaf_centroids: np.ndarray,
    leaf_iso_vars: np.ndarray,
    leaf_masses: np.ndarray,
    w_gpu,
    donor_codes: np.ndarray,
    D: int,
    q_cand: int,
    mass_cut: float,
    torch_dev,
    leaf_k_eff: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass streaming CUDA accumulation of C_leaf, C2_leaf, and G = P^T W P (zero N x M allocation!)."""
    import torch

    N, K = Z_gpu.shape
    M = len(leaf_masses)
    with torch.no_grad():
        z_mean_t = torch.zeros(K, dtype=torch.float64, device=torch_dev)
        for s0 in range(0, N, 65536):
            z_mean_t += torch.sum(Z_gpu[s0:min(s0 + 65536, N)].to(torch.float64), dim=0)
        z_mean_t /= float(max(N, 1))
        C_t = torch.as_tensor(leaf_centroids, dtype=torch.float64, device=torch_dev) - z_mean_t.unsqueeze(0)
        c_norm2 = torch.sum(C_t * C_t, dim=1)
        med_var = max(float(np.median(leaf_iso_vars)), 1e-12)
        vars_safe = np.maximum(leaf_iso_vars, max(med_var * 1e-6, 1e-12))
        inv_2var = torch.as_tensor(1.0 / (2.0 * vars_safe), dtype=torch.float64, device=torch_dev)
        k_det = leaf_k_eff if leaf_k_eff is not None else float(K)
        log_prior = torch.as_tensor(
            np.log(np.maximum(leaf_masses, 1e-30)) - 0.5 * k_det * np.log(vars_safe / med_var),
            dtype=torch.float64,
            device=torch_dev,
        )

    C_leaf = torch.zeros((D, M), dtype=torch.float64, device=torch_dev)
    C2_leaf = torch.zeros((D, M), dtype=torch.float64, device=torch_dev)
    G = torch.zeros((M, M), dtype=torch.float64, device=torch_dev)
    cell_map = np.empty(N, dtype=np.int32)

    q_use = min(q_cand, M)
    chunk = 65536
    with torch.no_grad():
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            nc = end - start
            Zc = Z_gpu[start:end].to(torch.float64) - z_mean_t.unsqueeze(0)
            wc = w_gpu[start:end]
            dc = torch.as_tensor(donor_codes[start:end], dtype=torch.long, device=torch_dev)

            p_out, c_sorted, cell_hard = _soft_assign_chunk_cuda(
                Zc, C_t, c_norm2, log_prior, inv_2var, q_use, M, mass_cut
            )
            cell_map[start:end] = cell_hard.cpu().numpy()
            if c_sorted is not None:
                P_dense = torch.zeros((nc, M), dtype=torch.float64, device=torch_dev)
                P_dense.scatter_(1, c_sorted, p_out)
            else:
                P_dense = p_out

            G += (P_dense.T * wc) @ P_dense
            idx_expand = dc.unsqueeze(1).expand(nc, M)
            C_leaf.scatter_add_(0, idx_expand, P_dense)
            C2_leaf.scatter_add_(0, idx_expand, P_dense * P_dense)

    return C_leaf.cpu().numpy(), C2_leaf.cpu().numpy(), G.cpu().numpy(), cell_map


def _project_leaf_values_streaming_serial(
    Z: np.ndarray,
    qm: QuantizedManifold,
    leaf_values: np.ndarray,
    device: str = "auto",
    z_mean_pre: np.ndarray | None = None,
    cpu_chunk_size: int = 16384,
) -> np.ndarray:
    """Stream soft posterior projection P @ leaf_values in O(N * q_cand * V) without storing P."""
    Z32 = np.asarray(Z, dtype=np.float32)
    V = np.asarray(leaf_values, dtype=np.float64)
    squeeze = V.ndim == 1
    if squeeze:
        V = V[:, None]
    N, K = Z32.shape
    M, n_cols = V.shape
    if M == 1:
        out = np.repeat(V, N, axis=0)
        return out[:, 0] if squeeze else out

    med_var = max(float(np.median(qm.leaf_iso_vars)), 1e-12)
    vars_safe = np.maximum(qm.leaf_iso_vars, max(med_var * 1e-6, 1e-12))
    k_det = qm.leaf_k_eff if qm.leaf_k_eff is not None else float(K)
    z_mean = z_mean_pre if z_mean_pre is not None else np.mean(Z32, axis=0, dtype=np.float64)
    torch_dev = _resolve_torch_device(device) if (device == "cuda" or N >= 50000) else None
    q_use = min(qm.q_cand, M)
    out = np.empty((N, n_cols), dtype=np.float64)

    if torch_dev is not None:
        import torch
        z_mean_t = torch.as_tensor(z_mean, dtype=torch.float64, device=torch_dev)
        C_t = torch.as_tensor(qm.leaf_centroids, dtype=torch.float64, device=torch_dev) - z_mean_t.unsqueeze(0)
        c_norm2 = torch.sum(C_t * C_t, dim=1)
        inv_2var = torch.as_tensor(1.0 / (2.0 * vars_safe), dtype=torch.float64, device=torch_dev)
        log_prior = torch.as_tensor(
            np.log(np.maximum(qm.leaf_masses, 1e-30)) - 0.5 * k_det * np.log(vars_safe / med_var),
            dtype=torch.float64,
            device=torch_dev,
        )
        V_t = torch.as_tensor(V, dtype=torch.float64, device=torch_dev)
        chunk = 65536
        with torch.no_grad():
            for start in range(0, N, chunk):
                end = min(start + chunk, N)
                Zc = torch.as_tensor(Z32[start:end], dtype=torch.float64, device=torch_dev) - z_mean_t.unsqueeze(0)
                p_out, c_sorted, _ = _soft_assign_chunk_cuda(
                    Zc, C_t, c_norm2, log_prior, inv_2var, q_use, M, qm.mass_cut
                )
                if c_sorted is not None:
                    res_c = torch.sum(p_out.unsqueeze(2) * V_t[c_sorted], dim=1)
                else:
                    res_c = p_out @ V_t
                out[start:end] = res_c.cpu().numpy()
    else:
        C64 = np.asarray(qm.leaf_centroids, dtype=np.float64) - z_mean[None, :]
        c_norm2 = np.sum(C64 * C64, axis=1)
        inv_2var = 1.0 / (2.0 * vars_safe)
        log_prior = np.log(np.maximum(qm.leaf_masses, 1e-30)) - 0.5 * k_det * np.log(vars_safe / med_var)
        chunk = int(cpu_chunk_size)
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            p_out, c_sorted, _, _ = _soft_assign_chunk_cpu(
                Z32[start:end], z_mean, C64, c_norm2, log_prior, inv_2var, q_use, M, qm.mass_cut
            )
            if c_sorted is not None:
                out[start:end] = np.einsum("ij,ijk->ik", p_out, V[c_sorted])
            else:
                out[start:end] = p_out @ V

    return out[:, 0] if squeeze else out


def _weighted_moments_chunked(
    Z32: np.ndarray,
    w: np.ndarray,
    indices: np.ndarray,
    Z_gpu=None,
    w_gpu=None,
    torch_dev=None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact weighted mean, covariance, mass, and Kish n_eff in streaming chunks (CPU or GPU)."""
    n_idx = len(indices)
    K = Z32.shape[1]
    if Z_gpu is not None and n_idx >= 16384:
        import torch
        with torch.no_grad():
            idx_t = torch.as_tensor(indices, dtype=torch.long, device=torch_dev)
            w_sub = w_gpu[idx_t]
            mass = float(torch.sum(w_sub).item())
            w_sq = float(torch.sum(w_sub * w_sub).item())
            n_eff = (mass * mass) / max(w_sq, 1e-30)
            wn = w_sub / max(mass, 1e-30)
            s1 = torch.zeros(K, dtype=torch.float64, device=torch_dev)
            ch = 131072
            for s in range(0, n_idx, ch):
                e = min(s + ch, n_idx)
                Zb = Z_gpu[idx_t[s:e]].to(torch.float64)
                s1 += wn[s:e] @ Zb
            cov_t = torch.zeros((K, K), dtype=torch.float64, device=torch_dev)
            for s in range(0, n_idx, ch):
                e = min(s + ch, n_idx)
                Zc = Z_gpu[idx_t[s:e]].to(torch.float64) - s1
                cov_t += (Zc.T * wn[s:e]) @ Zc
            mu = s1.cpu().numpy()
            cov = cov_t.cpu().numpy()
            cov = 0.5 * (cov + cov.T)
            return mu, cov, mass, n_eff

    wi = w[indices]
    mass = float(np.sum(wi))
    w_sq = float(np.sum(wi * wi))
    n_eff = (mass * mass) / max(w_sq, 1e-30)
    wn = wi / max(mass, 1e-30)
    if n_idx <= 65536:
        Zi = Z32[indices].astype(np.float64, copy=False)
        mu = wn @ Zi
        Xc = Zi - mu
        cov = (Xc.T * wn) @ Xc
    else:
        s1 = np.zeros(K, dtype=np.float64)
        ch = 65536
        for s in range(0, n_idx, ch):
            e = min(s + ch, n_idx)
            Zb = Z32[indices[s:e]].astype(np.float64, copy=False)
            s1 += wn[s:e] @ Zb
        mu = s1
        cov = np.zeros((K, K), dtype=np.float64)
        for s in range(0, n_idx, ch):
            e = min(s + ch, n_idx)
            Zc = Z32[indices[s:e]].astype(np.float64, copy=False) - mu
            cov += (Zc.T * wn[s:e]) @ Zc
    cov = 0.5 * (cov + cov.T)
    return mu, cov, mass, n_eff


def _effective_rank(cov: np.ndarray, K: int) -> float:
    tr1 = float(np.trace(cov))
    tr2 = float(np.sum(cov * cov))
    if tr1 <= 1e-30 or tr2 <= 1e-30:
        return 1.0
    return float(np.clip((tr1 * tr1) / tr2, 1.0, float(K)))


def _donor_leverage_mult(donor_counts: np.ndarray) -> np.ndarray:
    """Return zero-constant Kish-effective-D leave-one-out leverage multipliers m_d in (0, 1].

    For D >= 2, let v_e = 1 / n_e (rescaled by min(n_e) so v_e in (0, 1]), s_{1,-d} = sum_{e != d} v_e,
    and s_{2,-d} = sum_{e != d} v_e^2, with background Kish effective count
    D_{eff,-d} = s_{1,-d}^2 / s_{2,-d}. Then
      m_d = min(1, n_d * (s_{1,-d} + s_{2,-d} / s_{1,-d}))
          = min(1, n_d * (D_{eff,-d} + 1) * s_{1,-d} / D_{eff,-d})
    via cancellation-free prefix/suffix sums (with the exact Cauchy-Schwarz floor s_{1,-d} / (D - 1) on
    the second term to avoid float64 underflow at extreme dynamic ranges). Clipping (m_d < 1) requires
    v_d > s_{1,-d} + s_{2,-d} / s_{1,-d} > s_{1,-d} (strictly > 50% of sum(v_e)), so at most one donor
    is ever clipped. It is scale-invariant, strictly monotone increasing in n_d and non-increasing in
    every other n_e, reduces identically to min(1, n_d * D * mean_{e != d}(1 / n_e)) when all other
    donors are equal (and for all D = 2 cohorts), and never clips a shallow donor matched by a close
    partner (e.g. [100, 150] vs 13 x 10,000 returns exact 1s).
    """
    dc = np.maximum(np.asarray(donor_counts, dtype=np.float64), 1.0)
    D = len(dc)
    if D <= 1:
        return np.ones(D, dtype=np.float64)
    # Rescale by min(dc) so v in (0, 1] and v^2 stay finite across realistic and extreme ratios.
    dc_s = dc / float(np.min(dc))
    v = 1.0 / dc_s
    v2 = v * v
    pref1 = np.concatenate(([0.0], np.cumsum(v[:-1])))
    suff1 = np.concatenate((np.cumsum(v[:0:-1])[::-1], [0.0]))
    s1 = pref1 + suff1
    pref2 = np.concatenate(([0.0], np.cumsum(v2[:-1])))
    suff2 = np.concatenate((np.cumsum(v2[:0:-1])[::-1], [0.0]))
    s2 = pref2 + suff2
    s2_over_s1 = np.maximum(s2 / np.maximum(s1, 1e-300), s1 / float(D - 1))
    return np.minimum(1.0, dc_s * (s1 + s2_over_s1))


def _donor_weights_and_neff(donor_counts: np.ndarray) -> tuple[np.ndarray, float]:
    """Return per-donor cell weights and effective cells per donor with Kish-effective-D LOO capping.

    Reuses _donor_leverage_mult (m_d = min(1, n_d * (s_{1,-d} + s_{2,-d} / s_{1,-d})) for D >= 2),
    giving scale-invariant per-cell weights w_d = m_d / (n_d * sum(m)) and Kish effective cells per
    donor n_eff_donor = sum(m_d^2) / sum(m_d^2 / n_d). Balanced cohorts, any cohort where at least
    two donors tie at the minimum count (at any depth ratio), and unequal designs below the leverage
    bound return exact 1s and stay identical to 1 / (D * n_d) and harmonic n_eff_donor (end-to-end
    tree parity holds for D >= 2 whenever min_child_mass > max(w_d); degenerate D = 1, [1, 1], and
    [1, 2] are rejected from singleton splits by the two-cell child guard). With D - 1 equal healthy
    donors, clipping starts when n_max > D * n_min. Trade-off: two simultaneous extreme low-count
    outliers mask each other in the leave-one-out background and stay unclipped, and a lone shallow
    donor separated from its nearest arm-mate can still be damped when v_d > s_{1,-d} + s_{2,-d}/s_{1,-d}.
    """
    dc = np.maximum(np.asarray(donor_counts, dtype=np.float64), 1.0)
    if len(dc) == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    m = _donor_leverage_mult(dc)
    m_sum = float(np.sum(m))
    w_per_donor = m / (m_sum * dc)
    m2 = m * m
    # Effective cells per donor: Kish cell ESS divided by Kish donor ESS.
    n_eff_donor = float(np.sum(m2) / np.sum(m2 / dc))
    return w_per_donor, n_eff_donor


def build_quantized_manifold(
    Z: np.ndarray,
    donor_labels: np.ndarray,
    device: str = "auto",
) -> QuantizedManifold:
    """
    Deterministic O(N K log M) donor-balanced Schwarz-BIC Ward-PCA quantization + streaming soft accumulation.
    Uses ONE unified split criterion (exact 1D Schwarz BIC > 0) with Smyth-EB-moderated leaf variances,
    scale-invariant effective-rank log-determinants, and exact log-posterior top-q candidate selection.

    Donor weights apply the zero-constant Kish-effective-D leave-one-out leverage bound
    m_d = min(1, n_d * (s_{1,-d} + s_{2,-d} / s_{1,-d})) with v_e = 1 / n_e (for D >= 2), giving
    per-cell weights w_d = m_d / (n_d * sum(m)) and effective cells per donor
    n_eff_donor = sum(m_d^2) / sum(m_d^2 / n_d) across tree partitioning, leaf moments, leaf_masses,
    mass_cut, soft assignment, and the Gram matrix. Whenever all m_d == 1 (for D >= 2 with
    min_child_mass > max(w_d)), results match 1 / (D * n_d) and harmonic n_eff_donor exactly.
    """
    from .glmm import smyth_eb_shrink

    Z32 = np.asarray(Z, dtype=np.float32)
    N, K = Z32.shape
    donor_labels = np.asarray(donor_labels, dtype=str)
    donor_names, donor_codes, donor_counts = np.unique(donor_labels, return_inverse=True, return_counts=True)
    donor_codes = donor_codes.astype(np.int32)
    D = len(donor_names)

    w_per_donor, n_eff_donor = _donor_weights_and_neff(donor_counts)
    w = w_per_donor[donor_codes]
    min_child_mass = max(1.0 / max(n_eff_donor, 2.0), float(np.max(w_per_donor)))

    torch_dev = _resolve_torch_device(device) if (device == "cuda" or N >= 50000) else None
    Z_gpu = None
    w_gpu = None
    if torch_dev is not None:
        import torch
        Z_gpu = torch.as_tensor(Z32, dtype=torch.float32, device=torch_dev)
        w_gpu = torch.as_tensor(w, dtype=torch.float64, device=torch_dev)

    root_idx = np.arange(N, dtype=np.int32)
    mu0, cov0, m0, ne0 = _weighted_moments_chunked(Z32, w, root_idx, Z_gpu, w_gpu, torch_dev)
    iso0 = max(float(np.trace(cov0)) / max(K, 1), 1e-12)
    keff0 = _effective_rank(cov0, K)
    nodes: list[TreeNode] = [
        TreeNode(node_id=0, parent=-1, indices=root_idx, mass=m0, n_eff_node=ne0, centroid=mu0, iso_var=iso0, k_eff=keff0, n_cells=N)
    ]
    queue: list[tuple[int, np.ndarray]] = [(0, cov0)]

    while queue:
        nid, cov = queue.pop(0)
        node = nodes[nid]
        if node.mass < 2.0 * min_child_mass or len(node.indices) < 4:
            continue

        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        lam_max = float(eigvals[-1])
        if lam_max <= 1e-12:
            continue

        # Top-3 non-degenerate principal axes (with exact Bonferroni 2*log(n_axes) BIC penalty)
        n_axes = min(3, int(np.sum(eigvals > 1e-10 * lam_max)))
        if n_axes == 0:
            continue
        axes: list[np.ndarray] = []
        for a_i in range(1, n_axes + 1):
            vec = eigvecs[:, -a_i].copy()
            if vec[int(np.argmax(np.abs(vec)))] < 0:
                vec = -vec
            axes.append(vec)
        axes_mat = np.column_stack(axes).astype(np.float32)

        if Z_gpu is not None and len(node.indices) >= 16384:
            import torch
            with torch.no_grad():
                idx_t = torch.as_tensor(node.indices, dtype=torch.long, device=torch_dev)
                cent_t = torch.as_tensor(node.centroid, dtype=torch.float32, device=torch_dev)
                res_g = _1d_exact_gmm_bic_cuda(
                    Z_gpu, w_gpu, idx_t, cent_t, axes_mat, node.mass, node.n_eff_node, min_child_mass, torch_dev
                )
                if res_g is None or res_g[1] <= 0.0:
                    continue
                best_j, best_bic, best_cut = res_g
                best_axis = axes[best_j]
                ax_best64 = torch.as_tensor(best_axis, dtype=torch.float64, device=torch_dev)
                cent_t64 = cent_t.to(torch.float64)
                n_loc = int(idx_t.shape[0])
                left_mask = np.empty(n_loc, dtype=bool)
                for s_p in range(0, n_loc, 262144):
                    e_p = min(s_p + 262144, n_loc)
                    left_mask[s_p:e_p] = (((Z_gpu[idx_t[s_p:e_p]].to(torch.float64) - cent_t64) @ ax_best64) <= best_cut).cpu().numpy()
        else:
            project_x = Z32[node.indices].astype(np.float64)
            project_x -= node.centroid[None, :]
            projs = project_x @ axes_mat.astype(np.float64)
            del project_x
            wi_node = w[node.indices]
            best_bic = -np.inf
            best_axis = None
            best_cut = 0.0
            best_proj = None
            for j in range(n_axes):
                res = _1d_exact_gmm_bic_cpu(projs[:, j], wi_node, node.n_eff_node, min_child_mass, n_axes)
                if res is not None and res[0] > best_bic:
                    best_bic, best_cut = res
                    best_axis = axes[j]
                    best_proj = projs[:, j]
            if best_axis is None or best_bic <= 0.0:
                continue
            left_mask = best_proj <= best_cut
        idx_L = node.indices[left_mask]
        idx_R = node.indices[~left_mask]
        if len(idx_L) < 2 or len(idx_R) < 2:
            continue

        muL, covL, mL, neL = _weighted_moments_chunked(Z32, w, idx_L, Z_gpu, w_gpu, torch_dev)
        muR, covR, mR, neR = _weighted_moments_chunked(Z32, w, idx_R, Z_gpu, w_gpu, torch_dev)
        isoL = max(float(np.trace(covL)) / max(K, 1), 1e-12)
        isoR = max(float(np.trace(covR)) / max(K, 1), 1e-12)
        keffL = _effective_rank(covL, K)
        keffR = _effective_rank(covR, K)

        idL = len(nodes)
        idR = idL + 1
        node.left = idL
        node.right = idR
        node.indices = None

        nodes.append(TreeNode(node_id=idL, parent=nid, indices=idx_L, mass=mL, n_eff_node=neL, centroid=muL, iso_var=isoL, k_eff=keffL, n_cells=len(idx_L)))
        nodes.append(TreeNode(node_id=idR, parent=nid, indices=idx_R, mass=mR, n_eff_node=neR, centroid=muR, iso_var=isoR, k_eff=keffR, n_cells=len(idx_R)))
        queue.append((idL, covL))
        queue.append((idR, covR))

    leaf_node_ids = []
    leaf_centroids = []
    leaf_iso_vars = []
    leaf_k_effs = []
    leaf_ncells = []
    leaf_masses = []
    cell_leaf_hard = np.empty(N, dtype=np.int32)
    for node in nodes:
        if node.left == -1 and node.right == -1:
            lid = len(leaf_node_ids)
            node.leaf_id = lid
            leaf_node_ids.append(node.node_id)
            leaf_centroids.append(node.centroid)
            leaf_iso_vars.append(node.iso_var)
            leaf_k_effs.append(node.k_eff)
            leaf_ncells.append(node.n_cells)
            leaf_masses.append(node.mass)
            cell_leaf_hard[node.indices] = lid
            node.indices = None

    M = len(leaf_node_ids)
    leaf_centroids_arr = np.vstack(leaf_centroids)
    leaf_iso_vars_raw = np.array(leaf_iso_vars, dtype=np.float64)
    leaf_k_eff_arr = np.array(leaf_k_effs, dtype=np.float64)
    leaf_ncells_arr = np.array(leaf_ncells, dtype=np.float64)
    if M >= 3:
        df_iso = np.maximum((leaf_ncells_arr - 1.0) * leaf_k_eff_arr, 1.0)
        leaf_iso_vars_arr, _, _, _ = smyth_eb_shrink(np.maximum(leaf_iso_vars_raw, 1e-12), df_iso)
    else:
        leaf_iso_vars_arr = leaf_iso_vars_raw
    leaf_masses_arr = np.array(leaf_masses, dtype=np.float64)
    leaf_masses_arr /= np.sum(leaf_masses_arr)

    q_cand = min(M, max(16, int(math.ceil(2.0 * math.log2(M + 2)))))
    mass_cut = 1.0 - 1.0 / max(n_eff_donor, 2.0)

    if M == 1:
        C_leaf = donor_counts.astype(np.float64)[:, None]
        C2_leaf = C_leaf.copy()
        G = np.ones((1, 1), dtype=np.float64)
    elif torch_dev is not None:
        C_leaf, C2_leaf, G, cell_leaf_hard = _streaming_accumulate_cuda(
            Z_gpu, leaf_centroids_arr, leaf_iso_vars_arr, leaf_masses_arr, w_gpu, donor_codes, D, q_cand, mass_cut, torch_dev, leaf_k_eff=leaf_k_eff_arr
        )
    else:
        C_leaf, C2_leaf, G, cell_leaf_hard = _streaming_accumulate_cpu(
            Z32, leaf_centroids_arr, leaf_iso_vars_arr, leaf_masses_arr, w, donor_codes, D, q_cand, mass_cut, leaf_k_eff=leaf_k_eff_arr
        )

    del Z_gpu, w_gpu
    kappa_leaf = np.where(C_leaf > 1e-12, np.clip(C2_leaf / np.maximum(C_leaf, 1e-12), 1e-4, 1.0), 1.0)
    return QuantizedManifold(
        nodes=nodes,
        leaf_node_ids=np.array(leaf_node_ids, dtype=np.int32),
        leaf_centroids=leaf_centroids_arr,
        leaf_iso_vars=leaf_iso_vars_arr,
        leaf_masses=leaf_masses_arr,
        cell_leaf_hard=cell_leaf_hard,
        donor_codes=donor_codes,
        donor_names=donor_names,
        donor_counts=donor_counts,
        n_eff_donor=n_eff_donor,
        cell_weights=w,
        C_leaf=C_leaf,
        C2_leaf=C2_leaf,
        kappa_leaf=kappa_leaf,
        gram_leaves=G,
        q_cand=q_cand,
        mass_cut=mass_cut,
        leaf_k_eff=leaf_k_eff_arr,
    )


def _cpu_worker_budget() -> int:
    import os
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    raw = os.environ.get("OMP_NUM_THREADS") or os.environ.get("OPENBLAS_NUM_THREADS")
    if raw:
        try:
            n = min(int(raw), avail)
        except ValueError:
            n = avail
    else:
        n = avail
    return max(1, min(n, 16))


def _streaming_accumulate_cpu(
    Z32: np.ndarray,
    leaf_centroids: np.ndarray,
    leaf_iso_vars: np.ndarray,
    leaf_masses: np.ndarray,
    cell_weights: np.ndarray,
    donor_codes: np.ndarray,
    D: int,
    q_cand: int,
    mass_cut: float,
    leaf_k_eff: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """RSS-bounded deterministic 16-chunk parallel CPU accumulation (exact thread-count invariance)."""
    import concurrent.futures

    N = Z32.shape[0]
    nw = _cpu_worker_budget()
    if N < 32768 or nw <= 1:
        return _streaming_accumulate_cpu_serial(
            Z32, leaf_centroids, leaf_iso_vars, leaf_masses, cell_weights, donor_codes, D, q_cand, mass_cut, leaf_k_eff
        )
    z_mean_full = np.mean(Z32, axis=0, dtype=np.float64)
    n_chunks = 16
    edges = np.linspace(0, N, n_chunks + 1, dtype=int)
    chunks = [(int(edges[i]), int(edges[i + 1])) for i in range(n_chunks) if edges[i + 1] > edges[i]]

    def _run_chunk(se: tuple[int, int]):
        s, e = se
        return _streaming_accumulate_cpu_serial(
            Z32[s:e], leaf_centroids, leaf_iso_vars, leaf_masses, cell_weights[s:e], donor_codes[s:e],
            D, q_cand, mass_cut, leaf_k_eff, z_mean_pre=z_mean_full, chunk_size=2048,
        )

    M = len(leaf_masses)
    C_tot = np.zeros((D, M), dtype=np.float64)
    C2_tot = np.zeros((D, M), dtype=np.float64)
    G_tot = np.zeros((M, M), dtype=np.float64)
    dom_out = np.empty(N, dtype=np.int32)
    with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as ex:
        futs = [ex.submit(_run_chunk, se) for se in chunks]
        for (s, e), ft in zip(chunks, futs):
            Cp, C2p, Gp, dp = ft.result()
            C_tot += Cp
            C2_tot += C2p
            G_tot += Gp
            dom_out[s:e] = dp
    return C_tot, C2_tot, G_tot, dom_out


def project_leaf_values_streaming(
    Z: np.ndarray,
    qm: QuantizedManifold,
    leaf_values: np.ndarray,
    device: str = "auto",
) -> np.ndarray:
    """RSS-bounded deterministic 16-chunk parallel CPU (or GPU) soft posterior projection P @ leaf_values."""
    import concurrent.futures

    Z32 = np.asarray(Z, dtype=np.float32)
    V = np.asarray(leaf_values, dtype=np.float64)
    squeeze = V.ndim == 1
    N = Z32.shape[0]
    torch_dev = _resolve_torch_device(device) if (device == "cuda" or N >= 50000) else None
    nw = _cpu_worker_budget()
    if torch_dev is not None or N < 32768 or nw <= 1 or len(qm.leaf_masses) <= 1:
        return _project_leaf_values_streaming_serial(Z32, qm, leaf_values, device=device)
    z_mean_full = np.mean(Z32, axis=0, dtype=np.float64)
    n_chunks = 16
    edges = np.linspace(0, N, n_chunks + 1, dtype=int)
    chunks = [(int(edges[i]), int(edges[i + 1])) for i in range(n_chunks) if edges[i + 1] > edges[i]]
    V2 = V[:, None] if squeeze else V
    out = np.empty((N, V2.shape[1]), dtype=np.float64)
    def _run_proj(se: tuple[int, int]):
        s, e = se
        return _project_leaf_values_streaming_serial(Z32[s:e], qm, V2, "cpu", z_mean_full, 2048)

    with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as ex:
        futs = [ex.submit(_run_proj, se) for se in chunks]
        for (s, e), ft in zip(chunks, futs):
            out[s:e] = ft.result()
    return out[:, 0] if squeeze else out
