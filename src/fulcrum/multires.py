"""Unified multi-resolution differential abundance inference via Webb-6 Wild Cluster Bootstrap and hierarchical community posteriors (q >= 1)."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.stats import norm

from . import calibration as _cal
from .calibration import (
    _block_contrast_leverage_1dof,
    _initial_batch_size,
    _wilson_score_interval,
    exact_permutation_space_info,
)
from .gauge import _cauchy_mode_batch
from .glmm import fit_null_only_batch, nuisance_basis, smyth_eb_shrink_batch
from .quantize import _cpu_worker_budget, _resolve_torch_device, worker_pool

LOG_EFFECT_VAR = 1.0
_RANK_WAKEFIELD_SCALES = (0.0625, 0.25, 1.0, 4.0)
TOGETHER = 256
CACHED = 2 ** 19
_WEBB6 = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)], dtype=np.float64)


def overlap_tree(G: np.ndarray, centroids: np.ndarray, iso_vars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average linkage of leaves on overlap relative to chance p(ab) / (p(a) p(b)), falling back to nearest centroids."""
    A = 0.5 * (np.asarray(G, dtype=np.float64) + np.asarray(G, dtype=np.float64).T)
    M = A.shape[0]
    w = A.sum(axis=1)
    W = float(w.sum())
    np.fill_diagonal(A, 0.0)
    far = 1.0 + cdist(centroids, centroids, "sqeuclidean") / max(float(np.mean(iso_vars)) * centroids.shape[1], 1e-300)
    key = np.where(A > 0.0, A / np.maximum(np.outer(w, w), 1e-300), -far)
    np.fill_diagonal(key, -np.inf)
    best = np.argmax(key, axis=1)
    val = key[np.arange(M), best]
    ids = np.arange(M)
    merges = np.empty((M - 1, 2), dtype=np.int64)
    heights = np.empty(M - 1, dtype=np.float64)
    for t in range(M - 1):
        i = int(np.argmax(val))
        i, j = min(i, int(best[i])), max(i, int(best[i]))
        merges[t] = ids[i], ids[j]
        heights[t] = float(key[i, j]) * W
        A[i] += A[j]
        A[:, i] += A[:, j]
        A[i, i] = 0.0
        w[i] += w[j]
        far[i] = np.minimum(far[i], far[j])
        far[:, i] = far[i]
        dead = ~np.isfinite(val)
        dead[j] = True
        row = np.where(A[i] > 0.0, A[i] / np.maximum(w[i] * w, 1e-300), -far[i])
        row[dead] = -np.inf
        row[i] = -np.inf
        key[i] = row
        key[:, i] = row
        key[j] = -np.inf
        key[:, j] = -np.inf
        redo = np.flatnonzero(~dead & ((best == i) | (best == j)))
        redo = np.union1d(redo, [i])
        best[redo] = np.argmax(key[redo], axis=1)
        val[redo] = key[redo, best[redo]]
        val[j] = -np.inf
        up = np.flatnonzero(~dead & ((row > val) | ((row == val) & (i < best))))
        best[up], val[up] = i, row[up]
        ids[i] = M + t
    return merges, heights


def pooled_counts(C: np.ndarray, kappa_leaf: np.ndarray, G: np.ndarray, merges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Donor counts and overlap-adjusted soft variance factors kappa for all non-root hierarchy nodes."""
    M = C.shape[1]
    H = np.zeros((M, 2 * M - 2))
    H[np.arange(M), np.arange(M)] = 1.0
    for t, (a, b) in enumerate(merges[:-1], start=M):
        H[:, t] = H[:, a] + H[:, b]
    crossed = np.einsum("mv,mv->v", H, G @ H) / np.maximum(np.diag(G) @ H, 1e-300)
    kappa = np.sum(C * kappa_leaf, axis=0) @ H / np.maximum(np.sum(C, axis=0) @ H, 1e-300) * crossed
    return C @ H, np.broadcast_to(np.where(kappa > 0.0, np.minimum(kappa, 1.0), 1.0), (len(C), H.shape[1]))


def stopping_prior(merges: np.ndarray, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Parent indices and log-uniform resolution stopping priors for all non-root hierarchy nodes."""
    M = len(merges) + 1
    parent = np.empty(2 * M - 2, dtype=np.int64)
    parent[merges[:, 0]] = parent[merges[:, 1]] = M + np.arange(M - 1)
    heights = np.minimum.accumulate(heights)
    logh = np.full(M - 1, -np.inf)
    logh[heights > 0.0] = np.log2(heights[heights > 0.0])
    top = float(logh.max()) if np.any(np.isfinite(logh)) else 0.0
    ends = np.concatenate([np.full(M, top + 1.0), np.maximum(logh, -(abs(top) + 1.0))])
    begins = ends[parent]
    return parent, (ends[:-1] - begins) / (top + 1.0 - begins)


def shared_noise_power(merges: np.ndarray, stop: np.ndarray, residuals: np.ndarray, x: np.ndarray, z: np.ndarray, dim: float) -> np.ndarray:
    """Power 1/c <= 1 adjusting split evidence for shared donor-level noise between sibling subtrees."""
    M, root = len(merges) + 1, 2 * len(merges)
    count, first, reach = np.ones(root + 1, dtype=np.int64), np.zeros(root + 1, dtype=np.int64), np.ones(root + 1)
    for t, (a, b) in enumerate(merges, start=M):
        count[t] = 1 + count[a] + count[b]
    for t in range(root, M - 1, -1):
        a, b = merges[t - M]
        first[a], first[b] = first[t], first[t] + count[a]
        reach[a] = reach[b] = reach[t] * (1.0 - (stop[t] if t < root else 0.0))
    node = np.argsort((first + count)[:root], kind="stable")
    q = residuals[node]
    a = q @ x.T
    left = 1.0 - a * a
    w = np.where(left > 1e-5, (stop * reach[:root])[node, None] / np.maximum(left, 1e-5), 0.0)
    y = w * np.sqrt(np.maximum(left, 0.0)) * z.T[node]
    wa, waa, ya = w * a, np.cumsum(w * a * a, axis=0), np.cumsum(y * a, axis=0)
    K, T = np.ones(root + 1), np.ones((root + 1, len(z)))
    G = np.concatenate([z.T ** 2, np.zeros((1, len(z)))])
    B, power = G.copy(), np.empty((M - 1, len(z)))
    for t, (a, b) in enumerate(merges, start=M):
        i, j = (slice(first[v], first[v] + count[v]) for v in (a, b))
        total = lambda c: (c[i.stop - 1] - (c[i.start - 1] if i.start else 0.0)) * (c[j.stop - 1] - c[j.start - 1])
        Q = q[i] @ q[j].T
        rr = (np.einsum("ub,ub->b", w[i], (Q * Q) @ w[j]) - 2.0 * np.einsum("ub,ub->b", wa[i], Q @ wa[j]) + total(waa)) / reach[a] ** 2
        zz = (np.einsum("ub,ub->b", y[i], Q @ y[j]) - total(ya)) / reach[a] ** 2
        Aa, Ab = (np.maximum(T[v] - K[v] ** 2 / dim, 1e-12) + 2.0 * G[v] for v in (a, b))
        Ba, Bb = K[a] + 2.0 * B[a], K[b] + 2.0 * B[b]
        power[t - M] = 1.0 / (1.0 + 2.0 * np.maximum(rr - K[a] * K[b] / dim + 2.0 * zz, 0.0) / (Ab * Ba / Bb + Aa * Bb / Ba))
        if t < root:
            s, r = stop[t], 1.0 - stop[t]
            K[t], T[t], G[t], B[t] = s + r * (K[a] + K[b]), s + r * (T[a] + T[b] + 2.0 * rr), s * G[t] + r * (G[a] + G[b] + 2.0 * zz), s * B[t] + r * (B[a] + B[b])
    return power.T


def shares(M: int) -> np.ndarray:
    return 2.0 ** -np.arange(int(math.log2(M)) + 1)


def lone_share(M: int) -> np.ndarray:
    return np.array([(1.0 - 1.0 / M) / math.log(M)])


def _cauchy_mode_multi_batch(beta_mat: np.ndarray, se_mat: np.ndarray, v_tilde: np.ndarray) -> np.ndarray:
    """O(q)-invariant high-breakdown multivariate Cauchy M-estimator for compositional gauge shift.
    beta_mat: (B, M, q), se_mat: (B, M), v_tilde: (M,) -> returns c_hat: (B, q) so beta_adj = beta_mat + c_hat[:, None, :].
    """
    B, M, q = beta_mat.shape
    w0 = np.asarray(v_tilde, dtype=np.float64)
    w0 = w0 / max(float(w0.sum()), 1e-300)
    s2 = np.maximum(se_mat, 1e-8) ** 2  # (B, M)
    # Initialize at the O(q)-invariant weighted mean
    c = -np.einsum("m,bmq->bq", w0, beta_mat)  # (B, q)
    for _ in range(15):
        diff = beta_mat + c[:, None, :]  # (B, M, q)
        d2 = np.sum(diff * diff, axis=2)  # (B, M)
        wt = w0[None, :] / (s2 + d2)  # (B, M) Cauchy IRLS weight (100% O(q)-invariant!)
        wt_sum = np.maximum(np.sum(wt, axis=1, keepdims=True), 1e-300)
        c_new = -np.einsum("bm,bmq->bq", wt, beta_mat) / wt_sum
        if float(np.max(np.abs(c_new - c))) <= 1e-10:
            c = c_new
            break
        c = c_new
    return c


def resolution_posterior(
    merges: np.ndarray,
    parent: np.ndarray,
    stop: np.ndarray,
    power: np.ndarray,
    lbf: np.ndarray,
    effect: np.ndarray,
    share: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean leaf effect and P(unchanged) averaged over all mixed-resolution partitions."""
    M = len(merges) + 1
    root = 2 * M - 2
    height, depth = np.zeros(root + 1, dtype=np.int64), np.zeros(root + 1, dtype=np.int64)
    for t, (a, b) in enumerate(merges.tolist(), start=M):
        height[t] = 1 + max(height[a], height[b])
    for v in range(root - 1, -1, -1):
        depth[v] = 1 + depth[parent[v]]
    p, lbf, power, effect = share[:, None], lbf.T[:, None], power.T[:, None], effect.T[:, None]
    with np.errstate(divide="ignore"):
        log_s, log_go = np.log(stop)[:, None, None], np.log1p(-stop)[:, None, None]
        F = np.logaddexp(np.log1p(-p), np.log(p) + lbf)
        same, changed = np.exp(np.log1p(-p) - F), np.exp(np.log(p) + lbf - F)
    W = np.concatenate([F, np.zeros((1,) + F.shape[1:])])
    here = np.ones_like(F)
    for level in range(1, height[root] + 1):
        t = np.flatnonzero(height == level)
        W[t] = power[t - M] * (W[merges[t - M, 0]] + W[merges[t - M, 1]])
        t = t[t < root]
        one = log_s[t] + F[t]
        W[t] = np.logaddexp(one, log_go[t] + W[t])
        here[t] = np.exp(one - W[t])
    go, e, u = np.ones_like(W), np.zeros_like(W), np.zeros_like(W)
    for level in range(1, depth.max() + 1):
        v = np.flatnonzero(depth == level)
        q = parent[v]
        at = go[q] * here[v]
        go[v] = go[q] - at
        e[v] = e[q] + at * changed[v] * effect[v]
        u[v] = u[q] + at * same[v]
    w = np.exp(W[root] - logsumexp(W[root], axis=0))
    return np.einsum("jb,mjb->bm", w, e[:M]), np.einsum("jb,mjb->bm", w, u[:M])


class Communities:
    """Unified multi-resolution community inference engine (q >= 1) using Webb-6 Wild Cluster Bootstrap."""

    def __init__(
        self,
        qm,
        X0: np.ndarray,
        Xt: np.ndarray,
        log_offset: np.ndarray,
        v_tilde: np.ndarray,
        eigvals_L: np.ndarray,
        eigvecs_L: np.ndarray,
        tau_comp: float = 1.0,
        strata: np.ndarray | None = None,
        sample_blocks: np.ndarray | None = None,
        device: str = "cpu",
    ):
        G = np.asarray(qm.gram_leaves, dtype=np.float64)
        X0 = np.asarray(X0, dtype=np.float64)
        X0 = X0 / np.maximum(np.max(np.abs(X0), axis=0), 1e-300)
        Xt = np.asarray(Xt, dtype=np.float64)
        if Xt.ndim == 1:
            Xt = Xt[:, None]
        self.M = G.shape[0]
        self.q_dim = Xt.shape[1]
        self.merges, heights = overlap_tree(G, np.asarray(qm.leaf_centroids, dtype=np.float64), np.asarray(qm.leaf_iso_vars, dtype=np.float64))
        self.parent, self.stop = stopping_prior(self.merges, heights)
        CH, kap = pooled_counts(np.asarray(qm.C_leaf, dtype=np.float64), np.asarray(qm.kappa_leaf, dtype=np.float64), G, self.merges)
        self.reference_weight = v_tilde / np.maximum(v_tilde.sum(), 1e-300)
        self.deg = np.sqrt(np.maximum(G.sum(axis=1), 1e-30))
        self.eigval, self.evec, self.tau_comp = eigvals_L, eigvecs_L, float(tau_comp)
        self.torch_dev = _resolve_torch_device(device) if (device == "cuda" or (device == "auto" and self.M >= 200)) else None
        self._C_leaf_ref = np.asarray(qm.C_leaf, dtype=np.float64)
        self._node_count = np.sum(CH, axis=0)
        self._setup(fit_null_only_batch(CH, log_offset, X0, X0.shape[1] + self.q_dim, kappa=kap), X0, Xt, sample_blocks)

    def _setup(self, fit, X0: np.ndarray, Xt: np.ndarray, sample_blocks: np.ndarray | None) -> None:
        D, V = fit.W0.shape
        self.D, self.V = D, V
        sw = np.ascontiguousarray(np.sqrt(fit.W0).T)
        self.floor = np.maximum(fit.phi_min, 1e-4)
        U_n, sv_n, Vt_n = np.linalg.svd(sw[:, :, None] * X0[None, :, :], full_matrices=False)
        keep_n = sv_n > 1e-12 * sv_n[:, :1]
        self.nuisance = np.ascontiguousarray((U_n * keep_n[:, None, :]).transpose(2, 0, 1))
        h_nuis = np.clip(np.sum(self.nuisance ** 2, axis=0), 0.0, 0.999999)
        self.resid = self.off_nuisance((fit.score_resid / np.sqrt(fit.W0)).T[:, None].copy(), slice(None))[:, 0]
        self._empty_node = self._node_count <= 1e-12
        self._active_node = (~self._empty_node) & (np.sum(self.resid ** 2, axis=1) > 1e-12)
        if self.M >= 2 and bool(np.any(self._empty_node[:self.M])):
            a_i, b_i = self.merges[:-1, 0], self.merges[:-1, 1]
            tot_c = float(np.sum(self._node_count[:self.M]))
            self._active_node[self.M:] &= (~self._empty_node[a_i]) & (~self._empty_node[b_i]) & (self._node_count[self.M:] < tot_c * (1.0 - 1e-12))

        self.has_blocks = sample_blocks is not None
        self.block = np.arange(D, dtype=np.int64) if sample_blocks is None else np.unique(np.asarray(sample_blocks), return_inverse=True)[1]
        self.n_blk = int(self.block.max()) + 1
        self.Z_blk = (self.block == np.arange(self.n_blk)[:, None]).astype(np.float64)
        self.within_blk = self.has_blocks and any(np.ptp(Xt[z > 0.0], axis=0).max() > 0.0 for z in self.Z_blk)
        self.n_units = self.n_blk if self.has_blocks else D
        # Label-free canonical unit order (independent of donor/block string IDs; invariant to row shuffle, O(K) rotation, and scaling):
        _C_u = (self.Z_blk @ self._C_leaf_ref) if self.has_blocks else self._C_leaf_ref
        _sig_u = [
            (round(float(np.sum(_C_u[u])), 4), tuple(np.sort(np.round(_C_u[u], 5))[::-1].tolist()))
            for u in range(self.n_units)
        ]
        self.unit_ord = np.array(sorted(range(self.n_units), key=lambda u: _sig_u[u]), dtype=np.int64)
        _sig_s = [
            (round(float(np.sum(self._C_leaf_ref[d])), 4), tuple(np.sort(np.round(self._C_leaf_ref[d], 5))[::-1].tolist()))
            for d in range(D)
        ]
        _s_ord = np.array(sorted(range(D), key=lambda d: _sig_s[d]), dtype=np.int64)
        self._sample_rank = np.empty(D, dtype=np.int64)
        self._sample_rank[_s_ord] = np.arange(D)
        self.dim = float(max((self.n_blk if (self.has_blocks and not self.within_blk) else D) - X0.shape[1] - self.q_dim, 1))
        inv_x0 = np.einsum("vrp,vr,vrq->vpq", Vt_n, np.where(keep_n, 1.0 / np.maximum(sv_n, 1e-150) ** 2, 0.0), Vt_n)
        s2 = np.maximum(fit.sigma2_0, 0.0)
        act_leaf = ~self._empty_node[:self.M]
        s2_med = float(np.median(s2[:self.M][act_leaf])) if np.any(act_leaf) else float(np.median(s2[:self.M]))
        self._sw = sw

        if self.q_dim == 1:
            x = Xt[:, 0]
            self.contrast = self.off_nuisance((x[None, :] * sw)[:, None].copy(), slice(None))[:, 0]
            self.info = np.maximum(np.sum(self.contrast ** 2, axis=1), 1e-12)
            self.expected = np.maximum(np.sum(self.contrast ** 2 * (1.0 + sw ** 2 * (s2_med - s2)[:, None]), axis=1) / self.info ** 2, 1e-12)
            lev, df_bm = _block_contrast_leverage_1dof(
                self.Z_blk, fit.W0, (self.contrast / sw).T[None], X0, inv_x0, self.info[None],
                (self.contrast ** 2 / self.info[:, None] @ self.Z_blk.T).T[None], return_bm=True, df_cap=self.dim,
            )
            self.spread, self.df = 1.0 / (1.0 - lev[0].T), df_bm[0]

            beta_o = np.sum(self.resid * self.contrast, axis=1) / self.info
            r_alt = self.resid - beta_o[:, None] * self.contrast
            u_res = r_alt * self.contrast
            u_blk = u_res if not self.has_blocks else (u_res @ self.Z_blk.T)
            var_o = np.maximum(np.sum((u_blk ** 2) * self.spread, axis=1) / self.info ** 2, self.floor / self.info)
            self.beta_obs = beta_o
            self.var_obs = var_o

            u_psi = u_blk[:self.M] * np.sqrt(self.spread[:self.M]) / self.info[:self.M, None]
            u_psi -= np.mean(u_psi, axis=1, keepdims=True)
            self.lam_sure = float(
                _cal.correlated_sure_witness_batch(
                    beta_o[:self.M][None, :], np.sqrt(var_o[:self.M])[None, :],
                    u_psi.T[None, :, :], self.eigval, self.evec, tau_cap=self.tau_comp, leaf_degrees=self.deg ** 2,
                )[0][0]
            )

            c_unit = self.contrast / np.sqrt(self.info[:, None])
            U_full = np.concatenate([self.nuisance, c_unit[None, :, :]], axis=0)
            self._init_dos_completion(r_alt, U_full, sw)

            basis, _ = nuisance_basis(X0, rtol=1e-12)
            fold = self.Z_blk.T if (self.has_blocks and not self.within_blk) else (
                np.eye(D) - self.Z_blk.T @ (self.Z_blk / self.Z_blk.sum(axis=1, keepdims=True)) if self.has_blocks else np.eye(D)
            )
            off_q = lambda a: (a - (a @ basis) @ basis.T) @ fold
            q_n = off_q(self.resid / np.sqrt(1.0 - np.minimum(h_nuis, 0.9)))
            len_q = np.sqrt(np.sum(q_n ** 2, axis=1, keepdims=True))
            self.noise = np.where(len_q > 1e-10 * np.maximum(np.sqrt(np.sum(self.resid ** 2, axis=1, keepdims=True)), 1.0), q_n / np.maximum(len_q, 1e-300), 0.0)
            self.direction = off_q(x)
            self.direction /= max(float(np.linalg.norm(self.direction)), 1e-300)

            self._gpu = None
            if self.torch_dev is not None:
                import torch
                td = self.torch_dev
                self._gpu = {
                    "nuis": torch.as_tensor(self.nuisance, dtype=torch.float64, device=td),
                    "contrast": torch.as_tensor(self.contrast, dtype=torch.float64, device=td),
                    "info": torch.as_tensor(self.info, dtype=torch.float64, device=td),
                    "spread": torch.as_tensor(self.spread, dtype=torch.float64, device=td),
                    "Z_blk": torch.as_tensor(self.Z_blk, dtype=torch.float64, device=td) if self.has_blocks else None,
                    "block": torch.as_tensor(self.block, dtype=torch.long, device=td),
                    "h_u": torch.as_tensor(self._dos_h_u, dtype=torch.float64, device=td),
                    "z_self": torch.as_tensor(self._dos_z_self, dtype=torch.float64, device=td),
                    "z_peer": torch.as_tensor(self._dos_z_peer, dtype=torch.float64, device=td),
                    "sw_unit": torch.as_tensor(self._dos_sw_unit, dtype=torch.float64, device=td),
                    "r_within": torch.as_tensor(self._dos_r_within, dtype=torch.float64, device=td),
                }
        else:
            # Exact GL(q)-invariant canonicalization of Xt (0.00e+00 drift across all category orderings & codings)
            w_bar = np.maximum(np.mean(fit.W0[:, :self.M], axis=1), 1e-12)
            sw_bar = np.sqrt(w_bar)
            X0_bar = X0 * sw_bar[:, None]
            U0_b, sv0_b, _ = np.linalg.svd(X0_bar, full_matrices=False)
            U0_b = U0_b[:, sv0_b > 1e-12 * max(float(sv0_b[0]), 1e-30)]
            Tw_bar = Xt * sw_bar[:, None]
            if U0_b.shape[1] > 0:
                Tw_bar = Tw_bar - U0_b @ (U0_b.T @ Tw_bar)
            Qd, sd, _ = np.linalg.svd(Tw_bar, full_matrices=False)
            keep_q = sd > (np.finfo(np.float64).eps * max(D, self.q_dim) * max(float(sd[0]), 1e-30))
            self.r_q = int(np.sum(keep_q))
            if self.r_q == 0:
                self.r_q = 1
                Xp_can = np.zeros((D, 1), dtype=np.float64)
            else:
                Xp_can = (Qd[:, keep_q] / sw_bar[:, None]) * math.sqrt(float(D) / float(self.r_q))

            T_v = sw[:, :, None] * Xp_can[None, :, :]
            for u in self.nuisance:
                T_v = T_v - np.einsum("vdq,vd->vq", T_v, u)[:, None, :] * u[:, :, None]
            Q_v, s_v, Vt_v = np.linalg.svd(T_v, full_matrices=False)
            self.T_v = np.ascontiguousarray(T_v)
            self.Q_v = np.ascontiguousarray(Q_v)
            self.Vt_v = np.ascontiguousarray(Vt_v)
            self.s_v = np.maximum(s_v, 1e-12)
            self.info_inv = np.einsum("vkr,vk,vks->vrs", Vt_v, 1.0 / (self.s_v ** 2), Vt_v)
            self.tr_info = np.mean(self.s_v ** 2, axis=1)

            h_c = np.clip(np.sum(Q_v ** 2, axis=2), 0.0, 1.0)
            if self.has_blocks:
                h_blk_c = np.clip(h_c @ self.Z_blk.T, 0.0, 0.999) / max(self.r_q, 1)
                self.df = np.clip((np.sum(1.0 - h_blk_c, axis=1) ** 2) / np.maximum(np.sum((1.0 - h_blk_c) ** 2, axis=1), 1e-12), 1.0, self.dim)
            else:
                h_unit = np.clip(h_c / max(self.r_q, 1), 0.0, 0.999)
                self.df = np.clip((np.sum(1.0 - h_unit, axis=1) ** 2) / np.maximum(np.sum((1.0 - h_unit) ** 2, axis=1), 1e-12), 1.0, self.dim)
            self.expected = np.maximum(np.sum(h_c * (1.0 + sw ** 2 * (s2_med - s2)[:, None]), axis=1) / max(self.r_q, 1), 1e-12)

            u_obs = np.einsum("vdq,vd->vq", Q_v, self.resid)
            r_alt = self.resid - np.einsum("vdq,vq->vd", Q_v, u_obs)
            U_full = np.concatenate([self.nuisance, Q_v.transpose(2, 0, 1)], axis=0)
            self._init_dos_completion(r_alt, U_full, sw)

            # Precompute exact twin-sandwich unit design outer product sum_u h_u^2 (T_u T_u^T) for q >= 2!
            if self._dos_use_blk:
                # For between-block contrast, unit u's score direction is T_u[v, u, r] = sum_{d in u} T_v[v, d, r] * sw_unit[v, d]
                T_u = np.einsum("vdr,vd,ud->vur", self.T_v, self._dos_sw_unit, self.Z_blk)
            elif self.has_blocks:
                T_u = np.einsum("vdr,ud->vur", self.T_v, self.Z_blk)
            else:
                T_u = self.T_v
            # Map unit leverage h_u to block/unit axis for exact twin sandwich completion (1 + h_u)(sc sc^T) + h_u^2 * s2_pool * (T_u T_u^T)!
            if self.has_blocks and not self._dos_use_blk:
                h_meat = np.clip((self._dos_h_u @ self.Z_blk.T) / np.maximum(self.Z_blk.sum(axis=1)[None, :], 1.0), 0.0, 1.0)
            else:
                h_meat = self._dos_h_u
            self._omni_h_meat = np.ascontiguousarray(h_meat)  # (V, U_meat)
            self._omni_h2_TT = np.ascontiguousarray(np.einsum("vu,vur,vus->vrs", h_meat ** 2, T_u, T_u))  # (V, r_q, r_q)
            self._omni_denom_pool = np.ascontiguousarray(np.maximum(np.sum(1.0 - self._dos_h_u, axis=1), 1e-6))  # (V,)
            self.lam_sure = float(self.tau_comp * 0.1)
            self._gpu = None

    def _init_dos_completion(self, r_alt: np.ndarray, U_full: np.ndarray, sw: np.ndarray) -> None:
        """Exact zero-constant difference-of-squares leverage completion at the resampled unit level:
             z_boot[u] = W_u * sqrt(1 + h_u) * z_u + W'_u * h_u * z_peer[pick]
           satisfies (1 + h_u)(1 - h_u) + h_u^2 == 1 identically for every unclipped h_u in [0, 1],
           eliminating leverage clamps and discrete saturation switches across both donors and patient blocks.
        """
        V, D = r_alt.shape
        use_blk = self.has_blocks and not self.within_blk
        if use_blk:
            w_blk = (sw ** 2) @ self.Z_blk.T  # (V, n_blk)
            proj = np.einsum("pvd,vd,ud->pvu", U_full, sw, self.Z_blk)
            h_u = np.clip(np.sum(proj ** 2, axis=0) / np.maximum(w_blk, 1e-12), 0.0, 1.0)
            sw_unit = sw / np.sqrt(np.maximum(w_blk[:, self.block], 1e-12))
            z_u = ((r_alt * sw) @ self.Z_blk.T) / np.sqrt(np.maximum(w_blk, 1e-12))
            r_within = r_alt - z_u[:, self.block] * sw_unit
            can_ord = self.unit_ord
        else:
            h_u = np.clip(np.sum(U_full ** 2, axis=0), 0.0, 1.0)
            sw_unit = np.ones((V, D), dtype=np.float64)
            z_u = r_alt
            r_within = np.zeros((V, D), dtype=np.float64)
            if self.has_blocks:
                inv_ord = np.empty(self.n_units, dtype=np.int64)
                inv_ord[self.unit_ord] = np.arange(self.n_units)
                can_ord = np.lexsort((self._sample_rank, inv_ord[self.block]))
            else:
                can_ord = self.unit_ord

        one_m_h = np.maximum(1.0 - h_u, 0.0)
        z_self_raw = np.sqrt(1.0 + h_u) * z_u
        fl_self = np.maximum(1.0 - h_u * h_u, 0.0) * self.floor[:, None]
        z_self = np.where(np.abs(z_self_raw) > 1e-12, np.sign(z_self_raw), 1.0) * np.sqrt(np.maximum(z_self_raw ** 2, fl_self))

        # Only low-leverage units have non-zero peer sampling probability (raw_w = min_v((1 - h_u)^2));
        # guard denominator strictly for numerical safety on zero-probability units.
        z_peer_raw = np.where(one_m_h > 1e-12, z_u / np.sqrt(np.maximum(one_m_h, 1e-12)), 0.0)
        z_peer = np.where(np.abs(z_peer_raw) > 1e-12, np.sign(z_peer_raw), 1.0) * np.sqrt(np.maximum(z_peer_raw ** 2, self.floor[:, None]))

        U_eff = h_u.shape[1]
        raw_w = np.min(one_m_h ** 2, axis=0)
        if float(np.sum(raw_w)) <= 1e-12:
            raw_w = np.mean(one_m_h ** 2, axis=0)
        w_can = raw_w[can_ord]
        w_sum = float(np.sum(w_can))

        self._dos_use_blk = use_blk
        self._dos_U_eff = U_eff
        self._dos_h_u = np.ascontiguousarray(h_u)
        self._dos_z_self = np.ascontiguousarray(z_self)
        self._dos_z_peer = np.ascontiguousarray(z_peer)
        self._dos_sw_unit = np.ascontiguousarray(sw_unit)
        self._dos_r_within = np.ascontiguousarray(r_within)
        self._dos_can_ord = np.ascontiguousarray(can_ord)
        self._dos_has_peer = bool(w_sum > 1e-12 and float(np.max(h_u)) > 1e-12)
        self._dos_p_can = (w_can / w_sum) if w_sum > 1e-12 else np.full(U_eff, 1.0 / max(U_eff, 1))

    def off_nuisance(self, a: np.ndarray, s: slice) -> np.ndarray:
        for u in self.nuisance[:, s]:
            a -= np.einsum("vbd,vd->vb", a, u)[:, :, None] * u[:, None]
        return a

    def draw_wild(self, rng: np.random.Generator, n: int) -> np.ndarray:
        W_can = rng.choice(_WEBB6, size=(n, self.n_units))
        W_u = np.empty_like(W_can)
        W_u[:, self.unit_ord] = W_can
        return W_u

    def draw_peer_pack(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray | None]:
        if not self._dos_has_peer:
            return np.zeros((n, self.n_units), dtype=np.float64), None
        W2_u = self.draw_wild(rng, n)
        picks_can = rng.choice(self._dos_U_eff, size=(n, self._dos_U_eff), p=self._dos_p_can)
        picks = np.empty_like(picks_can)
        picks[:, self._dos_can_ord] = self._dos_can_ord[picks_can]
        return W2_u, picks

    def _build_R_cpu(self, s: slice, W_u: np.ndarray, W2_u: np.ndarray | None, peer_picks: np.ndarray | None) -> np.ndarray:
        W_d = W_u[:, self.block] if self.has_blocks else W_u
        W_eff = W_u if self._dos_use_blk else W_d
        z_boot = self._dos_z_self[s][:, None, :] * W_eff[None, :, :]
        if peer_picks is not None and W2_u is not None and self._dos_has_peer:
            W2_eff = W2_u if self._dos_use_blk else (W2_u[:, self.block] if self.has_blocks else W2_u)
            z_boot = z_boot + (self._dos_h_u[s][:, None, :] * W2_eff[None, :, :]) * self._dos_z_peer[s][:, peer_picks]
        if self._dos_use_blk:
            return z_boot[:, :, self.block] * self._dos_sw_unit[s][:, None, :] + self._dos_r_within[s][:, None, :] * W_d[None, :, :]
        return z_boot

    def _stats_1dof_chunk(self, s: slice, W_u: np.ndarray, W2_u: np.ndarray | None = None, peer_picks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        c, info = self.contrast[s][:, None], self.info[s][:, None]
        r = self.off_nuisance(self._build_R_cpu(s, W_u, W2_u, peer_picks), s)
        noise = r * c
        beta = np.sum(noise, axis=2) / info
        noise -= beta[:, :, None] * (c * c)
        if self.has_blocks:
            noise = np.einsum("vbd,ud->vbu", noise, self.Z_blk)
        noise *= noise
        noise *= self.spread[s][:, None]
        return beta, np.sum(noise, axis=2) / (info ** 2)

    def _stats_1dof_cuda(self, W_u: np.ndarray, n_nodes: int | None = None, W2_u: np.ndarray | None = None, peer_picks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        import torch
        g = self._gpu
        td = self.torch_dev
        K_v = self.V if n_nodes is None else int(n_nodes)
        B = len(W_u)
        W_u_t = torch.as_tensor(W_u, dtype=torch.float64, device=td)
        W_d_t = W_u_t[:, g["block"]] if self.has_blocks else W_u_t
        W_eff_t = W_u_t if self._dos_use_blk else W_d_t
        use_peer = peer_picks is not None and W2_u is not None and self._dos_has_peer
        if use_peer:
            W2_u_t = torch.as_tensor(W2_u, dtype=torch.float64, device=td)
            W2_eff_t = W2_u_t if self._dos_use_blk else (W2_u_t[:, g["block"]] if self.has_blocks else W2_u_t)
            pp_t = torch.as_tensor(peer_picks, dtype=torch.long, device=td)
        # Bound GPU scratch memory using the same CACHED float64 element budget as CPU tiling (bit-exact across tiles).
        width = max(1, min(K_v, (4 * CACHED) // max(B * max(self.D, self._dos_U_eff), 1)))
        beta_out = torch.empty((K_v, B), dtype=torch.float64, device=td)
        var_out = torch.empty((K_v, B), dtype=torch.float64, device=td)
        for s0 in range(0, K_v, width):
            s1 = min(s0 + width, K_v)
            z_boot = g["z_self"][s0:s1, None, :] * W_eff_t[None, :, :]
            if use_peer:
                z_boot = z_boot + (g["h_u"][s0:s1, None, :] * W2_eff_t[None, :, :]) * g["z_peer"][s0:s1][:, pp_t]
            if self._dos_use_blk:
                r = z_boot[:, :, g["block"]] * g["sw_unit"][s0:s1, None, :] + g["r_within"][s0:s1, None, :] * W_d_t[None, :, :]
            else:
                r = z_boot
            for u in g["nuis"]:
                uk = u[s0:s1]
                r = r - torch.einsum("vbd,vd->vb", r, uk)[:, :, None] * uk[:, None, :]
            c = g["contrast"][s0:s1, None, :]
            info = g["info"][s0:s1, None]
            noise = r * c
            beta_k = torch.sum(noise, dim=2) / info
            noise = noise - beta_k[:, :, None] * (c * c)
            if g["Z_blk"] is not None:
                noise = torch.einsum("vbd,ud->vbu", noise, g["Z_blk"])
            beta_out[s0:s1] = beta_k
            var_out[s0:s1] = torch.sum((noise * noise) * g["spread"][s0:s1, None, :], dim=2) / (info * info)
        return beta_out.T.cpu().numpy(), var_out.T.cpu().numpy()

    def _eb_moderate_ratio(self, ratio: np.ndarray, df_k: np.ndarray, K_v: int) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized Smyth EB variance-ratio moderation excluding empty/zero-residual nodes, pass-through
        empty-child clones, and active-subtree root from (d0, s0_sq) estimation while applying the learned
        prior consistently to non-empty clone nodes."""
        act = self._active_node[:K_v]
        n_act = int(np.sum(act))
        if n_act == K_v:
            if K_v >= 3:
                return smyth_eb_shrink_batch(ratio, np.broadcast_to(df_k[None, :], ratio.shape))
            return ratio.copy(), np.zeros(ratio.shape[0], dtype=np.float64)
        sp_post = np.ones_like(ratio)
        non_empty_other = (~self._empty_node[:K_v]) & (~act)
        if n_act >= 3:
            ratio_act = ratio[:, act]
            df_act = np.broadcast_to(df_k[None, act], (ratio.shape[0], n_act))
            sp_act, d0_b = smyth_eb_shrink_batch(ratio_act, df_act)
            sp_post[:, act] = sp_act
            if bool(np.any(non_empty_other)):
                df0 = np.maximum(df_act[:, 0], 1.0)
                s02_b = np.where(
                    d0_b >= 1e5,
                    sp_act[:, 0],
                    np.where(d0_b > 1e-12, ((d0_b + df0) * sp_act[:, 0] - df0 * ratio_act[:, 0]) / np.maximum(d0_b, 1e-12), 1.0),
                )
                s02_b = np.maximum(s02_b, 1e-4)
                df_cl = np.maximum(df_k[None, non_empty_other], 1.0)
                sp_cl = np.where(
                    (d0_b >= 1e5)[:, None],
                    s02_b[:, None],
                    (d0_b[:, None] * s02_b[:, None] + df_cl * ratio[:, non_empty_other]) / (d0_b[:, None] + df_cl),
                )
                sp_post[:, non_empty_other] = sp_cl
        else:
            d0_b = np.zeros(ratio.shape[0], dtype=np.float64)
            if n_act > 0:
                sp_post[:, act] = ratio[:, act]
            if bool(np.any(non_empty_other)):
                sp_post[:, non_empty_other] = ratio[:, non_empty_other]
        return sp_post, d0_b

    def evidence_1dof(self, W_u: np.ndarray | None = None, moderated: bool = True, leaves_only: bool = False, W2_u: np.ndarray | None = None, peer_picks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        K_v = self.M if leaves_only else self.V
        if W_u is None:
            beta, var = self.beta_obs[None, :K_v], self.var_obs[None, :K_v]
        else:
            if self._gpu is not None:
                beta, var = self._stats_1dof_cuda(W_u, n_nodes=K_v, W2_u=W2_u, peer_picks=peer_picks)
            else:
                n = len(W_u)
                width = max(1, CACHED // max(n * self.D, 1))
                with worker_pool(_cpu_worker_budget()) as pool:
                    parts = list(pool.map(lambda k: self._stats_1dof_chunk(slice(k, min(k + width, K_v)), W_u, W2_u=W2_u, peer_picks=peer_picks), range(0, K_v, width)))
                beta, var = tuple(np.concatenate(p).T for p in zip(*parts))
        fl_k, inf_k, exp_k, df_k = self.floor[:K_v], self.info[:K_v], self.expected[:K_v], self.df[:K_v]
        v_f = np.maximum(var, fl_k / inf_k)
        if moderated:
            ratio = np.maximum(v_f / exp_k[None, :], 1e-4)
            sp_post, d0_b = self._eb_moderate_ratio(ratio, df_k, K_v)
            vm = np.maximum(sp_post * exp_k[None, :], fl_k / inf_k)
            dfm = np.minimum(d0_b, 1e4)[:, None] + df_k[None, :]
        else:
            vm, dfm = v_f, np.broadcast_to(df_k[None, :], v_f.shape)
        se = np.sqrt(vm)
        bc = beta + _cauchy_mode_batch(beta[:, :self.M], np.maximum(se[:, :self.M], 1e-8), self.reference_weight)[:, None]
        t2, rr = (bc ** 2) / vm, 1.0 / (1.0 + LOG_EFFECT_VAR / vm)
        lbf = 0.5 * np.log(rr) + 0.5 * (dfm + 1.0) * (np.log1p(t2 / dfm) - np.log1p(t2 * rr / dfm))
        empty = self._empty_node[:K_v]
        has_empty = bool(np.any(empty))
        if (not leaves_only) and self.M >= 2:
            a_i, b_i = self.merges[:-1, 0], self.merges[:-1, 1]
            delta = bc[:, a_i] - bc[:, b_i]
            v_diff = vm[:, a_i] + vm[:, b_i]
            df_d = (v_diff ** 2) / np.maximum((vm[:, a_i] ** 2) / dfm[:, a_i] + (vm[:, b_i] ** 2) / dfm[:, b_i], 1e-12)
            pen = 0.5 * (df_d + 1.0) * np.log1p((delta ** 2) / (df_d * v_diff))
            if has_empty:
                pen = np.where((empty[a_i] | empty[b_i])[None, :], 0.0, pen)
            lbf = lbf.copy()
            lbf[:, self.M:] = lbf[:, self.M:] - pen
        eff = bc * LOG_EFFECT_VAR / (LOG_EFFECT_VAR + vm)
        z_stat = bc / se
        if has_empty:
            lbf = lbf.copy()
            eff = eff.copy()
            z_stat = z_stat.copy()
            lbf[:, empty] = 0.0
            eff[:, empty] = 0.0
            z_stat[:, empty] = 0.0
        return lbf, eff, z_stat

    def _stats_omni_chunk(
        self,
        s: slice,
        W_u: np.ndarray | None,
        W2_u: np.ndarray | None = None,
        peer_picks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T_k, iinv_k = self.T_v[s], self.info_inv[s]
        fl_k = self.floor[s]
        h_meat_k = self._omni_h_meat[s]
        h2_TT_k = self._omni_h2_TT[s]
        denom_p_k = self._omni_denom_pool[s]
        if W_u is None:
            r_arr = self.resid[s, None, :]
        else:
            r_arr = self.off_nuisance(self._build_R_cpu(s, W_u, W2_u, peer_picks), s)
        sc_t = np.matmul(r_arr, T_k)  # (v, b, r)
        beta_vbr = np.matmul(sc_t, iinv_k)  # (v, b, r), iinv_k symmetric
        beta_can = np.ascontiguousarray(beta_vbr.transpose(1, 0, 2))  # (b, v, r)
        ra = r_arr - np.matmul(beta_vbr, T_k.transpose(0, 2, 1))  # (v, b, d)
        # Exact twin difference-of-squares sandwich completion: (1 + h_u)(sc_u sc_u^T) + h_u^2 * s2_pool * (T_u T_u^T)
        if self.has_blocks:
            sc_u = np.stack([np.matmul(ra * T_k[:, None, :, r], self.Z_blk.T) for r in range(self.r_q)], axis=-1)
            if self._dos_use_blk:
                z_ra = np.matmul(ra * self._dos_sw_unit[s][:, None, :], self.Z_blk.T)
                s2_pool = np.sum(z_ra * z_ra, axis=2) / denom_p_k[:, None]
            else:
                s2_pool = np.sum(ra * ra, axis=2) / denom_p_k[:, None]
            s2_pool = np.maximum(s2_pool, fl_k[:, None])
            w_sc = sc_u * (1.0 + h_meat_k)[:, None, :, None]
            meat = np.matmul(w_sc.transpose(0, 1, 3, 2), sc_u) + s2_pool[:, :, None, None] * h2_TT_k[:, None, :, :]
        else:
            ra2 = ra * ra
            s2_pool = np.maximum(np.sum(ra2, axis=2) / denom_p_k[:, None], fl_k[:, None])
            TT_h = ((1.0 + h_meat_k)[:, :, None, None] * T_k[:, :, :, None] * T_k[:, :, None, :]).reshape(len(T_k), self.D, self.r_q * self.r_q)
            meat = np.matmul(ra2, TT_h).reshape(len(T_k), ra.shape[1], self.r_q, self.r_q) + s2_pool[:, :, None, None] * h2_TT_k[:, None, :, :]
        cov_vbrs = np.matmul(np.matmul(iinv_k[:, None, :, :], meat), iinv_k[:, None, :, :])
        cov_can = np.ascontiguousarray(cov_vbrs.transpose(1, 0, 2, 3))
        tr_wh = np.einsum("vrs,vbsr->bv", iinv_k, meat, optimize=True) / max(self.r_q, 1)
        return beta_can, cov_can, tr_wh

    def evidence_omni(self, W_u: np.ndarray | None = None, moderated: bool = True, leaves_only: bool = False, W2_u: np.ndarray | None = None, peer_picks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact GL(q)- & O(r_q)-invariant omnibus evidence with twin difference-of-squares sandwich covariance."""
        K_v = self.M if leaves_only else self.V
        iinv_k = self.info_inv[:K_v]
        exp_k, df_k, fl_k, tri_k = self.expected[:K_v], self.df[:K_v], self.floor[:K_v], self.tr_info[:K_v]
        n = 1 if W_u is None else len(W_u)
        width = max(1, CACHED // max(n * self.D * (max(self.r_q, 1) if self.has_blocks else 1), 1))
        if width >= K_v:
            beta_can, cov_can, tr_wh = self._stats_omni_chunk(slice(0, K_v), W_u, W2_u=W2_u, peer_picks=peer_picks)
        else:
            with worker_pool(_cpu_worker_budget()) as pool:
                parts = list(pool.map(
                    lambda k: self._stats_omni_chunk(slice(k, min(k + width, K_v)), W_u, W2_u=W2_u, peer_picks=peer_picks),
                    range(0, K_v, width),
                ))
            beta_can = np.concatenate([p[0] for p in parts], axis=1)
            cov_can = np.concatenate([p[1] for p in parts], axis=1)
            tr_wh = np.concatenate([p[2] for p in parts], axis=1)
        if moderated:
            ratio = np.maximum(tr_wh / exp_k[None, :], 1e-4)
            sp_post, d0_b = self._eb_moderate_ratio(ratio, df_k, K_v)
            d0_c = np.minimum(d0_b, 1e4)[:, None]
            df_c = df_k[None, :]
            non_empty = ~self._empty_node[:K_v]
            s0_sq = np.where(d0_c > 1e-12, np.maximum(((df_c + d0_c) * sp_post - df_c * ratio) / np.maximum(d0_c, 1e-12), 1e-4), ratio)
            if not bool(np.all(non_empty)):
                s0_sq = np.where(non_empty[None, :], s0_sq, 1.0)
            prior_cov = (s0_sq * exp_k[None, :])[:, :, None, None] * iinv_k[None, :, :, :]
            cov_eb = (df_c[:, :, None, None] * cov_can + d0_c[:, :, None, None] * prior_cov) / (df_c + d0_c)[:, :, None, None]
            tr_post = np.maximum(sp_post * exp_k[None, :], fl_k[None, :])
            w_fl = np.maximum(fl_k[None, :] / np.maximum(sp_post * exp_k[None, :], 1e-12), 1.0)
            cov_m = cov_eb * w_fl[:, :, None, None] + (1e-6 * tr_post / np.maximum(tri_k[None, :], 1e-12))[:, :, None, None] * np.eye(self.r_q)[None, None, :, :]
            dfm = d0_c + df_c
        else:
            tr_post = np.maximum(tr_wh, fl_k[None, :])
            dfm = np.broadcast_to(df_k[None, :], tr_wh.shape)
            scl = tr_post / np.maximum(tr_wh, 1e-12)
            cov_m = cov_can * scl[:, :, None, None] + (1e-6 * tr_post / np.maximum(tri_k[None, :], 1e-12))[:, :, None, None] * np.eye(self.r_q)[None, None, :, :]

        se_can = np.sqrt(np.maximum(np.einsum("bvrr->bv", cov_m) / max(self.r_q, 1), 1e-16))
        c_hat_q = _cauchy_mode_multi_batch(beta_can[:, :self.M, :], se_can[:, :self.M], self.reference_weight)
        beta_adj = beta_can + c_hat_q[:, None, :]

        inv_b = np.linalg.solve(cov_m, beta_adj[:, :, :, None])[..., 0]
        qF = np.maximum(np.sum(beta_adj * inv_b, axis=2), 0.0)
        rr = 1.0 / (1.0 + (LOG_EFFECT_VAR * tri_k[None, :]) / np.maximum(tr_post, 1e-12))
        lbf = 0.5 * self.r_q * np.log(rr) + 0.5 * (dfm + self.r_q) * (np.log1p(qF / dfm) - np.log1p(qF * rr / dfm))
        eff_norm = np.linalg.norm(beta_adj, axis=2) * (1.0 - rr)
        z_stat = np.sqrt(qF)
        empty = self._empty_node[:K_v]
        if bool(np.any(empty)):
            lbf = lbf.copy()
            eff_norm = eff_norm.copy()
            z_stat = z_stat.copy()
            lbf[:, empty] = 0.0
            eff_norm[:, empty] = 0.0
            z_stat[:, empty] = 0.0
        return lbf, eff_norm, z_stat

    def doubt(self, W_u: np.ndarray | None = None, W2_u: np.ndarray | None = None, peer_picks: np.ndarray | None = None) -> np.ndarray:
        """Multi-resolution P(unchanged) for FWER calls (Student-t split-consistency penalty for q = 1)."""
        if self.q_dim == 1:
            lbf, eff, z = self.evidence_1dof(W_u, moderated=True, leaves_only=False, W2_u=W2_u, peer_picks=peer_picks)
            if W_u is None:
                direction = self.direction[None, :]
            else:
                W_dir = W_u if (self.has_blocks and not self.within_blk) else (W_u[:, self.block] if self.has_blocks else W_u)
                direction = W_dir * self.direction[None, :]
                direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-300)
            pwr = shared_noise_power(self.merges, self.stop, self.noise, direction, z, self.dim)
            return resolution_posterior(self.merges, self.parent, self.stop, pwr, lbf, eff, lone_share(self.M))[1]
        lbf, eff, z = self.evidence_omni(W_u, moderated=True, leaves_only=False, W2_u=W2_u, peer_picks=peer_picks)
        return resolution_posterior(self.merges, self.parent, self.stop, np.ones((len(z), self.M - 1)), lbf, eff, lone_share(self.M))[1]

    def _rank_evidence_1dof(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unified Smyth-EB multi-scale Wakefield evidence and spike-and-slab posterior expected effect E[beta | data]."""
        K_v = self.V
        beta, var = self.beta_obs[None, :K_v], self.var_obs[None, :K_v]
        fl_k, inf_k, exp_k, df_k = self.floor[:K_v], self.info[:K_v], self.expected[:K_v], self.df[:K_v]
        v_f = np.maximum(var, fl_k / inf_k)
        ratio = np.maximum(v_f / exp_k[None, :], 1e-4)
        sp_post, d0_b = self._eb_moderate_ratio(ratio, df_k, K_v)
        vm = np.maximum(sp_post * exp_k[None, :], fl_k / inf_k)
        dfm = np.minimum(d0_b, 1e4)[:, None] + df_k[None, :]
        se = np.sqrt(vm)
        bc = beta + _cauchy_mode_batch(beta[:, :self.M], np.maximum(se[:, :self.M], 1e-8), self.reference_weight)[:, None]
        t2 = (bc ** 2) / vm
        lbfs, effs = [], []
        for W_s in _RANK_WAKEFIELD_SCALES:
            rr = 1.0 / (1.0 + W_s / vm)
            lbfs.append(0.5 * np.log(rr) + 0.5 * (dfm + 1.0) * (np.log1p(t2 / dfm) - np.log1p(t2 * rr / dfm)))
            effs.append(bc * (1.0 - rr))
        lstack = np.stack(lbfs, axis=0)
        estack = np.stack(effs, axis=0)
        mx = np.max(lstack, axis=0, keepdims=True)
        wt = np.exp(lstack - mx)
        lbf = mx[0] + np.log(np.mean(wt, axis=0))
        eff = np.sum((wt / np.maximum(np.sum(wt, axis=0, keepdims=True), 1e-300)) * estack, axis=0)
        empty = self._empty_node[:K_v]
        has_empty = bool(np.any(empty))
        if self.M >= 2:
            a_i, b_i = self.merges[:-1, 0], self.merges[:-1, 1]
            delta = bc[:, a_i] - bc[:, b_i]
            v_diff = vm[:, a_i] + vm[:, b_i]
            df_d = (v_diff ** 2) / np.maximum((vm[:, a_i] ** 2) / dfm[:, a_i] + (vm[:, b_i] ** 2) / dfm[:, b_i], 1e-12)
            pen = 0.5 * (df_d + 1.0) * np.log1p((delta ** 2) / (df_d * v_diff))
            if has_empty:
                pen = np.where((empty[a_i] | empty[b_i])[None, :], 0.0, pen)
            lbf = lbf.copy()
            lbf[:, self.M:] = lbf[:, self.M:] - pen
        z_stat = bc / se
        if has_empty:
            lbf = lbf.copy()
            eff = eff.copy()
            z_stat = z_stat.copy()
            lbf[:, empty] = 0.0
            eff[:, empty] = 0.0
            z_stat[:, empty] = 0.0
        return lbf, eff, z_stat

    def rank(self) -> tuple[np.ndarray, np.ndarray]:
        if self.q_dim == 1:
            lbf, exp_eff, z = self._rank_evidence_1dof()
            pwr = shared_noise_power(self.merges, self.stop, self.noise, self.direction[None, :], z, self.dim)
            effect = resolution_posterior(self.merges, self.parent, self.stop, pwr, lbf, exp_eff, shares(self.M))[0]
            return self.smooth(effect, self.lam_sure)[0], np.maximum(self.smooth(np.abs(effect), self.lam_sure), 0.0)[0]
        lbf, eff, z = self.evidence_omni(None, moderated=True)
        effect = resolution_posterior(self.merges, self.parent, self.stop, np.ones((1, self.M - 1)), lbf, eff, shares(self.M))[0]
        sm = np.maximum(self.smooth(np.abs(effect), self.lam_sure), 0.0)[0]
        return sm, sm

    def smooth(self, u: np.ndarray, lam: float) -> np.ndarray:
        return (((u * self.deg) @ self.evec) / (1.0 + lam * self.eigval)) @ self.evec.T / self.deg


def family_wise_p(
    com: Communities,
    masses: np.ndarray,
    alpha: float,
    seed: int,
    p_min_att: float = 0.0,
    n_draws: int | None = None,
    looks: int = 1,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Adaptive sequential Wilson-stopped (or fixed n_draws) family-wise p-value over Webb-6 Wild Cluster Bootstrap draws."""
    observed = com.doubt()[0]
    if p_min_att > alpha and n_draws is None:
        return np.ones(com.M, dtype=np.float64), observed, 0, False
    rng = np.random.default_rng(seed)
    hits, done, stage = np.zeros(com.M), 0, 1
    if n_draws is not None:
        target = int(n_draws)
        for k in range(0, target, TOGETHER):
            bs = min(TOGETHER, target - k)
            W_u = com.draw_wild(rng, bs)
            W2_u, picks = com.draw_peer_pack(rng, bs)
            lowest = np.min(com.doubt(W_u, W2_u=W2_u, peer_picks=picks), axis=1)
            hits += np.sum(lowest[:, None] <= observed * (1.0 + 1e-9), axis=0)
        done = target
        p = np.maximum((1.0 + hits) / (1.0 + done), p_min_att)
        return p, observed, done, False
    want = _initial_batch_size(alpha)
    lo_band = alpha / float(looks) if looks > 1 else alpha
    while True:
        for k in range(0, want, TOGETHER):
            bs = min(TOGETHER, want - k)
            W_u = com.draw_wild(rng, bs)
            W2_u, picks = com.draw_peer_pack(rng, bs)
            lowest = np.min(com.doubt(W_u, W2_u=W2_u, peer_picks=picks), axis=1)
            hits += np.sum(lowest[:, None] <= observed * (1.0 + 1e-9), axis=0)
        done += want
        p = np.maximum((1.0 + hits) / (1.0 + done), p_min_att)
        lo, hi = _wilson_score_interval(p, np.full(com.M, float(done)), float(norm.isf(0.5 * 0.01 * 6.0 / (math.pi * stage) ** 2)))
        crossing = (lo <= alpha) & (hi > lo_band)
        if masses[crossing].sum() <= 0.05 * alpha * masses.sum() or math.sqrt(alpha * (1.0 - alpha) / done) <= 0.05 * alpha:
            return p, observed, done, False
        want = min(done, 32768 - done)
        if want <= 0:
            return p, observed, done, True
        stage += 1


def multiresolution_inference(
    qm,
    X: np.ndarray,
    target_cols: list[int],
    log_offset: np.ndarray,
    v_tilde: np.ndarray,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float = 1.0,
    strata: np.ndarray | None = None,
    sample_blocks: np.ndarray | None = None,
    target_is_categorical: bool = False,
    n_draws: int | None = None,
    alpha: float = 0.05,
    seed: int = 0,
    device: str = "cpu",
    looks: int = 1,
) -> dict:
    """Unified multi-resolution DA ranking and family-wise calls for arbitrary q >= 1 contrasts."""
    M = np.asarray(qm.gram_leaves).shape[0]
    q_dim = len(target_cols)
    X0 = np.delete(X, target_cols, axis=1).astype(np.float64)
    Xt = X[:, target_cols].astype(np.float64)

    # Always compute exact_permutation_space_info BEFORE `if M < 2` using exact `strata` from build_design_matrix!
    pinfo = exact_permutation_space_info(Xt if q_dim > 1 else Xt[:, 0], strata, bool(target_is_categorical), sample_blocks=sample_blocks)
    p_min_att = float(pinfo.get("p_min_attainable", 0.0))
    b_orbit = int(pinfo.get("b_orbit", 0))

    if M < 2:
        return {
            "effect": np.zeros(M), "size": np.zeros(M), "p": np.ones(M), "obs_doubt": np.ones(M),
            "n_draws": 0, "n_draws_capped": False, "beta_raw": np.zeros(M), "se_raw": np.zeros(M), "lam_sure": 0.0,
            "p_min_attainable": p_min_att, "b_orbit": b_orbit,
        }
    if q_dim == 1:
        span = float(Xt[:, 0].max() - Xt[:, 0].min())
        if span <= 0.0:
            return {
                "effect": np.zeros(M), "size": np.zeros(M), "p": np.ones(M), "obs_doubt": np.ones(M),
                "n_draws": 0, "n_draws_capped": False, "beta_raw": np.zeros(M), "se_raw": np.zeros(M), "lam_sure": 0.0,
                "p_min_attainable": p_min_att, "b_orbit": b_orbit,
            }
        Xt_s = Xt / span
    else:
        span = 1.0
        Xt_s = Xt

    com = Communities(qm, X0, Xt_s, log_offset, v_tilde, eigvals_L, eigvecs_L, tau_comp=tau_comp, strata=strata, sample_blocks=sample_blocks, device=device)
    effect, size = com.rank()
    p, obs_doubt, n_used, capped = family_wise_p(com, np.asarray(qm.leaf_masses, dtype=np.float64), alpha, seed, p_min_att=p_min_att, n_draws=n_draws, looks=looks)
    beta_raw = (com.beta_obs[:M] / span) if q_dim == 1 else np.zeros(M, dtype=np.float64)
    se_raw = (np.sqrt(com.var_obs[:M]) / span) if q_dim == 1 else np.zeros(M, dtype=np.float64)
    return {
        "effect": effect / span,
        "size": size / span,
        "p": p,
        "obs_doubt": obs_doubt,
        "n_draws": n_used,
        "n_draws_capped": bool(capped),
        "beta_raw": beta_raw,
        "se_raw": se_raw,
        "lam_sure": com.lam_sure,
        "p_min_attainable": p_min_att,
        "b_orbit": b_orbit,
    }
