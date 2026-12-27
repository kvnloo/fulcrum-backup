"""Donors brought to each other: cells of a donor move with the population they are in, by what separates it from the matching populations of the other donors, beyond chance.

In every pass the leaves of a tree are joined to about as many macro-populations as the data tell apart (heat trace), every two donors are matched by unbalanced optimal transport between
the centres of these (entropic; what has no counterpart stays unmatched), and the average displacement of a population over all peers is taken back as far as it is larger than its error."""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from .quantize import bounded_map, worker_pool
from .trees import Tree

PAIRS = 2 ** 20                  # numbers in one array of a batch of pairs: run time and memory only
TURNS, CLOSE = 200, 1e-6         # of the matching: accuracy only
PEERS = 128                      # donors that one is compared with, at most: run time only


def lower_quarter(d: np.ndarray) -> np.ndarray:
    """25th percentile of the finite numbers in every row, straight lines between them (nan if there are none)."""
    s = np.sort(d, axis=1)
    n = np.isfinite(d).sum(axis=1)
    at = 0.25 * np.maximum(n - 1, 0)
    low = at.astype(np.int64)
    a, b = (np.take_along_axis(s, np.minimum(i, d.shape[1] - 1)[:, None], axis=1)[:, 0] for i in (low, low + (at > low)))
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, a + (at - low) * (b - a), np.nan)


def match(D2: np.ndarray, valid: np.ndarray, eps: np.ndarray, rho: np.ndarray, la: np.ndarray, lb: np.ndarray, torch_dev=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if torch_dev is not None and D2.size >= 2 ** 16:
        import torch
        with torch.no_grad():
            d2t = torch.as_tensor(D2, dtype=torch.float64, device=torch_dev)
            vt = torch.as_tensor(valid, dtype=torch.bool, device=torch_dev)
            et = torch.as_tensor(eps, dtype=torch.float64, device=torch_dev)
            rt = torch.as_tensor(rho, dtype=torch.float64, device=torch_dev)[:, None]
            lat = torch.as_tensor(la, dtype=torch.float64, device=torch_dev)
            lbt = torch.as_tensor(lb, dtype=torch.float64, device=torch_dev)
            neg_inf = torch.tensor(float("-inf"), dtype=torch.float64, device=torch_dev)
            K = torch.where(vt, -d2t / et[:, None, None], neg_inf)
            top = K.max(dim=2).values
            top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
            K = torch.exp(K - top[:, :, None])
            a = torch.isfinite(lat) & vt.any(dim=2)
            b = torch.isfinite(lbt) & vt.any(dim=1)
            lat = torch.where(a, lat, torch.zeros_like(lat))
            lbt = torch.where(b, lbt, torch.zeros_like(lbt))
            base = (1.0 - rt) * top
            f = torch.where(a, torch.zeros_like(lat), neg_inf)
            g = torch.where(b, torch.zeros_like(lbt), neg_inf)
            v = torch.where(b, torch.ones_like(lbt), torch.zeros_like(lbt))
            done_mask = torch.zeros(len(D2), dtype=torch.bool, device=torch_dev)
            for turn in range(TURNS):
                kv = torch.bmm(K, v.unsqueeze(-1)).squeeze(-1).clamp_min(1e-300)
                new_f = torch.where(a, rt * (lat - torch.log(kv)) + base, neg_inf)
                new_f = torch.where(done_mask[:, None], f, new_f)
                u = torch.exp(new_f)
                uk = torch.bmm(u.unsqueeze(1), K).squeeze(1).clamp_min(1e-300)
                new_g = torch.where(b, rt * (lbt - torch.log(uk)), neg_inf)
                new_g = torch.where(done_mask[:, None], g, new_g)
                v = torch.exp(new_g)
                step_f = torch.nan_to_num((new_f - f).abs(), nan=0.0).max(dim=1).values
                step_g = torch.nan_to_num((new_g - g).abs(), nan=0.0).max(dim=1).values
                f, g = new_f, new_g
                if turn:
                    done_mask = done_mask | (torch.maximum(step_f, step_g) < CLOSE)
                    if done_mask.all():
                        break
            return f.cpu().numpy(), g.cpu().numpy(), top.cpu().numpy()
    """Transport plans of many pairs at once (pairs x M x M): entropic, with marginals that need not be met (rho = tau / (tau + eps)). Scalings in place of logarithms; the best partner of every
    row has kernel 1, so nothing overflows, and a row without a partner carries no mass."""
    K = np.where(valid, -D2 / eps[:, None, None], -np.inf)
    top = K.max(axis=2)
    top = np.where(np.isfinite(top), top, 0.0)
    K = np.exp(K - top[:, :, None])
    a, b = np.isfinite(la) & valid.any(axis=2), np.isfinite(lb) & valid.any(axis=1)
    la, lb, r = np.where(a, la, 0.0), np.where(b, lb, 0.0), rho[:, None]
    base = (1 - r) * top
    f, g = np.where(a, 0.0, -np.inf), np.where(b, 0.0, -np.inf)
    v = np.where(b, 1.0, 0.0)
    out_f, out_g, live = np.empty_like(f), np.empty_like(g), np.arange(len(D2))
    for turn in range(TURNS):
        new_f = np.where(a, r * (la - np.log(np.maximum((K @ v[:, :, None])[:, :, 0], 1e-300))) + base, -np.inf)
        u = np.exp(new_f)
        new_g = np.where(b, r * (lb - np.log(np.maximum((u[:, None] @ K)[:, 0], 1e-300))), -np.inf)
        v = np.exp(new_g)
        with np.errstate(invalid="ignore"):
            step = np.maximum(np.nan_to_num(np.abs(new_f - f), nan=0.0).max(axis=1), np.nan_to_num(np.abs(new_g - g), nan=0.0).max(axis=1))
        f, g = new_f, new_g
        done = step < CLOSE
        if turn and (done.all() or turn == TURNS - 1):
            out_f[live], out_g[live] = f, g
            break
        if turn and done.mean() > 0.5:                                # those that are done leave
            out_f[live[done]], out_g[live[done]] = f[done], g[done]
            s = ~done
            live, K, a, b, la, lb, r, base, f, g, v = (x[s] for x in (live, K, a, b, la, lb, r, base, f, g, v))
    return out_f, out_g, top


def macro(G: np.ndarray, lam: np.ndarray, vec: np.ndarray, tau: float) -> np.ndarray:
    """Macro-population of every leaf: about as many as the heat trace counts, by Ward's method on the diffusion coordinates."""
    M = len(G)
    some = (vec * vec).sum(axis=0) > 1e-12
    k = int(np.clip(round(float(np.exp(-tau * lam[some]).sum()) if some.any() else M), 2, M))
    if k >= M:
        return np.arange(M)
    Y = vec * np.exp(-0.5 * tau * lam)
    Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    return fcluster(linkage(pdist(Y), method="ward"), t=k, criterion="maxclust") - 1


def peers_of(n: np.ndarray, strata: np.ndarray | None, blocks: np.ndarray | None) -> np.ndarray:
    """Which donors one is compared with (donors x donors): not with others of its block, and with those of its stratum if there are any. If they are many, with so many of them, spread evenly
    over all in their order, which hangs on their cells alone."""
    D = len(n)
    unit = np.arange(D) if blocks is None else np.asarray(blocks)
    ok = (unit[:, None] != unit) & (n > 0) & (n[:, None] > 0)
    if strata is not None:
        same = ok & (np.asarray(strata)[:, None] == np.asarray(strata))
        ok = np.where(same.any(axis=1, keepdims=True), same, ok)
    for d in np.flatnonzero(ok.sum(axis=1) > PEERS):
        at = np.flatnonzero(ok[d])
        ok[d] = False
        ok[d, at[np.linspace(0, len(at) - 1, PEERS).astype(np.int64)]] = True
    return ok


def one_pass(Z: np.ndarray, code: np.ndarray, D: int, tree: Tree, peers: np.ndarray, threads: int, torch_dev=None) -> tuple[np.ndarray, np.ndarray]:
    """Z after one pass, and for every cell the share of its population that has no counterpart in other donors."""
    N, K = Z.shape
    of_leaf, leaf, iso = macro(tree.overlap, *tree.heat), tree.leaf, tree.spread
    M = int(of_leaf.max()) + 1
    at = code.astype(np.int64) * M + of_leaf[leaf]
    n = np.bincount(at, minlength=D * M).reshape(D, M).astype(np.float64)
    sums = np.zeros((D * M, K), dtype=np.float64)
    for s0 in range(0, N, 65536):
        s1 = min(s0 + 65536, N)
        at_b = at[s0:s1]
        sums += sp.csr_matrix((np.ones(s1 - s0, dtype=np.float32), at_b, np.arange(s1 - s0 + 1)), shape=(s1 - s0, D * M)).T.tocsr() @ Z[s0:s1].astype(np.float64)
    C = sums / np.maximum(n.ravel(), 1)[:, None]
    C_f32 = C.astype(np.float32)
    tr_sum = np.zeros(D * M, dtype=np.float64)
    for s0 in range(0, N, 65536):
        s1 = min(s0 + 65536, N)
        at_b = at[s0:s1]
        aw_b = Z[s0:s1] - C_f32[at_b]
        tr_sum += np.bincount(at_b, np.einsum("ij,ij->i", aw_b, aw_b, dtype=np.float64), minlength=D * M)
    tr = (tr_sum.reshape(D, M) / np.maximum(n - 1, 1)) * (n > 1)
    C = C.reshape(D, M, K)
    W, here = n / np.maximum(n.sum(axis=1, keepdims=True), 1), n > 0
    unit = max(float(np.median(iso)), 1e-12)
    known = np.where(n > 1, W, 0.0)
    pooled = np.where(known.sum(axis=0) > 1e-12, (known * tr).sum(axis=0) / np.maximum(known.sum(axis=0), 1e-12), K * unit)
    own = np.where(tr > 1e-12, tr, K * unit)
    middle = (C * here[:, :, None]).sum(axis=1) / np.maximum(here.sum(axis=1), 1)[:, None]
    Cc = C - middle[:, None]
    # how far apart the populations of a donor are: median distance to the nearest other one
    gap = np.full(D, math.sqrt(unit))
    sq, sqc = np.square(C).sum(axis=2), np.square(Cc).sum(axis=2)
    for s in range(0, D, max(PAIRS // (M * M), 1)):
        c, h = C[s:s + max(PAIRS // (M * M), 1)], here[s:s + max(PAIRS // (M * M), 1)]
        d = np.sqrt(np.maximum(np.square(c).sum(2)[:, :, None] + np.square(c).sum(2)[:, None] - 2 * c @ c.transpose(0, 2, 1), 0.0))
        d = np.where(h[:, :, None] & h[:, None], d, np.inf)
        d[:, np.arange(M), np.arange(M)] = np.inf
        near = np.where(h, d.min(axis=2), np.nan)
        for i in np.flatnonzero(h.sum(axis=1) > 1):
            gap[s + i] = max(float(np.nanmedian(near[i])), math.sqrt(unit))
    with np.errstate(divide="ignore"):
        lW = np.log(W)
    ia, ib = np.nonzero(np.triu(peers | peers.T, 1))
    step = max(PAIRS // (M * M), 1)

    def some(s):
        """What the pairs of donors from s on add to: displacements, shares that are matched and that are not, and log ratios of widths, for every donor and population."""
        a, b = ia[s:s + step], ib[s:s + step]
        ok = here[a][:, :, None] & here[b][:, None]
        far = lambda C, sq: np.where(ok, np.maximum(sq[a][:, :, None] + sq[b][:, None] - 2 * C[a] @ C[b].transpose(0, 2, 1), 0.0), np.inf)
        near = lambda D2: lower_quarter(np.sqrt(np.concatenate([D2.min(axis=2), D2.min(axis=1)], axis=1)))
        D2 = far(C, sq)
        raw, cent = near(D2), near(far(Cc, sqc))
        D2 = np.where(ok, D2, 0.0)
        half = 0.5 * np.maximum(0.5 * (gap[a] + gap[b]), math.sqrt(unit))                             # farther away the next population is another one
        alike = np.maximum(0.0, 1.0 - np.square(cent / np.maximum(half, 1e-12)))                      # do the two donors have the same geometry, whatever separates them as a whole?
        reach = np.minimum(raw, half) + alike * np.maximum(raw - half, 0.0)
        reach = np.where(np.isfinite(reach), np.maximum(reach, math.sqrt(unit)), math.sqrt(unit))
        tau = np.maximum(np.square(2 * reach), 4 * unit)
        eps = np.maximum(unit, 0.1 * tau)
        f, g, top = match(D2, ok, eps, tau / (tau + eps), lW[a], lW[b], torch_dev=torch_dev)
        with np.errstate(over="ignore", invalid="ignore"):
            P = np.where(ok, np.exp(np.clip(-D2 / eps[:, None, None] - top[:, :, None] + f[:, :, None] + g[:, None], -700, 50)), 0.0)
        out = [0.0] * 4
        for i, j, Q in ((a, b, P), (b, a, P.transpose(0, 2, 1))):
            got, count = Q.sum(axis=2), peers[i, j][:, None].astype(np.float64)
            alone, per = np.clip(1 - got / np.maximum(W[i], 1e-12), 0, 1), np.maximum(got, 1e-30)
            w = np.where((got > 1e-30) & here[i], (1 - alone) * count, 0.0)
            to = sp.csr_matrix((np.ones(len(i)), (i, np.arange(len(i)))), shape=(D, len(i)))
            away = ((C[i] - Q @ C[j] / per[:, :, None]) * w[:, :, None]).reshape(len(i), -1)
            ratio = 0.5 * np.log(np.maximum((Q @ own[j][:, :, None])[:, :, 0] / per, 1e-12) / np.maximum(own[i], 1e-12)) * w
            out = [x + to @ y for x, y in zip(out, (away, w, alone * count, ratio))]
        return out
    if torch_dev is not None:
        moved, matched, lost, wider = (sum(x) for x in zip(*(some(s) for s in range(0, len(ia), step))))
    else:
        with worker_pool(threads) as pool:
            moved, matched, lost, wider = (sum(x) for x in zip(*bounded_map(pool, threads, some, range(0, len(ia), step))))
    m = peers.sum(axis=1).astype(np.float64)
    one_out, birth = (m / (m + 1))[:, None], np.where(m[:, None] > 0, lost / np.maximum(m[:, None], 1), 0.0)
    ok = (matched > 1e-12) & (m[:, None] > 0)
    V = np.where(ok[:, :, None], (one_out / np.maximum(matched, 1e-12))[:, :, None] * moved.reshape(D, M, K), 0.0)
    # as much is taken back as is beyond the error of a mean of so many cells (James and Stein)
    size = np.square(V).sum(axis=2)
    keep = np.where(here & (size > 1e-18), (1 - birth) * np.maximum(0.0, 1 - one_out * np.maximum(pooled, K * unit * 1e-6) / np.maximum(n, 1) / np.maximum(size, 1e-18)), 0.0)
    u = np.where(ok & (n >= 4), one_out / np.maximum(matched, 1e-12) * wider, 0.0)
    grow = np.where((n >= 4) & (tr > 1e-12), (1 - birth) * np.maximum(0.0, 1 - one_out / (2 * np.maximum(n - 1, 1)) / np.maximum(u * u, 1e-18)), 0.0)
    scale = np.exp(np.clip(grow * u, -1.5, 1.5)).reshape(-1).astype(np.float32)
    centre, shift = C.reshape(D * M, K).astype(np.float32), (keep[:, :, None] * V).reshape(D * M, K).astype(np.float32)
    out_Z = np.empty_like(Z, dtype=np.float32)
    for s0 in range(0, N, 65536):
        s1 = min(s0 + 65536, N)
        at_b = at[s0:s1]
        mu_b = centre[at_b]
        out_Z[s0:s1] = (mu_b - shift[at_b]) + scale[at_b, None] * (Z[s0:s1] - mu_b)
    return out_Z, birth.ravel()[at]
