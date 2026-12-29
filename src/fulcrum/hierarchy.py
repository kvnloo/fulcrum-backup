"""The hierarchy in which leaves join: how it is built, and what is believed about each of its nodes, averaged over all resolutions at which it could be cut."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


def overlap_tree(G: np.ndarray, centroids: np.ndarray, iso_vars: np.ndarray, label: np.ndarray | None = None) -> np.ndarray:
    """Average linkage of leaves on overlap relative to chance p(ab) / (p(a) p(b)), falling back to nearest centroids: which nodes join, one after the other. label: annotated types of the leaves, if
    they are given: those of one type join before types do."""
    A = 0.5 * (np.asarray(G, dtype=np.float64) + np.asarray(G, dtype=np.float64).T)
    M = A.shape[0]
    w = A.sum(axis=1)
    np.fill_diagonal(A, 0.0)
    far = 1.0 + cdist(centroids, centroids, "sqeuclidean") / max(float(np.mean(iso_vars)) * centroids.shape[1], 1e-300)
    key = np.where(A > 0.0, A / np.maximum(np.outer(w, w), 1e-300), -far)
    late = None if label is None else (label[:, None] != label) * (1.0 + key.max() + far.max())      # keys lie between -max(far) and max(key)
    if late is not None:
        key -= late
    np.fill_diagonal(key, -np.inf)
    best = np.argmax(key, axis=1)
    val = key[np.arange(M), best]
    ids = np.arange(M)
    merges = np.empty((M - 1, 2), dtype=np.int64)
    for t in range(M - 1):
        i = int(np.argmax(val))
        i, j = min(i, int(best[i])), max(i, int(best[i]))
        merges[t] = ids[i], ids[j]
        A[i] += A[j]
        A[:, i] += A[:, j]
        A[i, i] = 0.0
        w[i] += w[j]
        far[i] = np.minimum(far[i], far[j])
        far[:, i] = far[i]
        dead = ~np.isfinite(val)
        dead[j] = True
        row = np.where(A[i] > 0.0, A[i] / np.maximum(w[i] * w, 1e-300), -far[i])
        if late is not None:
            row -= late[i]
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
    return merges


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


def stopping_prior(merges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For all nodes but the root: the parent, and the probability that a population is not divided further if it has come to that. Into how many populations the cells are divided nobody knows
    beforehand: the logarithm of their number is uniform."""
    M = len(merges) + 1
    parent = np.empty(2 * M - 2, dtype=np.int64)
    parent[merges[:, 0]] = parent[merges[:, 1]] = M + np.arange(M - 1)
    ends = np.log(np.concatenate([np.full(M, M), np.arange(M - 1, 0, -1)]).astype(np.float64))      # a node lasts from as many populations as there are when it forms to as many as when it joins
    begins = ends[parent]
    return parent, (ends[:-1] - begins) / (math.log(M) - begins)


def lone_share(M: int) -> np.ndarray:
    return np.array([(1.0 - 1.0 / M) / math.log(M)])


def resolution_posterior(
    merges: np.ndarray,
    parent: np.ndarray,
    stop: np.ndarray,
    power: np.ndarray,
    lbf: np.ndarray,
    effect: np.ndarray,
    share: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior mean leaf effect and P(unchanged) averaged over all mixed-resolution partitions; and P(unchanged) if every draw is divided into populations as the first one is."""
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
    def down(here):
        go, e, u = np.ones_like(W), np.zeros_like(W), np.zeros_like(W)
        for level in range(1, depth.max() + 1):
            v = np.flatnonzero(depth == level)
            q = parent[v]
            at = go[q] * here[v]
            go[v] = go[q] - at
            e[v] = e[q] + at * changed[v] * effect[v]
            u[v] = u[q] + at * same[v]
        return e[:M], u[:M]
    w = np.exp(W[root] - logsumexp(W[root], axis=0))
    (e, u), (_, as_first) = down(here), down(here[..., :1])
    return tuple(np.einsum("jb,mjb->bm", w, a) for a in (e, u, as_first))
