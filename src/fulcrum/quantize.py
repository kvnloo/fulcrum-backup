"""The populations that are reported, thread pools, and optional CUDA device resolution."""
from __future__ import annotations

import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.linalg  # noqa: F401  (loaded before the thread settings of the libraries are looked up)
from threadpoolctl import ThreadpoolController


class _Pools:
    """Pools of threads that are open now. While there are any, BLAS stays single-threaded."""
    lock, open, limit = threading.Lock(), 0, None


@contextmanager
def worker_pool(n: int):
    """n threads, in each of which BLAS stays single-threaded (avoids OpenBLAS AVX-512 oversubscription)."""
    with _Pools.lock:
        if _Pools.open == 0:
            _Pools.limit = _libraries().limit(limits=1, user_api="blas")
        _Pools.open += 1
    try:
        with ThreadPoolExecutor(max_workers=n) as pool:
            yield pool
    finally:
        with _Pools.lock:
            _Pools.open -= 1
            if _Pools.open == 0:
                _Pools.limit.restore_original_limits()


def bounded_map(pool, max_in_flight: int, fn, items):
    """Yield fn(item) in input order while keeping at most max_in_flight futures live in RAM."""
    limit = max(int(max_in_flight), 1)
    it = iter(items)
    pending = deque()
    for _ in range(limit):
        try:
            pending.append(pool.submit(fn, next(it)))
        except StopIteration:
            break
    while pending:
        fut = pending.popleft()
        try:
            pending.append(pool.submit(fn, next(it)))
        except StopIteration:
            pass
        yield fut.result()


@lru_cache(maxsize=1)
def _libraries() -> ThreadpoolController:
    return ThreadpoolController()


def _cpu_worker_budget() -> int:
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


def _resolve_torch_device(device: str):
    """Return a torch.device('cuda') when requested/available, else None for NumPy/CPU."""
    if device == "cpu":
        return None
    if device not in ("auto", "cuda"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    try:
        import torch
    except ImportError:
        if device == "cuda":
            raise RuntimeError("device='cuda' requested, but PyTorch is not installed.")
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    if device == "cuda":
        raise RuntimeError("device='cuda' requested, but no CUDA GPU is available.")
    return None


@dataclass
class QuantizedManifold:
    """Leaves of one tree and how the cells of the donors are shared out among them."""
    leaf_centroids: np.ndarray      # (M, K)
    leaf_iso_vars: np.ndarray       # (M,)
    leaf_masses: np.ndarray         # (M,) mean share of the donors' cells
    cell_leaf_hard: np.ndarray      # (N,) int32
    donor_codes: np.ndarray         # (N,) int32
    donor_names: np.ndarray         # (D,) str
    donor_counts: np.ndarray        # (D,) int64
    n_eff_donor: float
    cell_weights: np.ndarray        # (N,) float64
    C_leaf: np.ndarray              # (D, M) float64: cells by their memberships
    C2_leaf: np.ndarray             # (D, M) float64: sums of squared memberships
    kappa_leaf: np.ndarray          # (D, M) float64
    gram_leaves: np.ndarray         # (M, M) float64: weight of cells that belong to both leaves
    tree: object = None             # trees.Tree, of the places less origin
    origin: np.ndarray | None = None
    leaf_share: np.ndarray | None = None

    @classmethod
    def of(cls, tree, origin: np.ndarray, donor: np.ndarray, names: np.ndarray, n: np.ndarray, depth: float, weights: np.ndarray) -> QuantizedManifold:
        kappa = np.where(tree.counts > 1e-12, np.clip(tree.squares / np.maximum(tree.counts, 1e-12), 1e-4, 1.0), 1.0)
        return cls(
            tree.centre + origin, tree.spread, tree.mass, tree.leaf.astype(np.int32),
            donor.astype(np.int32), names, n, depth, weights,
            tree.counts, tree.squares, kappa, tree.overlap,
            tree, origin, tree.share,
        )


def project_leaf_values_streaming(
    Z: np.ndarray,
    qm: QuantizedManifold,
    leaf_values: np.ndarray,
    device: str = "auto",
    label: np.ndarray | None = None,
) -> np.ndarray:
    """Values of the leaves seen from every cell, by its memberships. label: annotated types of the cells, if they were given."""
    V = np.asarray(leaf_values, dtype=np.float64)
    if getattr(qm, "tree", None) is not None and getattr(qm, "origin", None) is not None:
        t_dev = _resolve_torch_device(device)
        _Z_arr = np.asarray(Z)
        _Z_rel = (_Z_arr - qm.origin.astype(np.float64)).astype(np.float32) if _Z_arr.dtype == np.float64 else (_Z_arr.astype(np.float32, copy=False) - qm.origin.astype(np.float32))
        out = qm.tree.spread_out(_Z_rel, V.reshape(len(V), -1), torch_dev=t_dev, label=label)
        return out[:, 0] if V.ndim == 1 else out
    M = len(qm.leaf_masses)
    if M == 1:
        out = np.repeat(V.reshape(1, -1), len(Z), axis=0)
        return out[:, 0] if V.ndim == 1 else out
    out = V.reshape(M, -1)[qm.cell_leaf_hard]
    return out[:, 0] if V.ndim == 1 else out
