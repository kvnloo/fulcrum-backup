"""Dual-Regime Exchangeable Calibration, Correlated-Noise SURE Witness, and Exact BH."""
from __future__ import annotations
import itertools
import math
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t, f as f_dist, norm
from .glmm import NullOnlyFit, laplace_score_newton, smyth_eb_shrink, smyth_eb_shrink_batch
from .gauge import stage2_asymmetric_eb_gauge_batch, _cauchy_mode_batch, _multivariate_cauchy_mode_residual_batch, assess_gauge_ambiguity
from .gauge import stage2_omnibus_eb_vec


def _scale_norm_mat(arr: np.ndarray) -> np.ndarray:
    """Column-wise affine-normalize a 1D or 2D finite array to [0, 1] (ignoring ULP rounding on constant columns)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        lo = float(np.min(a))
        sp = float(np.max(a)) - lo
        return np.zeros_like(a) if sp <= 1e-12 * max(float(np.max(np.abs(a))), 1.0) else (a - lo) / sp
    out = np.zeros_like(a)
    for j in range(a.shape[1]):
        lo = float(np.min(a[:, j]))
        sp = float(np.max(a[:, j])) - lo
        if sp > 1e-12 * max(float(np.max(np.abs(a[:, j]))), 1.0):
            out[:, j] = (a[:, j] - lo) / sp
    return out


def _encode_target_rows(x_target: np.ndarray) -> np.ndarray:
    """Encode 1D or 2D categorical target rows into scale-invariant integer level codes."""
    arr = _scale_norm_mat(x_target)
    if arr.ndim == 1:
        _, inv = np.unique(np.round(arr, 6), return_inverse=True)
        return inv.astype(np.int64)
    keys = [tuple(np.round(arr[i], 6)) for i in range(arr.shape[0])]
    ka = np.empty(len(keys), dtype=object)
    ka[:] = keys
    _, inv = np.unique(ka, return_inverse=True)
    return inv.astype(np.int64)


def _block_permutation_plan(
    x_target: np.ndarray,
    batch_strata: np.ndarray | None,
    sample_blocks: np.ndarray | None,
) -> tuple[str, list[np.ndarray], np.ndarray]:
    """
    Determine exact exchangeable permutation units respecting optional sample_blocks (e.g. patient_id):
      - No blocks: permute samples within each batch stratum ('sample').
      - Target constant within every block (between-block contrast, e.g. disease with repeated biopsies):
        permute whole blocks within block-level strata ('between_block') if strata are also constant within blocks.
      - Target varies within blocks (within-block contrast, e.g. paired biopsies per patient):
        permute samples strictly within each block ('within_block').
    Returns (mode, unit_groups, blk_inv_or_range).
    """
    D = x_target.shape[0]
    t_codes = _encode_target_rows(x_target)
    if sample_blocks is None:
        if batch_strata is None:
            return "none", [], np.arange(D, dtype=np.int64)
        groups = [np.where(batch_strata == s)[0] for s in np.unique(batch_strata)]
        return "sample", groups, np.arange(D, dtype=np.int64)

    _, blk_inv = np.unique(np.asarray(sample_blocks), return_inverse=True)
    n_blks = int(blk_inv.max()) + 1
    blk_members = [np.where(blk_inv == g)[0] for g in range(n_blks)]
    const_in_blk = all(len(np.unique(t_codes[idx])) == 1 for idx in blk_members)
    if const_in_blk:
        if batch_strata is None:
            return "none", [], blk_inv
        # Check whether batch_strata is constant within every block
        if not all(len(np.unique(batch_strata[idx])) == 1 for idx in blk_members):
            return "none", [], blk_inv
        blk_strata = np.array([int(batch_strata[idx[0]]) for idx in blk_members], dtype=np.int64)
        groups = [np.where(blk_strata == s)[0] for s in np.unique(blk_strata)]
        return "between_block", groups, blk_inv
    else:
        # Target varies within blocks: if batch_strata exists, stratify within (block, stratum)
        if batch_strata is None:
            return "none", [], blk_inv
        keys = [(int(blk_inv[d]), int(batch_strata[d])) for d in range(D)]
        ka = np.empty(D, dtype=object)
        ka[:] = keys
        _, g_inv = np.unique(ka, return_inverse=True)
        groups = [np.where(g_inv == g)[0] for g in range(int(g_inv.max()) + 1)]
        return "within_block", groups, blk_inv


def _label_symmetry_info(
    U_base: np.ndarray, unit_codes: np.ndarray, groups: list[np.ndarray]
) -> tuple[int, tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Global stratum-preserving label-relabeling symmetry group for q >= 2 affine-simplex omnibus designs."""
    q = U_base.shape[1] if U_base.ndim == 2 else 0
    K = int(unit_codes.max()) + 1 if unit_codes.size > 0 else 0
    if q < 2 or K != q + 1:
        return 1, (), ()
    first_idx = [int(np.flatnonzero(unit_codes == c)[0]) for c in range(K)]
    s_aff = np.linalg.svd(np.column_stack([np.ones(K), _scale_norm_mat(U_base)[first_idx]]), compute_uv=False)
    if s_aff.size < K or float(s_aff[-1]) <= np.finfo(np.float64).eps * K * max(float(s_aff[0]), 1.0):
        return 1, (), ()
    by_prof: dict[tuple[int, ...], list[int]] = {}
    for c in range(K):
        by_prof.setdefault(tuple(int(np.sum(unit_codes[grp] == c)) for grp in groups), []).append(c)
    sym_size = math.prod(math.factorial(len(m)) for m in by_prof.values() if len(m) > 1)
    if sym_size <= 1:
        return 1, (), ()
    pools = tuple(tuple(sorted(m)) for m in by_prof.values())
    cid_map = {c: cid for cid, pool in enumerate(pools) for c in pool}
    return sym_size, tuple(cid_map[c] for c in range(K)), pools


def exact_permutation_space_info(
    x_target: np.ndarray,
    batch_strata: np.ndarray | None,
    target_is_categorical: bool,
    sample_blocks: np.ndarray | None = None,
) -> dict:
    """
    Exact combinatorial characterization of the stratified randomization group for x_target.
    Returns exact arbitrary-precision counts:
      - b_exact: total distinct labeled permutations in the stratified group (0 if non-discrete/unstratifiable)
      - neg_symmetric: True iff 1-DoF global negation (2*mean(u) - u) preserves the multiset in every stratum
      - label_sym_size: order of the global stratum-preserving label-relabeling symmetry group for q >= 2 affine-simplex designs
      - b_orbit: exact number of distinct equivalence classes (b_exact // 2 if neg_symmetric else b_exact // label_sym_size)
      - b_nontrivial: exact number of non-trivial null orbits excluding the observed orbit (max(b_orbit - 1, 0))
      - p_min_attainable: exact combinatorial minimum attainable permutation p-value (1 / b_orbit if discrete else 0.0)
    """
    arr = np.asarray(x_target, dtype=np.float64)
    is_1d = arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1)
    X2 = arr[:, None] if arr.ndim == 1 else arr
    if not target_is_categorical or batch_strata is None:
        return {
            "b_exact": 0,
            "neg_symmetric": False,
            "label_sym_size": 1,
            "b_orbit": 0,
            "b_nontrivial": 0,
            "p_min_attainable": 0.0,
            "mode": "none",
            "groups": [],
            "blk_inv": np.arange(X2.shape[0], dtype=np.int64),
        }
    mode, groups, blk_inv = _block_permutation_plan(x_target, batch_strata, sample_blocks)
    if mode == "none" or len(groups) == 0:
        return {
            "b_exact": 0,
            "neg_symmetric": False,
            "label_sym_size": 1,
            "b_orbit": 0,
            "b_nontrivial": 0,
            "p_min_attainable": 0.0,
            "mode": mode,
            "groups": groups,
            "blk_inv": blk_inv,
        }
    if mode == "between_block":
        n_blks = int(blk_inv.max()) + 1
        blk_first = np.array([np.where(blk_inv == g)[0][0] for g in range(n_blks)], dtype=np.int64)
        U_base = X2[blk_first]
    else:
        U_base = X2

    unit_codes = _encode_target_rows(U_base)
    total = 1
    for grp in groups:
        xs = unit_codes[grp]
        _, counts = np.unique(xs, return_counts=True)
        if len(counts) <= 1:
            continue
        num = math.factorial(len(xs))
        den = 1
        for c in counts:
            den *= math.factorial(int(c))
        total *= num // den

    neg_sym = False
    if is_1d and total >= 2:
        u1 = _scale_norm_mat(U_base[:, 0])
        if len(np.unique(np.round(u1, 6))) >= 2:
            m_u = float(np.mean(u1))
            neg_sym = True
            for grp in groups:
                g_orig = np.sort(np.round(u1[grp], 6))
                g_neg = np.sort(np.round(2.0 * m_u - u1[grp], 6))
                if not np.array_equal(g_orig, g_neg):
                    neg_sym = False
                    break

    label_sym_size = _label_symmetry_info(U_base, unit_codes, groups)[0] if ((not is_1d) and total >= 2) else 1
    b_orbit = (total // 2) if neg_sym else (total // label_sym_size)
    b_nontrivial = max(b_orbit - 1, 0)
    p_min = 0.0 if b_orbit > 10**18 else (1.0 / float(b_orbit) if b_orbit > 0 else 0.0)
    return {
        "b_exact": int(total),
        "neg_symmetric": bool(neg_sym),
        "label_sym_size": int(label_sym_size),
        "b_orbit": int(b_orbit),
        "b_nontrivial": int(b_nontrivial),
        "p_min_attainable": float(p_min),
        "mode": mode,
        "groups": groups,
        "blk_inv": blk_inv,
    }


def _unique_multiset_perms(vals_codes: np.ndarray):
    """Yield all distinct permutations of a 1D integer code array in deterministic lexicographic order."""
    uniq, counts = np.unique(vals_codes, return_counts=True)
    n = len(vals_codes)
    if len(uniq) <= 1:
        yield tuple(vals_codes.tolist())
        return
    if len(uniq) == 2:
        u0, u1 = int(uniq[0]), int(uniq[1])
        c1 = int(counts[1])
        for idxs in itertools.combinations(range(n), c1):
            arr = [u0] * n
            for idx in idxs:
                arr[idx] = u1
            yield tuple(arr)
        return
    rem = {int(u): int(c) for u, c in zip(uniq, counts)}
    keys_sorted = sorted(rem.keys())
    buf = [0] * n

    def _rec(pos: int):
        if pos == n:
            yield tuple(buf)
            return
        for k in keys_sorted:
            if rem[k] > 0:
                rem[k] -= 1
                buf[pos] = k
                yield from _rec(pos + 1)
                rem[k] += 1

    yield from _rec(0)


class StratifiedPermutationStream:
    """
    Exact sequential stream of distinct non-trivial stratified permutation orbits.
    Deduplicates symmetric 1-DoF sign-flip pairs {x, -x} into single canonical orbits and
    transitions seamlessly to deterministic exact exhaustion whenever cumulative draws cover
    the finite permutation space (zero arbitrary enum_cap).
    """

    def __init__(
        self,
        x_target: np.ndarray,
        batch_strata: np.ndarray,
        rng: np.random.Generator,
        sample_blocks: np.ndarray | None = None,
    ):
        arr = np.asarray(x_target, dtype=np.float64)
        self.is_1d = arr.ndim == 1
        X2 = arr[:, None] if self.is_1d else arr
        self.D, self.q = X2.shape
        self.rng = rng
        info = exact_permutation_space_info(x_target, batch_strata, True, sample_blocks=sample_blocks)
        self.info = info
        self.mode = info["mode"]
        self.groups = info["groups"]
        self.blk_inv = info["blk_inv"]
        self.neg_symmetric = bool(info["neg_symmetric"])
        self.b_nontrivial = int(info["b_nontrivial"])
        self.b_enum_total = self.b_nontrivial

        if self.mode == "between_block":
            n_blks = int(self.blk_inv.max()) + 1
            blk_first = np.array([np.where(self.blk_inv == g)[0][0] for g in range(n_blks)], dtype=np.int64)
            self.U_base = X2[blk_first].copy()
        else:
            self.U_base = X2.copy()

        self.label_sym_size = int(info.get("label_sym_size", 1))
        self._class_of: tuple[int, ...] = ()
        self._class_pools: tuple[tuple[int, ...], ...] = ()
        self._sym_pools: tuple[tuple[int, ...], ...] = ()
        self._base_codes: np.ndarray | None = None
        self._code_rows: np.ndarray | None = None
        self._codes_u8 = False
        self._active_grp_codes: list[tuple[np.ndarray, np.ndarray]] = []
        if self.label_sym_size > 1:
            t_codes = _encode_target_rows(self.U_base)
            _, self._class_of, self._class_pools = _label_symmetry_info(self.U_base, t_codes, self.groups)
            self._sym_pools = tuple(p for p in self._class_pools if len(p) > 1)
            K = int(t_codes.max()) + 1
            self._codes_u8 = K <= 256
            self._base_codes = t_codes.astype(np.uint8) if self._codes_u8 else t_codes
            self._code_rows = np.array(
                [self.U_base[int(np.flatnonzero(t_codes == c)[0])] for c in range(K)], dtype=np.float64
            )
            self._active_grp_codes = [
                (grp, self._base_codes[grp])
                for grp in self.groups
                if len(grp) > 1 and np.any(self._base_codes[grp] != self._base_codes[grp[0]])
            ]
        self.mean_u = float(np.mean(self.U_base[:, 0])) if self.neg_symmetric else 0.0
        self.seen: set[tuple | bytes] = {
            self._canon_codes_key(self._base_codes) if self._base_codes is not None else self._canon_key(self.U_base)
        }
        self.n_emitted = 0
        self.exact_complete = self.b_nontrivial <= 0

    _ID_LUT = bytes(range(256))

    def _canon_codes_key(self, codes: np.ndarray) -> bytes:
        if self._codes_u8:
            raw = codes.tobytes() if codes.dtype == np.uint8 else codes.astype(np.uint8).tobytes()
            lut = bytearray(self._ID_LUT)
            for pool in self._sym_pools:
                present = sorted((pos, c) for c in pool if (pos := raw.find(c)) >= 0)
                for dst, (_, src) in zip(pool, present):
                    lut[src] = dst
            return raw.translate(lut)
        lut_arr = np.arange(len(self._class_of), dtype=np.int64)
        for pool in self._sym_pools:
            present = sorted((int(nz[0]), c) for c in pool if (nz := np.flatnonzero(codes == c)).size)
            for dst, (_, src) in zip(pool, present):
                lut_arr[src] = dst
        return lut_arr[codes].tobytes()

    def _materialize_codes(self, code_list: list) -> np.ndarray:
        if not code_list:
            return np.empty((0, self.D, self.q), dtype=np.float64)
        assert self._code_rows is not None
        codes_mat = np.asarray(code_list, dtype=np.uint8 if self._codes_u8 else np.intp)
        if self.mode == "between_block":
            codes_mat = codes_mat[:, self.blk_inv]
        return self._code_rows[codes_mat]

    def _canon_key(self, U_arr: np.ndarray) -> tuple | bytes:
        if self.label_sym_size > 1:
            return self._canon_codes_key(_encode_target_rows(U_arr))
        Un = _scale_norm_mat(U_arr)
        if self.neg_symmetric:
            u = Un[:, 0]
            m_u = float(np.mean(u))
            k1 = tuple(np.round(u, 6).tolist())
            k2 = tuple(np.round(2.0 * m_u - u, 6).tolist())
            return k1 if k1 <= k2 else k2
        return tuple(np.round(Un.ravel(), 6).tolist())

    def _enumerate_remaining(self) -> np.ndarray:
        if self.label_sym_size > 1:
            assert self._base_codes is not None
            t_codes = self._base_codes
            pos_in_pool = {c: i for pool in self._class_pools for i, c in enumerate(pool)}
            unit_grp, rem, grp_keys = [0] * len(t_codes), [], []
            for gi, grp in enumerate(self.groups):
                ug, cg = np.unique(t_codes[grp], return_counts=True)
                rem.append({int(u): int(c) for u, c in zip(ug, cg)})
                grp_keys.append([int(u) for u in ug])
                for pos_u in grp:
                    unit_grp[int(pos_u)] = gi
            buf = t_codes.tolist()
            active = [i for i in range(len(t_codes)) if len(grp_keys[unit_grp[i]]) > 1]
            nf_arr = [0] * len(self._class_pools)
            accepted_sym: list[list[int]] = []
            seen, use_u8 = self.seen, self._codes_u8

            def _rec(k: int) -> None:
                if k == len(active):
                    key = bytes(buf) if use_u8 else np.asarray(buf, dtype=np.int64).tobytes()
                    if key not in seen:
                        seen.add(key)
                        accepted_sym.append(buf.copy())
                    return
                pos = active[k]
                gi = unit_grp[pos]
                r_g = rem[gi]
                for c in grp_keys[gi]:
                    cid, pi = self._class_of[c], pos_in_pool[c]
                    if r_g[c] <= 0 or pi > nf_arr[cid]:
                        continue
                    inc = int(pi == nf_arr[cid])
                    r_g[c] -= 1
                    buf[pos] = c
                    nf_arr[cid] += inc
                    _rec(k + 1)
                    nf_arr[cid] -= inc
                    r_g[c] += 1

            _rec(0)
            self.n_emitted += len(accepted_sym)
            self.exact_complete = True
            return self._materialize_codes(accepted_sym)

        t_codes = _encode_target_rows(self.U_base)
        code_to_row: dict[int, np.ndarray] = {}
        for idx_u, cd in enumerate(t_codes):
            icd = int(cd)
            if icd not in code_to_row:
                code_to_row[icd] = self.U_base[idx_u].copy()
        per_grp_lists = [list(_unique_multiset_perms(t_codes[grp])) for grp in self.groups]
        plist: list[np.ndarray] = []
        for combo in itertools.product(*per_grp_lists):
            Up = self.U_base.copy()
            for grp, perm_codes in zip(self.groups, combo):
                for pos_j, cd in enumerate(perm_codes):
                    Up[grp[pos_j]] = code_to_row[cd]
            key = self._canon_key(Up)
            if key not in self.seen:
                self.seen.add(key)
                Xp_draw = Up[self.blk_inv] if self.mode == "between_block" else Up
                plist.append(Xp_draw[:, 0] if self.is_1d else Xp_draw)
        self.n_emitted += len(plist)
        self.exact_complete = True
        if len(plist) == 0:
            shape = (0, self.D) if self.is_1d else (0, self.D, self.q)
            return np.empty(shape, dtype=np.float64)
        return np.stack(plist, axis=0)

    def draw_batch(self, n_want: int) -> tuple[np.ndarray, bool]:
        """Draw up to n_want new distinct non-trivial orbits; returns (draws, exact_complete)."""
        if self.exact_complete or n_want <= 0 or self.mode == "none" or len(self.groups) == 0:
            self.exact_complete = True
            shape = (0, self.D) if self.is_1d else (0, self.D, self.q)
            return np.empty(shape, dtype=np.float64), True

        if self.n_emitted + n_want > (self.b_enum_total // 2):
            return self._enumerate_remaining(), True

        max_tries = max(n_want * 25, 2000)
        if self.label_sym_size > 1:
            assert self._base_codes is not None
            base_c, active_grps = self._base_codes, self._active_grp_codes
            single_full = len(active_grps) == 1 and len(active_grps[0][0]) == len(base_c)
            accepted: list[np.ndarray] = []
            seen, rng, canon = self.seen, self.rng, self._canon_codes_key
            for _ in range(max_tries):
                if single_full:
                    p_codes = rng.permutation(base_c)
                else:
                    p_codes = base_c.copy()
                    for grp, gbc in active_grps:
                        p_codes[grp] = rng.permutation(gbc)
                key = canon(p_codes)
                if key not in seen:
                    seen.add(key)
                    accepted.append(p_codes)
                    if len(accepted) >= n_want:
                        break
            self.n_emitted += len(accepted)
            if self.n_emitted >= self.b_enum_total:
                self.exact_complete = True
            elif len(accepted) < n_want:
                rem = self._enumerate_remaining()
                if not accepted:
                    return rem, True
                drawn = self._materialize_codes(accepted)
                return (np.concatenate([drawn, rem], axis=0) if rem.shape[0] > 0 else drawn), True
            return self._materialize_codes(accepted), self.exact_complete

        plist: list[np.ndarray] = []
        for _ in range(max_tries):
            Up = self.U_base.copy()
            for grp in self.groups:
                if len(grp) > 1:
                    Up[grp] = self.U_base[self.rng.permutation(grp)]
            key = self._canon_key(Up)
            if key not in self.seen:
                self.seen.add(key)
                Xp_draw = Up[self.blk_inv] if self.mode == "between_block" else Up
                plist.append(Xp_draw[:, 0] if self.is_1d else Xp_draw)
                if len(plist) >= n_want:
                    break
        self.n_emitted += len(plist)
        if self.n_emitted >= self.b_enum_total:
            self.exact_complete = True
        elif len(plist) < n_want:
            # Rejection sampling saturated a small finite space; finish exact deterministic enumeration
            rem = self._enumerate_remaining()
            if len(plist) == 0:
                return rem, True
            if rem.shape[0] > 0:
                return np.concatenate([np.stack(plist, axis=0), rem], axis=0), True
            return np.stack(plist, axis=0), True
        if len(plist) == 0:
            shape = (0, self.D) if self.is_1d else (0, self.D, self.q)
            return np.empty(shape, dtype=np.float64), self.exact_complete
        return np.stack(plist, axis=0), self.exact_complete


    def sample_random_batch(self, n_want: int) -> np.ndarray:
        """Draw n_want exchangeable random stratified permutations (for hybrid continuation after exact exhaustion)."""
        shape = (0, self.D) if self.is_1d else (0, self.D, self.q)
        if n_want <= 0 or self.mode == "none" or len(self.groups) == 0:
            return np.empty(shape, dtype=np.float64)
        plist: list[np.ndarray] = []
        for _ in range(int(n_want)):
            Up = self.U_base.copy()
            for grp in self.groups:
                if len(grp) > 1:
                    Up[grp] = self.U_base[self.rng.permutation(grp)]
            Xp_draw = Up[self.blk_inv] if self.mode == "between_block" else Up
            plist.append(Xp_draw[:, 0] if self.is_1d else Xp_draw)
        return np.stack(plist, axis=0)

def weighted_bh_qvals(pvals: np.ndarray) -> np.ndarray:
    """Standard unweighted Benjamini-Hochberg step-up adjusted p-values."""
    p = np.clip(np.asarray(pvals, dtype=np.float64), 0.0, 1.0)
    M = len(p)
    if M == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, M + 1, dtype=np.float64)
    q_ranked = ranked * float(M) / ranks
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty(M, dtype=np.float64)
    q[order] = q_ranked
    return q

def grenander_lfdr(pvals: np.ndarray) -> np.ndarray:
    """
    Monotone Grenander local FDR estimator from the least concave majorant (LCM) of the empirical
    p-value CDF: lfdr_m = min(1, 1 / f_G(p_m)), where f_G is the left derivative of the LCM.
    Strictly alpha-independent and monotone; by concavity of the LCM, f_G(p_(k)) <= F_LCM(p_(k)) / p_(k)
    = 1 / q_(k)^BH, so lfdr_m >= q_m^BH for every leaf m (guaranteeing zero global-null FWER inflation
    under any convex cell-level posterior projection sum_m P_im * lfdr_m).
    """
    raw = np.asarray(pvals, dtype=np.float64)
    p = np.where(np.isfinite(raw), np.clip(raw, 0.0, 1.0), 1.0)
    M = len(p)
    if M == 0:
        return np.array([], dtype=np.float64)
    if M == 1:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    xs = [0.0]
    ys = [0.0]
    i = 0
    while i < M:
        j = i + 1
        while j < M and ps[j] == ps[i]:
            j += 1
        x_cur = float(ps[i])
        y_cur = float(j) / float(M)
        if x_cur > 0.0:
            while len(xs) >= 2 and (ys[-1] - ys[-2]) * (x_cur - xs[-1]) <= (y_cur - ys[-1]) * (xs[-1] - xs[-2]):
                xs.pop()
                ys.pop()
            xs.append(x_cur)
            ys.append(y_cur)
        else:
            ys[0] = y_cur
        i = j
    if xs[-1] < 1.0:
        while len(xs) >= 2 and (ys[-1] - ys[-2]) * (1.0 - xs[-1]) <= (1.0 - ys[-1]) * (xs[-1] - xs[-2]):
            xs.pop()
            ys.pop()
        xs.append(1.0)
        ys.append(1.0)

    lfdr_s = np.empty(M, dtype=np.float64)
    seg = 0
    n_seg = len(xs) - 1
    for k in range(M):
        pk = ps[k]
        if pk <= 0.0:
            lfdr_s[k] = 0.0
            continue
        while seg < n_seg - 1 and pk > xs[seg + 1]:
            seg += 1
        slope = (ys[seg + 1] - ys[seg]) / max(xs[seg + 1] - xs[seg], 1e-30)
        lfdr_s[k] = min(1.0, 1.0 / max(slope, 1e-30))
    out = np.empty(M, dtype=np.float64)
    out[order] = np.clip(lfdr_s, 0.0, 1.0)
    return out


def _wilson_score_interval(p_hat: np.ndarray, n_eff: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wilson (1927) binomial score confidence interval (valid at both K=0 and K>0)."""
    z2 = z * z
    n_s = np.maximum(n_eff, 1e-12)
    denom = 1.0 + z2 / n_s
    center = (p_hat + 0.5 * z2 / n_s) / denom
    rad = (z / denom) * np.sqrt(np.maximum(p_hat * (1.0 - p_hat) / n_s + 0.25 * z2 / (n_s * n_s), 0.0))
    return np.clip(center - rad, 0.0, 1.0), np.clip(center + rad, 0.0, 1.0)


def _initial_batch_size(alpha: float, n_groups: int = 16, delta_mc: float = 0.01) -> int:
    """
    Derived initial batch size from the Wilson zero-exceedance resolution bound at stage 1:
    smallest power-of-2 >= ceil(z_1^2 / alpha) and >= 4 * n_groups (256 at alpha=0.05).
    """
    delta_1 = (6.0 / (math.pi * math.pi)) * delta_mc
    z_1 = float(norm.isf(0.5 * delta_1))
    raw = int(math.ceil((z_1 * z_1) / max(float(alpha), 1e-6)))
    target = max(raw, 4 * int(n_groups))
    p2 = 1
    while p2 < target:
        p2 <<= 1
    return p2


class SequentialCalibrationTracker:
    """
    Exact O(G * M)-memory online sequential calibration tracker for pooled empirical p-values.
    Maintains bit-for-bit exact Phipson-Smyth pooled exceedances plus Kish within-draw design effect,
    exact finite-population correction, monotone Wilson-BH envelopes, and balanced G-group
    delete-1 jackknife standard errors for BH q-values and Grenander local FDR.
    """

    def __init__(
        self,
        obs_vals: np.ndarray,
        p_min_attainable: float = 0.0,
        b_nontrivial: int = 0,
        n_groups: int = 16,
        delta_mc: float = 0.01,
    ):
        self.obs = np.asarray(obs_vals, dtype=np.float64)
        self.M = len(self.obs)
        self.ord_m = np.argsort(self.obs, kind="mergesort")
        self.obs_s = self.obs[self.ord_m]
        self.p_min = float(p_min_attainable)
        self.b_nontrivial = int(b_nontrivial)
        self.G = int(n_groups)
        self.delta_mc = float(delta_mc)
        self.B_done = 0
        self.N_pool = 0
        self.K_tot = np.zeros(self.M, dtype=np.int64)
        self.sum_Y = np.zeros(self.M, dtype=np.float64)
        self.sum_Y2 = np.zeros(self.M, dtype=np.float64)
        self.K_grp = np.zeros((self.G, self.M), dtype=np.int64)
        self.N_grp = np.zeros(self.G, dtype=np.int64)
        self.last_mc_se_q = 0.0
        self.last_mc_se_lfdr = 0.0

    def update(self, null_blk: np.ndarray) -> None:
        """Ingest a (nb, M_cols) block of null statistics (NaN entries skipped cleanly)."""
        arr = np.asarray(null_blk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        nb = arr.shape[0]
        M = self.M
        if nb == 0 or M == 0:
            return
        obs_s = self.obs_s
        ord_m = self.ord_m
        for bi in range(nb):
            row = arr[bi]
            fin = row[~np.isnan(row)]
            mb = len(fin)
            if mb == 0:
                continue
            idx = np.searchsorted(obs_s, fin + 1e-12, side="right")
            bc = np.bincount(idx, minlength=M + 1)
            exc_s = np.cumsum(bc[1:][::-1])[::-1]
            exc = np.empty(M, dtype=np.int64)
            exc[ord_m] = exc_s
            g = self.B_done % self.G
            self.B_done += 1
            self.N_pool += mb
            self.K_tot += exc
            Y = exc.astype(np.float64) / float(mb)
            self.sum_Y += Y
            self.sum_Y2 += Y * Y
            self.K_grp[g] += exc
            self.N_grp[g] += mb

    def estimates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return exact (leaf_pval, leaf_fdr, leaf_lfdr) with combinatorial randomization floor."""
        if self.M == 0:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty
        if self.N_pool == 0:
            ones = np.ones(self.M, dtype=np.float64)
            return ones, ones.copy(), ones.copy()
        p = np.clip((1.0 + self.K_tot.astype(np.float64)) / (1.0 + float(self.N_pool)), 0.0, 1.0)
        q = np.maximum(weighted_bh_qvals(p), self.p_min)
        lf = np.maximum(grenander_lfdr(p), q)
        return p, q, lf

    def _wilson_se_vectors(
        self,
        z: float,
        fpc: float,
        p: np.ndarray,
        q: np.ndarray,
        lf: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact monotone Wilson BH bounds (qL, qU) and smooth SE vectors (se_q_w, se_lf_w)."""
        y_bar = self.sum_Y / float(max(self.B_done, 1))
        v_emp = np.maximum((self.sum_Y2 - float(self.B_done) * y_bar * y_bar) / float(max(self.B_done - 1, 1)), 0.0)
        M_bar = float(self.N_pool) / float(max(self.B_done, 1))
        v_ind = y_bar * (1.0 - y_bar) / max(M_bar, 1.0)
        mask_d = (self.K_tot >= 5) & (v_ind > 1e-12)
        deff_raw = np.where(mask_d, v_emp / np.maximum(v_ind, 1e-30), np.nan)
        deff_coh = max(1.0, float(np.nanmedian(deff_raw))) if np.any(mask_d) else 1.0
        deff_m = np.clip(np.where(mask_d, deff_raw, deff_coh), 1.0, max(M_bar, 1.0))
        n_eff = float(self.N_pool) / np.maximum(deff_m * fpc, 1e-12)
        pL, pU = _wilson_score_interval(p, n_eff, z)
        qL = np.maximum(weighted_bh_qvals(pL), self.p_min)
        qU = np.maximum(weighted_bh_qvals(pU), self.p_min)
        se_q_w = 0.5 * (qU - qL) / max(z, 1e-12)
        se_lf_w = np.minimum(se_q_w * (lf / np.maximum(q, 1e-12)), 1.0)
        return qL, qU, se_q_w, se_lf_w

    def achieved_mc_se(self, exact_complete: bool = False) -> tuple[float, float]:
        """Return achieved worst-case Monte Carlo SE (mc_se_q, mc_se_lfdr); exactly (0.0, 0.0) on exact exhaustion."""
        if exact_complete or self.N_pool == 0 or self.M == 0 or self.B_done == 0:
            self.last_mc_se_q = 0.0
            self.last_mc_se_lfdr = 0.0
            return 0.0, 0.0
        fpc = max(1.0 - float(self.B_done) / (float('inf') if self.b_nontrivial > 10**18 else float(self.b_nontrivial)), 0.0) if self.b_nontrivial > 0 else 1.0
        if fpc <= 0.0:
            self.last_mc_se_q = 0.0
            self.last_mc_se_lfdr = 0.0
            return 0.0, 0.0
        p, q, lf = self.estimates()
        _, _, se_q_w, se_lf_w = self._wilson_se_vectors(1.0, fpc, p, q, lf)
        self.last_mc_se_q = float(np.max(se_q_w))
        self.last_mc_se_lfdr = float(np.max(se_lf_w))
        return self.last_mc_se_q, self.last_mc_se_lfdr

    def is_settled(
        self,
        stage_k: int,
        alpha: float,
        mc_tol: float,
        exact_complete: bool = False,
        leaf_masses: np.ndarray | None = None,
    ) -> bool:
        """
        Return True iff the unsettled leaf mass whose BH q-value is not certified separated from
        alpha beyond anytime-valid Wilson + jackknife Monte Carlo bounds (or within Monte Carlo
        standard error <= mc_tol) is <= mc_tol, or exact enumeration completed.
        """
        if exact_complete or self.N_pool == 0 or self.M == 0:
            self.last_mc_se_q = 0.0
            self.last_mc_se_lfdr = 0.0
            return True
        fpc = max(1.0 - float(self.B_done) / (float('inf') if self.b_nontrivial > 10**18 else float(self.b_nontrivial)), 0.0) if self.b_nontrivial > 0 else 1.0
        if fpc <= 0.0:
            self.last_mc_se_q = 0.0
            self.last_mc_se_lfdr = 0.0
            return True
        if self.p_min > alpha:
            self.achieved_mc_se(exact_complete=False)
            return True
        if self.B_done < self.G:
            return False

        p, q, lf = self.estimates()
        delta_k = (6.0 / (math.pi * math.pi * float(stage_k * stage_k))) * self.delta_mc
        z_k = float(norm.isf(0.5 * delta_k))
        qL, qU, se_q_w, se_lf_w = self._wilson_se_vectors(z_k, fpc, p, q, lf)
        self.last_mc_se_q = float(np.max(se_q_w))
        self.last_mc_se_lfdr = float(np.max(se_lf_w))

        q_jk = np.empty((self.G, self.M), dtype=np.float64)
        for g in range(self.G):
            n_g = self.N_pool - int(self.N_grp[g])
            p_g = np.clip((1.0 + (self.K_tot - self.K_grp[g]).astype(np.float64)) / (1.0 + float(max(n_g, 1))), 0.0, 1.0)
            q_g = np.maximum(weighted_bh_qvals(p_g), self.p_min)
            q_jk[g] = q_g

        fac = fpc * float(self.G - 1) / float(self.G)
        se_q = np.sqrt(np.maximum(fac * np.sum((q_jk - np.mean(q_jk, axis=0, keepdims=True)) ** 2, axis=0), 0.0))
        w_m = None
        if leaf_masses is not None:
            wm = np.asarray(leaf_masses, dtype=np.float64)
            ws = float(np.sum(wm))
            if ws > 1e-30:
                w_m = wm / ws

        q_sep = ((qU <= alpha) | (qL > alpha)) & (np.abs(q - alpha) > z_k * se_q)
        q_prec = (se_q_w <= mc_tol) & (se_q <= mc_tol)
        q_settled = q_sep | q_prec
        if w_m is not None:
            if float(np.sum(w_m[~q_settled])) > mc_tol:
                return False
        elif not bool(np.all(q_settled)):
            return False

        return True


def correlated_sure_witness_batch(
    beta_mat: np.ndarray,      # (B, M)
    se_mat: np.ndarray,        # (B, M)
    Psi_mat: np.ndarray,       # (B, n_units, M) exact donor/block sandwich score contributions
    eigvals_L: np.ndarray,     # (M,)
    eigvecs_L: np.ndarray,     # (M, M)
    tau_cap: float,
    leaf_degrees: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Correlated-Noise SURE Spectral Witness across a block of B draws simultaneously.
    When leaf_degrees D is provided, uses the exact row-stochastic random-walk Markov resolvent
      H_rw(lam) = D^{-1/2} V (I + lam Lambda)^{-1} V^T D^{1/2},
    preserving constant vectors identically (H_rw @ 1 = 1), evaluating the exact non-commuting
    SURE divergence tr(D_se^{-2} H_rw Sigma), and updating the smoothed sandwich covariance
    diag(H_rw Sigma H_rw^T) consistently while preserving EB dispersion scaling.
    """
    B, M = beta_mat.shape
    if M <= 2 or tau_cap <= 1e-6:
        t_raw = np.abs(beta_mat / np.maximum(se_mat, 1e-12))
        return np.zeros(B, dtype=np.float64), beta_mat.copy(), se_mat.copy(), t_raw

    pos_mu = eigvals_L[eigvals_L > 1e-8]
    if len(pos_mu) == 0:
        t_raw = np.abs(beta_mat / np.maximum(se_mat, 1e-12))
        return np.zeros(B, dtype=np.float64), beta_mat.copy(), se_mat.copy(), t_raw

    lam_min = min(0.05 / float(np.max(pos_mu)), 0.1 * tau_cap)
    lam_grid = np.concatenate([[0.0], np.geomspace(max(lam_min, 1e-4), max(tau_cap, 2e-4), 15)])

    use_rw = leaf_degrees is not None
    inv_se2 = 1.0 / np.maximum(se_mat * se_mat, 1e-12)
    n_u = Psi_mat.shape[1]
    if use_rw:
        sd = np.sqrt(np.maximum(np.asarray(leaf_degrees, dtype=np.float64), 1e-30))
        isd = 1.0 / sd
        beta_u = (beta_mat * sd[None, :]) @ eigvecs_L
        Psi_u = ((Psi_mat * sd[None, None, :]).reshape(B * n_u, M) @ eigvecs_L).reshape(B, n_u, M)
        Psi_w2u = ((Psi_mat * (inv_se2 * isd[None, :])[:, None, :]).reshape(B * n_u, M) @ eigvecs_L).reshape(B, n_u, M)
    else:
        sd = isd = None
        beta_u = beta_mat @ eigvecs_L
        Psi_u = (Psi_mat.reshape(B * n_u, M) @ eigvecs_L).reshape(B, n_u, M)
        Psi_w2u = ((Psi_mat * inv_se2[:, None, :]).reshape(B * n_u, M) @ eigvecs_L).reshape(B, n_u, M)
    cross_ev = np.sum(Psi_w2u * Psi_u, axis=1)  # (B, M)
    del Psi_w2u

    best_sure = np.full(B, np.inf, dtype=np.float64)
    best_lam = np.zeros(B, dtype=np.float64)
    best_beta = beta_mat.copy()

    eigvecs_T = np.ascontiguousarray(eigvecs_L.T)
    for lam in lam_grid:
        h_ev = 1.0 / (1.0 + lam * eigvals_L)
        b_s = (beta_u * h_ev[None, :]) @ eigvecs_T
        if use_rw:
            b_s = b_s * isd[None, :]
        diff = b_s - beta_mat
        rss = np.sum((diff * diff) * inv_se2, axis=1)
        cov_tr = cross_ev @ h_ev
        sure = rss + 2.0 * cov_tr
        imp = sure < best_sure
        if np.any(imp):
            best_sure[imp] = sure[imp]
            best_lam[imp] = lam
            best_beta[imp] = b_s[imp]

    # Hoist Psi_s O(B D M^2) projection out of the lam loop (evaluate once per draw at its final best_lam)
    best_se = se_mat.copy()
    nz_lam = best_lam > 0.0
    if np.any(nz_lam):
        var_raw = np.maximum(np.sum(Psi_mat[nz_lam] * Psi_mat[nz_lam], axis=1), 1e-12)
        h_best = 1.0 / (1.0 + best_lam[nz_lam, None] * eigvals_L[None, :])  # (Bn, M)
        Bn = int(np.sum(nz_lam))
        Psi_s = ((Psi_u[nz_lam] * h_best[:, None, :]).reshape(Bn * n_u, M) @ eigvecs_T).reshape(Bn, n_u, M)
        if use_rw:
            Psi_s = Psi_s * isd[None, None, :]
        var_s = np.sum(Psi_s * Psi_s, axis=1)
        ratio = np.sqrt(np.maximum(var_s, 1e-12) / var_raw)
        best_se[nz_lam] = se_mat[nz_lam] * ratio

    t_sure = np.abs(best_beta / np.maximum(best_se, 1e-12))
    return best_lam, best_beta, best_se, t_sure


def _as_block_csr(G_mat):
    """Convert a dense or sparse (n_units, D) block-incidence matrix to CSR for O(D * M) aggregation."""
    return G_mat if sp.isspmatrix_csr(G_mat) else sp.csr_matrix(G_mat, dtype=np.float64)


def _trace_k_c0_sq(
    Wd: np.ndarray,            # (D, M)
    X0: np.ndarray,            # (D, P0)
    X0W0X0_inv: np.ndarray,    # (M, P0, P0)
    X0_pairs: np.ndarray | None = None,
) -> np.ndarray:
    """Compute tr((K (X0^T diag(Wd) X0))^2) for every leaf m in [0, M) without forming (D, D) matrices."""
    _, M = Wd.shape
    P0 = X0.shape[1]
    if P0 == 0:
        return np.zeros(M, dtype=np.float64)
    if X0_pairs is not None:
        C0 = (Wd.T @ X0_pairs).reshape(M, P0, P0)
        KC0 = np.matmul(X0W0X0_inv, C0)
        return np.sum(KC0 * np.swapaxes(KC0, 1, 2), axis=(1, 2))
    out = np.empty(M, dtype=np.float64)
    for m in range(M):
        c_m = (X0 * Wd[:, m : m + 1]).T @ X0
        kc_m = X0W0X0_inv[m] @ c_m
        out[m] = float(np.sum(kc_m * kc_m.T))
    return out


def _bell_mccaffrey_df_wls_1dof(
    W0: np.ndarray,            # (D, M)
    x_orth: np.ndarray,        # (Bb, D, M)
    X0: np.ndarray,            # (D, P0)
    X0W0X0_inv: np.ndarray,    # (M, P0, P0)
    info: np.ndarray,          # (Bb, M)
    h0_raw: np.ndarray,        # (D, M)
    w_hc: np.ndarray,          # (Bb, D, M)
    inv_1mh: np.ndarray,       # (Bb, D, M)
    df_cap: float,
    X0_pairs: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Bell-McCaffrey (2002) Satterthwaite df_BM = tr(G)^2 / tr(G^2) for unblocked 1-DoF HC2."""
    Bb, D, M = w_hc.shape
    P0 = X0.shape[1]
    d_val = w_hc * inv_1mh
    h_raw = np.clip(h0_raw[None, :, :] + w_hc, 0.0, 1.0)
    tr_g = np.sum(d_val * (1.0 - h_raw), axis=1)  # (Bb, M)

    if P0 > 0 and X0_pairs is not None:
        # Batched BLAS path (mathematically identical to per-draw loop, 4x faster on large D, M)
        wd = W0[None, :, :] * d_val  # (Bb, D, M)
        wd_t = np.ascontiguousarray(wd.transpose(0, 2, 1)).reshape(Bb * M, D)
        C0 = (wd_t @ X0_pairs).reshape(Bb, M, P0, P0)
        del wd_t
        KC0 = np.matmul(X0W0X0_inv[None, :, :, :], C0)
        del C0
        tr_c0 = np.sum(KC0 * np.swapaxes(KC0, 2, 3), axis=(2, 3))  # (Bb, M)
        del KC0

        wdx_t = np.ascontiguousarray((wd * x_orth).transpose(0, 2, 1)).reshape(Bb * M, D)
        del wd
        v0 = (wdx_t @ X0).reshape(Bb, M, P0) / np.sqrt(info)[:, :, None]
        del wdx_t
        kv0 = np.matmul(X0W0X0_inv[None, :, :, :], v0[:, :, :, None])[:, :, :, 0]
        v0kv0 = np.sum(v0 * kv0, axis=2)
        del v0, kv0
        tu = np.sum(d_val * w_hc, axis=1) ** 2
        tr2_g = np.sum(d_val * d_val * (1.0 - 2.0 * h_raw), axis=1) + tr_c0 + 2.0 * v0kv0 + tu
        return np.clip((tr_g * tr_g) / np.maximum(tr2_g, 1e-30), 1.0, df_cap)

    df_bm = np.empty((Bb, M), dtype=np.float64)
    for bi in range(Bb):
        d_b = d_val[bi]
        wd_b = W0 * d_b
        tr_c0 = _trace_k_c0_sq(wd_b, X0, X0W0X0_inv, X0_pairs=X0_pairs)
        v0 = (wd_b * x_orth[bi]).T @ X0 / np.sqrt(info[bi])[:, None]  # (M, P0)
        kv0 = np.matmul(X0W0X0_inv, v0[:, :, None])[:, :, 0]
        v0kv0 = np.sum(v0 * kv0, axis=1)
        tu = np.sum(d_b * w_hc[bi], axis=0) ** 2
        tr2_g = np.sum(d_b * d_b * (1.0 - 2.0 * h_raw[bi]), axis=0) + tr_c0 + 2.0 * v0kv0 + tu
        df_bm[bi] = np.clip((tr_g[bi] * tr_g[bi]) / np.maximum(tr2_g, 1e-30), 1.0, df_cap)
    return df_bm


def _block_contrast_leverage_1dof(
    G_mat,
    W0: np.ndarray,
    x_orth: np.ndarray,
    X0: np.ndarray,
    X0W0X0_inv: np.ndarray,
    info: np.ndarray,
    w_blk: np.ndarray,
    return_bm: bool = False,
    df_cap: float | None = None,
):
    """
    Contrast-space Rayleigh-quotient block leverage in [0, 0.90] for 1-DoF cluster HC2.
    """
    Bb, _, M = x_orth.shape
    G_sp = _as_block_csr(G_mat)
    n_units = G_sp.shape[0]
    P0 = X0.shape[1]
    cap_df = max(float(n_units - 2), 1.0) if df_cap is None else float(df_cap)
    h_cap = np.empty((Bb, n_units, M), dtype=np.float64)
    df_bm = np.empty((Bb, M), dtype=np.float64) if return_bm else None
    m_step = max(1, int(2_000_000 // max(n_units * max(P0, 1), 1)))
    for bi in range(Bb):
        for m0 in range(0, M, m_step):
            m1 = min(m0 + m_step, M)
            mc = m1 - m0
            Wx_sub = W0[:, m0:m1] * x_orth[bi, :, m0:m1]  # (D, mc)
            A_p = np.empty((P0, n_units, mc), dtype=np.float64)
            for p in range(P0):
                A_p[p] = G_sp @ (Wx_sub * X0[:, p : p + 1])
            A_t = np.ascontiguousarray(A_p.transpose(2, 1, 0))  # (mc, n_units, P0)
            K_sub = X0W0X0_inv[m0:m1]  # (mc, P0, P0)
            QA = np.matmul(A_t, K_sub)  # (mc, n_units, P0)
            h0_sub = np.maximum(np.sum(A_t * QA, axis=2), 0.0).T / info[bi, None, m0:m1]  # (n_units, mc)
            w_sub = w_blk[bi, :, m0:m1]
            act = w_sub > 1e-12
            h_raw_sub = np.where(act, h0_sub / np.maximum(w_sub, 1e-12) + w_sub, 0.0)
            h_cap_sub = np.clip(h_raw_sub, 0.0, 0.90)
            h_cap[bi, :, m0:m1] = h_cap_sub
            if return_bm and df_bm is not None:
                inv_sub = np.where(act, 1.0 / (1.0 - h_cap_sub), 0.0)  # (n_units, mc)
                s_sub = w_sub * inv_sub
                h_raw_c = np.clip(h_raw_sub, 0.0, 1.0)
                tr_g = np.sum(s_sub * (1.0 - h_raw_c), axis=0)
                wt_a = inv_sub.T / info[bi, m0:m1, None]  # (mc, n_units)
                C0_b = np.matmul(np.swapaxes(A_t, 1, 2), A_t * wt_a[:, :, None])  # (mc, P0, P0)
                KC0 = np.matmul(K_sub, C0_b)
                tr_c0 = np.sum(KC0 * np.swapaxes(KC0, 1, 2), axis=(1, 2))
                wt_v = s_sub.T / np.sqrt(info[bi, m0:m1, None])
                v0_b = np.sum(A_t * wt_v[:, :, None], axis=1)  # (mc, P0)
                kv0 = np.matmul(K_sub, v0_b[:, :, None])[:, :, 0]
                v0kv0 = np.sum(v0_b * kv0, axis=1)
                tu = np.sum(s_sub * w_sub, axis=0) ** 2
                tr2_g = np.sum(s_sub * s_sub * (1.0 - 2.0 * h_raw_c), axis=0) + tr_c0 + 2.0 * v0kv0 + tu
                df_bm[bi, m0:m1] = np.clip((tr_g * tr_g) / np.maximum(tr2_g, 1e-30), 1.0, cap_df)
    if return_bm:
        return h_cap, df_bm
    return h_cap


def _block_contrast_leverage_omnibus(
    G_mat,
    W0: np.ndarray,
    Xp_orth: np.ndarray,
    X0: np.ndarray,
    X0W0X0_inv: np.ndarray,
    Info_inv: np.ndarray,
    w_g: np.ndarray,
    return_bm: bool = False,
    df_cap: float | None = None,
):
    """
    Trace-averaged contrast-space block leverage in [0, 0.90] for q-DoF omnibus cluster HC2.
    """
    Bb, _, n_q, M = Xp_orth.shape
    G_sp = _as_block_csr(G_mat)
    n_units = G_sp.shape[0]
    P0 = X0.shape[1]
    qw_g = float(n_q) * w_g
    cap_df = max(float(n_units - n_q - 1), 1.0) if df_cap is None else float(df_cap)
    h_cap = np.empty((Bb, n_units, M), dtype=np.float64)
    df_bm = np.empty((Bb, M), dtype=np.float64) if return_bm else None
    m_step = max(1, int(2_000_000 // max(n_units * n_q * max(P0, n_q), 1)))
    for bi in range(Bb):
        for m0 in range(0, M, m_step):
            m1 = min(m0 + m_step, M)
            mc = m1 - m0
            K_sub = X0W0X0_inv[m0:m1]        # (mc, P0, P0)
            Ii_sub = Info_inv[bi, m0:m1]     # (mc, q, q)
            xp_sub = Xp_orth[bi, :, :, m0:m1]  # (D, q, mc)
            w_sub = W0[:, m0:m1]
            A_buf = np.empty((P0, n_q, n_units, mc), dtype=np.float64)
            S_buf = np.empty((n_q, n_q, n_units, mc), dtype=np.float64)
            for jq in range(n_q):
                wxp_j = w_sub * xp_sub[:, jq, :]  # (D, mc)
                for p in range(P0):
                    A_buf[p, jq] = G_sp @ (wxp_j * X0[:, p : p + 1])
                for kq in range(jq, n_q):
                    s_jk = G_sp @ (wxp_j * xp_sub[:, kq, :])
                    S_buf[jq, kq] = s_jk
                    S_buf[kq, jq] = s_jk
            A_m = np.ascontiguousarray(A_buf.transpose(3, 2, 0, 1))  # (mc, n_units, P0, q)
            S_m = np.ascontiguousarray(S_buf.transpose(3, 2, 0, 1))  # (mc, n_units, q, q)
            QA = np.matmul(K_sub[:, None], A_m)                      # (mc, n_units, P0, q)
            B_m = np.matmul(np.swapaxes(A_m, 2, 3), QA)              # (mc, n_units, q, q)
            IB = np.matmul(Ii_sub[:, None], B_m)
            t0 = np.maximum(np.trace(IB, axis1=2, axis2=3), 0.0)     # (mc, n_units)
            IS = np.matmul(Ii_sub[:, None], S_m)                     # (mc, n_units, q, q)
            IS2 = np.matmul(IS, IS)
            tp = np.maximum(np.trace(IS2, axis1=2, axis2=3), 0.0)    # (mc, n_units)
            h_num_t = t0 + tp                                        # (mc, n_units)
            qw_t = qw_g[bi, :, m0:m1].T                              # (mc, n_units)
            act_t = qw_t > 1e-12
            h_raw_t = np.where(act_t, h_num_t / np.maximum(qw_t, 1e-12), 0.0)
            h_cap_t = np.clip(h_raw_t, 0.0, 0.90)
            h_cap[bi, :, m0:m1] = h_cap_t.T
            if return_bm and df_bm is not None:
                inv_t = np.where(act_t, 1.0 / (1.0 - h_cap_t), 0.0)  # (mc, n_units)
                tr_g = np.sum(inv_t * np.maximum(qw_t - h_num_t, 0.0), axis=1)
                inv2 = inv_t * inv_t
                tr_s2 = np.sum(inv2 * tp, axis=1)
                tr_is_ib = np.sum(IS * np.swapaxes(IB, 2, 3), axis=(2, 3))
                tr_is3 = np.sum(IS2 * np.swapaxes(IS, 2, 3), axis=(2, 3))
                tr_sq = np.sum(inv2 * (tr_is_ib + tr_is3), axis=1)
                AI = np.matmul(A_m, Ii_sub[:, None]) * inv_t[:, :, None, None]  # (mc, n_units, P0, q)
                AI_f = np.swapaxes(AI, 1, 2).reshape(mc, P0, n_units * n_q)
                A_f = np.swapaxes(A_m, 1, 2).reshape(mc, P0, n_units * n_q)
                C0_b = np.matmul(AI_f, np.swapaxes(A_f, 1, 2))
                KC0 = np.matmul(K_sub, C0_b)
                tr_c0 = np.sum(KC0 * np.swapaxes(KC0, 1, 2), axis=(1, 2))
                S_f = S_m.reshape(mc, n_units * n_q, n_q)
                C01_b = np.matmul(AI_f, S_f)
                KC01 = np.matmul(K_sub, C01_b)
                C01I = np.matmul(C01_b, Ii_sub)
                tr_01 = np.sum(KC01 * C01I, axis=(1, 2))
                C1_b = np.matmul(np.swapaxes(S_f, 1, 2), (IS * inv_t[:, :, None, None]).reshape(mc, n_units * n_q, n_q))
                IC1 = np.matmul(Ii_sub, C1_b)
                tr_c1 = np.sum(IC1 * np.swapaxes(IC1, 1, 2), axis=(1, 2))
                tr2_g = tr_s2 - 2.0 * tr_sq + tr_c0 + 2.0 * tr_01 + tr_c1
                df_bm[bi, m0:m1] = np.clip((tr_g * tr_g) / np.maximum(tr2_g, 1e-30), 1.0, cap_df)
    if return_bm:
        return h_cap, df_bm
    return h_cap




def _cauchy_mode_batch_cuda(beta_t, se_t, w_t, max_iter: int = 25):
    """Exact float64 CUDA match to gauge._cauchy_mode_batch (zero atomicAdd, deterministic)."""
    import torch
    B, M = beta_t.shape
    if M == 0:
        return torch.zeros(B, dtype=torch.float64, device=beta_t.device)
    se_med = (
        torch.median(se_t, dim=1, keepdim=True).values
        if M % 2 == 1
        else torch.quantile(se_t, 0.5, dim=1, keepdim=True)
    )
    scale2 = torch.clamp(torch.maximum(se_t * se_t, 0.25 * se_med * se_med), min=1e-30)
    ord_i = torch.argsort(beta_t, dim=1, stable=True)
    vals = -torch.gather(beta_t, 1, ord_i)
    w_s = w_t[ord_i]
    cs = torch.cumsum(w_s, dim=1)
    idx = torch.clamp(torch.sum(cs < 0.5 * cs[:, -1:], dim=1), 0, M - 1)
    c = torch.gather(vals, 1, idx[:, None])[:, 0].clone()
    for _ in range(max_iter):
        r = beta_t + c[:, None]
        wt = w_t[None, :] / (scale2 + r * r)
        denom = torch.clamp(torch.sum(wt, dim=1), min=1e-30)
        c_new = -torch.sum(wt * beta_t, dim=1) / denom
        if float(torch.max(torch.abs(c_new - c)).item()) < 1e-7:
            c = c_new
            break
        c = c_new
    return c


def _correlated_sure_witness_batch_cuda(
    beta_t, se_t, Psi_t, eigvals_t, eigvecs_t, eigvecs_T_t, tau_cap: float, sd_t=None, isd_t=None
):
    """Exact float64 CUDA match to correlated_sure_witness_batch (max|dt| <= 1e-14 vs CPU)."""
    import torch
    B, M = beta_t.shape
    if M <= 2 or tau_cap <= 1e-6:
        return torch.abs(beta_t / torch.clamp(se_t, min=1e-12))
    pos_mu = eigvals_t[eigvals_t > 1e-8]
    if pos_mu.numel() == 0:
        return torch.abs(beta_t / torch.clamp(se_t, min=1e-12))
    lam_min = min(0.05 / float(pos_mu.max().item()), 0.1 * tau_cap)
    lam_grid = np.concatenate([[0.0], np.geomspace(max(lam_min, 1e-4), max(tau_cap, 2e-4), 15)])
    use_rw = sd_t is not None
    inv_se2 = 1.0 / torch.clamp(se_t * se_t, min=1e-12)
    n_u = Psi_t.shape[1]
    if use_rw:
        beta_u = (beta_t * sd_t[None, :]) @ eigvecs_t
        Psi_u = ((Psi_t * sd_t[None, None, :]).reshape(B * n_u, M) @ eigvecs_t).reshape(B, n_u, M)
        Psi_w2u = ((Psi_t * (inv_se2 * isd_t[None, :])[:, None, :]).reshape(B * n_u, M) @ eigvecs_t).reshape(B, n_u, M)
    else:
        beta_u = beta_t @ eigvecs_t
        Psi_u = (Psi_t.reshape(B * n_u, M) @ eigvecs_t).reshape(B, n_u, M)
        Psi_w2u = ((Psi_t * inv_se2[:, None, :]).reshape(B * n_u, M) @ eigvecs_t).reshape(B, n_u, M)
    cross_ev = torch.sum(Psi_w2u * Psi_u, dim=1)
    best_sure = torch.full((B,), float("inf"), dtype=torch.float64, device=beta_t.device)
    best_lam = torch.zeros(B, dtype=torch.float64, device=beta_t.device)
    best_beta = beta_t.clone()
    for lam in lam_grid:
        h_ev = 1.0 / (1.0 + float(lam) * eigvals_t)
        b_s = (beta_u * h_ev[None, :]) @ eigvecs_T_t
        if use_rw:
            b_s = b_s * isd_t[None, :]
        diff = b_s - beta_t
        rss = torch.sum((diff * diff) * inv_se2, dim=1)
        sure = rss + 2.0 * (cross_ev @ h_ev)
        imp = sure < best_sure
        if torch.any(imp):
            best_sure = torch.where(imp, sure, best_sure)
            best_lam = torch.where(imp, torch.full_like(best_lam, float(lam)), best_lam)
            best_beta = torch.where(imp[:, None], b_s, best_beta)
    best_se = se_t.clone()
    nz = best_lam > 0.0
    if torch.any(nz):
        var_raw = torch.clamp(torch.sum(Psi_t[nz] * Psi_t[nz], dim=1), min=1e-12)
        h_best = 1.0 / (1.0 + best_lam[nz, None] * eigvals_t[None, :])
        Bn = int(nz.sum().item())
        Psi_s = ((Psi_u[nz] * h_best[:, None, :]).reshape(Bn * n_u, M) @ eigvecs_T_t).reshape(Bn, n_u, M)
        if use_rw:
            Psi_s = Psi_s * isd_t[None, None, :]
        var_s = torch.clamp(torch.sum(Psi_s * Psi_s, dim=1), min=1e-12)
        ratio = torch.sqrt(var_s / var_raw)
        best_se[nz] = se_t[nz] * ratio
    return torch.abs(best_beta / torch.clamp(best_se, min=1e-12))


def run_exchangeable_da_inference(
    null_leaf: NullOnlyFit,
    C_leaf: np.ndarray,
    log_offset: np.ndarray,
    kappa_leaf: np.ndarray,
    X: np.ndarray,
    target_cols: int | list[int],
    batch_strata: np.ndarray | None,
    target_is_categorical: bool,
    leaf_masses: np.ndarray,
    v_tilde: np.ndarray,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
    n_draws: int | None = None,
    alpha: float = 0.05,
    seed: int = 0,
    sample_blocks: np.ndarray | None = None,
    mc_tol: float | None = None,
    max_draws: int = 32768,
    leaf_degrees: np.ndarray | None = None,
    device: str = "cpu",
) -> dict:
    """
    Sequential self-stopping, block-streamed, heteroscedasticity-robust, block-exchangeable DA calibration:
      - Pure mathematical regime split: exact stratified permutation whenever a discrete exchangeable
        group exists (b_exact > 0), and continuous latent wild Mammen PLN bootstrap otherwise (e.g. continuous covariates).
      - Exact deterministic orbit enumeration on finite discrete designs with honest combinatorial floor
        p_min_attainable = 1 / b_orbit and zero randomised substitute on small discrete designs.
      - When n_draws=None, draws in vectorized doubling batches until every leaf's BH q-value and
        Grenander lfdr are settled against alpha within anytime-valid Wilson + jackknife bounds
        (or Monte Carlo SE <= mc_tol, or exact orbit enumeration completes).
      - Block-streamed over draws (O(B_blk * D * M) RAM) with O(G * M) online exceedance accumulation.
    """
    D, M = C_leaf.shape
    tcols = [target_cols] if isinstance(target_cols, (int, np.integer)) else list(target_cols)
    q = len(tcols)
    tset = set(tcols)
    nuis_cols = [j for j in range(X.shape[1]) if j not in tset]
    X0 = X[:, nuis_cols]
    if X0.shape[1] > 0:
        _x0_m = np.max(np.abs(X0), axis=0)
        _x0_s = np.where((_x0_m > 0.0) & (_x0_m != 1.0), _x0_m, 1.0)
        if np.any(_x0_s != 1.0):
            X0 = X0 / _x0_s[None, :]
    Xp_obs = X[:, tcols]  # (D, q)
    x_scale_1dof = 1.0
    if q == 1:
        _xsp = float(np.max(Xp_obs[:, 0]) - np.min(Xp_obs[:, 0]))
        if _xsp > 0.0 and _xsp != 1.0:
            x_scale_1dof = _xsp
            Xp_obs = Xp_obs / x_scale_1dof
    P0 = X0.shape[1]
    df_full = max(float(D - X.shape[1]), 1.0)

    W0 = null_leaf.W0
    sr_obs = null_leaf.score_resid
    phi_min = null_leaf.phi_min

    # Exact weighted thin-SVD nuisance projection (zero ridge on full-rank X0 -> exact idempotency & label-reversal symmetry)
    sqrt_W0 = np.sqrt(np.maximum(W0, 1e-30))
    inv_sqrt_W0 = 1.0 / sqrt_W0
    w_bar = np.maximum(np.mean(W0, axis=1), 1e-30) if M > 0 else np.ones(D, dtype=np.float64)
    sqrt_w_bar = np.sqrt(w_bar)
    inv_sqrt_w_bar = 1.0 / sqrt_w_bar
    r0_cap = min(D, P0)
    X0W0X0_inv = np.zeros((M, P0, P0), dtype=np.float64)
    U0_w = np.zeros((M, D, r0_cap), dtype=np.float64)
    U0_bar = np.zeros((D, r0_cap), dtype=np.float64)
    h0_raw = np.zeros((D, M), dtype=np.float64)
    if P0 > 0 and M > 0:
        eps_svd = np.finfo(np.float64).eps * float(max(D, P0))
        A0 = (sqrt_W0[:, :, None] * X0[:, None, :]).transpose(1, 0, 2)  # (M, D, P0)
        U_svd, s_svd, Vt_svd = np.linalg.svd(A0, full_matrices=False)
        keep0 = s_svd > (eps_svd * np.maximum(s_svd[:, :1], 1e-30))
        U0_w = U_svd * keep0[:, None, :]
        inv_s2 = np.where(keep0, 1.0 / np.maximum(s_svd * s_svd, 1e-300), 0.0)
        X0W0X0_inv = np.einsum(
            "mpr,mr,mqr->mpq", np.swapaxes(Vt_svd, 1, 2), inv_s2, np.swapaxes(Vt_svd, 1, 2), optimize=True
        )
        h0_raw = np.maximum(np.sum(U0_w * U0_w, axis=2).T, 0.0)
        Ub, sb, _ = np.linalg.svd(sqrt_w_bar[:, None] * X0, full_matrices=False)
        s0_max = float(sb[0]) if sb.size > 0 else 0.0
        U0_bar = Ub * (sb > (eps_svd * max(s0_max, 1e-30)))[None, :]
    h0_mat = np.clip(h0_raw, 0.0, 0.90)
    X0_pairs = (X0[:, :, None] * X0[:, None, :]).reshape(D, P0 * P0) if (0 < P0 and P0 * P0 <= 4096) else None

    # Precompute sparse CSR cluster summation matrix when sample_blocks is provided
    has_blocks = sample_blocks is not None
    if has_blocks:
        _, blk_inv = np.unique(np.asarray(sample_blocks), return_inverse=True)
        n_units = int(blk_inv.max()) + 1
        G_mat = sp.csr_matrix(
            (np.ones(D, dtype=np.float64), (blk_inv, np.arange(D, dtype=np.int64))),
            shape=(n_units, D),
        )
    else:
        blk_inv = np.arange(D, dtype=np.int64)
        n_units = D
        G_mat = None

    def _agg_blocks(arr: np.ndarray) -> np.ndarray:
        """Sum (Bb, D, ...) along axis 1 into (Bb, n_units, ...) via sparse CSR G_mat."""
        assert G_mat is not None
        Bb_a = arr.shape[0]
        tail = arr.shape[2:]
        flat = int(np.prod(tail)) if tail else 1
        out = np.empty((Bb_a, n_units, flat), dtype=np.float64)
        for bi in range(Bb_a):
            out[bi] = G_mat @ np.ascontiguousarray(arr[bi]).reshape(D, flat)
        return out.reshape((Bb_a, n_units) + tail)

    # Precompute nuisance-projected observed score residual r0_obs (D, M)
    X0sr_obs = np.einsum("dp,dm->mp", X0, sr_obs, optimize=True)
    g0_obs = np.einsum("mpq,mq->mp", X0W0X0_inv, X0sr_obs, optimize=True)
    r0_obs = sr_obs - W0 * (X0 @ g0_obs.T)  # (D, M)

    def _prepare_1dof_design(x_blk: np.ndarray) -> tuple:
        Bb_l = x_blk.shape[0]
        if P0 > 0 and M > 0:
            ux = x_blk[:, :, None] * sqrt_W0[None, :, :]
            coeff0 = np.einsum("mdr,bdm->bmr", U0_w, ux, optimize=True)
            ux_orth = ux - np.einsum("mdr,bmr->bdm", U0_w, coeff0, optimize=True)
            del ux, coeff0
            x_orth = ux_orth * inv_sqrt_W0[None, :, :]
            del ux_orth
        else:
            x_orth = np.broadcast_to(x_blk[:, :, None], (Bb_l, D, M)).copy()
        wx_orth = W0[None, :, :] * x_orth
        info = np.maximum(np.sum(wx_orth * x_orth, axis=1), 1e-12)  # (Bb, M)
        w_hc = (wx_orth * x_orth) / info[:, None, :]
        if has_blocks and G_mat is not None:
            w_blk = _agg_blocks(w_hc)
            h_blk, df_des = _block_contrast_leverage_1dof(
                G_mat, W0, x_orth, X0, X0W0X0_inv, info, w_blk, return_bm=True, df_cap=df_full
            )
            inv_1mh = 1.0 / (1.0 - h_blk)
            sqrt_inv_1mh = np.sqrt(inv_1mh)
        else:
            h_full = np.clip(h0_mat[None, :, :] + w_hc, 0.0, 0.90)
            inv_1mh = 1.0 / (1.0 - h_full)
            del h_full
            sqrt_inv_1mh = np.sqrt(inv_1mh)
            df_des = _bell_mccaffrey_df_wls_1dof(
                W0, x_orth, X0, X0W0X0_inv, info, h0_raw, w_hc, inv_1mh, df_full, X0_pairs=X0_pairs
            )
        return x_orth, wx_orth, info, inv_1mh, sqrt_inv_1mh, df_des

    def _eval_1dof_block(
        x_blk: np.ndarray,        # (Bb, D)
        r0_blk: np.ndarray,       # (Bb, D, M)
        sr_blk: np.ndarray,       # (Bb, D, M)
        cached_design: tuple | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 1-DoF Smyth-HC2 + Bell-McCaffrey Satterthwaite score statistics on a block of Bb draws."""
        if cached_design is not None:
            x_orth, wx_orth, info, inv_1mh, sqrt_inv_1mh, df_des = cached_design
            nb_d = sr_blk.shape[0]
            if df_des.shape[0] == 1 and nb_d > 1:
                df_des = np.broadcast_to(df_des, (nb_d, M))
        else:
            x_orth, wx_orth, info, inv_1mh, sqrt_inv_1mh, df_des = _prepare_1dof_design(x_blk)

        score = np.sum(x_orth * sr_blk, axis=1)
        beta = score / info
        r_full = r0_blk - beta[:, None, :] * wx_orth
        del wx_orth

        if has_blocks and G_mat is not None:
            u_blk = _agg_blocks(x_orth * r_full)  # (Bb, n_units, M)
            a_hc = (u_blk * u_blk) * inv_1mh / info[:, None, :]
            Psi = (u_blk * sqrt_inv_1mh) / info[:, None, :]
        else:
            a_hc = (x_orth * x_orth) * (r_full * r_full) * inv_1mh / info[:, None, :]
            Psi = (x_orth * r_full * sqrt_inv_1mh) / info[:, None, :]

        phi_hc_raw = np.maximum(np.sum(a_hc, axis=1), 1e-4)
        del a_hc, r_full, inv_1mh, sqrt_inv_1mh, x_orth
        sp_hc, d0_b = smyth_eb_shrink_batch(phi_hc_raw, df_des)
        phi_post = np.maximum(sp_hc, phi_min)
        df_tot = np.minimum(d0_b, 1e4)[:, None] + df_des

        se = np.sqrt(phi_post / info)
        Psi -= np.mean(Psi, axis=1, keepdims=True)
        return beta, se, Psi, df_tot

    def _prepare_omnibus_design(Xp_blk: np.ndarray) -> tuple:
        # Step 1: Canonicalize Xp_blk per draw to ONE shared orthonormal basis across all M leaves (GL(q) -> O(q))
        Tw_bar = Xp_blk * sqrt_w_bar[None, :, None]
        if P0 > 0:
            Tw_bar = Tw_bar - np.einsum("dr,brj->bdj", U0_bar, np.einsum("dr,bdj->brj", U0_bar, Tw_bar))
        Qd_svd, sd_svd, _ = np.linalg.svd(Tw_bar, full_matrices=False)
        eps_d = np.finfo(np.float64).eps * float(max(D, q))
        keep_d = sd_svd > (eps_d * np.maximum(sd_svd[:, :1], 1e-30))
        Xp_can = (Qd_svd * keep_d[:, None, :]) * inv_sqrt_w_bar[None, :, None]
        # Step 2: Exact per-leaf weighted nuisance projection & unsquared thin SVD (cond = 1.0 in Q_t space)
        T_w = Xp_can[:, :, :, None] * sqrt_W0[None, :, None, :]  # (Bb, D, r_q, M)
        if P0 > 0:
            c0 = np.einsum("mdr,bdjm->bmrj", U0_w, T_w, optimize=True)
            T_w = T_w - np.einsum("mdr,bmrj->bdjm", U0_w, c0, optimize=True)
        T_mat = T_w.transpose(0, 3, 1, 2)  # (Bb, M, D, r_q)
        Qt, st, _ = np.linalg.svd(T_mat, full_matrices=False)
        keep_t = st > (eps_d * np.maximum(st[:, :, :1], 1e-30))
        Qt = Qt * keep_t[:, :, None, :]
        h_p = np.maximum(np.sum(Qt * Qt, axis=3).transpose(0, 2, 1), 0.0)
        if has_blocks and G_mat is not None:
            r_q = Qt.shape[3]
            Xp_unit = Qt.transpose(0, 2, 3, 1) * inv_sqrt_W0[None, :, None, :]
            I_unit = np.einsum("bmj,jk->bmjk", keep_t.astype(np.float64), np.eye(r_q, dtype=np.float64))
            w_g = _agg_blocks(h_p / float(q))
            h_g, df_des = _block_contrast_leverage_omnibus(
                G_mat, W0, Xp_unit, X0, X0W0X0_inv, I_unit, w_g, return_bm=True, df_cap=df_full
            )
            inv_1mh = 1.0 / (1.0 - h_g)
        else:
            h_full = np.clip(h0_mat[None, :, :] + h_p, 0.0, 0.90)
            inv_1mh = 1.0 / (1.0 - h_full)
            # Exact O(1)-conditioned orthonormal Bell-McCaffrey df_BM directly from (U0_w, Qt)
            d_val = h_p * inv_1mh
            h_raw = np.clip(h0_raw[None, :, :] + h_p, 0.0, 1.0)
            tr_g = np.sum(d_val * (1.0 - h_raw), axis=1)
            C0 = np.einsum("mdr,bdm,mds->bmrs", U0_w, d_val, U0_w, optimize=True) if P0 > 0 else None
            tr_c0 = np.sum(C0 * C0, axis=(2, 3)) if C0 is not None else 0.0
            C01 = np.einsum("mdr,bdm,bmds->bmrs", U0_w, d_val, Qt, optimize=True) if P0 > 0 else None
            tr_01 = np.sum(C01 * C01, axis=(2, 3)) if C01 is not None else 0.0
            C1 = np.einsum("bmdr,bdm,bmds->bmrs", Qt, d_val, Qt, optimize=True)
            tr_c1 = np.sum(C1 * C1, axis=(2, 3))
            tr2_g = np.sum(d_val * d_val * (1.0 - 2.0 * h_raw), axis=1) + tr_c0 + 2.0 * tr_01 + tr_c1
            df_des = np.clip((tr_g * tr_g) / np.maximum(tr2_g, 1e-30), 1.0, df_full)
        return T_w, Qt, inv_1mh, df_des, (Qd_svd * keep_d[:, None, :])

    def _eval_omnibus_block(
        Xp_blk: np.ndarray,
        r0_blk: np.ndarray,
        sr_blk: np.ndarray,
        cached_design: tuple | None = None,
        return_eb: bool = False,
    ):
        """Evaluate exact q-DoF Smyth-HC2 omnibus Rao score F-tail pivot via orthonormal residual form."""
        Bb = sr_blk.shape[0]
        if cached_design is not None:
            T_w, Qt, inv_1mh, df_des, Q_draw_b = cached_design
            if T_w.shape[0] == 1 and Bb > 1:
                T_w = np.broadcast_to(T_w, (Bb, D, T_w.shape[2], M))
                Qt = np.broadcast_to(Qt, (Bb, M, D, Qt.shape[3]))
                df_des = np.broadcast_to(df_des, (Bb, M))
        else:
            T_w, Qt, inv_1mh, df_des, Q_draw_b = _prepare_omnibus_design(Xp_blk)

        sr_w = sr_blk * inv_sqrt_W0[None, :, :]
        z_q = np.einsum("bmdr,bdm->bmr", Qt, sr_w, optimize=True)
        f0 = np.einsum("bmdr,bmr->bdm", Qt, z_q, optimize=True)
        r_full = r0_blk - sqrt_W0[None, :, :] * f0
        u_unit = Qt.transpose(0, 2, 3, 1) * (r_full * inv_sqrt_W0[None, :, :])[:, :, None, :]
        if has_blocks and G_mat is not None:
            u_g = _agg_blocks(u_unit)
            a_hc = np.maximum(np.sum(u_g * u_g, axis=2), 0.0) * inv_1mh / float(q)
        else:
            a_hc = np.maximum(np.sum(u_unit * u_unit, axis=2), 0.0) * inv_1mh / float(q)

        phi_hc_raw = np.maximum(np.sum(a_hc, axis=1), 1e-4)
        sp_hc, d0_b = smyth_eb_shrink_batch(phi_hc_raw, df_des)
        phi_post = np.maximum(sp_hc, phi_min)
        df_tot = np.minimum(d0_b, 1e4)[:, None] + df_des

        # Exact O(q)-equivariant residual-form multivariate Cauchy gauge (single tested solver in gauge.py)
        inv_phi = 1.0 / np.maximum(phi_post, 1e-8)
        Info_phi = np.einsum("bdjm,bdkm,bm->bmjk", T_w, T_w, inv_phi, optimize=True)
        Tf_phi = np.einsum("bdjm,bdm,bm->bmj", T_w, f0, inv_phi, optimize=True)
        f0_norm2_phi = np.sum(f0 * f0, axis=1) * inv_phi
        c_q = _multivariate_cauchy_mode_residual_batch(Info_phi, Tf_phi, f0_norm2_phi, v_tilde, q_dof=float(q))
        r_final = f0 + np.einsum("bdjm,bj->bdm", T_w, c_q, optimize=True)
        Q_adj = np.maximum(np.sum(r_final * r_final, axis=1), 0.0)
        F_omni = Q_adj / (float(q) * phi_post)
        t_out = -f_dist.logsf(F_omni, float(q), df_tot)
        if return_eb:
            eb_vec_0, resp_0, pi0_0 = stage2_omnibus_eb_vec(
                Q_draw_b[0], r_final[0], W0, phi_post[0], v_tilde, float(q)
            )
            return t_out, eb_vec_0, resp_0, pi0_0
        return t_out

    # Pure mathematical regime split: exact stratified permutation whenever a discrete exchangeable group exists (b_exact > 0)
    rng = np.random.default_rng(seed)
    x_target_for_perm = Xp_obs[:, 0] if q == 1 else Xp_obs
    perm_info = exact_permutation_space_info(
        x_target_for_perm, batch_strata, target_is_categorical, sample_blocks=sample_blocks
    )
    use_perm = perm_info["b_exact"] > 0
    b_orbit = int(perm_info["b_orbit"])
    b_nontrivial = int(perm_info["b_nontrivial"])
    p_min_attainable = float(perm_info["p_min_attainable"])
    # Exact pooled-leaf minimum attainable BH q-value when 1 of M leaves achieves zero exceedances
    # across b_nontrivial = b_orbit - 1 non-trivial orbits: p_min = 1 / (1 + (b_orbit - 1) * M), q_min = M * p_min.
    q_min_attainable = (
        (0.0 if b_orbit > 10**18 else float(M) / (1.0 + float(b_orbit - 1) * float(M)))
        if (use_perm and M > 0 and b_orbit > 1)
        else (1.0 if use_perm else 0.0)
    )
    design_underpowered = bool(use_perm and q_min_attainable > float(alpha))
    regime = "exact_stratified_permutation" if use_perm else "latent_wild_mammen_pln_bootstrap"

    # 1. Observed draw (cache fixed design quantities for bootstrap reuse)
    if q == 1:
        xp_obs = Xp_obs[:, 0]
        w_g_norm = v_tilde / max(float(np.sum(v_tilde)), 1e-12)
        obs_design_1 = _prepare_1dof_design(xp_obs[None, :])
        b_obs, se_obs, Psi_obs, df_obs = _eval_1dof_block(
            xp_obs[None, :], r0_obs[None, :, :], sr_obs[None, :, :], cached_design=obs_design_1
        )
        c_obs, pi0_obs, eb_obs, resp_null_obs = stage2_asymmetric_eb_gauge_batch(
            b_obs, se_obs, null_leaf.df_total, v_tilde, return_resp=True
        )
        beta_obs_adj = b_obs[0] + float(c_obs[0])
        t_leaf_obs = np.abs(beta_obs_adj / np.maximum(se_obs[0], 1e-12))
        lam_obs_arr, _, _, t_sure_obs = correlated_sure_witness_batch(
            beta_obs_adj[None, :], se_obs, Psi_obs, eigvals_L, eigvecs_L, tau_cap=tau_comp, leaf_degrees=leaf_degrees
        )
        obs_max_abs = -student_t.logsf(np.maximum(t_leaf_obs, t_sure_obs[0]), df=df_obs[0])
        c_hat = float(c_obs[0])
        pi0_hat = float(pi0_obs[0])
        leaf_resp_null = resp_null_obs[0]
        lam_obs = float(lam_obs_arr[0])
        h_ev = 1.0 / (1.0 + lam_obs * eigvals_L)
        if leaf_degrees is not None:
            sd_obs = np.sqrt(np.maximum(np.asarray(leaf_degrees, dtype=np.float64), 1e-30))
            leaf_beta_eb_smooth = (((eb_obs[0] * sd_obs) @ eigvecs_L) * h_ev) @ eigvecs_L.T / sd_obs
        else:
            leaf_beta_eb_smooth = ((eb_obs[0] @ eigvecs_L) * h_ev) @ eigvecs_L.T
        leaf_beta_raw = beta_obs_adj
        leaf_beta_eb_vec = leaf_beta_eb_smooth[:, None]
        leaf_se = se_obs[0]
        obs_design_q = None
    else:
        obs_design_1 = None
        obs_design_q = _prepare_omnibus_design(Xp_obs[None, :, :])
        om_t, leaf_beta_eb_vec, leaf_resp_null, pi0_hat = _eval_omnibus_block(
            Xp_obs[None, :, :], r0_obs[None, :, :], sr_obs[None, :, :], cached_design=obs_design_q, return_eb=True
        )
        obs_max_abs = om_t[0]
        c_hat = 0.0
        lam_obs = 0.0
        leaf_beta_raw = np.zeros(M, dtype=np.float64)
        leaf_beta_eb_smooth = np.zeros(M, dtype=np.float64)
        leaf_se = np.zeros(M, dtype=np.float64)

    # Degenerate discrete design with 0 non-trivial orbits (e.g. 1-vs-1)
    if use_perm and b_nontrivial == 0:
        ones_m = np.ones(M, dtype=np.float64)
        inv_xs0 = (1.0 / x_scale_1dof) if x_scale_1dof != 1.0 else 1.0
        return {
            "c_hat": float(c_hat) * inv_xs0,
            "pi0_hat": pi0_hat,
            "lam_sure": lam_obs,
            "q_star": float(alpha),
            "calibration_regime": regime,
            "n_draws_used": 0,
            "p_min_attainable": 1.0,
            "design_underpowered_for_alpha": True,
            "b_orbit": b_orbit,
            "mc_se_q": 0.0,
            "mc_se_lfdr": 0.0,
            "n_draws_capped": False,
            "leaf_beta_raw": leaf_beta_raw * inv_xs0,
            "leaf_beta_eb": leaf_beta_eb_smooth * inv_xs0,
            "leaf_beta_eb_vec": leaf_beta_eb_vec * inv_xs0,
            "leaf_se": leaf_se * inv_xs0,
            "leaf_pval": ones_m,
            "leaf_fdr": ones_m.copy(),
            "leaf_lfdr": ones_m.copy(),
            "leaf_sig": np.zeros(M, dtype=bool),
            "obs_max_abs": obs_max_abs,
            "leaf_ash_resp_null": leaf_resp_null,
            "reference_weight_share": 1.0,
            "alt_reference_lfc_shift": None,
        }

    # Prepare null generator (exact deduplicated permutation stream OR Mammen wild PLN bootstrap)
    if use_perm:
        assert batch_strata is not None
        perm_stream = StratifiedPermutationStream(x_target_for_perm, batch_strata, rng, sample_blocks=sample_blocks)
        p_neg = m_neg = m_pos = 0.0
        log_mgf_u = None
    else:
        perm_stream = None
        phi_g = (1.0 + math.sqrt(5.0)) / 2.0
        p_neg = (math.sqrt(5.0) + 1.0) / (2.0 * math.sqrt(5.0))
        m_neg = -(phi_g - 1.0)
        m_pos = phi_g
        u_neg = np.clip(m_neg * null_leaf.u_resid, -4.0, 4.0)
        u_pos = np.clip(m_pos * null_leaf.u_resid, -4.0, 4.0)
        log_mgf_u = np.log(p_neg * np.exp(u_neg) + (1.0 - p_neg) * np.exp(u_pos))

    # Memory-bounded evaluation chunk size (~64 MB working buffer per chunk)
    bytes_per_draw = max(D * M * 8, 1)
    B_blk_max = max(1, min(64, int(64_000_000 // bytes_per_draw)))

    tracker = SequentialCalibrationTracker(
        obs_max_abs,
        p_min_attainable=p_min_attainable,
        b_nontrivial=perm_stream.b_enum_total if (use_perm and perm_stream is not None) else 0,
        n_groups=16,
    )
    omni_med_list: list[float] = []

    _cuda_ctx = None
    if q == 1 and not has_blocks and device in ("cuda", "auto") and M >= 16:
        try:
            import torch as _torch
            if _torch.cuda.is_available():
                _dev = _torch.device("cuda")
                _ev_t = _torch.as_tensor(eigvals_L, dtype=_torch.float64, device=_dev)
                _evec_t = _torch.as_tensor(eigvecs_L, dtype=_torch.float64, device=_dev)
                _evec_T_t = _evec_t.T.contiguous()
                _sd_t = _torch.sqrt(_torch.clamp(_torch.as_tensor(leaf_degrees, dtype=_torch.float64, device=_dev), min=1e-30)) if leaf_degrees is not None else None
                _isd_t = (1.0 / _sd_t) if _sd_t is not None else None
                _cuda_ctx = (
                    _torch, _dev,
                    _torch.as_tensor(W0, dtype=_torch.float64, device=_dev),
                    _torch.as_tensor(sqrt_W0, dtype=_torch.float64, device=_dev),
                    _torch.as_tensor(inv_sqrt_W0, dtype=_torch.float64, device=_dev),
                    _torch.as_tensor(U0_w, dtype=_torch.float64, device=_dev) if U0_w is not None else None,
                    _torch.as_tensor(h0_mat, dtype=_torch.float64, device=_dev),
                    _torch.as_tensor(h0_raw, dtype=_torch.float64, device=_dev),
                    _torch.as_tensor(X0, dtype=_torch.float64, device=_dev) if P0 > 0 else None,
                    _torch.as_tensor(X0_pairs, dtype=_torch.float64, device=_dev) if (P0 > 0 and X0_pairs is not None) else None,
                    _torch.as_tensor(X0W0X0_inv, dtype=_torch.float64, device=_dev) if P0 > 0 else None,
                    _torch.as_tensor(r0_obs, dtype=_torch.float64, device=_dev),
                    _torch.as_tensor(sr_obs, dtype=_torch.float64, device=_dev),
                    _torch.as_tensor(w_g_norm, dtype=_torch.float64, device=_dev),
                    _ev_t, _evec_t, _evec_T_t, _sd_t, _isd_t,
                )
        except ImportError:
            _cuda_ctx = None

    # Precompute nuisance-residualized observed contrast subspace for q > 1 permutation tie matching
    # (eliminates floating-point rounding drift when relabeling singleton-donor arms preserves the exact subspace)
    _U_xp_obs_q = None
    _Q0_nuis_q = None
    if use_perm and q > 1:
        if P0 > 0:
            _Q0_nuis_q, _ = np.linalg.qr(X0, mode="reduced")
            _Xp_res0 = Xp_obs - _Q0_nuis_q @ (_Q0_nuis_q.T @ Xp_obs)
        else:
            _Xp_res0 = Xp_obs
        _u0, _s0, _ = np.linalg.svd(_Xp_res0, full_matrices=False)
        if _s0.size >= q and float(_s0[q - 1]) > 1e-10 * max(float(_s0[0]), 1.0):
            _U_xp_obs_q = _u0[:, :q]

    def _eval_perm_chunk_cpu(x_chunk: np.ndarray) -> np.ndarray:
        nb = x_chunk.shape[0]
        r0_b = np.broadcast_to(r0_obs[None, :, :], (nb, D, M))
        sr_b = np.broadcast_to(sr_obs[None, :, :], (nb, D, M))
        if q == 1:
            b_b, se_b, Psi_b, df_b = _eval_1dof_block(x_chunk, r0_b, sr_b, cached_design=None)
            c_b = _cauchy_mode_batch(b_b, np.maximum(se_b, 1e-8), w_g_norm)
            b_adj_b = b_b + c_b[:, None]
            t_leaf_b = np.abs(b_adj_b / np.maximum(se_b, 1e-12))
            _, _, _, t_sure_b = correlated_sure_witness_batch(
                b_adj_b, se_b, Psi_b, eigvals_L, eigvecs_L, tau_cap=tau_comp, leaf_degrees=leaf_degrees
            )
            del Psi_b
            return -student_t.logsf(np.maximum(t_leaf_b, t_sure_b), df=df_b)
        out_q = _eval_omnibus_block(x_chunk, r0_b, sr_b, cached_design=None)
        if _U_xp_obs_q is not None:
            for bi in range(nb):
                xb_i = x_chunk[bi]
                if _Q0_nuis_q is not None:
                    xb_i = xb_i - _Q0_nuis_q @ (_Q0_nuis_q.T @ xb_i)
                _ub, _sb, _ = np.linalg.svd(xb_i, full_matrices=False)
                if _sb.size >= q and float(_sb[q - 1]) > 1e-10 * max(float(_sb[0]), 1.0):
                    if float(np.sum((_ub[:, :q].T @ _U_xp_obs_q) ** 2)) >= float(q) - 1e-10:
                        out_q[bi] = obs_max_abs
        return out_q

    def _eval_and_ingest_perm(draws_arr: np.ndarray) -> None:
        n_tot = draws_arr.shape[0]
        if q == 1 and _cuda_ctx is not None:
            (_torch, _dev, W0_t, sw_t, isw_t, U0_t, h0_t, h0_raw_t, X0_t, X0p_t, K_t, r0_t, sr_t, wg_t, ev_t, evec_t, evec_T_t, sd_t, isd_t) = _cuda_ctx
            for s0 in range(0, n_tot, B_blk_max):
                s1 = min(s0 + B_blk_max, n_tot)
                nb = s1 - s0
                x_b = draws_arr[s0:s1]
                with _torch.no_grad():
                    xb_t = _torch.as_tensor(x_b, dtype=_torch.float64, device=_dev)
                    ux_t = xb_t[:, :, None] * sw_t[None, :, :]
                    if U0_t is not None:
                        proj_t = _torch.einsum("mdr,bdm->bmr", U0_t, ux_t)
                        ux_t = ux_t - _torch.einsum("mdr,bmr->bdm", U0_t, proj_t)
                    xo_t = ux_t * isw_t[None, :, :]
                    wxo_t = W0_t[None, :, :] * xo_t
                    info_t = _torch.clamp(_torch.sum(xo_t * wxo_t, dim=1), min=1e-12)
                    hp_t = (xo_t * wxo_t) / info_t[:, None, :]
                    h_tot_t = _torch.clamp(h0_t[None, :, :] + hp_t, 0.0, 0.90)
                    inv_1mh_t = 1.0 / (1.0 - h_tot_t)
                    sqrt_inv_1mh_t = _torch.sqrt(inv_1mh_t)
                    d_val_t = hp_t * inv_1mh_t
                    h_raw_t = _torch.clamp(h0_raw_t[None, :, :] + hp_t, 0.0, 1.0)
                    tr_g_t = _torch.sum(d_val_t * (1.0 - h_raw_t), dim=1)
                    if X0p_t is not None:
                        wd_t = W0_t[None, :, :] * d_val_t
                        C0_t = (wd_t.permute(0, 2, 1).reshape(nb * M, D) @ X0p_t).reshape(nb, M, P0, P0)
                        KC0_t = _torch.matmul(K_t[None, :, :, :], C0_t)
                        tr_c0_t = _torch.sum(KC0_t * KC0_t.transpose(2, 3), dim=(2, 3))
                        v0_t = ((wd_t * xo_t).permute(0, 2, 1).reshape(nb * M, D) @ X0_t).reshape(nb, M, P0) / _torch.sqrt(info_t)[:, :, None]
                        kv0_t = _torch.matmul(K_t[None, :, :, :], v0_t[:, :, :, None])[:, :, :, 0]
                        v0kv0_t = _torch.sum(v0_t * kv0_t, dim=2)
                        tu_t = _torch.sum(d_val_t * hp_t, dim=1) ** 2
                        tr2_g_t = _torch.sum(d_val_t * d_val_t * (1.0 - 2.0 * h_raw_t), dim=1) + tr_c0_t + 2.0 * v0kv0_t + tu_t
                    elif U0_t is not None:
                        C0_u = _torch.einsum("mdr,bdm,mds->bmrs", U0_t, d_val_t, U0_t)
                        tr_c0_t = _torch.sum(C0_u * C0_u, dim=(2, 3))
                        v0_u = _torch.einsum("mdr,bdm->bmr", U0_t, d_val_t * (ux_t / _torch.sqrt(info_t)[:, None, :]))
                        tr_01_t = _torch.sum(v0_u * v0_u, dim=2)
                        tu_t = _torch.sum(d_val_t * hp_t, dim=1) ** 2
                        tr2_g_t = _torch.sum(d_val_t * d_val_t * (1.0 - 2.0 * h_raw_t), dim=1) + tr_c0_t + 2.0 * tr_01_t + tu_t
                    else:
                        tu_t = _torch.sum(d_val_t * hp_t, dim=1) ** 2
                        tr2_g_t = _torch.sum(d_val_t * d_val_t * (1.0 - 2.0 * h_raw_t), dim=1) + tu_t
                    df_des_np = _torch.clamp((tr_g_t * tr_g_t) / _torch.clamp(tr2_g_t, min=1e-30), 1.0, float(df_full)).cpu().numpy()

                    score_t = _torch.sum(xo_t * sr_t[None, :, :], dim=1)
                    beta_t = score_t / info_t
                    rf_t = r0_t[None, :, :] - beta_t[:, None, :] * wxo_t
                    a_hc_t = (xo_t * xo_t) * (rf_t * rf_t) * inv_1mh_t / info_t[:, None, :]
                    Psi_t = (xo_t * rf_t * sqrt_inv_1mh_t) / info_t[:, None, :]
                    Psi_t = Psi_t - _torch.mean(Psi_t, dim=1, keepdim=True)
                    phi_hc_raw_np = _torch.clamp(_torch.sum(a_hc_t, dim=1), min=1e-4).cpu().numpy()
                    sp_hc_np, d0_b_np = smyth_eb_shrink_batch(phi_hc_raw_np, df_des_np)
                    phi_post_np = np.maximum(sp_hc_np, phi_min)
                    df_b = np.minimum(d0_b_np, 1e4)[:, None] + df_des_np
                    se_t = _torch.sqrt(_torch.as_tensor(phi_post_np, dtype=_torch.float64, device=_dev) / info_t)
                    c_t = _cauchy_mode_batch_cuda(beta_t, _torch.clamp(se_t, min=1e-8), wg_t)
                    b_adj_t = beta_t + c_t[:, None]
                    t_leaf_t = _torch.abs(b_adj_t / _torch.clamp(se_t, min=1e-12))
                    t_sure_t = _correlated_sure_witness_batch_cuda(
                        b_adj_t, se_t, Psi_t, ev_t, evec_t, evec_T_t, tau_comp, sd_t, isd_t
                    )
                    t_max_np = _torch.maximum(t_leaf_t, t_sure_t).cpu().numpy()
                    null_chunk = -student_t.logsf(t_max_np, df=df_b)
                tracker.update(null_chunk)
            return

        for s0 in range(0, n_tot, B_blk_max):
            null_chunk = _eval_perm_chunk_cpu(draws_arr[s0 : min(s0 + B_blk_max, n_tot)])
            if q > 1:
                omni_med_list.append(float(np.median(null_chunk)))
            tracker.update(null_chunk)

    def _eval_and_ingest_boot(n_want: int) -> None:
        assert log_mgf_u is not None
        log_mu0 = np.log(np.maximum(null_leaf.mu0, 1e-8))
        inv_kap = 1.0 / np.maximum(kappa_leaf, 1e-4)
        for s0 in range(0, n_want, B_blk_max):
            nb = min(B_blk_max, n_want - s0)
            xi_units_b = np.where(rng.random((nb, n_units)) < p_neg, m_neg, m_pos)
            xi_b = xi_units_b[:, blk_inv]
            eta_b = log_mu0[None, :, :] + np.clip(
                xi_b[:, :, None] * null_leaf.u_resid[None, :, :], -4.0, 4.0
            ) - log_mgf_u[None, :, :]
            lam_b = np.clip(np.exp(eta_b) * inv_kap[None, :, :], 0.0, 1e9)
            C_b = rng.poisson(lam_b).astype(np.float64) * kappa_leaf[None, :, :]
            sr_b = laplace_score_newton(C_b, null_leaf.mu0[None, :, :], kappa_leaf[None, :, :], null_leaf.sigma2_0[None, None, :])
            X0sr_b = np.einsum("dp,bdm->bmp", X0, sr_b, optimize=True)
            g0_b = np.einsum("mpq,bmq->bmp", X0W0X0_inv, X0sr_b, optimize=True)
            r0_b = sr_b - W0[None, :, :] * np.einsum("dp,bmp->bdm", X0, g0_b, optimize=True)
            if q == 1:
                x_b = np.broadcast_to(xp_obs[None, :], (nb, D))
                b_b, se_b, Psi_b, df_b = _eval_1dof_block(x_b, r0_b, sr_b, cached_design=obs_design_1)
                c_b = _cauchy_mode_batch(b_b, np.maximum(se_b, 1e-8), w_g_norm)
                b_adj_b = b_b + c_b[:, None]
                t_leaf_b = np.abs(b_adj_b / np.maximum(se_b, 1e-12))
                _, _, _, t_sure_b = correlated_sure_witness_batch(
                    b_adj_b, se_b, Psi_b, eigvals_L, eigvecs_L, tau_cap=tau_comp, leaf_degrees=leaf_degrees
                )
                null_chunk = -student_t.logsf(np.maximum(t_leaf_b, t_sure_b), df=df_b)
                del Psi_b
            else:
                Xp_b = np.broadcast_to(Xp_obs[None, :, :], (nb, D, q))
                null_chunk = _eval_omnibus_block(Xp_b, r0_b, sr_b, cached_design=obs_design_q)
                omni_med_list.append(float(np.median(null_chunk)))
            tracker.update(null_chunk)

    n_draws_capped = False
    exact_done = False
    if n_draws is not None:
        # Caller requested an explicit draw budget
        B_fixed = int(n_draws)
        if use_perm and perm_stream is not None:
            draws_arr, exact_done = perm_stream.draw_batch(B_fixed)
            _eval_and_ingest_perm(draws_arr)
        else:
            _eval_and_ingest_boot(B_fixed)
        mc_se_q, mc_se_lfdr = tracker.achieved_mc_se(exact_complete=exact_done)
    else:
        # Exact sequential self-stopping in doubling batches with safety ceiling max_draws
        mc_tol_eff = float(mc_tol) if mc_tol is not None else (0.05 * float(alpha))
        cap_draws = max(int(max_draws), 1)
        batch_want = min(_initial_batch_size(alpha, n_groups=tracker.G), cap_draws)
        stage_k = 1
        while True:
            rem_cap = cap_draws - tracker.B_done
            if rem_cap <= 0:
                n_draws_capped = True
                break
            n_req = min(batch_want, rem_cap)
            if use_perm and perm_stream is not None:
                draws_arr, exact_done = perm_stream.draw_batch(n_req)
                _eval_and_ingest_perm(draws_arr)
            else:
                _eval_and_ingest_boot(n_req)
                exact_done = False
            if tracker.is_settled(stage_k, alpha, mc_tol_eff, exact_complete=exact_done, leaf_masses=leaf_masses):
                break
            if tracker.B_done >= cap_draws:
                n_draws_capped = True
                warnings.warn(
                    f"Self-stopping DA calibration reached max_draws={cap_draws} before all boundary leaves "
                    f"settled within mc_tol={mc_tol_eff:.4g} (achieved mc_se_q={tracker.last_mc_se_q:.4g}, "
                    f"mc_se_lfdr={tracker.last_mc_se_lfdr:.4g}).",
                    UserWarning,
                    stacklevel=2,
                )
                break
            batch_want = max(tracker.B_done, batch_want)
            stage_k += 1
        mc_se_q, mc_se_lfdr = tracker.achieved_mc_se(exact_complete=exact_done)

    leaf_pval, leaf_fdr, leaf_lfdr = tracker.estimates()
    leaf_sig = leaf_fdr <= alpha
    if q >= 2 and len(omni_med_list) > 0:
        pi0_hat = float(np.mean(obs_max_abs < float(np.median(omni_med_list))))
    if q == 1:
        # Normalized spectral gauge weight supporting the chosen reference mode (point-null ash responsibility)
        ref_weight_share, alt_ref_lfc_shift = assess_gauge_ambiguity(
            b_obs[0], se_obs[0], v_tilde, c_hat, leaf_resp_null
        )
    else:
        ref_weight_share = float(pi0_hat)
        alt_ref_lfc_shift = None

    if x_scale_1dof != 1.0:
        inv_xs = 1.0 / x_scale_1dof
        c_hat = float(c_hat) * inv_xs
        leaf_beta_raw = leaf_beta_raw * inv_xs
        leaf_beta_eb_smooth = leaf_beta_eb_smooth * inv_xs
        leaf_beta_eb_vec = leaf_beta_eb_vec * inv_xs
        leaf_se = leaf_se * inv_xs
        if alt_ref_lfc_shift is not None:
            alt_ref_lfc_shift = float(alt_ref_lfc_shift) * inv_xs

    return {
        "c_hat": c_hat,
        "pi0_hat": pi0_hat,
        "lam_sure": lam_obs,
        "q_star": float(alpha),
        "calibration_regime": regime,
        "n_draws_used": int(tracker.B_done),
        "p_min_attainable": p_min_attainable,
        "q_min_attainable": q_min_attainable,
        "design_underpowered_for_alpha": design_underpowered,
        "b_orbit": b_orbit,
        "mc_se_q": float(mc_se_q),
        "mc_se_lfdr": float(mc_se_lfdr),
        "n_draws_capped": bool(n_draws_capped),
        "leaf_beta_raw": leaf_beta_raw,
        "leaf_beta_eb": leaf_beta_eb_smooth,
        "leaf_beta_eb_vec": leaf_beta_eb_vec,
        "leaf_se": leaf_se,
        "leaf_pval": leaf_pval,
        "leaf_fdr": leaf_fdr,
        "leaf_lfdr": leaf_lfdr,
        "leaf_sig": leaf_sig,
        "obs_max_abs": obs_max_abs,
        "leaf_ash_resp_null": leaf_resp_null,
        "reference_weight_share": float(ref_weight_share),
        "alt_reference_lfc_shift": alt_ref_lfc_shift,
    }
