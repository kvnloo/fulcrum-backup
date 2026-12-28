"""Public AnnData and NumPy API for Fulcrum."""
from __future__ import annotations
from dataclasses import dataclass, replace
import gc
import time
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .abundance import changes
from .calibration import exact_permutation_space_info
from ._packed import CompactCSR, ThinnedView
from .depth import _COMPACT_LOOKS, both_sides_alike, mixed, within_blocks
from .expression import StateChanges, StateTest, in_rows
from .forest import Forest, Look, bring_together
from .glmm import build_design_matrix
from .intrinsic import IntrinsicShiftResult, test_intrinsic_state_shift
from .looks import together
from .quantize import QuantizedManifold, _cpu_worker_budget, _resolve_torch_device, bounded_map, project_leaf_values_streaming, worker_pool
from .trees import effective_depth

TREES = 32                       # of populations: the more, the less a call hangs on chance (by the square root), and the longer it takes
LOOKS = 8                        # at a study from which molecules or cells have to be left out at random, each with its share of the trees
STATES = 4                       # of these looks with a test of expression


@dataclass
class FulcrumResult:
    """Result container returned by fulcrum.fit() and fulcrum.fit_arrays()."""
    da_lfc: np.ndarray              # (N,) closure-invariant, EB-regularized log2 fold change (0 for multi-DoF omnibus)
    da_fdr: np.ndarray              # (N,) cell-level family-wise abundance p-value (assigned by hard leaf)
    da_score: np.ndarray            # (N,) continuous multi-resolution spectral-smoothed abundance shift score
    da_sig: np.ndarray              # (N,) bool significant DA calls (da_fdr <= alpha)
    birth_index: np.ndarray         # (N,) de novo state birth index in [0, 1]
    normal_disp: np.ndarray         # (N,) normal-bundle displacement magnitude
    did_align: bool                 # True if Macro-WFR pullback was applied (align='auto')
    contrast_name: str              # Tested contrast column, omnibus term, or linear contrast
    calibration_regime: str         # multires_wild_cluster_bootstrap or empty_latent
    n_leaves: int                   # Number of data-driven manifold leaves M
    q_star: float                   # Minimum leaf family-wise p-value across the manifold
    pi0_hat: float                  # Fraction of manifold leaves not called significant at alpha
    c_hat_log2: float               # Stage-2 compositional gauge shift (log2 scale)
    tau_comp: float                 # Closed-form spectral heat-trace relaxation scale
    elapsed_s: float                # Wall-clock runtime in seconds
    leaf_table: pd.DataFrame        # Per-leaf summary table (M rows)
    manifold: QuantizedManifold     # Fitted quantized manifold. Cells that were left out to even the numbers of cells have a leaf, but weight 0, and are not in its counts
    state_score: np.ndarray | None = None      # (N,) continuous score of a change of expression, to rank cells by
    state_fdr: np.ndarray | None = None        # (N,) cell-level family-wise p-value of a change of expression (linear test: BH q-value)
    state_sig: np.ndarray | None = None        # (N,) bool significant changes of expression (state_fdr <= alpha)
    state_mag: np.ndarray | None = None        # (N,) expected standard deviation of the genes' log2 fold-changes (linear test: size of the shift)
    intrinsic: IntrinsicShiftResult | None = None  # the linear test: contrasts with several degrees of freedom, and values that are not counts
    gene_names: np.ndarray | None = None
    p_min_attainable: float = 0.0   # Exact minimum attainable permutation p-value (1 / b_orbit for discrete designs)
    design_underpowered_for_alpha: bool = False  # True when p_min_attainable > alpha
    n_draws_used: int = 0           # Exact number of null draws evaluated
    mc_se_q: float = 0.0            # Monte Carlo SE estimate sqrt(alpha*(1-alpha)/n_draws) on DA p-values
    mc_se_lfdr: float = 0.0         # Monte Carlo SE estimate on DA p-values
    n_draws_capped: bool = False    # never: draws end when p-values are known well enough
    reference_weight_share: float = 1.0  # Spectral heat-trace gauge weight supporting chosen reference
    alt_reference_lfc_shift: float | None = None  # Alternative reference shift (log2) if ref share < 0.5
    da_neglog10_p: np.ndarray | None = None  # (N,) evidence for a change in abundance, on the scale of -log10 p, evened out among neighbours: to rank by; calls are made by da_fdr
    intrinsic_skipped_non_count: bool = False
    intrinsic_skipped_reason: str | None = None
    state_doubt: np.ndarray | None = None      # (N,) probability that the expression of the cell's population did not change
    state_community: np.ndarray | None = None  # (N,) the changed community a called cell belongs to, -1 elsewhere
    states: StateChanges | None = None         # changed communities and their genes (contrasts with one degree of freedom)

    def gene_table(self, top_n: int = 30) -> pd.DataFrame:
        """The top_n genes with the strongest evidence for every changed community, each gene where it most probably changed (community, gene, lfc, evidence: the logarithm of the odds that it
        changed there, fdr). From the linear test, that is for a contrast with several degrees of freedom or values that are not counts: the top_n genes over all populations (gene, tstat, lfc,
        pval, fdr). Genes without names are called gene_0, gene_1 and so on."""
        if self.states is not None:
            df = self.states.genes.groupby("community", sort=False).head(top_n).reset_index(drop=True)
            at = df["gene"].to_numpy(dtype=np.int64)
            df["gene"] = self.gene_names[at] if self.gene_names is not None else [f"gene_{i}" for i in at]
            return df
        if self.intrinsic is None:
            if self.intrinsic_skipped_non_count:
                raise ValueError(
                    f"Intrinsic state-shift testing was skipped ({self.intrinsic_skipped_reason}); "
                    "pass raw counts via layer= or set allow_non_count=True to opt in."
                )
            raise ValueError("Intrinsic state-shift testing was not enabled (pass test_intrinsic=True).")
        gnames = (
            self.gene_names
            if self.gene_names is not None
            else np.array([f"gene_{i}" for i in range(len(self.intrinsic.gene_tstat))])
        )
        df = pd.DataFrame({
            "gene": gnames,
            "tstat": self.intrinsic.gene_tstat,
            "lfc": self.intrinsic.gene_lfc,
            "pval": self.intrinsic.gene_pval,
            "fdr": self.intrinsic.gene_fdr,
        })
        df["abs_t"] = np.abs(df["tstat"])
        df = df.sort_values(["fdr", "pval", "abs_t"], ascending=[True, True, False]).drop(columns=["abs_t"])
        return df.head(top_n).reset_index(drop=True)


def _build_empty_latent_result(
    N: int,
    donor_labels: np.ndarray,
    X: np.ndarray,
    target_cols: list[int],
    batch_strata: np.ndarray | None,
    target_is_cat: bool,
    blocks_aligned: np.ndarray | None,
    contrast_label: str,
    alpha: float,
    test_intrinsic: bool,
    X_expr,
    gene_names,
    t0: float,
) -> FulcrumResult:
    """Return a valid, single-leaf no-structure FulcrumResult when Z has 0 latent columns (shape (N, 0))."""
    donor_names, donor_codes, donor_counts = np.unique(donor_labels, return_inverse=True, return_counts=True)
    donor_codes = donor_codes.astype(np.int32)
    D = len(donor_names)
    n_eff_donor = effective_depth(donor_counts)[0] if D > 0 else 0.0
    w = (1.0 / (float(D) * donor_counts[donor_codes].astype(np.float64))) if N > 0 and D > 0 else np.zeros(N, dtype=np.float64)
    C_leaf = donor_counts.astype(np.float64)[:, None]
    qm = QuantizedManifold(
        leaf_centroids=np.zeros((1, 0), dtype=np.float64),
        leaf_iso_vars=np.zeros(1, dtype=np.float64),
        leaf_masses=np.ones(1, dtype=np.float64),
        cell_leaf_hard=np.zeros(N, dtype=np.int32),
        donor_codes=donor_codes,
        donor_names=donor_names,
        donor_counts=donor_counts,
        n_eff_donor=n_eff_donor,
        cell_weights=w,
        C_leaf=C_leaf,
        C2_leaf=C_leaf.copy(),
        kappa_leaf=np.ones((D, 1), dtype=np.float64),
        gram_leaves=np.ones((1, 1), dtype=np.float64),
    )

    x_target_for_perm = X[:, target_cols[0]] if len(target_cols) == 1 else X[:, target_cols]
    pinfo = exact_permutation_space_info(
        x_target_for_perm, batch_strata, target_is_cat, sample_blocks=blocks_aligned
    )
    p_min = float(pinfo["p_min_attainable"])
    underpowered = bool(pinfo["b_exact"] > 0 and p_min > float(alpha))

    leaf_df = pd.DataFrame({
        "leaf_id": np.array([0], dtype=int),
        "mass": np.array([1.0], dtype=np.float64),
        "heat_trace_weight": np.array([1.0], dtype=np.float64),
        "lfc_log2": np.array([0.0], dtype=np.float64),
        "lfc_raw_log2": np.array([0.0], dtype=np.float64),
        "se_log2": np.array([0.0], dtype=np.float64),
        "pval": np.array([1.0], dtype=np.float64),
        "fdr": np.array([1.0], dtype=np.float64),
        "sig": np.array([False], dtype=bool),
    })

    intr_res: IntrinsicShiftResult | None = None
    if test_intrinsic and X_expr is not None:
        G = int(X_expr.shape[1])
        intr_res = IntrinsicShiftResult(
            leaf_f_stat=np.zeros(1, dtype=np.float64),
            leaf_pval=np.ones(1, dtype=np.float64),
            leaf_fdr=np.ones(1, dtype=np.float64),
            leaf_sig=np.zeros(1, dtype=bool),
            leaf_shift_mag=np.zeros(1, dtype=np.float64),
            cell_score=np.zeros(N, dtype=np.float64),
            cell_fdr=np.ones(N, dtype=np.float64),
            cell_sig=np.zeros(N, dtype=bool),
            cell_shift_mag=np.zeros(N, dtype=np.float64),
            gene_tstat=np.zeros(G, dtype=np.float64),
            gene_lfc=np.zeros(G, dtype=np.float64),
            gene_pval=np.ones(G, dtype=np.float64),
            gene_fdr=np.ones(G, dtype=np.float64),
            q_star=float(alpha),
            calibration_regime="empty_latent",
            exposure_norm_applied=False,
            p_min_attainable=p_min,
            design_underpowered_for_alpha=underpowered,
            n_draws_used=0,
        )
        leaf_df["state_f_stat"] = intr_res.leaf_f_stat
        leaf_df["state_pval"] = intr_res.leaf_pval
        leaf_df["state_fdr"] = intr_res.leaf_fdr
        leaf_df["state_sig"] = intr_res.leaf_sig
        leaf_df["state_mag"] = intr_res.leaf_shift_mag

    return FulcrumResult(
        da_lfc=np.zeros(N, dtype=np.float64),
        da_fdr=np.ones(N, dtype=np.float64),
        da_score=np.zeros(N, dtype=np.float64),
        da_sig=np.zeros(N, dtype=bool),
        birth_index=np.zeros(N, dtype=np.float64),
        normal_disp=np.zeros(N, dtype=np.float64),
        did_align=False,
        contrast_name=contrast_label,
        calibration_regime="empty_latent",
        n_leaves=1,
        q_star=float(alpha),
        pi0_hat=1.0,
        c_hat_log2=0.0,
        tau_comp=0.0,
        elapsed_s=time.perf_counter() - t0,
        leaf_table=leaf_df,
        manifold=qm,
        state_score=intr_res.cell_score if intr_res is not None else None,
        state_fdr=intr_res.cell_fdr if intr_res is not None else None,
        state_sig=intr_res.cell_sig if intr_res is not None else None,
        state_mag=intr_res.cell_shift_mag if intr_res is not None else None,
        intrinsic=intr_res,
        gene_names=np.asarray(gene_names, dtype=str) if gene_names is not None else None,
        p_min_attainable=p_min,
        design_underpowered_for_alpha=underpowered,
        n_draws_used=0,
    )




def _detect_non_count_matrix(X_expr) -> tuple[bool, str]:
    """Counts are whole numbers >= 0, and not only 0 and 1. Every value is looked at, block by block."""
    if X_expr is None:
        return False, ""
    if sp.issparse(X_expr):
        data = np.asarray(X_expr.data)
        blocks = (data[s : s + 2 ** 24] for s in range(0, data.size, 2 ** 24))
    else:
        blocks = (X_expr[s : s + 8192] for s in range(0, int(X_expr.shape[0]), 8192))
    lo, hi = np.inf, -np.inf
    for blk in blocks:
        arr = np.asarray(blk.data) if sp.issparse(blk) else np.asarray(blk)
        if np.issubdtype(arr.dtype, np.floating) and not (np.isfinite(arr).all() and (arr >= 0).all() and np.array_equal(arr, np.floor(arr))):
            return True, "expression matrix contains non-integer or negative values"
        nz = arr[arr != 0]
        if nz.size > 0:
            lo, hi = min(lo, float(np.min(nz))), max(hi, float(np.max(nz)))
        if lo < 0.0:
            return True, "expression matrix contains negative values"
    if lo == 1.0 and hi == 1.0:
        return True, "expression matrix is strictly binary (0/1 only)"
    return False, ""


def _by_content(Z: np.ndarray, donor: np.ndarray, D: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What hangs on the cells alone, not on where they stand in the table, what they are called or how the axes of the embedding lie: an order of the samples, by their numbers of cells and by how far
    these lie from the middle of all; one of the cells, sample by sample and from the middle outwards; and the places along the axes in which the cells are spread the most, the widest first, each with its
    longer tail up (their directions are the columns of turn, their origin the middle). All in double precision: an embedding that is moved or turned is the same one, but for the rounding of its numbers.
    What is alike in all that is put in order by sums of hashes (whole numbers modulo 2^64: the same in any order)."""
    key, axis, parts = np.empty(len(Z), dtype=np.uint64), np.zeros(Z.shape[1], dtype=np.uint64), range(0, len(Z), 2 ** 16)
    for i in parts:
        bits = mixed((Z[i:i + 2 ** 16].astype(np.float64) + 0.0).view(np.uint64))                    # 0 is 0, whatever its sign
        key[i:i + 2 ** 16] = mixed(bits.sum(axis=1))
        axis += mixed(bits + key[i:i + 2 ** 16, None]).sum(axis=0)
    axes, some = np.argsort(axis, kind="stable"), np.argsort(key, kind="stable")                     # sums are taken in this order: the same to the last digit
    middle, spread, tail = np.zeros(len(axes)), np.zeros((len(axes), len(axes))), np.zeros(len(axes))
    places, far, n = np.empty(Z.shape, dtype=np.float64 if Z.dtype == np.float64 else np.float32), np.empty(len(Z)), np.bincount(donor, minlength=D)
    of = lambda i: Z[some[i:i + 2 ** 16]][:, axes].astype(np.float64)
    for i in parts:
        middle += of(i).sum(axis=0) / len(Z)
    for i in parts:
        y = of(i) - middle
        spread += y.T @ y / len(Z)
    rms = float(np.sqrt(max(float(np.trace(spread)) / max(len(axes), 1), 0.0)))
    scale_rms = rms if rms > 0.0 else 1.0
    turn = np.linalg.eigh(spread)[1][:, ::-1]
    for i in parts:
        y = ((of(i) - middle) @ turn) / scale_rms
        far[some[i:i + 2 ** 16]] = np.einsum("ij,ij->i", y, y)
        places[some[i:i + 2 ** 16]] = y
        tail += (y ** 3).sum(axis=0)
    up = np.where(tail < 0, -1.0, 1.0)
    total = np.zeros(D, dtype=np.uint64)
    np.add.at(total, donor, key)
    order, back = np.lexsort((total, np.bincount(donor[some], far[some], D), n)), np.argsort(axes)
    return order, some[np.lexsort((far[some], np.argsort(order)[donor[some]]))], (places * up).astype(np.float32), (turn * (up * scale_rms))[back], middle[back]


def _in_the_table(qm: QuantizedManifold, turn: np.ndarray, middle: np.ndarray) -> QuantizedManifold:
    """The manifold in the coordinates of the table (_by_content)."""
    s2 = float(np.square(turn[:, 0]).sum()) if turn.shape[1] else 1.0
    return replace(
        qm,
        leaf_centroids=qm.leaf_centroids @ turn.T + middle,
        leaf_iso_vars=qm.leaf_iso_vars * s2,
        tree=replace(qm.tree, centre=qm.tree.centre @ turn.T, spread=qm.tree.spread * s2),
        origin=qm.origin @ turn.T + middle,
    )


def _by_name(qm: QuantizedManifold, names: np.ndarray) -> QuantizedManifold:
    """The manifold with its samples in the order of their names again; names: those of the samples of qm, one after the other."""
    order = np.argsort(names)
    return replace(qm, donor_names=names[order], donor_codes=np.argsort(order)[qm.donor_codes].astype(qm.donor_codes.dtype), donor_counts=qm.donor_counts[order], C_leaf=qm.C_leaf[order],
                   C2_leaf=qm.C2_leaf[order], kappa_leaf=qm.kappa_leaf[order])


def fit_arrays(
    Z: np.ndarray,
    sample_ids: np.ndarray,
    sample_meta: pd.DataFrame,
    design: str = "~ condition",
    contrast: str | np.ndarray | list[float] | None = None,
    X_expr=None,
    gene_names: np.ndarray | list[str] | None = None,
    test_intrinsic: bool = False,
    align: str = "auto",
    alpha: float = 0.05,
    n_draws: int | None = None,
    seed: int = 0,
    device: str = "auto",
    sample_blocks: np.ndarray | list | None = None,
    exposure_norm: str = "auto",
    expression_source: str = "X",
    allow_non_count: bool = False,
) -> FulcrumResult:
    """
    Core NumPy/SciPy API for Fulcrum. Works directly on an embedding matrix Z (N, K),
    per-cell sample IDs (N,), and a sample-level metadata DataFrame indexed by sample ID.
    Pass sample_blocks (length D, aligned with sample_meta or unique sample IDs) for nested/repeated-measures designs.
    When n_draws=None (default), uses exact sequential self-stopping draws (or self-stopping wild cluster bootstrap on finite designs).

    X_expr: counts, cells x genes: whole numbers (if an estimate of ambient RNA was taken away, first round them up or down at random). With them both sides of a contrast with one degree of
    freedom are compared at the same sequencing depth and with the same numbers of cells per donor (fulcrum.depth), whether or not changes of expression are asked for (test_intrinsic,
    fulcrum.expression). Values that are not counts, and contrasts with several degrees of freedom, have a linear test (fulcrum.intrinsic); exposure_norm, and n_draws as far as expression is
    concerned, belong to that test.
    """
    t0 = time.perf_counter()
    if align not in ("auto", "none"):
        raise ValueError(f"align must be 'auto' or 'none', got {align!r}")
    if exposure_norm not in ("auto", "median_ratio", "none"):
        raise ValueError(f"exposure_norm must be 'auto', 'median_ratio', or 'none', got {exposure_norm!r}")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    if not (isinstance(alpha, (int, float)) and np.isfinite(alpha) and 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be finite in (0, 1), got {alpha!r}")
    if n_draws is not None:
        if isinstance(n_draws, bool) or not (isinstance(n_draws, (int, np.integer)) and int(n_draws) >= 1):
            raise ValueError(f"n_draws must be None or an integer >= 1, got {n_draws!r}")
    Z_chk = np.asarray(Z)
    if Z_chk.ndim != 2:
        raise ValueError(f"Embedding Z must be 2D (N, K), got shape {Z_chk.shape}")
    if not np.all(np.isfinite(Z_chk)):
        raise ValueError("Embedding Z contains NaN or infinite values. Clean or impute before calling fulcrum.")

    # Safe finiteness check supporting sparse, dense, AND backed ('r') AnnData / h5py datasets!
    if test_intrinsic and X_expr is not None:
        if sp.issparse(X_expr):
            if not np.all(np.isfinite(X_expr.data)):
                raise ValueError("X_expr contains NaN or infinite values.")
        elif isinstance(X_expr, np.ndarray):
            if not np.all(np.isfinite(X_expr)):
                raise ValueError("X_expr contains NaN or infinite values.")

    donor_names, donor = np.unique(np.asarray(sample_ids, dtype=str), return_inverse=True)
    meta_str = sample_meta.copy()
    meta_str.index = meta_str.index.astype(str)
    missing = [d for d in donor_names if d not in meta_str.index]
    if missing:
        raise ValueError(f"Sample IDs missing from sample_meta: {missing[:5]}")
    # Samples, blocks and strata are put in an order that hangs on the cells alone, and the cells in a frame of their own: no result changes, not even in its last digit, if they are called something else
    order, cells, Z, turn, middle = _by_content(Z_chk, donor, len(donor_names))
    donor_names, donor = donor_names[order], np.argsort(order)[donor]
    meta_aligned = meta_str.loc[donor_names].copy()
    for col in meta_aligned.columns:
        if isinstance(meta_aligned[col].dtype, pd.CategoricalDtype):
            meta_aligned[col] = meta_aligned[col].cat.remove_unused_categories()

    # Resolve optional sample_blocks aligned to donor_names (D,)
    blocks_aligned: np.ndarray | None = None
    if sample_blocks is not None:
        if isinstance(sample_blocks, pd.Series):
            sb_s = sample_blocks.copy()
            sb_s.index = sb_s.index.astype(str)
            blocks_aligned = sb_s.loc[donor_names].to_numpy()
        else:
            sb_arr = np.asarray(sample_blocks)
            if len(sb_arr) == len(meta_str):
                sb_s = pd.Series(sb_arr, index=meta_str.index)
                blocks_aligned = sb_s.loc[donor_names].to_numpy()
            elif len(sb_arr) == len(donor_names):
                blocks_aligned = sb_arr[order]                       # they came in the order of the sorted names
            else:
                raise ValueError(f"sample_blocks length ({len(sb_arr)}) must match sample_meta ({len(meta_str)}) or unique samples ({len(donor_names)}).")
        if pd.isna(blocks_aligned).any():
            raise ValueError("sample_blocks contains missing/NaN values.")
        blocks_aligned = pd.factorize(blocks_aligned)[0]

    X, col_names, target_cols, batch_strata, target_is_cat, contrast_label = build_design_matrix(
        meta_aligned, design, contrast
    )
    batch_strata = None if batch_strata is None else pd.factorize(batch_strata)[0].astype(np.int32)

    # Handle empty (N, 0) latent embeddings cleanly without inventing structure
    if Z_chk.shape[1] == 0:
        warnings.warn(
            f"Embedding Z has 0 latent dimensions (shape {Z_chk.shape}); returning a single-leaf "
            f"no-structure FulcrumResult with zero differential abundance or state-shift calls.",
            UserWarning,
            stacklevel=2,
        )
        nothing = _build_empty_latent_result(
            N=int(Z_chk.shape[0]),
            donor_labels=np.array([f"{i:09d}" for i in range(len(order))])[donor],
            X=X,
            target_cols=target_cols,
            batch_strata=batch_strata,
            target_is_cat=target_is_cat,
            blocks_aligned=blocks_aligned,
            contrast_label=contrast_label,
            alpha=float(alpha),
            test_intrinsic=test_intrinsic,
            X_expr=X_expr,
            gene_names=gene_names,
            t0=t0,
        )
        nothing.manifold = _by_name(nothing.manifold, donor_names)
        return nothing

    tset = set(target_cols)
    nuis_cols = [j for j in range(X.shape[1]) if j not in tset]
    X0 = X[:, nuis_cols]

    Xt, D, threads = X[:, target_cols].astype(np.float64), len(donor_names), _cpu_worker_budget()

    torch_dev = _resolve_torch_device(device)

    # 1. Single-pass backed CompactCSR validation & ingest + equal-depth matching (zero temp files, zero 9.6 GB pre-load!)
    _backed_in = X_expr is not None and not sp.issparse(X_expr) and not isinstance(X_expr, (np.ndarray, CompactCSR))
    if _backed_in:
        _packed_x, _is_nc, _nc_reason = CompactCSR.ingest_backed(X_expr)
        if not _is_nc and _packed_x is not None:
            X_expr = _packed_x
    elif isinstance(X_expr, CompactCSR):
        _is_nc, _nc_reason = False, ""
    else:
        _is_nc, _nc_reason = _detect_non_count_matrix(X_expr)
    if _is_nc and not test_intrinsic:
        warnings.warn(f"Abundance is compared without bringing the donors to the same sequencing depth, because the {_nc_reason}.", UserWarning, stacklevel=2)
    if X_expr is not None and not _is_nc and test_intrinsic and len(target_cols) >= 2:
        warnings.warn(
            "Equal-depth thinning applies to all q >= 1 count contrasts; "
            "the hierarchical count expression test applies to 1-DOF contrasts, so multi-DOF omnibus contrasts use the linear expression fallback.",
            UserWarning,
            stacklevel=2,
        )
    fewer, test, looks, everyone = None, None, 1, slice(None)
    if X_expr is not None and not _is_nc:
        X_expr = in_rows(X_expr)
        _ctok = _COMPACT_LOOKS.set(True)
        try:
            fewer = both_sides_alike(Z, X_expr, donor, Look.at(Z, donor, D, cells).plant(threads=threads)[0].leaf, Xt, within_blocks(Xt, X0, blocks_aligned), seed, threads)
        finally:
            _COMPACT_LOOKS.reset(_ctok)
        looks = 1 if fewer is None else LOOKS
        if test_intrinsic and len(target_cols) == 1:
            test = StateTest(X_expr, donor, X, target_cols[0], strata=batch_strata, sample_blocks=blocks_aligned, alpha=float(alpha), seed=seed, looks=min(looks, STATES))

    # 2. Trees of populations (zero simultaneous thinned CSR matrices: pre-align with counted=False, then stream ONE CompactCSR look at a time, running non-zero looks FIRST so look 0 is the ONLY retained States!)
    def _call_fewer(fn, lk: int, counted: bool):
        try:
            return fn(lk, counted)
        except TypeError:
            return fn(lk)

    seen, here, stands = [], [], []
    for look in range(looks):
        places, stay, stand, order = Z, everyone, everyone, cells
        if fewer is not None:
            places, _, stay, stand = _call_fewer(fewer, look, False)
            if len(places) < len(donor):
                order = (np.cumsum(stay) - 1)[cells[stay[cells]]]
        seen.append(Look.at(places, donor[stay], D, order))
        here.append(stay)
        stands.append(stand)
    if fewer is not None and hasattr(fewer, "drop_embed_state"):
        fewer.drop_embed_state()
        gc.collect()
    if align == "auto":
        bring_together(seen, here, len(donor), batch_strata, blocks_aligned, seed, threads, torch_dev=torch_dev)
    for one in seen:
        one.tree = one.plant(threads=threads)[0]
    n_st = min(looks, max(STATES, 1))
    looked_by_idx = {}
    linear = None
    in_first = None
    # Process looks in reverse order (n_st-1 .. 0) so non-zero looks drop their thinned CompactCSR immediately,
    # and base X_expr / fewer are freed right after extracting look 0 — at most ONE thinned CompactCSR ever in RAM!
    for look in range(n_st - 1, -1, -1):
        one, stay, stand = seen[look], here[look], stands[look]
        tree, origin, weights = one.tree, one.origin, np.zeros(len(donor))
        weights[stay] = one.weights
        part = QuantizedManifold.of(replace(tree, leaf=tree.leaf[stand]), origin, donor, donor_names, one.n, one.depth, weights)
        if look == 0:
            qm = part
        need_counts = (test is not None) or (look == 0 and test is None and test_intrinsic and X_expr is not None and not _is_nc and fewer is not None)
        counts = None
        if need_counts:
            if fewer is None:
                counts = X_expr
            else:
                _ctok = _COMPACT_LOOKS.set(True)
                try:
                    _, counts, _, _ = _call_fewer(fewer, look, True)
                finally:
                    _COMPACT_LOOKS.reset(_ctok)
        if look == 0 and test is None and test_intrinsic:
            linear = QuantizedManifold.of(tree, origin, donor[stay], donor_names, one.n, one.depth, one.weights), None if (X_expr is None or fewer is None or counts is None) else counts[stay]
        if look == 0 and fewer is not None and test is not None and not isinstance(counts, ThinnedView):
            fewer = None
            X_expr = None
            gc.collect()
        if test is not None:
            what_found = test.look(counts, part.cell_leaf_hard, part, look, stays=stay)
            looked_by_idx[look] = (part.cell_leaf_hard, {"state_p": what_found.p, "doubt": what_found.doubt, "expected": what_found.expected})
            if look == 0:
                in_first = what_found
            else:
                what_found = None
        counts = None
        if look > 0:
            gc.collect()
    looked = [looked_by_idx[k] for k in range(n_st) if k in looked_by_idx]
    M_leaves, found = len(qm.leaf_masses), {what: together(looked[::-1], what) for what in (looked[0][1] if looked else ())}
    # Compute StateChanges BEFORE building the 32-tree Forest so in_first's CompactCSR (~2 GiB at 1.26M)
    # is completely freed before Forest allocates any tree arrays (cuts peak RAM ~2.5 GiB with bit-exact parity!)
    states: StateChanges | None = None
    if test is not None:
        in_first.p, in_first.doubt, in_first.expected = (found[what][1] for what in ("state_p", "doubt", "expected"))
        states = test.result(in_first, qm, found["state_p"][0])
        in_first = None
        fewer = None
        X_expr = None
        gc.collect()
    trees, first, stand = Forest(seen, here, cells, TREES, seed, threads), seen[0], stands[0]

    # 3. One test of abundance over all trees (with universal contrast-leverage identifiability guard matching expression.py!)
    pinfo = exact_permutation_space_info(Xt if len(target_cols) > 1 else Xt[:, 0], batch_strata, bool(target_is_cat), sample_blocks=blocks_aligned)
    p_min_att = float(pinfo.get("p_min_attainable", 0.0))
    _xt_chk, _x0_chk = Xt.astype(np.float64), X0.astype(np.float64)
    if blocks_aligned is not None:
        _u_b = np.unique(blocks_aligned)
        _m_b = (blocks_aligned[:, None] == _u_b).astype(np.float64)
        if all(np.ptp(Xt[_m_b[:, j] > 0], axis=0).max() == 0 for j in range(len(_u_b))):
            _xt_chk = (_m_b.T @ _xt_chk) / np.maximum(_m_b.sum(axis=0)[:, None], 1.0)
            _x0_chk = (_m_b.T @ _x0_chk) / np.maximum(_m_b.sum(axis=0)[:, None], 1.0)
        else:
            _x0_chk = np.column_stack([_x0_chk, _m_b])
    _U0_c, _s0_c, _ = np.linalg.svd(_x0_chk, full_matrices=False)
    _Q0_c = _U0_c[:, _s0_c > 1e-10 * (_s0_c[0] if len(_s0_c) else 1.0)]
    _Xt_orth = _xt_chk - _Q0_c @ (_Q0_c.T @ _xt_chk)
    _Ux_c, _sx_c, _ = np.linalg.svd(_Xt_orth, full_matrices=False)
    _Bx_c = _Ux_c[:, _sx_c > 1e-10 * (_sx_c[0] if len(_sx_c) else 1.0)]
    _h0_c = np.square(_Q0_c).sum(axis=1)
    _hx_c = np.square(_Bx_c).sum(axis=1) if _Bx_c.size else np.zeros(len(_xt_chk))
    _active_lev = (_hx_c > 1e-10) & ((1.0 - _h0_c) > 1e-10)
    _min_res_lev = (
        float(np.min(((1.0 - _h0_c - _hx_c) / np.maximum(1.0 - _h0_c, 1e-30))[_active_lev]))
        if np.any(_active_lev) else 0.0
    )
    _eff_df = int(len(_xt_chk) - _Q0_c.shape[1] - _Bx_c.shape[1])
    # Universal conditional FWL residual-leverage identifiability: abstain whenever any contrast-active donor/block retains < 5% residual leverage after projecting out X0 ((1 - H_total) / (1 - h0) < 0.05, equivalently h_x / (1 - h0) > 0.95) or residual df < 2.
    _unidentifiable = (_min_res_lev < 0.05) or (_eff_df < 2)

    if _unidentifiable:
        warnings.warn(
            f"Design has an unidentifiable high-leverage donor or singleton arm (min residual leverage={_min_res_lev:.3f} < 0.05 or residual df={_eff_df} < 2; "
            f"p_min_attainable = {p_min_att:.3g}): abstaining from differential abundance calling.",
            UserWarning,
            stacklevel=2,
        )
        from .abundance import Changes
        da = Changes(np.ones(len(donor)), np.zeros(len(donor)), [None] * len(trees.trees), [None] * len(trees.trees), lambda level: np.ones(np.shape(level)), draws=0)
        da_lfc = np.zeros(len(donor), dtype=np.float64)
        da_score = np.zeros(len(donor), dtype=np.float64)
        da_fdr = np.ones(len(donor), dtype=np.float64)
        da_sig = np.zeros(len(donor), dtype=bool)
        da_neglog10_p = np.zeros(len(donor), dtype=np.float64)
    else:
        if p_min_att > float(alpha):
            warnings.warn(
                f"The labels can be dealt out in only {int(pinfo['b_orbit'])} ways that differ (p_min_attainable = {p_min_att:.3g}): no relabelling could bear out a call at alpha={float(alpha):.4g}. "
                "Abundance is calibrated by random signs and sizes for what the design leaves of the donors, which takes this to be as likely up as down.",
                UserWarning,
                stacklevel=2,
            )
        da = changes(trees.trees, [t.leaf[stands[l]] for t, l in zip(trees.trees, trees.of)], np.stack([seen[l].n for l in trees.of]), X0, Xt, batch_strata, blocks_aligned, float(alpha), seed, n_draws, cells,
                     threads, torch_dev=torch_dev, look_of=trees.of)
        of_cells, told = np.zeros((len(donor), 3)), [k for k, v in enumerate(da.leaf_values) if v is not None]
        if told:
            so_flight = 1 if torch_dev is not None else min(threads, 4)
            with worker_pool(so_flight) as pool:
                if so_flight == 1:
                    for k in told:
                        of_cells += trees.spread_out(k, da.leaf_values[k], torch_dev=torch_dev)[stands[trees.of[k]]]
                else:
                    for part in bounded_map(pool, so_flight, lambda k: trees.spread_out(k, da.leaf_values[k])[stands[trees.of[k]]], told):
                        of_cells += part
        of_cells /= [TREES, TREES, max(len(told), 1)]
        da_lfc, da_score, da_fdr = of_cells[:, 0], np.maximum(of_cells[:, 1], 0.0), da.p
        da_sig = da_fdr <= float(alpha)
        da_neglog10_p = -np.log10(np.minimum(da.p_value(of_cells[:, 2]), 1 / (1 + np.exp(-np.minimum(of_cells[:, 2], 700.0)))))
    if da.other is not None:
        if da.reference < 0.5:
            warnings.warn(
                f"Compositional reference gauge is ambiguous from proportions alone: only {da.reference:.1%} (< 50%, the weighted-median breakdown point) of the reference weight supports the chosen "
                f"zero. Against the other mode all log2 fold-changes shift by {-da.other:+.3f} (stored on result.alt_reference_lfc_shift).",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"Compositional reference gauge is ambiguous from proportions alone: cell-mass majority and spectral-component majority disagree by {-da.other:+.3f} log2 fold-change "
                f"(stored on result.alt_reference_lfc_shift). Supply spike-ins or absolute counts if the majority of cells may be unchanged.",
                UserWarning,
                stacklevel=2,
            )

    # 4. Expression
    intr_res: IntrinsicShiftResult | None = None
    intrinsic_skipped_nc = False
    intrinsic_skipped_reason: str | None = None
    if test_intrinsic and X_expr is not None:
        if _is_nc and not allow_non_count:
            warnings.warn(
                f"Intrinsic state-shift testing skipped because {_nc_reason}. "
                "Pass raw integer UMI counts (or layer='counts'), or set allow_non_count=True to run anyway.",
                UserWarning,
                stacklevel=2,
            )
            intrinsic_skipped_nc = True
            intrinsic_skipped_reason = _nc_reason
    if test is None and test_intrinsic and X_expr is not None and not intrinsic_skipped_nc:
        intr_res = test_intrinsic_state_shift(
            first.table(), X_expr if linear[1] is None else linear[1], linear[0], X, target_cols, batch_strata, target_is_cat,
            alpha=alpha, n_draws=n_draws, seed=seed, device=device, sample_blocks=blocks_aligned, exposure_norm=exposure_norm, expression_source=expression_source,
        )
        intr_res = replace(intr_res, **{what: getattr(intr_res, what)[stand] for what in ("cell_score", "cell_fdr", "cell_sig", "cell_shift_mag")})

    # 5. The populations that are reported: those of the first tree, with the averages of their cells
    at = qm.cell_leaf_hard
    mean = lambda v: np.bincount(at, v, M_leaves) / np.maximum(np.bincount(at, minlength=M_leaves), 1)
    estimate = da.estimates[0] if da.estimates[0] is not None else np.zeros((M_leaves, 2))
    leaf_p = np.where(np.bincount(at, minlength=M_leaves) > 0, da.p_value(mean(da.odds)), 1.0)
    leaf_df = pd.DataFrame({
        "leaf_id": np.arange(M_leaves, dtype=int),
        "mass": qm.leaf_masses,
        "heat_trace_weight": first.tree.reference,
        "lfc_log2": mean(da_lfc),
        "lfc_raw_log2": estimate[:, 0],
        "se_log2": estimate[:, 1],
        "pval": leaf_p,
        "fdr": leaf_p,
        "sig": leaf_p <= float(alpha),
    })
    if intr_res is not None:
        leaf_df["state_f_stat"] = intr_res.leaf_f_stat
        leaf_df["state_pval"] = intr_res.leaf_pval
        leaf_df["state_fdr"] = intr_res.leaf_fdr
        leaf_df["state_sig"] = intr_res.leaf_sig
        leaf_df["state_mag"] = intr_res.leaf_shift_mag
    state_score = state_fdr = state_sig = state_mag = state_doubt = state_community = None
    if states is not None:
        at = qm.cell_leaf_hard
        leaf_df["state_pval"], leaf_df["state_fdr"], leaf_df["state_sig"] = states.p, states.p, states.p <= alpha                  # family-wise, as for abundance
        leaf_df["state_doubt"], leaf_df["state_mag"], leaf_df["state_community"] = states.doubt, states.size, states.community
        state_fdr, state_doubt, state_mag = found["state_p"][0], found["doubt"][0], found["expected"][0] * test.per_unit
        state_sig = state_fdr <= alpha
        state_community = np.where(state_sig, states.community[at], -1)
        state_score = project_leaf_values_streaming(first.table(), qm, -np.log10(np.maximum(states.doubt, 1e-300)), device=device)[stand]
    elif intr_res is not None:
        state_score, state_fdr, state_sig, state_mag = intr_res.cell_score, intr_res.cell_fdr, intr_res.cell_sig, intr_res.cell_shift_mag

    return FulcrumResult(
        da_lfc=da_lfc,
        da_fdr=da_fdr,
        da_score=da_score,
        da_sig=da_sig,
        birth_index=first.birth[stand],
        normal_disp=first.moved[stand] * float(np.linalg.norm(turn[:, 0])),
        did_align=align == "auto" and M_leaves > 1 and len(np.unique(np.arange(D) if blocks_aligned is None else blocks_aligned)) > 1,
        contrast_name=contrast_label,
        calibration_regime="multires_wild_cluster_bootstrap",
        n_leaves=M_leaves,
        q_star=float(da_fdr.min(initial=1.0)),
        pi0_hat=float(np.mean(leaf_p > alpha)),
        c_hat_log2=-da.zero,
        tau_comp=float(first.tree.heat[2]),
        elapsed_s=time.perf_counter() - t0,
        leaf_table=leaf_df,
        manifold=_by_name(_in_the_table(qm, turn, middle), donor_names),
        state_score=state_score,
        state_fdr=state_fdr,
        state_sig=state_sig,
        state_mag=state_mag,
        state_doubt=state_doubt,
        state_community=state_community,
        states=states,
        intrinsic=intr_res,
        gene_names=np.asarray(gene_names, dtype=str) if gene_names is not None else None,
        p_min_attainable=p_min_att,
        design_underpowered_for_alpha=bool((p_min_att > float(alpha)) or _unidentifiable),
        n_draws_used=da.draws,
        mc_se_q=float(np.sqrt(alpha * (1 - alpha) / da.draws)) if da.draws else 0.0,
        mc_se_lfdr=float(np.sqrt(alpha * (1 - alpha) / da.draws)) if da.draws else 0.0,
        reference_weight_share=da.reference,
        alt_reference_lfc_shift=None if da.other is None else -da.other,
        da_neglog10_p=da_neglog10_p,
        intrinsic_skipped_non_count=intrinsic_skipped_nc,
        intrinsic_skipped_reason=intrinsic_skipped_reason,
    )


def fit(
    adata,
    design: str = "~ condition",
    sample_key: str = "donor",
    contrast: str | np.ndarray | list[float] | None = None,
    use_rep: str | None = None,
    layer: str | None = None,
    test_intrinsic: bool = False,
    align: str = "auto",
    alpha: float = 0.05,
    n_draws: int | None = None,
    seed: int = 0,
    device: str = "auto",
    block_key: str | None = None,
    exposure_norm: str = "auto",
    allow_non_count: bool = False,
    copy: bool = False,
) -> FulcrumResult:
    """
    Drop-in AnnData API for zero-tuning continuous manifold DA and transcriptional state-shift testing.
    Supports nested/repeated-measures cohorts via block_key (e.g. block_key='patient_id' when sample_key='biopsy_id'),
    multi-DoF omnibus tests, linear contrast expressions, and backed ('r') AnnData objects.
    layer: where the counts are. Name it for the test of abundance, too: if donors on one side of the contrast were sequenced more deeply or have more cells, both sides are then compared at
    the same depth and with the same numbers of cells.
    """
    if copy:
        adata = adata.copy()

    if use_rep is None:
        for cand in ("X_pca", "X_scVI", "X_scvi", "X_harmony", "X_emb"):
            if cand in adata.obsm:
                use_rep = cand
                break
        if use_rep is None:
            raise KeyError(
                "No embedding found in adata.obsm (checked X_pca, X_scVI, X_harmony, X_emb). "
                "Specify use_rep explicitly."
            )
    if use_rep not in adata.obsm:
        raise KeyError(f"use_rep={use_rep!r} not found in adata.obsm ({list(adata.obsm.keys())})")
    if sample_key not in adata.obs:
        raise KeyError(f"sample_key={sample_key!r} not found in adata.obs")
    if block_key is not None and block_key not in adata.obs:
        raise KeyError(f"block_key={block_key!r} not found in adata.obs")

    Z = np.asarray(adata.obsm[use_rep], dtype=np.float32)
    sample_ids = adata.obs[sample_key].astype(str).to_numpy()

    # Validate sample-level invariance of all covariates referenced in design and block_key
    import re
    tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", design))
    tokens.update(m[1] for m in re.findall(r"""Q\(\s*(['"])([^'"]+)\1\s*\)""", design))
    if block_key is not None:
        tokens.add(block_key)
    design_obs_cols = [c for c in adata.obs.columns if c in tokens and c != sample_key]
    grouped = adata.obs.groupby(sample_key, observed=True)
    for col in design_obs_cols:
        nunq = grouped[col].nunique(dropna=False)
        if int(nunq.max()) > 1:
            bad = nunq[nunq > 1].index.tolist()[:3]
            raise ValueError(
                f"Covariate {col!r} is not constant within sample_key={sample_key!r} (varying in {bad}). "
                f"All covariates in design and block_key must be constant within each biological sample."
            )
    sample_meta = grouped.first()
    sample_blocks = sample_meta[block_key] if block_key is not None else None
    if exposure_norm not in ("auto", "median_ratio", "none"):
        raise ValueError(f"exposure_norm must be 'auto', 'median_ratio', or 'none', got {exposure_norm!r}")

    X_expr = None
    gnames = None
    expr_source = "X"
    eff_exposure_norm = exposure_norm
    if test_intrinsic or layer is not None:                          # counts also serve to compare abundance at the same sequencing depth
        if layer is not None:
            if layer not in adata.layers:
                raise KeyError(f"layer={layer!r} not found in adata.layers ({list(adata.layers.keys())})")
            X_expr = adata.layers[layer]
            gnames = adata.var_names.to_numpy(dtype=str)
            expr_source = f"layers[{layer}]"
        else:
            X_expr = adata.X
            gnames = adata.var_names.to_numpy(dtype=str)
            expr_source = "X"
            if exposure_norm == "auto" and "log1p" in adata.uns:
                eff_exposure_norm = "none"
                if not allow_non_count:
                    warnings.warn(
                        "adata.uns['log1p'] is present with adata.X in use (layer=None): skipping "
                        "intrinsic state-shift testing on log-transformed input. Pass layer='counts' "
                        "with raw integer counts, exposure_norm='median_ratio' if adata.uns['log1p'] is stale "
                        "on integer counts, or allow_non_count=True to run anyway.",
                        UserWarning,
                        stacklevel=2,
                    )
                    X_expr = None
                else:
                    warnings.warn(
                        "adata.uns['log1p'] is present with adata.X in use (layer=None): skipping "
                        "fixed-point exposure normalization (allow_non_count=True).",
                        UserWarning,
                        stacklevel=2,
                    )

    res = fit_arrays(
        Z=Z,
        sample_ids=sample_ids,
        sample_meta=sample_meta,
        design=design,
        contrast=contrast,
        X_expr=X_expr,
        gene_names=gnames,
        test_intrinsic=test_intrinsic,
        align=align,
        alpha=alpha,
        n_draws=n_draws,
        seed=seed,
        device=device,
        sample_blocks=sample_blocks,
        exposure_norm=eff_exposure_norm,
        expression_source=expr_source,
        allow_non_count=allow_non_count,
    )

    # Write results cleanly into adata.obs and adata.uns when not backed read-only
    if not getattr(adata, "isbacked", False):
        adata.obs["fulcrum_da_lfc"] = res.da_lfc
        adata.obs["fulcrum_da_fdr"] = res.da_fdr
        adata.obs["fulcrum_da_score"] = res.da_score
        if res.da_neglog10_p is not None:
            adata.obs["fulcrum_da_neglog10_p"] = res.da_neglog10_p
        adata.obs["fulcrum_da_sig"] = res.da_sig
        adata.obs["fulcrum_birth_index"] = res.birth_index
        adata.obs["fulcrum_normal_disp"] = res.normal_disp
        if res.state_score is not None:
            adata.obs["fulcrum_state_score"] = res.state_score
            adata.obs["fulcrum_state_fdr"] = res.state_fdr
            adata.obs["fulcrum_state_sig"] = res.state_sig
            adata.obs["fulcrum_state_mag"] = res.state_mag
        if res.states is not None:
            adata.obs["fulcrum_state_doubt"] = res.state_doubt
            adata.obs["fulcrum_state_community"] = res.state_community
            adata.obs["fulcrum_leaf"] = res.manifold.cell_leaf_hard
        adata.uns["fulcrum"] = {
            "contrast_name": res.contrast_name,
            "calibration_regime": res.calibration_regime,
            "did_align": res.did_align,
            "n_leaves": res.n_leaves,
            "q_star": res.q_star,
            "pi0_hat": res.pi0_hat,
            "c_hat_log2": res.c_hat_log2,
            "tau_comp": res.tau_comp,
            "elapsed_s": res.elapsed_s,
            "p_min_attainable": res.p_min_attainable,
            "design_underpowered_for_alpha": res.design_underpowered_for_alpha,
            "n_draws_used": res.n_draws_used,
            "mc_se_q": res.mc_se_q,
            "mc_se_lfdr": res.mc_se_lfdr,
            "n_draws_capped": res.n_draws_capped,
            "reference_weight_share": res.reference_weight_share,
            "intrinsic_skipped_non_count": res.intrinsic_skipped_non_count,
            "intrinsic_skipped_reason": res.intrinsic_skipped_reason,
            "alt_reference_lfc_shift": res.alt_reference_lfc_shift,
            "leaf_table": res.leaf_table,
        }
        if res.states is not None:
            adata.uns["fulcrum"]["state_n_draws_used"] = res.states.sets
            adata.uns["fulcrum"]["state_communities"] = res.states.communities
            adata.uns["fulcrum"]["state_community_holds"] = res.states.holds
            adata.uns["fulcrum"]["state_genes"] = res.gene_table(top_n=len(gnames))
            adata.uns["fulcrum"]["expression_source"] = expr_source
        if res.intrinsic is not None:
            adata.uns["fulcrum"]["state_n_draws_used"] = res.intrinsic.n_draws_used
            adata.uns["fulcrum"]["state_mc_se"] = res.intrinsic.mc_se
            adata.uns["fulcrum"]["state_n_draws_capped"] = res.intrinsic.n_draws_capped
            adata.uns["fulcrum"]["expression_source"] = res.intrinsic.expression_source
            adata.uns["fulcrum"]["exposure_norm_applied"] = res.intrinsic.exposure_norm_applied
    if test_intrinsic and adata.X is not None and layer is None and exposure_norm == "auto" and "log1p" in adata.uns and not allow_non_count:
        res.intrinsic_skipped_non_count = True
        res.intrinsic_skipped_reason = "adata.uns['log1p'] is present with layer=None"
        if not getattr(adata, "isbacked", False) and "fulcrum" in adata.uns:
            adata.uns["fulcrum"]["intrinsic_skipped_non_count"] = True
            adata.uns["fulcrum"]["intrinsic_skipped_reason"] = res.intrinsic_skipped_reason
    return res
