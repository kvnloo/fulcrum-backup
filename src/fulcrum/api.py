"""Public AnnData and NumPy API for Fulcrum."""
from __future__ import annotations
from dataclasses import dataclass, replace
import time
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .quantize import _cpu_worker_budget, TreeNode, QuantizedManifold, build_quantized_manifold, effective_depth, project_leaf_values_streaming, reproject_onto_manifold
from .gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets, _cauchy_mode_batch
from .glmm import build_design_matrix
from .wfr import normal_bundle_macro_wfr_pullback
from .calibration import exact_permutation_space_info
from ._packed import CompactCSR
from .depth import _COMPACT_LOOKS, both_sides_alike, mixed, within_blocks
from .expression import StateChanges, StateTest, in_rows
from .intrinsic import IntrinsicShiftResult, test_intrinsic_state_shift
from .looks import together
from .multires import multiresolution_inference

LOOKS = 4                        # at a study from which molecules or cells have to be left out at random: the more, the less a result hangs on chance (by the square root), and the longer it takes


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
    lam_sure: float                 # SURE-selected spectral witness smoothing parameter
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
    n_draws_capped: bool = False    # True if sequential self-stopping reached max_draws ceiling
    reference_weight_share: float = 1.0  # Spectral heat-trace gauge weight supporting chosen reference
    alt_reference_lfc_shift: float | None = None  # Alternative reference shift (log2) if ref share < 0.5
    da_neglog10_p: np.ndarray | None = None  # (N,) -log10 tail abundance shift score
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
    mass_cut = 1.0 - 1.0 / max(n_eff_donor, 2.0)
    node0 = TreeNode(
        node_id=0,
        parent=-1,
        indices=None,
        mass=1.0,
        n_eff_node=n_eff_donor,
        centroid=np.zeros(0, dtype=np.float64),
        iso_var=0.0,
        k_eff=0.0,
        n_cells=N,
        left=-1,
        right=-1,
        leaf_id=0,
    )
    C_leaf = donor_counts.astype(np.float64)[:, None]
    qm = QuantizedManifold(
        nodes=[node0],
        leaf_node_ids=np.array([0], dtype=np.int32),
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
        q_cand=1,
        mass_cut=mass_cut,
        leaf_k_eff=np.zeros(1, dtype=np.float64),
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
        lam_sure=0.0,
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
    if X_expr is None or isinstance(X_expr, CompactCSR):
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


def _by_content(Z: np.ndarray, donor: np.ndarray, D: int) -> np.ndarray:
    """The samples in an order that hangs on their cells alone: on how many they are, then on a sum of hashes of their places (whole numbers modulo 2^64: the same in any order of the
    cells)."""
    total, axis = np.zeros(D, dtype=np.uint64), mixed(np.arange(1, Z.shape[1] + 1, dtype=np.uint64))
    for i in range(0, len(Z), 2 ** 16):
        bits = (np.asarray(Z[i:i + 2 ** 16], dtype=np.float32) + np.float32(0)).view(np.uint32).astype(np.uint64)              # 0 is 0, whatever its sign
        np.add.at(total, donor[i:i + 2 ** 16], mixed(mixed(bits) @ axis))
    return np.lexsort((total, np.bincount(donor, minlength=D)))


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
    # Samples, blocks and strata are put in an order that hangs on the cells alone: no result changes, not even in its last digit, if they are called something else
    order = _by_content(Z_chk, donor, len(donor_names))
    donor_names, donor_labels = donor_names[order], np.array([f"{i:09d}" for i in range(len(order))])[np.argsort(order)[donor]]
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
            donor_labels=donor_labels,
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

    # 1. Deterministic label-blind quantization T_0; equal-depth & equal-cell-count matching for all q >= 1 count contrasts
    qm0 = build_quantized_manifold(Z, donor_labels, device=device)
    qm = qm0
    if X_expr is not None and not sp.issparse(X_expr) and not isinstance(X_expr, (np.ndarray, CompactCSR)):
        _packed_x, _is_nc, _nc_reason = CompactCSR.ingest_backed(X_expr)
        if not _is_nc and _packed_x is not None:
            X_expr = _packed_x
    else:
        _is_nc, _nc_reason = _detect_non_count_matrix(X_expr)
    counted_depth = X_expr is not None and not _is_nc
    counted_state = counted_depth and len(target_cols) == 1
    if _is_nc and not test_intrinsic:
        warnings.warn(f"Abundance is compared without bringing the donors to the same sequencing depth, because the {_nc_reason}.", UserWarning, stacklevel=2)
    elif counted_depth and test_intrinsic and len(target_cols) >= 2:
        warnings.warn(
            "Equal-depth thinning applies to all q >= 1 count contrasts; "
            "the hierarchical count expression test applies to 1-DOF contrasts, so multi-DOF omnibus contrasts use the linear expression fallback.",
            UserWarning,
            stacklevel=2,
        )
    fewer, test, looks = None, None, 1
    if counted_depth:
        X_expr = in_rows(X_expr)
        x_depth = X[:, target_cols[0]].astype(np.float64) if len(target_cols) == 1 else X[:, target_cols].astype(np.float64)
        _ctok = _COMPACT_LOOKS.set(True)
        try:
            fewer = both_sides_alike(np.asarray(Z), X_expr, qm0.donor_codes, qm0.cell_leaf_hard, x_depth, within_blocks(x_depth, X0, blocks_aligned), seed, _cpu_worker_budget())
        finally:
            _COMPACT_LOOKS.reset(_ctok)
        looks = 1 if fewer is None else LOOKS
        if counted_state and test_intrinsic:
            test = StateTest(X_expr, qm0.donor_codes, X, target_cols[0], strata=batch_strata, sample_blocks=blocks_aligned, alpha=float(alpha), seed=seed, looks=looks)
    _n_align_blocks = len(np.unique(blocks_aligned)) if blocks_aligned is not None else len(qm0.donor_names)
    # Build deterministic equal-depth pre-WFR and post-WFR fixed reference trees ONCE when multi-look thinning/subsampling runs
    qm_pre_wfr = qm0
    qm_post_wfr = qm0
    if fewer is not None:
        Z_eq_det = getattr(fewer, "expected_Z", None)
        stays_det = getattr(fewer, "expected_stays", None)
        if Z_eq_det is not None:
            if stays_det is not None and not bool(np.all(stays_det)):
                Z_ref_in = Z_eq_det[stays_det]
                labels_ref = donor_labels[stays_det]
            else:
                Z_ref_in = Z_eq_det
                labels_ref = donor_labels
            qm_pre_wfr = build_quantized_manifold(Z_ref_in, labels_ref, device=device)
        else:
            Z_ref_in = np.asarray(Z, dtype=np.float32)
            labels_ref = donor_labels
            qm_pre_wfr = qm0
        if align == "auto" and len(qm_pre_wfr.leaf_masses) >= 2 and _n_align_blocks >= 2:
            _, ev_ref, evec_ref, tc_ref = compute_heat_trace_weights(
                qm_pre_wfr.gram_leaves, qm_pre_wfr.leaf_masses, qm_pre_wfr.n_eff_donor,
                C_leaf=qm_pre_wfr.C_leaf, donor_counts=qm_pre_wfr.donor_counts,
            )
            Z_eq_aligned, _, _ = normal_bundle_macro_wfr_pullback(
                Z_ref_in, qm_pre_wfr, ev_ref, evec_ref, tc_ref,
                batch_strata=batch_strata, sample_blocks=blocks_aligned, device=device,
            )
            qm_post_wfr = build_quantized_manifold(Z_eq_aligned, labels_ref, device=device)
            del Z_eq_aligned
        else:
            qm_post_wfr = qm_pre_wfr
        del Z_eq_det, stays_det, Z_ref_in, labels_ref
    counts, looked = X_expr, []
    for look in reversed(range(looks)):                              # exchangeable equal-depth looks projected onto deterministic pre-/post-WFR reference trees
        labels, stay, stand = donor_labels, slice(None), slice(None)
        if fewer is not None:
            Z_k, counts, stay, stand = fewer(look)                   # for each cell that goes one that stays stands
            labels = donor_labels[stay]
            qm = reproject_onto_manifold(Z_k, qm_pre_wfr, qm0.donor_codes[stay], device=device)
        else:
            Z_k = Z
        v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(
            qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts
        )

        # 2. Smooth Stratum-Coupled Leave-One-Sample/Block-Out Macro-WFR Pullback
        Z_work = Z_k
        birth_idx = np.zeros(len(labels), dtype=np.float64)
        normal_disp = np.zeros(len(labels), dtype=np.float64)
        did_align = False
        if align == "auto" and len(qm.leaf_masses) >= 2 and _n_align_blocks >= 2:
            Z_work, birth_idx, normal_disp = normal_bundle_macro_wfr_pullback(
                Z_k, qm, eigvals_L, eigvecs_L, tau_comp, batch_strata=batch_strata, sample_blocks=blocks_aligned, device=device,
                qm_pass2=qm_post_wfr if fewer is not None else None,
            )
            did_align = True
            if fewer is not None:
                qm = reproject_onto_manifold(Z_work, qm_post_wfr, qm0.donor_codes[stay], device=device)
            else:
                qm = build_quantized_manifold(Z_work, labels, device=device)
            v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(
                qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts
            )

        # 3. Stage-1 Cauchy compositional donor offsets; unified multi-resolution DA inference (q >= 1); expression
        log_off = stage1_cauchy_donor_offsets(qm.C_leaf, qm.donor_counts, qm.leaf_masses, v_tilde, batch_strata=batch_strata)
        mr = multiresolution_inference(
            qm,
            X,
            list(target_cols),
            log_off,
            v_tilde,
            eigvals_L,
            eigvecs_L,
            tau_comp=tau_comp,
            strata=batch_strata,
            sample_blocks=blocks_aligned,
            target_is_categorical=bool(target_is_cat),
            n_draws=n_draws,
            alpha=float(alpha),
            seed=seed,
            device=device,
            looks=looks,
        )
        weights = np.zeros(len(donor_labels))
        weights[stay] = qm.cell_weights
        qm = replace(qm, cell_leaf_hard=qm.cell_leaf_hard[stand], donor_codes=qm.donor_codes[stand], cell_weights=weights)       # of all cells again
        if look == 0 and fewer is not None:
            fewer = None
            qm_pre_wfr = qm_post_wfr = None
            if counted_state:
                X_expr = None
        seen = None if test is None else test.look(counts, qm.cell_leaf_hard, qm, look, stay)
        looked.append((qm.cell_leaf_hard, {what: mr[what] for what in ("p", "obs_doubt", "effect", "size")} | ({} if seen is None else {"state_p": seen.p, "doubt": seen.doubt, "expected": seen.expected})))
        if look > 0:
            seen = counts = None

    M_leaves = len(qm.leaf_masses)
    found = {what: together(looked, what) for what in looked[-1][1]}
    mr |= {what: found[what][1] for what in ("p", "obs_doubt", "effect", "size")}

    # Exact compositional reference-gauge ambiguity check (on observed leaf effects)
    inv_ln2 = 1.0 / np.log(2.0)
    ref_w_share = 1.0
    alt_shift = None
    if len(target_cols) == 1 and M_leaves >= 2:
        se_chk = np.maximum(mr["se_raw"], 1e-8)
        b_chk = mr["beta_raw"]
        c_hat_val = float(_cauchy_mode_batch(b_chk[None, :], se_chk[None, :], v_tilde / max(float(np.sum(v_tilde)), 1e-300))[0])
        b_adj = b_chk + c_hat_val
        in_mode = np.abs(b_adj) <= 2.0 * se_chk
        ref_w_share = float(np.sum(v_tilde[in_mode]) / max(float(np.sum(v_tilde)), 1e-300))
        if ref_w_share < 0.5 and np.any(~in_mode):
            alt_w = np.where(~in_mode, v_tilde, 0.0)
            c_alt = float(_cauchy_mode_batch(b_chk[None, :], se_chk[None, :], alt_w / max(float(np.sum(alt_w)), 1e-300))[0])
            alt_shift = float((c_alt - c_hat_val) * inv_ln2)
            warnings.warn(
                f"Compositional reference gauge is ambiguous from proportions alone: only "
                f"{ref_w_share:.1%} (< 50%, the weighted-median breakdown point) "
                f"of spectral gauge weight supports the chosen reference mode. Under the competing "
                f"reference mode, all log2 fold-changes shift by "
                f"{alt_shift:+.3f} (stored on result.alt_reference_lfc_shift).",
                UserWarning,
                stacklevel=2,
            )

    p_min_att = float(mr["p_min_attainable"])
    design_underpowered = p_min_att > float(alpha)
    if design_underpowered:
        b_orb = int(mr.get("b_orbit", 0))
        warnings.warn(
            f"Discrete design has only {b_orb} distinct stratified permutation(s) "
            f"(p_min_attainable={p_min_att:.4g} > alpha={float(alpha):.4g}); "
            f"exact permutation testing cannot call significance at alpha={float(alpha):.4g}.",
            UserWarning,
            stacklevel=2,
        )

    leaf_p = np.asarray(mr["p"], dtype=np.float64)
    leaf_sig = leaf_p <= float(alpha)
    n_dr = int(mr["n_draws"])
    mc_se_est = float(np.sqrt(float(alpha) * (1.0 - float(alpha)) / max(n_dr, 1))) if n_dr > 0 else 0.0
    da_res = {
        "leaf_beta_eb": mr["effect"],
        "leaf_beta_raw": mr["beta_raw"],
        "leaf_se": mr["se_raw"],
        "leaf_pval": leaf_p,
        "leaf_fdr": leaf_p,
        "leaf_sig": leaf_sig,
        "calibration_regime": "multires_wild_cluster_bootstrap",
        "q_star": float(np.min(leaf_p)) if len(leaf_p) > 0 else 1.0,
        "pi0_hat": float(np.mean(~leaf_sig)) if len(leaf_sig) > 0 else 1.0,
        "c_hat": float(c_hat_val) if (len(target_cols) == 1 and M_leaves >= 2) else 0.0,
        "lam_sure": mr["lam_sure"],
        "n_draws_used": n_dr,
        "mc_se_q": mc_se_est,
        "mc_se_lfdr": mc_se_est,
        "n_draws_capped": bool(mr.get("n_draws_capped", False)),
        "p_min_attainable": p_min_att,
        "q_min_attainable": p_min_att,
        "design_underpowered_for_alpha": design_underpowered,
        "reference_weight_share": ref_w_share,
        "alt_reference_lfc_shift": alt_shift,
    }

    # 4. Single streaming projection of leaf DA quantities to single cells (zero duplicate projection!)
    leaf_lfc2 = (mr["effect"] * inv_ln2) if len(target_cols) == 1 else np.zeros(M_leaves, dtype=np.float64)
    leaf_score2 = mr["size"] * inv_ln2
    leaf_neglog10_p = -np.log10(np.maximum(np.minimum(leaf_p, mr["obs_doubt"]), 1e-300))
    proj_mat = np.column_stack([leaf_lfc2, leaf_score2, leaf_neglog10_p])
    cell_proj = project_leaf_values_streaming(Z_work, qm, proj_mat, device=device)[stand]
    da_lfc = cell_proj[:, 0]
    da_score = np.maximum(cell_proj[:, 1], 0.0)
    da_neglog10_p = np.maximum(cell_proj[:, 2], 0.0)
    da_fdr = np.clip(found["p"][0], 0.0, 1.0)
    da_sig = da_fdr <= float(alpha)

    # 5. Optional streamed sparse intrinsic transcriptional state-shift testing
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
    states: StateChanges | None = None
    if test is not None:
        seen.p, seen.doubt, seen.expected = (found[what][1] for what in ("state_p", "doubt", "expected"))
        states = test.result(seen, qm, found["state_p"][0])
    elif test_intrinsic and X_expr is not None and not intrinsic_skipped_nc:
        intr_res = test_intrinsic_state_shift(
            Z_work[stand], X_expr, qm, X, target_cols, batch_strata, target_is_cat,
            alpha=alpha, n_draws=n_draws, seed=seed, device=device, sample_blocks=blocks_aligned, exposure_norm=exposure_norm, expression_source=expression_source,
        )

    leaf_df = pd.DataFrame({
        "leaf_id": np.arange(len(qm.leaf_masses), dtype=int),
        "mass": qm.leaf_masses,
        "heat_trace_weight": v_tilde,
        "lfc_log2": leaf_lfc2,
        "lfc_raw_log2": (da_res["leaf_beta_raw"] * inv_ln2) if len(target_cols) == 1 else np.zeros(M_leaves, dtype=np.float64),
        "se_log2": da_res["leaf_se"] * inv_ln2,
        "pval": da_res["leaf_pval"],
        "fdr": da_res["leaf_fdr"],
        "sig": da_res["leaf_sig"],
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
        state_score = project_leaf_values_streaming(Z_work, qm, -np.log10(np.maximum(states.doubt, 1e-300)), device=device)[stand]
    elif intr_res is not None:
        state_score, state_fdr, state_sig, state_mag = intr_res.cell_score, intr_res.cell_fdr, intr_res.cell_sig, intr_res.cell_shift_mag

    return FulcrumResult(
        da_lfc=da_lfc,
        da_fdr=da_fdr,
        da_score=da_score,
        da_sig=da_sig,
        birth_index=birth_idx[stand],
        normal_disp=normal_disp[stand],
        did_align=did_align,
        contrast_name=contrast_label,
        calibration_regime=da_res["calibration_regime"],
        n_leaves=len(qm.leaf_masses),
        q_star=da_res["q_star"],
        pi0_hat=da_res["pi0_hat"],
        c_hat_log2=da_res["c_hat"] * inv_ln2,
        lam_sure=da_res["lam_sure"],
        tau_comp=tau_comp,
        elapsed_s=time.perf_counter() - t0,
        leaf_table=leaf_df,
        manifold=_by_name(qm, donor_names),
        state_score=state_score,
        state_fdr=state_fdr,
        state_sig=state_sig,
        state_mag=state_mag,
        state_doubt=state_doubt,
        state_community=state_community,
        states=states,
        intrinsic=intr_res,
        gene_names=np.asarray(gene_names, dtype=str) if gene_names is not None else None,
        p_min_attainable=float(da_res["p_min_attainable"]),
        design_underpowered_for_alpha=bool(da_res["design_underpowered_for_alpha"]),
        n_draws_used=int(da_res["n_draws_used"]),
        mc_se_q=float(da_res["mc_se_q"]),
        mc_se_lfdr=float(da_res["mc_se_lfdr"]),
        n_draws_capped=bool(da_res["n_draws_capped"]),
        reference_weight_share=float(da_res["reference_weight_share"]),
        alt_reference_lfc_shift=da_res["alt_reference_lfc_shift"],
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
            "lam_sure": res.lam_sure,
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
