"""Public AnnData and NumPy API for Fulcrum."""
from __future__ import annotations
from dataclasses import dataclass
import time
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .quantize import (
    TreeNode,
    QuantizedManifold,
    _donor_weights_and_neff,
    build_quantized_manifold,
    project_leaf_values_streaming,
)
from .gauge import compute_heat_trace_weights, stage1_cauchy_donor_offsets
from .glmm import build_design_matrix, fit_null_only_batch
from .wfr import normal_bundle_macro_wfr_pullback
from .calibration import exact_permutation_space_info, run_exchangeable_da_inference
from .intrinsic import IntrinsicShiftResult, test_intrinsic_state_shift


@dataclass
class FulcrumResult:
    """Result container returned by fulcrum.fit() and fulcrum.fit_arrays()."""
    da_lfc: np.ndarray              # (N,) closure-invariant, EB-regularized log2 fold change (0 for multi-DoF omnibus)
    da_fdr: np.ndarray              # (N,) posterior-expected cell-level Grenander local FDR (gated by leaf BH)
    da_score: np.ndarray            # (N,) continuous EB-shrunk posterior abundance shift score (||P @ beta_eb||_2 / ln 2)
    da_sig: np.ndarray              # (N,) bool significant DA calls (da_fdr <= alpha)
    birth_index: np.ndarray         # (N,) de novo state birth index in [0, 1]
    normal_disp: np.ndarray         # (N,) normal-bundle displacement magnitude
    did_align: bool                 # True if Macro-WFR pullback was applied (align='auto')
    contrast_name: str              # Tested contrast column, omnibus term, or linear contrast
    calibration_regime: str         # exact_stratified_permutation, latent_wild_mammen_pln_bootstrap, or empty_latent
    n_leaves: int                   # Number of data-driven manifold leaves M
    q_star: float                   # Significance level alpha
    pi0_hat: float                  # Stage-2 unconstrained EB null proportion
    c_hat_log2: float               # Stage-2 compositional gauge shift (log2 scale)
    lam_sure: float                 # SURE-selected spectral witness smoothing parameter
    tau_comp: float                 # Closed-form spectral heat-trace relaxation scale
    elapsed_s: float                # Wall-clock runtime in seconds
    leaf_table: pd.DataFrame        # Per-leaf summary table (M rows)
    manifold: QuantizedManifold     # Fitted quantized manifold
    state_score: np.ndarray | None = None
    state_fdr: np.ndarray | None = None
    state_sig: np.ndarray | None = None
    state_mag: np.ndarray | None = None
    intrinsic: IntrinsicShiftResult | None = None
    gene_names: np.ndarray | None = None
    p_min_attainable: float = 0.0   # Exact minimum attainable permutation p-value (1 / b_orbit for discrete designs)
    design_underpowered_for_alpha: bool = False  # True when p_min_attainable > alpha
    n_draws_used: int = 0           # Exact number of null draws evaluated
    mc_se_q: float = 0.0            # Achieved worst-case Monte Carlo SE on DA BH q-values (0.0 on exact enum)
    mc_se_lfdr: float = 0.0         # Achieved worst-case Monte Carlo SE on DA Grenander lfdr (0.0 on exact enum)
    n_draws_capped: bool = False    # True if sequential self-stopping reached max_draws ceiling
    reference_weight_share: float = 1.0  # Spectral heat-trace gauge weight supporting chosen reference
    alt_reference_lfc_shift: float | None = None  # Alternative reference shift (log2) if ref share < 0.5
    da_neglog10_p: np.ndarray | None = None  # (N,) -log10 tail abundance shift score
    intrinsic_skipped_non_count: bool = False
    intrinsic_skipped_reason: str | None = None

    def gene_table(self, top_n: int = 30) -> pd.DataFrame:
        """Return top genes driving intrinsic transcriptional state shifts."""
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
    w_per_donor, n_eff_donor = _donor_weights_and_neff(donor_counts)
    w = w_per_donor[donor_codes]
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
    """Exact zero-heuristic non-count check over ALL nonzero entries (streaming, never a prefix sample)."""
    if X_expr is None:
        return False, ""
    if sp.issparse(X_expr):
        data = np.asarray(X_expr.data)
        if data.size == 0:
            return False, ""
        if np.issubdtype(data.dtype, np.floating):
            if np.any(~np.isfinite(data)) or np.any(data < 0.0) or np.any(data != np.floor(data)):
                return True, "expression matrix contains non-integer or negative values"
        elif np.any(data < 0):
            return True, "expression matrix contains negative values"
        nz = data[data != 0]
        if nz.size > 0 and float(np.min(nz)) == 1.0 and float(np.max(nz)) == 1.0:
            return True, "expression matrix is strictly binary (0/1 only)"
        return False, ""
    n_rows = int(X_expr.shape[0])
    min_nz = np.inf
    max_nz = -np.inf
    any_nz = False
    for s in range(0, n_rows, 8192):
        blk = X_expr[s : min(s + 8192, n_rows)]
        arr = np.asarray(blk.data) if sp.issparse(blk) else np.asarray(blk)
        if arr.size == 0:
            continue
        if np.issubdtype(arr.dtype, np.floating):
            if np.any(~np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr != np.floor(arr)):
                return True, "expression matrix contains non-integer or negative values"
        elif np.any(arr < 0):
            return True, "expression matrix contains negative values"
        nz = arr[arr != 0]
        if nz.size > 0:
            any_nz = True
            lo = float(np.min(nz))
            hi = float(np.max(nz))
            if lo < min_nz:
                min_nz = lo
            if hi > max_nz:
                max_nz = hi
    if any_nz and min_nz == 1.0 and max_nz == 1.0:
        return True, "expression matrix is strictly binary (0/1 only)"
    return False, ""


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
    When n_draws=None (default), uses exact sequential self-stopping draws (or exact orbit enumeration on finite designs).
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

    donor_labels = np.asarray(sample_ids, dtype=str)
    donor_names = np.unique(donor_labels)
    meta_str = sample_meta.copy()
    meta_str.index = meta_str.index.astype(str)
    missing = [d for d in donor_names if d not in meta_str.index]
    if missing:
        raise ValueError(f"Sample IDs missing from sample_meta: {missing[:5]}")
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
                blocks_aligned = sb_arr
            else:
                raise ValueError(f"sample_blocks length ({len(sb_arr)}) must match sample_meta ({len(meta_str)}) or unique samples ({len(donor_names)}).")
        if pd.isna(blocks_aligned).any():
            raise ValueError("sample_blocks contains missing/NaN values.")

    X, col_names, target_cols, batch_strata, target_is_cat, contrast_label = build_design_matrix(
        meta_aligned, design, contrast
    )

    # Handle empty (N, 0) latent embeddings cleanly without inventing structure
    if Z_chk.shape[1] == 0:
        warnings.warn(
            f"Embedding Z has 0 latent dimensions (shape {Z_chk.shape}); returning a single-leaf "
            f"no-structure FulcrumResult with zero differential abundance or state-shift calls.",
            UserWarning,
            stacklevel=2,
        )
        return _build_empty_latent_result(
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

    tset = set(target_cols)
    nuis_cols = [j for j in range(X.shape[1]) if j not in tset]
    X0 = X[:, nuis_cols]

    # 1. Initial quantization & donor-replicated spectral heat-trace weights
    qm = build_quantized_manifold(Z, donor_labels, device=device)
    v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(
        qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts
    )

    # 2. Smooth Stratum-Coupled Leave-One-Sample/Block-Out Macro-WFR Pullback
    Z_work = Z
    birth_idx = np.zeros(len(donor_labels), dtype=np.float64)
    normal_disp = np.zeros(len(donor_labels), dtype=np.float64)
    did_align = False
    if align == "auto":
        Z_aligned, birth_idx, normal_disp = normal_bundle_macro_wfr_pullback(
            Z, qm, eigvals_L, eigvecs_L, tau_comp, batch_strata=batch_strata, sample_blocks=blocks_aligned, device=device
        )
        did_align = True
        Z_work = Z_aligned
        qm = build_quantized_manifold(Z_work, donor_labels, device=device)
        v_tilde, eigvals_L, eigvecs_L, tau_comp = compute_heat_trace_weights(
            qm.gram_leaves, qm.leaf_masses, qm.n_eff_donor, C_leaf=qm.C_leaf, donor_counts=qm.donor_counts
        )

    # 3. Stage-1 Cauchy compositional donor offsets & contrast-blind null GLMM
    log_off = stage1_cauchy_donor_offsets(qm.C_leaf, qm.donor_counts, qm.leaf_masses, v_tilde, batch_strata=batch_strata)
    null_leaf = fit_null_only_batch(qm.C_leaf, log_off, X0, X.shape[1], kappa=qm.kappa_leaf)
    da_res = run_exchangeable_da_inference(
        null_leaf,
        qm.C_leaf,
        log_off,
        qm.kappa_leaf,
        X,
        target_cols,
        batch_strata,
        target_is_cat,
        qm.leaf_masses,
        v_tilde,
        eigvals_L,
        eigvecs_L,
        tau_comp,
        n_draws=n_draws,
        alpha=alpha,
        seed=seed,
        sample_blocks=blocks_aligned,
        leaf_degrees=np.sum(qm.gram_leaves, axis=1),
        device=device,
    )

    if da_res["reference_weight_share"] < 0.5 and da_res["alt_reference_lfc_shift"] is not None:
        warnings.warn(
            f"Compositional reference gauge is ambiguous from proportions alone: only "
            f"{da_res['reference_weight_share']:.1%} (< 50%, the weighted-median breakdown point) "
            f"of spectral gauge weight supports the chosen reference mode. Under the competing "
            f"reference mode, all log2 fold-changes shift by "
            f"{da_res['alt_reference_lfc_shift']:+.3f} (stored on result.alt_reference_lfc_shift).",
            UserWarning,
            stacklevel=2,
        )

    if da_res["design_underpowered_for_alpha"]:
        if da_res["p_min_attainable"] > float(alpha):
            warnings.warn(
                f"Discrete design has only {da_res['b_orbit']} distinct stratified permutation(s) "
                f"(p_min_attainable={da_res['p_min_attainable']:.4g} > alpha={float(alpha):.4g}); "
                f"exact permutation testing cannot call significance at alpha={float(alpha):.4g}.",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"Discrete design has {da_res['b_orbit']} distinct stratified permutation(s) across "
                f"{int(da_res['leaf_fdr'].shape[0])} leaves (single-leaf BH floor "
                f"q_min_attainable={da_res['q_min_attainable']:.4g} > alpha={float(alpha):.4g}, "
                f"p_min_attainable={da_res['p_min_attainable']:.4g}); single isolated shifted leaves "
                f"cannot reach alpha={float(alpha):.4g}, while multi-leaf shifts remain detectable.",
                UserWarning,
                stacklevel=2,
            )

    # 4. Project leaf DA quantities to single cells
    inv_ln2 = 1.0 / np.log(2.0)
    leaf_lfc2 = da_res["leaf_beta_eb"] * inv_ln2
    leaf_neglog10_p = da_res["obs_max_abs"] / np.log(10.0)
    leaf_eb_vec2 = da_res["leaf_beta_eb_vec"] * inv_ln2
    r_q_eb = leaf_eb_vec2.shape[1]

    proj_mat = np.column_stack([leaf_lfc2, leaf_neglog10_p, da_res["leaf_lfdr"], leaf_eb_vec2])
    cell_proj = project_leaf_values_streaming(Z_work, qm, proj_mat, device=device)
    da_lfc = cell_proj[:, 0]
    da_neglog10_p = cell_proj[:, 1]
    da_fdr = np.clip(np.maximum(cell_proj[:, 2], da_res["leaf_fdr"][qm.cell_leaf_hard]), 0.0, 1.0)
    da_sig = da_fdr <= alpha
    if r_q_eb == 1:
        da_score = np.abs(da_lfc)
    elif r_q_eb > 1:
        da_score = np.linalg.norm(cell_proj[:, 3 : 3 + r_q_eb], axis=1)
    else:
        da_score = np.zeros(N, dtype=np.float64)

    # 5. Optional streamed sparse intrinsic transcriptional state-shift testing
    intr_res: IntrinsicShiftResult | None = None
    intrinsic_skipped_nc = False
    intrinsic_skipped_reason: str | None = None
    if test_intrinsic and X_expr is not None:
        _is_nc, _nc_reason = _detect_non_count_matrix(X_expr)
        if _is_nc and not allow_non_count:
            warnings.warn(
                f"Intrinsic state-shift testing skipped because {_nc_reason}. "
                "Pass raw integer UMI counts (or layer='counts'), or set allow_non_count=True to run anyway.",
                UserWarning,
                stacklevel=2,
            )
            intrinsic_skipped_nc = True
            intrinsic_skipped_reason = _nc_reason
    if test_intrinsic and X_expr is not None and not intrinsic_skipped_nc:
        intr_res = test_intrinsic_state_shift(
            Z_work, X_expr, qm, X, target_cols, batch_strata, target_is_cat,
            alpha=alpha, n_draws=n_draws, seed=seed, device=device, sample_blocks=blocks_aligned, exposure_norm=exposure_norm, expression_source=expression_source,
        )

    leaf_df = pd.DataFrame({
        "leaf_id": np.arange(len(qm.leaf_masses), dtype=int),
        "mass": qm.leaf_masses,
        "heat_trace_weight": v_tilde,
        "lfc_log2": leaf_lfc2,
        "lfc_raw_log2": da_res["leaf_beta_raw"] * inv_ln2,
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

    return FulcrumResult(
        da_lfc=da_lfc,
        da_fdr=da_fdr,
        da_score=da_score,
        da_sig=da_sig,
        birth_index=birth_idx,
        normal_disp=normal_disp,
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
        manifold=qm,
        state_score=intr_res.cell_score if intr_res is not None else None,
        state_fdr=intr_res.cell_fdr if intr_res is not None else None,
        state_sig=intr_res.cell_sig if intr_res is not None else None,
        state_mag=intr_res.cell_shift_mag if intr_res is not None else None,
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
    if test_intrinsic:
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
