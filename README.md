# Fulcrum (v0.11.1)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf)

**Zero-tuning continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*Fulcrum — Did the cells change in number or in state? (4:45 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.4.0/FULCRUM_explainer_1080p60.mp4)).*

Fulcrum asks two questions of every region of a single-cell manifold: did these cells become more or less common (differential abundance, DA), and did their gene expression change (intrinsic state shift)? It is cluster-free, has zero dataset-specific tuning knobs, and scales to 10+ million cells and 5,000+ donors on CPU or GPU.

It handles real clinical designs: multiple covariates, splines, 3+ level omnibus tests, arbitrary linear contrasts, and repeated biopsies or timepoints via `block_key`.

## What's new in v0.11.1

- **Scale-invariant binary numeric target coding (`glmm.py`, `calibration.py`, `intrinsic.py`):** Binary numeric targets (0/1, 0/5, 0/1e-9) now match A/B exact permutations (paired nulls 93→**38**, 65→**40**, 92→**52**, 61→**52** per 1,000; 24 donors + 4 text covariates 17→**9**/200; abstains where exact `p_min > 0.05` such as 3-vs-3; numeric 0/1 nuisance covariates stay on bootstrap).
- **Named interaction contrasts (`glmm.py`):** Drops degenerate zero-variation strata on named interaction contrasts (`~ treat * post`, `contrast="treat:post"`), restoring planted interaction detection for both 0/1 and text labels (20/20 vs 0/20 text in v0.11.0; 7/100 null rate).
- **Abundance omnibus subspace tie matching (`calibration.py`):** Applies nuisance-residualized contrast-subspace tie matching to `q >= 2` abundance permutations, cutting 4-1-1 3x-heteroscedastic false calls 117→**21** per 1,000 and cell-order flips 82→**0** (6-1-1 flips 7→**0**; closes the tie-tolerance cliff, 16 tracked open cliffs remain).

### Earlier v0.11.0 highlights

- **Converged unregularized SVD null GLMM:** Replaces the fixed 16-step ridged loop with a converged weighted thin-SVD solver. Cuts equal-proportion depth-cloud false calls 26/32 → **0/32** (and non-saturated 6/8 → **0/8**), cuts Wilk permutation false cells 9,023 → **128**, lifts Rare AUPRC to **0.657**, and lifts Dann AUPRC to **0.903** (TPR 0.779, FDP 0.122 → 0.174).
- **Null-pool trim removed in state testing:** Deletes local-coincidence draw exclusion (which inflated 4-species localized 3-vs-3 nulls to 25/200) and applies unified attainable-q Langsrud rotation per HC2-estimable localized leaf with a `UserWarning`, dropping 4-species nulls 25/200 → **1/200** (0.5%).
- **542 MiB lower 32-core CPU peak RAM & faster CSR scans:** Unified in-place soft-assignment slabs and early buffer releases drop Perez 1.26M CPU peak memory 3.95 → **3.42 GiB** at 98 s wall parity (exact 538,827 calls), while 4,096-row CSR `reduceat` saves 232–782 MB on expression scans.
- **Cleaner core & full constant audit:** Deleted four unused internal helpers and dead fields, added `UserWarning` on exposure library-size fallbacks, clarified `da_score` is ranking-only (use `da_sig`/`da_fdr` for calls), and empirically swept all remaining constants (16 tracked open cliffs, 2 closed).

## Known issues (0.11.1)

- **Equal-proportion depth clouds (fixed in v0.11.0):** Converged unregularized weighted-SVD null GLMM eliminates false calls across equal-proportion unequal-depth clouds (0/32 forward, 0/32 reverse, 0/8 non-saturated `~ batch + sex + group`) (sampled 1:64 multinomial depth clouds remain 39/200 on the original fixture and 28/200 on a second fixture, unchanged from v0.10.0).
- **Localized 3-vs-3 state nulls (fixed in v0.11.0):** Removing local-coincidence draw trimming cut 4-species 3-vs-3 null FWER 25/200 (12.5%) → **1/200** (0.5%) while recovering **61.1%** state / **394** default genes on Hagai 2018 (`allow_non_count=True`).
- **Small unbalanced unequal-variance rotation nulls:** When exact permutations cannot reach `alpha`, donor-coupled Langsrud rotation runs 9–13% on small unbalanced unequal-variance designs (e.g. 26/200 on 9-vs-3) and 4.5–7% on fresh 5-vs-1 seeds.
- **Unobserved global scaling & non-count inputs:** Compositional abundance shifts affecting > 50% of cells cannot be uniquely anchored from proportions alone (`alt_reference_lfc_shift` warns when support < 50%). Pre-logged, binary, and fractional matrices are skipped by default for `test_intrinsic=True` unless `allow_non_count=True`.
- **Ranking vs calling:** `da_score` is a continuous ranking score (non-zero even on nulls with 0 called cells); always use `da_sig` or `da_fdr` to call significance.
- **Depth-confounded embeddings (issue #9):** under 3x one-arm thinning on Kang 2018 controls, residual meniscus-sc 0.8.1 shift calls cells in 2/5 splits by default (102 of 12,315 on seed 0 vs 1,054 unaligned, 4,360 Scanpy PCA) and 3/5 with panbiota blocking (387; direct block_key 388 vs v0.10.0 31). Raw-count state on seed 0: 0 default, 26 with block_key; 0 genes.
- **Asymmetric donor variance on raw counts:** when one group has much higher cross-donor variance across most genes, default median-of-ratios exposure normalization inflates state false calls (46/100 in a simulated 8-vs-8 null vs 8/100 with `exposure_norm="none"`; same in v0.10.0).
- **Binary numeric 0/1 target coding, interactions, and `q >= 2` tie flips (fixed in v0.11.1):** Binary numeric target conditions now match A/B labels (93→38, 65→40, 92→52, 61→52 per 1,000; numeric 0/1 nuisance covariates stay on bootstrap — use text labels for stratification), named `treat:post` contrasts work for both codings, and 4-1-1 flips drop 82→0/1,000.
- **Single-donor omnibus groups under 3x heteroscedasticity:** In 3-group abundance nulls with 3x larger spread in single-donor arms, false-call rates remain elevated on 6-1-1 (62/200) and 5-2-1 (18/200) despite 0 cell-order flips.

## Why Fulcrum?

- **Clusters hide biology.** Cluster-based pseudobulk (DESeq2/edgeR, scCODA) misses sub-cluster rare states, continuous gradients and transitional cells.
- **Neighborhood DA breaks under closure (when a minority expands).** On the internal 5× expansion fixture (50% → 83.3% of one block), Milo and CNA call 98.6–99.5% of unchanged cells falsely depleted while Fulcrum v0.11.0 calls **0.03%** (when >50% expands, Fulcrum warns with `alt_reference_lfc_shift`).
- **Abundance and expression get conflated.** Fulcrum reports both separately, with gene-level attribution for state shifts.

## How it works

1. **Quantize the manifold.** Cells are split recursively along donor-balanced principal axes (with zero-constant leave-one-out leverage capping against single ultra-low-count outlier donors) using one Schwarz-BIC split rule and vectorized mirror-symmetric 7-start histogram EM, then softly assigned to the resulting leaves.
2. **Anchor the composition.** Label-blind spectral weights favor leaves that are distinct and replicated across donors (weighted by the same leave-one-out leverage multipliers when clipped), so an expanding population or ultra-low-count outlier cannot shift the baseline of unchanged ones:

$$
\tilde{v}_m \propto \left(1 - e^{-N_{\text{eff}} \omega_m}\right) \frac{D_{\text{eff}}(m)}{D} \left(e^{-\tau_{\text{comp}} L}\right)_{mm}
$$

3. **Robust gauge and shrinkage.** A Cauchy-weighted gauge fixes donor offsets (with stratum baselines and median recentering weighted by the same leave-one-out multipliers when clipped, including single-leaf common-shift centering), and a symmetric empirical-Bayes mixture shrinks log fold changes without bias toward expansion or depletion.
4. **Align before testing.** With `align="auto"`, each sample is matched to a leave-one-out barycenter (weighted by the same leave-one-out multipliers when clipped) by unbalanced optimal transport, so a pure state shift is not miscalled as abundance change.
5. **Donor-level testing.** A Poisson-lognormal GLMM with heteroscedasticity-robust variance, row-stochastic Markov SURE smoothing, and exact orbit enumeration or self-stopping permutation/bootstrap nulls (with per-leaf attainable-q Langsrud rotation for HC2-estimable donor-localized leaves) gives p-values and plain Benjamini–Hochberg q-values.
6. **State shifts and genes.** Streamed sparse statistics with fixed-point invariant-gene exposure normalization test within-leaf expression shifts and rank driving genes via stratified conservative HC2/CR2 Bell–McCaffrey meta-tests (`min(df_hom, df_het)`, one-sided `max(s2_post, s2_act)` variance moderation, combined via Simes with a pooled donor test), with no dense cell × gene matrix.

## What's new in v0.9.0

- **Single-leaf donor-ramp fix (`gauge.py`, `calibration.py`):** Removed the `M <= 1` bypass on common-shift centering and added `M == 0` / zero-SE guards. All 12/12 structureless Gaussian donor ramps (1.2k, 12k, 60k; scalar and omnibus; forward and reverse) drop to **0 false calls** (`|da_lfc| = 0.0`, `min_fdr = 1.0`).
- **Mirror-symmetric 7-start EM & CPU/GPU parity (`quantize.py`):** Vectorized 7-start EM (matching v0.8.1 per-call EM speed) with float64 projections eliminates orientation flips across 8 orientations on Dann and Rare (0–4 on Kong, 0–96 on Wilk vs 17,501 in v0.8.1) and matches CPU == GPU leaves on Perez 1.26M (1,031 == 1,031).
- **Self-stopping orbits, small designs & `(N, 0)` latents (`calibration.py`, `intrinsic.py`, `api.py`):** Removed 32 and `4 * B` cutoffs via exact orbit enumeration and mass-weighted `q`-BH stopping (0.00% flips on 3-vs-3/Wilk/Kang; 0.02% Rare 5). State with `q_min > alpha` rotates (`df_resid >= 1`); DA abstains when `p_min > alpha`; `(N, 0)` warns.
- **Markov SURE `H_rw` & ambiguity warning (`calibration.py`, `gauge.py`):** Constant-preserving `H_rw` cuts Rare 0.5% FDP 6.8× (**0.137 → 0.020**, non-parent **0.0005**, AUPRC **0.610**, TPR 0.095), extreme closure unchanged FP 28× (**0.79% → 0.03%**), and Kang DA 8.2% → **5.8%**, while exposing `reference_weight_share` and `alt_reference_lfc_shift`.
- **Fixed-point exposure & HC2/CR2 `gene_table()` (`intrinsic.py`, `api.py`):** Cuts 30% constant-4× FPs 15.3 → **1.2/210**, 60% `unif[2,8]` 118.8 → **1.7/120** (180/180 TP), and Kong 78-run thinning 7/78 → **5/78** (0/78 gene); recovers **1,429** Kang genes and **394** default Hagai genes (532 with `exposure_norm='none'`) (0/10 nulls) at **1/100** Wilk+Kong gene perm FWER.

<details><summary>Earlier releases (v0.9.1, v0.8.1, v0.8.0, v0.7.0)</summary>

### What's new in v0.9.1

- **Small-design rotation calibration:** Fixed `df_den_obs` cuts paired/3-vs-3 state nulls to 1–4% across M = 1..40 (27→4, 62→3; 25→6, 50→4 of 200); trades are 5-vs-1 null 0→3.5% (fresh seeds 4.5–7%, TPR 0.896→1.000) and M ≈ 40 TPR 0.979→0.943 / 0.972→0.860.
- **Exact 24-order omnibus & label-reversal symmetry:** Shared orthonormal contrast basis, zero-iteration H0-PCA weighted-median Cauchy gauge, and weighted thin-SVD nuisance projection give 0 flips across 24 ABCD orders (span 4.6e-14) and 0.0 Wilk label-reversal |Δp|; PR #6 drops unused categorical levels and validates `Q()` covariates.

### What's new in v0.8.1

- **Exact finite permutation enumeration & 1,000 default draws:** Enumerated stratified permutations deterministically for 32 ≤ b_exact ≤ 4,000, eliminating abundance seed flips on Wilk, Dann, and Kang.
- **Median-of-ratios exposure normalization & `uns["log1p"]` guard:** Cut Kong count-thinning state FPs from 12,706–14,805 to ≤ 2.1% across 78 splits and skipped ratio scaling with a warning when `adata.uns["log1p"]` was declared.

### What's new in v0.8.0

- **Leaf-local small-stratum routing, exact Bell–McCaffrey df, sparse CSR block leverage & Grenander cell local FDR.**

### What's new in v0.7.0

- **Pivotal state-shift testing, Mundlak residualization, stratum-anchored Cauchy gauge, exact SURE & O(D M) WFR radius.**
- Full notes in [CHANGELOG.md](CHANGELOG.md).

</details>

## Installation

```bash
pip install fulcrum-sc
```

Or from source:

```bash
git clone https://github.com/openevidence/fulcrum.git
cd fulcrum
pip install -e .
```

Optional CUDA acceleration, used automatically for N ≥ 50,000 or with `device="cuda"`:

```bash
pip install "fulcrum-sc[gpu]"
```

## Quickstart

```python
import anndata as ad
import fulcrum as fl

adata = ad.read_h5ad("cohort.h5ad")  # also supports backed="r" out-of-core AnnData

res = fl.fit(
    adata,
    design="~ condition + batch + age",
    sample_key="donor_id",
    contrast="condition",       # or omnibus "severity", spline "bs(age, df=3)", or "severity[T.Severe] - severity[T.Mild]"
    block_key=None,             # pass "patient_id" when multiple biopsies/timepoints share a patient!
    use_rep="X_pca",            # or "X_scVI", etc.
    test_intrinsic=True,        # streamed sparse intrinsic state shifts + gene attribution
    align="auto",               # stratum/block-coupled LOO macro-WFR pullback ("none" to disable)
    device="auto",              # auto-uses CUDA GPU on large cohorts, CPU otherwise
)

print(f"DA sig: {res.da_sig.mean():.1%}")
print(res.leaf_table.head())     # Leaf-level DA & state-shift statistics
if res.state_sig is not None:    # None if non-count X skipped by default guard
    print(f"State sig: {res.state_sig.mean():.1%}")
    print(res.gene_table(top_n=20))  # Top genes driving intrinsic state shifts
```

For raw arrays without `AnnData`:

```python
res = fl.fit_arrays(
    Z=embedding_float32,         # (N, K)
    sample_ids=donor_array,      # (N,)
    sample_meta=donor_df,        # DataFrame indexed by donor_id
    design="~ condition + batch",
    contrast="condition",
)
```

## Benchmarks

### Open Benchmark Comparison (PyPI v0.8.1 Baseline + v0.9.0 Head-to-Head)

Comparing published PyPI baselines (`fulcrum-sc==0.8.1` and 0.8.0, CPU) beside same-suite v0.9.0 runs:

- **Real donor-label permutation FWER (100 perms: Wilk 50 + Kong 50):** Fulcrum v0.9.0 achieves **5/100** DA FWER (Wilk 1/50, Kong 4/50; state 3/100, gene **1/100**), beside v0.8.0 (3/100) vs. `miloR` **9/40 (0.225)**, `cluster_edgeR` **12/40 (0.300)**, and `propeller` 0/40.
- **Dann 2022 planted-DA (25k cells):** Fulcrum v0.11.0 `da_score` hits AUPRC **0.903** (AUROC **0.987**, TPR **0.779**, FDP 0.174; `da_neglog10_p` 0.813; 0 CPU/GPU flips), ahead of `miloR` by spatial FDR (0.874, FDP 0.362), `MELD` (0.863), and `CNA` (0.823); `miloR` by fold change is 0.909 (`DAseq` 0.914).
- **Perez 1.26M SLE PBMC (261 donors, CPU):** Out-of-core backed v0.8.1 runs in **132.3 s / 2.80 GiB** vs. end-to-end `leiden(igraph) + cluster_edgeR` (**176.9 s / 7.75 GiB**). On 32 cores, v0.9.0 runs in **191.2–248.0 s** (3.17 GiB `VmHWM`, 0.31% flips, 1,031 == 1,031 CPU/GPU leaves) vs. v0.8.1 **152.6–174.2 s** (2.86 GiB, 0.41% flips).
- **Depth, null & shuffle invariants:** **0** false state/gene calls on Kong Split 0 2× thinning, ×1.3 fractional, Poisson redraw, and stale-`log1p` override (5/78 state [≤ 1.7%] and 0/78 gene across 78 splits); **0/60k** and **0/250k** on Gaussians; **0/12** on donor ramps; **0/24,673** flips under Kang row + column shuffling.

---

Figures and tables below label each measurement by release (106/106 H100 CUDA and 103/3/0 clean Python 3.12 CPU CI tests on **Fulcrum v0.11.1**; v0.11.0 figures and q=1 tables are bit-identical on v0.11.1).

- **Independent 56-scenario multi-cohort benchmark:** v0.9.0 #1 non-oracle AUROC **0.738** (AUPRC 0.482, 0/12 nulls, 1/60 FWER, 0.0018 5-seed flips; beats miloR 0.205, CNA 0.275); v0.10.0 `da_score` scored **0.484** AUPRC / 0.707 AUROC vs `da_neglog10_p` 0.480 / 0.734.
- **36-scenario open multi-cohort ranking (v0.11.0):** Mean AUPRC **0.737** (same-host v0.10.0: 0.726; R2 rare 0.508 → **0.538**, R3 gradient 0.325 → **0.360**, 3-vs-3 **0.946**), ahead of propeller (0.659) and edgeR (0.663).

### Calibration and compositional closure

![Fulcrum Calibration and Closure](figures/fig1_calibration_and_closure.png)

| Null design (α = 0.05, v0.9.0 official suite) | False-positive runs |
|---|---:|
| Imbalanced + batch, D = 24, 100 seeds | **4/100** (0.040) |
| Small D & continuous covariates, 400 seeds | **4/400** (0.0100) |
| Unequal-variance state nulls, 6 designs, 300 seeds | **5/300** (0.017) |
| Kang 2018, 8 control donors shuffled (15 splits) | **0/15** (0.000) |
| Real donor shuffles: Wilk 50 + Kong 50 (100 perms) | **5/100** DA, **3/100** state, **1/100** gene |

**Extreme closure trap** (one population expands from 50% to 83.3%; 10 seeds Fulcrum, 3 seeds others):

| Method | Unchanged false calls | TPR | AUPRC |
|---|---:|---:|---:|
| **Fulcrum v0.11.0** (1.23s) | **0.03%** | 0.998 | 1.000 |
| Milo (k=30) | 98.6% | 0.008 | 0.431 |
| Milo (k=100) | 99.4% | 0.001 | 0.430 |
| CNA | 99.5% | 0.971 | 0.656 |
| Pseudobulk DESeq2 (Leiden clusters) | 3.2% | 1.000 | 1.000 |
| scCODA (56.6s MCMC) | 0.0% | — | — |

Pseudobulk DESeq2 and scCODA need discrete pre-clustering and miss embedded rare states.

### Power and abundance vs state decomposition

![Fulcrum Power and Decomposition](figures/fig2_power_and_decomposition.png)

| Benchmark (10 seeds Fulcrum, 3 others) | **Fulcrum v0.11.0** | Milo (k=30) | Milo (k=100) | CNA | PB-DESeq2 |
|---|---:|---:|---:|---:|---:|
| Rare 0.5% subpopulation — AUPRC (oracle 0.825) | **0.657** | 0.244 | 0.153 | 0.232 | 0.022 |
| Rare 0.5% subpopulation — TPR | **0.095** | 0.010 | 0.004 | 0.000 | 0.000 |
| Rare 0.5% subpopulation — FDP (10-seed mean) | **0.020** | 0.033 | 0.000 | 0.000 | 0.000 |
| Continuous gradient — AUPRC | **0.986** | 0.966 | 0.989 | 0.959 | 0.962 |
| Continuous gradient — TPR | **0.956** | 0.526 | 0.908 | 0.914 | 0.985 |
| Continuous gradient — FDP | **0.112** | 0.007 | 0.050 | 0.131 | 0.186 |
| Continuous gradient — Null-branch FP | **0.000** | 0.000 | 0.000 | 0.024 | 0.083 |
| Extreme closure (50% → 83%) — AUPRC | **1.000** | 0.431 | 0.430 | 0.656 | 1.000 |
| Extreme closure (50% → 83%) — TPR | **0.998** | 0.008 | 0.001 | 0.971 | 1.000 |
| Extreme closure (50% → 83%) — Unchanged FP | **0.0003** | 0.9864 | 0.9936 | 0.9951 | 0.0324 |
| Multi-covariate confounded — AUPRC | **1.000** | 0.958 | 0.999 | 0.954 | 1.000 |
| Multi-covariate confounded — TPR | **0.995** | 0.276 | 0.972 | 0.874 | 1.000 |
| Multi-covariate confounded — FDP | **0.0002** | 0.003 | 0.011 | 0.117 | 0.116 |

- **Coupled 2.5-SD embedding + expression shift (60 seeds, official fixture):** `align="auto"` keeps **59/60** seeds ≤ 5% false DA (mean **1.62%**, median **0.00%**, max 97.2%; v0.8.1: 60/60, mean 0.01%, max 0.8%).
- **Kang 2018 PBMC IFN-β** (24,673 cells, 8 paired donors): **94.2%** intrinsic state shift (**1,429** genes at FDR ≤ 0.05) and **7.6%** DA calls with **0/24,673** 10-seed flips (16.7 s full CPU / 4.4 s DA-only; v0.10.0: 12.0 s / 4.0 s).

### Held-out single-cell cohorts and scale

![Fulcrum Clinical Atlases and 10M Scaling](figures/fig3_clinical_and_scale.png)

| Cohort | Cells, samples | DA time (H100, v0.9.0) | DA sig | State sig | Shuffled null |
|---|---|---:|---:|---:|---:|
| Stephenson 2021 COVID-19 PBMC | 59,873 (public subset), 113 patients | 13.5s | 4.2% | 97.3% | **0/10** (v0.8.0) |
| Hagai 2018 4-species LPS | 77,642, 25 samples | 27.0s | 3.6% | 61.1% | **0/10** DA, **0/10** state, **0/10** gene (v0.9.0) |
| Smillie 2019 ulcerative colitis (2k HVG, v0.9.0) | 235,229, 56 samples | 24.7s | 16.2% | 68.9% | **1/10** (v0.8.0) |
| Zhang 2021 breast cancer (TNBC, v0.9.0) | 489,490, 78 samples | 23.1s | 38.4% | — | **0/10** (v0.8.0) |

- **Cohort highlights (v0.11.0):** Hagai (`allow_non_count=True`) recovers **61.1%** state cells and **394** genes by default (532 with `exposure_norm="none"`); Stephenson (`~ Status + Site + sex`, `allow_non_count=True`) recovers **97.3%** / **914** genes (unchanged from v0.10.0); Smillie (all-gene 88 biopsies blocked by donor) gives 30.7% DA / 7.4% state (2k-HVG v0.9.0 setup: 188 genes).
- **Perez 1.26M scaling (261 donors, 1,031 leaves, 1,024 draws):** **98.3 s** / **3.42 GiB** on 32-core CPU (same-host v0.10.0: 98.0 s / 3.95 GiB — 542 MiB less peak RAM, 6/6 pairs) and **43.5 s** `align="auto"` (**22.0 s** `align="none"`) on H100 (v0.10.0: 39.4 s / 20.1 s).
- **Simulated 10M-cell scaling (NVIDIA H100):** 10M cells (D = 200) in **7.11s** at **1.72 GB** VRAM; 1M cells in 0.99s; 100k cells in 0.98s CPU / 0.53s GPU.

## Limitations

- **Cell-level FDP at fuzzy boundaries:** Official rare 0.5% FDP is **0.020** (10 fit seeds; **0.017** across 10 dataset seeds) (non-parent 0.0005, v0.11.0 `da_score` AUPRC **0.657**, TPR 0.095; tighter stress FDP 0.312, TPR 0.306), while gradient FDP is 0.112 and Dann FDP is 0.174.
- **Small discrete designs:** DA abstains when `p_min_attainable > alpha` (in `[p_min_attainable, q_min_attainable)`, only multi-leaf shifts can clear BH). State rotates when `q_min_attainable > alpha` (`df_resid >= 1`; paired/3-vs-3 nulls 1–4%).
- **Pooled-leaf FDR vs weak FWER:** Pooled-leaf permutation + BH targets FDR rather than exact weak FWER on adversarial orthogonal complete nulls; unequal-variance nulls run ~9–13% under global rotation (26/200 on 9-vs-3) and rise further on strongly unbalanced donor-localized leaves.
- **Alignment envelope:** Displacements ≥ 5 SD read as new states, and global staining-intensity changes need per-slide normalization first.
- **Non-count & uniform-shift limits:** Depth-shifted `log1p`, binary 0/1, and `sqrt` inputs need raw counts via `layer=` or `log_depth` in `design`. A uniform identical shift across ≥ 60% of genes (`60%_const4`) cannot be separated from library size without spike-ins (heterogeneous 60% `unif[2,8]` gets 180/180 TP at 1.7/120 FP).
- **Identical majority shifts:** If >50% of replicated populations shift together, Fulcrum flags `reference_weight_share < 0.5` and reports `alt_reference_lfc_shift`, but spike-ins or known anchors are required to fix absolute direction.
- **Unordered nominal omnibus coding:** Unordered categorical omnibus targets written as bare factors (`x`, `Q('x')`, `C(x)`, or `C(Q('x'))`) are coded with sorted levels; ordered factors, scalar or linear contrasts, nuisance references, and explicit Patsy contrast specs keep their requested coding.

<details><summary>Fixed internal constants</summary>

Fulcrum exposes zero dataset-specific tuning knobs. Fixed conventions in `src/fulcrum/` are listed below (16 audited open cliffs tracked for further canonicalization; q >= 2 tie-tolerance cliff closed in v0.11.1), alongside routine numerical floors (1e-12 / 1e-30) and standard count conventions.

| Module | Fixed constants | Role |
|---|---|---|
| `quantize.py` | Top min(3, k_act) axes; 256 histogram bins; 7-start mirror-symmetric EM (Ward, q05/q95, q15/q85, q30/q70; 35-step cap); variance floor max(0.05 v₁, 4 dx²); LOO leverage `m_d = min(1, n_d * D * mean_{e!=d}(1/n_e))` (D ≥ 2), two-cell child guard (`n_left >= 2`, `n_right >= 2`), `min_child_mass = max(1/max(n_eff_donor, 2), max(w_d))`; sparse assignment `q_cand = min(M, max(16, ceil(2 log2(M + 2))))`, `lp >= -50`, `mass_cut = 1 - 1/max(n_eff_donor, 2)`; GPU quantize at N ≥ 50,000 / n ≥ 16,384; CPU 16-chunk tiling (`nw <= 16`, 2,048-row tile) | Orientation-invariant split search, single-outlier leverage capping (bit-identical to `main` on unclipped `D >= 2` cohorts with `min_child_mass > max(w_d)`), sparse soft assignment (7 tracked open cliffs: axes, bins, 0.05 floor, 7-start quantiles, 35-step cap, `min_child_mass`, `mass_cut`), and CPU/GPU parity |
| `gauge.py` | Cauchy weight w / (1 + z²) with scale floor `0.25 * se_med^2` (tracked open); 30 / 25 / 100 IRWLS max steps; 11-component (1 + 10) symmetric scalar & inverse-free omnibus ash EM (25 iterations; lower slab scale `2.0 * se_med` tracked open, ranking-only); support weight 1 − exp(−N_eff ω_m); clipped Kish replication `min(1, (sum m_d p_dm)^2 / (D_m sum (m_d p_dm)^2))` (`D_m = (sum m_d)^2 / sum m_d^2`) & `m_d`-weighted Stage-1 baseline/windowed quantile center (`h = 0.5 / D_w`, `D_w = (sum w)^2 / sum w^2`, bit-exact when all `m_d == 1`); 0.5 breakdown threshold | Stratum-anchored Stage-1, weighted-median Stage-2, active-masked O(q)-equivariant omnibus Cauchy, and sign-preserving shrinkage |
| `wfr.py` | `r_cut(j) = 0.5 d_NN,j` (co-occurrence-weighted, exponent 2; `m_d`-weighted windowed quantile center when clipped); `m_d`-weighted macro-barycenter, `S_co`, pooled trace, and `loo_scale` (bit-exact when all `m_d == 1`); `ε = max(global_iso, 0.05 τ_KL)` (all 3 tracked open); 120 log-Sinkhorn iterations (tol 1e-5) | Local Voronoi midpoint transport scale (O(D M) memory) and entropic convergence floor |
| `glmm.py` | Converged unregularized weighted thin-SVD PQL (tol 1e-10, safety cap 500 with `UserWarning`, `sigma2_0` damping 0.5 — closed 16-step PQL & tie cliffs in v0.11.0; `eta` in [-12, 18] (flat from -9 outward; half-value -6 shifts 73 Kang cells)); ±10.0 working-residual clip & `sigma2_0` upper cap 4.0 (both tracked open); 8 Laplace Newton steps; `φ_raw >= 1e-4`; `φ_min` in [1e-3, 1.0]; leverage ≤ 0.90; bootstrap clips ±4.0 / [0.25, 4.0]; `d_0 <= 1e6` | Converged nuisance GLMM, Laplace score residuals, and Smyth EB moderation |
| `calibration.py`, `intrinsic.py` | Exact deduplicated orbit enumeration; internal sequential tolerance `mc_tol = 0.05 * alpha` (tracked convention; `max_draws = 32,768`, 16 jackknife groups, `delta_mc = 0.01`, `K_tot >= 5`); 15-point SURE smoothing grid `lam_grid` (tracked open); 36-point GCV ridge grid; exposure mixture (10 slabs, 0.5 null weight, `0.25 * v0_med`, `eb_min_genes = 10`, `h_tol = 1e-4`, conservative `min(df_hom, df_het)` & `max(s2_post, s2_act)` gene guards, `UserWarning` on library-size fallback); CUDA 1-DoF permutation dispatch at M ≥ 16; 128 MB leaf cache; 64 MB draw blocks; 4,096-row CSR row-sum & 8,192-row expression chunks | Anytime-valid sequential calibration, zero-trim per-leaf attainable-q rotation (HC2-estimable leaves), fixed-point exposure, conservative HC2/CR2 gene tests, and bounded memory |

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026fulcrum,
  author  = {Tarashansky, Alexander},
  title   = {Fulcrum: Zero-Tuning Continuous Manifold Differential Abundance and Transcriptional State-Shift Inference},
  version = {0.11.1},
  year    = {2026},
  url     = {https://github.com/openevidence/fulcrum}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
