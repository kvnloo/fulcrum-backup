# Fulcrum (v0.20.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf) *(the paper covers v0.12.0; later changes are in [CHANGELOG.md](CHANGELOG.md) and [docs/DEPTH_AND_EXPRESSION.md](docs/DEPTH_AND_EXPRESSION.md))*

**Zero-tuning continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*Fulcrum — Did the cells change in number or in state? (4:45 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.4.0/FULCRUM_explainer_1080p60.mp4)).*

Fulcrum asks two questions of every region of a single-cell manifold: did these cells become more or less common (differential abundance, DA), and did their gene expression change (intrinsic state shift)? It is cluster-free, has zero dataset-specific tuning knobs, and scales to millions of cells and thousands of donors on CPU or GPU.

It handles real clinical designs: multiple covariates, splines, 3+ level omnibus tests, arbitrary linear contrasts, and repeated biopsies or timepoints via `block_key`.

## What's new in v0.20.0

Fulcrum v0.20.0 combines an optional zero-ABI Cython sparse count reader (`_trellis`) and exact monotone binary-search CDF evaluation with opt-in cell-type partitioning (`labels=` / `label_key=`), native multi-group (`q >= 2`) count expression testing (`StateTest`), bit-exact real-cohort NVIDIA GPU alignment parity, joint Irons–Tuck settling (`1/2/4/8`-thread, row-shuffle, and group-swap invariance), `[Z, 0...0]` zero-padding and `Z + 1e12` float64 shift invariance, and zero-dependency native `.pbx` ingestion.

![Fulcrum v0.20.0 stacked speedups, GPU and invariance parity, optional cell-type labels, multi-group calibration, and .pbx ingestion](figures/fig10_v0200_labels_speed_pbx.png)

- **Optional cell-type partitioning (`labels=` / `label_key=`):** Pass `label_key="cell_type"` to `fulcrum.fit()` (or `labels=` to `fit_arrays()`) to keep trees, memberships, donor alignment, overlap merging, and depth/cell-count stand-in matching strictly within each annotated cell type while keeping one shared global compositional zero (`0` label mismatches on real `TMS`, `Kong`, and `Wilk`; `0/20` unaffected-lineage collider bleed). The accuracy gain from `labels=` applies when the shifting population aligns with the supplied annotation boundaries; when supplied labels are noisy or disagree with the shifting sub-lineage (e.g., 30% random cell mislabeling across 48 cohorts in the standalone `labels=` evaluation), `labels=` remains null-calibrated (`2.9%` of `384` unchanged studies) with accuracy near label-free Fulcrum (`0.52` vs `0.51` AUPRC).
- **Native multi-group expression (`q >= 2`) & zero-dependency `.pbx` ingestion:** Multi-DoF contrasts run `GL(q)`-invariant count `StateTest` (`0/120` DA, `6/120 [5.0%]` State, `0/120` Gene across 6 multi-group null regimes; on a planted 4-group expression shift, `100%` changed-cell recall, `25/25` DE genes, `0.0` `GL(3)` diff, and `25%` unchanged-cell call rate). Pass a `.pbx` path, HTTP(S) URL, or list of `.pbx` paths directly to `fulcrum.fit()` or `fulcrum.read_pbx()` with zero new mandatory dependencies (`0.0` bit-exact parity vs manual `AnnData` on synthetic `.pbx` suites, `3/3` real `.pbx` files verified for cell-vs-gene stream agreement, and all 7 held-back legacy blocks stripped).
- **Compiled speed with effortless pure-Python fallback:** Prebuilt multi-platform wheels (`cibuildwheel`, Linux `x86_64`/`aarch64` & macOS `arm64`/`x86_64`, Python 3.10–3.13) ship the optional native reader, while `FULCRUM_PURE_PYTHON=1` and Cython-free/compiler-free installs fall back transparently to bit-identical NumPy. Verified clean on `numpy 2.6.0` + `pandas 3.1.2` (`-W error`) and inside a hard `8 GiB` memory cgroup on `1.26M × 2,000` (`1.84B` non-zero counts: `4.177 GiB` peak RAM in `265.4 s`, `0` DA FP, `0` State FP, `0` temp files).
- **Honest trade-offs & scope:** `Wilk` 50 `3×`-thinned real-cell nulls moved `0 -> 1/50` DA and `0 -> 2/50` State (both well below 5%), `Wilk` scaled 5-seed State flips moved `0.00% -> 1.08%`, `10D 600k` uniform-ball wall moved `99.17 -> 104.43 s` (`+5.3%`), and backed `Kong`/`Perez` peak RAM moved `+27.8 MB` / `+0.026 GiB`. The `>50%` one-sided abundance warning is diagnostic only and never alters statistical calls.

### Same-Machine Paired Benchmarks (v0.19.0 vs v0.20.0)

| Metric | v0.19.0 | v0.20.0 |
|---|---:|---:|
| 6-regime mean AUPRC | 0.8219 | 0.8219 |
| 39-run mean AUPRC | 0.8123 | 0.8123 |
| 6-regime mean AUROC | 0.8763 | 0.8763 |
| 39-run mean F1 | 0.6712 | 0.6712 |
| Rare population mean AUPRC | 0.6790 | 0.6790 |
| Wilk >50% majority-shift AUROC | 0.9597 | 0.9597 |
| Dann 25k AUPRC | 0.9368 | 0.9368 |
| Dann 25k F1 | 0.8448 | 0.8448 |
| 50 real-donor perms (DA FP / 50) | 2 | 2 |
| 50 real-donor perms (State FP / 50) | 0 | 0 |
| Wilk 50 3x-thinned real cells (DA FP / 50) | 0 | 1 |
| Wilk 50 3x-thinned real cells (State FP / 50) | 0 | 2 |
| Kong 50 3x-thinned real cells (DA FP / 50) | 3 | 3 |
| Kong 50 3x-thinned real cells (State FP / 50) | 0 | 0 |
| 500k backed 3x Poisson null (DA FP) | 0 | 0 |
| 500k backed 3x Poisson null (State FP) | 0 | 0 |
| Dann 25k row-shuffle flips | 0 | 0 |
| Dann 25k 5-seed max flips | 4 | 4 |
| Wilk 44k unscaled 5-seed DA flip % | 2.00% | 1.50% |
| Wilk 44k unscaled 5-seed State flip % | 11.27% | 8.99% |
| Wilk 44k scaled 5-seed DA flip % | 0.71% | 0.76% |
| Wilk 44k scaled 5-seed State flip % | 0.00% | 1.08% |
| Kong 32k 5-seed DA flip % | 0.21% | 0.21% |
| Kong 32k 5-seed State flip % | 2.95% | 2.95% |
| TMS 2.8k 5-seed DA flip % | 0.99% | 0.99% |
| TMS 2.8k 5-seed State flip % | 0.00% | 0.00% |
| Dann 25k group-swap flips | 0 | 0 |
| 10D 600k uniform ball DA FP | 0 | 0 |
| 1M 10D Gaussian null DA FP | 0 | 0 |
| TMS 2.8k backed raw-UMI wall (s) | 28.00 | 27.19 |
| TMS 2.8k backed peak RAM (MB) | 972.5 | 783.6 |
| Kong 32k backed raw-UMI wall (s) | 88.56 | 73.87 |
| Kong 32k backed peak RAM (MB) | 1681.4 | 1709.2 |
| Wilk 44k backed raw-UMI wall (s) | 148.15 | 135.88 |
| Wilk 44k backed peak RAM (MB) | 1697.8 | 1680.8 |
| 500k x 1,000 backed 3x wall (s) | 38.81 | 17.68 |
| 500k x 1,000 backed 3x peak RAM (MB) | 2693.3 | 1458.9 |
| Wilk 44k unscaled 5-seed mean wall (s) | 257.19 | 126.09 |
| Kong 32k 5-seed mean wall (s) | 160.51 | 112.98 |
| 4D 300k uniform ball wall (s) | 354.38 | 345.80 |
| 4D 300k uniform ball peak RAM (GiB) | 7.454 | 7.964 |
| 10D 600k uniform ball wall (s) | 99.17 | 104.42 |
| 10D 600k uniform ball peak RAM (GiB) | 1.874 | 1.935 |
| 1M 10D PCA-only wall (s) | 5.18 | 5.27 |
| 1M 10D PCA-only peak RAM (GiB) | 0.964 | 0.985 |
| Real Perez 1.26M x 30k backed wall (s) | 2763.17 | 2547.82 |
| Real Perez 1.26M x 30k backed RAM (GiB) | 12.825 | 12.851 |
| NVIDIA L4 Wilk 44k CPU vs GPU flips | 20 | 0 |
| NVIDIA L4 Wilk 44k max FDR diff | 0.0714 | 0.0000 |
| NVIDIA L4 Kong 32k CPU vs GPU flips | 5 | 0 |
| NVIDIA L4 Kong 32k max FDR diff | 0.1067 | 0.0000 |

## What's new in v0.19.0

Fulcrum `v0.19.0` introduces low-rank common-donor noise covariance modeling (`apart()`) in abundance testing with 6-point Webb wild weights and smooth `tanh` early-stopping, empirical bimodal-valley higher-axis splitting (`PC4+`) with zero extra leaves on real cohorts, global RMS embedding scale normalization (invariance down to `1e-7`), conditional Frisch–Waugh–Lovell residual-leverage abstention (`min_d((1 - H_total_d) / (1 - h0_d)) < 0.05`, equivalently `max_d(h_x,d / (1 - h0,d)) > 0.95`) that eliminates singleton/outlier false positives while preserving full power on balanced studies with skewed nuisance covariates and balanced multi-DoF splines (`bs(age, df=3)` down to `D = 8`), zero-overlap disjoint-cluster state-merge guards, continuous per-set Welch–Satterthwaite residual degrees of freedom, robust Cauchy-IRLS donor-depth estimation, and exact `< 1e-12` CPU==CUDA parity on NVIDIA L4 (`3/3` CUDA parity tests + `44/44` GPU suite = `47/47` passed, `8.77 MB` allocated / `22.0 MB` reserved VRAM on `25k` synthetic cells, `0` flips across `55,200` and `8,197` cells).

![Fulcrum v0.19.0 stress-test, accuracy, stability, and scaling summary](figures/fig9_v0190_preempt_and_common_noise.png)

**Same-machine paired `v0.18.0` vs `v0.19.0` summary:**

| Benchmark | v0.18.0 | v0.19.0 |
|---|---:|---:|
| Open-mirror 6-regime mean AUPRC | 0.8290 | 0.8219 |
| Open-mirror 6-regime mean AUROC | 0.8985 | 0.8763 |
| Open-mirror 39-run mean F1 | 0.6506 | 0.6712 |
| Open-mirror rare population mean AUPRC | 0.6574 | 0.6790 |
| Open-mirror within-lineage gradient AUPRC | 0.6974 | 0.6963 |
| Wilk >50% majority-shift AUROC | 0.9615 | 0.9597 |
| Mouse muscle >50% majority-shift AUROC | 0.9784 | 0.5069 |
| Dann 25k AUPRC | 0.9319 | 0.9368 |
| Dann 25k F1 | 0.8428 | 0.8448 |
| Dann 25k 5-seed max flips | 23 | 4 |
| Real-donor 50 permutations DA false positives | 2/50 | 2/50 |
| Real-donor 50 permutations expression false positives | 1/50 | 0/50 |
| Wilk 50 real 3x-thinned dealings DA FP | 1/50 | 0/50 |
| Wilk 50 real 3x-thinned dealings expression FP | 0/50 | 0/50 |
| Kong 50 real 3x-thinned dealings DA FP | 1/50 | 3/50 |
| Kong 50 real 3x-thinned dealings expression FP | 1/50 | 0/50 |
| Wilk 44k unscaled 5-seed DA flips | 0.03513 | 0.04817 |
| Wilk 44k unscaled 5-seed expression flips | 0.09693 | 0.04568 |
| Wilk 44k scaled 5-seed DA flips | 0.02182 | 0.01807 |
| Wilk 44k scaled 5-seed expression flips | 0.02234 | 0.01299 |
| Kong 32k 5-seed DA flips | 0.02126 | 0.00355 |
| Kong 32k 5-seed expression flips | 0.13647 | 0.05179 |
| Mouse muscle 5-seed DA flips | 0.05947 | 0.04346 |
| Mouse muscle 5-seed expression flips | 0.10865 | 0.02287 |
| Compositional gauge divergence explicit warnings | 0/10 | 10/10 |
| 2x single-lineage RNA activation null FP | 3/3 | 0/3 |
| Skewed outlier biomarker null FP | 15/20 | 0/20 |
| Singleton 1v5v5 arm DA null FP | 18/20 | 0/20 |
| Singleton 1v20 arm DA null FP | 17/20 | 0/20 |
| Singleton 1v5v5 arm expression null FP | 10/15 | 0/15 |
| Unequal-variance 3v12 expression null FP | 15/20 | 4/20 |
| Unequal-variance 3v12 gene null FP | 6/20 | 0/20 |
| Unequal-variance 3v10v10 3-arm null FP | 5/15 | 1/15 |
| Tight cluster swallowed by diffuse (oracle split) | 46.22% | 0.11% |
| 20-sigma PC4 cluster AUROC | 0.5000 | 1.0000 |
| PBMC 13-sigma PC4 Treg within-T AUROC | 0.5953 | 0.9983 |
| Disjoint 30-sigma bystander state spill runs | 6/15 | 0/15 |
| Embedding scale 1e-7 AUROC | 0.5000 | 1.0000 |
| 10D 600k uniform ball wall time | 255.9 s | 139.9 s |
| 4D 300k uniform ball wall time | 120.9 s | 159.1 s |
| 500k backed 3x-depth Poisson wall time | 171.1 s | 102.0 s |
| 500k backed 3x-depth Poisson peak RAM | 3827.2 MB | 2865.1 MB |
| Real Perez 1.26M backed wall time (16 CPU) | 2646.6 s | 2757.4 s |
| Real Perez 1.26M backed peak RAM (16 CPU) | 11.378 GiB | 12.561 GiB |

**Additional standalone `v0.19.0` receipts & honest trade-offs:**
- **Real Perez 2022 `1.26M × 30,172` Lupus PBMC (`16`-CPU / `64 GiB`):** Backed (`12.561 GiB`, `2757.4 s`, `0` temp files) and in-memory (`45.119 GiB`, `2542.7 s`) match **bit-for-bit** (`954,359` DA cells, `1,263,676` state cells, `28,641` DE genes, `657` leaves) at `3.59×` lower peak RAM.
- **Hard `8 GiB` cgroup survival (`1.26M × 2,000` synthetic `1.01B` nnz Poisson null, `8`-vCPU):** Peak `4.792 GiB` in `753.2 s` (`0` DA FP, `0` expression FP, `0` temp files).
- **Unequal-cell & connected-depth stress proofs:** Healthy Kong `5×50 vs 5×500` cells/donor (`20` seeds, `test_intrinsic=True`): `0/20` DA FP, `1/20 (5.0%)` expression FP; `3× depth + 20× cells` (`40` seeds): `0/40` DA FP, `2/40 (5.0%)` expression FP, `0/40` gene FP; connected `3×` depth nulls across `2.5–6.0σ` (`40` seeds): `0/40 (0.0%)` DA FP; unreplenished upstream `QC >= 500` Scanpy PCA (`5` seeds): `0/5 (0.0%)` DA FP (while the synthetic post-QC replenished fixture that refills truncated clusters back to 250 cells remains `5/5` because post-QC replenishment is statistically indistinguishable from true upstream QC truncation).
- **Honest identifiability limits & trade-offs:** (1) On compositional proportions alone, an `80–90%` continuum versus small shifted islands is dual to a `>50%` expanding majority (`Wilk 0.9597` AUROC); `v0.19.0` preserves the two-walker spectral reference gauge and emits an explicit `UserWarning` plus `result.alt_reference_lfc_shift` (`10/10` on divergent synthetic mixtures). (2) On mouse muscle `>50%` majority shift, AUROC drops from `0.9784` to `0.5069` (pulling 6-regime mean AUPRC `0.8290 -> 0.8219` and 6-regime AUROC `0.8985 -> 0.8763`, while 39-run mean F1 rises `0.6506 -> 0.6712` and `7/8` real-cohort 5-seed stabilities improve). (3) When 8 of 10 background clusters have `sd = 1.0` donor noise, unbiased NB2 offsets remain at `0/5` recall to preserve null calibration. (4) Short real cohorts (`Wilk`/`Kong`/`TMS` single-run) and `Perez 1.26M` backed (`2646.6 -> 2757.4 s`) run slower due to `apart()` and continuous Welch–Satterthwaite calculations, while `10D 600k` uniform ball (`255.9 -> 139.9 s`, `1.83×`) and `500k` backed `3×` depth (`171.1 -> 102.0 s`, `1.68×`, `-962 MB` RAM) run substantially faster.

## What's new in v0.18.0

Fulcrum v0.18.0 removes the discrete alignment dendrogram cut that amplified seed jitter, smooths per-look depth noise with `STATES = 4`, and trims transient PCA-only forest memory while keeping v0.17.0's 32-tree accuracy, hard 8 GiB 1.26M survival, and exact NVIDIA CUDA parity.

- **Leaf-level donor alignment cuts 5-seed abundance flips 4.3–8.4x (`align.py`):** Removing the discrete Ward dendrogram cut (`macro()`) inside `one_pass()` eliminates a 13.3x donor-mean jitter amplification across seeds. On paired 5-seed Wilk 44k runs with verified integer UMI counts, abundance call flips drop from 29.36% to 3.51% (unscaled PCA, 8.4x cut; 30.36% to 3.55% in the standard suite) and from 9.34% to 2.18% (scaled PCA, 4.3x cut), while scaled Wilk expression flips drop from 4.62% to 2.23% and Kong 46k expression flips fall from 13.29% to 10.44%.
- **Smooth per-look depth noise & `STATES = 4` eliminate Wilk thinned-null expression false alarms (`depth.py`, `api.py`):** Dropping the 2-digit rounding on `hidden` and the look-0 noise cache and doubling expression looks (`STATES = 2` to 4) cuts 3x-thinned Seq-Well Wilk false expression runs from 6 of 50 (12.0%) to 0 of 50 (0.0%) and Kong from 2 of 50 (4.0%) to 1 of 50 (2.0%), keeping combined false alarms across all 100 true-UMI thinned dealings at 2 of 100 abundance (2.0%) and 1 of 100 expression (1.0%).
- **Leaner peak RAM at 250k–1M cells (`forest.py`):** In-place `Look.at` centering and chunked single-look `Forest.plant` cut peak `VmHWM` on 1M 4-group PCA-only omnibus fits from 1.498 to 1.325 GiB (-177 MB, 0 FP), 250k PCA-only from 702.2 to 670.3 MB (-32 MB, 0 FP), backed Wilk 44k from 1.538 to 1.437 GiB (-103 MB), and backed 500k from 2.273 to 2.084 GiB (-189 MB, 0 FP), while synthetic 1.26M (1.01B nonzeros) still finishes inside a hard 8 GiB cap at 6.78 GiB with zero swap and zero temporary files.
- **Full accuracy parity & clean invariants (`_packed.py`, `abundance.py`):** Six-regime real-cohort mean AUPRC holds at 0.8290 (vs 0.8288 in v0.17.0; within-lineage gradient 0.6937 to 0.6974, real-donor R7 null holds at 1 of 12 (Kong seed 704, 220 cells; 0 of 4 Wilk and 0 of 4 mouse), Dann 25k exact 0.9319 AUPRC / 0.8428 F1 / 23 max flips), `CompactCSR` now supports negative array indexing, `abundance.side_scatter` guards zero-residual denominators, and NVIDIA L4 CUDA preserves 0.0 max DA/state FDR difference across 55.2k cells.

![Fulcrum v0.18.0 multi-cohort stability, thinned-null calibration, and memory summary](figures/fig8_v0180_stability.png)

### v0.18.0 Stability, Null Calibration & Memory Summary (vs v0.17.0; Same-Machine Paired Except 1.26M)

| Benchmark (Google Spot 4-vCPU `cap_memory=True`, verified integer counts) | v0.17.0 | v0.18.0 | Notes |
|---|---:|---:|---|
| Wilk 44k unscaled 5-seed DA flip share (paired) | 0.293643 | 0.035129 | 8.4x cut (standard suite 0.303616 to 0.035531) |
| Wilk 44k scaled(10) 5-seed DA flip share (paired) | 0.093357 | 0.021824 | 4.3x cut; expression 0.046198 to 0.022338 |
| Kong 46k 5-seed expression flip share (paired) | 0.132934 | 0.104368 | DA 0.038437 to 0.054261 |
| Wilk 50 true-UMI 3x thinned expression FP runs | 6 | 0 | 12.0% to 0.0%; abundance stays 1 of 50 (2.0%) |
| Kong 50 true-UMI 3x thinned expression FP runs | 2 | 1 | 4.0% to 2.0%; abundance stays 1 of 50 (2.0%) |
| Real-donor R7 null FP runs (of 12) | 1 | 1 | 50 real-donor perms stay 2 DA, 1 state |
| Six-regime real-cohort mean AUPRC | 0.8288 | 0.8290 | Within-lineage gradient 0.6937 to 0.6974 |
| Dann 25k embryo AUPRC | 0.9319 | 0.9319 | F1 0.8428; 5-seed max flips 23 |
| 1M 4-group PCA-only omnibus peak RAM (GiB) | 1.498 | 1.325 | -177 MB, 0 false positives (wall 8.53 to 9.23 s) |
| 250k 2-group PCA-only peak RAM (MB) | 702.20 | 670.27 | -32 MB, 0 false positives (wall 2.34 to 2.43 s) |
| Wilk 44k backed peak RAM (GiB) | 1.538 | 1.437 | -103 MB (wall 110.50 to 144.99 s) |
| Kong 46k backed wall time (s) | 87.71 | 77.74 | 1.13x faster single-run (within inter-machine spread; peak RAM 1.498 to 1.703 GiB) |
| 500k backed (3x depth) peak RAM (GiB) | 2.273 | 2.084 | -189 MB single-run (within inter-machine spread), 0 FP (wall 180.11 to 200.21 s) |
| Synthetic 1.26M (1.01B nnz), hard 8 GiB cap peak RAM (GiB) | 6.650 | 6.776 | Separate 8-vCPU Spot machines, 0 swap, 0 temp files; wall 792.2 to 1,232.5 s (+56%) |

**Honest v0.18.0 trade-offs & test coverage:**
- While leaf-level alignment cuts unscaled Wilk DA flips 8.4x (29.36% to 3.51%), scaled Wilk DA 4.3x (9.34% to 2.18%), scaled Wilk expression 2.1x (4.62% to 2.23%), and Kong expression (13.29% to 10.44%), paired unscaled Wilk expression flips rise from 4.85% to 9.69% (standard suite 5.93% to 6.68%), Kong DA flips rise from 3.84% to 5.43%, and embed-only Wilk DA flips rise from 1.84% to 4.85% (still below 5%).
- Doubling expression looks (`STATES = 2` to 4) adds 11%–34% wall time on same-machine raw-count pairs (Wilk 110.5 to 145.0 s backed / 96.8 to 129.7 s in-memory, TMS 42.9 to 49.5 s backed / 38.7 to 47.8 s in-memory, 500k 180.1 to 200.2 s) and +56% on separate-machine 1.26M hard-8 GiB (792.2 to 1,232.5 s; peak RAM 6.65 to 6.78 GiB), plus +0.20 GiB on Kong backed (1.498 to 1.703 GiB; single-run Kong backed speed and 500k backed RAM deltas lie within inter-machine v0.17.0 spread, while 1M PCA-only, 250k PCA-only, and Wilk backed RAM cuts exceed it). On rare-population AUPRC, the 6-regime shift is 0.6598 to 0.6574 (F1 0.5820 to 0.5757; offset by within-lineage gradient 0.6937 to 0.6974, raising 6-regime mean 0.8288 to 0.8290).
- Full verification: 239 passed, 2 skipped (CUDA), 0 failed (241 collected) on CPU without PyTorch across 10 test files (with Part 1 of `test_depth_preserving_poisson_and_rising_depth_nulls` expanded from 5 seeds at <=1/5 [20%] to 25 seeds at <=3/25 DA/gene and <=4/25 state [16%]; over 50 seeds v0.17.0 gets 4/50, v0.18.0 gets 5/50, and `align="none"` gets 4/50, while seeds 0–4 alone hit 2/5 on both v0.18.0 and `align="none"`); 4 of 4 new regression tests fail on v0.17.0 and pass on v0.18.0; 36 passed, 0 failed on NVIDIA L4 CUDA with 0.0 max DA/state FDR difference across 55.2k cells.

## What's new in v0.17.0

Fulcrum v0.17.0 rebuilds the manifold partitioning, donor alignment, abundance inference, and neighbor-spill expression stack into a 32-tree multi-scale forest while keeping v0.16.0's zero-disk `CompactCSR` memory engine and exact NVIDIA CUDA parity.

- **32-tree multi-scale forest & two-walker reference gauge (`trees.py`, `align.py`, `forest.py`, `gauge.py`):** Replaces the single-tree + WFR pipeline with a deterministic content-seeded 32-tree forest, streaming block alignment (`bring_together`), and a two-walker collision heat trace (`walkers=2`). Across six biological regimes on real donor cohorts, mean AUPRC climbs from 0.7758 to 0.8288, overall F1 jumps from 0.4126 to 0.6515, rare-population AUPRC rises from 0.5287 to 0.6598, and majority-shift (>50% of cells) AUROC rises from 0.3388 to 0.6474.
- **Calibrated small-arm & heteroscedastic abundance inference (`abundance.py`):** Four-scale empirical-Bayes abundance scoring paired with contrast-weighted variance completion, Ridge-deconvolved positive side-scatter, and singleton-arm abstention whenever p_min_attainable > alpha (e.g., 1-vs-15, while 1-vs-19+ runs under equal-variance assumptions matching v0.16.0) holds equal-variance 3-vs-30 false positives at 0.0508 (61 of 1,200 runs), singleton 1-vs-15 at 0 of 200, heteroscedastic 3-vs-12 at 0.0300, and pure-Multinomial nulls at 0 of 100 while unlocking calibrated 3-vs-3 calling (F1 0.0000 to 0.8695).
- **Exact content-canonical invariance & neighbor-spill cure (`api.py`, `hierarchy.py`, `expression.py`, `depth.py`):** Content-canonical cell ordering (`_by_content`), second-order Shanks log-count variance, and three-part bystander spill reduction (9 of 60 synthetic 6-vs-6 runs >5% spill at 97.8% target recall, 3 of 40 null runs) eliminate degenerate rotation flips (17 of 20 to 0 of 20) and achieves exact 0.0 cell-shuffle FDR parity on 3x-thinned Wilk raw UMI counts (0 DA and 0 state flips, 0.0 max FDR diff vs 2.16e-5 in v0.16.0).
- **Zero-copy on-the-fly thinning & faster 1.26M atlas runs (`_packed.py`, `depth.py`, CUDA):** `ThinnedView` streams depth-equalized counts directly from `CompactCSR` with zero duplicate count buffers, finishing a 1.26M-cell (1.01B nonzeros) backed fit inside a hard 8 GiB memory limit at 6.65 GiB with zero temporary files, speeding up real Perez 2022 1.26M backed fits from 36.6 to 31.8 min (2198.1 to 1910.9 s) and in-memory fits to 23.7 min (1420.9 s) with bit-identical backed-vs-in-memory SHA-256 outputs (8,406 DE genes), and preserving 0.0 CPU-vs-CUDA FDR parity on NVIDIA L4.

![Fulcrum v0.17.0 multi-scale forest, null calibration, and 1.26M-cell scaling summary](figures/fig7_v0170_forest.png)

### v0.17.0 Accuracy, Null Calibration & Scaling Summary (vs v0.16.0)

| Benchmark (Google Spot 4-vCPU `cap_memory=True`) | v0.16.0 | v0.17.0 | Notes |
|---|---:|---:|---|
| Six-regime real-cohort mean AUPRC | 0.7758 | 0.8288 | Overall F1 0.4126 to 0.6515 |
| Rare population AUPRC | 0.5287 | 0.6598 | F1 0.4701 to 0.5820 |
| Global continuous gradient AUPRC | 0.8239 | 0.8483 | Within-lineage AUPRC 0.6919 to 0.6937 |
| Small 3-vs-3 donor design F1 | 0.0000 | 0.8695 | AUPRC 0.9592 to 0.9741 |
| Majority shift (>50% cells) AUROC | 0.3388 | 0.6474 | AUPRC 0.6933 to 0.8222 |
| Dann 25k embryo AUPRC | 0.9110 | 0.9319 | F1 0.7979 to 0.8428; 5-seed max flips 26 to 23 |
| Real-donor R7 null false-positive runs (of 12) | 3 | 1 | 50 real-donor perms: 2 DA, 1 state |
| Equal-variance 3-vs-30 null FPR (1,200 runs) | 0.0483 | 0.0508 | Nominal alpha 0.05; 1-vs-15 abstains 0 of 200 |
| Heteroscedastic 3-vs-12 null FPR (300 runs) | 0.0667 | 0.0300 | 4-vs-12 FPR 0.0850 to 0.0567 |
| Degenerate O(K) rotation flips (of 20 seeds) | 17 | 0 | 3x-thinned Wilk cell-shuffle: 0 DA, 0 state flips |
| Wilk 44k backed wall time (s) | 209.09 | 225.23 | Peak RAM 2.008 to 1.544 GiB (in-memory wall 217.86 to 185.00 s) |
| Kong 46k backed wall time (s) | 88.01 | 87.37 | Peak RAM 1.502 to 1.804 GiB |
| TMS 3.9k Smart-seq2 backed wall time (s) | 27.66 | 40.17 | Peak RAM 1.185 to 1.125 GiB |
| 1M-cell embed-only null peak RAM (GiB) | 0.950 | 1.567 | 0 false positives; wall 7.32 to 33.96 s |

| 1.26M-Cell Atlas Benchmark (Separate Hardware Blocks) | v0.16.0 | v0.17.0 | Notes |
|---|---:|---:|---|
| Synthetic 1.26M (1.01B nnz), hard 8 GiB cap peak RAM (GiB) | 6.870 | 6.650 | 8-vCPU Spot, 0 swap, 0 temp files; wall 792.2 s |
| Real Perez 2022 1.26M backed fit time (s) | 2198.1 | 1910.9 | 16-CPU Modal; 1.15x faster, bit-exact match with in-memory (8,406 DE genes) |
| Real Perez 2022 1.26M backed peak RAM (GiB) | 8.938 | 11.117 | 16-CPU Modal, 0 temp files (vs 28.33 GiB in-memory) |
| Real Perez 2022 1.26M in-memory fit time (s) | 1691.4 | 1420.9 | 16-CPU Modal; 1.19x faster fit-to-fit (28.2 to 23.7 min) |

**Honest v0.17.0 trade-offs & test coverage:**
- On scaled-PCA Wilk 44k with raw counts, five-seed call flips rise from 12.93% to 30.36% for DA (0.42% to 5.93% for state) because a large borderline NK/CD8 population sits near p = 0.05 across random thinning draws; embed-only Wilk flips are 0.13% to 1.84% and Dann 25k max flips fall from 26 to 23.
- Across 100 synthetic 3x-thinned 10-donor real-cell null dealings with recomputed PCA, Kong stays calibrated at 1 of 50 DA (2.0%) and 2 of 50 state (4.0%; the single fixed-seed 10-donor Kong split still calls 3,747 of 15,170 cells vs 3,808 in v0.16.0), and Seq-Well Wilk on verified integer UMI counts stays calibrated at 1 of 50 DA (2.0%) while calling 6 of 50 state (12.0%) under aggressive 3x thinning. On majority-shift (>50% cells), Kong's two runs remain inverted (2 of 6 runs below 0.5 AUROC vs 4 of 6 in v0.16.0).
- Peak RAM on 16-CPU backed Perez rises from 8.94 to 11.12 GiB (still 2.55x below in-memory with zero temp files) while backed fit time drops 13%, and 1M embed-only RAM rises from 0.95 to 1.57 GiB for the 32-tree forest.
- Full verification: 235 passed, 2 skipped (CUDA), 0 failed (237 collected) on CPU without PyTorch across 9 test files; 19 passed, 0 failed on NVIDIA L4 CUDA with 0.0 max DA/state FDR difference across 55.2k cells.

## What's new in v0.16.0

- **Zero-disk 1-byte `CompactCSR` & single-pass backed HDF5 ingest (`_packed.py`, `api.py`):** Packs positive integer UMI counts 1–8 and their column gaps losslessly into 1 byte per nonzero in flat in-memory NumPy arrays, with typed escape arrays for larger counts. Runs with zero temporary files, zero `mmap`, and 100% portability across Linux, macOS, and Windows while reading backed `.h5ad` files (`backed="r"`) in a single pass.
- **3.45–5.85× lower peak RAM at 1.26 million cells — finishes inside a hard 8 GiB limit:** On real Perez 2022 1.26M (16 physical CPU cores on separate Modal containers, 1.00B nonzeros, 901 leaves), backed mode cuts peak `VmHWM` **31.71 → 9.20 GiB** (**3.45×** less RAM vs v0.15.0 in-memory; 42.9 min, zero temp files) while in-memory mode drops **31.71 → 26.42 GiB** (**1.20×** less RAM; 31.9 → 29.0 min), matching identically on all **7,836** distinct DE genes (100.0% state, 71.68% DA; full float SHA differs across separate containers; the earlier v0.15.0 note's 10,238 counted gene-community rows rather than distinct genes). On 8 virtual CPUs (Spot), synthetic 1.26M drops **38.64 → 6.60 GiB** (**5.85×**) and **finishes inside a hard 8 GiB cgroup limit with 0 swap and 0 temp files at 6.87 GiB** (v0.15.0 was not run under the 8 GiB limit; it used 38.64 GiB unconstrained).
- **Non-materializing depth equalization & windowed expression (`depth.py`, `expression.py`):** Eliminates the `+15 GiB` `reduceat` copy spike and discarded calibration buffers, streams `States.table()` in `<= 2^21`-nonzero windows, memory-budgets concurrent dense-table pools, and cuts peak RAM **2.2–2.7×** across 500k, Wilk 44k, and Kong 46k while speeding up 500k in-memory **1.7–2.7×** (53.9 s vs 145.4 s paired, 93–152 s across v0.15.0 repeats) and Kong in-memory **1.40×** (100.4 → 71.9 s).
- **Bit-exact parity in 7 of 8 cohorts & honest trades:** Matches v0.15.0 bit-for-bit (identical SHA-256) across all 7 paired Spot cohorts (3.9k–1.26M cells), all 1,365 numerical values across 7 open verification suites (0 diffs), and 55.2k CPU==CUDA parity (0 flips, 30/30 genes; 230 passed / 4 skipped CUDA CPU tests and 27/27 L4 CUDA tests pass); on Perez 1.26M across 3 separate containers, all 7,836 DE genes, 901 leaves, 71.68% DA, and 100.0% state match identically while full float SHA differs slightly. Honest trades: backed 1-byte unpacking adds 9%–34% wall time on 1.26M backed runs (and small single-run backed differences on Kang 58.6 → 64.0 s and Wilk 94.4 → 94.8 s) in exchange for 3.45–5.85× less RAM, and Smart-seq2 mouse muscle (`TMS 3.9k`, where 72% of counts exceed 8 and hit the escape arrays) uses slightly more RAM (1.11 → 1.33 GiB backed; 1.16 → 1.35 GiB in-mem) and time (17.4 → 23.3 s in-mem, 20.8 → 22.5 s backed).

![Fulcrum v0.16.0 zero-disk memory and parity summary](figures/fig6_v0160_memory.png)

### Zero-disk memory & wall-clock scaling (v0.15.0 vs v0.16.0, identical hardware per block)

| Cohort & hardware block | Mode | v0.15.0 Peak RAM | v0.16.0 Peak RAM | v0.15.0 Wall | v0.16.0 Wall | Output parity |
|---|---|---:|---:|---:|---:|---|
| Real Perez 2022 1.26M backed (16 CPU cores, separate containers) | backed vs v0.15.0 in-mem | 31.71 GiB | **9.20 GiB** | 1914.62 s | 2574.87 s | Same 7,836 DE genes* |
| Real Perez 2022 1.26M in-memory (16 CPU cores, separate containers) | in-memory CSR | 31.71 GiB | **26.42 GiB** | 1914.62 s | **1737.42 s** | Same 7,836 DE genes* |
| 1.26M 10x-clustered 60 GiB (8 vCPU Spot, 1.01B nnz) | backed (`"r"`) | 38.64 GiB | **6.60 GiB** | 600.80 s | 657.39 s | 100% bit-exact SHA |
| 1.26M 10x-clustered hard 8 GiB cap (8 vCPU Spot, 0 swap) | backed (`"r"`) | not run (38.64 GiB no limit) | **6.87 GiB** | not run | 697.00 s | Finished inside 8 GiB |
| 1.26M unclustered worst-case (8 vCPU Spot, 60 GiB) | backed (`"r"`) | 39.21 GiB | **7.99 GiB** | 596.65 s | 719.19 s | 100% bit-exact SHA |
| 500k cells (8 vCPU Spot, 150M nnz, 3× depth) | backed / in-mem | 7.64 / 7.68 GiB | **3.01** / **3.59 GiB** | 69.52 / 145.43 s | **64.49** / **53.90 s** | 100% bit-exact SHA |
| Wilk 2020 PBMC 44k (4 vCPU Spot, refitted PCA) | backed / in-mem | 4.80 / 4.79 GiB | **2.16** / **1.82 GiB** | 94.35 / 103.36 s | 94.78 / **97.43 s** | 100% bit-exact SHA |
| Kong 2023 IBD 46k (4 vCPU Spot, refitted PCA) | backed / in-mem | 4.11 / 4.53 GiB | **1.55** / **2.56 GiB** | 88.68 / 100.35 s | **76.00** / **71.93 s** | 100% bit-exact SHA |
| Kang 2018 PBMC 25k (4 vCPU Spot) | backed / in-mem | 1.29 / 1.26 GiB | **1.08** / **1.05 GiB** | 58.59 / 64.23 s | 64.01 / **61.93 s** | 100% bit-exact SHA |
| TMS 3.9k Smart-seq2 (4 vCPU Spot, 72% counts > 8) | backed / in-mem | 1.11 / 1.16 GiB | 1.33 / 1.35 GiB | 20.77 / 17.39 s | 22.45 / 23.27 s | 100% bit-exact SHA |

*On Perez 2022 1.26M across 3 separate containers, v0.15.0 was run in-memory only; all 3 runs matched identically on 7,836 distinct DE genes, 901 leaves, 71.68% DA, and 100.0% state while full float SHA differed slightly. All Spot rows are single-run paired measurements (earlier v0.15.0 repeats varied 0.64–1.49× in wall time).*

<details><summary>Earlier releases (v0.15.0 – v0.7.0)</summary>

### What's new in v0.15.0

- **Deterministic Fixed-Tree `T_0` exchangeable looks (`quantize.py`, `api.py`):** Builds one deterministic label-blind quantization tree `T_0` and streams each equal-depth look onto `T_0` via `reproject_onto_manifold()` (bit-exact on CPU and CUDA). Cuts 5-seed with-counts abundance flip rates **1.8–6×** on 4 of 5 tested cohorts — Stephenson 2021 (59,873 cells: 6.49% → **1.09%**), Kang 2018 (L4: 21.1% → **3.49%**; 4-CPU Spot: 19.8% → **3.00%**), Hagai 2018 (24.2% → **8.26%**), and Wilk 2020 refitted PCA (26.3% → **15.0%**) — while speeding two-group raw-count runs **1.1–2.1×** (Wilk on its published PCA rose 51.5% → 64.0% DA and 3.1% → 28.4% state).
- **Multi-group (`q >= 2`) equal-depth protection (`depth.py`, `api.py`):** Extends equal-depth and equal-cell-count matching to arbitrary multi-group (`q >= 1`) designs via scale-normalized, `GL(q)`-invariant orthogonal subspace coupling, eliminating 3-group unequal-depth false alarms from **24/24** (44,373 cells in v0.14.0) to **0/24** (**0** cells) on both `(1×, 1×, 3×)` and `(1×, 2×, 4×)` recomputed-PCA nulls (and 1/20 = 5.0% nominal DA, 0/20 state on paired 5-vs-5 Kong 2-group 3× splits).
- **Unified Smyth-EB multi-scale Wakefield ranking (`multires.py`):** Unifies `rank()` with `doubt()` using Smyth EB variance moderation and a 4-scale Wakefield mixture (keeping `da_lfc` unbiased via single inclusion probability inside `resolution_posterior()`), lifting subtle within-lineage continuous gradients **+3.73 pp** AUPRC (0.2786 → **0.3159**) and **+3.48 pp** AUROC (0.6763 → **0.7111**), and open-mirror `R3` gradients **+3.4 pp** mean AUPRC across Wilk (+6.6 pp), Kong (+2.4 pp), and TMS (+1.2 pp) while holding Dann 25k parity (**0.9110** AUPRC / **0.9901** AUROC).
- **Stronger thinned & small-population expression recovery (`expression.py`):** Downcasts `int64` CSR column indices to `int32` (never mutating caller matrices) and runs Perez 1.26M with counts in **32.0 min / 32.2 GB** on 16 CPU cores (**10,238** DE genes, 100% state; separate container from v0.14.0's 35.9 min / 33.6 GB; v0.13.0 took 19.9 min on v0.15.0's container and 13.1 min on an earlier container, so container speed differences can exceed the 3.9 min gap). Across 24 unseen cohorts, thinned+halved recall rises 41.1% → **43.2%** (7,992 → **8,428** right genes), fiftieth-of-cells recall rises 25.2% → **29.7%**, and outside-type call share improves 17.3% → **16.4%** mean (18.3% → **17.2%** pooled).

![Fulcrum v0.15.0 frontier summary](figures/fig5_v0150_frontier.png)



### What's new in v0.14.0

- **Equal sequencing depth and cell counts (`depth.py`, `looks.py`):** When raw counts are given and one group is deeper or has more cells per donor, Fulcrum thins surplus molecules/cells across 4 looks and projects thinned cells back into your embedding via a learned map.
- **Depth-confounded false alarms cut 4–43×:** On Kang 3× UMI thinning + refit PCA with counts, false DA runs drop 62 → **6/70** (59 → **5/70** on our paired CPU suite); across 4 open cohorts (≥ 10 donors, recomputed Scanpy PCA) false calls drop **5,170 DA + 225 state → 0 DA + 0 state**; across 24 unseen cohorts 23 → **1/48** DA & 8 → **2/48** state; across 2,240 unequal-arm runs 1,580 → **51** DA (2.3%) & 1,927 → **45** state (2.0%).
- **Hierarchical expression testing (`expression.py`):** Tests whole communities against donor-specific null expectations via exact permutation FWER; across 24 unseen cohorts lifts changed-cell recall 5% → **55%** (**19/24** cohorts) and matches oracle-cell-type edgeR on right genes (**31,581** vs 31,382) with **7.0×** fewer wrong genes (**900** vs 6,271).
- **Population-addressed genes & clinical leaps:** Names DE genes per changed population with community-level FDR (`res.states`, `res.state_community`, `res.state_doubt`). Recovers **2,478–3,448** genes on Smillie 88 biopsies (up from 0–1 across all 4 PCA embeddings), **3,934–4,129** on Kang, and **10,329** on 1.26M Perez.
- **Label-free invariance & cleanup:** Renaming samples, `block_key` values, or Kang patient factors gives **0** DA & **0** state flips (**0.00000** max FDR drift on GPU, ≤ 0.00002 across hosts; vs 53 state flips in v0.13.0). Deletes 1,212 lines of dead legacy code, upgrades `argsort` to `kind="stable"`, fixes `n_draws_capped` & omnibus `lfc_raw_log2 = 0.0`, and cuts abundance-only Perez time 1.1–1.2×.
- **Honest cost & trades:** Passing raw counts takes **1.6–8.0×** longer across GPU cohorts in Figure 3C (e.g. Kang 21.6 s H200 → 138.1 s L4; Smillie 186–223 s → 329–361 s on L4; Perez 1.26M with counts: 35.9 vs 13.1 min and 33.6 vs 15.7 GB on 16 CPU cores). Stephenson recovered counts drop 4,255 → **1,655** genes (5-seed range 1,324–1,655) after equalizing Healthy's 26% deeper libraries (100% state).

### What's new in v0.13.0

- **Majority-guarded harmonic-depth leaves (`quantize.py`):** Uses a majority-guarded harmonic effective depth (`|S| > D/2`) and `n_eff_donor`-scaled mass floor so stray or deep-minority donors do not distort leaf resolution.
- **Multi-resolution inference + Webb-6 Wild Cluster Bootstrap (`multires.py`):** Unifies `q >= 1` ranking (`da_score`) and FWER calling (`da_sig`, `da_fdr`) via overlap communities, Smyth EB moderation, and unit-leverage completion, lifting 120 unseen scenarios +7.6 pp AUPRC and 2.19× F1.
- **Bounded large-scale VRAM/RAM & skewness-robust linear gene test (`intrinsic.py`):** Node-tiled GPU & zero-4D BLAS omnibus bound memory to 1.4–2.9 GiB at 2M cells × 1,000–2,000 donors.

### Earlier releases (v0.12.0 – v0.7.0)

- Full history in [CHANGELOG.md](CHANGELOG.md).

</details>

## Known issues (0.15.0)

- **Multi-look 5-seed variability on Wilk and border-cell bleed (border-cell spill reduced in v0.17.0; Wilk 5-seed DA flips cut 8.4x in v0.18.0 — see v0.18.0 trade-offs above):** Fixed-Tree `T_0` cuts 5-seed abundance flips 1.8–6× on Stephenson (1.09%), Kang (3.49% L4 / 3.00% Spot), Hagai (8.26%), and Wilk refitted PCA (15.0% all-cells / 12.93% max-pair), while Wilk on its published 7-donor PCA rose from 51.5% to 64.0% DA and 3.1% to 28.4% state flips (expression flips stay 0.09–0.31% on Kang/Stephenson and 37.0% on Hagai). Because whole communities are called, 16.4% mean (17.2% pooled) of called cells in unseen-cohort studies lie outside the perturbed cell type (21.2% with 4 against 4 donors).
- **Rare-cell ranking tradeoff & 3-group wall time (rare-cell ranking addressed in v0.17.0; 3-group wall time from v0.15.0 — see v0.17.0 trade-offs above):** Unifying `rank()` with Smyth EB + 4-scale Wakefield lifts subtle within-lineage gradients (+3.7 pp AUPRC; +3.4 pp open-mirror `R3`) while trading off rare-cell and global-gradient ranking on small cohorts (Wilk+Kong −2.9/−2.6 pp; mouse muscle −8.8 pp rare / −8.7 pp global over 2 runs each). Three-group (`q >= 2`) depth-equalized fits take 4–5× longer (8.5–10.2 s → 38.7–51.9 s on 4 CPU cores) because v0.15.0 now runs 4-look thinning for `q >= 2`.
- **Multi-DOF expression fallback & non-count inputs:** Contrasts with `q >= 2` degrees of freedom equalize sequencing depth and cell counts for abundance (0/24 false calls on 3-group depth nulls), while expression testing for `q >= 2` and non-count inputs (`allow_non_count=True`) still uses the v0.13.0 linear expression test (`HallPooled`, which assumes shared-direction arm skewness).
- **Small cohorts & heavy-tailed donor variance:** Exact two-sided permutations abstain at α = 0.05 for 3 vs 3 donors (`p_min = 0.10`), and severe 3× unequal-arm donor variance still yields ~7–8% DA false calls (vs 5% nominal). Wilk+Kong 100 perms sit at 6/100 DA, 4/100 state, 4/100 gene (50 paired Spot perms at 4/50 DA, 1/50 state, 1/50 gene).

## Why Fulcrum?

- **Clusters hide biology.** Cluster-based pseudobulk (DESeq2/edgeR, scCODA) misses sub-cluster rare states, continuous gradients, and transitional cells.
- **Neighborhood DA breaks under closure.** On the 5× expansion fixture (50% → 83.3%), Milo and CNA falsely call 98.6–99.5% of unchanged cells depleted while Fulcrum calls **0.104%** across 5 seeds (v0.14.0 archive; 1.2% mean across 10 seeds on v0.16.0, and warns via `alt_reference_lfc_shift` when > 50% expands).
- **Abundance, depth, and expression get conflated.** Fulcrum equalizes depth when counts are given and separates abundance shifts from intrinsic expression changes with per-population gene attribution.

## How it works

1. **Equalize sequencing depth and cell numbers (`depth.py`, `_packed.py`, `looks.py`).** When raw counts are given and one group is deeper or has more cells per donor than chance, surplus molecules and cells are thinned across 8 van der Corput looks via zero-copy `ThinnedView` on `CompactCSR` and mapped into your embedding by a learned log-count projection with second-order Shanks noise correction.
2. **Build a 32-tree multi-scale forest (`trees.py`, `forest.py`).** Cells partition recursively along exact top-3 covariance eigenvectors (`np.linalg.eigh`) via 64-bin Schwarz-BIC histogram EM across 32 randomized multi-scale trees seeded from canonicalized cell content (`_by_content`).
3. **Align donor shifts (`align.py`, `forest.py`).** With `align="auto"`, `bring_together` streams 65,536-cell blocks through multi-pass donor-to-reference alignment using label-blind guide trees, without distorting true biological populations.
4. **Anchor the composition (`gauge.py`).** Two-walker collision heat-trace spectral weights (`walkers=2`) favor leaves that are geometrically distinct and replicated across donors, so an expanding population cannot shift the baseline of unchanged ones:

$$
\tilde{v}_m \propto \left(1 - e^{-N_{\text{eff}} \omega_m}\right) \frac{D_{\text{eff}}(m)}{D} \left(e^{-2 \tau_{\text{comp}} L}\right)_{mm}
$$

5. **Multi-resolution empirical-Bayes donor testing (`abundance.py`, `hierarchy.py`, `glmm.py`).** Four-scale empirical-Bayes abundance scoring across all 32 trees combines contrast-weighted variance completion, Ridge-deconvolved positive side-scatter, Smyth variance moderation, and a Webb-6 wild cluster bootstrap with singleton-arm abstention when `p_min_attainable > alpha`.
6. **Hierarchical expression testing (`expression.py`, `hierarchy.py`).** For every leaf and community across 4 expression looks, donors are compared against their cell-mix expectation using surest-child spread flooring, leave-one-out tail medians (`of_others`), and dual-partition FWER (`as_first`) against donor-label permutations to control family-wise error at 5%.
7. **Population-addressed genes (`expression.py`).** Each called community estimates its fraction of changed genes by maximum likelihood, assigns each gene to its highest-odds community, and computes community-level permutation FDR.

[docs/DEPTH_AND_EXPRESSION.md](docs/DEPTH_AND_EXPRESSION.md) walks through steps 1, 6, and 7 in full detail.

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
    block_key=None,             # pass "patient_id" when multiple biopsies/timepoints share a patient
    use_rep="X_pca",            # or "X_scVI", etc.
    layer="counts",             # raw counts (default: adata.X); also enables depth equalization
    test_intrinsic=True,        # changes of expression and per-population changed genes
    align="auto",               # streaming multi-pass donor alignment ("none" to disable)
    device="auto",              # auto-uses CUDA GPU on large cohorts, CPU otherwise
)

print(f"DA sig: {res.da_sig.mean():.1%}")
print(res.leaf_table.head())     # Leaf-level DA & state-shift statistics
if res.state_sig is not None:    # None if non-count X skipped by default guard
    print(f"State sig: {res.state_sig.mean():.1%}")
    print(res.states.communities)    # which populations changed, and how surely
    print(res.gene_table(top_n=20))  # top genes of every changed population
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

All v0.15.0 tests pass (**228/228** on L4 CUDA; **224 passed, 4 skipped, 0 failed** on CPU without PyTorch), with bit-exact **0.0** CUDA-vs-CPU parity on 55,200 cells with a 3× depth gap, `align="auto"`, and `test_intrinsic=True` (30 == 30 DE genes at FDR ≤ 0.05) and exact 3-way `int32 == float32 == float64` parity on Hagai (20,617 DA, 44,475 state, 1,546 genes).

### Multi-group depth nulls, 5-seed stability, and continuous gradients (paired Google Spot, v0.15.0 vs v0.14.0)

All rows below were measured head-to-head on identical 4-CPU Google Spot workers (kept separate from Modal GPU/16-CPU runs below):

| Benchmark (paired 4-CPU Spot) | v0.14.0 | v0.15.0 |
|---|---:|---:|
| 3-group depth gap (1x, 1x, 3x) | 12/12 (18,203 cells) | **0**/12 (0 cells) |
| 3-group depth gap (1x, 2x, 4x) | 12/12 (26,170 cells) | **0**/12 (0 cells) |
| Three times fewer, Kong 20 splits | 0/20 | **1**/20 (5.0% nominal; 0/20 state) |
| Kang 25k 5-seed DA flip (all cells) | 0.1977 | **0.0300** (pair disagree 0.0676) |
| Wilk 44k PCA 5-seed DA flip (all cells) | 0.2629 | **0.1498** (228.3 s → 155.9 s) |
| Wilk 44k PCA 5-seed DA max-pair flip | 0.2969 | **0.1293** (13,279 → 5,781 cells) |
| Subtle within-lineage gradient AUPRC | 0.2786 | **0.3159** (AUROC 0.6763 → 0.7111) |
| Zero-net within-lineage gradient AUPRC | 0.5938 | **0.6241** (AUROC 0.8971 → 0.9005) |
| Open-mirror R3 gradient AUPRC (3 cohorts) | 0.6582 | **0.6919** (Wilk +6.6 pp, Kong +2.4 pp, TMS +1.2 pp) |
| Dann 25k AUPRC | 0.9114 | **0.9110** (AUROC 0.9901, fit 17.3 s → 12.3 s) |

### One group is sequenced less deeply

Nothing differs between groups except depth or cell count (1-DOF contrasts, raw counts given to both versions). Observed false-call rates sit at or below 5% on nearly every suite (5.7% abundance / 2.9% expression on Kang 70 splits; 3.5% abundance / 0.0% expression on 12 real cohorts; 4.2% abundance / 2.1% expression on 24 unseen cohorts; 1.7% abundance / 0.0% expression on 3-size structureless runs).

| One group has | Data | Runs | Abundance, v0.14.0 | Abundance, v0.15.0 | Expression, v0.14.0 | Expression, v0.15.0 |
|---|---|---:|---:|---:|---:|---:|
| Three times fewer, PCA refit (Kang) | Kang 2018, all 70 splits | 70 | 5 | **4** | 4 | **2** |
| Three times fewer, 12 real cohorts | 12 development cohorts | 144 | 7 | **5** | 0 | **0** |
| Three times fewer, 24 unseen cohorts | 24 cohorts never used for expression | 48 | 1 | **2** | 2 | **1** |
| Three times fewer, structureless | simulated, one kind of cell only (3 sizes) | 60 | 0 | **1** | 1 | **0** |

![Unequal sequencing depth and changes of expression (v0.14.0 archive)](figures/fig4_depth_and_expression.png)

*Figure 4 shows the v0.14.0 depth-and-expression comparison against v0.13.0; updated v0.15.0 results are in Figure 5 above and the tables on this page.*

### Finding changes of expression

One annotated cell type is perturbed in half of the donors (up to 20 donors per study) across 24 cohorts whose expression was never used in development.

Fulcrum matches oracle-cell-type edgeR on right genes in the main halved-gene setting (**31,522** vs 31,382) while naming far fewer wrong genes across all five tested regimes (**919** vs 6,271, **6.8×** fewer; on thinned and 30%-drop regimes edgeR names more right genes at much higher false counts).

| Changed in one cell type | Studies | Cells found, v0.14.0 | Cells found, v0.15.0 | Right genes, v0.15.0 | Wrong genes, v0.15.0 | Right genes, edgeR | Wrong genes, edgeR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Halved, 10 vs 10 donors | 48 | 0.546 | **0.5417** | **31522** | **919** | 31,382 | 6,271 |
| Halved, 4 vs 4 donors | 24 | 0.362 | **0.3396** | **7632** | **404** | 7,419 | 2,204 |
| Halved + 3× depth gap | 24 | 0.411 | **0.4323** | **8428** | **252** | 11,717 | 3,811 |
| Reduced by 30% | 24 | 0.276 | **0.2629** | **2232** | **108** | 2,655 | 3,712 |
| Halved in a fiftieth of cells | 24 | 0.252 | **0.2973** | **862** | **60** | 925 | 3,653 |

- **Comparator notes:** edgeR is BH-corrected within each cell type (globally across all types: 18,884 right, 4,411 wrong in row 1); limma-voom within each type names 34,599 right and 10,126 wrong. v0.13.0 names 143 right genes in row 1 and ≤ 32 in rows 2–5.
- **Outside-type bleed & thinned recovery:** In v0.15.0, outside-type call share improves to 16.4% mean / 17.2% pooled in row 1 (21.2% at 4v4), and thinned+halved recall rises to 43.2% (8,428 right / 252 wrong genes).

**Donor scaling on Perez 2022** (400 cells/donor, 3 studies per regime per row):

| Donors | Planted genes (per 3-study regime) | Found, v0.15.0 (half) | Wrong share, v0.15.0 (half) | Found, v0.15.0 (−30%) | Wrong share, v0.15.0 (−30%) |
|---:|---:|---:|---:|---:|---:|
| 20 donors | 2,541 | **579** | 3.8% | **67** | 2.9% |
| 40 donors | 2,990 | **953** | 4.2% | **188** | 5.1% |
| 80 donors | 4,743 | **1,962** | 3.4% | **708** | 4.2% |
| 160 donors | 5,710 | **3,433** | 3.6% | **1,291** | 3.0% |
| 260 donors | 6,271 | **3,897** | 4.8% | **1,942** | 4.8% |

### Real cohorts, with counts

| Cohort | Samples | Cells changed, v0.14.0 | Cells changed, v0.15.0 | Genes, v0.14.0 | Genes, v0.15.0 |
|---|---:|---:|---:|---:|---:|
| Kang 2018, interferon β | 16 | 100% | **100%** | 3,934 | **4,093** |
| Hagai 2018, LPS, four species | 25 | 60% | **57%** | 1,511 | **1,546** |
| Smillie 2019, ulcerative colitis, four PCAs | 88 | 36–45% | **36–45%** | 2,478–3,448 | **2,478–3,448** |
| Stephenson 2021, COVID-19 | 113 | 100% | **99.5%** | 1,655 | **1,742** |
| Perez 2022 (lupus, 1.26M cells) | 274 | 100% | **100%** | 10,329 | **10238** |

With counts on 16 CPU cores, Perez 1.26M ran in **32.0 min / 32.2 GB** in v0.15.0 vs 35.9 min / 33.6 GB in v0.14.0 on separate containers (v0.13.0 took 19.9 min on v0.15.0's container and 13.1 min on an earlier container, so container speed differences can exceed the 3.9 min gap); on paired 4-CPU Google Spot, Kang takes 84.2 s (vs 85.7 s) and Wilk refitted PCA takes 155.9 s (vs 228.3 s). Paired L4 GPU runs are below.

### Multi-Cohort Abundance Parity (v0.14.0 baseline archive)

*These multi-cohort abundance-only baselines were recorded on v0.14.0 vs v0.13.0; for v0.15.0's updated Smyth-EB 4-scale Wakefield ranking across Dann 25k, Open Mirror, and within-lineage gradients, see the paired Google Spot table and Figure 5 above.*

- **120 unseen-seed 6-cohort scenarios (v0.14.0, `align="auto"`):** AUPRC 0.5027, AUROC 0.7660, F1 0.1330 (27 called, FDP 0.0215).
- **120 6-cohort development scenarios (v0.14.0, `align="auto"`):** AUPRC 0.4603, AUROC 0.7294, F1 0.1008 (30 called, FDP 0.0556).
- **90 Open Mirror scenarios (v0.14.0, 5 cohorts × 6 regimes + 40 R7 nulls):** Mean AUPRC 0.7700, AUROC 0.8450, F1 0.4621 (68 called, FDP 0.2327), with 0/20 R7a and 0/20 R7b nulls.
- **144 multi-cohort mirror scenarios (v0.14.0, `align="auto"`):** 0.7457 AUPRC, 0.8212 AUROC, 0.4353 F1 (106 called, FDP 0.2598).

### Calibration and compositional closure

![Calibration and compositional closure](figures/fig1_calibration_and_closure.png)

| Null / Invariance Test | Fulcrum Result |
|---|---|
| Kang 3× UMI thinning + refit PCA, raw counts given (70 splits, v0.15.0) | **4/70** DA (101.2 cells; v0.14.0: 5/70, 122.4), **2/70** state, **2/70** gene |
| Kang real-DA Poisson redraw (5 seeds) / Kong 10× Poisson redraw (v0.15.0) | **0/5** state & **0/5** gene; Kong **0/10** DA, **0/10** state, **0/10** gene |
| Kong 60 count-thinning runs (2×/5×, v0.15.0) | **0/60** state, **0/60** gene (v0.14.0: 2/60 state, 2/60 gene) |
| Real donor shuffles: Wilk 50 + Kong 50 (100 perms, v0.15.0) | **6/100** DA, **4/100** state, **4/100** gene (50 paired Spot perms: **4/50** DA, **1/50** state, **1/50** gene) |
| 3-group (`q = 2`) unequal-depth nulls on Kong (24 splits, v0.15.0) | **0/24** DA (**0** cells; v0.14.0: 24/24, 44,373 cells) |
| Real-cohort 5-seed with counts (Stephenson, Kang, Hagai, Wilk, v0.15.0) | DA all-cell flips **1.09%** (Stephenson), **3.49%** (Kang L4 / **3.00%** Spot), **8.26%** (Hagai), **15.0%** (Wilk refitted PCA), 64.0% (Wilk published PCA); state **0.09–0.31%** (Kang/Stephenson), 37.0% (Hagai), 28.4% (Wilk published PCA) |
| Kang `block_key` (6 renamings) & patient-factor (14 renamings, v0.15.0) | **0** DA & **0** state flips, **0.00000** max FDR drift on GPU |
| Dann 25k 5-seed / row-shuffle / role-swap / Gaussians 10k–250k (v0.15.0) | 0.00104 Dann 5-seed flips (26/25,000); **0** shuffle/role-swap flips; **0** Gaussian false cells |
| Severe 100× depth imbalance, deep minority, Perez 10× arm-depth (v0.14.0 archive) | 2/100 (`6v6`), 0/100 (`2v13`), 0/60 deep minority (`auto`), 10/80 Perez aligned |

**Compositional closure benchmark (5× expansion of 50% → 83.3% of cells, `~ condition + batch`, v0.14.0 archive):**

| Method | Unchanged false calls | TPR | AUPRC | Wall time |
|---|---:|---:|---:|---:|
| **Fulcrum (v0.14.0 archive)** | **0.104%** | **1.000** | **1.000** | 2.79 s |
| Milo (k = 30) | 98.6% | 0.008 | 0.431 | 1.3 s |
| Milo (k = 100) | 99.4% | 0.001 | 0.430 | 2.0 s |
| CNA | 99.5% | 0.971 | 0.656 | 0.4 s |
| DESeq2 (oracle clusters) | 3.2% | 1.000 | 1.000 | 0.2 s |
| scCODA (oracle clusters) | 0.027% | 1.000 | 1.000 | 45.2 s |

*Comparator values from our v0.9.1 official clean benchmark (3 seeds; 1 seed for scCODA).*

### Power and abundance vs state decomposition (v0.14.0 baseline archive)

![Power and abundance vs state decomposition](figures/fig2_power_and_decomposition.png)

| Benchmark (`~ condition + batch`) | Fulcrum (v0.14.0 archive) | Milo (k=30) | Milo (k=100) | CNA | DESeq2 (oracle) |
|---|---:|---:|---:|---:|---:|
| Rare 0.5% subpopulation — AUPRC | **0.746** | 0.244 | 0.153 | 0.232 | 0.022 |
| Rare 0.5% subpopulation — TPR | **0.551** | 0.010 | 0.004 | 0.000 | 0.000 |
| Rare 0.5% subpopulation — FDP | 0.232 | 0.033 | 0.000 | 0.000 | 0.000 |
| Continuous gradient — AUPRC | **0.986** | 0.966 | 0.989 | 0.959 | 0.962 |
| Continuous gradient — TPR | **0.974** | 0.526 | 0.908 | 0.914 | 0.985 |
| Continuous gradient — FDP | 0.143 | 0.007 | 0.050 | 0.131 | 0.186 |
| Continuous gradient — Null-branch FP | **0.000** | — | — | — | — |
| Extreme closure (50% → 83%) — AUPRC | **1.000** | 0.431 | 0.430 | 0.656 | 1.000 |
| Extreme closure (50% → 83%) — TPR | **1.000** | 0.008 | 0.001 | 0.971 | 1.000 |
| Extreme closure (50% → 83%) — Unchanged FP | **0.0010** | 0.986 | 0.994 | 0.995 | 0.032 |
| Multi-covariate confounded — AUPRC | **1.000** | 0.958 | 0.999 | 0.954 | 1.000 |
| Multi-covariate confounded — TPR | **0.997** | 0.276 | 0.972 | 0.874 | 1.000 |
| Multi-covariate confounded — FDP | **0.00004** | 0.003 | 0.011 | 0.117 | 0.116 |

### Held-out single-cell cohorts & GPU scale

![Clinical cohorts and production scaling](figures/fig3_clinical_and_scale.png)

| Cohort (paired GPU runs) | Size | Runtime (GPU) | DA sig | State sig | DE genes (FDR ≤ 0.05) | Shuffled null |
|---|---|---:|---:|---:|---:|---|
| Stephenson 2021 COVID-19 PBMC (v0.15.0 counts) | 59,873 cells, 113 patients | 242.2 s (L4, counts; 14.8 s DA-only) | 10.9% | 99.5% | **1,742** (v0.14.0: 1,655) | — |
| Hagai 2018 4-species LPS (v0.15.0 counts) | 77,642 cells, 25 samples | 378.8 s (L4, counts; 262.6 s H200 logged) | 26.6% | 57.3% | **1,546** (v0.14.0: 1,511) | **1/10** DA, **0/10** state, **0/10** gene (v0.14.0) |
| Smillie 2019 ulcerative colitis (v0.15.0 counts) | 235,229 cells, 88 biopsies | 357.0 s (L4, unscaled s0) | 34.5% | **43.5%** | **2,478** (2,478–3,448 across 4 PCAs) | — |
| Zhang 2021 breast cancer (v0.12.0 archive) | 150,985 cells, 44 samples | 23.1 s (H100) | 38.4% | — | — | **0/10** |

- **Abundance-only Perez 1.26M (v0.14.0 archive, 274 samples, 1,263,676 cells):** H200 aligned **70.6 s** (unaligned **32.8 s**), L4 aligned **150.6 s / 2.15 GiB**, 32-core CPU **289.1 s / 3.39 GiB**, and 8-core 4-level omnibus **92.3 s / 1.73 GiB** (**0** flips 1 vs 8 OpenBLAS threads).
- **Many-leaf bounded memory & 1M synthetic scale (v0.14.0 archive):** 2M × 2,000d (`M=622`, **1.37 GiB / 45.1 s** on L4), 2M × 1,000d (`M=797`, **1.71 GiB / 53.2 s** on L4), 1M × 1,000d 4-level omnibus (`M=600`, **1.25 GiB / 23.0 s** on 8 CPU cores), 6-cluster 100k/1M H200 **1.09 s / 2.54 s** (`align="auto"`), 10M cells **7.1 s / 1.72 GiB** (historical v0.9.0 H100).

## Limitations

- **Small cohorts (`D_arm < 4` or `G_block < 6`) & multi-DOF contrasts:** On 3-vs-3 donors (`min_arm >= 2`), Fulcrum runs calibrated Webb-6 wild cluster bootstrap abundance testing with a small-sample warning (0/200 equal-spread null FP, 0.8695 F1); singleton-arm designs (`min_arm < 2`) abstain whenever `p_min_attainable > alpha` (e.g. 1-vs-15), while 1-vs-19+ runs under equal-variance assumptions matching v0.16.0. Count expression uses random-direction signs when fewer than `1 / alpha` permutations exist, abstains on 1-vs-N or 2-pair designs, and multi-DOF (`q >= 2`) contrasts equalize depth for abundance while falling back to the linear expression test.
- **Non-count & uniform-shift limits:** Depth-shifted `log1p`, binary 0/1, and `sqrt` inputs need raw counts via `layer=` or `log_depth` in `design`. A uniform shift across ≥ 60% of genes cannot be separated from library size without spike-ins.
- **Identical majority shifts:** `reference_weight_share < 0.5` warns (with `alt_reference_lfc_shift`) when no coherent mode holds ≥ 50% of reference weight.
- **Unordered nominal omnibus coding:** Bare unordered categorical omnibus targets (`x`, `Q('x')`, `C(x)`) are coded with sorted levels; ordered factors, scalar contrasts, and explicit Patsy specs keep their requested coding.

<details><summary>Fixed internal constants</summary>

Fulcrum exposes zero dataset-specific tuning knobs. Fixed architectural conventions in `src/fulcrum/` are listed below (full symbol-by-symbol audit in [docs/DEPTH_AND_EXPRESSION.md](docs/DEPTH_AND_EXPRESSION.md#what-is-fixed)):

| Module | Fixed constants | Role |
|---|---|---|
| `trees.py`, `forest.py`, `api.py` | `TREES=32`, `AXES=3` (`eigh`), `BINS=64`, `REACH=6.0`, `NARROW=0.05`, `KEEP=4`, `CYCLES=8`, `CLOSE=1e-2`, `EXACT=1e-6`, `END=1000`, `FEW_GUIDE=8192`, `FEW=32768`, `EVEN=4.0`, `GUIDES=8`, `PASSES=64` | Multi-scale 32-tree manifold partitioning & donor-weight sampling |
| `align.py` | `PAIRS=2^20`, `TURNS=200`, `CLOSE=1e-6`, `PEERS=128`, `65,536`-cell streaming chunks | Label-blind leaf-level multi-pass donor alignment (no Ward dendrogram cut) |
| `gauge.py`, `glmm.py` | Two-walker heat trace (`walkers=2`), Cauchy floor `0.25*se_med^2`, 0.5 breakdown, zero-leaf pruning; thin-SVD PQL (tol 1e-10, 500 cap, damp 0.5) | Compositional reference gauge & nuisance NB-GLMM |
| `abundance.py`, `hierarchy.py` | `SIZES=(1, 1/4, 1/16, 1/64)`, `LARGEST=20.0`, `PILOT=256`, `WATCHED=2^14`, `AT_ONCE=64`, `KEPT=2^23`, `PART=2^11`, `TELL=8`, `SMALL=0.1`, `STILL=0.05`, `MOST=100`, `_WEBB` 6-point bootstrap, Smyth 2004 moderation | Multi-resolution empirical-Bayes abundance inference & hierarchy aggregation |
| `_packed.py`, `depth.py`, `expression.py`, `looks.py` | `LOOKS=8`, `STATES=4`, `2^12` histogram bins, `2^21`-nnz windows, `512 MiB` / `256 MiB` caps, zero-copy `ThinnedView` on 1-byte `CompactCSR` | Equal-depth thinning & hierarchical expression testing |
| `calibration.py`, `intrinsic.py`, `quantize.py` | Exact orbit `p_min`, 36-pt GCV, cross-gene median-pooled Hall (1992) gene `t`, `QuantizedManifold` container & worker pools | Omnibus calibration, linear fallback & manifold containers |

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026fulcrum,
  author  = {Tarashansky, Alexander},
  title   = {Fulcrum: Zero-Tuning Continuous Manifold Differential Abundance and Transcriptional State-Shift Inference},
  version = {0.20.0},
  year    = {2026},
  url     = {https://github.com/openevidence/fulcrum}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
