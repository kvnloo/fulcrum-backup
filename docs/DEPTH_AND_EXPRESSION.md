# Equal sequencing depth and changes of expression: how Fulcrum does it

This describes `src/fulcrum/depth.py` and `src/fulcrum/expression.py` in the order of the computation. Nothing here is a setting; the numbers that are fixed are listed at the end. Numbers that give the reason for a choice
were measured while the method was made; those under "What it finds, and where it errs" are of the released code.

## In one paragraph

Two groups of people differ in how many molecules were read per cell, how many cells were sampled, which kinds of cells they have, and how much people differ from each other anyway. None of that is a change
of expression, and all of it looks like one. Fulcrum first removes from the more deeply sequenced side, at random, as many molecules as make both sides equally deep, and moves its cells to where they would
have lain in the embedding had they been sequenced like that. Abundance and expression are both asked on what is left. For expression it adds up, for every population and every larger community of populations,
the evidence of all genes that people of one group differ from those of the other by more than people within a group do, compares that with the same sum when the labels are dealt out anew among the people, and
reports the populations that changed and the genes that did it.

## 1. Both sides at the same depth and with the same numbers of cells (`depth.py`)

1. **Is there a difference at all?** The depth of a donor is the donor effect in an additive model of the log depth of its cells with the kind of cell as second factor (kinds differ in RNA content). The two sides
   are made equal only as far as they differ by more than chance: with t the t value of the arm difference over its residual degrees of freedom, the share 1 - 1/t^2 (positive part) of the gap is closed (James and
   Stein), quantile by quantile, so that the whole distribution over donors is matched and not only its mean. If neither the donors as a whole nor their cells within the leaves differ by more than chance, nothing is
   done and the study is looked at once.
2. **Leave molecules out.** A donor who has to go down to the share q of its depth keeps every molecule with probability q. Both sides then have the same law of counts: thinned counts are what shallower sequencing
   would have given. A study is filtered before it is looked at, though: it has no cells with next to nothing in them, and thinned cells would now be the poorest, all on one side. So cells with fewer counts, or fewer genes, than `max(min, Gumbel extreme-value tail fence)` anchored on the 1st and 10th log-percentiles (`SHALLOW` and `10 * SHALLOW`) of the donors who keep everything are left out, too (preventing a single near-empty outlier cell from collapsing the floor) (the nearest cell of the same donor stands for them in the results), and q is solved for again, so that the depths match among the cells that
   stay. (In 12 real cohorts with one arm at a third of its molecules the log depth of a type's cells differed between the arms by 1.03 before and by .09 after, no more than between arms dealt at random, .10. In
   simulated cells of one kind, whose donors are alike, 1 to 2 % of depth are left: genes fade a little faster than by the power law that is read from one try.) (Counts drawn from the same profile for all cells, the deeper donors on one side: without this step 11 of 44 studies had a false change of abundance.)
3. **Move the cells in the embedding.** An embedding made from unequally deep cells separates them by depth. How a cell's place answers to its counts is learnt from the data: the linear map B from
   h = depth^power (log(1 + scale x share) - mean) to coordinates that predicts left-out cells best (block conjugate gradients, stopped when left-out cells gain less than a twentieth of what is left). Scale and power
   are searched for in the same way: the power is 0 where counts were brought to one total before the logarithm, and .3 to .5 for principal components of Pearson residuals, in which the noise is the same at any depth
   and the distances between cells grow with it. A cell moves by (h(kept counts) - h(all counts)) B. For principal components of logarithms this is what they are; for scaled or batch-corrected embeddings it is the best
   linear account of them.
   An embedding may hide a part of that move. If donors were brought together (Harmony and others), the mean move of a donor has been taken out already; if the places were not made of these counts (but before a part was
   left out, or of proteins or chromatin), they do not show the noise of the counts at all. The less deeply sequenced donors tell: what is hidden is in what the map leaves of their places. So of the mean and of the
   noise of the move as much is taken back as makes what is left of the places the same in all donors of a leaf: the slope of what is left on what the move brings, for the means of donors and for covariances within them.
   Both are 0 for principal components of the given counts. (Without the second, abundance seemed to have changed in 10 of 48 studies of Crohn's disease whose counts were thinned in one arm after the embedding was
   made; with it in 4 of 60.) With Pearson residuals 2 of 24 studies with a three-fold gap still have a small false change of abundance
   (7 of 24 without all of this).
4. **Axes are fitted to the noise of the cells they were learnt from.** A principal axis is an eigenvector of a sum that contains the cell itself, so the cell's own noise is stretched along it by 1 / (1 - w T): w the
   noise of the cell, T the average of the resolvent (s - S)^-1 over the noise, s the eigenvalue. Noise made later by leaving molecules out is not stretched, so thinned cells would lie closer together than the
   others and look like another population. T follows from the noise of cells and genes alone (Silverstein and Bai 1995; for white noise 1 + sqrt(genes / cells) at the edge, Marchenko and Pastur 1967).
5. **Of what kind a cell is may not depend on its depth.** Step 1 needs kinds of cells; but the leaves of the given embedding are made of depth as well. So all cells are first brought to one low depth (the first
   percentile), really, by leaving molecules out; the leaves' centres move with their cells; and each cell is of the kind whose centre is then next to it. (Kinds asked at the given depth see only part of a gap: in
   simulated studies with cells of unequal size .27 of a three-fold gap was left, now less than .001.)
6. **Random numbers belong to molecules.** What is left out is decided by numbers made from the counts of the cell and of the gene and from the seed, not by a place in the table: the order of cells and genes and the
   names of donors and arms change nothing, to the last digit. Another seed leaves out other molecules.
7. **The same numbers of cells per donor.** Populations are made from the cells there are. A state that only one donor has gets a population of its own if this donor has many cells; with few cells it stays in a
   shared one. So if one side has fewer cells per donor, its donors differ more from each other within populations than those of the other side do, whatever is evened out later, and a test by relabelling is too
   free: with a tenth of the cells in one arm it called 25 of 288 studies in which nothing had changed, and 7 of 34 in which only the abundance of a type had. So cells are left out at random by the rule of step 1,
   before populations are made: 12 of 288 and 1 of 36. The nearest cell of its donor that stays stands for one that goes, and genes are judged on all cells. (The price: recall of a type with halved genes in
   such studies is .50 instead of .56, or .52 at the same share of false calls. Bringing the donors together is not the cause: without that 13 % of the studies were called.)

## 1b. Several looks (`looks.py`)

Leaves react to every small change of the places, and thinning throws information away, so what one look finds depends on chance: in 12 real studies with a depth gap, two seeds disagreed on 39 % of the called cells. A
study in which molecules or cells have to be left out is therefore looked at four times, each time without others, from the leaves over the alignment to the p-values of both tests. Each look's p-values are exact by
themselves. As evidence a p-value is worth the average over all power calibrators (Vovk and Sellke), whose mean is 1 if nothing changed; so is the mean over looks, however they depend on each other. Every cell gets the
mean over the looks of the evidence for the populations in which they have it, reported as the p-value that alone would be as much evidence. This last step is right if the looks agree and too careful if chance makes
them differ, but it rests on looks not contradicting each other. They are looks at the same donors and cells, each without other molecules, so what is found in one is more likely in the others. In simulations with
correlations between the looks from 0 to 1, any number of relabellings and two to eight looks, 0 to 5.1 % of null studies are called at the level of 5 %; four looks that exclude each other would give 8.9 %.

What is reported as populations, communities and genes are those of the last look, each population with the average over its cells. In the same 12 studies recall rose from .66 to .76, and two seeds now disagree on
16 % of the called cells: every seed finds the change, its border can differ.

(To compare average doubts with the averages of the reference sets would be more natural, and is wrong: donors that keep all their molecules are the same in every look, so for some reference sets less is averaged out than
for the study. With 4 donors against 12, the 12 thinned, that called 12 % of null studies at the level of 5 %.)

## 2. The table of a community

For every leaf and every merge of the hierarchy that the test of abundance uses, too:

1. The side with more cells (or molecules) per donor in this community leaves cells and molecules out until both sides have the same distribution, again only as far as beyond chance: noise of few cells has a
   shape that nothing but few cells has.
2. Every donor is compared with what its own cells lead to expect: the profiles of the leaves they are in, in the donor's own proportions. A change of abundance inside the community is no change of expression. The
   profile of a leaf is that of its cells after what each donor makes more or less of has been taken out of them, as far as counting does not explain it (a two-way fit of leaves and donors, by turns). With plain
   averages donors who have many cells in a leaf would be compared with themselves: where the sides differ in abundance, 80 : 20 against 20 : 80 in two kinds of cells, their differences would nearly vanish along
   the contrast in genes that both kinds share, but not in genes that only one kind has, and those would seem to have changed (.51 to .75 of 100 simulated communities at the level of 5 %; with the fit .01 to .05).
3. **Scale.** The variance of a gene between donors is c x + b x^2: counting plus differences by factors. Genes are compared as log(x + c / (4 b)) (Ahlmann-Eltze and Huber 2023), which is linear where counting
   dominates and logarithmic where donors differ, with the small-count bias of the logarithm put right, and at the level of the shallowest donor, so that no trace of depth is left.
4. **A shift that all genes of a donor have in common is the donor's, not theirs** (its depth): it is taken out by weighted regression over the genes. Genes count by how little they vary themselves (repeated until
   nothing moves by more than a hundredth of a per cent, five or six rounds): where some genes rise, all others fall in proportion, and the shift is that of the many, not of the few that move.
5. Each gene's variance is moderated towards the common law (Smyth 2004). Each donor has a variance of its own, read once from all genes and without the labels (Rao 1970; none negative), as far as donors differ by more
   than counting makes them (James and Stein): patients may be more variable than controls.
6. **First question: do some genes stand out?** The effect is read along K^-1 x, with K the covariance of the donors over all genes (shrunk after Ledoit and Wolf 2004): what donors have in common with the contrast by
   chance is left out. The scale of the t values of one contrast is read from the bulk of its own genes (Efron 2004), as far as it varies between relabellings by more than its error (James and Stein): if patients differ
   more from each other than controls, or if donors differ along programs that many genes share, all t values are larger or smaller together, which is no change of some. Genes that change leave the bulk, and would
   make the median of all t values too large. So it is read among the genes below the upper tenth of the law: what share of them is below its median?
7. **Second question: do all genes together move more than donors do?** The share of all genes' squares that lies along x as it is, over what the donors' own variances lead to expect there. A disease that acts through the
   very programs in which people differ anyway (interferon in lupus) is left out by the first question, not by this one. It is one number per relabelling and costs no pass over the genes.
8. **Every number is a function of the data and of one labelling.** What must be known beside that (how much donors and genes vary, how much a gene can tell) is read once, without the labels. So the study is treated
   exactly as its relabellings are, and the test is exact if nothing changed, whatever else is true.

   *What was tried against more variable donors on one side, and rejected* (all are right in theory for normal deviations and in simulated cohorts, all fail on real ones): keeping what a relabelling does to the donors of
   either side apart (too liberal where nothing changed at all: the study is then not treated as a relabelling is; made exact by a tournament, it finds a quarter less), reference contrasts within the sides only or with
   the study's weights (up to all null studies called: real donors come in kinds and batches, and the few donors of the small side do not show how much sides can differ by chance), donors weighed by the inverse of their
   variance (a quarter less found: programs make single donors look noisy), and taking what goes with the effect out of the noise.

## 3. Evidence

1. Per gene: the likelihood ratio (Student) of a log fold-change with variance 1 (one e-fold, as for abundance), and of one with variance 1/4 (half of one), against none. How much is known about a gene is read from all
   its squares, whatever the labels.
2. Per community: sum over genes of log(1 - p + p x ratio), p = G^(-1/2): the border between changes that show in the sum over all genes and changes that show in single genes (Ingster 1997, Donoho and Jin 2004). The
   likelihood ratios of the community for the two sizes are averaged: its genes change by about one e-fold or by about half of one, whichever they make more probable.
3. The same for reference sets: the labels dealt out anew among the donors, within strata or blocks; the same dealing for all communities, so that a reference set is one study. All dealings if they are few,
   else so many that a p-value of .05 is known to a fifth, shared out among the looks. If there are fewer than 20 (3 against 3 donors, five pairs), random directions stand for the contrast, with a warning
   (Langsrud 2005). That takes donors to be alike and their differences to be normal, so there no donor has a variance of its own, either: with one, twice as many null studies were called as should be. If one donor
   is most of the contrast, one against several, however many, there is no test.
4. Statistics become p-values and p-values become evidence. How far out a statistic is in its community is read from all other dealings in all communities together (upper tenth: exponential tail), for the study as for
   every reference set: each is judged by all the others, so that nothing sets the study apart. The evidence is the average over all power calibrators (Vovk and Sellke), whose mean is 1 if nothing changed, and the mean
   over both questions. The evidence of the communities is combined over the hierarchy as in the test of abundance (`hierarchy.py`, `abundance.py`).
5. **A population is called** if fewer than 5 % of the reference sets have any population as surely changed: family-wise over the whole data set.

## 4. Which genes, and where

1. A cell belongs to many communities, from its own population to half of all cells, and a gene can have changed in any of them. For every community that holds a called cell and is rather changed than not, each gene
   has a likelihood ratio (here from all cells and molecules, and averaged over both ways to read an effect, along K^-1 x and along x; a shift that all genes have in common is no change of any gene).
2. **How many genes changed in each community** is read from all genes: if each changed in one community or in none, which shares make the likelihood ratios most probable (expectation and maximization)? If one population
   has changed, all other shares fall to nothing, so nothing is paid for looking at many. Communities in which less than one gene is expected to have changed are left out.
3. **A gene is named for the community where its odds to have changed (share x likelihood ratio) are highest**, and judged by the genes of the reference sets that would be named for the same one: so every community has a
   list with a false discovery rate of its own. If its odds are enough in another community apart from the first, it is named there, too.

   *Tried against it in 112 studies with planted changes (14 cohorts; several types with genes of their own and some in common, the same genes in four types, one type, one type with few genes) and in four real cohorts:*
   one list for the community with the strongest evidence at or above each called population (the version before: a tenth fewer right genes, 9.7 against 6.0 % false ones; where all cells change in some genes and types
   in others, none of the types' own were named), the highest likelihood ratio anywhere (a quarter fewer), a full list for every community (a seventh more right genes, but 12.4 % false ones: true genes are found again
   in every list, false ones are new each time), and these lists calibrated together (as good, twice the work).

## 5. The order of cells, genes, samples and names

Random numbers belong to molecules and to samples, not to places in a table. Samples, blocks and strata are put in an order that is made of their cells alone (how many they are, then a sum of hashes of their places in
the embedding), so that sums are formed in the same order whatever anything is called: renaming samples or blocks changes no number, not even in its last digit; genes in another order, or the arms exchanged, change no call.
Permuting cell row order yields 0 flips across all 6 unthinned cohorts and 5 of 6 depth-thinned cohorts (floating-point row-order summation inside `at_equal_depth` shifted `msles` p-values in both v0.14.0 and v0.15.0 and flipped 1,092 borderline state cells and 22 genes on `kidney thin3half` in v0.15.0). Renaming the levels of a factor in the design (patients, in `~ label + replicate`) puts its columns in another order: renamings of the Kang data produced 0 DA call flips, 0 state call flips, and expression FDR drift <= 0.00002.

## What it finds, and where it errs

24 cohorts whose expression had not been used in development: up to 20 donors with at least 80 cells, drawn and dealt to two arms at random, 360 studies. They were looked at first when the code was frozen, with what was
expected written down before. A review with simulated data then showed that other shares of two kinds of cells could look like a change of expression (point 2 of "The table of a community"); that was mended, nothing
was changed for these cohorts, and all studies were run again with the released code. The numbers below are of the second run; 11 of the 14 bars set before the first look are met (12 at the first look).

- **Nothing changed** (as they are, counts redrawn from one profile, one arm at a third of its molecules, only the abundance of a type changed; 144 studies on v0.15.0): any change of expression in 7, any gene in 5. One arm at a third of its molecules: any change of abundance in 2 of 48 (23 without equal depth) and expression in 1 of 48. The donors of one arm with differences of their own: 2 of 48 (1 of 24 program-variance, 1 of 24 genewise-variance; 0 of 48 DA).
- **Multi-group (`q >= 2`) unequal depth (new in v0.15.0):** `alike()` normalizes columns and projects donor log-depths onto the `GL(q)`-invariant orthogonal contrast subspace `Q_t`, running up to `q_eff` quantile-coupling passes until `F <= 1`, eliminating 3-group unequal-depth false alarms from 24/24 (44,373 cells in v0.14.0) to 0/24 (0 cells) on both `(1×, 1×, 3×)` and `(1×, 2×, 4×)` recomputed-PCA nulls.
- **Deterministic Fixed-Tree `T_0` exchangeable looks (new in v0.15.0):** Rather than re-splitting a fresh quantization tree on each thinned look, v0.15.0 builds one deterministic label-blind tree `T_0` and streams each equal-depth look's coordinates onto `T_0` via `reproject_onto_manifold()`. This cuts 5-seed with-counts abundance flip rates 1.8–6× across Stephenson 2021 (59,873 cells: 6.5% → 1.09%), Kang (21.1% → 3.49% L4 / 3.00% Spot), Hagai (24.2% → 8.26%), and Wilk refitted PCA (26.3% → 15.0%; on Wilk's published PCA 5-seed disagreement rose from 51.5% → 64.0% DA and 3.1% → 28.4% state), while speeding two-group raw-count runs 1.1–2.1×.
- **A fifth of the genes of one type halved** (48 studies): .542 of its cells are called, in 34 studies; 31,522 right genes and 919 wrong ones (2.83%). edgeR, told the types, names 31,382 right genes and 6,271 wrong ones, most of them in types without a change (corrected within each type, as is usual; over all types together 18,884 and 4,411).
- **Weaker or fewer changes**, right and wrong genes, edgeR's in brackets: genes lowered by 30 % .263 of the cells, 2,232 and 108 (2,655 and 3,712); a fiftieth of the genes halved .297, 862 and 60 (925 and 3,653); one arm thinned to a third as well .432, 8,428 and 252 (11,717 and 3,811); 4 against 4 donors .340, 7,632 and 404 (7,419 and 2,204).
- **Cells beside the change are called, too:** of the called cells .164 mean (.172 pooled) lay outside the changed type (over the studies with a call), .212 with 4 against 4 donors. Populations are called whole, and those at the border of the changed type hold cells of others.
- **More donors** (a lupus cohort, 400 cells per donor, 3 studies per regime): with 20 donors 579 (half) / 67 (−30%) of 2,541 planted genes are named, rising smoothly to 3,897 (half) / 1,942 (−30%) of 6,271 at 260 donors, 2.9 to 5.1 % of all named are wrong at every size; 100 donors with labels dealt anew: any change of expression in 1 of 40 (`asis`) and 0 of 16 (`thin3`), of abundance in 0 of 56 studies.

## What is fixed

No setting is exposed, but these numbers are fixed. The last column is what half and twice the number do: per cent of the called cells that change in 16 studies (mouse muscle, mouse gut, multiple sclerosis
lesions, mouse pancreas; as they are, with a type's genes halved, with one arm thinned to a third, and both; another seed changes 9 %).

| number | value | for | half / twice |
|---|---|---|---:|
| sizes of a change (`SIZES`) | 1, 1/4 | variance of the log fold-changes that are looked for: about one e-fold, as for abundance, or about half of one | 22 / 4 |
| share of changed genes | G^(-1/2) | the border between changes seen in the sum over all genes and changes seen in single genes (Ingster 1997, Donoho and Jin 2004) | 16 / 21 |
| level of the logarithm | c / (4 b) | the shifted logarithm that makes the variance even (Ahlmann-Eltze and Huber 2023), at the level of the shallowest donor | 11 / 27 |
| scale of a contrast: middle | 50 % of the law | below it or not, among the genes below the upper tenth | 1 / 51 |
| scale of a contrast: upper end | 90 % of the law | genes beyond it may have changed | 7 / 6 |
| scale of a contrast: range | e^-3 to e^3 | of the search | 1 / 0 |
| tail of the evidence | upper tenth | taken as exponential | 0 / 0 |
| reference sets | 25 (1 - alpha) / alpha | so that a p-value of alpha is known to a fifth | 1 / 0 |
| genes that make a list | 1 | expected to have changed in a community, or it gets none | 0 / 0 |
| largest log likelihood ratio | 60 | of a gene: numbers would overflow | 0 / 0 |
| genes for the first trend | 2,048 | of the variance: run time | 0 / 0 |
| polynomial for the sums over genes | up to t = 3, degree 6 | accuracy, run time | 0 / 1, 0 / 0 |
| two-way fit of leaves and donors | to a hundredth of a gene's mean, at most 20 turns | accuracy; if it ends early, the test is more careful | 0 / 0, 0 / 0 |
| looks (`LOOKS`, `STATES`) | 8 (`STATES = 4` in v0.18.0) | equal-depth thinned looks (`LOOKS = 8`) and expression-test looks (`STATES = 4`); more looks reduce seed variance | 6 / 3 |
| noise of the donors' depths and numbers of cells | 1 | in their shrinkage 1 - 1/t^2 (James and Stein) | 6 / 10 |
| lowest depth (`SHALLOW`) | 1st percentile | at which cells are asked of what kind they are, and lower anchor (`SHALLOW`, `10 * SHALLOW`) of the Gumbel extreme-value cell-filter fence | 9 / 7 |
| extreme-value floor fence | `z_mode + 2 / z_mode` | Gumbel upper-tail extrapolation from `SHALLOW` and `10 * SHALLOW` log-percentiles protecting the cell filter against single near-empty outliers | — |
| Ledoit-Wolf ridge floor | `1e-6` | minimum shrinkage `rho` keeping `(1 - rho) K + rho mu I` invertible when all expressed genes are collinear | — |
| donor variance floor | `min(max(weak, 1e-4), 0.05)` | minimum positive donor variance ratio in `Table.variances` keeping `among` full rank under indefinite `K` | — |
| empirical-Bayes abundance prior scales (`SIZES`) | `(1, 1/4, 1/16, 1/64)` | four-scale prior variance grid (`4**-k` for `k=0..3`) in `abundance.py` | — |
| minimum leaf share (`NARROW`) | `0.05` | minimum child-component share guarding Schwarz-BIC splits in `trees.py` | — |
| cells left out to judge the map | a tenth | cross-validation | 9 / 5 |
| stop of the map's solver | a twentieth | of what is left to explain | 7 / 4 |
| scale of the logarithm in the map: step | factor 4, then finer | of the search | 4 / 4, 8 / 2 |
| scale of the logarithm in the map: stop | a tenth | gain at which the search ends | 9 / 4 |
| scale of the logarithm in the map: axes | 8 widest | that tell it | 10 / 5 |
| power of depth in the map | steps of 1/2, then finer; to 1/16 | of the search; places made of logarithms have 0 | 0 / 0, 0 / 0 |
| share of the noise that the places hide | continuous (unrounded in v0.18.0, per-look noise) | removes the 2-digit rounding step and look-0 cache discontinuity | 1 / 2 |
| curve of the fit to noise (1.4) | 256 points, lower end | accuracy | 4 / 8, 3 / 5 |
| samples of cells for the map (`ENOUGH`, `FEW`) | 16,384 and 8,192 | run time | 0 / 0, 5 / 3 |
| binomial law | expansion from 64 molecules on | accuracy | 3 / 4 |
| 1-byte pair-encoded CSR (`_packed.py`) | counts 1–8 with gap 1–2^(8-x) into 1 byte (sentinel 0 escapes to `dc`/`dx`) | lossless in-RAM compression for backed & thinned counts (bit-exact) | 0 / 0 |
| backed HDF5 ingest chunk (`chunk_rows`) | 16,384 rows | single-pass streaming validation & packing of backed `.h5ad` files | 0 / 0 |
| depth-equalization piece & chunk caps (`depth.py`) | 2^20 nonzeros/piece (`Logs.pieces`), 8,192 rows (`moved`), 65,536 rows (`totals`/`wealth`) | bounded RAM & thread parallelism (bit-exact) | 0 / 0 |
| expression collapse window & table budgets (`expression.py`) | 2^21 nonzeros/window (`States.table`, `leaf_tables`), 512 MB (`States.statistics`), 256 MB (`StateTest.genes`) | bounded live dense-table memory on million-cell cohorts (bit-exact) | 0 / 0 |

Four of them change more than a fifth of the called cells in one direction: at which part of the law the scale of a contrast is read, the sizes of change, the share of changed genes, and the level of the logarithm. All
of that happens in three of the four cohorts, with 4 to 6 donors a side and p-values next to .05, where all cells of a population are called or none, and
nearly always towards more right calls; one of 24 variants of the test of expression gave one study without a change a call. Over 592 studies of 16 cohorts sizes from 1/4 to 1 and shares from G^(-1/4) to G^(-1/2)
differ by at most .02 in recall. They stay on the list of open constants.


### v0.19.0 Multi-Scale Forest, Common-Donor Noise, Alignment & Stability Constants

| Module | Symbol | Value | Role |
|---|---|---:|---|
| `gauge.py` | `walkers` (default arg) | `2` | Two-walker collision heat trace (`Tr(P^2)`) weighting geometric diversity in compositional reference anchoring |
| `trees.py` | `AXES`, `REACH`, `BINS`, `NARROW` | `3`, `6.0`, `64`, `0.05` | Top covariance eigenvectors (`np.linalg.eigh`) per split (with empirical bimodal-valley fallback on higher axes when top-3 do not split), projection clip, 1D histogram bins, and minimum component share |
| `trees.py` | `KEEP`, `CYCLES`, `CLOSE`, `EXACT`, `END` | `4`, `8`, `1e-2`, `1e-6`, `1000` | Maximum starting points kept per node, initial multi-start EM cycles & tolerance, final winning-split EM convergence tolerance, and maximum final EM cycle cap |
| `trees.py` | `TOGETHER`, `GOLDEN`, `AT_ONCE` | `2**11` (`2048`), `(sqrt(5)-1)/2`, `2**23` | Cell-batch tile size, golden-ratio stride, and vectorized accumulation chunk size (`ssyrk` dense-BLAS overlap when `nnz * 20 >= N * M`) |
| `align.py` | `PAIRS`, `TURNS`, `CLOSE`, `PEERS` | `2**20`, `200`, `1e-6`, `128` | Leaf-level Sinkhorn alignment (no discrete Ward dendrogram cut): pair sample cap, solver turns, convergence tolerance, and peer cap (`65,536`-cell streaming chunks) |
| `forest.py` | `EVEN`, `FEW_GUIDE`, `FEW`, `GUIDES`, `PASSES` | `4.0`, `2**13` (`8192`), `2**15` (`32768`), `8`, `64` | Gamma shape for donor-weight Latin-hypercube draws, guide-tree fit cap, test-tree fit cap, guide count, and alignment passes (chunked `L == 1` planting with phase preservation and in-place `Look.at`) |
| `api.py` | `TREES`, `LOOKS`, `STATES` | `32`, `8`, `4` | Multi-scale partition forest size, equal-depth thinning looks, and expression-test looks; global RMS embedding normalization in `_by_content` and `min_d((1 - H_total_d) / (1 - h0_d)) < 0.05` (equivalently `max_d(h_x,d / (1 - h0,d)) > 0.95`) conditional FWL residual-leverage identifiability guard |
| `abundance.py` | `SIZES`, `LARGEST`, `PILOT`, `WATCHED`, `AT_ONCE` | `(1, 1/4, 1/16, 1/64)`, `20.0`, `256`, `2**14`, `64` | Four-scale empirical-Bayes prior variance grid (`4**-k` for `k=0..3`), effect cap, pilot wild-bootstrap draws, watched cells, and wild-bootstrap draw batch size |
| `abundance.py` | `KEPT`, `PART`, `TELL`, `SMALL`, `STILL`, `MOST` | `2**23`, `2**11`, `8`, `0.1`, `0.05`, `100` | Common-donor noise covariance (`apart()`) memory cap, node-chunk size (`under` slicing), representative tree count (`among` whose leaves estimate donor-shared noise), eigenvalue retention fraction, IRLS convergence tolerance, and iteration cap (paired with `_WEBB` 6-point wild weights and `tanh` continuous p-value early-stopping) |
| `depth.py` | `LEAST`, `ENOUGH`, `FEW`, `FINE`, `MANY`, `SMALL`, `TOGETHER`, `ROUNDS`, `SHALLOW` | `2**20`, `2**14`, `2**13`, `2**8`, `2**6`, `7`, `2**12`, `30`, `1.0` | Non-materializing depth-equalization chunk caps, robust Cauchy-IRLS `donor_effect` (for `M >= 3`), scalar survival (`gone`) & hidden-noise (`hidden`) slope compensation across leaves, and deep-arm 1st-percentile QC floor bound |
| `expression.py` | `SIZES`, `TOGETHER`, `NEAR`, `DEGREE`, `ENOUGH` | `(1.0, 0.25)`, `2**21`, `3.0`, `6`, `2**11` | Single-pass Strahler post-order hierarchical expression test (`States.each`), per-set Welch–Satterthwaite residual degrees of freedom, variance-standardized correlation-only Ledoit–Wolf shrinkage, and zero-overlap (`G_AB == 0`) disjoint-island merge stop |
| `_packed.py` | `ThinnedView` | zero-copy | On-the-fly deterministic count thinning over 1-byte pair-encoded `CompactCSR` with bounds-checked negative array indexing |


## v0.20.0 Additions (AST-Verified Constants & Mechanisms)

- **Optional cell-type partitioning (`labels=` / `label_key=`):** `Tree.label` and `Look.label` restrict leaf splitting, membership projection (`trees.py:_memberships_block` with unseen-label fallback `has_own = ~other.all(axis=1)`), donor alignment (`align.py:one_pass`), within-type overlap merging (`hierarchy.py:overlap_tree`), and depth/cell-count stand-in matching (`depth.py:stand_in`, `at_equal_depth`) strictly inside each annotated type while keeping one shared global compositional zero.
- **Native multi-column (`q >= 2`) expression testing (`expression.py:StateTest`, `api.py`):** Contrasts with two or more degrees of freedom now run the exact `GL(q)`-invariant quadratic-form `StateTest` on raw counts rather than falling back to the linear test, paired with exact monotone binary-search `_locate` and order-preserving L2-resident `_row_sums` (`0` ULP drift vs full grid evaluation).
- **Paired-sample shared signs & Irons–Tuck settling (`abundance.py`):** When `sample_blocks` is omitted on a paired formula (`~ group + pair`), `Abundance.__init__` identifies collinear paired samples via `I - U U^T` (`size > 1e-6`, cosine `>= 1 - 1e-6`) so incomplete pairs remain calibrated; `Abundance.apart()` uses joint Irons–Tuck damping across `(common, share)` for thread-count (`1/2/4/8`), row-order, and group-swap invariance (`STILL = 0.05`, `MOST = 100`).
- **GPU alignment parity (`align.py`):** GPU `match()` mirrors CPU's `0.5` active-donor `live` half-drop early-stopping rule (`0` flips, `0.0` max FDR diff on real cohorts).
- **Optional compiled sparse count reader (`_trellis.pyx` / `_stream.py`):** Zero-NumPy-ABI Cython extension compiled with `-fno-fast-math -ffp-contract=off` (MSVC `/fp:strict`), automatically falling back to bit-identical pure-Python NumPy (`FULCRUM_PURE_PYTHON=1` produces `py3-none-any.whl`).
- **Zero-dependency `.pbx` ingestion (`_pbx.py`):** Delegates to `panbiota_pbx.open_pbx` or `panbiota_atlas.PbxFile` when installed, else reads PBX v1 files and HTTP(S) Range URLs via stdlib `zlib` + `numpy`/`scipy.sparse` with CRC-32 checks, deflate-raw gene-shard fallback, automatic sparse PCA when `latent` is absent, and stripping of the 7 held-back legacy blocks (`HELD_BACK_BLOCKS`: `branch, cell/pseudotime, cyclic_phase, fate_entropy, fates, flow, growth_rate`).
- **Geometric invariances & provenance (`api.py`, `quantize.py`):** `_by_content` drops all-zero embedding columns (`[Z, 0...0]` invariance via `K_eff` RMS scaling) and applies shift-subtracted two-pass `float64` centering (`Z + 1e12` invariance preserved through `fit()` and `project_leaf_values_streaming()`); `FulcrumResult.input_sha256` provides a deterministic backed-HDF5-safe input provenance digest (`< 10 ms` on 1.26M cells).
