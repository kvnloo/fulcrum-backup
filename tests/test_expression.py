"""Changes of expression in populations and their genes (fulcrum.expression)."""
import math
import warnings
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.optimize import brentq, lsq_linear
from scipy.special import digamma, polygamma
from scipy.stats import f as f_law, t as student

import fulcrum
from fulcrum import expression as ex

warnings.filterwarnings("ignore", message="Compositional reference gauge")


def cohort(seed=0, arms=(8, 8), kinds=4, cells=80, genes=400, change=0.0, share=0.2, lose=0.0, spread=0.15, depth=2500, batch=None, blocks=None, block_sd=0.0):
    """Counts of donors with several kinds of cells; in kind 0 of arm 1 a share of the genes falls to `change` of its level (0: none does), or cells are lost. The embedding shows in what
    the kinds differ, not the change: else the changed cells would be a population of their own, and its abundance would have changed."""
    rng = np.random.default_rng(seed)
    D, arm = sum(arms), np.r_[np.zeros(arms[0], int), np.ones(arms[1], int)]
    base = rng.gamma(0.5, 1.0, genes) + 0.02
    profile = base * np.exp(rng.normal(0, 1.2, (kinds, genes)) * (rng.random((kinds, genes)) < 0.25))
    donor = np.repeat(np.arange(D), cells)
    kind = rng.integers(kinds, size=len(donor))
    keep = ~((kind == 0) & (arm[donor] == 1) & (rng.random(len(donor)) < lose))
    donor, kind = donor[keep], kind[keep]
    own = np.exp(rng.normal(0, spread, (D, genes)))
    if batch is not None:
        own *= np.exp(rng.normal(0, 0.8, (batch.max() + 1, genes)))[batch]
    if blocks is not None:
        own *= np.exp(rng.normal(0, block_sd, (blocks.max() + 1, genes)))[blocks]
    p = profile[kind] * own[donor]
    changed = rng.permutation(genes)[:int(share * genes)] if change else np.empty(0, int)
    p[np.ix_((kind == 0) & (arm[donor] == 1), changed)] *= change
    T = np.exp(rng.normal(math.log(depth), 0.3, len(donor)) + rng.normal(0, 0.15, D)[donor])
    counts = rng.poisson(p / p.sum(axis=1, keepdims=True) * T[:, None])
    logs = np.log1p(counts * (1e4 / np.maximum(counts.sum(axis=1), 1))[:, None])
    middle = np.array([logs[(kind == k) & (arm[donor] == 0)].mean(axis=0) for k in range(kinds)])
    Z = (logs - middle.mean(axis=0)) @ np.linalg.svd(middle - middle.mean(axis=0), full_matrices=False)[2][:max(kinds - 1, 1)].T
    return Z.astype(np.float32), sp.csr_matrix(counts.astype(np.int32)), donor, kind, arm, changed


def run(Z, X, donor, arm, names=None, design="~ arm", meta=None, **more):
    names = np.array([f"s{d:02d}" for d in range(len(arm))]) if names is None else names
    meta = pd.DataFrame({"arm": np.where(arm > 0, "b", "a")}) if meta is None else meta
    meta = meta.set_axis(names)
    return fulcrum.fit_arrays(Z, names[donor], meta.loc[sorted(names)], design=design, X_expr=X, test_intrinsic=True, align="none", **more)


def test_a_change_is_found_in_its_population_and_so_are_its_genes():
    Z, X, donor, kind, arm, changed = cohort(1, change=0.4)
    r = run(Z, X, donor, arm)
    assert r.state_sig[kind == 0].mean() > 0.95 and r.state_sig[kind != 0].mean() < 0.02 and not r.da_sig.any()
    assert np.array_equal(r.state_sig, r.state_fdr <= 0.05) and np.array_equal(r.state_community >= 0, r.state_sig)
    table = r.gene_table(top_n=400)
    assert set(table["community"]) <= set(r.states.communities["community"]) and set(r.state_community[r.state_sig]) <= set(r.states.communities["community"])
    called, right = table[table["fdr"] <= 0.05], [f"gene_{i}" for i in changed]                 # genes without names have numbers
    assert np.isin(called["gene"], right).mean() > 0.9 and np.isin(right, called["gene"]).mean() > 0.5
    true = called[np.isin(called["gene"], right)]
    assert (true["lfc"] < 0).all() and abs(true["lfc"].median() / math.log2(0.4) - 1) < 0.25
    most = r.states.communities["n_genes"].argmax()
    cells = r.states.holds[most][r.manifold.cell_leaf_hard]
    assert r.states.communities["n_genes"].sum() == len(called) and r.states.communities["n_cells"][most] == cells.sum() and (cells == (kind == 0)).mean() > 0.95
    assert r.state_score[kind == 0].min() > r.state_score[kind != 0].max()


def test_genes_are_named_for_the_population_they_changed_in():
    """Some genes fall in all cells, others in one kind of cells only."""
    Z, X, donor, kind, arm, _ = cohort(5)
    rng, C = np.random.default_rng(0), X.toarray()
    sets = rng.permutation(np.flatnonzero(C.sum(axis=0) > 500))[:90].reshape(3, 30)
    who = [kind >= 0, kind == 1, kind == 2]
    for genes, cells in zip(sets, who):
        at = np.ix_(cells & (arm[donor] == 1), genes)
        C[at] = rng.binomial(C[at], 0.4)
    r = run(Z, sp.csr_matrix(C), donor, arm)
    named = r.states.genes[r.states.genes["fdr"] <= 0.05]
    assert r.state_sig.mean() > 0.95 and np.isin(named["gene"], sets).mean() > 0.9
    for genes, cells in zip(sets, who):
        mine = named[np.isin(named["gene"], genes)]
        holds = r.states.holds[np.searchsorted(r.states.communities["community"], mine["community"])][:, r.manifold.cell_leaf_hard]
        where = np.array([holds[mine["gene"] == g].any(axis=0) for g in mine["gene"].unique()])
        # all cells together are no community: such a gene is named for the largest one at least, three kinds of cells of four
        assert len(where) > 15 and np.median((where == cells).mean(axis=1)) > (0.7 if cells.all() else 0.9) and (mine["lfc"] < 0).mean() > 0.9


def test_how_many_genes_changed_in_each_community():
    rng, true = np.random.default_rng(0), np.array([0.1, 0.02, 0.0, 0.0])
    z = rng.standard_normal((4, 20000))
    at = np.where(rng.random(20000) < true.sum(), rng.choice(4, 20000, p=true / true.sum()), 4)
    z[at[at < 4], np.flatnonzero(at < 4)] *= 5
    share = ex.shares(-0.5 * math.log(25) + 0.5 * z ** 2 * (1 - 1 / 25))
    assert np.abs(share - true).max() < 0.01


def test_nothing_is_called_where_nothing_changed_nor_where_only_cells_are_lost():
    studies = [cohort(s + 20, cells=60, genes=250, lose=l) for l in (0.0, 0.7) for s in range(8)]
    called = [run(Z, X, donor, arm).state_sig.any() for Z, X, donor, kind, arm, _ in studies]
    assert sum(called) <= 3                                          # at the level of 5 % per study more than 3 of 16 have a probability of 1 in 100


def test_same_answer_whatever_donors_are_called_and_however_the_contrast_is_coded():
    Z, X, donor, kind, arm, _ = cohort(2, arms=(4, 4), change=0.4, genes=250)
    a = run(Z, X, donor, arm)
    turn = np.random.default_rng(0).permutation(8)
    b = run(Z, X, donor, arm, names=np.array([f"x{d}" for d in turn]))
    np.testing.assert_allclose(a.state_fdr, b.state_fdr)
    assert np.abs(a.states.doubt - b.states.doubt).max() < 1e-3
    c = run(Z, X, donor, arm, design="~ dose", meta=pd.DataFrame({"dose": 3.0 - 5.0 * arm}))       # the arms change places, and a unit is a fifth of their distance
    np.testing.assert_allclose(a.state_fdr, c.state_fdr)
    key = lambda r: r.states.genes.set_index(["community", "gene"])["lfc"].sort_index()
    np.testing.assert_allclose(key(c), key(a) / -5.0, rtol=0.05, atol=0.02)
    assert a.states.sets == 34                                       # 70 ways to deal the arms out: the study's own and, for the test, its mirror image are among them


def test_small_designs():
    Z, X, donor, kind, arm, _ = cohort(3, arms=(3, 3), change=0.2, share=0.3, cells=200, spread=0.08)
    with pytest.warns(UserWarning, match="fewer than 1 / alpha"):
        r = run(Z, X, donor, arm)
    assert r.state_sig[kind == 0].mean() > 0.9 and r.state_sig[kind != 0].mean() < 0.05
    for arms in ((1, 5), (2, 1), (1, 1), (1, 19), (25, 1)):          # one donor against several is no contrast between arms; and with three donors nothing is left to compare with
        Z, X, donor, kind, arm, _ = cohort(4, arms=arms, change=0.2, share=0.3, cells=200 if sum(arms) < 10 else 60)
        r = run(Z, X, donor, arm)
        assert not r.state_sig.any() and (r.state_fdr == 1).all() and len(r.states.genes) == 0 and len(r.gene_table()) == 0


def test_pairs_batches_and_repeated_samples():
    blocks = np.tile(np.arange(6), 2)
    Z, X, donor, kind, arm, _ = cohort(5, arms=(6, 6), change=0.6, blocks=blocks, block_sd=0.6, spread=0.05, genes=300)
    apart = run(Z, X, donor, arm)
    paired = run(Z, X, donor, arm, sample_blocks=blocks)
    assert paired.state_sig[kind == 0].mean() > 0.9 > 0.1 > apart.state_sig[kind == 0].mean()
    batch = np.r_[0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1]     # mostly one batch per arm
    meta = pd.DataFrame({"arm": np.where(np.arange(16) > 7, "b", "a"), "batch": np.where(batch > 0, "u", "v")})
    called = 0
    for s in range(6):
        Z, X, donor, kind, arm, _ = cohort(s + 40, batch=batch, spread=0.08, genes=250, cells=60, change=0.25 if s > 3 else 0.0)
        r = run(Z, X, donor, arm, design="~ arm + batch", meta=meta)
        if s > 3:
            assert r.state_sig[kind == 0].mean() > 0.9 and r.state_sig[kind != 0].mean() < 0.05
        else:
            called += r.state_sig.any()
    assert called <= 1
    person = np.repeat(np.arange(8), 2)                              # two samples of every donor, all of a donor in one arm
    Z, X, sample, kind, arm, _ = cohort(6, arms=(8, 8), change=0.4, blocks=person, block_sd=0.1, spread=0.02, genes=250)
    r = run(Z, X, sample, arm, sample_blocks=person)
    assert r.states.sets == 34 and r.state_sig[kind == 0].mean() > 0.9


def test_counts_in_any_form(tmp_path):
    Z, X, donor, kind, arm, _ = cohort(7, change=0.4, genes=200, cells=50)
    a = run(Z, X, donor, arm)
    for form in (X.toarray(), X.tocsc(), X.astype(np.float32), sp.csr_matrix((X.data.astype(np.uint16), X.indices.astype(np.int64), X.indptr.astype(np.int64)), shape=X.shape)):
        np.testing.assert_array_equal(run(Z, form, donor, arm).state_fdr, a.state_fdr)
    names = np.array([f"s{d:02d}" for d in range(16)])
    data = ad.AnnData(sp.csr_matrix(np.log1p(X.toarray().astype(np.float32))), obs=pd.DataFrame({"donor": names[donor], "arm": np.where(arm[donor] > 0, "b", "a")}), layers={"counts": X.astype(np.float32)})
    data.obs_names, data.var_names = [f"c{i}" for i in range(len(donor))], [f"g{i}" for i in range(200)]
    data.obsm["X_pca"] = Z
    r = fulcrum.fit(data, design="~ arm", sample_key="donor", layer="counts", test_intrinsic=True, align="none")
    np.testing.assert_array_equal(r.state_fdr, a.state_fdr)
    np.testing.assert_array_equal(data.obs["fulcrum_state_fdr"], a.state_fdr)
    genes = data.uns["fulcrum"]["state_genes"]
    assert set(genes["gene"]) <= set(data.var_names) and len(genes) == len(a.states.genes) and data.uns["fulcrum"]["state_n_draws_used"] == a.states.sets
    assert (r.gene_table(3).groupby("community").size() == 3).all()
    data.write_h5ad(tmp_path / "a.h5ad")
    back = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    np.testing.assert_array_equal(fulcrum.fit(back, design="~ arm", sample_key="donor", layer="counts", test_intrinsic=True, align="none").state_fdr, a.state_fdr)


def test_one_population_and_populations_that_cannot_be_tested():
    Z, X, donor, kind, arm, _ = cohort(8, kinds=1, change=0.4, genes=200)
    r = run(Z * 0, X, donor, arm)                                    # no structure: one leaf
    assert r.n_leaves == 1 and r.state_sig.all() and len(r.states.communities) == 1
    Z, X, donor, kind, arm, _ = cohort(9, kinds=3, genes=200)
    s = ~((kind == 1) & (donor > 2)) & ~((kind == 2) & (arm[donor] == 1))
    X = X[s].tolil()
    X[:5] = 0
    r = run(Z[s], X.tocsr(), donor[s], arm)                          # one population in three donors, one in one arm only, and cells without a single molecule
    assert np.isfinite(r.state_fdr).all() and np.isfinite(r.states.doubt).all() and not r.state_sig.any()


def plain(C, by_leaf, held, P, W, X0, x, sets, alike=False):
    """Table.statistics in the simplest words: one set, one gene and one donor at a time."""
    D, G = C.shape
    T = C.sum(axis=1)
    N0 = np.column_stack([np.ones(D), X0])
    u, s, _ = np.linalg.svd(N0, full_matrices=True)
    B = u[:, int((s > 1e-10 * s[0]).sum()):]
    nf, depth = B.shape[1], np.median(T)
    profile, scatter, reach = P / P.sum(), W / P.sum() * depth, T / depth
    A = np.array([[(d == e) - sum(held[l, d] / T[d] * held[l, e] / held[l].sum() for l in range(len(held))) for e in range(D)] for d in range(D)])          # what is left of a shift of donor e in d
    counting, between = B.T @ A @ np.diag(1 / reach) @ B, np.eye(nf)
    m = profile * depth
    noise, square = scatter * np.trace(counting) / nf, m ** 2 * np.trace(between) / nf

    def common(ss):                                                  # b of ss / nf = noise + b square, each gene weighted by the inverse square of what is expected
        score = lambda b: np.sum(square * (ss / nf - noise - b * square) / (noise + b * square) ** 2)
        b = brentq(score, 0, np.max((ss / nf - noise) / square), xtol=1e-15, rtol=1e-12)
        return b, noise + b * square

    def expected(effect):                                            # profiles of the leaves, once what each donor makes more of has been taken out, in the donor's own proportions
        return np.array([[sum(held[l, d] / T[d] * by_leaf[l, g] / sum(held[l, e] * effect[e, g] for e in range(D)) for l in range(len(held))) for g in range(G)] for d in range(D)])

    own = expected(np.ones((D, G)))
    for _ in range(12):
        b, _ = common(((B.T @ ((C / T[:, None] - own) * depth)) ** 2).sum(axis=0))
        own = expected(1 + (C / T[:, None] / own - 1) * b / (b + (scatter / m) / reach[:, None] / (own * depth)))       # as far as counting does not explain it
    b, _ = common(((B.T @ ((C / T[:, None] - own) * depth)) ** 2).sum(axis=0))
    y = np.zeros((D, G))
    for d, g in np.ndindex(D, G):
        shift = scatter[g] / m[g] / (4 * b * reach.min())
        lost = scatter[g] / m[g] / reach[d] * (own[d, g] * depth) / (2 * (own[d, g] * depth + shift))          # exact donor-specific 2nd-order Taylor term
        y[d, g] = (m[g] + shift) * (math.log(C[d, g] / reach[d] + lost + shift) - math.log(own[d, g] * depth + shift))
    Y, var = B.T @ y, scatter + b * m ** 2
    for _ in range(40):                                              # the shift that all genes of a donor have in common, from those that vary least
        Y = Y - np.outer(Y @ (m / var) / np.sum(m ** 2 / var), m)
        ss = (Y ** 2).sum(axis=0)
        b, e = common(ss)
        z = np.log(ss / nf / e)
        excess = np.var(z, ddof=1) - polygamma(1, nf / 2)
        if excess > 1e-6:
            lo, hi = 1e-2, 5e5
            for _ in range(200):
                mid = math.sqrt(lo * hi)
                lo, hi = (mid, hi) if polygamma(1, mid) > excess else (lo, mid)
            d0, s0 = 2 * lo, math.exp(np.mean(z - digamma(nf / 2) + math.log(nf / 2)) + digamma(lo) - math.log(lo))
        else:
            d0, s0 = 1e6, math.exp(np.mean(z - digamma(nf / 2) + math.log(nf / 2)))
        var = np.maximum((d0 * s0 * e + ss) / (d0 + nf), noise)
    weight = (m / var) ** 2
    K = sum(w_ * np.outer(y_, y_) for w_, y_ in zip(weight, Y.T))
    mu = np.trace(K) / nf
    spread = np.sum((K - mu * np.eye(nf)) ** 2)
    rho = max(min(max((sum(np.sum((w_ * np.outer(y_, y_)) ** 2) for w_, y_ in zip(weight, Y.T)) - np.sum(K ** 2) / G), 0) / spread, 1), 1e-6)
    K = (1 - rho) * K + rho * mu * np.eye(nf)
    weight = np.array([(m[g] / e[g]) ** 2 * min(1, f_law.ppf(1 - 1 / G, nf, d0) * s0 * nf * e[g] / ss[g]) for g in range(G)])                    # even over the genes
    raw = sum(w_ * np.outer(y_, y_) for w_, y_ in zip(weight, Y.T))
    load = [B[d] for d in range(D)]                                  # what a change of donor d alone looks like
    left = np.array([a @ (raw - np.sum(weight * scatter) * counting) @ a for a in load])                      # what the donors have of all genes' squares, counting taken out
    mix = np.array([[(a @ other) ** 2 for other in load] for a in load])
    room, level = np.array([a @ a for a in load]), left.sum() / mix.sum()
    off, chance = left - level * mix.sum(axis=1), 2 * np.sum(weight ** 2 * noise * (2 * e - noise))
    beyond = max(1 - chance * (D - 1) / np.sum((off / room) ** 2), 0) if level > 0 else 0
    near = 2 * np.sum((weight * ss) ** 2) / np.sum(weight * ss) ** 2                                          # beforehand 1 +- 1, and known from so many genes
    root = np.linalg.cholesky(mix + near * np.eye(D))
    own_var = lsq_linear(root.T, np.linalg.solve(root, mix.sum(axis=1) + near + (beyond * off / level if beyond else 0)), (0, np.inf), tol=1e-14).x        # none is negative
    if alike or sum(own_var[d] * load[d] @ load[d] for d in range(D)) <= 1e-12 * np.trace(between):
        own_var = np.ones(D)
    else:
        own_var = own_var * np.trace(between) / sum(own_var[d] * load[d] @ load[d] for d in range(D))
        own_var = np.maximum(own_var, min(max(float(near), 1e-4), 0.05))
        own_var = own_var * np.trace(between) / sum(own_var[d] * load[d] @ load[d] for d in range(D))
    t2, design, nu, out = np.zeros((len(sets), G)), np.zeros((len(sets), 2)), d0 + nf - 1, np.zeros((len(sets), 2))
    wide = lambda a: sum(own_var[d] * (a @ load[d]) ** 2 for d in range(D))
    for j, x_ in enumerate(sets):
        v = B.T @ x_
        length = np.linalg.norm(v)
        v = v / length
        a = np.linalg.solve(K, v)
        a = a / (a @ v)
        design[j] = a @ counting @ a / length ** 2, wide(a) / length ** 2
        for g in range(G):
            over = ss[g] - (v @ Y[:, g]) ** 2
            expected = scatter[g] * (np.trace(counting) - v @ counting @ v) + b * m[g] ** 2 * (np.trace(between) - wide(v))
            floor = scatter[g] * (a @ counting @ a)
            t2[j, g] = (a @ Y[:, g]) ** 2 / max(((nf - 1) * over / expected + d0 * s0) / nu * (floor + b * m[g] ** 2 * wide(a)), floor)
        even = weight * (e / m) ** 2 / e                             # the second question
        out[j, 1] = math.log(np.sum(even * (v @ Y) ** 2) / np.sum(even * (scatter * (v @ counting @ v) + b * m ** 2 * wide(v))))
    usual, total = design.mean(axis=0), scatter * np.trace(counting) + b * m ** 2 * np.trace(between)        # what is known about a gene: from all its squares, whatever the labels
    var = np.array([max((usual[0] * scatter[g] + usual[1] * b * m[g] ** 2) * (d0 * s0 + nf * ss[g] / total[g]) / (d0 + nf), usual[0] * scatter[g]) / m[g] ** 2 for g in range(G)])
    tells = ex.SIZES[0] / (var + ex.SIZES[0])
    under = np.array([[max(tells[t < f_law.ppf(p, 1, nu)].sum() / tells.sum(), 0.5 / G) for p in (0.5, 0.9)] for t in t2])
    part = under[:, 0] / under[:, 1]                                 # of the genes below the upper tenth of their law, those below its median
    law = lambda l: f_law.cdf(f_law.ppf(0.5, 1, nu) / math.exp(l), 1, nu) / f_law.cdf(f_law.ppf(0.9, 1, nu) / math.exp(l), 1, nu)
    scale = np.array([brentq(lambda l: law(l) - p, -3, 3) if law(3) < p < law(-3) else 3 * np.sign(law(0) - p) for p in part])
    error = np.mean([p * (1 - p) / u / ((law(l + 1e-3) - law(l - 1e-3)) / 2e-3) ** 2 for p, (_, u), l in zip(part, under, scale)]) * np.sum(tells ** 2) / tells.sum() ** 2
    scale = np.exp(scale.mean() + max(1 - error / np.var(scale, ddof=1), 0) * (scale - scale.mean()))         # as far as it varies by more than its error
    share = G ** -0.5
    for j in range(len(sets)):
        effect, each = np.sqrt(t2[j] / scale[j] * var), []
        for size in ex.SIZES:                                        # a community's genes change by one size or by the other
            bf = [student.logpdf(effect[g], nu, 0, math.sqrt(var[g] + size)) - student.logpdf(effect[g], nu, 0, math.sqrt(var[g])) for g in range(G)]
            each.append(sum(np.logaddexp(math.log(1 - share), math.log(share) + a) for a in bf))
        out[j, 0] = max(each) + math.log(np.mean(np.exp(np.array(each) - max(each))))
    return out


def test_a_community_that_cannot_be_tested_has_no_genes():
    """Three donors are too few: no reference sets, and nothing to report, but no failure where genes are named."""
    C, x = np.random.default_rng(0).poisson(5.0, (3, 40)).astype(float), np.array([0.0, 0.0, 1.0])
    P = C.sum(axis=0)
    table = ex.Table(C, P[None], C.sum(axis=1)[None], P, P, np.ones((3, 1)), x, ex.References(x - x.mean(), np.zeros(3), 0.05, np.random.default_rng(0)), np.arange(40))
    assert table.sets == 0 and len(table.genes) == 0


def test_statistics_agree_with_a_plain_reference():
    rng = np.random.default_rng(0)
    for D, G, covariates, alpha in ((9, 300, 0, 0.5), (14, 300, 2, 0.5), (6, 60, 0, 0.09)):              # the last: too few ways to deal the labels out, so random directions
        x, X0 = np.r_[np.zeros(D // 2), np.ones(D - D // 2)], np.column_stack([np.ones(D), rng.normal(size=(D, covariates))])
        p, share = rng.dirichlet(np.full(G, 5.0), 3), np.where(x[:, None] > 0, [0.3, 0.3, 0.4], [0.5, 0.3, 0.2]) * rng.uniform(0.7, 1.3, (D, 3))         # three leaves, one arm has more of the first
        rate = np.exp(rng.normal(0, 0.4, (D, G)) * rng.uniform(0.8, 1.2, D)[:, None]) * rng.uniform(5000, 20000, D)[:, None]
        parts = rng.poisson(p[:, None, :] * rate * share.T[:, :, None]).astype(float)                                                               # leaves x donors x genes
        C, by_leaf, held = parts.sum(axis=0), parts.sum(axis=1), parts.sum(axis=2)
        P, W = C.sum(axis=0), C.sum(axis=0) * rng.uniform(0.9, 1.3, G)
        refs = ex.References(x - X0 @ np.linalg.lstsq(X0, x, rcond=None)[0], np.zeros(D), alpha, np.random.default_rng(1))
        assert refs.few == (D == 6)
        table = ex.Table(C, by_leaf, held, P, W, X0, x, refs, np.arange(C.shape[1]))
        sets = refs(x, np.ones(D, bool))
        got, want = table.statistics(), plain(C, by_leaf, held, P, W, X0, x, sets, refs.few)
        np.testing.assert_allclose(got, want, rtol=5e-3, atol=5e-3)


def test_sums_over_genes():
    """By a polynomial and gene by gene for those far out, against the likelihood ratio of Student's t: normal under a normal prior, both scaled by the same variance."""
    from scipy.stats import t as student
    rng = np.random.default_rng(0)
    for nu, share in ((4.0, 0.03), (17.0, 0.01), (300.0, 0.005)):
        t = rng.standard_t(nu, (50, 300)) * np.r_[10.0, np.ones(49)][:, None]
        t[1], t[2, :3] = 0, (200, -30, 2.999)
        r = np.exp(rng.normal(2, 3, 300))
        r[:2] = 0, 1e6
        want = np.log(1 - share + share * np.exp(np.minimum(student.logpdf(t, nu, scale=np.sqrt(1 + r)) - student.logpdf(t, nu), 700))).sum(axis=1)
        np.testing.assert_allclose(ex.sums(np.square(t).astype(np.float32), r, nu, share), want, rtol=1e-4, atol=1e-2)


def test_sums_over_cells():
    rng = np.random.default_rng(1)
    X = sp.random(300, 40, 0.2, format="csr", random_state=0, data_rvs=lambda n: rng.integers(1, 9, n)).astype(np.int32)
    leaf, depth, dense = rng.integers(5, size=300), np.asarray(X.sum(axis=1), float).ravel(), X.toarray().astype(float)
    P, W = ex.leaf_tables(X, leaf, depth, 6, 3, together=500)         # leaf 5 holds no cell
    assert not P[5].any() and not W[5].any()
    for l in range(5):
        c, d = dense[leaf == l], depth[leaf == l]
        p = c.sum(axis=0) / d.sum()
        np.testing.assert_allclose(P[l], c.sum(axis=0))
        np.testing.assert_allclose(W[l], ((c - p * d[:, None]) ** 2).sum(axis=0), rtol=1e-9, atol=1e-9)
    rows = rng.permutation(300)[:120]
    np.testing.assert_allclose(ex.summed(X, leaf[rows], 5, rows).toarray(), [dense[rows][leaf[rows] == l].sum(axis=0) for l in range(5)])
    key, cells = rng.random(300), rng.permutation(300)
    start, stop, keep = np.array([0, 50, 90, 200]), np.array([50, 90, 90, 300]), np.array([7, 40, 0, 1])
    got = ex.lowest(cells, start, stop, key, keep)
    want = [np.sort(cells[a:b][np.argsort(key[cells[a:b]])[:k]]) for a, b, k in zip(start, stop, keep)]
    assert np.array_equal(np.concatenate([np.sort(g) for g in np.split(got, np.cumsum(keep)[:-1])]), np.concatenate(want))


def test_references_deal_the_contrast_out_within_strata():
    x, stratum = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1.0]), np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    r = ex.References(x, stratum, 0.05, np.random.default_rng(0))
    sets = r(x, np.ones(10, bool))
    assert not r.few and np.array_equal(sets[0], x) and len(np.unique(sets, axis=0)) == len(sets) == 60       # 6 x 20 ways, half of them mirror images of the others
    assert (sets[:, :4].sum(axis=1) == 2).all() and (sets[:, 4:].sum(axis=1) == 3).all()
    part = r(x[[0, 2, 5, 6]], np.isin(np.arange(10), [0, 2, 5, 6]))  # among the donors of a community the values of these donors
    assert (part[:, :2].sum(axis=1) == 1).all() and (part[:, 2:].sum(axis=1) == 1).all()
    many = ex.References(np.arange(30.0), np.zeros(30), 0.05, np.random.default_rng(0))
    assert many.numbers.shape == (475, 30) and np.array_equal(np.sort(many(np.arange(30.0), np.ones(30, bool)), axis=1), np.tile(np.arange(30.0), (476, 1)))
    few = ex.References(np.array([0, 0, 0, 1, 1, 1.0]), np.zeros(6), 0.05, np.random.default_rng(0))
    assert few.few and few.numbers.shape == (475, 6) and not ex.References(np.array([0, 0, 0, 1, 1, 1.0]), np.zeros(6), 0.1, np.random.default_rng(0)).few


def test_every_dealing_is_judged_as_the_study_is():
    """Whichever row comes first: the evidence for it stays with it, to the last digits."""
    rng = np.random.default_rng(0)
    for sets, nodes in ((300, 40), (35, 9), (19, 1)):
        T = 0.6 * rng.standard_normal((1 + sets, 1, 2)) + rng.standard_normal((1 + sets, nodes, 2)) ** 2
        T[3, 0], order = np.nan, rng.permutation(1 + sets)
        np.testing.assert_allclose(ex.evidence(T[order]), ex.evidence(T)[order], rtol=0, atol=1e-9)
        assert np.all(np.isfinite(ex.evidence(T)))


def test_evidence_is_worth_one_on_average_where_nothing_changed():
    p = (np.arange(10 ** 6) + 0.5) / 10 ** 6
    values = np.exp(ex.calibrated(np.log(p)))
    assert abs(values.mean() - 1) < 0.15 and (np.diff(values) <= 0).all() and np.isfinite(ex.calibrated(np.array([0.0, -1e-12, -800.0]))).all()
    T = np.random.default_rng(0).standard_normal((476, 60, 2))
    T[0, 7] += 9
    T[:, 5] = np.nan
    T[:, 6] = 3.0
    e = ex.evidence(T)
    assert e[0].argmax() == 7 and e[0, 7] > 10 and np.allclose(e[:, 5:7], 0) and 0.5 < np.exp(np.delete(e[1:], (5, 6, 7), axis=1)).mean() < 2


def test_genes_that_only_give_way_to_others_are_not_called():
    rng = np.random.default_rng(3)
    donor, arm = np.repeat(np.arange(8), 120), np.r_[np.zeros(4, int), np.ones(4, int)]
    share = np.exp(rng.normal(0, 1, 300))
    share[:10] *= 15
    raised = share.copy()
    raised[:10] *= 4                                                 # a tenth of the molecules become two fifths: all other genes lose a third of their share
    C = np.array([rng.poisson(2500 * p / p.sum() * np.exp(rng.normal(0, 0.1, 300))) for p in np.where(arm[donor][:, None] == 1, raised, share)])
    r = run(rng.normal(size=(960, 4)).astype(np.float32), sp.csr_matrix(C.astype(np.int32)), donor, arm)
    assert r.state_sig.mean() > 0.95 and share[:10].sum() / share.sum() > 0.2
    table = r.states.genes.drop_duplicates("gene").set_index("gene")
    assert (table["fdr"].reindex(range(10)) <= 0.05).all()
    assert (table["fdr"].reindex(range(10, 300)) <= 0.05).sum() <= 5
    assert abs(table["lfc"].reindex(range(10)).median() - 2) < 0.3 and abs(table["lfc"].reindex(range(10, 300)).median()) < 0.1


def test_a_program_in_which_donors_differ_anyway_can_change_too():
    """Sixty donors differ in the activity of a program of genes; in one arm it is raised. Read along K^-1 x alone the program would be taken for a difference by chance."""
    rng = np.random.default_rng(4)
    D, cells, G = 60, 40, 300
    donor, arm = np.repeat(np.arange(D), cells), np.repeat([0, 1], D // 2)
    loading = np.where(np.arange(G) < 60, rng.normal(0.5, 0.1, G), 0.0)
    activity = rng.normal(0, 1, D) + 1.5 * arm
    share = np.exp(rng.normal(0, 1, G)) * np.exp(np.outer(activity, loading) + rng.normal(0, 0.1, (D, G)))
    C = rng.poisson(2000 * (share / share.sum(axis=1, keepdims=True))[donor])
    r = run(rng.normal(size=(len(donor), 3)).astype(np.float32), sp.csr_matrix(C.astype(np.int32)), donor, arm)
    table = r.states.genes.drop_duplicates("gene").set_index("gene")
    assert r.state_sig.mean() > 0.95 and (table["fdr"].reindex(range(60)) <= 0.05).mean() > 0.8 and (table["fdr"].reindex(range(60, G)) <= 0.05).mean() < 0.1
    assert (table["lfc"].reindex(range(60)) > 0.5).mean() > 0.9


def test_the_strongest_evidence_has_no_ceiling():
    T = np.random.default_rng(0).standard_normal((476, 40, 8))
    T[0, 0], T[0, 1] = 60, 600                                       # with the value itself in mean and standard deviation both would be sqrt(476) standard deviations out
    e = ex.evidence(T)[0]
    assert 50 < e[0] < e[1] / 5


def test_a_leaf_without_cells_changes_nothing():
    """A leaf of the soft partition may be the nearest one of no cell at all."""
    Z, X, donor, kind, arm, _ = cohort(11, change=0.4, genes=200, cells=60)
    qm = run(Z, X, donor, arm).manifold
    M, design = len(qm.leaf_masses), np.column_stack([np.ones(16), arm])
    more = lambda a: np.concatenate([a, a[-1:]])                     # the last leaf twice, its cells all in the first copy
    gram = more(more(qm.gram_leaves).T).T
    gram[M, :M] = gram[:M, M] = 0.5 * gram[M - 1, :M]
    test = ex.StateTest(X, qm.donor_codes, design, 1)
    infer = lambda qm: (lambda look: test.result(look, qm, look.p[qm.cell_leaf_hard]))(test.look(X, qm.cell_leaf_hard, qm))
    a, b = (infer(SimpleNamespace(donor_codes=qm.donor_codes, cell_leaf_hard=qm.cell_leaf_hard, leaf_masses=np.ones(n), gram_leaves=g, leaf_centroids=c, leaf_iso_vars=v))
            for n, g, c, v in ((M, qm.gram_leaves, qm.leaf_centroids, qm.leaf_iso_vars), (M + 1, gram, more(qm.leaf_centroids) + np.r_[np.zeros(M), 1.0][:, None], more(qm.leaf_iso_vars))))
    assert np.array_equal(a.p <= 0.05, b.p[:M] <= 0.05) and (a.p <= 0.05).any() and np.isfinite(b.doubt).all()
    key = lambda r: r.genes[r.genes["fdr"] <= 0.05].drop_duplicates("gene").set_index("gene")["lfc"].sort_index()
    assert np.array_equal(np.unique(a.communities["n_cells"]), np.unique(b.communities["n_cells"])) and np.array_equal(key(a).index, key(b).index)


def test_donors_of_one_arm_may_differ_more_from_each_other():
    """Nothing changed on average, but the donors of one arm are more variable. Judged with an error common to all donors every one of these studies would be called."""
    called = genes = 0
    for s in range(12):
        rng = np.random.default_rng(100 + s)
        D, cells, G = 20, 30, 250
        arm, spread = np.repeat([0, 1], D // 2), np.repeat([0.2, 0.5], D // 2)
        share = rng.lognormal(0, 0.7, G) * np.exp(rng.normal(0, 1, (D, G)) * spread[:, None])
        donor = np.repeat(np.arange(D), cells)
        C = rng.poisson(share[donor] * rng.uniform(4, 16, D)[donor][:, None])
        r = run(rng.normal(size=(len(donor), 3)).astype(np.float32), sp.csr_matrix(C.astype(np.int32)), donor, arm)
        called += r.state_sig.any()
        genes += r.states.communities["n_genes"].sum() > 0
    assert called <= 3 and genes <= 2


def test_three_donors_a_side_are_called_as_often_as_said():
    """The labels of 3 against 3 donors can be dealt out in 10 ways, so random directions stand for the contrast: that takes donors to be alike, and then the statistic has to do so, too. With a
    variance of its own for every donor, 1 study in 10 was called at 5 %."""
    called, x = 0, np.repeat([0.0, 1.0], 3)
    for seed in range(300):
        rng = np.random.default_rng([seed, 3])
        C = rng.poisson(rng.dirichlet(np.ones(150)) * np.exp(rng.normal(0, 0.4, (6, 150))) * 3e5).astype(float)
        P, T = C.sum(axis=0), C.sum(axis=1)
        refs = ex.References(x - 0.5, np.zeros(6), 0.05, rng)
        table = ex.Table(C, P[None], T[None], P, P, np.ones((6, 1)), x, refs, np.arange(150))
        assert refs.few
        found = ex.evidence(table.statistics()[:, None])[:, 0]
        called += np.mean(found >= found[0]) <= 0.05
    assert called <= 24                                              # 15 expected, standard deviation 3.8


def test_more_variable_donors_on_one_side_are_no_change():
    """However many genes: the t values of one contrast are measured against each other. Else most of these studies would be called."""
    G = 3000
    for n0, n1 in ((10, 10), (5, 15), (15, 5)):
        D, high = n0 + n1, 0
        x, spread = np.repeat([0.0, 1.0], (n0, n1)), np.repeat([0.5, 0.2], (n0, n1))
        for s in range(40):
            rng = np.random.default_rng(s)
            profile = rng.dirichlet(np.full(G, 2.0))
            C = rng.poisson(profile * np.exp(rng.normal(size=(D, G)) * spread[:, None] * rng.gamma(4, 0.25, G)) * rng.uniform(2e6, 4e6, D)[:, None]).astype(float)
            T, P = C.sum(axis=1), C.sum(axis=0)
            t = ex.Table(C, P[None], T[None], P, P, np.ones((D, 1)), x, ex.References(x - x.mean(), np.zeros(D), 0.2, rng), np.arange(G))
            seen = t.statistics()
            high += ex.evidence(seen[:, None])[:, 0].argsort()[::-1][:max(len(seen) // 20, 1)].tolist().count(0)
        assert high <= 6                                             # two are expected


def test_the_study_is_treated_as_its_sets_are():
    """The statistic is a function of the counts and of one way to deal the labels: whichever of them is called the study, the numbers are the same. So relabelling is exact."""
    rng, D, G = np.random.default_rng(0), 9, 400
    C = rng.poisson(rng.dirichlet(np.ones(G)) * np.exp(rng.normal(0, 0.5, (D, G))) * rng.uniform(5e3, 5e4, D)[:, None]).astype(float)
    C = C[:, C.sum(axis=0) > 0]
    T, P, dealt = C.sum(axis=1), C.sum(axis=0), np.array([rng.permutation(np.repeat([0.0, 1.0], (4, 5))) for _ in range(12)])

    def seen(order):
        rows = dealt[order]
        refs = lambda value, present: rows - rows.mean(axis=1, keepdims=True)
        refs.few = False
        return ex.Table(C, P[None], T[None], P, P, np.ones((D, 1)), rows[0], refs, np.arange(len(P))).statistics()
    order = np.array([7, 3, 0, 1, 2, 4, 5, 6, 8, 9, 10, 11])
    np.testing.assert_allclose(seen(order), seen(np.arange(12))[order], rtol=1e-6)


def test_the_variance_of_every_donor():
    rng = np.random.default_rng(0)
    for D, X0 in ((10, np.ones((10, 1))), (40, np.column_stack([np.ones(40), rng.normal(size=40)]))):
        true, B = np.exp(rng.normal(0, 0.8, D)), np.linalg.svd(X0, full_matrices=True)[0][:, X0.shape[1]:]
        Y, seen = B.T @ (rng.normal(size=(D, 20000)) * np.sqrt(true)[:, None]), np.square(B).sum(axis=1)
        np.testing.assert_allclose(ex.Table.variances(Y @ Y.T / 20000, B, 0.0, 2 / 20000), true / (true @ seen / seen.sum()), rtol=0.12)
        for left in (0.98, 1.0, 1.02):                               # nothing but counting noise, of variance 1 in every gene: donors do not differ, whether a little more is left or less
            rows = [B.T @ rng.normal(size=(D, 2000)) for _ in range(20)]
            assert np.median([ex.Table.variances(Y @ Y.T - left * 2000 * np.eye(len(Y)), B, 2 * 2000.0, 2 / 2000).std() for Y in rows]) < 0.1



def test_the_scale_does_not_tell_donors_of_different_depth_apart():
    """Donors alike in everything but depth, at 100 to 0.1 molecules of a gene: no gene seems to differ between the deep and the shallow half by more than its counting error."""
    rng = np.random.default_rng(0)
    D, G = 40, 6000
    level, reach = np.tile(np.geomspace(100, 0.1, 6), 1000), np.repeat([1.8, 0.2], D // 2)
    C = rng.poisson(level * reach[:, None] * np.exp(rng.normal(0, 0.2, (D, G)))).astype(float)
    x = np.repeat([0.0, 1.0], D // 2)
    refs = ex.References(x - 0.5, np.zeros(D), 0.05, np.random.default_rng(1))
    t = ex.Table(C, C.sum(axis=0)[None], C.sum(axis=1)[None], C.sum(axis=0), C.sum(axis=0), np.ones((D, 1)), x, refs, np.arange(C.shape[1]))
    b, r = (a[0] for a in list(t.read(slice(1), slice(None)))[1])
    z = (b * np.sqrt(r))
    for k in range(6):
        assert abs(z[np.isin(t.genes, np.arange(k, G, 6))].mean()) < 0.25


def test_donors_that_are_the_same():
    """Genes that do not differ between donors at all say nothing of how genes vary, and donors that are the same in all genes cannot be told apart: no crash, and nothing is called."""
    rng = np.random.default_rng(0)
    cells, D, G = rng.poisson(rng.gamma(0.5, 4.0, 200) + 0.05, (40, 200)), 8, 200
    cells += rng.multinomial(2 ** 15 - cells.sum(), np.full(cells.size, 1 / cells.size)).reshape(cells.shape)                       # a power of two: no rounding, what differs is exactly 0
    donor, arm, Z = np.repeat(np.arange(D), 40), np.repeat([0, 1], 4), rng.normal(size=(40, 4)).astype(np.float32)
    same = np.tile(cells, (D, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = run(np.zeros((40 * D, 2), dtype=np.float32), sp.csr_matrix(same.astype(np.int32)), donor, arm)
        assert not r.state_sig.any() and np.isfinite(r.state_fdr).all() and np.isfinite(r.state_doubt).all()
        some = same.copy()                                           # half of the genes differ, and a tenth of all change
        some[:, 100:] = rng.poisson((cells[:, 100:].mean(axis=0) + 1) * np.exp(rng.normal(0, 0.2, (D, 100)))[donor] * np.where((arm[donor] == 1)[:, None] & (np.arange(100) < 20), 4.0, 1.0))
        r = run(np.tile(Z, (D, 1)), sp.csr_matrix(some.astype(np.int32)), donor, arm)
    named = r.states.genes[r.states.genes["fdr"] <= 0.05]["gene"]
    assert np.isfinite(r.state_fdr).all() and r.state_sig.mean() > 0.95 and np.isin(np.arange(100, 120), named).mean() > 0.9 and (named < 100).sum() <= 2


def two_kinds(seed, shares, D=12, cells=150, G=800, change=0):
    """Donors differ in every gene, by the same factor in both of two kinds of cells that have marker genes; the kinds are as frequent as shares says in either arm. A community of both."""
    rng = np.random.default_rng([5, seed])
    profile = np.tile(rng.lognormal(0, 1.3, G), (2, 1)) * np.where(rng.random((2, G)) < 0.2, 4.0, 1.0)
    arm, donor = np.arange(D) % 2, np.repeat(np.arange(D), cells)
    kind = (rng.random(len(donor)) < np.array(shares)[arm][donor]).astype(int)
    factor = np.exp(rng.normal(0, 0.25, (D, G)))
    factor[arm == 1, :change] *= 0.5
    p = profile[kind] * factor[donor]
    X = sp.csr_matrix(rng.poisson(p / p.sum(axis=1, keepdims=True) * rng.lognormal(math.log(2000), 0.3, len(donor))[:, None]).astype(np.int32))
    x = arm.astype(float)
    states = ex.States(X, donor, kind, np.array([[0, 1]]), np.ones((D, 1)), x, ex.References(x, np.zeros(D), 0.05, rng), seed)
    found = states.table(2).statistics()
    return [np.mean(found[:, k] >= found[0, k]) for k in (0, 1)]


def test_other_shares_of_two_kinds_are_no_change_in_their_community():
    """Only the shares of two kinds of cells differ, 80 : 20 against 20 : 80. A donor makes up most of its frequent kind; were it compared with a profile that is mostly its own, what is left
    of its differences would be small along the arms, but not in genes that only one kind has, and these would seem to change (more than half of such studies)."""
    p = np.array([two_kinds(seed, (0.2, 0.8)) for seed in range(40)])
    assert ((p <= 0.05).sum(axis=0) <= 6).all()                      # two are expected; seven or more in 3 of 1,000
    assert max(two_kinds(0, (0.2, 0.8), change=80)) <= 0.05          # and a change is seen in spite of it


def test_jensen_correction_vanishes_on_absent_leaf_pure_da():
    """Donor-specific Jensen correction must not inject spurious fold changes on pure-DA absent-leaf genes (own=seen=0)."""
    D, G = 12, 60
    x = np.array([0.0] * 6 + [1.0] * 6)
    X0 = np.ones((D, 1))
    rng = np.random.default_rng(7)
    bio = np.exp(rng.normal(0.0, 0.5, (D, 40)))
    bio[:6] /= bio[:6].mean(axis=0, keepdims=True)
    bio[6:] /= bio[6:].mean(axis=0, keepdims=True)
    C_l0 = np.zeros((D, G)); C_l0[:, :40] = 20.0 * bio
    C_l0[:6, :40] *= 1.5
    C_l1 = np.zeros((D, G)); C_l1[6:, 40:] = 20.0
    C = C_l0 + C_l1
    prof = np.vstack([C_l0.sum(axis=0), C_l1.sum(axis=0)])
    held = np.vstack([C_l0.sum(axis=1), C_l1.sum(axis=1)])
    P = C.sum(axis=0); W = P * 1.5
    refs = ex.References(x, np.zeros(D), 0.05, np.random.default_rng(0))
    tbl = ex.Table(C, prof, held, P, W, X0, x, refs, np.arange(G))
    b_plain, _ = list(tbl.changes(slice(1)))[1]
    g_l1 = tbl.genes >= 40
    assert g_l1.any()
    assert float(np.max(np.abs(b_plain[0, g_l1]))) < 1e-3


def test_genes_handles_untested_nodes_and_all_zero_shares():
    """StateTest.genes must filter untested nodes, never desync community IDs, and never emit -inf on all-zero shares."""
    D, G = 12, 30
    rng = np.random.default_rng(99)
    X = sp.csr_matrix(rng.poisson(5, size=(240, G)).astype(np.float32))
    X0 = np.ones((D, 1)); x = np.array([0.0] * 6 + [1.0] * 6)
    refs = ex.References(x, np.zeros(D), 0.05, np.random.default_rng(0))

    class _DummyST:
        alpha = 0.05
        per_unit = 1.0
        _looks = 1

    # (a) All-zero shares -> empty DataFrame, zero -inf
    st1 = ex.States(X, np.repeat(np.arange(D), 20), np.zeros(240, dtype=np.int32), np.empty((0, 2), dtype=np.int64), X0, x, refs, seed=0)
    look1 = ex.Look(st1, np.empty(0, dtype=np.int64), np.array([10.0]), np.array([0.1]), np.array([0.01]), np.array([0.01]), np.array([0.1]))
    df1 = ex.StateTest.genes(_DummyST(), look1, np.array([True]), np.array([0]))
    assert len(df1) == 0 or np.all(np.isfinite(df1["evidence"]))

    # (b) Untested node 0 (only 2 donors) + tested node 1 (all 12 donors) -> must not crash or report untested node 0
    leaf2 = np.repeat([0, 1], 120).astype(np.int32)
    donor2 = np.r_[np.repeat([0, 1], 60), np.repeat(np.arange(D), 10)]
    st2 = ex.States(X, donor2, leaf2, np.array([[0, 1]], dtype=np.int64), X0, x, refs, seed=0)
    look2 = ex.Look(st2, np.array([2, 2]), np.array([10.0, 10.0]), np.array([0.1, 0.1]), np.array([0.01, 0.01]), np.array([0.01, 0.01]), np.array([0.1, 0.1]))
    df2 = ex.StateTest.genes(_DummyST(), look2, np.array([True, True]), np.array([0, 1]))
    assert 0 not in set(df2["community"].tolist())
    assert len(df2) == 0 or np.all(np.isfinite(df2["evidence"]))

    # (c) shares() on huge lbf keeps 1 - w.sum() >= 0 and finite
    w_big = ex.shares(np.full((2, 50), 60.0, dtype=np.float32))
    assert np.all(np.isfinite(w_big)) and w_big.sum() <= 1.0 + 1e-6


def test_variances_stay_strictly_positive_under_indefinite_K():
    """Table.variances must keep donor variances strictly positive so among stays full rank even for indefinite K."""
    D = 10
    U, _, _ = np.linalg.svd(np.ones((D, 1)), full_matrices=True)
    B = U[:, 1:]
    K_indef = (B.T * np.array([10.0] + [-0.5] * (D - 1))) @ B
    v = ex.Table.variances(K_indef, B, chance=1e-6, weak=2.0 / 10000.0)
    among = (B.T * v) @ B
    assert float(v.min()) > 0.0 and float(np.linalg.eigvalsh(among).min()) > 0.0


def test_freedman_lane_continuous_nuisance_and_gene_ref_budget():
    """Table.__init__ permutes raw x[ok] (matching V[0] under continuous nuisance), and genes() keeps full budget when looks=4."""
    D = 16
    x = np.array([0.0] * 8 + [1.0] * 8)
    age = np.linspace(-2.0, 2.0, D) + 1.5 * x
    X0 = np.column_stack([np.ones(D), age])
    rng = np.random.default_rng(11)
    C = rng.poisson(30.0, size=(D, 40)).astype(np.float64)
    refs = ex.References(x, np.zeros(D), 0.05, np.random.default_rng(0))
    tbl = ex.Table(C, C.sum(axis=0, keepdims=True), C.sum(axis=1, keepdims=True).T, C.sum(axis=0), C.sum(axis=0), X0, x, refs, np.arange(40))
    # Verify V[1:] equals normalized references(x, all) @ B (NOT references(x_resid, all) @ B)
    from fulcrum.glmm import nuisance_basis
    _, B = nuisance_basis(np.column_stack([np.ones(D), X0]), rtol=1e-10, full_matrices=True)
    V_exp = refs(x, np.ones(D, dtype=bool)) @ B
    V_exp = V_exp[tbl.good] / np.linalg.norm(V_exp[tbl.good], axis=1, keepdims=True)
    np.testing.assert_allclose(tbl.V, V_exp.astype(np.float32), atol=1e-6)

    # Full gene reference budget when looks=4
    r_full = ex.References(x, np.zeros(D), 0.05, np.random.default_rng(0), looks=1)
    r_look = ex.References(x, np.zeros(D), 0.05, np.random.default_rng(0), looks=4)
    assert len(r_full.numbers) >= 3 * len(r_look.numbers)


def test_in_rows_unsorted_int32_does_not_mutate_caller():
    """in_rows() sorts CSR indices for downstream consumers without mutating a caller's unsorted int32 CSR matrix."""
    from fulcrum.expression import in_rows
    X = sp.csr_matrix(
        (np.array([3, 1, 2, 4], dtype=np.int32),
         np.array([5, 1, 4, 2], dtype=np.int32),
         np.array([0, 2, 4], dtype=np.int32)),
        shape=(2, 8),
    )
    assert not X.has_sorted_indices
    orig_indices = X.indices.copy()
    out = in_rows(X)
    assert out.has_sorted_indices
    assert not X.has_sorted_indices
    np.testing.assert_array_equal(X.indices, orig_indices)


def _cohort_multidof(seed=0, arms=(5, 5, 5), depth_mults=None, kinds=5, cells=160, genes=360,
                     mod_change=0.0, rare_change=0.0, spread=0.14, rare_prob=0.06, blocks=None, block_sd=0.0, kind_embed=False):
    """Multi-group cohort with optional 3x depth confounding, major moderate DE (kind 0), and rare strong DE (last kind)."""
    rng = np.random.default_rng(seed)
    n_groups = len(arms)
    D = sum(arms)
    arm = np.concatenate([np.full(a, g, dtype=np.int64) for g, a in enumerate(arms)])
    depth_mults = (1.0,) * n_groups if depth_mults is None else depth_mults
    probs = np.full(kinds, (1.0 - rare_prob) / max(kinds - 1, 1)) if kinds > 1 else np.array([1.0])
    if kinds > 1:
        probs[-1] = rare_prob
    base = rng.lognormal(-0.4, 0.9, size=genes)
    profile = base[None, :] * np.exp(rng.normal(0.0, 1.25, (kinds, genes)) * (rng.random((kinds, genes)) < 0.25))
    if kinds > 1:
        rm = rng.choice(genes, size=min(35, genes // 4), replace=False)
        profile[-1, rm] *= np.exp(rng.uniform(1.0, 2.0, size=len(rm)))
    donor = np.repeat(np.arange(D, dtype=np.int64), cells)
    kind = rng.choice(kinds, size=len(donor), p=probs)
    own = np.exp(rng.normal(0.0, spread, (D, genes)))
    if blocks is not None:
        own *= np.exp(rng.normal(0.0, block_sd, (int(blocks.max()) + 1, genes)))[blocks]
    p = profile[kind] * own[donor]
    pool = np.flatnonzero(base >= np.quantile(base, 0.30))
    mod_genes = np.empty(0, dtype=np.int64)
    rare_genes = np.empty(0, dtype=np.int64)
    if mod_change or rare_change:
        pick = rng.choice(pool, size=min(55, len(pool)), replace=False)
        if mod_change:
            mod_genes = np.sort(pick[:30])
            p[np.ix_((kind == 0) & (arm[donor] == 1), mod_genes)] *= mod_change
            if n_groups >= 3:
                p[np.ix_((kind == 0) & (arm[donor] == 2), mod_genes)] *= 1.0 / math.sqrt(mod_change)
        if rare_change and kinds > 1:
            rare_genes = np.sort(pick[30:55])
            p[np.ix_((kind == kinds - 1) & (arm[donor] == n_groups - 1), rare_genes)] *= rare_change
    p /= p.sum(axis=1, keepdims=True)
    T = np.exp(rng.normal(math.log(1200.0), 0.35, len(donor))) * np.asarray(depth_mults, dtype=np.float64)[arm][donor]
    counts = rng.poisson(p * T[:, None]).astype(np.int32)
    logs = np.log1p(counts * (1e4 / np.maximum(counts.sum(axis=1), 1.0))[:, None])
    if kind_embed:
        middle = np.array([logs[(kind == k) & (arm[donor] == 0)].mean(axis=0) for k in range(kinds)])
        Z = ((logs - middle.mean(axis=0)) @ np.linalg.svd(middle - middle.mean(axis=0), full_matrices=False)[2][:max(kinds - 1, 1)].T).astype(np.float32)
    else:
        logs -= logs.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(logs, full_matrices=False)
        Z = (U[:, :10] * S[:10]).astype(np.float32)
    return Z, sp.csr_matrix(counts), donor, kind, arm, mod_genes, rare_genes


def test_multidof_q_ge_2_gl_invariance_and_exchangeability():
    """q >= 2 Table & References are strictly GL(q)/reference-level invariant (0.0 drift) and exactly exchangeable under permutations."""
    rng = np.random.default_rng(42)
    D, G = 15, 250
    arm = np.r_[np.zeros(3, int), np.ones(5, int), np.full(7, 2, int)]
    X_A = np.column_stack([(arm == 1).astype(float), (arm == 2).astype(float)])
    X_C = np.column_stack([(arm == 0).astype(float), (arm == 1).astype(float)])
    X_gl = X_A @ np.array([[2.3, -1.7], [0.5, 4.1]]) + np.array([10.0, -3.0])
    C = rng.poisson(rng.dirichlet(np.full(G, 3.0)) * np.exp(rng.normal(0, 0.3, (D, G))) * 1e5).astype(float)
    P, T = C.sum(axis=0), C.sum(axis=1)
    X0 = np.ones((D, 1))
    stats, liks = [], []
    for X_in in (X_A, X_C, X_gl):
        Xc = ex._canonical_target_matrix(X_in)
        refs = ex.References(Xc, np.zeros(D), 0.1, np.random.default_rng(11), q_dim=2)
        tbl = ex.Table(C, P[None], T[None], P, P, X0, Xc, refs, np.arange(G), q_dim=2)
        stats.append(tbl.statistics())
        liks.append(tbl.likelihood(True)[1])
    for i in (1, 2):
        np.testing.assert_array_equal(stats[i], stats[0])
        np.testing.assert_array_equal(liks[i], liks[0])

    # Exact finite-sample exchangeability: permuting rows of the reference array permutes Table.statistics() identically
    D3 = 12
    C3 = rng.poisson(rng.dirichlet(np.full(G, 2.0)) * np.exp(rng.normal(0, 0.4, (D3, G))) * 5e4).astype(float)
    C3 = C3[:, C3.sum(axis=0) > 0]
    P3, T3 = C3.sum(axis=0), C3.sum(axis=1)
    base_arm = np.repeat([0, 1, 2], 4)
    dealt = []
    for _ in range(12):
        pa = rng.permutation(base_arm)
        G_i = np.zeros((D3, 3))
        G_i[np.arange(D3), pa] = 1.0 / math.sqrt(2.0)
        dealt.append(G_i)
    dealt_arr = np.stack(dealt, axis=0)

    def seen(ord_idx):
        arr = dealt_arr[ord_idx]
        refs = lambda val, pres: arr
        refs.few = False
        return ex.Table(C3, P3[None], T3[None], P3, P3, np.ones((D3, 1)), arr[0], refs, np.arange(C3.shape[1]), q_dim=2).statistics()

    perm = np.array([7, 3, 0, 1, 2, 4, 5, 6, 8, 9, 10, 11])
    np.testing.assert_allclose(seen(perm), seen(np.arange(12))[perm], rtol=1e-6, atol=1e-6)


def test_multidof_q_ge_2_planted_signal_rare_pop_and_formats():
    """3-group 3x-depth cohort recovers major moderate DE, rare strong DE, and per-community DE genes across CSR/CSC/dense formats."""
    Z, X, donor, kind, arm, mod_g, rare_g = _cohort_multidof(
        seed=17, arms=(5, 5, 5), depth_mults=(1.0, 1.0, 3.0), cells=180, genes=360, mod_change=0.5, rare_change=0.35
    )
    names = np.array([f"D{d:02d}" for d in range(15)])
    lbls = np.array(["A", "B", "C"])[arm]
    meta = pd.DataFrame({"grp": pd.Categorical(lbls, categories=["A", "B", "C"])}, index=names)
    gnames = np.array([f"G{g:03d}" for g in range(X.shape[1])])
    r = fulcrum.fit_arrays(Z, names[donor], meta, design="~ grp", contrast="grp", X_expr=X, gene_names=gnames, test_intrinsic=True, align="auto", seed=0, device="cpu")
    assert r.states is not None and r.intrinsic is None
    assert r.state_sig[kind == 0].mean() > 0.90
    assert r.state_sig[kind == 4].mean() > 0.85
    assert r.state_sig[(kind != 0) & (kind != 4)].mean() < 0.10
    gtab = r.gene_table(top_n=400)
    assert list(gtab.columns) == ["community", "gene", "lfc", "evidence", "fdr"]
    assert np.all(gtab["lfc"].to_numpy() == 0.0)
    assert np.all(np.isfinite(r.states.communities["size"].to_numpy())) and (r.states.communities["size"] > 0).all()
    called = set(gtab.loc[gtab["fdr"] <= 0.05, "gene"].tolist())
    true_names = {f"G{g:03d}" for g in np.r_[mod_g, rare_g]}
    assert len(called & true_names) / len(true_names) >= 0.55
    assert len(called - true_names) / max(len(called), 1) <= 0.15

    # Exact parity across CSC, dense, and arm-renamed / reordered categories
    for alt_X in (X.tocsc(), X.toarray()):
        r_alt = fulcrum.fit_arrays(Z, names[donor], meta, design="~ grp", contrast="grp", X_expr=alt_X, gene_names=gnames, test_intrinsic=True, align="auto", seed=0, device="cpu")
        np.testing.assert_array_equal(r_alt.state_fdr, r.state_fdr)
    meta_ren = pd.DataFrame({"grp": pd.Categorical(np.array(["Z", "X", "Y"])[arm], categories=["Y", "Z", "X"])}, index=names)
    r_ren = fulcrum.fit_arrays(Z, names[donor], meta_ren, design="~ grp", contrast="grp", X_expr=X, gene_names=gnames, test_intrinsic=True, align="auto", seed=0, device="cpu")
    np.testing.assert_allclose(r_ren.state_fdr, r.state_fdr, rtol=1e-6, atol=1e-6)


def test_multidof_q_ge_2_edge_cases_singleton_tiny_blocks_splines_and_4grp():
    """Verify q >= 2 singleton leverage guard, tiny 2-2-2 rotation, between/within blocks, continuous splines, and 4-group omnibus."""
    # 1. Singleton arm (1 vs 5 vs 5): cleanly abstains via active-donor conditional leverage > 0.90
    Z1, X1, don1, _, arm1, _, _ = _cohort_multidof(seed=21, arms=(1, 5, 5), kinds=3, cells=80, genes=180, mod_change=0.3)
    n1 = np.array([f"D{d:02d}" for d in range(11)])
    m1 = pd.DataFrame({"grp": pd.Categorical(np.array(["A", "B", "C"])[arm1])}, index=n1)
    r1 = fulcrum.fit_arrays(Z1, n1[don1], m1, design="~ grp", contrast="grp", X_expr=X1, test_intrinsic=True, align="none", seed=0, device="cpu")
    assert r1.states is not None and not r1.state_sig.any() and (r1.state_fdr == 1.0).all() and len(r1.states.genes) == 0

    # 2. Tiny balanced design (2 vs 2 vs 2 -> b_orbit = 15 < 1/alpha): Langsrud rotation warning & power
    Z2, X2, don2, k2, arm2, _, _ = _cohort_multidof(seed=22, arms=(2, 2, 2), kinds=3, cells=150, genes=240, mod_change=0.25, spread=0.06, rare_prob=0.33, kind_embed=True)
    n2 = np.array([f"D{d:02d}" for d in range(6)])
    m2 = pd.DataFrame({"grp": pd.Categorical(np.array(["A", "B", "C"])[arm2])}, index=n2)
    with pytest.warns(UserWarning, match="fewer than 1 / alpha"):
        r2 = fulcrum.fit_arrays(Z2, n2[don2], m2, design="~ grp", contrast="grp", X_expr=X2, test_intrinsic=True, align="none", seed=0, device="cpu")
    assert r2.states is not None and r2.state_sig[k2 == 0].mean() > 0.85 and r2.state_sig[k2 != 0].mean() < 0.10

    # 3. Between-block 3-group (repeated biopsies per patient, 12 patients x 2 = 24 samples)
    pat_bet = np.repeat(np.arange(12), 2)
    arm_bet = np.repeat([0, 1, 2], 8)
    Z3, X3, don3, k3, _, _, _ = _cohort_multidof(seed=23, arms=(8, 8, 8), kinds=3, cells=60, genes=200, mod_change=0.4, spread=0.04, rare_prob=0.33, blocks=pat_bet, block_sd=0.12, kind_embed=True)
    n3 = np.array([f"S{d:02d}" for d in range(24)])
    m3 = pd.DataFrame({"grp": pd.Categorical(np.array(["A", "B", "C"])[arm_bet]), "pat": [f"P{p:02d}" for p in pat_bet]}, index=n3)
    r3 = fulcrum.fit_arrays(Z3, n3[don3], m3, design="~ grp", contrast="grp", sample_blocks=m3["pat"], X_expr=X3, test_intrinsic=True, align="none", seed=0, device="cpu")
    assert r3.states is not None and r3.state_sig[k3 == 0].mean() > 0.85

    # 4. Within-block 3-timepoint longitudinal (8 patients x 3 timepoints = 24 samples)
    pat_wit = np.repeat(np.arange(8), 3)
    tp_wit = np.tile([0, 1, 2], 8)
    rng = np.random.default_rng(24)
    D4, G4, nc4 = 24, 220, 90
    base = rng.lognormal(-0.3, 0.9, size=G4)
    prof = base[None, :] * np.exp(rng.normal(0, 1.2, (4, G4)) * (rng.random((4, G4)) < 0.25))
    don4 = np.repeat(np.arange(D4), nc4)
    k4 = rng.integers(4, size=len(don4))
    own4 = np.exp(rng.normal(0, 0.05, (D4, G4)) + rng.normal(0, 0.6, (8, G4))[pat_wit])
    p4 = prof[k4] * own4[don4]
    p4[np.ix_((k4 == 0) & (tp_wit[don4] == 1), np.arange(35))] *= 0.45
    p4 /= p4.sum(axis=1, keepdims=True)
    C4 = rng.poisson(p4 * 1200.0).astype(np.int32)
    H4 = np.log1p(C4 * (1e4 / np.maximum(C4.sum(axis=1), 1.0))[:, None])
    mid4 = np.array([H4[(k4 == k) & (tp_wit[don4] == 0)].mean(axis=0) for k in range(4)])
    Z4 = ((H4 - mid4.mean(axis=0)) @ np.linalg.svd(mid4 - mid4.mean(axis=0), full_matrices=False)[2][:3].T).astype(np.float32)
    n4 = np.array([f"L{d:02d}" for d in range(D4)])
    m4 = pd.DataFrame({"tp": pd.Categorical(np.array(["T0", "T1", "T2"])[tp_wit]), "pat": [f"P{p:02d}" for p in pat_wit]}, index=n4)
    r4 = fulcrum.fit_arrays(Z4, n4[don4], m4, design="~ tp", contrast="tp", sample_blocks=m4["pat"], X_expr=sp.csr_matrix(C4), test_intrinsic=True, align="none", seed=0, device="cpu")
    assert r4.states is not None and r4.state_sig[k4 == 0].mean() > 0.85 and r4.state_sig[k4 != 0].mean() < 0.10

    # 5. Continuous multi-DOF spline bs(age, df=3) -> nonlinear expression peak at middle age
    rng = np.random.default_rng(25)
    D5, G5, nc5 = 18, 220, 80
    age5 = np.linspace(20.0, 80.0, D5)
    base5 = rng.lognormal(-0.3, 0.9, size=G5)
    prof5 = base5[None, :] * np.exp(rng.normal(0, 1.2, (3, G5)) * (rng.random((3, G5)) < 0.25))
    don5 = np.repeat(np.arange(D5), nc5)
    k5 = rng.integers(3, size=len(don5))
    bump = np.exp(-0.5 * ((age5 - 50.0) / 8.0) ** 2)
    p5 = prof5[k5] * np.exp(rng.normal(0, 0.12, (D5, G5)))[don5]
    p5[np.ix_(k5 == 0, np.arange(35))] *= np.exp(-1.1 * bump[don5[k5 == 0]])[:, None]
    p5 /= p5.sum(axis=1, keepdims=True)
    C5 = rng.poisson(p5 * 1400.0).astype(np.int32)
    H5 = np.log1p(C5 * (1e4 / np.maximum(C5.sum(axis=1), 1.0))[:, None])
    mid5 = np.array([H5[(k5 == k) & (age5[don5] < 35.0)].mean(axis=0) for k in range(3)])
    Z5 = ((H5 - mid5.mean(axis=0)) @ np.linalg.svd(mid5 - mid5.mean(axis=0), full_matrices=False)[2][:2].T).astype(np.float32)
    n5 = np.array([f"A{d:02d}" for d in range(D5)])
    m5 = pd.DataFrame({"age": age5}, index=n5)
    r5 = fulcrum.fit_arrays(Z5, n5[don5], m5, design="~ bs(age, df=3)", contrast="bs(age, df=3)", X_expr=sp.csr_matrix(C5), test_intrinsic=True, align="none", seed=0, device="cpu")
    assert r5.states is not None and r5.intrinsic is None
    assert r5.state_sig[k5 == 0].mean() > 0.85 and r5.state_sig[k5 != 0].mean() < 0.10
    assert (r5.states.genes["fdr"] <= 0.05).sum() >= 15

    # 6. Two continuous covariates via StateTest(..., target=[1, 2])
    qm5 = r5.manifold
    X_two = np.column_stack([np.ones(D5), (age5 - age5.mean()) / age5.std(), bump])
    st_two = ex.StateTest(sp.csr_matrix(C5), qm5.donor_codes, X_two, [1, 2], alpha=0.05, seed=0)
    lk_two = st_two.look(sp.csr_matrix(C5), qm5.cell_leaf_hard, qm5)
    sc_two = st_two.result(lk_two, qm5, lk_two.p[qm5.cell_leaf_hard])
    assert (lk_two.p[qm5.cell_leaf_hard][k5 == 0] <= 0.05).mean() > 0.85
    assert (sc_two.genes["fdr"] <= 0.05).sum() >= 15

    # 7. 4-group (q = 3) unbalanced categorical omnibus (3, 4, 4, 5)
    Z6, X6, don6, k6, arm6, _, _ = _cohort_multidof(seed=26, arms=(3, 4, 4, 5), kinds=3, cells=100, genes=220, mod_change=0.45, rare_prob=0.33, kind_embed=True)
    n6 = np.array([f"Q{d:02d}" for d in range(16)])
    m6_a = pd.DataFrame({"grp": pd.Categorical(np.array(["A", "B", "C", "D"])[arm6], categories=["A", "B", "C", "D"])}, index=n6)
    m6_b = pd.DataFrame({"grp": pd.Categorical(np.array(["A", "B", "C", "D"])[arm6], categories=["D", "B", "A", "C"])}, index=n6)
    r6_a = fulcrum.fit_arrays(Z6, n6[don6], m6_a, design="~ grp", contrast="grp", X_expr=X6, test_intrinsic=True, align="none", seed=0, device="cpu")
    r6_b = fulcrum.fit_arrays(Z6, n6[don6], m6_b, design="~ grp", contrast="grp", X_expr=X6, test_intrinsic=True, align="none", seed=0, device="cpu")
    assert r6_a.states is not None and r6_a.state_sig[k6 == 0].mean() > 0.85 and r6_a.state_sig[k6 != 0].mean() < 0.10
    np.testing.assert_array_equal(r6_a.state_fdr, r6_b.state_fdr)


def test_multidof_q_ge_2_math_guards_orbits_and_accuracy():
    """Verify Table.size() trace/O(q) invariance, G_sym orbit dedup, constant-col & outlier leverage guards, singular A_few stability, and high-q sums() accuracy."""
    rng = np.random.default_rng(77)

    # 1. Non-commuting SPD pair: exact trace(W^{-T} diag(var_w) W^{-1}) via axis=1 & O(q) invariance
    Af = np.array([[[2.0, 0.7], [0.7, 0.4]]])
    Ab = np.array([[[1.5, -0.4], [-0.4, 3.2]]])
    W, mu = ex._simul_diag_batch(Af, Ab)
    np.testing.assert_allclose(W[0].T @ Ab[0] @ W[0], np.eye(2), atol=1e-12)
    np.testing.assert_allclose(W[0].T @ Af[0] @ W[0], np.diag(mu[0]), atol=1e-12)
    vw = np.array([[1.2, 0.3], [0.8, 2.5]])
    Wi = np.linalg.inv(W[0])
    tr_fast = np.sum(Wi * Wi, axis=1) @ vw
    tr_exact = np.array([np.trace(Wi.T @ np.diag(vw[:, g]) @ Wi) for g in range(2)])
    np.testing.assert_allclose(tr_fast, tr_exact, rtol=1e-12)
    R = np.array([[math.cos(0.73), -math.sin(0.73)], [math.sin(0.73), math.cos(0.73)]])
    Wr, _ = ex._simul_diag_batch(R.T @ Af @ R, R.T @ Ab @ R)
    Wir = np.linalg.inv(Wr[0])
    np.testing.assert_allclose(np.sum(Wir * Wir, axis=1) @ vw, tr_exact, rtol=1e-12)

    # 2. Exact G_sym <= S_K orbit deduplication: zero obs clones, all distinct subspaces, exact b_orbit counts
    for codes, strata, alpha, exp_n in (
        (np.array([0, 0, 1, 1, 2, 2]), np.zeros(6), 0.10, 15),
        (np.repeat([0, 1, 2], 3), np.zeros(9), 0.05, 280),
        (np.tile([0, 1, 2], 4), np.repeat(np.arange(4), 3), 0.05, 216),
    ):
        D = len(codes)
        G_ind = np.zeros((D, 3))
        G_ind[np.arange(D), codes] = 1.0 / math.sqrt(2.0)
        refs = ex.References(G_ind, strata, alpha, np.random.default_rng(0), looks=1, q_dim=2)
        assert not refs.few and len(refs.numbers) + 1 == exp_n
        out = refs(G_ind, np.ones(D, dtype=bool))
        _, B = ex.nuisance_basis(np.ones((D, 1)), full_matrices=True)
        U, _, _ = np.linalg.svd(np.einsum("di,sdc->sic", B, out), full_matrices=False)
        V = U[:, :, :2]
        projs = np.einsum("siq,sjq->sij", V, V).reshape(len(V), -1)
        Gmat = projs @ projs.T
        d2 = np.diag(Gmat)[:, None] + np.diag(Gmat)[None, :] - 2.0 * Gmat
        np.fill_diagonal(d2, np.inf)
        assert float(d2.min()) > 1e-4

    # 3. Constant nonzero column (and ULP noise) -> zeroed cleanly & Table abstains
    D = 20
    C = rng.poisson(100.0, size=(D, 120)).astype(float)
    P, T = C.sum(axis=0), C.sum(axis=1)
    Xt_c = ex._canonical_target_matrix(np.column_stack([np.linspace(0, 1, D), 5.0 + np.linspace(-1e-15, 1e-15, D)]))
    assert np.all(np.isfinite(Xt_c)) and np.all(Xt_c[:, 1] == 0.0)
    refs_c = ex.References(Xt_c, np.zeros(D), 0.05, np.random.default_rng(0), looks=1, q_dim=2)
    assert ex.Table(C, P[None], T[None], P, P, np.ones((D, 1)), Xt_c, refs_c, np.arange(120), q_dim=2).sets == 0

    # 4. Active-donor conditional leverage > 0.90 abstains on extreme continuous q=2 outlier
    X_out = ex._canonical_target_matrix(np.column_stack([np.r_[100.0, rng.normal(0, 0.5, D - 1)], np.linspace(-1, 1, D)]))
    refs_o = ex.References(X_out, np.zeros(D), 0.05, np.random.default_rng(0), looks=1, q_dim=2)
    assert ex.Table(C, P[None], T[None], P, P, np.ones((D, 1)), X_out, refs_o, np.arange(120), q_dim=2).sets == 0

    # 5. Singular / zero A_few in _simul_diag_batch and rank-1 A_few Table stay finite & well-conditioned
    W0, mu0 = ex._simul_diag_batch(np.zeros_like(Ab), Ab)
    assert np.all(np.isfinite(W0)) and np.all(mu0 == 0.0) and float(np.abs(W0).max()) < 10.0
    D12, arm12 = 12, np.repeat([0, 1, 2], 4)
    C12 = C[:D12] * (T[:D12].mean() / T[:D12, None])
    P12, T12 = C12.sum(axis=0), C12.sum(axis=1)
    held12 = np.zeros((2, D12))
    held12[0, arm12 == 0], held12[1, arm12 != 0] = T12[arm12 == 0], T12[arm12 != 0]
    prof12 = np.vstack([C12[arm12 == 0].sum(axis=0), C12[arm12 != 0].sum(axis=0)])
    X12 = ex._canonical_target_matrix(np.column_stack([(arm12 == 1).astype(float), (arm12 == 2).astype(float)]))
    refs12 = ex.References(X12, np.zeros(D12), 0.05, np.random.default_rng(0), looks=1, q_dim=2)
    tbl12 = ex.Table(C12, prof12, held12, P12, P12, np.ones((D12, 1)), X12, refs12, np.arange(120), q_dim=2)
    assert tbl12.sets > 0 and float(tbl12.mu_V[0].min()) == 0.0 and np.isfinite(tbl12.size())
    assert np.all(np.isfinite(tbl12.statistics()[tbl12.good]))

    # 6. sums() Chebyshev error < 2e-5/gene for high q_dof & strictly O(q)-invariant _spatial_median_batch
    for q_d in (1, 3, 5, 10):
        G_s, nu_s = 1000, 50.0
        r_s = rng.uniform(0.5, 20.0, size=G_s)
        sh = G_s ** -0.5
        t2_s = (q_d * rng.f(q_d, nu_s, size=(6, G_s))).astype(np.float32)
        approx = ex.sums(t2_s.copy(), r_s, nu_s, sh, q_dof=q_d)
        z_s = t2_s.astype(np.float64) / (t2_s.astype(np.float64) + nu_s)
        y_s = ex.log_bayes_factor(z_s, 1.0 + r_s[None, :], nu_s, q_dof=q_d) + math.log(sh / (1.0 - sh))
        exact = np.sum(np.maximum(y_s, 0.0) + np.log1p(np.exp(-np.abs(y_s))) + math.log1p(-sh), axis=1)
        assert float(np.max(np.abs(approx - exact))) / G_s < (1e-5 if q_d <= 3 else 1e-4)
    u_m, w_m = rng.normal(size=(6, 3, 200)), rng.uniform(0.1, 5.0, size=(6, 200))
    u_m[0, :, :20] += 15.0  # skewed row taking more Weiszfeld iterations than symmetric rows
    Q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    d_a = ex._spatial_median_batch(u_m, w_m)
    d_b = ex._spatial_median_batch(np.einsum("ij,sjg->sig", Q_rot, u_m), w_m)
    np.testing.assert_allclose(d_b, (Q_rot @ d_a.T).T, rtol=1e-12, atol=1e-12)
    d_rows = np.vstack([ex._spatial_median_batch(u_m[i:i + 1], w_m[i:i + 1]) for i in range(len(u_m))])
    np.testing.assert_array_equal(d_a, d_rows)

    # 7. Striped Table.likelihood (q >= 2) is bit-exact invariant to strip size and matches every=False on row 0
    for q_chk in (2, 5):
        D_s, G_s = 18, 250
        C_s = rng.poisson(60.0, size=(D_s, G_s)).astype(float)
        C_s[:6, :30] *= 2.5
        P_s, T_s = C_s.sum(axis=0), C_s.sum(axis=1)
        X_s = ex._canonical_target_matrix(rng.normal(size=(D_s, q_chk)))
        refs_s = ex.References(X_s, np.zeros(D_s), 0.1, np.random.default_rng(3), looks=1, q_dim=q_chk)
        tbl_s = ex.Table(C_s, P_s[None], T_s[None], P_s, P_s, np.ones((D_s, 1)), X_s, refs_s, np.arange(G_s), q_dim=q_chk)
        _, s_one = tbl_s.likelihood(every=False)
        _, s_all = tbl_s.likelihood(every=True)
        np.testing.assert_array_equal(s_one[0], s_all[0])
        f32 = np.float32
        known_f = tbl_s.known.astype(f32)
        s_unstr = np.full((tbl_s.sets, tbl_s.G), f32(-np.inf), dtype=f32)
        for k_i, (kn, (q2, _, _)) in enumerate(zip(known_f, tbl_s._changes_multi(slice(None)))):
            lbf_k = ex.log_bayes_factor(q2 / (q2 + f32(tbl_s.nu)), f32(1.0) + kn * f32(ex.SIZES[0]), f32(tbl_s.nu), tbl_s.q_dim)
            s_unstr = lbf_k if k_i == 0 else np.logaddexp(s_unstr, lbf_k)
        s_row1 = np.full((tbl_s.sets, tbl_s.G), f32(-np.inf), dtype=f32)
        for r_i in range(tbl_s.sets):
            for k_i, (kn, (q2, _, _)) in enumerate(zip(known_f, tbl_s._changes_multi(slice(r_i, r_i + 1)))):
                lbf_k = ex.log_bayes_factor(q2 / (q2 + f32(tbl_s.nu)), f32(1.0) + kn * f32(ex.SIZES[0]), f32(tbl_s.nu), tbl_s.q_dim)
                if k_i == 0:
                    s_row1[r_i:r_i + 1] = lbf_k
                else:
                    np.logaddexp(s_row1[r_i:r_i + 1], lbf_k, out=s_row1[r_i:r_i + 1])
        np.testing.assert_array_equal(s_unstr, s_row1)
        np.testing.assert_array_equal(s_all[0], s_unstr[0] - f32(math.log(2)))


def test_multidof_3group_compact_csr_and_backed_h5ad_parity(tmp_path):
    """3-group (q = 2) CompactCSR == scipy CSR bit-exact 0.0 parity across StateTest, fit_arrays, and backed='r' fulcrum.fit()."""
    from fulcrum._packed import CompactCSR

    Z, X_csr, donor, kind, arm, mod_genes, _ = _cohort_multidof(
        seed=51, arms=(4, 4, 4), depth_mults=(1.0, 1.0, 3.0), kinds=3, cells=90, genes=220,
        mod_change=0.40, rare_prob=0.33, kind_embed=True,
    )
    D = len(arm)
    names = np.array([f"D{d:02d}" for d in range(D)])
    grp_labels = np.array(["A", "B", "C"])[arm]
    meta = pd.DataFrame({"grp": pd.Categorical(grp_labels, categories=["A", "B", "C"])}, index=names)
    sids = names[donor]

    # 1. Direct CompactCSR vs scipy.sparse.csr_matrix parity on fit_arrays (exercises 4-look _COMPACT_LOOKS & look==0 freeing)
    X_pk, is_nc, _ = CompactCSR.ingest_backed(X_csr, chunk_rows=256)
    assert not is_nc and isinstance(X_pk, CompactCSR)
    r_csr = fulcrum.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp", X_expr=X_csr, test_intrinsic=True, align="auto", device="cpu", seed=0)
    r_pk = fulcrum.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp", X_expr=X_pk, test_intrinsic=True, align="auto", device="cpu", seed=0)
    assert r_csr.states is not None and r_csr.intrinsic is None
    assert r_csr.state_sig[kind == 0].mean() > 0.80 and (r_csr.states.genes["fdr"] <= 0.05).sum() >= 10
    for attr in ("da_fdr", "da_lfc", "da_score", "state_fdr", "state_sig", "state_doubt", "state_mag", "state_community"):
        np.testing.assert_array_equal(getattr(r_pk, attr), getattr(r_csr, attr))
    assert r_pk.states.communities.equals(r_csr.states.communities)
    assert r_pk.states.genes.equals(r_csr.states.genes)

    # 2. Direct StateTest bit-exact parity (exercises leaf_tables, windowed fair=True, unthinned fair=False fast path, striped likelihood)
    qm = r_csr.manifold
    X_des = np.column_stack([np.ones(D), (arm == 1).astype(float), (arm == 2).astype(float)])
    st_csr = ex.StateTest(X_csr, qm.donor_codes, X_des, [1, 2], alpha=0.05, seed=0)
    st_pk = ex.StateTest(X_pk, qm.donor_codes, X_des, [1, 2], alpha=0.05, seed=0)
    lk_csr = st_csr.look(X_csr, qm.cell_leaf_hard, qm)
    lk_pk = st_pk.look(X_pk, qm.cell_leaf_hard, qm)
    sc_csr = st_csr.result(lk_csr, qm, lk_csr.p[qm.cell_leaf_hard])
    sc_pk = st_pk.result(lk_pk, qm, lk_pk.p[qm.cell_leaf_hard])
    for attr in ("p", "doubt", "size", "community", "holds"):
        np.testing.assert_array_equal(getattr(sc_pk, attr), getattr(sc_csr, attr))
    assert sc_pk.communities.equals(sc_csr.communities)
    assert sc_pk.genes.equals(sc_csr.genes)

    # 3. Backed .h5ad (backed='r') fulcrum.fit() bit-exact parity vs in-memory AnnData
    h5 = tmp_path / "study_3group.h5ad"
    obs = pd.DataFrame({"donor": sids, "grp": pd.Categorical(grp_labels[donor], categories=["A", "B", "C"])})
    adata_mem = ad.AnnData(X=X_csr, obs=obs, obsm={"X_pca": Z})
    adata_mem.write_h5ad(h5)
    adata_bak = ad.read_h5ad(h5, backed="r")
    try:
        r_fit_mem = fulcrum.fit(adata_mem, design="~ grp", sample_key="donor", contrast="grp", use_rep="X_pca", test_intrinsic=True, align="auto", device="cpu", seed=0)
        r_fit_bak = fulcrum.fit(adata_bak, design="~ grp", sample_key="donor", contrast="grp", use_rep="X_pca", test_intrinsic=True, align="auto", device="cpu", seed=0)
    finally:
        adata_bak.file.close()
    assert r_fit_bak.states is not None and r_fit_bak.intrinsic is None
    for attr in ("da_fdr", "da_lfc", "da_score", "state_fdr", "state_sig", "state_doubt", "state_mag", "state_community"):
        np.testing.assert_array_equal(getattr(r_fit_bak, attr), getattr(r_fit_mem, attr))
    assert r_fit_bak.states.communities.equals(r_fit_mem.states.communities)
    assert r_fit_bak.states.genes.equals(r_fit_mem.states.genes)

