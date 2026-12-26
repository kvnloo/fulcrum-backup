"""Both sides of a contrast at the same sequencing depth (fulcrum.depth)."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import fulcrum
from fulcrum import depth as dp
from fulcrum.quantize import build_quantized_manifold

ARM = np.r_[np.zeros(6), np.ones(6)]


def study(seed=0, fewer=1.0, cells=150, genes=600, types=3, scale=1e4, spread=0.1, depth_sd=0.25, centred=False):
    """Twelve donors whose cells come from the same populations; arm 0 keeps a share `fewer` of its molecules. The embedding is a linear map of the log counts, as principal components are."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(0.4, 1.0, genes)
    profile = base * np.exp(rng.normal(0, 1.0, (types, genes)) * (rng.random((types, genes)) < 0.2))
    donor = np.repeat(np.arange(12), cells)
    kind = rng.integers(types, size=len(donor))
    own = np.exp(rng.normal(0, spread, (12, genes)))
    p = profile[kind] * own[donor]
    depth = np.exp(rng.normal(np.log(3000), 0.3, len(donor)) + rng.normal(0, depth_sd, 12)[donor])
    counts = rng.poisson(p / p.sum(axis=1, keepdims=True) * depth[:, None])
    low = ARM[donor] == 0
    counts[low] = rng.binomial(counts[low], fewer)
    X = sp.csr_matrix(counts.astype(np.int32))
    logs = np.log1p(counts * (scale / np.maximum(counts.sum(axis=1), 1))[:, None])
    centre = logs.mean(axis=0)
    V = np.linalg.svd(logs - centre, full_matrices=False)[2][:10].T
    place = lambda c: (np.log1p(c * (scale / np.maximum(c.sum(axis=1), 1))[:, None]) - centre) @ V
    Z = place(counts)
    if centred:                                                      # what an integration does: the cells of one kind have the same mean in all donors
        for k in range(types):
            middle = Z[kind == k].mean(axis=0)
            for d in range(12):
                at = (kind == k) & (donor == d)
                Z[at] += middle - Z[at].mean(axis=0)
    return Z.astype(np.float32), X, donor, kind, place


def equal(Z, X, donor, kind, x=ARM, seed=0, threads=2):
    look = dp.both_sides_alike(Z, X, donor, kind, x, np.ones((12, 1)), seed, threads)
    return (Z, X) if look is None else of_all(*look(0))


def of_all(places, counts, _, stand):
    """Places and counts of all cells; those that go have the place of the cell that stands for them, and no counts."""
    return places[stand], counts


def gap(X, donor, kind=None):
    """Of log depth between the arms, mean over the donors; with kinds: of the cells of the same kind."""
    kind, depth = np.zeros_like(donor) if kind is None else kind, np.asarray(X.sum(axis=1)).ravel()
    a = dp.donor_effect(np.log(depth[depth > 0]), donor[depth > 0], kind[depth > 0], 12, kind.max() + 1)
    return a[ARM == 1].mean() - a[ARM == 0].mean()


@pytest.mark.parametrize("fewer", [1 / 3, 1 / 10])
def test_both_sides_end_at_the_same_depth_and_cells_lie_where_their_counts_put_them(fewer):
    Z, X, donor, kind, place = study(1, fewer)
    before = gap(X, donor, kind)
    Z1, X1 = equal(Z, X, donor, kind)
    assert before > 0.8 * np.log(1 / fewer) and abs(gap(X1, donor, kind)) < 0.05
    assert (X1.data <= X.data).all() and X1.data.min() >= 0 and np.array_equal(X1.indices, X.indices)
    true = place(X1.toarray())                                       # where the embedding itself would have put the thinned cells
    moved = (ARM[donor] == 1) & (dp.totals(X1) > 0)
    assert moved.sum() > 0.97 * (ARM[donor] == 1).sum()
    assert np.linalg.norm((Z1 - true)[moved].mean(axis=0)) < 0.05 * np.linalg.norm((Z - true)[moved].mean(axis=0))
    assert np.sum((Z1 - true)[moved] ** 2) < 0.1 * np.sum((Z - true)[moved] ** 2)       # not zero: see test_cells_that_leave_molecules_out_are_as_scattered_as_the_others


def test_the_shallow_side_and_equal_donors_stay_as_they_are():
    Z, X, donor, kind, _ = study(2, 1 / 4, depth_sd=0.0)
    Z1, X1 = equal(Z, X, donor, kind)
    low = ARM[donor] == 0
    assert np.asarray(X1[low].sum()) > 0.97 * np.asarray(X[low].sum())
    assert np.abs(Z1 - Z)[low].mean() < 0.1 * np.abs(Z1 - Z)[~low].mean()
    twin = sp.vstack([X[low], X[low]]).tocsr()                       # both sides are the same cells
    Z2 = np.vstack([Z[low], Z[low]])
    Z3, X3 = equal(Z2, twin, np.r_[donor[low], donor[low] + 6], np.r_[kind[low], kind[low]])
    assert Z3 is Z2 and X3 is twin                                   # nothing to be done


def test_what_an_integration_has_taken_out_is_not_taken_out_again():
    Z, X, donor, kind, _ = study(3, 1 / 3, centred=True)
    Z1, X1 = equal(Z, X, donor, kind)
    assert abs(gap(X1, donor, kind)) < 0.05
    apart = lambda Y: max(np.linalg.norm(Y[(kind == k) & (ARM[donor] == 1)].mean(axis=0) - Y[(kind == k) & (ARM[donor] == 0)].mean(axis=0)) for k in range(3))
    Z0, X0, *_ = study(3, 1 / 3)
    assert apart(Z) < 1e-3 and apart(Z0) > 1.0                       # by construction; and what the depth does to principal components
    assert apart(Z1) < 0.15 * apart(Z0)


def test_the_noise_that_the_places_do_not_show_is_not_added():
    """The places were made of all counts; then one side's counts were thinned, or other genes are given. Then cells that leave molecules out must not be scattered: the places show no noise of the
    counts that are left. With the noise that the counts have, their variance within a population is twice as large, and in 10 of 48 studies of a cohort abundance seemed to have changed."""
    Z, X, donor, kind, _ = study(5, 1.0, depth_sd=0.0)
    counts, low = X.toarray(), ARM[donor] == 0
    counts[low] = np.random.default_rng(0).binomial(counts[low], 1 / 4)
    for given in (counts, counts[:, ::2]):
        Z1 = equal(Z, sp.csr_matrix(given.astype(np.int32)), donor, kind)[0]
        within = lambda A: np.square(A - dp.means(A.astype(float), donor * 3 + kind, 36)[donor * 3 + kind])[~low].sum()
        assert not np.array_equal(Z1, Z) and abs(within(Z1) / within(Z) - 1) < 0.15


@pytest.mark.parametrize("scale", [1500.0, 1e4, 1e6])
def test_the_scale_of_the_logarithm_is_found(scale):
    Z, X, donor, *_ = study(4, scale=scale, cells=250)
    test = np.random.default_rng(0).random(len(donor)) < 0.1
    found, power = dp.best_scale(X, Z, donor, 12, test, 1 / len(donor), 1)
    assert power == 0
    left = [1 - dp.encoder(dp.Logs(X, s, 1), Z, donor, 12, test, 1e-9)[1] for s in (found, scale)]
    assert left[0] < 0.03 and left[0] < left[1] + 0.005
    assert 0.7 < found / scale < 1.4 or scale == 1e6 and found > 5e4  # above 100,000 the logarithm hardly depends on it


def test_the_scale_is_exact_where_the_embedding_is():
    """Principal components of the logarithms are exactly linear in them at one scale only."""
    X, donor, _, Z, V = structureless(1, cells=2400, genes=400, fold=3.0)
    test = np.arange(len(donor)) % 10 == 5
    found, power = dp.best_scale(X, Z, donor, 12, test, 1e-6, 1)
    assert power == 0
    B, known = dp.encoder(dp.Logs(X, found, 1), Z, donor, 12, test, 1e-7)
    assert abs(found / 1e4 - 1) < 0.03 and known > 1 - 1e-5 and np.abs(B - V).max() < 0.02


def test_places_may_spread_with_depth():
    """Principal components of Pearson's residuals: their noise is the same at any depth, and differences between cells grow with its root. So a cell that leaves molecules out comes closer to the
    middle, and no noise is added. A map without a power of depth would leave nine tenths of the way undone."""
    _, X, donor, kind, _ = study(1, 1 / 4)
    share = np.asarray(X.sum(axis=0)).ravel() / X.sum()

    def residuals(X):
        mean = np.asarray(X.sum(axis=1)) * share
        return (X.toarray() - mean) / np.sqrt(np.maximum(mean + mean ** 2 / 100, 1e-12))
    R = residuals(X)
    centre = R.mean(axis=0)
    V = np.linalg.svd(R - centre, full_matrices=False)[2][:10].T
    Z = ((R - centre) @ V).astype(np.float32)
    assert 0.25 <= dp.best_scale(X, Z, donor, 12, np.arange(len(donor)) % 10 == 5, 1 / len(donor), 1)[1] <= 0.5
    Z1, X1 = equal(Z, X, donor, kind)
    true, moved = (residuals(X1) - centre) @ V, (ARM[donor] == 1) & (dp.totals(X1) > 0)
    assert np.sum((Z1 - true)[moved] ** 2) < 0.15 * np.sum((Z - true)[moved] ** 2)


def test_encoder_is_least_squares_and_an_unrelated_embedding_is_left_alone():
    Z, X, donor, kind, _ = study(5, 1 / 3, cells=100, genes=120)
    H = np.log1p(X.toarray() * (1e4 / np.asarray(X.sum(axis=1)))).astype(np.float64)
    test = np.zeros(len(donor), dtype=bool)
    test[::10] = True
    L = dp.Logs(X, 1e4, 2)
    np.testing.assert_allclose(L.times(np.eye(120, dtype=np.float32)), H, rtol=1e-5, atol=1e-6)
    R = np.random.default_rng(0).normal(size=Z.shape).astype(np.float32)
    np.testing.assert_allclose(L.back(R), H.T @ R, rtol=1e-3, atol=1e-2)
    B, known = dp.encoder(L, Z, donor, 12, test, 1e-12, 0.9999)
    own = lambda A: A - np.array([A[(donor == d) & ~test].mean(axis=0) for d in range(12)])[donor]
    best = np.linalg.lstsq(own(H)[~test], own(Z.astype(np.float64))[~test], rcond=None)[0]
    truth = 1 - np.sum((own(Z) - own(H) @ best)[test] ** 2) / np.sum(own(Z)[test] ** 2)
    assert abs(known - truth) < 2e-3 and np.abs(own(H) @ (B - best)).max() < 0.05 * np.abs(own(Z)).max()
    _, nothing = dp.encoder(L, R, donor, 12, test, 1e-3)
    assert nothing < 0.02
    Z1, X1 = equal(R, X, donor, kind)
    assert np.abs(Z1 - R).max() < 0.2 and abs(gap(X1, donor, kind)) < 0.1


def test_only_what_is_not_chance_is_made_alike():
    rng = np.random.default_rng(0)
    for n0, n1 in ((6, 6), (3, 9), (4, 11)):
        x, X0 = np.r_[np.zeros(n0), np.ones(n1)], np.column_stack([np.ones(n0 + n1), rng.normal(size=n0 + n1)])
        size = np.exp(rng.normal(0, 0.3, n0 + n1) + 2 * x)
        out = dp.alike(size, x, X0)
        free = lambda y: y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
        r2 = lambda s: np.corrcoef(free(np.log(s)), free(x))[0, 1] ** 2
        assert (out <= size * (1 + 1e-12)).all()
        assert r2(size) > 0.5 and r2(out) < 2 / (n0 + n1)
        np.testing.assert_allclose(dp.alike(7 * size, 3 - 2 * x, X0), 7 * out)                   # units, and which side is called which, do not matter
        even = rng.normal(0, 1, n0 + n1)
        even = np.exp(even - free(x) * (free(x) @ even) / (free(x) @ free(x)))                   # no correlation
        np.testing.assert_array_equal(dp.alike(even, x, X0), even)
    size, x = np.r_[rng.permutation(np.arange(1.0, 7)), rng.permutation(np.arange(7.0, 13)) * 9], np.r_[np.zeros(6), np.ones(6)]
    couple = np.r_[size[:6], np.sort(size[:6])[np.argsort(np.argsort(size[6:]))]]                # equal arms: the smallest with the smallest, and so on
    r2 = np.corrcoef(np.log(size), x)[0, 1] ** 2
    beyond = 1 - (1 - r2) / (10 * r2)
    np.testing.assert_allclose(dp.alike(size, x, np.ones((12, 1))), size * (couple / size) ** beyond)
    np.testing.assert_array_equal(dp.alike(size, np.zeros(12), np.ones((12, 1))), size)


def test_nothing_depends_on_names_order_or_threads():
    """What is left out belongs to molecules: it does not matter where cells and genes stand in the table, nor what donors are called. Another seed leaves out others."""
    Z, X, donor, kind, _ = study(6, 1 / 3)
    rng = np.random.default_rng(1)
    Z1, X1 = equal(Z, X, donor, kind)
    turn = rng.permutation(12)
    Z2, X2 = equal(Z, X, turn[donor], kind, x=ARM[np.argsort(turn)])
    assert np.array_equal(X1.data, X2.data) and np.array_equal(Z1, Z2)
    cells, genes = rng.permutation(len(donor)), rng.permutation(X.shape[1])
    Y = X[cells][:, genes].tocsr()
    Y.sort_indices()
    Z3, X3 = equal(Z[cells], Y, donor[cells], kind[cells])
    assert abs(X3 - X1[cells][:, genes]).sum() == 0
    assert np.array_equal(Z3, Z1[cells])                             # to the last digit
    keep = dp.LEAST
    try:
        dp.LEAST = X.nnz // 5
        a, b = (equal(Z, X, donor, kind, threads=n) for n in (1, 4))
    finally:
        dp.LEAST = keep
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1].data, b[1].data) and np.array_equal(a[1].data, X1.data)
    other = equal(Z, X, donor, kind, seed=1)[1]
    assert 0.1 < np.mean(other.data != X1.data) < 0.9 and abs(other.sum() / X1.sum() - 1) < 0.01
    ids = np.array([f"s{d:02d}" for d in donor])
    names = np.array([f"t{d:02d}" for d in rng.permutation(12)])
    meta = pd.DataFrame({"arm": np.where(ARM > 0, "b", "a")}, index=[f"s{d:02d}" for d in range(12)])
    a = fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=X, test_intrinsic=True)
    b = fulcrum.fit_arrays(Z[cells], ids[cells], meta, design="~ arm", X_expr=Y, test_intrinsic=True)
    c = fulcrum.fit_arrays(Z, ids, meta.replace({"a": "b", "b": "a"}), design="~ arm", X_expr=X, test_intrinsic=True)                    # nor which arm is called which
    d = fulcrum.fit_arrays(Z, names[donor], meta.set_axis(names).sort_index(), design="~ arm", X_expr=X, test_intrinsic=True)
    for what in ("da_fdr", "state_fdr", "state_doubt"):
        np.testing.assert_allclose(getattr(b, what), getattr(a, what)[cells], rtol=1e-6)
        # of dealings that tie, one rank among thousands hangs on the last digit
        np.testing.assert_allclose(getattr(c, what), getattr(a, what), rtol=1e-6, atol=1e-4 * (what == "state_doubt"))
        np.testing.assert_allclose(getattr(d, what), getattr(a, what), rtol=1e-6, atol=0.05 * (what == "da_fdr"))        # abundance is tested with random signs, dealt to the donors by name
    np.testing.assert_allclose(c.da_lfc, -a.da_lfc, atol=1e-5)


def test_every_look_and_every_seed_leaves_out_other_molecules():
    """At random, but as many, and the cells of a kind lie in the same region each time; donors that keep everything are the same in every look."""
    Z, X, donor, kind, _ = study(7, 1 / 3)
    looks = [dp.both_sides_alike(Z, X, donor, kind, ARM, np.ones((12, 1)), seed, 1) for seed in (0, 1)]
    runs = [of_all(*look(k)) for look in looks for k in range(3)]
    moved = (ARM[donor] == 1) & np.all([dp.totals(counts) > 0 for _, counts in runs], axis=0)
    again, mean = of_all(*looks[0](1)), np.mean([places for places, _ in runs], axis=0)
    assert np.array_equal(again[0], runs[1][0]) and np.array_equal(again[1].data, runs[1][1].data)
    for i, (places, counts) in enumerate(runs):
        same = ARM[donor] == 0
        assert np.array_equal(places[same], runs[0][0][same]) and abs(counts[same] - X[same]).sum() == 0 and abs(counts.sum() / runs[0][1].sum() - 1) < 0.01
        assert all(0.1 < np.mean((counts[moved] - other[moved]).toarray()[X[moved].toarray() > 0] != 0) < 0.9 for _, other in runs[:i])
        for k in range(3):
            those = moved & (kind == k)
            assert np.linalg.norm(places[those].mean(axis=0) - mean[those].mean(axis=0)) < 0.1 * np.sqrt(places[those].var(axis=0).sum())
            assert mean[those].var(axis=0).sum() < 0.95 * places[those].var(axis=0).sum()                # chance averages out


def test_looks_that_are_alike_say_what_one_says(monkeypatch):
    """A change is found and stays where it is; and four times the same look is one look."""
    from fulcrum import api
    rng = np.random.default_rng(0)
    Z, X, donor, kind, _ = study(8, 1 / 3, types=5, cells=60, genes=300)
    C = X.toarray()
    at = np.ix_((kind == 0) & (ARM[donor] == 1), rng.permutation(300)[:60])
    C[at] = rng.binomial(C[at], 0.4)
    X = sp.csr_matrix(C)
    ids = np.array([f"s{d:02d}" for d in donor])
    meta = pd.DataFrame({"arm": np.where(ARM > 0, "b", "a")}, index=[f"s{d:02d}" for d in range(12)])
    fit = lambda: fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=X, test_intrinsic=True)
    r = fit()
    assert r.state_sig[kind == 0].mean() > 0.9 and r.state_sig[kind != 0].mean() < 0.05
    same = api.both_sides_alike
    monkeypatch.setattr(api, "both_sides_alike", lambda *a: (lambda look: lambda number: look(0))(same(*a)))
    monkeypatch.setattr(dp, "anew", lambda cells, seed, look=0, anew=dp.anew: anew(cells, seed))
    monkeypatch.setattr(fulcrum.expression, "anew", dp.anew)
    monkeypatch.setattr(fulcrum.expression, "References", lambda x, stratum, alpha, rng, looks, deal=fulcrum.expression.References: deal(x, stratum, alpha, np.random.default_rng(0)))
    alike = fit()
    monkeypatch.setattr(api, "LOOKS", 1)
    once = fit()
    for what in ("da_fdr", "da_lfc", "state_fdr", "state_doubt"):
        np.testing.assert_allclose(getattr(alike, what), getattr(once, what), rtol=1e-6, atol=1e-9)


def test_numbers_of_cells_and_genes():
    from scipy.stats import binom, chisquare, kstest
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(0.3, (900, 700)).astype(np.int32))
    rows, columns = rng.permutation(900), rng.permutation(700)
    cells, genes = dp.lots(X, 1)
    Y = X[rows][:, columns].tocsr()
    Y.sort_indices()
    other_cells, other_genes = dp.lots(Y.astype(np.float32), 3)
    assert np.array_equal(other_cells, cells[rows]) and np.array_equal(other_genes, genes[columns])
    assert len(np.unique(genes)) == 700 and len(np.unique(np.concatenate([cells] + [dp.anew(cells, seed, draw) for seed in (0, 1) for draw in (0, 1)]))) == 5 * 900
    u = dp.uniform(cells[:, None], genes)                            # even, and without anything in common between rows or columns
    assert kstest(u.ravel(), "uniform").pvalue > 1e-3
    assert np.linalg.svd((u - 0.5) * np.sqrt(12), compute_uv=False)[0] < 1.05 * (np.sqrt(900) + np.sqrt(700))
    cell, gene = (rng.integers(0, 2 ** 64, 50000, dtype=np.uint64) for _ in range(2))
    for x in (1, 3, 40, 200, 30000):                                 # the molecules that are kept follow the binomial law
        for p in (0.001, 0.2, 0.5, 0.9):
            k = dp.kept(np.full(50000, x), np.full(50000, p), dp.uniform(cell, gene))
            edge = np.unique(np.linspace(binom.ppf(1e-3, x, p), binom.ppf(1 - 1e-3, x, p), 15).astype(np.int64))
            want = np.diff(np.r_[0.0, binom.cdf(edge, x, p), 1.0]) * 50000
            seen = np.bincount(np.searchsorted(edge, k), minlength=len(want))
            some = want > 5
            assert k.min() >= 0 and k.max() <= x and (some.sum() < 2 or chisquare(seen[some], want[some] * seen[some].sum() / want[some].sum()).pvalue > 1e-4)


def test_unequal_depth_alone_gives_no_calls_and_a_change_is_still_found():
    abundance, expression = {False: 0, True: 0}, 0
    for seed in range(6):
        Z, X, donor, kind, _ = study(seed + 10, 1 / 3, types=5, cells=100, genes=400)
        ids = np.array([f"s{d:02d}" for d in range(12)])[donor]
        meta = pd.DataFrame({"arm": np.where(ARM > 0, "b", "a")}, index=[f"s{d:02d}" for d in range(12)])
        for counts in (False, True):
            r = fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=X if counts else None, test_intrinsic=counts, align="none")
            abundance[counts] += int(r.da_sig.any())
            expression += int(counts and r.state_sig.any())
    assert abundance[True] <= 2 and expression <= 2 and abundance[False] >= 5        # six tests at the level of 5 %; without the counts the arms look different
    rng = np.random.default_rng(0)
    C = X.toarray()
    change = rng.permutation(400)[:80]
    at = np.ix_((kind == 0) & (ARM[donor] == 1), change)
    C[at] = rng.binomial(C[at], 0.4)
    r = fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=sp.csr_matrix(C), test_intrinsic=True, align="none")
    assert r.state_sig[kind == 0].mean() > 0.9 and r.state_sig[kind != 0].mean() < 0.05


def test_counts_named_for_the_test_of_abundance():
    import anndata as ad
    hits = {None: 0, "counts": 0}
    for seed in range(3):
        Z, X, donor, kind, _ = study(seed + 30, 1 / 4, types=5, cells=100, genes=300)
        data = ad.AnnData(sp.csr_matrix(np.log1p(X.toarray().astype(np.float32))), obs=pd.DataFrame({"donor": np.array([f"s{d:02d}" for d in range(12)])[donor], "arm": np.where(ARM[donor] > 0, "b", "a")}), layers={"counts": X})
        data.obs_names, data.var_names, data.obsm["X_pca"] = [f"c{i}" for i in range(len(donor))], [f"g{i}" for i in range(300)], Z
        for layer in hits:
            r = fulcrum.fit(data, design="~ arm", sample_key="donor", layer=layer, align="none")
            assert r.states is None and r.state_sig is None
            hits[layer] += int(r.da_sig.any())
        assert np.array_equal(data.obsm["X_pca"], Z) and np.array_equal(data.layers["counts"].data, X.data)      # the data stay as they are
        data.layers["logged"] = sp.csr_matrix(sp.diags(1e4 / np.asarray(X.sum(axis=1)).ravel()) @ X).log1p()
        with pytest.warns(UserWarning, match="without bringing the donors to the same sequencing depth"):
            fulcrum.fit(data[:, :50].copy(), design="~ arm", sample_key="donor", layer="logged", align="none")
    assert hits["counts"] <= 1 < hits[None]


def test_samples_that_belong_together_are_compared_within_their_block():
    """Two samples of every patient, the treated one with 0.6 of the molecules: a small gap beside patients who differ fourfold, but one that every patient has."""
    within = lambda v: np.log(v[1::2] / v[::2]).mean()
    left, patient, x, one = [], np.repeat(np.arange(8), 2), np.tile([0.0, 1.0], 8), np.ones((16, 1))
    for seed in range(8):
        rng = np.random.default_rng(seed)
        size = np.exp(rng.normal(8, 0.7, 8))[patient] * np.where(x > 0, 0.6, 1.0) * np.exp(rng.normal(0, 0.05, 16))
        left.append([within(dp.alike(size, x, design)) for design in (one, dp.within_blocks(x, one, patient))])
    assert np.mean(left, axis=0)[0] < -0.15 and np.abs(np.array(left)[:, 1]).max() < 0.01
    assert dp.within_blocks(np.repeat([0.0, 1.0], 8), one, patient) is one and dp.within_blocks(x, one, None) is one                       # patients of either side, or no blocks
    left, patient, x, one = [], np.repeat(np.arange(6), 2), np.tile([0.0, 1.0], 6), np.ones((12, 1))
    for seed in range(4):
        rng = np.random.default_rng(seed)
        Z, X, donor, kind, _ = study(6 + seed, types=4, cells=100, genes=300)
        share = np.repeat(np.exp(rng.normal(0, 0.7, 6)), 2) * np.where(x > 0, 0.6, 1.0)
        X.data = rng.binomial(X.data, (share / share.max())[donor][np.repeat(np.arange(len(donor)), np.diff(X.indptr))]).astype(X.data.dtype)
        X.eliminate_zeros()
        depth = lambda C: np.bincount(donor, np.asarray(C.sum(axis=1)).ravel(), 12)
        looks = [dp.both_sides_alike(Z, X, donor, kind, x, design, 0, 2) for design in (one, dp.within_blocks(x, one, patient))]
        left.append([within(depth(X if look is None else look(0)[1])) for look in looks])
    assert np.mean(left, axis=0)[0] < -0.2 and abs(np.mean(left, axis=0)[1]) < 0.1


def test_only_whole_numbers_are_counts():
    """Values that are not whole are no counts, whatever they were made of: neither shares of a cell's molecules, nor these over the length of the gene, nor logarithms of either, nor counts from
    which an estimate of ambient RNA was taken away, whether the same values occur again or not. The last are counts once they have been rounded up or down at random."""
    rng = np.random.default_rng(0)
    Z, X, donor, kind, _ = study(8, 1 / 3, types=5, cells=100, genes=400)
    C = X.toarray()
    at = np.ix_((kind == 0) & (ARM[donor] == 1), rng.permutation(400)[:80])
    C[at] = rng.binomial(C[at], 0.4)
    X, depth = sp.csr_matrix(C), C.sum(axis=1)
    ids = np.array([f"s{d:02d}" for d in donor])
    meta = pd.DataFrame({"arm": np.where(ARM > 0, "b", "a")}, index=[f"s{d:02d}" for d in range(12)])
    per_length = X @ sp.diags(1 / rng.uniform(0.5, 5, 400))
    tpm = sp.diags(1e6 / np.asarray(per_length.sum(axis=1)).ravel()) @ per_length
    share = sp.diags(1e4 / depth) @ X
    ambient = rng.multinomial(20000, C.sum(axis=0) / C.sum()) / 20000                                      # shares read from droplets without cells: many genes have the same
    less = np.maximum(C - 0.05 * depth[:, None] * ambient, 0) * (C > 0)
    one = X.astype(np.float64)
    one.data[7] += 0.5
    for values in (share, share.log1p(), share.astype(np.float32).log1p().toarray(), tpm, tpm.log1p(), sp.csr_matrix(less.astype(np.float32)), sp.csr_matrix(np.round(less, 2)), one):
        with pytest.warns(UserWarning, match="non-integer"):
            r = fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=values, test_intrinsic=True)
        assert r.states is None and r.state_fdr is None and r.intrinsic_skipped_non_count
    r = fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=np.floor(less + rng.random(less.shape)), test_intrinsic=True)
    assert r.state_sig[kind == 0].mean() > 0.9 and r.state_sig[kind != 0].mean() < 0.05


def test_pools_that_overlap():
    """The linear algebra library has one thread while any pool works, and as many as before when the last one ends, in whatever order pools begin and end."""
    from fulcrum.quantize import _libraries, worker_pool
    threads = lambda: [lib["num_threads"] for lib in _libraries().info() if lib["user_api"] == "blas"]
    with _libraries().limit(limits=2, user_api="blas"):
        before, a, b = threads(), worker_pool(2), worker_pool(2)
        a.__enter__()
        b.__enter__()
        assert set(threads()) == {1}
        a.__exit__(None, None, None)
        assert set(threads()) == {1}
        b.__exit__(None, None, None)
        assert threads() == before
        with pytest.raises(ZeroDivisionError), worker_pool(2) as pool:
            list(pool.map(lambda x: 1 / x, [0]))
        assert threads() == before


def test_where_cells_go_and_how_noisy_they_are():
    """Against sums over the table, gene by gene and cell by cell."""
    rng = np.random.default_rng(0)
    old = rng.poisson(rng.gamma(0.5, 8.0, 40), (30, 40)) * (rng.random((30, 40)) < 0.7)
    old[0, 0], old[1] = 200, old[1] * 0
    X, share, B, weight = sp.csr_matrix(old.astype(np.int32)), np.r_[1.0, rng.uniform(0.1, 1, 29)], rng.normal(size=(40, 5)).astype(np.float32), rng.random(40)
    H = dp.Logs(X, 1e3, 2)
    counts, step, noise = H.with_fewer(share, *dp.lots(X, 1), B, weight)
    new = sp.csr_matrix((counts, X.indices, X.indptr), shape=X.shape).toarray()
    log = lambda C, less=0: np.log1p(np.maximum(C - less, 0) * 1e3 / np.maximum(C.sum(axis=1), 1)[:, None])
    last = lambda C: log(C) - log(C, 1)                              # what the last molecule of a gene adds to its logarithm
    assert (new <= old).all() and np.array_equal(new[0], old[0]) and not np.array_equal(new, old)
    np.testing.assert_allclose(step, (log(new) - log(old)) @ B, atol=1e-4)
    want = np.column_stack([(new * last(old) * last(new)) @ weight, (new * last(new) ** 2) @ weight])
    want[0] = 0                                                      # a cell that keeps all stays where it is
    np.testing.assert_allclose(noise, want, rtol=1e-5)
    cells, genes = H.noise(weight)
    np.testing.assert_allclose(cells, (old * last(old) ** 2) @ weight, rtol=1e-3)
    np.testing.assert_allclose(genes, (old * last(old) ** 2).sum(axis=0), rtol=1e-3)


def structureless(seed, cells=1500, genes=800, fold=4.0, sizes=(1.0,)):
    """Cells of one kind, or of several that differ in nothing but their RNA content; the second half of twelve donors is captured several times as well. Embedded by PCA."""
    rng = np.random.default_rng(seed)
    donor, kind = np.repeat(np.arange(12), cells // 12), rng.integers(0, len(sizes), cells // 12 * 12)
    profile = rng.lognormal(0, 1.0, genes)
    depth = rng.poisson(600 * np.array(sizes)[kind] * rng.lognormal(0, 0.2, len(donor)) * fold ** (donor >= 6)).clip(20)
    X = sp.csr_matrix(np.stack([rng.multinomial(n, profile / profile.sum()) for n in depth]).astype(np.int32))
    H = np.log1p(X.toarray() / depth[:, None] * 1e4)
    H -= H.mean(axis=0)
    U, S, V = np.linalg.svd(H, full_matrices=False)
    return X, donor, kind, (U[:, :12] * S[:12]).astype(np.float32), V[:12].T


def test_how_much_axes_are_fitted_to_noise():
    """Genes of equal noise, cells of equal depth, no structure: by the law of Marchenko and Pastur the noise of a cell is 1 + sqrt(genes / cells) times as large on the first axes as on others."""
    for cells, genes in ((1000, 400), (600, 900)):
        rng = np.random.default_rng(cells)
        X = sp.csr_matrix(rng.multinomial(4000, np.full(genes, 1 / genes), size=cells).astype(np.int32))
        H = np.log1p(X.toarray() / 4000 * 1e4)
        _, S, V = np.linalg.svd(H - H.mean(axis=0), full_matrices=False)
        *_, T, noise, weight = dp.fitted(dp.Logs(X, 1e4, 1), V[:5].T)
        np.testing.assert_allclose(1 / (1 - T * noise.mean()), 1 + np.sqrt(genes / cells), rtol=0.05)
        np.testing.assert_allclose(weight, 1, atol=1e-3)


@pytest.mark.parametrize("sizes", [(1.0,), (0.5, 1.0, 2.0)])
def test_cells_that_leave_molecules_out_are_as_scattered_as_the_others(sizes):
    """On axes that are fitted to the noise of the shallow cells, but not to that of left-out molecules, the cells of the deeper side would lie too close together."""
    X, donor, kind, Z, V = structureless(0, sizes=sizes)
    lie, counts = equal(Z, X, donor, np.zeros(len(donor), dtype=np.int64))
    moved, stays = donor >= 6, dp.totals(counts) > 0
    plain = np.log1p(counts.toarray() / np.asarray(counts.sum(axis=1)).ravel()[:, None] * 1e4) @ V
    for k in range(len(sizes)):
        ratio = lambda Y: Y[moved & stays & (kind == k)].std(axis=0) / Y[~moved & (kind == k)].std(axis=0)
        assert ratio(plain)[2:].mean() < 0.8 and abs(ratio(lie)[2:].mean() - 1) < 0.07


def test_the_input_is_left_as_it_is():
    Z, X, donor, kind, _ = study(3, 1 / 3)
    before = [a.copy() for a in (Z, X.data, X.indices, X.indptr)]
    fulcrum.fit_arrays(Z, np.array([f"s{d:02d}" for d in donor]), pd.DataFrame({"arm": np.where(ARM > 0, "b", "a")}, index=[f"s{d:02d}" for d in range(12)]), design="~ arm", X_expr=X, seed=0)
    assert all(np.array_equal(a, b) for a, b in zip(before, (Z, X.data, X.indices, X.indptr)))


@pytest.mark.parametrize("sizes", [(1.0,), (0.5, 1.0, 2.0)])
def test_the_depth_becomes_equal_where_depth_is_all_that_tells_cells_apart(sizes):
    """Populations made from principal components of cells without structure are populations of depth: whoever compares depths within them sees no difference."""
    X, donor, _, Z, _ = structureless(2, cells=6000, genes=500, fold=3.0, sizes=sizes)
    qm = build_quantized_manifold(Z, np.array([f"s{d:02d}" for d in donor]), device="cpu")
    lie, counts = equal(Z, X, donor, qm.cell_leaf_hard)
    apart = lie[ARM[donor] == 1, 0].mean() - lie[ARM[donor] == 0, 0].mean()
    assert abs(gap(counts, donor)) < 0.02 and abs(apart) < 0.05 * lie[:, 0].std()


def filtered(seed, cells=1500, genes=500, fold=4.0, least=400, spread=0.7):
    """Cells of one kind, one arm captured several times as well as the other, and only those with enough counts and genes, as in every study."""
    rng = np.random.default_rng(seed)
    donor, profile = np.repeat(np.arange(12), cells // 12), rng.lognormal(0, 1.0, genes)
    depth = rng.poisson(700 * rng.lognormal(0, spread, len(donor)) * fold ** ARM[donor])
    C = np.stack([rng.multinomial(n, profile / profile.sum()) for n in depth]).astype(np.int32)
    passes = (depth >= least) & ((C > 0).sum(axis=1) >= np.quantile((C[depth >= least] > 0).sum(axis=1), 0.02))
    C, donor = C[passes], donor[passes]
    H = np.log1p(C / C.sum(axis=1)[:, None] * 1e4)
    U, S, _ = np.linalg.svd(H - H.mean(axis=0), full_matrices=False)
    return (U[:, :12] * S[:12]).astype(np.float32), sp.csr_matrix(C), donor


def test_both_sides_get_the_same_numbers_of_cells():
    """One side has a tenth of the cells: the other leaves cells out at random, others in every look, and the nearest cell of its donor stands for one that goes. Nothing is left out if numbers
    differ by chance only."""
    Z, X, donor, kind, _ = study(4, 1.0, depth_sd=0.0)
    assert dp.both_sides_alike(Z, X, donor, kind, ARM, np.ones((12, 1)), 0, 1) is None
    few = (ARM[donor] == 1) | (np.random.default_rng(0).random(len(donor)) < 0.1)
    Z, X, donor, kind = Z[few], X[few], donor[few], kind[few]
    look = dp.both_sides_alike(Z, X, donor, kind, ARM, np.ones((12, 1)), 0, 1)
    (places, counts, stays, stand), other = look(0), look(1)[2]
    n = np.bincount(donor[stays], minlength=12)
    assert stays[ARM[donor] == 0].all() and abs(np.log(n[ARM == 1]).mean() - np.log(n[ARM == 0]).mean()) < 0.1
    assert (counts != X).nnz == 0 and np.array_equal(places, Z[stays]) and not np.array_equal(stays, other)
    np.testing.assert_array_equal(stand[stays], np.arange(stays.sum()))
    for c in np.flatnonzero(~stays)[:50]:
        own = np.flatnonzero(donor[stays] == donor[c])
        assert stand[c] == own[np.square(places[own] - Z[c]).sum(axis=1).argmin()]


def test_cells_that_would_not_have_passed_the_filter_go():
    """Cells of the deeper side that have left out molecules are not poorer than the poorest of the other side, and all in all as deep and as scattered. They end 2 % deeper: how the number of
    genes fades with the share of the molecules is read from one try, and it fades a little faster."""
    from scipy.stats import ks_2samp
    Z, X, donor = filtered(0, cells=6000)
    deep, before = ARM[donor] == 1, dp.wealth(X)
    places, counts, stays, stand = dp.both_sides_alike(Z, X, donor, np.zeros_like(donor), ARM, np.ones((12, 1)), 0, 2)(0)
    after = dp.wealth(counts)
    assert stays[~deep].all() and 0.02 < 1 - stays[deep].mean() < 0.5 and np.array_equal(after[:, ~deep], before[:, ~deep])
    assert np.all(after[:, stays].min(axis=1) == before[:, ~deep].min(axis=1)) or np.all(after[:, stays].min(axis=1) >= before[:, ~deep].min(axis=1))
    assert (after[:, ~stays] == 0).all() and len(places) == stays.sum()
    assert abs(gap(counts, donor)) < 0.03
    assert ks_2samp(np.log(after[0][deep & stays]), np.log(after[0][~deep])).statistic < 0.06
    np.testing.assert_array_equal(stand[stays], np.arange(stays.sum()))
    assert np.array_equal(donor[stays][stand], donor)                # one of the same donor stands for a cell that goes


def test_the_filter_makes_no_calls():
    """Without that rule the poorest cells are all of the deeper side: populations of their own, false changes of abundance."""
    calls = 0
    for seed in range(6):
        Z, X, donor = filtered(seed + 1, cells=3600)
        r = fulcrum.fit_arrays(Z, np.array([f"s{d:02d}" for d in donor]), pd.DataFrame({"arm": np.where(ARM > 0, "b", "a")}, index=[f"s{d:02d}" for d in range(12)]), design="~ arm", X_expr=X, test_intrinsic=True)
        assert len(r.da_fdr) == len(donor) == len(r.manifold.cell_leaf_hard) == len(r.manifold.cell_weights) and np.isfinite(r.da_lfc).all() and np.isfinite(r.state_score).all()
        calls += int(r.da_sig.any()) + int(r.state_sig.any())
    assert calls <= 2


def test_who_stands_for_a_cell_that_goes():
    rng = np.random.default_rng(0)
    Z, donor, stays = (rng.integers(-99, 99, (300, 5)) / 8).astype(np.float32), rng.integers(0, 4, 300), rng.random(300) < 0.7
    stand = np.flatnonzero(stays)[dp.stand_in(Z, donor, stays)]
    for i in range(300):
        those = np.flatnonzero(stays & (donor == donor[i]))
        apart = np.square(Z[those] - Z[i]).sum(axis=1)
        assert stand[i] == i if stays[i] else np.square(Z[stand[i]] - Z[i]).sum() == apart.min() and donor[stand[i]] == donor[i]


def test_a_change_of_the_mixture_is_not_taken_for_a_change_of_depth():
    """Cells of one kind hold four times as much RNA as the others, and one arm has three times as many of them; the other arm is sequenced twice as deeply."""
    rng = np.random.default_rng(0)
    donor = np.repeat(np.arange(12), 300)
    kind = (rng.random(len(donor)) < np.where(ARM[donor] == 1, 0.2, 0.6)).astype(np.int64)
    base = rng.lognormal(0, 1.0, 500)
    profile = np.stack([base, base * np.exp(rng.normal(0, 1.0, 500) * (rng.random(500) < 0.3))])
    p = profile[kind] * np.exp(rng.normal(0, 0.1, (12, 500)))[donor]
    depth = rng.poisson(800 * 4.0 ** kind * 2.0 ** ARM[donor] * rng.lognormal(0, 0.25, len(donor)))
    X = sp.csr_matrix(np.stack([rng.multinomial(n, q / q.sum()) for n, q in zip(depth, p)]).astype(np.int32))
    H = np.log1p(X.toarray() / depth[:, None] * 1e4)
    U, S, _ = np.linalg.svd(H - H.mean(axis=0), full_matrices=False)
    Z = (U[:, :12] * S[:12]).astype(np.float32)
    leaf = build_quantized_manifold(Z, np.array([f"s{d:02d}" for d in donor]), device="cpu").cell_leaf_hard
    _, counts = equal(Z, X, donor, leaf)
    assert gap(X, donor, kind) > 0.6 and abs(gap(counts, donor, kind)) < 0.03


def test_float32_large_sum_matches_int32_and_float64():
    """Total UMI sums above 2^24 must not drift in float32 vs int32/float64 (depth.py best_scale)."""
    rng = np.random.default_rng(7)
    n_cells, n_genes = 600, 40
    arr = np.ones((n_cells, n_genes), dtype=np.int32)
    arr[0, 0] = 20_000_000
    arr[1:, :] = rng.integers(1, 5, size=(n_cells - 1, n_genes), dtype=np.int32)
    X_i32 = sp.csr_matrix(arr)
    X_f32 = sp.csr_matrix(arr.astype(np.float32))
    X_f64 = sp.csr_matrix(arr.astype(np.float64))
    assert float(X_f32.sum()) != float(X_i32.sum()), "Fixture must trigger float32 sum truncation!"
    donor = np.repeat(np.arange(6), n_cells // 6)
    Z = rng.normal(size=(n_cells, 4)).astype(np.float32)
    test = np.zeros(n_cells, dtype=bool)
    test[::5] = True
    s_i32 = dp.best_scale(X_i32, Z, donor, 6, test, 1e-4, 1)
    s_f32 = dp.best_scale(X_f32, Z, donor, 6, test, 1e-4, 1)
    s_f64 = dp.best_scale(X_f64, Z, donor, 6, test, 1e-4, 1)
    assert s_f32 == s_i32 == s_f64, f"dtype drift: f32={s_f32}, i32={s_i32}, f64={s_f64}"


def test_single_near_empty_shallow_cell_does_not_break_floor():
    """A single near-empty cell in the shallow arm must not drop the depth-equalization floor to near-zero."""
    rng = np.random.default_rng(11)
    n_per = 150
    donor = np.repeat(np.arange(12), n_per)
    N, G = len(donor), 250
    base = rng.lognormal(0, 0.8, G)
    base /= base.sum()
    depths = np.where(ARM[donor] == 1, rng.integers(600, 3200, size=N), rng.integers(400, 800, size=N))
    depths[0] = 5
    X = sp.csr_matrix(np.stack([rng.multinomial(int(n), base) for n in depths]).astype(np.int32))
    H = np.log1p(X.toarray() / np.maximum(depths[:, None], 1) * 1e4)
    U, S, _ = np.linalg.svd(H - H.mean(axis=0), full_matrices=False)
    Z = (U[:, :8] * S[:8]).astype(np.float32)
    leaf = np.zeros(N, dtype=np.int64)
    fewer = dp.at_equal_depth(Z, X, donor, leaf, ARM.astype(np.float64), np.ones((12, 1)), 0, 1)
    assert fewer is not None
    _, counts0, stays0 = fewer(0)
    deep_mask = ARM[donor] == 1
    deep_kept_totals = dp.totals(counts0)[deep_mask & stays0]
    assert deep_kept_totals.min() >= 300.0, f"Near-empty shallow cell broke floor: min kept deep UMI = {deep_kept_totals.min()}"


def test_zeros_that_are_stored_change_nothing():
    """A sparse matrix may hold zeros in so many words, as matrices that were changed in place do. Counts say the same with them and without them, and the matrix is left as it is."""
    Z, X, donor, kind, _ = study(3, 1 / 3)
    ids, meta = np.array([f"s{d:02d}" for d in donor]), pd.DataFrame({"arm": np.where(ARM > 0, "b", "a")}, index=[f"s{d:02d}" for d in range(12)])
    cell, gene = np.nonzero((X.toarray() == 0) & (np.random.default_rng(0).random(X.shape) < 0.3))
    A = X.tocoo()
    stored = sp.coo_matrix((np.r_[A.data, np.zeros(len(cell), A.dtype)], (np.r_[A.row, cell], np.r_[A.col, gene])), shape=X.shape).tocsr()
    many = stored.nnz
    assert many > X.nnz
    a, b = (fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=Y, test_intrinsic=True, seed=0) for Y in (X, stored))
    assert a.n_leaves > 1 and stored.nnz == many
    for what in ("da_fdr", "da_lfc", "da_score", "state_fdr", "state_score"):
        np.testing.assert_array_equal(getattr(a, what), getattr(b, what))


def test_logs_noise_and_with_fewer_guard_stored_zeros():
    """Logs.noise and Logs.with_fewer must never produce NaN even if called directly on CSR with stored zeros."""
    rng = np.random.default_rng(19)
    arr = rng.poisson(2.0, size=(120, 25)).astype(np.float32)
    X_clean = sp.csr_matrix(arr)
    rz, cz = np.nonzero(arr == 0)
    A = X_clean.tocoo()
    X_sz = sp.coo_matrix(
        (np.r_[A.data, np.zeros(min(40, len(rz)), dtype=np.float32)],
         (np.r_[A.row, rz[:40]], np.r_[A.col, cz[:40]])),
        shape=X_clean.shape,
    ).tocsr()
    H = dp.Logs(X_sz, scale=10000.0, threads=1)
    w, g = H.noise(np.ones(25))
    assert np.all(np.isfinite(w)) and np.all(np.isfinite(g))
    cells, genes = dp.lots(X_sz, 1)
    B = rng.normal(size=(25, 4))
    cnts, step, ns = H.with_fewer(np.full(120, 0.5), cells, genes, B, np.ones(25))
    assert np.all(np.isfinite(cnts)) and np.all(np.isfinite(step)) and np.all(np.isfinite(ns))


def test_narrow_integer_dtypes_match_int32_and_float32():
    """uint8, int16, uint16, int32, float32, and float64 count matrices must give identical results without wraparound."""
    rng = np.random.default_rng(23)
    N, G = 400, 30
    arr = rng.poisson(10, size=(N, G)).clip(0, 200)
    Z = rng.normal(size=(N, 6)).astype(np.float32)
    ids = np.array([f"D{i % 10:02d}" for i in range(N)])
    meta = pd.DataFrame({"arm": ["a" if i < 5 else "b" for i in range(10)]}, index=[f"D{i:02d}" for i in range(10)])
    ref = fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=sp.csr_matrix(arr.astype(np.int32)), test_intrinsic=True, seed=0)
    for dt in (np.uint8, np.int16, np.uint16, np.float32, np.float64):
        res = fulcrum.fit_arrays(Z, ids, meta, design="~ arm", X_expr=sp.csr_matrix(arr.astype(dt)), test_intrinsic=True, seed=0)
        np.testing.assert_array_equal(res.da_fdr, ref.da_fdr)
        np.testing.assert_array_equal(res.state_fdr, ref.state_fdr)


def test_alike_and_fit_handle_zero_column_nuisance_design():
    """depth.alike and no-intercept zero-sum contrast designs with counts must not fail on empty/no-intercept X0."""
    sz = np.array([100.0, 110.0, 95.0, 300.0, 310.0, 290.0])
    x = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
    out = dp.alike(sz, x, np.zeros((6, 0), dtype=np.float64))
    assert np.all(np.isfinite(out)) and out.shape == (6,)
    Z, X, donor, _, _ = study(3, 1 / 3)
    ids = np.array([f"s{d:02d}" for d in donor])
    meta = pd.DataFrame({"arm": np.where(ARM > 0, "b", "a")}, index=[f"s{d:02d}" for d in range(12)])
    res = fulcrum.fit_arrays(Z, ids, meta, design="~ 0 + arm", contrast="arm[b] - arm[a]", X_expr=X, test_intrinsic=True, seed=0)
    assert np.all(np.isfinite(res.da_fdr)) and np.all(np.isfinite(res.state_fdr))


def test_multidof_q_ge_2_alike_gl_invariant():
    """Multi-DOF alike() equalizes 3-group (1x, 2x, 4x) depths and is invariant to GL(q) reference-level reparameterization."""
    from fulcrum.depth import alike
    size = np.array([1000.0] * 4 + [2000.0] * 4 + [4000.0] * 4)
    X0 = np.ones((12, 1))
    # Reference = group A vs Reference = group C (invertible GL(2) change of basis)
    Xt_A = np.column_stack([[0]*4 + [1]*4 + [0]*4, [0]*4 + [0]*4 + [1]*4]).astype(np.float64)
    Xt_C = np.column_stack([[1]*4 + [0]*4 + [0]*4, [0]*4 + [1]*4 + [0]*4]).astype(np.float64)
    out_A = alike(size, Xt_A, X0)
    out_C = alike(size, Xt_C, X0)
    np.testing.assert_allclose(out_A, out_C, rtol=1e-10, atol=1e-10)
    assert out_A.max() / out_A.min() < 1.05
    # Extreme column-scale ratio (1 vs 1e12) must not drop the smaller-scale column
    Xt_scaled = np.column_stack([Xt_A[:, 0], 1e12 * Xt_A[:, 1]])
    out_sc = alike(size, Xt_scaled, X0)
    np.testing.assert_allclose(out_sc, out_A, rtol=1e-10, atol=1e-10)


def test_reproject_onto_manifold_preserves_mass_and_structure():
    """Streaming reproject_onto_manifold preserves tree topology and total cell mass on shifted coordinates."""
    from fulcrum.quantize import build_quantized_manifold, reproject_onto_manifold
    rng = np.random.default_rng(7)
    Z = np.vstack([rng.normal(-3.0, 0.7, (400, 6)), rng.normal(3.0, 0.7, (400, 6))]).astype(np.float32)
    donors = np.array([f"D{i % 8:02d}" for i in range(800)])
    qm0 = build_quantized_manifold(Z, donors, device="cpu")
    qm_id = reproject_onto_manifold(Z, qm0, qm0.donor_codes, device="cpu")
    np.testing.assert_allclose(qm_id.C_leaf, qm0.C_leaf, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(qm_id.gram_leaves, qm0.gram_leaves, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(qm_id.kappa_leaf, qm0.kappa_leaf, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(qm_id.leaf_masses, qm0.leaf_masses, rtol=1e-12, atol=1e-12)
    Z_shift = (Z + rng.normal(0.0, 0.1, Z.shape)).astype(np.float32)
    qm1 = reproject_onto_manifold(Z_shift, qm0, qm0.donor_codes, device="cpu")
    assert qm1.C_leaf.shape == qm0.C_leaf.shape
    np.testing.assert_allclose(qm1.C_leaf.sum(), 800.0, rtol=1e-5)
    assert np.all(np.isfinite(qm1.C_leaf)) and np.all(np.isfinite(qm1.gram_leaves))
    try:
        import torch
        if torch.cuda.is_available():
            qm1_cu = reproject_onto_manifold(Z_shift, qm0, qm0.donor_codes, device="cuda")
            np.testing.assert_allclose(qm1_cu.C_leaf, qm1.C_leaf, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(qm1_cu.cell_leaf_hard, qm1.cell_leaf_hard)
    except ImportError:
        pass


def test_reproject_onto_manifold_translation_invariant():
    """reproject_onto_manifold() is invariant to large constant coordinate shifts (Z + 1e4)."""
    from dataclasses import replace
    from fulcrum.quantize import build_quantized_manifold, reproject_onto_manifold
    rng = np.random.default_rng(13)
    Z = np.vstack([rng.normal(-3.0, 0.7, (240, 6)), rng.normal(3.0, 0.7, (240, 6))]).astype(np.float32)
    sids = np.repeat([f"D{i}" for i in range(8)], 60)
    qm = build_quantized_manifold(Z, sids, device="cpu")
    r0 = reproject_onto_manifold(Z, qm, qm.donor_codes, device="cpu")
    shift = np.float32(1e4)
    qm_s = replace(qm, leaf_centroids=qm.leaf_centroids + float(shift))
    r1 = reproject_onto_manifold(Z + shift, qm_s, qm.donor_codes, device="cpu")
    np.testing.assert_allclose(r1.C_leaf, r0.C_leaf, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r1.leaf_iso_vars, r0.leaf_iso_vars, rtol=1e-5, atol=1e-6)


def test_multidof_alike_partially_nested_within_blocks():
    """Pre-projection column scaling prevents ~1e-16 roundoff from inflating q_eff on partially-nested within_blocks contrasts."""
    from fulcrum.depth import alike, within_blocks
    D = 16
    blocks = np.repeat(np.arange(4), 4)
    arm_b = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    arm_c = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float64)
    X_q2 = np.column_stack([arm_b, arm_c])
    X0 = np.ones((D, 1), dtype=np.float64)
    X0_blk = within_blocks(X_q2, X0, blocks)
    X0_blk_1 = within_blocks(arm_b, X0, blocks)
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        size = np.exp(np.log(2000.0) + rng.normal(0.0, 0.30, D))
        size[arm_b > 0] *= 1.6
        out_q2 = alike(size, X_q2, X0_blk)
        out_q1 = alike(size, arm_b, X0_blk_1)
        np.testing.assert_allclose(out_q2, out_q1, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(out_q2[arm_c > 0], size[arm_c > 0], rtol=1e-12, atol=1e-10)


def test_reproject_onto_manifold_scale_invariant_e2e():
    """reproject_onto_manifold and end-to-end fit_arrays preserve exact scale invariance Z -> 1e-4 * Z."""
    import fulcrum as fl
    from fulcrum.quantize import build_quantized_manifold, reproject_onto_manifold
    rng = np.random.default_rng(7)
    D, n_per = 12, 40
    Z_parts, d_parts = [], []
    for d in range(D):
        c0 = rng.normal(-3.0, 0.5, (n_per // 2, 6))
        c1 = rng.normal(3.0, 0.5, (n_per // 2, 6))
        Z_parts.append(np.vstack([c0, c1]))
        d_parts.append(np.full(n_per, f"D{d:02d}"))
    Z = np.vstack(Z_parts).astype(np.float32)
    sids = np.concatenate(d_parts)
    qm1 = build_quantized_manifold(Z, sids, device="cpu")
    rp1 = reproject_onto_manifold(Z, qm1, qm1.donor_codes, device="cpu")
    Z_s = (Z * np.float32(2.0 ** -14)).astype(np.float32)
    qm2 = build_quantized_manifold(Z_s, sids, device="cpu")
    rp2 = reproject_onto_manifold(Z_s, qm2, qm2.donor_codes, device="cpu")
    assert len(qm1.leaf_masses) == len(qm2.leaf_masses)
    np.testing.assert_allclose(np.sort(rp1.C_leaf.ravel()), np.sort(rp2.C_leaf.ravel()), rtol=1e-5, atol=1e-5)
    X_arr = rng.poisson(3.0, size=(D * n_per, 80)).astype(np.int32)
    X_arr[D * n_per // 2 :] = rng.poisson(9.0, size=(D * n_per // 2, 80)).astype(np.int32)
    X_csr = sp.csr_matrix(X_arr)
    meta = pd.DataFrame({"grp": pd.Categorical(["ctrl"] * 6 + ["case"] * 6, categories=["ctrl", "case"])}, index=[f"D{d:02d}" for d in range(D)])
    r1 = fl.fit_arrays(Z, sids, meta, design="~ grp", contrast="grp[T.case]", X_expr=X_csr, test_intrinsic=False, device="cpu", seed=0)
    r2 = fl.fit_arrays(Z_s, sids, meta, design="~ grp", contrast="grp[T.case]", X_expr=X_csr, test_intrinsic=False, device="cpu", seed=0)
    assert int(np.sum(r1.da_sig != r2.da_sig)) == 0
    np.testing.assert_allclose(r1.da_fdr, r2.da_fdr, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r1.da_lfc, r2.da_lfc, rtol=1e-4, atol=1e-4)


def test_multidof_states_table_alike_gl_invariant():
    """Within-community States.table(fair=True) + depth.alike() is strictly GL(q)/reference-level invariant on unbalanced (3, 5, 7) unequal-depth/cell-count cohorts."""
    from fulcrum import expression as ex
    rng = np.random.default_rng(31)
    D, G = 15, 120
    arm = np.r_[np.zeros(3, int), np.ones(5, int), np.full(7, 2, int)]
    n_per = np.where(arm == 2, 90, np.where(arm == 1, 50, 35))
    donor = np.repeat(np.arange(D, dtype=np.int64), n_per)
    leaf = rng.integers(0, 2, size=len(donor))
    base = rng.lognormal(-0.5, 0.8, size=G)
    p = base / base.sum()
    depth = np.where(arm[donor] == 2, 2400.0, np.where(arm[donor] == 1, 1400.0, 800.0))
    X = sp.csr_matrix(rng.poisson(p[None, :] * depth[:, None]).astype(np.int32))
    X0 = np.ones((D, 1))
    X_A = np.column_stack([(arm == 1).astype(float), (arm == 2).astype(float)])
    X_C = np.column_stack([(arm == 0).astype(float), (arm == 1).astype(float)])
    X_gl = X_A @ np.array([[1.7, -0.9], [0.4, 2.5]]) + np.array([3.0, -2.0])
    outs = []
    for X_in in (X_A, X_C, X_gl):
        Xc = ex._canonical_target_matrix(X_in)
        refs = ex.References(Xc, np.zeros(D), 0.1, np.random.default_rng(5), q_dim=2)
        st = ex.States(X, donor, leaf, np.array([[0, 1]], dtype=np.int64), X0, Xc, refs, seed=0, threads=1, q_dim=2)
        outs.append(st.statistics()[0])
    np.testing.assert_array_equal(outs[1], outs[0])
    np.testing.assert_array_equal(outs[2], outs[0])


def test_multidof_3group_qc_filtered_depth_null_calibrated():
    """3-group QC-filtered 3x depth-confounded null stays calibrated for both DA and hierarchical expression (previously 55-100% expr FP on linear fallback)."""
    da_hits = expr_hits = 0
    for s in range(8):
        rng = np.random.default_rng(9100 + s)
        D, n_cells, n_genes, n_types = 15, 200, 400, 4
        arm = np.repeat([0, 1, 2], 5)
        base = rng.lognormal(-0.5, 1.0, size=n_genes)
        profile = base[None, :] * np.exp(rng.normal(0.0, 1.2, (n_types, n_genes)) * (rng.random((n_types, n_genes)) < 0.25))
        donor_bio = np.exp(rng.normal(0.0, 0.15, (D, n_genes)))
        donor_raw = np.repeat(np.arange(D), int(n_cells * 1.8))
        kind_raw = rng.choice(n_types, size=len(donor_raw), p=[0.35, 0.30, 0.25, 0.10])
        lam = 650.0 * np.array([1.0, 1.4, 0.8, 1.8])[kind_raw] * np.array([1.0, 1.0, 3.0])[arm][donor_raw] * rng.lognormal(0.0, 0.65, len(donor_raw))
        p = profile[kind_raw] * donor_bio[donor_raw]
        p /= p.sum(axis=1, keepdims=True)
        C = rng.poisson(p * lam[:, None]).astype(np.int32)
        passes = (C.sum(axis=1) >= 350) & ((C > 0).sum(axis=1) >= 40)
        C, donor = C[passes], donor_raw[passes]
        idx = np.concatenate([np.flatnonzero(donor == d)[:n_cells] for d in range(D)])
        C, donor = C[idx], donor[idx]
        H = np.log1p(C / np.maximum(C.sum(axis=1, keepdims=True), 1.0) * 1e4)
        H -= H.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(H, full_matrices=False)
        Z = (U[:, :10] * S[:10]).astype(np.float32)
        names = np.array([f"D{d:02d}" for d in range(D)])
        meta = pd.DataFrame({"grp": pd.Categorical(["A"] * 5 + ["B"] * 5 + ["C"] * 5)}, index=names)
        r = fulcrum.fit_arrays(Z, names[donor], meta, design="~ grp", contrast="grp", X_expr=sp.csr_matrix(C), test_intrinsic=True, align="auto", seed=0, device="cpu")
        assert r.states is not None and r.intrinsic is None
        da_hits += int(r.da_sig.any())
        expr_hits += int(r.state_sig.any())
    assert da_hits <= 2 and expr_hits <= 2, f"3-group depth-null FPR too high: DA={da_hits}/8, EXPR={expr_hits}/8"
