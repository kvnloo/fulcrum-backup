"""Annotated types as an input: no population is made of parts of two, and nothing else changes."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import fulcrum
from fulcrum import api
from fulcrum.forest import Look, bring_together
from fulcrum.trees import grow, grow_apart

RESULTS = ("da_fdr", "da_score", "da_lfc", "da_neglog10_p", "da_sig")


def cohort(seed, arms=(6, 6), cells=200, islands=5, K=8, fold=1.0, noise=0.2):
    """Islands of cells, each of two types that lie in the very same places. In the second arm the odds of the first type of the first island against the other one are `fold` times as large: what is seen
    of the places does not change."""
    rng = np.random.default_rng([seed, 11])
    centre = 9 * np.linalg.qr(rng.normal(size=(K, K)))[0][:islands]
    places, donor, kind = [], [], []
    for d in range(sum(arms)):
        share, part = np.exp(rng.normal(0, noise, islands)), 1 / (1 + np.exp(rng.normal(0, noise, islands) - np.log(fold) * ((d >= arms[0]) - 0.5) * (np.arange(islands) == 0)))
        kind.append(rng.choice(2 * islands, cells, p=np.stack([share * part, share * (1 - part)], axis=1).ravel() / share.sum()))
        places.append(centre[kind[-1] // 2] + rng.normal(size=(cells, K)))
        donor += [f"D{d:02d}"] * cells
    table = pd.DataFrame({"group": ["control"] * arms[0] + ["case"] * arms[1]}, index=[f"D{d:02d}" for d in range(sum(arms))])
    return np.vstack(places).astype(np.float32), np.array(donor), table, np.concatenate(kind)


def fit(places, donor, table, **more):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fulcrum.fit_arrays(places, donor, table, design="~ group", contrast="group[T.control]", device="cpu", **more)


def names(kind):
    return np.array([f"type {k}" for k in "KJIHGFEDCBA"])[kind]


def test_one_type_for_all_cells_says_nothing():
    """To the last digit."""
    places, donor, table, kind = cohort(1, fold=3.0)
    a, b = fit(places, donor, table), fit(places, donor, table, labels=np.full(len(kind), "cell"))
    for what in RESULTS:
        np.testing.assert_array_equal(getattr(a, what), getattr(b, what))


def test_names_of_types_and_the_order_of_cells_are_of_no_account():
    places, donor, table, kind = cohort(2, fold=3.0)
    a = fit(places, donor, table, labels=names(kind))
    order = np.random.default_rng(0).permutation(len(kind))
    b = fit(places[order], donor[order], table, labels=(10 - kind)[order])
    for what in RESULTS:
        np.testing.assert_array_equal(getattr(a, what)[order], getattr(b, what))


def test_no_leaf_holds_cells_of_two_types():
    """Not in the leaves that cells are given to, nor in their memberships; and a type that a tree has not come upon among the cells it was grown on has a leaf, too."""
    places, donor, table, kind = cohort(3)
    for k in (0, 2, 4, 6):                                           # one cell is left of each: trees that are grown on some of the cells miss most of them
        kind[np.flatnonzero(kind == k)[1:]] = k + 1
    code = np.unique(donor, return_inverse=True)[1]
    look = Look.at(places, code, len(table), np.random.default_rng(0).permutation(len(kind)), kind)
    weights = np.random.default_rng(1).gamma(4, size=(3, len(table)))
    for tree in look.plant() + look.plant(weights, cells=np.array([len(kind), 900, 300])):
        np.testing.assert_array_equal(tree.label[tree.leaf], kind)
        for k in range(10):
            mine = look.places[kind == k]
            seen = tree.spread_out(mine, np.eye(len(tree)), label=kind[kind == k])
            assert np.all(seen[:, tree.label != k] == 0)
            np.testing.assert_allclose(seen.sum(axis=1), 1, atol=1e-6)
            assert np.array_equal(seen.argmax(axis=1), tree.leaf[kind == k]) or np.mean(seen.argmax(axis=1) == tree.leaf[kind == k]) > 0.999


def test_a_type_is_a_node_of_every_tree():
    """Even if another type lies in the middle of it, and overlaps there more than the two ends of the first do."""
    rng = np.random.default_rng(5)
    kind, donor = np.repeat([0, 1], [3000, 1000]), np.tile(np.arange(8), 500)
    places = rng.normal(size=(4000, 3))
    places[:3000, 0] += rng.uniform(-12, 12, 3000)
    look = Look.at(places.astype(np.float32), donor, 8, rng.permutation(4000), kind)
    for tree in look.plant() + look.plant(rng.gamma(4, size=(2, 8)), cells=np.array([4000, 1500])):
        below = [{v} for v in range(len(tree))]
        for a, b in tree.merges:
            below.append(below[a] | below[b])
        assert len(tree) > 4
        for k in (0, 1):
            assert set(np.flatnonzero(tree.label == k)) in below


def test_donors_are_brought_together_type_by_type():
    """Two types have changed places in half of the donors. Places alone see the same two populations everywhere and leave them where they are; with types each comes closer to itself."""
    rng = np.random.default_rng(3)
    kind, donor = np.tile(np.repeat([0, 1], 150), 12), np.repeat(np.arange(12), 300)
    places, half = rng.normal(size=(3600, 4)), donor >= 6
    places[:, 0] += np.where(kind == 0, -0.75, 0.75) * np.where(half, -1, 1)
    gap = {}
    for label in (None, kind):
        look = Look.at(places.astype(np.float32), donor, 12, rng.permutation(3600), label)
        between = lambda: np.linalg.norm(look.places[(kind == 0) & half].mean(axis=0) - look.places[(kind == 0) & ~half].mean(axis=0))
        before = between()
        bring_together([look], [np.arange(3600)], 3600, None, None, 0, 2)
        gap[label is not None] = between() / before
    assert gap[False] > 0.9 and gap[True] < 0.5


def test_types_are_divided_as_cells_are_without_them():
    """A type by itself, with the share of the weight that it has: as fine as if there were no types, and in the same places if they lie far apart."""
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.normal(size=(400, 3)) + [0, 0, 0], rng.normal(size=(400, 3)) + [8, 0, 0], rng.normal(size=(800, 3)) + [40, 0, 0]]).astype(np.float32)
    w, label = np.full(1600, 1 / 1600), np.repeat([1, 1, 0], [400, 400, 800])
    whole, apart = grow([x], [w], np.array([1600.0]), 0.02)[0], grow_apart([x], [w], np.array([1600.0]), 0.02, 1, [label])[0]
    assert len(np.unique(apart)) == len(np.unique(whole)) == 3
    assert len(np.unique(apart * 3 + whole)) == 3                    # one leaf for one leaf
    assert apart[label == 0].max() < apart[label == 1].min()         # numbered type by type


def test_a_type_that_no_place_tells_from_another():
    """The first of two types in the same places grows at the cost of the other. Places alone cannot know (one study in twenty is called by chance); with types both are called, one up and one down."""
    blind = 0
    for seed in range(3):
        places, donor, table, kind = cohort(seed, arms=(10, 10), fold=6.0)
        a, b = fit(places, donor, table), fit(places, donor, table, labels=names(kind))
        blind += a.da_sig[kind < 2].any()
        assert b.da_sig[kind == 0].mean() > 0.9 and b.da_sig[kind == 1].mean() > 0.9
        assert np.median(b.da_lfc[kind == 0]) < -0.5 and np.median(b.da_lfc[kind == 1]) > 0.5         # control against case
    assert blind <= 1


def test_nothing_changed():
    """Types that no place tells apart, twelve studies: one with a call is what chance allows."""
    called = 0
    for seed in range(12):
        places, donor, table, kind = cohort(100 + seed, noise=0.4)
        called += fit(places, donor, table, labels=names(kind)).da_sig.any()
    assert called <= 2


def test_part_of_a_type():
    """Types do not keep changes inside of them from being seen."""
    rng = np.random.default_rng(6)
    centre, places, donor, kind, part = np.zeros((4, 6)), [], [], [], []
    centre[1, 0], centre[2, 1], centre[3, 2] = 6, 14, 14             # the first two are of one type
    for d in range(16):
        share = np.exp(rng.normal(0, 0.2, 4) + np.array([0, -1.5 + 1.8 * (d >= 8), 0, 0]))
        part.append(rng.choice(4, 250, p=share / share.sum()))
        places.append(centre[part[-1]] + rng.normal(size=(250, 6)))
        donor += [f"D{d:02d}"] * 250
    part = np.concatenate(part)
    kind = np.array(["A", "A", "B", "C"])[part]
    r = fit(np.vstack(places).astype(np.float32), np.array(donor), pd.DataFrame({"group": ["control"] * 8 + ["case"] * 8}, index=[f"D{d:02d}" for d in range(16)]), labels=kind)
    assert r.da_sig[part == 1].mean() > 0.9 and r.da_sig[part != 1].mean() < 0.05


def test_expression_stays_in_the_type_that_changed(monkeypatch):
    """Two types in the same places; genes of one of them are halved in one arm. Without types their leaves are the same and both are called. Cells are ranked type by type, too, and so is what of a
    difference in depth is taken for one."""
    places, donor, table, kind = cohort(7, cells=300, islands=3)
    rng = np.random.default_rng(8)
    mean = np.exp(rng.normal(0.5, 0.6, 120)) * np.where(np.arange(120)[None] % 6 == kind[:, None] % 6, 2.0, 1.0)
    case = (table["group"].loc[donor] == "case").to_numpy()
    mean[np.ix_((kind == 0) & case, np.arange(0, 40, 2))] *= 0.4
    mean[np.ix_((kind == 0) & ~case, np.arange(1, 40, 2))] *= 0.4
    X = sparse.csr_matrix(rng.poisson(mean).astype(np.float32))
    asked, real = [], api.both_sides_alike
    monkeypatch.setattr(api, "both_sides_alike", lambda Z, X, donor, leaf, *more: asked.append(leaf) or real(Z, X, donor, leaf, *more))
    r = fit(places, donor, table, labels=names(kind), X_expr=X, gene_names=np.arange(120).astype(str), test_intrinsic=True)
    assert r.state_sig[kind == 0].mean() > 0.9 and r.state_sig[kind != 0].mean() < 0.02
    assert r.state_score[kind == 0].min() > r.state_score[kind == 1].max()
    leaf, number = asked[0], pd.factorize(kind)[0]
    assert len(np.unique(leaf)) == len(np.unique(leaf * 10 + number)) >= 6                           # no leaf of two types


def test_what_is_wrong_with_labels_is_said():
    ad = pytest.importorskip("anndata")
    places, donor, table, kind = cohort(9, arms=(3, 3), cells=80)
    for bad in (names(kind)[:-1], np.where(np.arange(len(kind)) == 5, None, names(kind)), np.where(np.arange(len(kind)) == 5, np.nan, kind)):
        with pytest.raises(ValueError, match="labels must name the type of every cell"):
            fit(places, donor, table, labels=bad)
    with pytest.raises(ValueError, match="a sample has only 80 cells"):                              # a name for every cell is none for a type
        fit(places, donor, table, labels=np.arange(len(kind)))
    a = ad.AnnData(np.zeros((len(kind), 1), dtype=np.float32), obs=pd.DataFrame({"donor": donor, "group": table["group"].loc[donor].to_numpy(), "type": pd.Categorical(names(kind))}, index=np.arange(len(kind)).astype(str)))
    a.obsm["X_pca"] = places
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(KeyError, match="label_key"):
            fulcrum.fit(a, design="~ group", contrast="group[T.control]", label_key="kind", device="cpu")
        r = fulcrum.fit(a, design="~ group", contrast="group[T.control]", label_key="type", device="cpu")
    np.testing.assert_array_equal(r.da_fdr, fit(places, donor, table, labels=names(kind)).da_fdr)
    assert set(r.leaf_table["label"]) == set(names(kind)) and np.array_equal(r.leaf_table["label"].to_numpy()[r.manifold.cell_leaf_hard], names(kind))
    assert "label" not in fit(places, donor, table).leaf_table


def test_v0200_fix1_to_fix5_depth_purity_projection_sha_and_scalar_guard():
    """FIX-1..5: Label-aware stand_in & at_equal_depth (0 cross-type mismatches/bleed), decoded manifold.tree.label + unseen label projection, TD-269 labels hash, 0-D ValueError."""
    import scipy.sparse as _sp
    from fulcrum.quantize import project_leaf_values_streaming

    rng = np.random.default_rng(2026)
    D, K, G = 12, 8, 80
    base = np.full(G, 1.5)
    Zs, Xs, donors, lbls = [], [], [], []
    for d in range(D):
        is_case = d >= D // 2
        n_each = 180 if is_case else 75  # 2.4x unequal cell counts per donor + 1.8x depth skew!
        z_a = rng.normal(0.0, 1.0, (n_each, K)).astype(np.float32)
        z_b = rng.normal(0.0, 1.0, (n_each, K)).astype(np.float32)
        z_c = (np.r_[8.0, np.zeros(K - 1)] + rng.normal(0.0, 1.0, (n_each, K))).astype(np.float32)
        lam_a = base * (1.8 if is_case else 1.0)
        lam_b = base * (1.8 if is_case else 1.0)
        if is_case:
            lam_b[:15] *= 4.0
        lam_c = base * (1.8 if is_case else 1.0)
        Zs.append(np.vstack([z_a, z_b, z_c]))
        Xs.append(np.vstack([
            rng.poisson(lam_a, (n_each, G)),
            rng.poisson(lam_b, (n_each, G)),
            rng.poisson(lam_c, (n_each, G)),
        ]).astype(np.int32))
        donors.append(np.full(3 * n_each, f"D{d:02d}"))
        lbls.append(np.concatenate([np.full(n_each, "Type_A"), np.full(n_each, "Type_B"), np.full(n_each, "Type_C")]))
    Z = np.vstack(Zs)
    X = _sp.csr_matrix(np.vstack(Xs))
    donor_arr = np.concatenate(donors)
    label_arr = np.concatenate(lbls)
    meta = pd.DataFrame({"grp": ["ctrl"] * (D // 2) + ["case"] * (D // 2)}, index=[f"D{d:02d}" for d in range(D)])

    r = fulcrum.fit_arrays(Z, donor_arr, meta, design="~ grp", contrast="grp", X_expr=X, test_intrinsic=True, labels=label_arr, seed=0)
    assigned_lbl = r.leaf_table["label"].to_numpy()[r.manifold.cell_leaf_hard]
    assert np.array_equal(assigned_lbl, label_arr), f"Found {int((assigned_lbl != label_arr).sum())} cross-type mismatches!"
    assert float(r.state_sig[label_arr == "Type_B"].mean()) > 0.80
    assert float(r.state_sig[label_arr == "Type_A"].mean()) < 0.02

    V = np.eye(r.n_leaves, dtype=np.float64)
    P_known = project_leaf_values_streaming(Z, r.manifold, V, label=label_arr)
    assert np.isfinite(P_known).all()
    assert float(np.mean(r.leaf_table["label"].to_numpy()[np.argmax(P_known, axis=1)] == label_arr)) == 1.0
    P_unseen = project_leaf_values_streaming(Z, r.manifold, V, label=np.full(len(Z), "NEVER_SEEN_TYPE"))
    assert np.isfinite(P_unseen).all() and np.allclose(P_unseen.sum(axis=1), 1.0, atol=1e-5)

    r_none = fulcrum.fit_arrays(Z, donor_arr, meta, design="~ grp", contrast="grp", test_intrinsic=False, labels=None, seed=0)
    r_l1 = fulcrum.fit_arrays(Z, donor_arr, meta, design="~ grp", contrast="grp", test_intrinsic=False, labels=label_arr, seed=0)
    r_l2 = fulcrum.fit_arrays(Z, donor_arr, meta, design="~ grp", contrast="grp", test_intrinsic=False, labels=np.where(label_arr == "Type_A", "Type_B", label_arr), seed=0)
    assert r_none.input_sha256 != r_l1.input_sha256 and r_l1.input_sha256 != r_l2.input_sha256

    with pytest.raises(ValueError, match="1-D"):
        fulcrum.fit_arrays(Z, donor_arr, meta, design="~ grp", contrast="grp", test_intrinsic=False, labels="Type_A", seed=0)
