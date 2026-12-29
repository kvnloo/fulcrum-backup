"""Two samples of one donor, one from either arm, and a design that names the donor."""
import warnings

import numpy as np
import pandas as pd

import fulcrum
from fulcrum import abundance as ab


def paired(seed, pairs=6, fold=1.0, cells=150, kinds=6, K=8):
    """Every donor gives a sample to either arm. Populations differ in size from donor to donor, and between the two samples of a donor; in the second arm the first is `fold` times as large."""
    rng = np.random.default_rng([seed, 7])
    centre, names = 8 * np.linalg.qr(rng.normal(size=(K, K)))[0][:kinds], [f"S{i:02d}" for i in range(2 * pairs)]
    donor, case = np.repeat(np.arange(pairs), 2), np.tile([0, 1], pairs)
    size = np.exp(rng.normal(0, 0.4, (pairs, kinds))[donor] + rng.normal(0, 0.2, (2 * pairs, kinds)))
    size[case == 1, 0] *= fold
    kind = np.concatenate([rng.choice(kinds, cells, p=p / p.sum()) for p in size])
    table = pd.DataFrame({"group": np.where(case, "case", "control"), "pair": [f"P{d}" for d in donor], "batch": [f"B{d % 2}" for d in donor]}, index=names)
    return (centre[kind] + rng.normal(size=(len(kind), K))).astype(np.float32), np.repeat(names, cells), table, kind


def fit(places, sample, table, design, **more):
    out, test = [], ab.Abundance.test
    ab.Abundance.test = lambda self, *a, **k: (out.append(self.unit), test(self, *a, **k))[1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fulcrum.fit_arrays(places, sample, table, design=design, contrast="group[T.control]", test_intrinsic=False, device="cpu", **more), out[0]
    finally:
        ab.Abundance.test = test


def test_the_two_samples_of_a_pair_have_one_sign():
    """What the design leaves of them is one number and its negative. In a study in which nothing changed it is as large as in this one, whatever its sign: with a sign for each of the two it would vanish
    half of the time and double the other half. Samples that share a batch, or nothing, have signs of their own."""
    places, sample, table, _ = paired(1)
    together = lambda design, **more: np.equal.outer(*2 * [fit(places, sample, table, design, **more)[1]])
    pairs = together("~ group + pair")
    assert np.all(pairs.sum(axis=0) == 2)
    np.testing.assert_array_equal(pairs, together("~ group", sample_blocks=table["pair"].to_numpy()))
    for design in ("~ group", "~ group + batch"):
        np.testing.assert_array_equal(together(design), np.eye(12, dtype=bool))


def test_a_change_within_pairs_is_found():
    """Of the first population a fifth is left in one of the two samples of every donor."""
    for seed in range(3):
        places, sample, table, kind = paired(seed, pairs=10, fold=0.2)
        r = fit(places, sample, table, "~ group + pair")[0]
        assert r.da_sig[kind == 0].mean() > 0.9 and r.da_sig[kind != 0].mean() < 0.25
        assert abs(np.median(r.da_lfc[kind == 0]) - np.log2(5)) < 0.6                                # control against case


def test_donors_with_one_sample_go_with_nobody():
    """Of four donors one sample is missing. Of the other one nothing is left once the donor is fitted. All others are pairs, each with a sign of its own, and a change is found in them."""
    places, sample, table, kind = paired(2, pairs=14, fold=0.2)
    gone = table.index[[0, 3, 5, 20]]
    here = ~np.isin(sample, gone)
    r, unit = fit(places[here], sample[here], table.drop(index=gone), "~ group + pair")
    assert sorted(np.bincount(unit)) == [1] * 4 + [2] * 10
    assert r.da_sig[kind[here] == 0].mean() > 0.9 and r.da_sig[kind[here] != 0].mean() < 0.25
