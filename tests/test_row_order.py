"""Results hang on the cells, not on which of them stands first in the table: they are the same to the last digit if the rows are shuffled."""
import warnings

import numpy as np
import pandas as pd
import pytest

import fulcrum
from fulcrum import abundance as ab


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_leaf_without_a_cell(seed, monkeypatch):
    """Random studies look for their surest change among some of the cells and one cell of every leaf. Populations are drawn out here, so some leaves hold no cell, and another cell has to stand for them. It
    used to be the first row of the table, whichever cell that was."""
    monkeypatch.setattr(ab, "WATCHED", 64)                           # as in a table with many more cells than are looked at
    rng = np.random.default_rng([seed, 7])
    donors, cells, kinds, K = 12, 300, 4, 8
    names = np.array([f"D{d:02d}" for d in range(donors)])
    kind = np.concatenate([rng.choice(kinds, cells, p=rng.dirichlet(np.full(kinds, 9.0))) for _ in names])
    places = 8 * np.eye(kinds, K)[kind] + rng.normal(size=(len(kind), K)) + rng.normal(0, 1.5, (len(kind), 1))
    donor, table = np.repeat(names, cells), pd.DataFrame({"group": np.repeat(["case", "control"], donors // 2)}, index=names)
    shuffled, empty, test = rng.permutation(len(kind)), [], ab.Abundance.test

    def seen(self, leaf, *more, **options):
        empty.append(self.first[-1] - len(np.unique(leaf + self.first[:-1])))
        return test(self, leaf, *more, **options)
    monkeypatch.setattr(ab.Abundance, "test", seen)

    def fit(rows):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fulcrum.fit_arrays(places[rows].astype(np.float32), donor[rows], table, design="~ group", contrast="group[T.control]", align="none", device="cpu", test_intrinsic=False)
    here, there = fit(np.arange(len(kind))), fit(shuffled)
    assert empty[0] > 0                                              # there are such leaves
    for what in ("da_fdr", "da_score", "da_lfc", "da_neglog10_p", "da_sig"):
        np.testing.assert_array_equal(getattr(here, what)[shuffled], getattr(there, what))
