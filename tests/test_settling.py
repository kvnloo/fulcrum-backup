"""What donors have in common is told from what changed, and the other way round, in turns. Where the turns end must not be chance."""
import warnings

import numpy as np
import pandas as pd
import pytest

import fulcrum
from fulcrum import abundance as ab


def cohort(seed, donors, noise, kinds=6, cells=150, changed=3, fold=8.0, K=8):
    """Half of the populations are `fold` times as large in the second arm, so either half can be what the donors have in common, and the turns go round and round between the two."""
    rng = np.random.default_rng([seed, 5])
    centre = 8 * np.linalg.qr(rng.normal(size=(K, K)))[0][:kinds]
    case = np.arange(donors) >= donors // 2
    size = rng.normal(0, 0.5, kinds) + rng.normal(0, noise, (donors, kinds))
    size[np.ix_(case, np.arange(changed))] += np.log(fold)
    kind = np.concatenate([rng.choice(kinds, cells, p=s / s.sum()) for s in np.exp(size)])
    names = [f"D{d:02d}" for d in range(donors)]
    return (centre[kind] + rng.normal(size=(len(kind), K))).astype(np.float32), np.repeat(names, cells), pd.DataFrame({"group": np.where(case, "case", "control")}, index=names)


def fit(places, donor, table, reference="control"):
    other = "case" if reference == "control" else "control"
    table = table.assign(group=pd.Categorical(table["group"], categories=[reference, other]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fulcrum.fit_arrays(places, donor, table, design="~ group", contrast=f"group[T.{other}]", align="none", test_intrinsic=False, device="cpu")


@pytest.mark.parametrize("study", [dict(seed=56, donors=12, noise=0.3), dict(seed=89, donors=20, noise=0.7)])
def test_how_many_turns_are_made_is_of_no_account(study, monkeypatch):
    """With whole steps these studies swing for ever, and after 100 turns they are elsewhere than after 101. Now a step is shorter where whole ones swing, so they settle, and more turns change nothing."""
    data = cohort(**study)
    here = fit(*data)
    monkeypatch.setattr(ab, "MOST", ab.MOST + 1)
    there = fit(*data)
    np.testing.assert_array_equal(here.da_sig, there.da_sig)
    for what in ("da_fdr", "da_score", "da_lfc"):
        np.testing.assert_allclose(getattr(here, what), getattr(there, what), rtol=0, atol=1e-9)


def test_which_group_is_named_first_is_of_no_account():
    """Swapped groups change every sign and with it the rounding, which decides where turns that never settle are cut off, in the study or in a random one."""
    data = cohort(47, 8, 0.7)
    here, there = fit(*data), fit(*data, reference="case")
    np.testing.assert_array_equal(here.da_sig, there.da_sig)
    np.testing.assert_allclose(here.da_lfc, -there.da_lfc, rtol=0, atol=1e-9)
    for what in ("da_fdr", "da_score"):
        np.testing.assert_allclose(getattr(here, what), getattr(there, what), rtol=0, atol=1e-9)


def _shared_noise_cohort(seed, fold, donors=24, kinds=8, cells=200, noise=0.15, common=1.0, changed=2, K=10):
    """Every population is larger in some donors and smaller in others, all by one number of the donor, and the first two change with the group."""
    rng = np.random.default_rng([seed, 6])
    centre = 7 * np.linalg.qr(rng.normal(size=(K, K)))[0][:kinds]
    case = np.arange(donors) >= donors // 2
    size = rng.normal(0, 0.7, kinds) + rng.normal(0, noise, (donors, kinds)) + common * rng.normal(size=(donors, 1)) * rng.normal(size=kinds)
    size[np.ix_(case, np.arange(changed))] += np.log(fold)
    kind = np.concatenate([rng.choice(kinds, cells, p=s / s.sum()) for s in np.exp(size)])
    names = [f"D{d:02d}" for d in range(donors)]
    places = centre[kind] + rng.normal(size=(len(kind), K)) * rng.uniform(0.5, 2, (kinds, 1))[kind]
    return places.astype(np.float32), np.repeat(names, cells), pd.DataFrame({"group": np.where(case, "case", "control")}, index=names)


@pytest.mark.parametrize("seed, fold", [(41, 5.0), (22, 2.5)])
def test_noise_in_common_and_what_is_left_settle_together(seed, fold, monkeypatch):
    """If only one of the two takes shorter steps, these studies swing for ever. One turn more changes nothing."""
    def fit():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fulcrum.fit_arrays(places, donor, table, design="~ group", contrast="group[T.control]", align="none", test_intrinsic=False, device="cpu")

    places, donor, table = _shared_noise_cohort(seed, fold)
    here = fit()
    monkeypatch.setattr(ab, "MOST", ab.MOST + 1)
    there = fit()
    np.testing.assert_array_equal(here.da_sig, there.da_sig)
    for what in ("da_fdr", "da_score", "da_lfc"):
        np.testing.assert_allclose(getattr(here, what), getattr(there, what), rtol=0, atol=1e-9)
