"""A graphics card gives the numbers that processors give: the same recipe, not only nearly the same result."""
import warnings

import numpy as np
import pandas as pd
import pytest

import fulcrum
from fulcrum import align, api


def cards(torch):
    """The code for a card is run by torch on processors, too, so that it is tested where there is no card."""
    return [torch.device("cpu")] + [torch.device("cuda")] * torch.cuda.is_available()


def test_pairs_of_donors_stop_after_as_many_turns():
    """Pairs of donors are matched all at once, and some are done long before others. How many turns each gets is the same on a card, so the scalings are, too."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    pairs, M = 60, 40
    a = rng.normal(size=(pairs, M, 6))
    b = a + rng.normal(size=a.shape) * np.geomspace(0.01, 3, pairs)[:, None, None]
    D2 = np.square(a[:, :, None] - b[:, None]).sum(axis=3)
    share = lambda: np.log(rng.dirichlet(np.full(M, 0.5), pairs) + 1e-9)
    given = D2, rng.random(D2.shape) < 0.95, np.geomspace(0.2, 2, pairs), rng.uniform(0.5, 0.95, pairs), share(), share()
    assert D2.size >= 2 ** 16                                        # fewer never go to a card
    here = align.match(*given)
    for card in cards(torch):
        for x, y in zip(here, align.match(*given, torch_dev=card)):
            np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y))
            np.testing.assert_allclose(x[np.isfinite(x)], y[np.isfinite(y)], rtol=0, atol=1e-10)


@pytest.mark.parametrize("types", [False, True])
def test_a_study_of_donors_that_lie_apart(types, monkeypatch):
    """Populations are drawn out, and every donor's lie somewhere else, so the aligner has work to do, eight passes of it. What is called is the same, how sure and how much is so to a millionth: places are
    kept in single precision, and on some processors their last digit hangs on how many threads there are."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    donors, cells, kinds, K = 16, 900, 8, 10
    centre, along = (np.linalg.qr(rng.normal(size=(K, K)))[0][:kinds] for _ in range(2))
    case, size = np.arange(donors) >= donors // 2, np.exp(rng.normal(0, 0.4, (donors, kinds)))
    size[case, 0] *= 2.5
    kind = np.concatenate([rng.choice(kinds, cells, p=s / s.sum()) for s in size])
    donor = np.repeat(np.arange(donors), cells)
    places = 6 * centre[kind] + rng.normal(size=(donors, kinds, K))[donor, kind] + rng.uniform(-5, 5, len(kind))[:, None] * along[kind] + rng.normal(size=(len(kind), K))
    table = pd.DataFrame({"group": np.where(case, "case", "control")}, index=[f"D{d:02d}" for d in range(donors)])

    def fit():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fulcrum.fit_arrays(places.astype(np.float32), table.index.to_numpy()[donor], table, design="~ group", contrast="group[T.control]", align="auto", device="cpu", test_intrinsic=False,
                                      labels=kind if types else None)
    here = fit()
    for card in cards(torch):
        monkeypatch.setattr(api, "_resolve_torch_device", lambda device: card)
        there = fit()
        np.testing.assert_array_equal(here.da_sig, there.da_sig)
        for what in ("da_fdr", "da_score", "da_lfc", "da_neglog10_p"):
            np.testing.assert_allclose(getattr(here, what), getattr(there, what), rtol=0, atol=1e-6)
