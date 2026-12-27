"""Several looks at one study: what is said about its cells is averaged, p-values by the evidence that they are."""
from fractions import Fraction

import numpy as np
import pytest
from scipy.special import ndtr

from fulcrum.looks import together


def test_average_over_the_looks():
    """A cell gets the mean over looks of what each says about the leaf in which it has the cell, a leaf of the last look the mean over its cells; one look is left as it is."""
    rng = np.random.default_rng(0)
    one, two, last = rng.integers(0, 3, 500), np.zeros(500, dtype=int), rng.integers(0, 4, 500)
    a, b, c = rng.random(3), rng.random(1), rng.random(5)                # nobody is in the fifth leaf of the last look
    cells, leaves = together([(one, {"size": a}), (two, {"size": b}), (last, {"size": c})], "size")
    np.testing.assert_allclose(cells, (a[one] + b[0] + c[last]) / 3)
    np.testing.assert_allclose(leaves[:4], [cells[last == k].mean() for k in range(4)])
    assert leaves[4] == c[4]
    cells, leaves = together([(last, {"p": c})], "p")
    assert leaves is c and np.array_equal(cells, c[last])


def test_p_values_of_looks_that_agree_stay_what_they_are():
    for p in (np.arange(1, 100) / 100, np.array([1 / 476, 1 / 35, 1.0])):    # to the last digit: what is asked is p <= alpha
        at = np.arange(len(p))
        cells, leaves = together([(at, {"p": p})] * 4, "p")
        np.testing.assert_allclose(cells, p, rtol=1e-11)
        assert np.all(cells <= p) and np.array_equal(leaves, cells)
    p = np.array([1 / 476, 0.01, 0.05, 0.3, 0.9, 1.0])
    mixed = together([(np.arange(6), {"p": p}), (np.arange(6), {"p": p[::-1]})], "p")[0]
    assert np.all(mixed >= np.minimum(p, p[::-1])) and np.all(mixed <= np.maximum(p, p[::-1])) and np.allclose(mixed, mixed[::-1])


@pytest.mark.parametrize("alike", [0.0, 0.3, 0.6, 0.9])
@pytest.mark.parametrize("looks", [2, 4, 8])
def test_p_values_for_rounded_gaussian_looks(alike, looks):
    rng = np.random.default_rng(1)
    z = np.sqrt(alike) * rng.normal(size=(1, 100_000)) + np.sqrt(1 - alike) * rng.normal(size=(looks, 100_000))
    p, at = np.ceil(ndtr(-z) * 476) / 476, np.arange(100_000)            # as from 475 reference sets
    mixed = together([(at, {"p": q}) for q in p], "p")[0]
    assert np.mean(mixed <= 0.05) < 0.052 and np.mean(mixed <= 0.01) < 0.0105
    if alike == 0.9:
        assert np.mean(mixed <= 0.05) > 0.046


def crossed(last):
    """Reverse only the first ranks of a uniform grid."""
    one = np.arange(1, 101)
    return one / 100, np.where(one <= last, last + 1 - one, one) / 100


def test_high_correlation_does_not_guarantee_calibration():
    # E is convex. On each reversed pair the inverse of mean E is at most the mean p.
    at = np.arange(100)
    for last, called in ((0, 5), (8, 8), (9, 9)):
        p, q = crossed(last)
        assert np.array_equal(np.sort(q), p)
        assert Fraction(last + 1, 200) <= Fraction(1, 20)
        looks = [(at, {"p": p}), (at, {"p": q})]
        assert np.sum(together(looks, "p")[0] <= 0.05) == called
    assert np.corrcoef(*crossed(8))[0, 1] == pytest.approx(0.998991899189919)


def test_mean_evidence_and_reciprocal_on_the_same_grid():
    from fulcrum.looks import under_any_dependence

    def analytic(x):
        # The last entry is 1 in both columns. Use the limiting value there.
        u = -np.log(x[:-1])
        return np.r_[(1 / x[:-1] - 1 - u) / u**2, 0.5]

    p, q = crossed(8)
    e, bound = under_any_dependence([(np.arange(100), {"p": x}) for x in (p, q)], "p")
    np.testing.assert_allclose(e, (analytic(p) + analytic(q)) / 2, rtol=1e-10)
    assert e.mean() <= 1 and np.array_equal(bound, np.minimum(1, 1 / e))
    assert all(np.mean(bound <= alpha) <= alpha for alpha in (0.01, 0.05, 0.1, 0.5))


def test_conditionally_independent_looks_can_also_inflate():
    """Each look draws independently from the same pair given the study."""
    from fulcrum.looks import under_any_dependence

    n, a = 1000, 50
    low, coin = np.meshgrid(np.arange(1, n + 1), np.arange(4), indexing="ij")          # 4 equally likely coins for two looks, in worlds i and 2a - i alike
    pair = np.where(low < 2 * a, 2 * a - low, low)
    p, q = (np.where(coin >> k & 1, low, pair).ravel() / n for k in (0, 1))
    at = np.arange(4 * n)
    for look in (p, q):
        assert np.array_equal(np.sort(look), np.repeat(np.arange(1, n + 1), 4) / n)    # each look is right by itself
    looks = [(at, {"p": p}), (at, {"p": q})]
    assert np.corrcoef(p, q)[0, 1] > 0.998
    assert np.mean(together(looks, "p")[0] <= 0.05) == pytest.approx(0.0745)           # -> 3/2 alpha as the grid gets finer
    assert np.mean(under_any_dependence(looks, "p")[1] <= 0.05) <= 0.05


def test_bound_uses_cell_membership_and_rejects_invalid_inputs():
    from fulcrum.looks import under_any_dependence

    at = np.array([1, 0, 1])
    e, _ = under_any_dependence([(at, {"p": np.array([1., 0.5])})], "p")
    np.testing.assert_allclose(e, np.array([(1 - np.log(2)) / np.log(2)**2, 0.5, e[0]]))
    e, bound = under_any_dependence([(at, {"p": [1., np.nextafter(0., 1.)]})], "p")
    assert np.all(np.isfinite(e)) and np.all(bound > 0)
    for bad in (0., np.nan, np.inf, 1.01):
        with pytest.raises(ValueError, match="p-values"):
            under_any_dependence([(at, {"p": np.array([1., bad])})], "p")
