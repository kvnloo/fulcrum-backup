"""Several looks at one study.

Molecules that have to be left out so that both sides of a contrast are sequenced to the same depth (fulcrum.depth) are left out at random, and what is found depends on which: a little by itself,
and a lot because populations react to every small change. So such a study is looked at several times, each time without other molecules, from the populations to the p-values. Reported is for
every cell what the looks find for the populations in which they have it, averaged; and as populations those of one look, each with the average over its cells.
"""

from __future__ import annotations

import numpy as np

from .expression import calibrated


def together(looks: list, what: str) -> tuple[np.ndarray, np.ndarray]:
    """What the looks found, for every cell and for every leaf of the last one. looks: (leaf of every cell, what was found about the leaves).

    For p-values, return the p-equivalent of the mean evidence. With valid marginal p-values the mean evidence
    has expectation at most one under the null. Inverting the calibrator preserves the input for identical looks
    in exact arithmetic, but need not give a valid p-value even at high positive correlation. See
    under_any_dependence for a conservative per-cell alternative and tests/test_looks.py for a finite example."""
    leaf, own = looks[-1][0], looks[-1][1][what]
    if len(looks) == 1:
        return own[leaf], own
    p = what.endswith("p")
    cells = sum((np.exp(calibrated(np.log(found[what]))) if p else found[what])[at] for at, found in looks) / len(looks)
    n = np.bincount(leaf, minlength=len(own))
    leaves = np.bincount(leaf, cells, len(own)) / np.maximum(n, 1)
    return (worth(cells), np.where(n > 0, worth(np.where(n > 0, leaves, 1.0)), own)) if p else (cells, np.where(n > 0, leaves, own))


def under_any_dependence(looks: list, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Return per-cell mean evidence and its reciprocal capped at one.

    For prespecified looks with valid p-values for the same cell under the same null, the latter is a
    conservative p-value by Markov's inequality. This does not adjust for testing many cells or selection.
    As in together, calibrated uses the lower limit 1/2 near p = 1. Round subnormal inputs up to
    the smallest normal float to keep the evidence finite. Both approximations reduce evidence.
    """
    if not looks or not what.endswith("p"):
        raise ValueError("expected at least one look and a p-value field")
    total = np.zeros(len(looks[0][0]))
    for at, found in looks:
        p = np.asarray(found[what], dtype=float)
        at = np.asarray(at)
        if (at.shape != total.shape or at.dtype.kind not in "iu" or p.ndim != 1
                or np.any(at < 0) or np.any(at >= len(p))):
            raise ValueError("expected one valid leaf index per cell in each look")
        if not np.all((0 < p) & (p <= 1)):
            raise ValueError("expected p-values in (0, 1]")
        total += np.exp(calibrated(np.log(np.maximum(p, np.finfo(float).tiny))))[at] / len(looks)
    return total, np.minimum(1.0, 1.0 / total)


def worth(evidence: np.ndarray) -> np.ndarray:
    """The p-value that is that much evidence."""
    evidence, at = np.unique(np.log(evidence), return_inverse=True)
    low, high = np.full(len(evidence), np.log(1e-300)), np.zeros(len(evidence))
    for _ in range(64):
        middle = (low + high) / 2
        more = calibrated(middle) >= evidence
        low, high = np.where(more, middle, low), np.where(more, high, middle)
    return np.exp(high - 1e-12 * (high < 0))[at]                     # looks that all give alpha do not give more, by rounding
