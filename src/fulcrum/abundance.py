"""Did the abundance of a population change with the contrast? One test over many trees of populations.

Of every node of every tree the donors' counts are compared with what the nuisance design alone leads to expect: residuals on the scale of the logarithm, in units of what counting and
differences between donors leave to chance. From there on everything is linear in these residuals.
  1. The effect of the contrast on a node is read by least squares, donors weighted by what is known of them.
  2. Proportions sum to one. Zero is where most populations lie: the mode of a Cauchy likelihood in which every population has one vote, however many leaves it is divided into. Where zero is hangs on
     how cells are divided into populations, so every tree has one of its own, and one is as likely as the other.
  3. The variance of an effect is read from those donors on whom it rests, so that one side may scatter more than the other, and moderated towards what a common variance between donors would give
     (Smyth 2004). If one side does scatter more, a sum of populations leans to one side although nothing changed: that counts as noise, too. A likelihood ratio (Student) tells for every node how
     much better a change explains it. How large changes are the study tells: sizes from one e-fold down, averaged by the evidence for them in the whole hierarchy.
  4. Populations of a donor do not vary each for itself: whole lineages are larger in some donors and smaller in others, and by chance more so on one side of the contrast. What effects have in common
     in this way is taken out of them, as in synthetic controls: donors are weighed such that what they differ in anyway cancels out in the populations that did not change (a ridge regression of the
     effects on what the design leaves of the donors; how much their resemblance is to be believed the study tells). Every population is judged by what the others tell. What is left varies less, and
     zero is looked for once more.
  5. For every leaf the probability that nothing changed is averaged over all ways to cut its tree into populations; how many there are nobody knows beforehand (the logarithm of their number is
     uniform). Both sides of a merger rest on the same donors, so their evidence counts for less than its product: by the ratio of variances over draws from the noise of the study.
  6. The statistic of a cell is the mean over the trees of the log odds that its population did not change. It is compared with the lowest value anywhere, in studies in which nothing changed:
     what the whole design leaves of the donors, with random signs and sizes (wild bootstrap; Webb's six points), and populations whose variances differ as much as they do in the study. So calls are
     family-wise, and none is made against the odds.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import digamma, gammaln, logsumexp, polygamma

from .glmm import laplace_score_newton, smyth_eb_shrink
from .hierarchy import lone_share, pooled_counts, stopping_prior
from .quantize import worker_pool

SIZES = tuple(4.0 ** -k for k in range(4))                           # variances of the log fold-changes that are looked for: one e-fold, a half, a quarter, an eighth
LARGEST = 20.0                   # no log fold-change is larger: nobody has so many cells
PILOT = 256                      # draws from which it is read how far siblings share their noise: accuracy only
WATCHED = 2 ** 14                # cells, beside one of every leaf, among which the lowest value of a draw is looked for: run time only
AT_ONCE, KEPT, PART = 64, 2 ** 23, 2 ** 11    # draws in one array, numbers that are kept in memory not to be made anew, nodes at once: run time only
TELL = 8                         # trees, of all sizes, whose leaves tell what donors have in common: accuracy and run time only
SMALL = 0.1                      # of an effect at most this share is not taken out, for directions that are left out: run time and accuracy only
STILL, MOST = 0.05, 100          # what donors have in common stands still if it moves by less than this part of an error; and it is sought no longer than so many rounds: accuracy only
_WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


def weighted_median(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Of every row of a, with weights w."""
    order = np.argsort(a, axis=1, kind="stable")
    c = np.cumsum(w[order], axis=1)
    return np.take_along_axis(a, np.take_along_axis(order, np.minimum((c < 0.5 * c[:, -1:]).sum(axis=1), a.shape[1] - 1)[:, None], axis=1), axis=1)[:, 0]


def donor_offsets(C: np.ndarray, n: np.ndarray, mass: np.ndarray, w: np.ndarray, strata: np.ndarray | None = None) -> np.ndarray:
    """How much larger the bulk populations of every donor are than usual (within its stratum), in logarithms: the mode of a Cauchy quasi-likelihood of its counts C (donors x leaves) about the
    usual shares of its cells n. w: votes of the leaves. How far leaves scatter, beyond counting, is read from the medians of each donor."""
    D, strata = len(C), np.zeros(len(C), dtype=np.int64) if strata is None else np.unique(strata, return_inverse=True)[1]
    share, out = C / np.maximum(n, 1), np.zeros(D)
    for s in range(strata.max() + 1):
        at = np.flatnonzero(strata == s)
        usual = share[at].mean(axis=0) if len(at) > 1 else mass
        some = (usual > 1e-12) & (w > 0)
        if not some.any():
            continue
        c, m, v = C[np.ix_(at, some)], np.log(usual[some]) + np.log(np.maximum(n[np.ix_(at, some)], 1.0)), w[some] / w[some].sum()
        with np.errstate(divide="ignore"):
            first = np.where(c > 0.5, np.log(np.maximum(c, 1e-300)) - m, np.nan)
        mode, live = np.zeros(len(at)), np.arange(len(at))
        for i in range(len(at)):
            ok = np.isfinite(first[i])
            if ok.any():
                mode[i] = weighted_median(first[i, ok][None], v[ok])[0]
        for _ in range(30):
            x, mu = c[live], np.maximum(np.exp(m[live] + np.clip(mode[live], -6, 6)[:, None]), 1e-8)
            r = x - mu
            chance = np.maximum(weighted_median(r * r / mu, v) / 0.4549364, 1.0)[:, None]             # median of a chi-square with one degree of freedom
            real = np.square(weighted_median(np.abs(np.log((x + 0.5) / (mu + 0.5))), v) * 1.4826)[:, None]
            k = 1 / np.maximum(real, 1e-8)
            with np.errstate(divide="ignore", invalid="ignore"):
                far = 2 * np.maximum(np.where(x > 0, x * np.log(np.maximum(x, 1e-30) / mu), 0.0) - (x + k) * np.log((x + k) / (mu + k)), 0.0) / chance
            q = v / (1 + far) * mu / (chance * mu + real * mu * mu)
            move = np.clip((q * r).sum(axis=1) / np.maximum((q * mu).sum(axis=1), 1e-12), -1, 1)
            mode[live] = np.clip(mode[live] + move, -6, 6)
            live = live[np.abs(move) >= 1e-7]
            if len(live) == 0:
                break
        out[at] = mode - np.median(mode)
    return out


def null_fit(C: np.ndarray, kappa: np.ndarray, offset: np.ndarray, X0: np.ndarray, part: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quasi-Poisson-lognormal fits of all nodes with the nuisance design alone. C, kappa: donors x nodes, counts and their variance over their mean; offset: nodes x donors; part: the usual share of a
    node among the cells. For every node: weights of the donors, residuals in units of their standard deviation, the share of the variance that is counting, and the variance between donors."""
    D, V, P = C.shape[0], C.shape[1], X0.shape[1]
    C, kappa, XX = C.T, np.clip(kappa.T, 1e-4, 1.0), (X0[:, :, None] * X0[:, None, :]).reshape(D, P * P)
    # cells that a population has, others do not have: against them, what is counted varies by (kappa - part) / (mu (1 - part)^2), for hard counts 1 / (mu (1 - part))
    chance = np.maximum(kappa - part[:, None], 1e-4) / np.maximum(1 - part, 1e-3)[:, None] ** 2
    ridge = lambda W: (W @ XX).reshape(len(W), P, P) + 1e-9 * np.eye(P) * np.maximum((W @ np.square(X0)).mean(axis=1), 1e-30)[:, None, None]
    solve = lambda W, y: np.linalg.solve(ridge(W), ((W * y) @ X0)[:, :, None])[:, :, 0]
    b, s2, live = solve(np.maximum(C + 0.5, 1.0), np.log(C + 0.5) - offset), np.full(V, 0.05), np.arange(V)
    eta = offset + b @ X0.T
    for _ in range(500):
        c, k = C[live], chance[live]
        mu = np.maximum(np.exp(eta[live]), 1e-8)
        W = 1 / (s2[live][:, None] + k / mu)
        b[live] = 0.7 * solve(W, eta[live] - offset[live] + np.clip((c - mu) / mu, -10, 10)) + 0.3 * b[live]
        new = np.clip(offset[live] + b[live] @ X0.T, -12, 18)
        mu = np.maximum(np.exp(new), 1e-8)
        h = np.clip(W * np.einsum("dp,vpq,dq->vd", X0, np.linalg.inv(ridge(W)), X0, optimize=True), 0, 0.9)
        rel, W2 = (c - mu) / mu, W * W
        t = np.clip((W2 * (rel * rel / np.maximum(1 - h, 0.1) - k / mu)).sum(axis=1) / W2.sum(axis=1), 0, 4)
        moved = np.maximum(np.abs(new - eta[live]).max(axis=1), np.abs(t - s2[live]))
        eta[live], s2[live] = new, 0.5 * (t + s2[live])
        live = live[moved > 1e-6]
        if len(live) == 0:
            break
    s2 = smyth_eb_shrink(np.maximum(s2, 1e-4), np.full(V, max(float(D - P), 1.0)))[0]
    mu = np.maximum(np.exp(eta), 1e-8)
    noise = chance / mu
    W = 1 / (s2[:, None] + noise)
    return W, unshrunk(C, mu, kappa, np.broadcast_to(s2[:, None], mu.shape)) * np.sqrt(W), np.clip((W * W * noise).sum(axis=1) / W.sum(axis=1), 1e-3, 1.0), s2


def side_scatter(z: np.ndarray, W: np.ndarray, s2: np.ndarray, X0: np.ndarray, x: np.ndarray, w: np.ndarray, populations: float) -> np.ndarray:
    """The variance between donors over the usual one, for every donor, as far as it goes along with the contrast x: all populations tell it together. z, W: residuals and weights (leaves x donors) if
    all scattered alike; s2: variance between donors; w: weights of the leaves, which are as good as so many independent populations. The donors are the units: how much one scatters is known no
    better than its few populations tell, and beyond that donors of one side differ, too. No more is made of it than there is beyond chance (James and Stein)."""
    X, root, one = np.column_stack([X0, x]), np.sqrt(W), np.ones(len(x))
    _, s, B = np.linalg.svd(root[:, None] * X.T, full_matrices=False)
    B = B * (s > 1e-9 * s[:, :1])[:, :, None]
    left, free = z - (z[:, None] @ B.transpose(0, 2, 1) @ B)[:, 0], w @ (1 - np.square(B).sum(axis=1)) / w.sum()
    some, away = free > 1e-3, x - x.mean(axis=0)                     # donors of whom the design leaves something
    Q = np.column_stack([one, away])[some]
    if len(Q) <= Q.shape[1] or np.linalg.matrix_rank(Q) < Q.shape[1]:
        return one
    half = 0.5 * populations * free[some]                            # degrees of freedom, halved
    # A population of which one donor has many times what the others have says something about this donor in this population, not about how much donors scatter. How a population varies is itself
    # known from few donors, so what is left of them over it is Student's, and of a large deviation no more is made than of its degrees of freedom (scale by maximum likelihood)
    r2, nu = np.square(left[:, some]) / free[some], max(free.sum() - 1, 1.0)
    scale = np.maximum(w @ np.minimum(r2, nu) / w.sum(), 1e-6)
    for _ in range(100):
        before, scale = scale, np.maximum(w @ ((nu + 1) * r2 / (nu + r2 / scale)) / w.sum(), 1e-6)
        if np.abs(np.log(scale / before)).max() < 1e-6:
            break
    size, known, more = np.log(scale) - digamma(half) + np.log(half), polygamma(1, half), 0.0
    for _ in range(100):                                             # by how much donors of one side differ (Paule and Mandel)
        cov = np.linalg.inv((Q.T / (known + more)) @ Q)
        slope = cov @ Q.T @ (size / (known + more))
        off = np.square(size - Q @ slope) / (known + more)
        more = max(more + (off.sum() - (len(Q) - Q.shape[1])) / max(float((off / (known + more)).sum()), 1e-30), 0.0)
    # What is counting is the same on every side, so all of a difference is one of the donors, and the smaller their part of the variance is, the less is known about it. Beforehand the scatter of the
    # donors of two sides differs by about an e-fold, its square by two
    slope, cov, part = slope[1:], cov[1:, 1:], max(float((w @ (W * s2[:, None]) / w.sum()).mean()), 1e-6)
    error = np.trace(cov) / len(slope) / part ** 2
    differ = min(max(float(slope @ np.linalg.solve(cov, slope)) / len(slope) - 1, 0.0) * error, 4.0)
    size = np.exp(np.clip(differ / (differ + error) * (away @ slope) / part, -5, 5))                # of the donors' part of the variance: the whole goes along with it as far as it is a part
    return size / size.mean()


def within(merges: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Sums of the values x of the leaves over all nodes of a tree but its root."""
    out = np.concatenate([x, np.zeros(len(x) - 1)])
    for k, (i, j) in enumerate(merges, start=len(x)):
        out[k] = out[i] + out[j]
    return out[:-1]


def unshrunk(C: np.ndarray, mu: np.ndarray, kappa: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Logarithm of the share of a donor over the usual one, as counts tell it: the posterior mean if it is normal with variance own beforehand (the mode, and by how much the skewness of the posterior
    moves the mean), not shrunk any more. So it is 0 in the mean, however small the counts."""
    u = laplace_score_newton(C, mu, kappa, own) * own
    m = mu * np.exp(u) / kappa
    return (u - 0.5 * m / np.square(1 / own + m)) * (1 + kappa / mu / own)


def modes(b: np.ndarray, scale2: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Where the leaves gather, for every draw: a weighted Cauchy mode, where the sum of w log(scale2 + squared distance) is least, downhill from the weighted median. b: (contrasts, leaves, draws),
    scale2: (leaves, draws)."""
    low, high = np.maximum(b.min(axis=1), -LARGEST), np.minimum(b.max(axis=1), LARGEST)
    for _ in range(12):
        middle = 0.5 * (low + high)
        up = np.stack([w @ (x < m) for x, m in zip(b, middle)]) < 0.5 * w.sum()
        low, high = np.where(up, middle, low), np.where(up, high, middle)
    c = 0.5 * (low + high)
    live, y, s = np.arange(b.shape[2]), b, scale2
    while len(live):
        x = y - c[:, live][:, None]
        q = w[:, None] / (s + np.square(x).sum(axis=0))
        move = (q * x).sum(axis=1) / q.sum(axis=0)
        c[:, live] += move
        going = np.abs(move).max(axis=0) > 1e-4                      # of a logarithm
        if not going.all():
            live, y, s = live[going], y[:, :, going], s[:, going]
    return c


def moderated(ratio: np.ndarray, df: float, trend: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Variance ratios (nodes x draws) with df degrees of freedom, moderated towards their law in every draw, and the degrees of freedom they have then (Smyth 2004). What a variance is expected to
    be may change along the columns of trend (orthonormal, nodes x columns)."""
    f = ratio.dtype.type
    e = np.log(ratio)
    half = 0.5 * df
    mean = trend.astype(f) @ (trend.T.astype(f) @ e)
    v = np.square(e - mean).sum(axis=0, dtype=np.float64) / max(len(e) - trend.shape[1], 1) - float(polygamma(1, half))
    d0, ok = np.full(len(v), 1e4), v > 1e-6
    if ok.any():
        y = np.maximum(1 / v[ok], 1e-2)
        for _ in range(30):                                          # trigamma(d0 / 2) = v
            off = polygamma(1, y) - v[ok]
            if np.abs(off).max() < 1e-7:
                break
            new = y - off / polygamma(2, y)
            y = np.where(new <= 1e-4, 0.5 * y, new)
        d0[ok] = np.minimum(2 * y, 1e4)
    s0 = np.exp(mean + (digamma(0.5 * d0) - np.log(0.5 * d0) - digamma(half) + math.log(half)).astype(f))
    return (d0.astype(f) * s0 + f(df) * ratio) / (d0 + df).astype(f), (d0 + df).astype(f)


def pairs(X: np.ndarray) -> np.ndarray | None:
    """The products of all pairs of rows of X, pairs x columns; none if they are too many to be kept."""
    i, j = np.triu_indices(len(X))
    return X[i] * X[j] if len(i) * X.shape[1] < KEPT else None


def moments(w: np.ndarray, X: np.ndarray, P: np.ndarray | None) -> np.ndarray:
    """Sums of w x x' over the columns x of X, for every row of w. With the pairs P of X it is one product of matrices, and the fastest way if they are few."""
    out = np.empty((len(w), len(X), len(X)), dtype=w.dtype)
    if P is None:
        for some, weight in zip(out, np.sqrt(w)):
            Y = X * weight
            some[:] = Y @ Y.T
    else:
        i, j = np.triu_indices(len(X))
        out[:, i, j] = out[:, j, i] = w @ P.T
    return out


def forms(A: np.ndarray, X: np.ndarray) -> np.ndarray:
    """x' A x for the columns x of X, for every one of the matrices A (matrices x columns)."""
    return np.stack([np.einsum("ij,ij->j", some @ X, X) for some in A])


def worth(R: np.ndarray, df: float) -> float:
    """What donors have in common: R holds their deviations (populations x donors, in units of their standard deviation, df degrees of freedom), covariance between populations unknown. Beforehand it has an
    inverse Wishart law around none at all, worth so many donors: the number that makes R likeliest."""
    M, k = len(R), 2.0 ** np.arange(-1, 10)
    lam = np.maximum(np.linalg.eigvalsh(R.T @ R if R.shape[1] < M else R @ R.T), 0)
    n, j = k + M + 1, np.arange(M)[:, None]
    fit = (gammaln((n + df - j) / 2) - gammaln((n - j) / 2)).sum(axis=0) - 0.5 * df * M * np.log(k) - 0.5 * (n + df) * np.log1p(lam[:, None] / k).sum(axis=0)
    return float(k[fit.argmax()])


def directions(B: np.ndarray) -> np.ndarray:
    """The rotation of the orthonormal columns B to a basis that hangs on their space alone, not on how the contrast was written down."""
    P, out = B @ B.T, np.empty_like(B)
    for k in range(B.shape[1]):
        own = np.diag(P)
        i = int(np.argmax(own >= own.max() * (1 - 1e-9)))
        out[:, k] = P[:, i] / math.sqrt(own[i])
        P = P - np.outer(out[:, k], out[:, k])
    return B.T @ out


def log_odds(u: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(u, np.finfo(u.dtype).tiny)) - np.log(np.maximum(1 - u, np.finfo(u.dtype).eps))


class Abundance:
    """trees: see trees.Tree, each with more than one leaf; n: cells of the samples (trees x samples). X0, Xt: nuisance design and contrast, samples x columns. strata: samples of one stratum are
    compared with each other to find the size of a donor. blocks: samples that belong together. If the contrast is between blocks, the samples of a block are one donor. If it is within them, what
    a block has in common is nuisance, and what else its samples share is left to chance together."""

    def __init__(self, trees: list, leaf: np.ndarray, order: np.ndarray, n: np.ndarray, X0: np.ndarray, Xt: np.ndarray, strata: np.ndarray | None = None, blocks: np.ndarray | None = None, look_of: np.ndarray | None = None):
        counts_of, squares_of = [t.counts for t in trees], [t.squares for t in trees]
        self.unit = np.arange(n.shape[1])
        if blocks is not None:
            names, unit = np.unique(blocks, return_inverse=True)
            member = (np.arange(len(names))[:, None] == unit).astype(np.float64)                     # blocks x samples
            if all(np.ptp(Xt[m > 0], axis=0).max() == 0 for m in member):
                counts_of, squares_of, n, self.unit = [member @ c for c in counts_of], [member @ c for c in squares_of], n @ member.T, np.arange(len(names))
                strata = strata[member.argmax(axis=1)] if strata is not None and all(np.ptp(strata[m > 0]) == 0 for m in member) else None
                member /= member.sum(axis=1, keepdims=True)
                X0, Xt = member @ X0, member @ Xt
            else:
                X0, self.unit = np.column_stack([X0, member.T]), unit
        self.trees, self.D = trees, n.shape[1]
        M = self.M = np.array([len(t) for t in trees])
        self.T, self.V, self.start = len(trees), int((2 * M - 2).sum()), np.concatenate([[0], np.cumsum(2 * M - 2)])
        self._gpu_lock = threading.Lock()
        self.look_of = np.zeros(self.T, dtype=np.int64) if look_of is None else np.asarray(look_of, dtype=np.int64)
        self.first = np.concatenate([[0], np.cumsum(M)])             # leaf of all trees at which a tree begins
        self.leaves = np.concatenate([np.arange(m) + s for m, s in zip(M, self.start)])
        at, one = leaf + self.first[:-1], np.full(self.first[-1], order[0], dtype=np.int64)          # a cell of every leaf; for a leaf that has none a cell that hangs on the cells alone
        for t in range(self.T):
            one[at[order[::-1], t]] = order[::-1]
        self.watched = at[np.union1d(order[::max(len(order) // WATCHED, 1)], one)]                   # some cells x trees: leaf among all
        self.tree = np.repeat(np.arange(self.T), M)
        self.w = np.concatenate([t.reference for t in trees]) / self.T
        counts, kappa, stop, parent = [], [], [], []
        for t, s, c, c2 in zip(trees, self.start, counts_of, squares_of):
            c, k = pooled_counts(c, np.where(c > 1e-12, np.clip(c2 / np.maximum(c, 1e-12), 1e-4, 1.0), 1.0), t.overlap, t.merges)
            up, st = stopping_prior(t.merges)
            counts.append(c)
            kappa.append(k)
            stop.append(st)
            parent.append(np.where(up == 2 * len(t) - 2, -1, up + s))
        self.stop = np.concatenate(stop)
        usual = np.log(np.maximum(np.concatenate([(c / np.maximum(m, 1)[:, None]).mean(axis=0) for c, m in zip(counts, n)]), 1e-12))
        self.trend = np.linalg.qr(np.column_stack([np.ones(self.V), usual - usual.mean()][:1 + (np.ptp(usual) > 1e-6 and self.V > 4)]))[0]          # large populations vary less from donor to donor
        self._levels(np.concatenate(parent))
        X0 = X0 / np.maximum(np.abs(X0).max(axis=0), 1e-300)
        size = donor_offsets(np.concatenate(counts_of, axis=1), n[self.tree].T, np.concatenate([t.mass for t in trees]), self.w, strata)
        counts, kappa, usual, offset = np.concatenate(counts, axis=1), np.concatenate(kappa, axis=1), np.exp(usual), size + np.log(np.maximum(n, 1.0))[np.repeat(np.arange(self.T), 2 * M - 2)]
        W, z, self.floor, s2 = null_fit(counts, kappa, offset, X0, usual)
        # the contrast, such that what the nuisance design leaves of it is in units of twice its standard deviation: 1 between two groups of the same size
        U, s, _ = np.linalg.svd(X0, full_matrices=False)
        U = U[:, s > 1e-10 * max(s[0], 1e-300)] if len(s) else U[:, :0]
        if self.unit.max() + 1 == self.D:
            # samples of which the nuisance design leaves one number and its negative, as of the two of a pair, belong together, too: with two signs it would vanish or double by chance
            left = np.eye(self.D) - U @ U.T
            size = np.sqrt(np.maximum(np.diag(left), 0))
            some = size > 1e-6                                       # of the sample of a donor that gave only one nothing is left: it goes with nobody
            twins = np.outer(some, some) & (np.abs(left) >= (1 - 1e-6) * np.outer(size, size))
            self.unit = np.unique((twins | np.eye(self.D, dtype=bool)).argmax(axis=1), return_inverse=True)[1]
        B, s, turn = np.linalg.svd(Xt - U @ (U.T @ Xt), full_matrices=False)
        some = s > 1e-9 * max(float(np.abs(Xt).max()), 1e-300) * math.sqrt(self.D)
        self.q = int(some.sum())
        if self.q:
            scale = math.sqrt(self.D) / 2
            self.x = Xt @ (turn[some].T / s[some]) @ directions(B[:, some]) * scale
            if Xt.shape[1] == 1:
                self.x, self.per_unit = Xt / float(s[0]) * scale, scale / float(s[0])                # effect per unit of the covariate
            populations = float(np.mean([np.exp(-t.heat[2] * t.heat[0]).sum() for t in trees]))
            side = side_scatter(z[self.leaves], W[self.leaves], s2[self.leaves], X0, self.x, self.w, populations)
            self._prepare(W, z, s2, X0, U, side)
            # The logarithm of a sum of shares is larger in the mean than the mean of their logarithms, by half of the variance that is lost when they are added up: more on a side that scatters more.
            # By so much a node may lean though nothing changed: to the study, that is one more part of the variance
            parts = np.concatenate([within(t.merges, (m := usual[l]) * s2[l]) / within(t.merges, m) for t, l in zip(trees, np.split(self.leaves, self.first[1:-1]))])
            by = self.turn @ (self.c @ (np.sqrt(W) * 0.5 * np.maximum(parts - s2, 0)[:, None] * side)[:, :, None])
            self.lean = (by.transpose(0, 2, 1) @ self.info @ by)[:, 0]
            self.study = self.effects()

    # ------------------------------------------------------------------------------------------------------------ what is fixed
    def _levels(self, parent: np.ndarray) -> None:
        """Nodes of all trees by height and by depth. Rows are nodes, then one root per tree."""
        V, T, height, node, a, b = self.V, self.T, np.zeros(self.V + self.T, dtype=np.int64), [], [], []
        for t, (tree, s) in enumerate(zip(self.trees, self.start)):
            for k, (i, j) in enumerate(tree.merges.tolist(), start=len(tree)):
                me = s + k if k < 2 * len(tree) - 2 else V + t
                height[me] = 1 + max(height[s + i], height[s + j])
                node.append(me)
                a.append(s + i)
                b.append(s + j)
        node, a, b = np.array(node), np.array(a), np.array(b)
        self.up = [(node[k], a[k], b[k]) for k in (np.flatnonzero(height[node] == l) for l in range(1, height.max() + 1))]
        self.parent = np.where(parent < 0, V + np.repeat(np.arange(T), 2 * self.M - 2), parent)
        depth = np.zeros(V + T, dtype=np.int64)
        for node, a, b in reversed(self.up):
            depth[a] = depth[b] = depth[node] + 1
        self.down = [np.flatnonzero(depth[:V] == l) for l in range(1, depth.max() + 1)]
        self.lone = np.concatenate([np.repeat(lone_share(len(t)), 2 * len(t) - 2) for t in self.trees])[:, None]

    def _tellers_for(self, t_idx: np.ndarray) -> dict:
        """Build teller/overlap/ancestor structures restricted to tree subset `t_idx` (all trees when L==1; one equal-depth look's trees when L>1, preserving exact arm exchangeability)."""
        among = t_idx[np.unique(np.linspace(0, len(t_idx) - 1, min(TELL, len(t_idx))).round().astype(int))]
        tell = np.concatenate([np.arange(self.start[t], self.start[t + 1]) for t in among])
        those = np.concatenate([np.arange(self.first[t], self.first[t + 1]) for t in among])
        all_nodes = np.concatenate([np.arange(self.start[t], self.start[t + 1]) for t in t_idx])
        all_leaves = np.concatenate([np.arange(self.first[t], self.first[t + 1]) for t in t_idx])
        L_all, L_g = self.first[-1], len(all_leaves)
        leaf_to_g = np.full(L_all, -1, dtype=np.int64)
        leaf_to_g[all_leaves] = np.arange(L_g, dtype=np.int64)
        those_g = leaf_to_g[those]
        place = np.full(self.V + self.T, len(tell), dtype=np.int64)
        place[tell] = np.arange(len(tell), dtype=np.int64)
        tips = place[self.leaves[those]]
        ways = [(place[v], place[self.parent[v]]) for v in (v[place[v] < len(tell)] for v in self.down)]
        w_sub = leaf_to_g[self.watched[:, t_idx]]
        cells = csr_matrix((np.ones(w_sub.size), w_sub.ravel(), np.arange(0, w_sub.size + 1, len(t_idx))), shape=(len(w_sub), L_g))
        shares = (cells.T @ cells[:, those_g]).tocsr()
        shares.data /= np.maximum(np.bincount(w_sub.ravel(), minlength=L_g)[those_g][shares.indices], 1.0)
        node_to_g = np.full(self.V, -1, dtype=np.int64)
        node_to_g[all_nodes] = np.arange(len(all_nodes), dtype=np.int64)
        node_l, leaf_l = [self.leaves[all_leaves]], [np.arange(L_g, dtype=np.int64)]
        while len(node_l[-1]):
            up = self.parent[node_l[-1]]
            ok = up < self.V
            node_l.append(up[ok])
            leaf_l.append(leaf_l[-1][ok])
        node_c, leaf_c = np.concatenate(node_l), np.concatenate(leaf_l)
        under_full = csr_matrix((np.ones(len(node_c)), (node_to_g[node_c], leaf_c)), shape=(len(all_nodes), L_g))
        under = [(all_nodes[i:i + PART], under_full[i:i + PART]) for i in range(0, len(all_nodes), PART)]
        return {"t_idx": t_idx, "among": among, "tell": tell, "tips": tips, "ways": ways,
                "shares": shares, "under": under, "at": self.leaves[those], "all_nodes": all_nodes}

    def _prepare(self, W: np.ndarray, z: np.ndarray, s2: np.ndarray, X0: np.ndarray, base: np.ndarray, side: np.ndarray) -> None:
        D, q, root = self.D, self.q, np.sqrt(W)
        self.free = max(D - base.shape[1], 1)                        # what the nuisance design leaves
        self.df = float(max(self.free - q, 1))
        U, s, V = np.linalg.svd(root[:, None] * X0.T, full_matrices=False)
        self.N = V * (s > 1e-10 * s[:, :1])[:, :, None]              # columns x donors, of every node
        off = lambda a: a - (a @ self.N.transpose(0, 2, 1)) @ self.N
        self.z, self.c = off(z[:, None])[:, 0], (c := off(root[:, None] * self.x.T))
        self.info = c @ c.transpose(0, 2, 1)
        self.known, self.turn = np.maximum(np.trace(self.info, axis1=1, axis2=2) / q, 1e-12), np.linalg.inv(self.info + 1e-12 * np.eye(q))
        self.one = 1 / (1 + self.known / np.maximum(W.mean(axis=1), 1e-300))                         # an error squared over itself and the scatter of one donor squared: the prior of unit information
        # how far a donor has a hold on what is fitted, and how much of the contrast rests on it. What is fitted away from a donor is made up for by (1 + h) times what is left, squared, and by
        # h^2 times what is left of others: (1 + h) (1 - h) + h^2 = 1
        share = (c * (self.turn @ c)).sum(axis=1)
        self.hold = np.clip(np.square(self.N).sum(axis=1) + share, 0, 1)
        self.weigh = lambda share, h: share * (1.0 + h) + share * (share * h * h).sum(axis=-1, keepdims=True) / np.maximum((share * (1.0 - h)).sum(axis=-1, keepdims=True), 1e-12)
        self.part = self.weigh(share / q, self.hold)
        # what the variance is expected to be if donors vary as much in every population; and how many degrees of freedom it has, donors alike (Satterthwaite)
        self.level = np.maximum((share * (1 + W * (np.median(s2[self.leaves]) - s2)[:, None])).sum(axis=1) / q, 1e-6)
        B = np.linalg.svd(self.x - base @ (base.T @ self.x), full_matrices=False)[0][:, :q]
        P, part = np.eye(D) - base @ base.T - B @ B.T, np.square(B).sum(axis=1) / q
        part = self.weigh(part, 1 - np.diag(P))
        self.nu = 1 / float(part @ np.square(P) @ part)
        # what is left of the donors
        left = self.z - ((self.turn @ (c @ self.z[:, :, None])).transpose(0, 2, 1) @ c)[:, 0]
        size = np.sqrt(np.maximum(1 + W * s2[:, None] * (side - 1), 1e-6))                          # another donor may be from a side that scatters less: what it has left is measured by its own side
        own, lent, others = np.sqrt(1 + self.hold) * left, self.hold * size, np.where(self.hold < 1 - 1e-9, left / np.sqrt(np.maximum(1 - self.hold, 1e-9)), 0.0) / size
        free = np.square(1 - self.hold).min(axis=0)
        self.lends = free / free.sum() if free.sum() > 1e-9 else np.full(D, 1 / D)                   # donors on whom little rests stand for the others
        # A study in which nothing changed has own x sign + (what another donor has left) x hold x sign' in place of the donors. What is read from it are sums over donors, so all studies and nodes
        # are products of matrices: with N and the contrast, with the same times part, and of squares with part.
        read = np.concatenate([self.N, c, self.N * self.part[:, None], c * self.part[:, None]], axis=1)
        fixed = lambda a: a.reshape(-1, D).astype(np.float64)
        self.of_own, self.of_lent, self.others = fixed(read * own[:, None]), fixed(read * lent[:, None]), others.astype(np.float64)
        self.squares = [fixed(self.part * x) for x in (own * own, 2 * own * lent, lent * lent)]
        both = read[:, :read.shape[1] // 2]
        self.fitted = ((both * self.part[:, None]) @ both.transpose(0, 2, 1)).astype(np.float64)
        # What donors have in common is read from the same, in units of its standard deviation, donors from sides that scatter unequally on one scale, at right angles to nuisance and contrasts; see apart
        on = np.square(c).sum(axis=1)
        scale = np.sqrt((on * np.square(size)).sum(axis=1, keepdims=True) / on.sum(axis=1, keepdims=True))
        self.spread = self._moderated(self._read(None)[1])[0][:, 0]
        left = (left * scale / size / np.sqrt(self.spread)[:, None]) @ P
        self.left = np.ascontiguousarray(left.T)
        # Partition trees by look_of (1 group when L==1 -> identical to v077; L independent exchangeable groups when L>1 -> zero cross-look shallow-arm repetition leak!)
        uniq_looks = np.unique(self.look_of)
        self._groups = [self._tellers_for(np.flatnonzero(self.look_of == lk)) for lk in uniq_looks]
        all_among = np.concatenate([g["among"] for g in self._groups])
        self.common = math.exp(np.mean([math.log(worth(left[self.leaves[self.first[t]:self.first[t + 1]]], self.df)) for t in all_among]))
        for g in self._groups:
            at_g = g["at"]
            Q_g, s_g, _ = np.linalg.svd(left[at_g].T / math.sqrt(len(g["among"])), full_matrices=False)
            Q_g = Q_g[:, s_g * s_g > SMALL * self.common]
            an = g["all_nodes"]
            told_g = np.vstack([(left[an] @ Q_g).T, np.sqrt(self.known[an] / self.spread[an])])
            node_to_g = np.full(self.V, -1, dtype=np.int64)
            node_to_g[an] = np.arange(len(an), dtype=np.int64)
            g["node_to_g"] = node_to_g
            g["tell_loc"] = node_to_g[g["tell"]]
            g["left"] = np.ascontiguousarray(left[an].T)
            g["told"] = told_g
            g["basis"] = np.column_stack([Q_g, np.zeros(D)])
            g["untold"] = np.maximum(np.square(left[an]).sum(axis=1) - np.square(told_g[:-1]).sum(axis=0), 0.0)
            g["ridge"] = np.diag(np.concatenate([np.full(Q_g.shape[1], self.common), np.array([0.0])]))
            g["pairs"] = pairs(told_g[:, node_to_g[at_g]])
            g["under_loc"] = [(some, node_to_g[some], u) for some, u in g["under"]]
            g["share"] = None
        # Expose group-0 attributes for single-group backwards compatibility (e.g. unit tests)
        self.among, self.tell, self.tips = self._groups[0]["among"], self._groups[0]["tell"], self._groups[0]["tips"]
        self.told, self.basis, self.untold, self.ridge = self._groups[0]["told"], self._groups[0]["basis"], self._groups[0]["untold"], self._groups[0]["ridge"]
        # along which direction among the donors a draw is made, on the mean over all leaves: from its signs and sizes. P: at right angles to nuisance and contrasts
        rest, mean = np.sqrt(np.maximum(1 - self.hold, 1e-9)), lambda a: np.tensordot(self.w / self.w.sum(), a[self.leaves], 1)
        unit = (self.turn @ c) * np.sqrt(self.known)[:, None, None]
        self.on_own, self.on_lent, self.on_other, self.apart_from = mean(unit * (np.sqrt(1 + self.hold) * size / scale)[:, None]), mean(unit * lent[:, None]), mean(1 / (scale * rest)), P

    # ------------------------------------------------------------------------------------------------------------ the study, or one in which nothing changed
    def _read(self, draw: tuple | None, torch_dev=None) -> tuple[np.ndarray, np.ndarray]:
        """Effects of the contrasts on the nodes (nodes x contrasts x draws), and the variance of the donors on whom they rest (nodes x draws) in float64 (CPU or PyTorch CUDA)."""
        if draw is None:
            b = self.turn @ (self.c @ self.z[:, :, None])
            return b, (self.part[:, None] @ np.square(self.z[:, :, None] - self.c.transpose(0, 2, 1) @ b))[:, 0]
        own, lent, whom = draw
        k = self.N.shape[1]
        if torch_dev is not None:
            import torch
            with self._gpu_lock:
                if getattr(self, "_gpu_dev", None) != torch_dev:
                    self._gpu_dev = torch_dev
                    self._g_of_own = torch.as_tensor(self.of_own, dtype=torch.float64, device=torch_dev)
                    self._g_of_lent = torch.as_tensor(self.of_lent, dtype=torch.float64, device=torch_dev)
                    self._g_others = torch.as_tensor(self.others, dtype=torch.float64, device=torch_dev)
                    self._g_sq = [torch.as_tensor(s, dtype=torch.float64, device=torch_dev) for s in self.squares]
                    self._g_turn = torch.as_tensor(self.turn, dtype=torch.float64, device=torch_dev)
                    self._g_fitted = torch.as_tensor(self.fitted, dtype=torch.float64, device=torch_dev)
                with torch.no_grad():
                    ot = torch.as_tensor(own, dtype=torch.float64, device=torch_dev)
                    lt = torch.as_tensor(lent, dtype=torch.float64, device=torch_dev)
                    wt = torch.as_tensor(whom, dtype=torch.long, device=torch_dev)
                    other_t = self._g_others[:, wt]
                    of_t = (self._g_of_own @ ot).reshape(self.V, -1, len(whom))
                    of_t = of_t + (self._g_of_lent @ lt).reshape(of_t.shape) * other_t[:, None]
                    fit_t, twice_t = torch.split(of_t, of_t.shape[1] // 2, dim=1)
                    b_t = torch.bmm(self._g_turn, fit_t[:, k:])
                    fit_full = torch.cat([fit_t[:, :k], b_t], dim=1)
                    v_t = self._g_sq[0] @ (ot * ot) + other_t * (self._g_sq[1] @ (ot * lt) + other_t * (self._g_sq[2] @ (lt * lt)))
                    v_t = torch.clamp_min(v_t + (fit_full * (torch.bmm(self._g_fitted, fit_full) - 2.0 * twice_t)).sum(dim=1), 0.0)
                    return b_t.cpu().numpy(), v_t.cpu().numpy()
        other = self.others[:, whom]
        of = (self.of_own @ own).reshape(self.V, -1, len(whom))
        of += (self.of_lent @ lent).reshape(of.shape) * other[:, None]
        fit, twice = np.split(of, 2, axis=1)
        fit[:, k:] = b = self.turn @ fit[:, k:]
        v = self.squares[0] @ np.square(own) + other * (self.squares[1] @ (own * lent) + other * (self.squares[2] @ np.square(lent)))
        return b, np.maximum(v + (fit * (self.fitted @ fit - 2 * twice)).sum(axis=1), 0)

    def likeness(self, draws: list, torch_dev=None) -> np.ndarray:
        """By how much draws of every population have to be stretched, so that the variances of populations differ as much from each other in draws as they do in the study. How alike they are says how much a
        variance is worth that few donors tell, and so what is evidence. But draws are made of what is left of the donors, and its chance would be counted twice: once in what is left, and once more in the signs."""
        log, about = (lambda v: np.log(np.maximum(v / self.level[:, None], 1e-4))), (lambda e: e - self.trend @ (self.trend.T @ e))
        study, drawn = log(self._read(None)[1]), np.concatenate([log(self._read(d, torch_dev=torch_dev)[1]) for d in draws], axis=1)
        mean = drawn.mean(axis=1, keepdims=True)
        chance, among = float(np.square(about(drawn - mean)).mean()), float(np.square(about(mean)).mean())
        among = math.sqrt(max(float(np.square(about(study)).mean()) - chance, 0.0) / max(among, 1e-12))
        return np.exp((study - about(study) + among * about(mean) - mean)[:, 0] / 2)

    def _moderated(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fixed = lambda a: a[:, None].astype(v.dtype)
        ratio, nu = moderated(np.maximum(v / fixed(self.level), v.dtype.type(1e-4)), self.nu, self.trend)
        return np.maximum(ratio * fixed(self.level), fixed(self.floor)), nu

    def apart(self, draw: tuple | None, b: np.ndarray, v: np.ndarray, zero: np.ndarray, use_f32: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Effects and variances without what donors have in common, solved per equal-depth look group (all trees together when L == 1; independent per-look when L > 1 for exact arm exchangeability)."""
        f, S, k = v.dtype.type, v.shape[1], self.common
        error, size = np.sqrt(v / self.known[:, None]).astype(f), np.sqrt(self.spread[:, None] / v).T.astype(f)
        U = np.zeros((1, self.D, 0), dtype=f)
        if draw is not None:
            own, lent, whom = draw
            made = self.on_own.T[None] * own.T[:, :, None]
            made[np.arange(S), whom] += self.on_other[whom, None] * (lent.T @ self.on_lent.T)
            U = np.linalg.qr(self.apart_from @ made)[0].astype(f)
        has_u = U.shape[2] > 0
        b_out, v_out = b.copy(), v.copy()
        denom = k + max(self.df - U.shape[2], 0)
        for g in self._groups:
            tell, tell_loc, tips, ways = g["tell"], g["tell_loc"], g["tips"], g["ways"]
            st = g["f32"] if (use_f32 and "f32" in g) else g
            left_g, told_all, basis_g, untold_g = st["left"], st["told"], st["basis"], st["untold"]
            ridge_g, pairs_g, shares_g, under_loc = g["ridge"], st["pairs"], st["shares"], st["under_loc"]
            inside = basis_g.T @ U                                   # draws x (p+1) x q_u
            along = U.transpose(0, 2, 1) @ left_g                    # draws x q_u x V_g
            # Exact orthonormal projection onto col((I - U U^T) Q) for ALL SMALL >= 0!
            # Given u = Q^T U (S x p x q_u), SVD(u) = E diag(sv) W^T yields exact rank-q_u metric T = I + E diag(alpha) E^T
            # where alpha_j = 1/sqrt(1 - sv_j^2) - 1 if sv_j^2 < 1 - 1e-6 else -1 (exact zero on null directions -> well-conditioned k*I ridge!).
            p_dim = len(told_all) - 1
            if has_u and p_dim > 0:
                u64 = inside[:, :-1, :].astype(np.float64)           # (S, p, q_u)
                E_u, sv_u, Wt_u = np.linalg.svd(u64, full_matrices=False)  # E_u: (S, p, r), sv_u: (S, r), Wt_u: (S, r, q_u)
                c2 = np.minimum(sv_u * sv_u, 1.0)
                keep_e = c2 < (1.0 - 1e-6)
                scale_e = np.where(keep_e, 1.0 / np.sqrt(np.maximum(1.0 - c2, 1e-12)), 0.0)
                alpha_e = (scale_e - 1.0).astype(f)                  # (S, r): 0 when sv=0, -1 when sv=1
                # Full (p+1)-row E_pad and U_eff = T @ u (in basis Q_s):
                # Q_s^T R_s = T (Q^T R - u @ along) = told[:-1] + E_u @ (alpha_e * (E_u^T @ told[:-1]) - (scale_e * sv_u) * (Wt_u @ along))
                E_pad = np.zeros((S, p_dim + 1, E_u.shape[2]), dtype=f)
                E_pad[:, :-1, :] = E_u.astype(f)
                # Combine the two rank-r projections cleanly into one coefficient matrix Z (S x r x V_g):
                #   told_s = told_all + E_pad @ Z
                # where Z = alpha_e * (E_u^T @ told_all[:-1]) - (scale_e * sv_u) * (Wt_u @ along)!
                # Wait: check ||told_s[:-1]||^2 = ||told_all[:-1]||^2 + ||E_u^T told_all[:-1] + Z||^2 - ||E_u^T told_all[:-1]||^2!
                Et_told = E_u.astype(f).transpose(0, 2, 1) @ told_all[:-1]          # (S, r, V_g)
                Wt_along = Wt_u.astype(f) @ along                                   # (S, r, V_g)
                new_coord = scale_e.astype(f)[:, :, None] * (Et_told - sv_u.astype(f)[:, :, None] * Wt_along)
                Z_all = new_coord - Et_told                                         # (S, r, V_g)
                # Exact non-negative Pythagorean residual ||(I - Q_s Q_s^T) R_s||^2 = ||R_s||^2 - ||Q_s^T R_s||^2 >= 0 IDENTICALLY!
                delta_q2 = np.square(new_coord).sum(axis=1) - np.square(Et_told).sum(axis=1)
                beyond = np.maximum(untold_g - np.square(along).sum(axis=1) - delta_q2, f(0.0))
            else:
                E_pad = None
                Z_all = None
                beyond = np.maximum(untold_g - np.square(along).sum(axis=1), f(0.0)) if has_u else untold_g[None, :]

            def left_var(known, some_loc, some_glob):
                return np.clip((k + (beyond[:, some_loc] + k * known) * np.square(size[:, some_glob])) / denom, 0.0, 1.0).T

            t = np.ascontiguousarray(((b[tell] - zero) / error[tell, None]).transpose(2, 1, 0), dtype=f)
            told_t, scale_t, one = told_all[:, tell_loc], size[:, tell], self.one[tell, None].astype(f)
            x, t_x, scale_x = told_t[:, tips], t[:, :, tips], scale_t[:, tips]
            Z_t = Z_all[:, :, tell_loc] if Z_all is not None else None
            Z_x = Z_t[:, :, tips] if Z_t is not None else None
            whole = np.broadcast_to(np.eye(len(told_t)), (S, *ridge_g.shape))
            M_mat = np.empty((S, *ridge_g.shape), dtype=f)
            y_mat = np.empty((S, len(told_t), self.q), dtype=f)
            common = np.zeros_like(t)
            count = np.empty((S, len(tips)), dtype=f)
            moving, share, step, last = np.arange(S), f(1), np.ones(S, dtype=f), np.zeros_like(t)
            for turn in range(1, MOST + 1):
                same = np.full((len(tell) + 1, len(moving)), np.inf, dtype=f)
                same[:-1] = 1 / (1 + np.exp(np.minimum(f(0.5) * (self.q * np.log(one) + np.square(t[moving] - common[moving]).sum(axis=1).T / share * (1 - one)), f(50))))
                for node, parent in ways:
                    same[node] = np.minimum(same[node], same[parent])
                count[moving] = same[tips].T / f(len(g["among"]))
                w = count[moving] * scale_x[moving]
                ws = w * scale_x[moving]
                M_m = moments(ws, x, pairs_g)
                y_m = ((t_x[moving] * w[:, None]) @ x.T).transpose(0, 2, 1)
                if E_pad is not None:
                    e_m, zx_m = E_pad[moving], Z_x[moving]
                    C_m = np.einsum("si,pi,sri->spr", ws, x, zx_m)
                    B_m = np.einsum("si,sri,sqi->srq", ws, zx_m, zx_m)
                    eC = e_m @ C_m.transpose(0, 2, 1)
                    M_m = M_m + eC + eC.transpose(0, 2, 1) + e_m @ B_m @ e_m.transpose(0, 2, 1)
                    y_z = np.einsum("sqi,si,sri->srq", t_x[moving], w, zx_m)
                    y_m = y_m + e_m @ y_z
                M_mat[moving], y_mat[moving] = M_m, y_m
                beta = np.linalg.solve(M_m.astype(np.float64) + ridge_g, y_m.astype(np.float64)).astype(f)
                if E_pad is not None:
                    now = (beta.transpose(0, 2, 1) @ told_t + (beta.transpose(0, 2, 1) @ E_pad[moving]) @ Z_t[moving]) * scale_t[moving][:, None]
                else:
                    now = beta.transpose(0, 2, 1) @ told_t * scale_t[moving][:, None]
                off = now - common[moving]
                still = np.abs(off).max(axis=(1, 2)) < STILL
                if turn > 1:                                         # the last two turns say how far to go (Irons and Tuck 1969): all the way, less where that would swing, and at least 1/turn of it
                    bend = off - last[moving]
                    part = -step[moving] * (last[moving] * bend).sum(axis=(1, 2)) / np.maximum(np.square(bend).sum(axis=(1, 2)), f(1e-30))
                    step[moving] = np.where(part > 0, np.clip(part, f(1 / turn), f(1)), f(1))
                last[moving] = off
                common[moving] += step[moving, None, None] * off
                if draw is None:
                    A_m = np.linalg.solve(M_m.astype(np.float64) + ridge_g, whole[:len(moving)]).astype(f)
                    g["share"] = np.maximum(left_var(forms(A_m, told_t), tell_loc, tell), 0.05)
                    if len(self._groups) == 1:
                        self.share = g["share"]
                    share = share + step[0] * (g["share"].astype(f, copy=False) - share)                  # what is left of the variances is told in the same turns, and goes along
                else:
                    share = g["share"].astype(f, copy=False)
                moving = moving[~still]
                if not len(moving):
                    break
            A = np.linalg.solve(M_mat.astype(np.float64) + ridge_g, whole).astype(f)
            per, L_tips = 1 / error[tell[tips]].T, len(tips)
            a, w = A @ y_mat, count * per
            if E_pad is not None:
                fit_x = (a.transpose(0, 2, 1) @ x + (a.transpose(0, 2, 1) @ E_pad) @ Z_x) * scale_x[:, None]
            else:
                fit_x = a.transpose(0, 2, 1) @ x * scale_x[:, None]
            missed = np.concatenate([per[:, None], t_x - fit_x], axis=1)
            G_mat = shares_g @ ((w * scale_x).T[:, :, None] * x.T[:, None]).reshape(L_tips, -1)
            if E_pad is not None:
                G_z = shares_g @ ((w * scale_x)[:, None, :] * Z_x).transpose(2, 0, 1).reshape(L_tips, -1)
            sums = shares_g @ (w[:, None] * missed).transpose(2, 0, 1).reshape(L_tips, -1)
            for some_glob, some_loc, under in under_loc:
                told_s = told_all[:, some_loc].T
                g_u = (under @ G_mat).reshape(-1, S, a.shape[1]).swapaxes(0, 1)
                if E_pad is not None:
                    gz_u = (under @ G_z).reshape(-1, S, E_pad.shape[2]).swapaxes(0, 1)
                    g_u = g_u + gz_u @ E_pad.transpose(0, 2, 1)
                s_u = (under @ sums).reshape(-1, S, 1 + self.q).swapaxes(0, 1)
                Ag = g_u @ A
                if E_pad is not None:
                    told_eff = told_s[None, :, :] + Z_all[:, :, some_loc].transpose(0, 2, 1) @ E_pad.transpose(0, 2, 1)
                    alike_s = np.einsum("sij,sij->si", Ag, told_eff)
                    last_s = Ag[:, :, -1] * told_s[:, -1]
                    pred_s = np.einsum("sij,sjr->sir", told_eff[:, :, :-1], a[:, :-1])
                    var_s = np.einsum("sij,sij->si", told_eff @ A, told_eff)
                else:
                    alike_s = np.einsum("sij,ij->si", Ag, told_s)
                    last_s = Ag[:, :, -1] * told_s[:, -1]
                    pred_s = told_s[:, :-1] @ a[:, :-1]
                    var_s = np.einsum("sij,ij->si", told_s @ A, told_s)
                own_s = 1 / np.maximum(s_u[:, :, 0] - np.einsum("sij,sij->si", g_u, Ag), f(1e-6) * s_u[:, :, 0] + f(1e-30))
                shift = s_u[:, :, 1:] * own_s[:, :, None]
                b_out[some_glob] -= ((pred_s - shift * (alike_s - last_s)[:, :, None]) * size[:, some_glob, None]).transpose(1, 2, 0) * error[some_glob, None]
                v_out[some_glob] *= left_var(var_s + np.square(alike_s) * own_s, some_loc, some_glob)
        return b_out, np.maximum(v_out, self.floor[:, None].astype(f))

    def effects(self, draw: tuple | None = None, torch_dev=None, use_f32: bool = False):
        """Effects of the contrasts (nodes x contrasts x draws) from the zero of the bulk; their size squared, over their variance (nodes x draws); this variance; its degrees of freedom; the zero."""
        b, v = self._read(draw, torch_dev=torch_dev)
        if draw is not None:
            b, v = b * self.alike[:, None, None], v * np.square(self.alike)[:, None]
        dt = np.float32 if use_f32 else np.float64
        b, v = b.astype(dt, copy=False), v.astype(dt, copy=False)    # sums in double precision, so that they are the same on every machine
        v, nu = self._moderated(v)
        f = v.dtype.type
        fixed = lambda a: a[:, None].astype(f)
        at = self.leaves

        def bulk(b, v):
            far = v[at] / fixed(self.known[at])
            return modes(b[at].transpose(1, 0, 2), np.maximum(far, f(0.25) * np.median(far, axis=0)), self.w.astype(f))
        b, v = self.apart(draw, b, v, bulk(b, v), use_f32=use_f32)
        zero = bulk(b, v)                                            # what donors have in common moved it, too
        b -= zero
        return b, (b * (self.info.astype(f) @ b)).sum(axis=1) / v, v, nu, zero

    def evidence(self, t2: np.ndarray, v: np.ndarray, nu: np.ndarray, size: float) -> np.ndarray:
        """Log likelihood ratio of a change against none, nodes x draws (Student, changes normal with variance size)."""
        f = v.dtype.type
        shrunk = v / (v + self.known[:, None].astype(f) * f(size))
        return f(0.5) * (f(self.q) * np.log(shrunk) + (nu + f(self.q)) * np.log((nu + t2) / (nu + t2 * shrunk)))

    def posterior(self, lbf: np.ndarray, p, trust: np.ndarray | None = None, learn: bool = False, effect: np.ndarray | None = None, logs: bool = True):
        """Every leaf's probability that nothing changed, averaged over the resolutions of its tree (leaves x draws), and the log evidence of the trees; with effect also the change that is to be
        expected. p: probability of a change, of every node beforehand. trust: power of the evidence below a merger; learn: read it from these draws and write it there. logs: reckon in logarithms;
        plain numbers are faster, and do where nothing changed. Where they do not, because some evidence is too large for them, logarithms take over."""
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            u, W, e = self._recursion(lbf, p, trust, learn, effect, logs)
        large = np.flatnonzero(~np.isfinite(W.sum(axis=0)))
        if not logs and len(large):
            if learn:
                return self.posterior(lbf, p, trust, learn, effect)
            u[:, large], W[:, large], _ = self._recursion(lbf[:, large], p, trust, learn, None, True)
        return u, W, e

    def _recursion(self, lbf: np.ndarray, p, trust: np.ndarray | None, learn: bool, effect: np.ndarray | None, logs: bool):
        f, V, n = lbf.dtype.type, self.V, lbf.shape[1]
        if logs:
            plus, times, over, of, log = (lambda a, b: np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b)))), np.add, (lambda a, b: np.exp(a - b)), np.log, (lambda a: a)
        else:
            plus, times, over, of, log, lbf = np.add, np.multiply, np.divide, (lambda a: a), np.log, np.exp(lbf)
        const = lambda a: of(a).astype(f)
        same, stop, go = const(1 - p), const(self.stop[:, None]), const(1 - self.stop[:, None])
        W, here = np.empty((V + self.T, n), dtype=f), np.ones((V, n), dtype=f)
        W[:V] = F = plus(same, times(const(p), lbf))
        for node, i, j in self.up:
            a, b = W[i], W[j]
            both = times(a, b)
            if learn:                                                # how much of the evidence of both sides they do not have in common
                apart = log(a).var(axis=1) + log(b).var(axis=1)
                trust[node] = 1 - np.clip((log(both).var(axis=1) - apart) / np.maximum(apart, 1e-30), 0.0, 1.0)
            if trust is not None:                                    # the product is evidence if they have nothing in common, and the mean whatever they have in common
                r = trust[node][:, None]
                both = plus(times(const(r), both), times(const((1 - r) / 2), plus(a, b)))
            root = node >= V
            W[node[root]], node, both = both[root], node[~root], both[~root]
            if len(node):
                one = times(stop[node], F[node])
                W[node] = all_ = plus(one, times(go[node], both))
                here[node] = over(one, all_)
        same = over(same, F)
        open_, u = np.ones((V + self.T, n), dtype=f), np.zeros((V + self.T, n), dtype=f)
        e = None if effect is None else np.zeros((V + self.T, n), dtype=f)
        for v in self.down:
            q = self.parent[v]
            left = open_[q]
            at = left * here[v]
            open_[v], u[v] = left - at, u[q] + at * same[v]
            if effect is not None:
                e[v] = e[q] + at * (1 - same[v]) * effect[v]
        return u[self.leaves], log(W[V:]), None if effect is None else e[self.leaves]

    def unchanged(self, t2: np.ndarray, v: np.ndarray, nu: np.ndarray, trusts: list, logs: bool) -> np.ndarray:
        """The probability that nothing changed in a leaf, averaged over the sizes that changes may have."""
        got = [self.posterior(self.evidence(t2, v, nu, size), self.lone, trust, logs=logs)[:2] for size, trust in zip(SIZES, trusts)]
        R = np.stack([r.mean(axis=0) for _, r in got]).astype(np.float64)
        return sum(a * u for a, (u, _) in zip(np.exp(R - logsumexp(R, axis=0)).astype(v.dtype), got))

    def zeros(self, b: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Where zero may lie, one place as likely as the other (trees x contrasts). What the bulk of the populations is hangs on how cells are divided into populations, and of that every tree has a
        view of its own: the mode of its leaves."""
        x, far = b[self.leaves].transpose(1, 0, 2), v[self.leaves] / self.known[self.leaves][:, None]
        far = np.maximum(far, 0.25 * np.median(far))
        return np.concatenate([modes(x[:, i:j], far[i:j], self.w[i:j]) for i, j in zip(self.first[:-1], self.first[1:])], axis=1).T

    # ------------------------------------------------------------------------------------------------------------ the test
    def test(self, leaf: np.ndarray, order: np.ndarray, alpha: float, seed: int, draws: int | None = None, threads: int = 1, torch_dev=None) -> np.ndarray:
        """The statistic of every cell. leaf: of every cell in every tree (cells x trees); order: of the cells, one that hangs on the cells alone and is otherwise random."""
        level, whole = min(alpha, 0.05), draws is not None
        draws = int(draws) if whole else math.ceil(400 * (1 - level) / level)                        # a p-value of alpha has a standard error of alpha / 20
        at, D, rng, watched = leaf + self.first[:-1], self.D, np.random.default_rng(seed), self.watched
        # samples that belong together have one sign for what they have left, but what is lent to them for what was fitted away is chance of each: with one sign it would be fitted away once more
        signs = lambda unit: rng.choice(_WEBB, size=(draws, unit.max() + 1)).astype(np.float64)[:, unit].T
        drawn = signs(self.unit), signs(np.arange(D)), rng.choice(D, size=draws, p=self.lends)
        most = int(np.clip(2 ** 25 // (self.V * D), 8, AT_ONCE))     # memory
        pieces = [tuple(a[..., k:k + most] for a in drawn) for k in range(0, draws, most)]
        pilot = pieces[:-(-PILOT // most)]

        def lowest(found):
            _, t2, v, nu, _ = found
            odds = log_odds(self.unchanged(t2, v, nu, trusts, logs=False))
            return sum(odds[watched[:, t]] for t in range(self.T)).min(axis=0) / self.T
        # Run the tiny 256-draw pilot calibration deterministically on CPU so learned likeness/trusts (and thus da_score/da_lfc) match CPU bit-for-bit; all remaining wild draws run on GPU!
        read = lambda draw: self.effects(draw, torch_dev=None)
        self.alike = self.likeness(pilot, torch_dev=None)
        with worker_pool(threads) as pool:
            found = [read(pilot[0]), *pool.map(read, pilot[1:])]
            _, t2, v, nu, _ = (np.concatenate(p, axis=-1) for p in zip(*found))
            trusts = [np.ones(self.V + self.T) for _ in SIZES]
            list(pool.map(lambda k: self.posterior(self.evidence(t2, v, nu, SIZES[k]), self.lone, trusts[k], learn=True, logs=False), range(len(SIZES))))
            low = list(pool.map(lowest, found))
            b, _, v, nu, mode = self.study
            v = v + self.lean
            self.places = self.zeros(b + mode, v)

            def there(k):
                d = (b + mode) - self.places[k:k + AT_ONCE // 4].T
                t2 = (d * (self.info @ d)).sum(axis=1) / v
                return self.unchanged(t2, np.broadcast_to(v, t2.shape), np.broadcast_to(nu, t2.shape[1:]), trusts, logs=True).sum(axis=1) / len(self.places)
            self.trust, self.leaf_odds = trusts[0], log_odds(sum(pool.map(there, range(0, len(self.places), AT_ONCE // 4))))
            statistic = self.leaf_odds[at].mean(axis=1)
            # Prepare non-mutating float32 views for rank-only draws (preserving float64 study attributes cleanly!)
            for g in self._groups:
                told32 = g["told"].astype(np.float32)
                g["f32"] = {
                    "left": g["left"].astype(np.float32), "told": told32, "basis": g["basis"].astype(np.float32),
                    "untold": g["untold"].astype(np.float32), "pairs": pairs(told32[:, g["node_to_g"][g["at"]]]),
                    "shares": g["shares"].astype(np.float32),
                    "under_loc": [(sg, sl, u.astype(np.float32)) for sg, sl, u in g["under_loc"]],
                }
            read_f32 = lambda draw: self.effects(draw, torch_dev=torch_dev, use_f32=True)
            # Exact alpha early-stop: stop ONLY if even the minimum cell log-odds cannot reach p <= alpha (either tanh(smin/2 + 1e-6) > alpha OR undercut >= alpha * draws)!
            smin = float(statistic.min())
            for part in (1,) if whole else (8, 4, 2, 1):
                low += pool.map(lambda draw: lowest(read_f32(draw)), pieces[len(low):-(-len(pieces) // part)])
                self.low = np.sort(np.concatenate(low).astype(np.float64))
                if math.tanh(smin / 2.0 + 1e-6) > float(alpha) or self.undercut(smin) >= float(alpha) * draws:
                    break
            for g in self._groups:
                g.pop("f32", None)
        if getattr(self, "_gpu_dev", None) is not None:
            for attr in ("_g_of_own", "_g_of_lent", "_g_others", "_g_sq", "_g_turn", "_g_fitted"):
                if hasattr(self, attr): delattr(self, attr)
            self._gpu_dev = None
        return statistic

    def undercut(self, level: np.ndarray) -> np.ndarray:
        """In how many studies without a change the lowest value anywhere is as low."""
        return np.searchsorted(self.low, level + 1e-6 * np.maximum(np.abs(level), 1.0), side="right")

    def p_value(self, level: np.ndarray) -> np.ndarray:
        """Family-wise: how often the lowest value anywhere is as low if nothing changed. And never less than by how much it is likelier that nothing changed than that something did: with hundreds of donors
        draws hardly ever come near even odds, but neighbours of a population that did change do. In steps of one draw, as is all that draws can tell."""
        n = 1 + len(self.low)
        return np.maximum(1 + self.undercut(level), np.ceil(n * np.tanh(level / 2 + 1e-6))) / n

    def expected(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Of every leaf, per unit of the covariate: the change to be expected (0 for several contrasts) and its size, to rank by; the effect as estimated, and its standard error. And the zero: the
        mean of the places where it may lie.
        The change to be expected is averaged over how many populations may have changed, from one to all of them. Neighbours are alike: its size is evened out over the overlaps of the leaves."""
        b, _, v, nu, zero = self.study
        v = v + self.lean
        b, zero = b + zero, self.places.mean(axis=0)[:, None]
        b -= zero
        t2 = (b * (self.info @ b)).sum(axis=1) / v
        kept = self.known[:, None] / (v + self.known[:, None])       # of an effect, if changes are of the size of one e-fold
        effect, lbf, E, R = kept * (b[:, 0] if self.q == 1 else np.sqrt(np.square(b).sum(axis=1))), self.evidence(t2, v, nu, 1.0), [], []
        for k in range(int(math.log2(self.M.max())) + 1):
            _, r, e = self.posterior(lbf, np.full((self.V, 1), min(2.0 ** -k, 1 - 1e-9)), self.trust, effect=effect)
            E.append(e[:, 0])
            R.append(np.where(k <= np.log2(self.M), r[:, 0], -np.inf))
        weight = np.exp(np.array(R) - logsumexp(R, axis=0))
        effect, at = (np.array(E) * weight[:, self.tree]).sum(axis=0), self.leaves
        size = np.abs(effect)
        for t, tree in enumerate(self.trees):
            s, (lam, U, _), deg = slice(self.first[t], self.first[t + 1]), tree.heat, np.sqrt(np.maximum(tree.overlap.sum(axis=1), 1e-30))
            size[s] = np.maximum(((size[s] * deg) @ U / (1 + lam)) @ U.T / deg, 0)
        scale, error = (self.per_unit if self.q == 1 else 1.0), np.sqrt(v[at, 0] / self.known[at])
        signed = self.q == 1
        return signed * effect * scale, size * scale, signed * b[at, 0, 0] * scale, signed * error * scale, zero[:, 0] * scale


@dataclass
class Changes:
    """What is found about abundance. Of every tree (None if it has one leaf) the values of its leaves; logarithms are to the base of 2, effects per unit of the covariate."""
    p: np.ndarray                    # (cells,) family-wise p-value
    odds: np.ndarray                 # (cells,) mean over the trees of the natural log odds that nothing changed
    leaf_values: list                # (leaves, 3): change to be expected, its size, natural log odds that nothing changed
    estimates: list                  # (leaves, 2): effect as estimated, standard error
    p_value: object                  # of log odds
    draws: int = 0
    zero: float = 0.0                # change of the bulk, against which all others are measured
    reference: float = 1.0           # weight of the leaves that are at zero, as far as can be told
    other: float | None = None       # if that is less than half: how far away the mode of the others is


def changes(trees: list, leaves: list, n: np.ndarray, X0: np.ndarray, Xt: np.ndarray, strata: np.ndarray | None, blocks: np.ndarray | None, alpha: float, seed: int, draws: int | None,
            order: np.ndarray, threads: int, torch_dev=None, look_of: np.ndarray | None = None) -> Changes:
    """Test the contrast Xt. leaves: of every cell in every tree; n: cells of the samples (trees x samples); the others as for Abundance."""
    some = [k for k, t in enumerate(trees) if len(t) > 1]
    nothing = Changes(np.ones(len(order)), np.zeros(len(order)), [None] * len(trees), [None] * len(trees), lambda level: np.ones(np.shape(level)))
    if not some:
        return nothing
    leaf = np.stack([leaves[k] for k in some], axis=1)
    test = Abundance([trees[k] for k in some], leaf, order, n[some], X0, Xt, strata, blocks, look_of=None if look_of is None else np.asarray(look_of)[some])
    if test.q == 0 or test.free <= test.q:
        return nothing
    level = test.test(leaf, order, alpha, seed, draws, threads, torch_dev=torch_dev)
    effect, size, raw, error, zero = test.expected()
    out = Changes(test.p_value(level), level, nothing.leaf_values, nothing.estimates, test.p_value, len(test.low), float(zero[0]) * math.log2(math.e) if test.q == 1 else 0.0)
    for j, k in enumerate(some):
        s = slice(test.first[j], test.first[j + 1])
        out.leaf_values[k] = np.column_stack([effect[s] * math.log2(math.e), size[s] * math.log2(math.e), test.leaf_odds[s]])
        out.estimates[k] = np.column_stack([raw[s], error[s]]) * math.log2(math.e)
    if test.q == 1:
        at = np.abs(raw) <= 2 * error
        out.reference = float(test.w[at].sum() / test.w.sum())
        if out.reference < 0.5 and not at.all():
            out.other = float(modes(raw[None, ~at, None], np.square(error[~at])[:, None], test.w[~at])[0, 0]) * math.log2(math.e)
        else:
            # Always check compositional gauge divergence between cell-mass majority (leaf_masses) and spectral-component majority (diag_ht):
            # zero spurious warnings on unambiguous R1-R4/Dann/nulls (> 0.5 log2FC & > 3 median SE), 10/10 explicit warnings on P0-1 inversions!
            w_mass = np.concatenate([t.mass for t in test.trees]) / test.T
            m_shift = float(modes(raw[None, :, None], np.maximum(np.square(error), 0.25 * float(np.median(np.square(error))))[:, None], w_mass)[0, 0])
            m_shift_l2 = m_shift * math.log2(math.e)
            if abs(m_shift_l2) > max(0.5, 3.0 * float(np.median(error)) * math.log2(math.e)):
                out.other = m_shift_l2
    return out
