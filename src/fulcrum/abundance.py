"""Did the abundance of a population change with the contrast? One test over many trees of populations.

Of every node of every tree the donors' counts are compared with what the nuisance design alone leads to expect: residuals on the scale of the logarithm, in units of what counting and
differences between donors leave to chance. From there on everything is linear in these residuals.
  1. The effect of the contrast on a node is read by least squares, donors weighted by what is known of them.
  2. Proportions sum to one. Zero is where most populations lie: the mode of a Cauchy likelihood in which every population has one vote, however many leaves it is divided into. Where zero is hangs on
     how cells are divided into populations, so every tree has one of its own, and one is as likely as the other.
  3. The variance of an effect is read from those donors on whom it rests, so that one side may scatter more than the other, and moderated towards what a common variance between donors would give
     (Smyth 2004). If one side does scatter more, a sum of populations leans to one side although nothing changed: that counts as noise, too. A likelihood ratio (Student) tells for every node how
     much better a change explains it. How large changes are the study tells: sizes from one e-fold down, averaged by the evidence for them in the whole hierarchy.
  4. For every leaf the probability that nothing changed is averaged over all ways to cut its tree into populations; how many there are nobody knows beforehand (the logarithm of their number is
     uniform). Both sides of a merger rest on the same donors, so their evidence counts for less than its product: by the ratio of variances over draws from the noise of the study.
  5. The statistic of a cell is the mean over the trees of the log odds that its population did not change. It is compared with the lowest value anywhere, in studies in which nothing changed:
     what the whole design leaves of the donors, with random signs and sizes (wild bootstrap; Webb's six points). So calls are family-wise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, logsumexp, polygamma

from .glmm import laplace_score_newton, smyth_eb_shrink
from .hierarchy import lone_share, pooled_counts, stopping_prior
from .quantize import worker_pool

SIZES = tuple(4.0 ** -k for k in range(4))                           # variances of the log fold-changes that are looked for: one e-fold, a half, a quarter, an eighth
LARGEST = 20.0                   # no log fold-change is larger: nobody has so many cells
PILOT = 256                      # draws from which it is read how far siblings share their noise: accuracy only
WATCHED = 2 ** 14                # cells, beside one of every leaf, among which the lowest value of a draw is looked for: run time only
AT_ONCE = 64                     # draws in one array: run time only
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
    size, known, more = np.log(np.maximum(w @ np.square(left[:, some]) / w.sum() / free[some], 1e-6)) - digamma(half) + np.log(half), polygamma(1, half), 0.0
    for _ in range(100):                                             # by how much donors of one side differ (Paule and Mandel)
        cov = np.linalg.inv((Q.T / (known + more)) @ Q)
        slope = cov @ Q.T @ (size / (known + more))
        off = np.square(size - Q @ slope) / (known + more)
        more = max(more + (off.sum() - (len(Q) - Q.shape[1])) / (off / (known + more)).sum(), 0.0)
    slope, cov = slope[1:], cov[1:, 1:]
    rho = float((w @ (W * s2[:, None]) / w.sum()).mean())
    beyond = max(1.0 - len(slope) / max(float(slope @ np.linalg.solve(cov, slope)), 1e-12), 0.0)
    eta_slope = np.linalg.solve(rho * rho * np.eye(len(slope)) + cov, rho * slope)
    side = np.exp(np.clip(beyond * (away @ eta_slope), -4.0, 4.0))
    return side / max(float(side.mean()), 1e-12)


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

    def __init__(self, trees: list, n: np.ndarray, X0: np.ndarray, Xt: np.ndarray, strata: np.ndarray | None = None, blocks: np.ndarray | None = None):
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
        self.first = np.concatenate([[0], np.cumsum(M)])             # leaf of all trees at which a tree begins
        self.leaves = np.concatenate([np.arange(m) + s for m, s in zip(M, self.start)])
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
        # what is left of the donors: none scatters less than counting alone makes it
        left = self.z - ((self.turn @ (c @ self.z[:, :, None])).transpose(0, 2, 1) @ c)[:, 0]
        left = np.where(left < 0, -1.0, 1.0) * np.sqrt(np.maximum(np.square(left), (1 - self.hold) * self.floor[:, None]))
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

    def effects(self, draw: tuple | None = None, torch_dev=None):
        """Effects of the contrasts (nodes x contrasts x draws) from the zero of the bulk; their size squared, over their variance (nodes x draws); this variance; its degrees of freedom; the zero."""
        b, v = self._read(draw, torch_dev=torch_dev)
        f = v.dtype.type
        fixed = lambda a: a[:, None].astype(f)
        v, nu = moderated(np.maximum(v / fixed(self.level), f(1e-4)), self.nu, self.trend)
        v = np.maximum(v * fixed(self.level), fixed(self.floor))
        at = self.leaves
        far = v[at] / fixed(self.known[at])
        zero = modes(b[at].transpose(1, 0, 2), np.maximum(far, f(0.25) * np.median(far, axis=0)), self.w.astype(f))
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

    def unchanged(self, t2: np.ndarray, v: np.ndarray, nu: np.ndarray, trusts: list, logs: bool) -> tuple[np.ndarray, np.ndarray]:
        """The probability that nothing changed in a leaf, averaged over the sizes that changes may have, and the weights of the sizes."""
        got = [self.posterior(self.evidence(t2, v, nu, size), self.lone, trust, logs=logs)[:2] for size, trust in zip(SIZES, trusts)]
        R = np.stack([r.mean(axis=0) for _, r in got]).astype(np.float64)
        weight = np.exp(R - logsumexp(R, axis=0)).astype(v.dtype)
        return sum(a * u for a, (u, _) in zip(weight, got)), weight

    def zeros(self, b: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Where zero may lie, one place as likely as the other (trees x contrasts). What the bulk of the populations is hangs on how cells are divided into populations, and of that every tree has a
        view of its own: the mode of its leaves."""
        x, far = b[self.leaves].transpose(1, 0, 2), v[self.leaves] / self.known[self.leaves][:, None]
        far = np.maximum(far, 0.25 * np.median(far))
        return np.concatenate([modes(x[:, i:j], far[i:j], self.w[i:j]) for i, j in zip(self.first[:-1], self.first[1:])], axis=1).T

    # ------------------------------------------------------------------------------------------------------------ the test
    def test(self, leaf: np.ndarray, order: np.ndarray, alpha: float, seed: int, draws: int | None = None, threads: int = 1, torch_dev=None) -> np.ndarray:
        """The statistic of every cell. leaf: of every cell in every tree (cells x trees); order: of the cells, one that hangs on the cells alone and is otherwise random."""
        low = min(alpha, 0.05)
        draws = math.ceil(100 * (1 - low) / low) if draws is None else int(draws)                    # a p-value of alpha has a standard error of alpha / 10
        at, N, D, rng = leaf + self.first[:-1], len(leaf), self.D, np.random.default_rng(seed)
        one = np.zeros(self.first[-1], dtype=np.int64)               # a cell of every leaf
        for t in range(self.T):
            one[at[order[::-1], t]] = order[::-1]
        watched = at[np.union1d(order[::max(N // WATCHED, 1)], one)]
        signs = lambda: rng.choice(_WEBB, size=(draws, self.unit.max() + 1)).astype(np.float64)[:, self.unit].T
        drawn = signs(), signs(), rng.choice(D, size=draws, p=self.lends)
        pieces = [tuple(a[..., k:k + AT_ONCE] for a in drawn) for k in range(0, draws, AT_ONCE)]
        pilot = pieces[:PILOT // AT_ONCE]

        def lowest(found):
            _, t2, v, nu, _ = found
            odds = log_odds(self.unchanged(t2, v, nu, trusts, logs=False)[0])
            return sum(odds[watched[:, t]] for t in range(self.T)).min(axis=0) / self.T
        with worker_pool(threads) as pool:
            if torch_dev is not None:
                found = [self.effects(d, torch_dev=torch_dev) for d in pilot]
            else:
                found = list(pool.map(self.effects, pilot))
            _, t2, v, nu, _ = (np.concatenate(p, axis=-1) for p in zip(*found))
            trusts = [np.ones(self.V + self.T) for _ in SIZES]
            list(pool.map(lambda k: self.posterior(self.evidence(t2, v, nu, SIZES[k]), self.lone, trusts[k], learn=True, logs=False), range(len(SIZES))))
            if torch_dev is not None:
                rest_low = [lowest(self.effects(d, torch_dev=torch_dev)) for d in pieces[len(pilot):]]
                self.low = np.sort(np.concatenate([lowest(f) for f in found] + rest_low).astype(np.float64))
            else:
                self.low = np.sort(np.concatenate(list(pool.map(lowest, found)) + list(pool.map(lambda draw: lowest(self.effects(draw)), pieces[len(pilot):]))).astype(np.float64))
            b, _, v, nu, mode = self.effects()
            v = v + self.lean
            self.places = self.zeros(b + mode, v)

            def there(k):
                d = (b + mode) - self.places[k:k + AT_ONCE // 4].T
                t2 = (d * (self.info @ d)).sum(axis=1) / v
                u, weight = self.unchanged(t2, np.broadcast_to(v, t2.shape), np.broadcast_to(nu, t2.shape[1:]), trusts, logs=True)
                return u.sum(axis=1) / len(self.places), weight.sum(axis=1) / len(self.places)
            u, sizes = (sum(x) for x in zip(*pool.map(there, range(0, len(self.places), AT_ONCE // 4))))
        self.trust, self.sizes, self.leaf_odds = trusts[0], sizes, log_odds(u)
        return self.leaf_odds[at].mean(axis=1)

    def p_value(self, level: np.ndarray) -> np.ndarray:
        """Family-wise: in how many studies without a change the lowest value anywhere is as low."""
        return (1 + np.searchsorted(self.low, level + 1e-6 * np.maximum(np.abs(level), 1.0), side="right")) / (1 + len(self.low))

    def expected(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Of every leaf, per unit of the covariate: the change to be expected (0 for several contrasts) and its size, to rank by; the effect as estimated, and its standard error. And the zero: the
        mean of the places where it may lie.
        The change to be expected is averaged over how many populations may have changed, from one to all of them. Neighbours are alike: its size is evened out over the overlaps of the leaves."""
        b, _, v, nu, zero = self.effects()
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
            order: np.ndarray, threads: int, torch_dev=None) -> Changes:
    """Test the contrast Xt. leaves: of every cell in every tree; n: cells of the samples (trees x samples); the others as for Abundance."""
    some = [k for k, t in enumerate(trees) if len(t) > 1]
    nothing = Changes(np.ones(len(order)), np.zeros(len(order)), [None] * len(trees), [None] * len(trees), lambda level: np.ones(np.shape(level)))
    if not some:
        return nothing
    test = Abundance([trees[k] for k in some], n[some], X0, Xt, strata, blocks)
    if test.q == 0 or test.free <= test.q:
        return nothing
    level = test.test(np.stack([leaves[k] for k in some], axis=1), order, alpha, seed, draws, threads, torch_dev=torch_dev)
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
    return out
