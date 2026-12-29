"""Many trees over one look at the cells, or over several from each of which other molecules were left out."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import gammaincinv

from .align import one_pass, peers_of
from .quantize import bounded_map, worker_pool
from .trees import AT_ONCE, GOLDEN, Tree, effective_depth, plant

EVEN = 4.0                       # shape of the gamma law of the weights of the donors: 1 would be Rubin's Bayesian bootstrap, more is less uneven; results do not hang on it
FEW_GUIDE = 2 ** 13              # cells per guide tree in alignment
FEW = 2 ** 15                    # cells that the coarsest testing tree sees (preserves rare 1.5% subclusters)
GUIDES, PASSES = 8, 64           # trees by which donors are brought to each other, and how often at most: three to five times are usual


def uneven(trees: int, D: int, seed: list) -> np.ndarray:
    """Weights of D donors in so many trees (trees x donors): every donor gets all quantiles of the gamma law, each once, in an order of its own (McKay, Beckman and Conover 1979), so that all trees
    together weigh the donors evenly, and what they say together hangs less on chance than if each drew its own."""
    q, rng = gammaincinv(EVEN, (np.arange(trees) + 0.5) / max(trees, 1)), np.random.default_rng(seed)
    return np.stack([q[rng.permutation(trees)] for _ in range(D)], axis=1)


@dataclass
class Look:
    """The cells as they are seen once, in the order of the table."""
    places: np.ndarray           # (cells, coordinates), less origin
    weights: np.ndarray          # (cells,) sum to 1
    donor: np.ndarray            # (cells,)
    n: np.ndarray                # (donors,) cells
    depth: float                 # effective number of cells per donor
    votes: float
    origin: np.ndarray
    order: np.ndarray            # of the cells, in which all sums are taken: with one that hangs on the cells alone nothing hangs on the table
    tree: Tree | None = None
    birth: np.ndarray | None = None                  # (cells,) share of a cell's population that has no counterpart in other donors
    moved: np.ndarray | None = None                  # (cells,) how far a cell was moved
    label: np.ndarray | None = None                  # (cells,) annotated types, numbered from 0, if they are given

    @classmethod
    def at(cls, Z: np.ndarray, donor: np.ndarray, D: int, order: np.ndarray, label: np.ndarray | None = None) -> Look:
        n = np.bincount(donor, minlength=D)
        depth, votes = effective_depth(n)
        # Where the leaves are is put to the vote. A donor with more cells than the effective depth has as many votes as one of that depth, or what is peculiar to it would get leaves of its
        # own. No cell has more than one, or leaves would form around single cells of shallow donors, and seem enriched there
        w = np.minimum(1.0, depth / np.maximum(n, 1))[donor[order]]
        w /= w.sum()
        X = Z[order].astype(np.float32)
        origin = w @ X
        X -= origin.astype(np.float32)
        places_out = np.empty_like(X)
        places_out[order] = X
        del X
        w_out = np.empty_like(w)
        w_out[order] = w
        return cls(places_out, w_out, donor, n, depth, votes, origin, order, birth=np.zeros(len(Z)), moved=np.zeros(len(Z)), label=label)

    def plant(self, weights: np.ndarray | None = None, places: np.ndarray | None = None, threads: int = 1, cells: np.ndarray | None = None, phase: int = 0) -> list[Tree]:
        """Trees of the cells: one of them as they are, or one for every row of weights of the donors. places: if they are others (trees x cells x coordinates)."""
        w, X, d = self.weights[self.order], self.places[self.order] if places is None else places[:, self.order], self.donor[self.order]
        if weights is None:
            W, votes = w[None], np.array([self.votes])
        else:
            W = w * weights[:, d]
            W, votes = W / W.sum(axis=1, keepdims=True), np.full(len(W), self.votes * EVEN / (EVEN + 1))                             # what such weights are worth (Kish)
        trees = plant(X, W, votes, d, self.n, self.depth, threads, cells, phase=phase, label=None if self.label is None else self.label[self.order])
        for tree in trees:
            leaf = np.empty_like(tree.leaf)
            leaf[self.order] = tree.leaf
            tree.leaf = leaf
        return trees

    def table(self) -> np.ndarray:
        """The places with their origin."""
        return self.places + self.origin.astype(np.float32)


def bring_together(looks: list[Look], here: list, N: int, strata: np.ndarray | None, blocks: np.ndarray | None, seed: int, threads: int, torch_dev=None) -> None:
    """Move the cells of all looks so that donors lie on each other (align) with deterministic content-seeded guide trees & memory-bounded accumulation."""
    peers = peers_of(looks[0].n, strata, blocks)
    if not peers.any():
        return
    L, K_dim, before = len(looks), looks[0].places.shape[1], np.inf
    # Keep ONLY looks[0] starting coordinates (only looks[0].moved is reported) and update look.places IN-PLACE (-2.2 GiB at 1.26M!)
    start0 = looks[0].places.copy()
    geom_seed = 0
    for turn in range(PASSES):
        weights = uneven(max(GUIDES, L), len(looks[0].n), [geom_seed, turn + 1])
        away, square, birth, seen = np.zeros((N, K_dim), dtype=np.float32), np.zeros(N), np.zeros(N), np.zeros(N, dtype=np.int64)
        for l, look in enumerate(looks):
            trees, order, back = look.plant(weights[l::L], threads=threads, cells=np.full(len(weights[l::L]), FEW_GUIDE)), look.order, np.argsort(look.order)
            live_trees = [tree for tree in trees if len(tree) > 1]
            if not live_trees:
                continue
            Z, donor = look.places[order], look.donor[order]
            in_flight = 1 if (torch_dev is not None or N >= 200_000) else min(threads, 2)
            inner_t = max(threads // in_flight, 1)

            def one(tree):
                places, alone = one_pass(Z, donor, len(look.n), replace(tree, leaf=tree.leaf[order]), peers, inner_t, torch_dev=torch_dev)
                move = places[back]
                del places
                move -= look.places
                length = np.einsum("ij,ij->i", move, move, dtype=np.float64)
                return move, length, alone[back]
            if in_flight == 1:
                for tree in live_trees:
                    move, length, alone = one(tree)
                    away[here[l]] += move
                    square[here[l]] += length
                    birth[here[l]] += alone
                    seen[here[l]] += 1
                    del move, length, alone
            else:
                with worker_pool(in_flight) as pool:
                    for move, length, alone in bounded_map(pool, in_flight, one, live_trees):
                        away[here[l]] += move
                        square[here[l]] += length
                        birth[here[l]] += alone
                        seen[here[l]] += 1
            del Z, donor, order, back
        seen = np.maximum(seen, 1)
        away /= seen[:, None].astype(np.float32)
        birth /= seen
        agreed = np.einsum("ij,ij->i", away, away, dtype=np.float64)
        differ = np.maximum(square / seen - agreed, 0) * seen / np.maximum(seen - 1, 1)
        if agreed.mean() <= differ.mean() or agreed.mean() >= before:
            break
        before = agreed.mean()
        away *= np.maximum(0, 1 - differ / seen / np.maximum(agreed, 1e-18))[:, None].astype(np.float32)
        for l, look in enumerate(looks):
            look.places += away[here[l]]
            np.maximum(look.birth, birth[here[l]], out=look.birth)
        del away, square, birth, seen, agreed, differ
    # Compute moved magnitude in chunks on looks[0] (zero 303 MB float64 temporary!)
    mv0 = np.empty(len(start0), dtype=np.float64)
    for s0 in range(0, len(start0), 65536):
        s1 = min(s0 + 65536, len(start0))
        d0 = looks[0].places[s0:s1].astype(np.float64) - start0[s0:s1].astype(np.float64)
        mv0[s0:s1] = np.sqrt(np.einsum("ij,ij->i", d0, d0))
    looks[0].moved = mv0


class Forest:
    """The trees of the looks, and more of the same cells, in each of which every donor has another weight. What leaving molecules out does to the place of a cell has nothing to do with what it does
    to others: so in these trees every cell is taken from a look of its own, from each as often. Together they hang less on chance than if a tree saw one look only.
    The more cells a tree sees, the finer it divides them, and how finely populations are divided nobody knows: the logarithm of the number of cells is spread evenly over the trees, from all to FEW.

    here: of every look, which cells of the table it has; order: of the cells of the table, one that hangs on them alone. count: how many trees in all."""

    def __init__(self, looks: list[Look], here: list, order: np.ndarray, count: int, seed: int, threads: int):
        L, N, more = len(looks), len(order), max(count - len(looks), 0)
        self.looks, self.trees, self.of, self.taken = looks, [look.tree for look in looks], list(range(L)), None
        geom_seed = 0
        weights = uneven(more, len(looks[0].n), [geom_seed, 0])
        if L > 1:
            self.taken = np.empty((N, more), dtype=np.int8)          # from which look a cell is taken, in every tree (int8 -> 4x smaller!)
            rng_tk = np.random.default_rng(geom_seed)
            for s0 in range(0, N, 65536):
                s1 = min(s0 + 65536, N)
                self.taken[order[s0:s1]] = (np.argsort(rng_tk.random((s1 - s0, more)), axis=1, kind="stable") % L).astype(np.int8)
            self.rows = [np.arange(N, dtype=np.int32)[one] for one in here]
            self.number = np.full((L, N), -1, dtype=np.int32)
            for number, rows in zip(self.number, self.rows):
                number[rows] = np.arange(len(rows), dtype=np.int32)
        for l, look in enumerate(looks):
            some, own = np.arange(l, more, L), len(look.places)
            cells = np.round(own * min(FEW / own, 1.0) ** (GOLDEN * (some + 1) % 1)).astype(np.int64)
            for s in range(0, len(some), step := max(AT_ONCE // look.places.size, 1) if L > 1 else max(AT_ONCE // max(len(look.places), 1), 1)):
                self.trees += look.plant(weights[some[s:s + step]], None if L == 1 else np.stack([self._seen(l, t) for t in some[s:s + step]]), threads, cells[s:s + step], phase=s)
            self.of += [l] * len(some)

    def _seen(self, l: int, t: int) -> np.ndarray:
        """Places of the cells of look l in tree t of those that take every cell from a look of its own: from l itself where the other one has left it out."""
        rows, base = self.rows[l], self.looks[l]
        out, taken = base.places.copy(), self.taken[rows, t]
        for j, look in enumerate(self.looks):
            at = np.flatnonzero((taken == j) & (self.number[j, rows] >= 0))
            out[at] = look.places[self.number[j, rows[at]]] + (look.origin - base.origin).astype(np.float32)
        return out

    def spread_out(self, k: int, values: np.ndarray, torch_dev=None) -> np.ndarray:
        """Values of the leaves of tree k (leaves x columns) seen from every cell of its look, by its memberships."""
        L, l = len(self.looks), self.of[k]
        look = self.looks[l]
        places, out = look.places if k < L or L == 1 else self._seen(l, l + L * self.of[L:k].count(l)), np.empty((len(look.order), values.shape[1]))
        label = None if look.label is None else look.label[look.order]
        out[look.order] = self.trees[k].spread_out(places[look.order], values, torch_dev=torch_dev, label=label)          # in this order: the same to the last digit, whatever the order of the table
        return out
