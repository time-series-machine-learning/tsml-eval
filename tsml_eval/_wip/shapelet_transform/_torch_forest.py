"""SimpleRotationForest grown on a PyTorch device, many trees at once.

Trees grow a level at a time, all nodes of all trees in a batch together. The splits are
exact, as on the CPU: for each candidate feature the cases are sorted by node and value,
and the Gini gain of every cut follows from running sums. No binning, and no table with a
row per class and node.

The rotations are the CPU forest's for the same seed, up to the sign of an axis. The
features tried at each node come from another random stream, so the trees differ from the
CPU forest's as they would with another seed. Arithmetic is float32.
"""

import numpy as np
from sklearn.preprocessing import LabelEncoder

from ._simple_rotation_forest import FEATURE_THRESHOLD, SimpleRotationForest, _seed

# Candidate values (cases times features) scored at once. Each needs about 150 bytes.
MAX_VALUES = 2**25


def _order_bits(torch, v):
    """Integers below 2**32 in the order of the float32 values."""
    bits = v.view(torch.int32)
    bits = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    return bits.to(torch.int64) + 2**31


def best_splits(
    torch, values, node, labels, sizes, n_classes, min_leaf, first_column=False
):
    """The best Gini split of every node over the columns of ``values``.

    ``values`` is (rows, features) float32. ``node`` numbers the rows' nodes from 0, and
    ``sizes`` has their row counts. Returns score, column and threshold per node, with
    score -1 where no column can be split. With ``first_column`` a node uses only the
    first column that it can split.
    """
    rows, width = values.shape
    n_nodes = len(sizes)
    device = values.device
    # One sort: by column, then node, then value.
    v = values.T.reshape(-1)
    group = (
        torch.arange(width, device=device)[:, None] * n_nodes + node[None, :]
    ).reshape(-1)
    order = torch.sort((group << 32) + _order_bits(torch, v)).indices
    v, group = v[order], group[order]
    label = labels[order % rows]
    # How many rows of its class precede each row in its group, and the class total.
    keys = group * n_classes + label
    keys, by_class = torch.sort(keys, stable=True)
    _, inverse, counts = torch.unique_consecutive(
        keys, return_inverse=True, return_counts=True
    )
    first = torch.cumsum(counts, 0) - counts
    before = torch.empty_like(keys)
    before[by_class] = torch.arange(len(keys), device=device) - first[inverse]
    total = torch.empty_like(keys)
    total[by_class] = counts[inverse]
    del keys, by_class, inverse, first, counts
    # Sums of squared class counts left and right of the cut after each row.
    size = sizes.repeat(width)
    start = torch.cumsum(size, 0) - size
    left = _running(torch, 2 * before + 1, start, group)
    cross = _running(torch, total, start, group)
    right = left[start + size - 1][group] - 2 * cross + left
    n_left = torch.arange(len(v), device=device) - start[group] + 1
    n_right = size[group] - n_left
    del before, total, cross
    ahead = torch.cat((v[1:], v[-1:]))
    valid = (
        (n_right >= min_leaf)
        & (n_left >= min_leaf)
        & (ahead > v + FEATURE_THRESHOLD)
    )
    owner = group % n_nodes
    if first_column:
        column = torch.where(valid, group // n_nodes, width)
        usable = torch.full((n_nodes,), width, dtype=torch.int64, device=device)
        usable.scatter_reduce_(0, owner, column, "amin")
        valid &= column == usable[owner]
    score = left.double() / n_left + right.double() / n_right.clamp(min=1)
    score.masked_fill_(~valid, -1.0)
    # The best cut of each node: the first of the highest scores.
    best = torch.full((n_nodes,), -1.0, dtype=torch.float64, device=device)
    best.scatter_reduce_(0, owner, score, "amax")
    at = torch.arange(len(v), device=device)
    at.masked_fill_(score < best[owner], len(v))
    cut = torch.full((n_nodes,), len(v), dtype=torch.int64, device=device)
    cut.scatter_reduce_(0, owner, at, "amin")
    low, high = v[cut], ahead[cut]
    middle = 0.5 * (low + high)
    return best, group[cut] // n_nodes, torch.where(middle >= high, low, middle)


def _running(torch, x, start, group):
    """Cumulative sums that restart at each group."""
    x = torch.cumsum(x, 0)
    offset = torch.where(start > 0, x[(start - 1).clamp(min=0)], 0)
    return x - offset[group]


class TorchRotationForest(SimpleRotationForest):
    """SimpleRotationForest on ``device``, with sampling="tree".

    Parameters are SimpleRotationForest's, and

    device : str, default="cuda"
        PyTorch device.
    max_values : int, default=MAX_VALUES
        Candidate values scored at once. It bounds the working memory beyond the
        features. The random streams follow the batches of trees, so it can change the
        forest, as another seed would.

    ``estimators_`` holds, per tree: the input features and weights of each node's split,
    its threshold, its left child (the right one is next; -1 for a leaf) and its row in
    the table of leaf class distributions, then that table.
    """

    def __init__(
        self,
        n_estimators=200,
        group_size=3,
        sample_fraction=0.5,
        sampling="tree",
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=None,
        n_jobs=1,
        device="cuda",
        max_values=MAX_VALUES,
    ):
        super().__init__(
            n_estimators=n_estimators,
            group_size=group_size,
            sample_fraction=sample_fraction,
            sampling=sampling,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.device = device
        self.max_values = max_values

    def _load(self, X):
        """Scaled informative features, (cases, features), on the device."""
        import torch

        keep = np.flatnonzero(self.keep_)
        out = torch.empty((len(X), len(keep)), dtype=torch.float32, device=self.device)
        step = max(1, self.max_values // max(1, X.shape[1]))
        for s in range(0, len(X), step):
            block = (X[s : s + step][:, keep] - self.min_) / self.range_
            out[s : s + step] = torch.as_tensor(block, dtype=torch.float32)
        return out

    def _fit(self, X, y, oob):
        import torch

        if self.sampling != "tree":
            raise ValueError("The torch forest supports only sampling='tree'")
        X = np.asarray(X)
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2D array")
        encoder = LabelEncoder()
        codes = encoder.fit_transform(np.asarray(y)).astype(np.int64)
        if len(codes) != len(X):
            raise ValueError("X and y have different numbers of cases")
        self.classes_ = encoder.classes_
        self.n_features_in_ = X.shape[1]
        n, k = len(X), len(self.classes_)
        low, high = X.min(axis=0), X.max(axis=0)
        self.keep_ = high > low
        self.min_ = low[self.keep_]
        self.range_ = (high - low)[self.keep_]
        p = int(self.keep_.sum())
        max_features = self._check_params(max(1, p))
        self.estimators_ = []
        self._constant_ = None
        if k == 1 or p == 0:
            self._constant_ = np.bincount(codes, minlength=k) / n
            return np.tile(self._constant_, (n, 1)) if oob else None
        entropy = _seed(self.random_state)
        X = self._load(X)
        labels = torch.as_tensor(codes, device=self.device)
        votes = torch.zeros((n, k), dtype=torch.float64, device=self.device)
        seen = torch.zeros(n, dtype=torch.float64, device=self.device)
        children = np.random.SeedSequence(entropy).spawn(self.n_estimators)
        per_tree = n * min(max_features, p) * (2 if oob else 1)
        wave = max(1, self.max_values // per_tree)
        for s in range(0, len(children), wave):
            inputs, weights, rows, table, left_out = [], [], [], [], []
            seeds = [child.spawn(3) for child in children[s : s + wave]]
            for t, (rotation, _, boot) in enumerate(seeds):
                i, w = self._rotation(X, np.random.default_rng(rotation))
                inputs.append(i)
                weights.append(w)
                rows.append(np.arange(n))
                table.append(t)
                if oob:
                    drawn = np.random.default_rng(boot).integers(0, n, n)
                    out = np.ones(n, dtype=bool)
                    out[drawn] = False
                    rows.append(drawn)
                    table.append(t)
                    left_out.append(np.flatnonzero(out))
            generator = torch.Generator(self.device)
            generator.manual_seed(int(seeds[0][1].generate_state(1)[0]))
            trees = self._grow(
                X,
                labels,
                torch.stack(inputs),
                torch.stack(weights),
                rows,
                table,
                k,
                min(max_features, p),
                generator,
            )
            self.estimators_ += trees[:: 2 if oob else 1]
            if oob:
                self._vote_oob(X, trees[1::2], left_out, votes, seen)
        if not oob:
            return None
        # A case no bootstrap left out (vanishingly rare) gets uniform probabilities.
        probs = votes / seen.clamp(min=1)[:, None]
        probs[seen == 0] = 1.0 / k
        return probs.cpu().numpy()

    def _rotation(self, X, rng):
        """_sparse_rotation of _rotation(sampling="tree"), with the same draws."""
        import torch

        n, p = X.shape
        width = self.group_size
        size = min(n, max(2, int(self.sample_fraction * n)))
        chosen = rng.choice(n, size=size, replace=False)
        perm = rng.permutation(p)
        chosen = torch.as_tensor(chosen, device=X.device)
        inputs = torch.zeros((p, width), dtype=torch.int64, device=X.device)
        weights = torch.zeros((p, width), dtype=torch.float32, device=X.device)
        done = p // width * width
        parts = [(0, perm[:done].reshape(-1, width))]
        if done < p:
            parts.append((done, perm[done:][None]))
        for first, groups in parts:
            g = groups.shape[1]
            step = max(1, self.max_values // (n * g))
            for s in range(0, len(groups), step):
                block = torch.as_tensor(groups[s : s + step], device=X.device)
                x = X.index_select(1, block.reshape(-1)).index_select(0, chosen)
                x = x.reshape(size, -1, g).transpose(0, 1).double()
                x = x - x.mean(1, keepdim=True)
                axes = np.linalg.eigh((x.transpose(1, 2) @ x).cpu().numpy())[1]
                axes = torch.as_tensor(axes, dtype=torch.float32, device=X.device)
                at = slice(first + s * g, first + s * g + block.numel())
                inputs[at, :g] = block.repeat_interleave(g, dim=0)
                weights[at, :g] = axes.transpose(1, 2).reshape(-1, g)
        return inputs, weights

    def _grow(self, X, labels, inputs, weights, rows, table, k, mf, generator):
        """Trees on ``rows``, tree t with the rotation inputs[table[t]]."""
        import torch

        device, p = X.device, X.shape[1]
        n_trees = len(rows)
        lengths = torch.as_tensor([len(r) for r in rows], device=device)
        cases = torch.as_tensor(np.concatenate(rows), device=device)
        node = torch.repeat_interleave(torch.arange(n_trees, device=device), lengths)
        table = torch.as_tensor(table, device=device)
        # Per open node: its tree, its id in the tree and whether no feature splits it.
        tree = torch.arange(n_trees, device=device)
        name = torch.zeros(n_trees, dtype=torch.int64, device=device)
        stuck = torch.zeros(n_trees, dtype=torch.bool, device=device)
        n_nodes = torch.ones(n_trees, dtype=torch.int64, device=device)
        splits, leaves = [], []
        while len(tree):
            count = torch.bincount(node * k + labels[cases], minlength=len(tree) * k)
            count = count.reshape(-1, k)
            sizes = count.sum(1)
            closed = (count.amax(1) == sizes) | (sizes < 2 * self.min_samples_leaf)
            closed |= stuck
            if closed.any():
                share = count[closed] / sizes[closed, None]
                leaves.append((tree[closed], name[closed], share.float()))
                keep = ~closed
                tree, name, sizes = (a[keep] for a in (tree, name, sizes))
                rank = torch.cumsum(keep, 0) - 1
                here = keep[node]
                cases, node = cases[here], rank[node[here]]
                if not len(tree):
                    break
            # Each node tries mf neighbours in its tree's new random order of features,
            # a uniform draw without replacement.
            perm = torch.rand((n_trees, p), generator=generator, device=device)
            perm = perm.argsort(1)
            place = torch.randint(p, (len(tree), 1), generator=generator, device=device)
            place = (place + torch.arange(mf, device=device)) % p
            features = perm[tree[:, None], place]
            best = torch.full((len(tree),), -1.0, dtype=torch.float64, device=device)
            chosen = torch.zeros(len(tree), dtype=torch.int64, device=device)
            cutoff = torch.zeros(len(tree), dtype=torch.float32, device=device)
            which = table[tree]
            y = labels[cases]

            def search(ids, rows, owner, counts, features, first):
                """Improve on best for the nodes ids, whose rows belong to owner."""
                step = max(1, self.max_values // len(rows))
                if first:
                    step = min(step, max(mf, 64))
                for s in range(0, features.shape[1], step):
                    f = features[:, s : s + step]
                    at = (which[ids][:, None], f)
                    v = self._values(X, cases[rows], owner, inputs[at], weights[at])
                    found = best_splits(
                        torch, v, owner, y[rows], counts, k, self.min_samples_leaf, first
                    )
                    better = found[0] > best[ids]
                    if first:
                        better &= best[ids] < 0
                    mine = ids[better]
                    best[mine] = found[0][better]
                    chosen[mine] = f.gather(1, found[1][:, None])[better, 0]
                    cutoff[mine] = found[2][better]
                    if first and (best[ids] >= 0).all():
                        break

            everything = torch.arange(len(cases), device=device)
            nodes = torch.arange(len(tree), device=device)
            search(nodes, everything, node, sizes, features, False)
            # As on the CPU, a node whose features were all constant goes on through
            # the others in order and takes the first one that varies.
            bare = best < 0
            if mf < p and bare.any():
                ids = nodes[bare]
                rows_left = everything[bare[node]]
                owner = (torch.cumsum(bare, 0) - 1)[node[rows_left]]
                rest = place[bare, :1] + torch.arange(mf, p, device=device)
                rest = perm[tree[bare][:, None], rest % p]
                search(ids, rows_left, owner, sizes[bare], rest, True)
            split = best >= 0
            # New ids: pairs of children, numbered in order within each tree.
            nth = torch.cumsum(split, 0) - 1
            made = torch.bincount(tree[split], minlength=n_trees)
            skipped = torch.cumsum(made, 0) - made
            child = n_nodes[tree] + 2 * (nth - skipped[tree])
            n_nodes = n_nodes + 2 * made
            i, w = inputs[which, chosen], weights[which, chosen]
            splits.append(
                tuple(a[split] for a in (tree, name, i, w, cutoff, child))
            )
            v = self._values(X, cases, node, i[:, None], w[:, None])[:, 0]
            right = (v > cutoff[node]).long()
            # Split nodes give way to two children. The others close as leaves next.
            width = torch.where(split, 2, 1)
            offset = torch.cumsum(width, 0) - width
            node = offset[node] + torch.where(split[node], right, 0)
            new_name = torch.repeat_interleave(torch.where(split, child, name), width)
            new_name[offset[split] + 1] += 1
            tree = torch.repeat_interleave(tree, width)
            name, stuck = new_name, torch.repeat_interleave(~split, width)
        return self._collect(splits, leaves, n_nodes, inputs.shape[2], k)

    @staticmethod
    def _values(X, cases, node, inputs, weights):
        """Rotated features (cases, features), from each node's inputs and weights."""
        base = cases[:, None] * X.shape[1]
        flat = X.reshape(-1)
        out = 0
        for a in range(inputs.shape[2]):
            out = out + weights[..., a][node] * flat[base + inputs[..., a][node]]
        return out

    @staticmethod
    def _collect(splits, leaves, n_nodes, width, k):
        """Per-tree arrays on the CPU from the levels' splits and leaves."""
        sizes = n_nodes.cpu().numpy()
        first = np.cumsum(sizes) - sizes
        total = int(sizes.sum())

        def join(parts, column, shape, dtype):
            if not parts:
                return np.zeros((0, *shape), dtype)
            return np.concatenate([p[column].cpu().numpy() for p in parts])

        inputs = np.zeros((total, width), np.int32)
        weights = np.zeros((total, width), np.float32)
        threshold = np.zeros(total, np.float32)
        left = np.full(total, -1, np.int32)
        leaf = np.full(total, -1, np.int32)
        at = first[join(splits, 0, (), np.int64)] + join(splits, 1, (), np.int64)
        inputs[at] = join(splits, 2, (width,), np.int64)
        weights[at] = join(splits, 3, (width,), np.float32)
        threshold[at] = join(splits, 4, (), np.float32)
        left[at] = join(splits, 5, (), np.int64)
        owner = join(leaves, 0, (), np.int64)
        name, share = join(leaves, 1, (), np.int64), join(leaves, 2, (k,), np.float32)
        trees = []
        order = np.argsort(owner, kind="stable")
        ends = np.searchsorted(owner[order], np.arange(len(sizes) + 1))
        for t in range(len(sizes)):
            mine = order[ends[t] : ends[t + 1]]
            leaf[first[t] + name[mine]] = np.arange(len(mine))
            s = slice(first[t], first[t] + sizes[t])
            arrays = (a[s].copy() for a in (inputs, weights, threshold, left, leaf))
            trees.append((*arrays, share[mine]))
        return trees

    @staticmethod
    def _pack_trees(trees, device):
        """Pack per-tree CPU arrays into one set of tensors on ``device``."""
        import torch

        node_sizes = np.array([len(t[0]) for t in trees], dtype=np.int64)
        leaf_sizes = np.array([len(t[5]) for t in trees], dtype=np.int64)
        node_off = np.cumsum(node_sizes) - node_sizes
        leaf_off = np.cumsum(leaf_sizes) - leaf_sizes
        inputs = np.concatenate([t[0] for t in trees])
        weights = np.concatenate([t[1] for t in trees])
        threshold = np.concatenate([t[2] for t in trees])
        left = np.concatenate(
            [np.where(t[3] >= 0, t[3] + off, -1) for t, off in zip(trees, node_off)]
        )
        leaf = np.concatenate(
            [np.where(t[4] >= 0, t[4] + off, -1) for t, off in zip(trees, leaf_off)]
        )
        share = np.concatenate([t[5] for t in trees])
        return (
            torch.as_tensor(node_off, dtype=torch.int64, device=device),
            torch.as_tensor(inputs, dtype=torch.int64, device=device),
            torch.as_tensor(weights, dtype=torch.float32, device=device),
            torch.as_tensor(threshold, dtype=torch.float32, device=device),
            torch.as_tensor(left, dtype=torch.int64, device=device),
            torch.as_tensor(leaf, dtype=torch.int64, device=device),
            torch.as_tensor(share, dtype=torch.float32, device=device),
        )

    def _vote_batch(self, X, cases, roots, packed):
        """Leaf class distributions for each (cases[i], roots[i]) pair."""
        import torch

        _, inputs, weights, threshold, left, leaf, share = packed
        node = roots.clone()
        active = torch.arange(len(cases), device=X.device)
        while True:
            active = active[left[node[active]] >= 0]
            if not len(active):
                break
            here = node[active]
            v = self._values(
                X, cases[active], here, inputs[:, None], weights[:, None]
            )[:, 0]
            node[active] = left[here] + (v > threshold[here]).long()
        return share[leaf[node]]

    def _vote_oob(self, X, trees, left_out, votes, seen):
        """Add each OOB tree's votes on its left-out cases, in tree order."""
        import torch

        k = votes.shape[1]
        budget = max(1, self.max_values // max(4, k))
        start = 0
        while start < len(trees):
            end = start
            total = 0
            while end < len(trees) and (
                end == start or total + len(left_out[end]) <= budget
            ):
                total += len(left_out[end])
                end += 1
            parts = left_out[start:end]
            lengths = [len(c) for c in parts]
            if total:
                packed = self._pack_trees(trees[start:end], X.device)
                cases = torch.as_tensor(
                    np.concatenate(parts), dtype=torch.int64, device=X.device
                )
                roots = torch.repeat_interleave(
                    packed[0],
                    torch.as_tensor(lengths, dtype=torch.int64, device=X.device),
                )
                vals = self._vote_batch(X, cases, roots, packed)
                pos = 0
                for c_len in lengths:
                    if c_len:
                        cs = cases[pos : pos + c_len]
                        votes[cs] += vals[pos : pos + c_len].to(votes.dtype)
                        seen[cs] += 1
                        pos += c_len
            start = end

    def _vote(self, X, cases, tree, out):
        """Add the leaf class distribution of X[cases[i]] to out[cases[i]]."""
        import torch

        packed = self._pack_trees([tree], X.device)
        roots = torch.zeros(len(cases), dtype=torch.int64, device=X.device)
        out.index_add_(0, cases, self._vote_batch(X, cases, roots, packed).to(out.dtype))

    def predict_proba(self, X):
        """Mean of the trees' leaf class distributions."""
        import torch

        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D input with {self.n_features_in_} features")
        if self._constant_ is not None:
            return np.tile(self._constant_, (len(X), 1))
        n_classes = len(self.classes_)
        out = np.empty((len(X), n_classes))
        if not len(X):
            return out
        n_trees = len(self.estimators_)
        packed = self._pack_trees(self.estimators_, self.device)
        step = max(
            1,
            min(
                8 * self.max_values // max(1, X.shape[1]),
                self.max_values // max(1, n_trees * max(4, n_classes)),
            ),
        )
        for s in range(0, len(X), step):
            block = self._load(X[s : s + step])
            n_cases = len(block)
            cases = torch.arange(n_cases, device=self.device).repeat_interleave(n_trees)
            roots = packed[0].repeat(n_cases)
            vals = self._vote_batch(block, cases, roots, packed)
            probs = vals.reshape(n_cases, n_trees, n_classes).double().mean(1)
            out[s : s + step] = probs.cpu().numpy()
        return out
