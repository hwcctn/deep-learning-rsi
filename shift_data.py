"""Nested validation samples and deterministic per-task candidate scoring."""
import quota as q
import numpy as np

SIZES = (128, 512, 1024)
FLIPS = (0, 20)
CONDITIONS = tuple((n, f) for n in SIZES for f in FLIPS)


def validation(seed, task):
    """Extend the original 512-row validation stream without changing its prefix."""
    size = max(SIZES)
    rng = np.random.default_rng([seed, q.STREAMS["val"]])
    x = 2.0 * rng.integers(0, 2, (size, q.D), dtype=np.int8) - 1.0
    cols = q.targets(seed, task)
    if task == "xor":
        clean = x[:, cols[0]] != x[:, cols[1]]
    else:
        clean = x[:, cols].sum(axis=1) > 0
    # One draw per row, shared across tasks and every query for this seed.
    draws = np.random.default_rng([seed, 15]).random(size)
    labels = {(n, f): (clean[:n] ^ (draws[:n] < f / 100)).astype(int)
              for n, f in CONDITIONS}
    return x, labels


class Scorer:
    """Cache predictions for ordered masks within this seed and task only."""

    def __init__(self, seed, task):
        self._model = q.BinaryMLP(*q.data(seed, task, "train"), seed)
        self._x, self._labels = validation(seed, task)
        self._predictions = {}
        self.fits = 0
        self.queries = 0

    def score(self, mask, n, flip_pct):
        if (n, flip_pct) not in self._labels:
            raise ValueError("Unknown validation condition")
        indices = np.asarray(mask)
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise ValueError("Expected a vector of integer feature indices")
        key = tuple(indices.tolist())
        if key not in self._predictions:
            params = self._model.fit(indices)
            self._predictions[key] = q.predict(params, self._x, indices).astype(np.uint8)
            self.fits += 1
        self.queries += 1
        labels = self._labels[n, flip_pct]
        return int(np.count_nonzero(self._predictions[key][:len(labels)] == labels))
