"""Binary ReLU classifier for the synthetic feature-selection experiment."""
import numpy as np

D, HIDDEN = 64, 32
EPOCHS, BATCH, RATE = 8, 256, 0.01


class BinaryMLP:
    """Share initial draws and example orders across masks, never fitted weights."""

    def __init__(self, x, y, seed):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        if self.x.shape != (self.y.size, D) or self.y.ndim != 1 or not self.y.size:
            raise ValueError("Expected nonempty X of shape (n, 64) and y of shape (n,)")
        if not np.isin(self.y, (0, 1)).all():
            raise ValueError("Expected binary labels")
        rng = np.random.default_rng([seed, 2])
        self.first = rng.standard_normal((D, HIDDEN))
        self.last = rng.standard_normal((HIDDEN, 1)) * np.sqrt(2 / HIDDEN)
        self.orders = [rng.permutation(len(self.y)) for _ in range(EPOCHS)]

    def fit(self, mask):
        """Train from scratch with binary cross-entropy and Adam."""
        mask = np.asarray(mask)
        if (mask.ndim != 1 or not mask.size or mask.dtype.kind not in "iu"
                or mask.min() < 0 or mask.max() >= D or np.unique(mask).size != mask.size):
            raise ValueError("Expected distinct feature indices in [0, 64)")
        x = np.ascontiguousarray(self.x[:, mask])
        params = (self.first[mask] * np.sqrt(2 / mask.size), np.zeros(HIDDEN),
                  self.last.copy(), np.zeros(1))
        w, b, v, c = params
        first_moment = [np.zeros_like(p) for p in params]
        second_moment = [np.zeros_like(p) for p in params]
        step = 0
        for order in self.orders:
            for start in range(0, len(x), BATCH):
                step += 1
                idx = order[start:start + BATCH]
                z = x[idx]
                h = np.maximum(z @ w + b, 0)
                logits = h @ v + c
                # sigmoid(t) = (1 + tanh(t/2))/2 avoids exponential overflow.
                prob = 0.5 * (1 + np.tanh(0.5 * logits))
                d = (prob - self.y[idx, None]) / len(idx)
                dh = (d @ v.T) * (h > 0)
                grads = (z.T @ dh, dh.sum(axis=0), h.T @ d, d.sum(axis=0))
                for p, m, s, grad in zip(params, first_moment, second_moment, grads):
                    m *= 0.9
                    m += 0.1 * grad
                    s *= 0.999
                    s += 0.001 * grad ** 2
                    p -= RATE * (m / (1 - 0.9 ** step)) / (np.sqrt(s / (1 - 0.999 ** step)) + 1e-8)
        return params


def predict(params, x, mask):
    """Threshold the logit at zero, equivalent to a probability cutoff of 0.5."""
    w, b, v, c = params
    h = np.maximum(np.asarray(x, dtype=np.float64)[:, mask] @ w + b, 0)
    return ((h @ v + c).ravel() >= 0).astype(int)
