"""Independent MLP fits. No feature ranking sees validation or test labels."""
import hashlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
D, CLASSES, HIDDEN = 64, 10, 32
EPOCHS, BATCH, RATE = 8, 256, 0.01


def read_data(part):
    filename = {"train": "optdigits.tra", "test": "optdigits.tes"}[part]
    path = DATA / filename
    hashes = {name: digest for digest, name in
              (row.split() for row in (DATA / "SHA256SUMS").read_text().splitlines())}
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[filename]:
        raise ValueError(f"Data checksum mismatch: {filename}")
    data = np.loadtxt(path, delimiter=",", dtype=np.int16)
    return data[:, :D].astype(np.float64) / 16.0, data[:, D].astype(int)


def split(y, seed):
    rng = np.random.default_rng([seed, 1])
    train, val = [], []
    for label in range(CLASSES):
        indices = rng.permutation(np.flatnonzero(y == label))
        size = round(0.2 * len(indices))
        train.extend(indices[size:])
        val.extend(indices[:size])
    return np.array(train), np.array(val)


def anova(x, y, k):
    # The degrees-of-freedom ratio is identical across columns.
    mean = x.mean(axis=0)
    between, within = np.zeros(D), np.zeros(D)
    for label in range(CLASSES):
        group = x[y == label]
        center = group.mean(axis=0)
        between += len(group) * (center - mean) ** 2
        within += ((group - center) ** 2).sum(axis=0)
    ratio = between / np.maximum(within, 1e-12)
    return np.sort(np.argsort(-ratio, kind="stable")[:k])


class Evaluator:
    """Reuse random numbers across subsets, never learned parameters."""

    def __init__(self, x, y, seed):
        rng = np.random.default_rng([seed, 2])
        self.x, self.targets = x, np.eye(CLASSES)[y]
        self.first = rng.standard_normal((D, HIDDEN))
        self.last = rng.standard_normal((HIDDEN, CLASSES)) * np.sqrt(2 / HIDDEN)
        self.orders = [rng.permutation(len(y)) for _ in range(EPOCHS)]

    def fit(self, features):
        x = np.ascontiguousarray(self.x[:, features])
        params = [self.first[features] * np.sqrt(2 / len(features)),
                  np.zeros(HIDDEN), self.last.copy(), np.zeros(CLASSES)]
        w, b, v, c = params
        m = [np.zeros_like(p) for p in params]
        s = [np.zeros_like(p) for p in params]
        step = 0
        for order in self.orders:
            for start in range(0, len(x), BATCH):
                step += 1
                idx = order[start:start + BATCH]
                z = x[idx]
                h = np.maximum(z @ w + b, 0)
                logits = h @ v + c
                prob = np.exp(logits - logits.max(axis=1, keepdims=True))
                prob /= prob.sum(axis=1, keepdims=True)
                # Softmax cross-entropy gradient, then backpropagate through ReLU.
                d = (prob - self.targets[idx]) / len(idx)
                dh = (d @ v.T) * (h > 0)
                grads = [z.T @ dh, dh.sum(axis=0), h.T @ d, d.sum(axis=0)]
                for p, a, q, grad in zip(params, m, s, grads):
                    a *= 0.9
                    a += 0.1 * grad
                    q *= 0.999
                    q += 0.001 * grad ** 2
                    p -= RATE * (a / (1 - 0.9 ** step)) / (np.sqrt(q / (1 - 0.999 ** step)) + 1e-8)
        return params


def predict(params, x, features):
    w, b, v, c = params
    return (np.maximum(x[:, features] @ w + b, 0) @ v + c).argmax(axis=1)
