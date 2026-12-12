"""The controller sees candidate masks and validation counts, never test data."""
import numpy as np

from model import D

K, POPULATION, ROUNDS, ELITE = 16, 8, 10, 2
MODES = ("adaptive", "frozen", "shuffled")


def sample(weights, seed, turn):
    # Gumbel top-k is weighted sampling without replacement. A weight is
    # a relative preference, not a marginal inclusion probability.
    rng = np.random.default_rng([seed, 3, turn])
    keys = np.log(weights) + rng.gumbel(size=(POPULATION, D))
    return np.sort(np.argsort(-keys, axis=1, kind="stable")[:, :K], axis=1)


def update(weights, batch, scores, mode, seed, turn):
    if mode not in MODES:
        raise ValueError(mode)
    feedback = np.asarray(scores)
    if mode == "shuffled":
        feedback = np.random.default_rng([seed, 4, turn]).permutation(feedback)
    elite = np.argsort(-feedback, kind="stable")[:ELITE]
    freq = np.bincount(batch[elite].ravel(), minlength=D) / ELITE
    new = np.clip((weights + freq) / 2, 0.02, 0.98)
    if mode == "frozen":
        new = weights.copy()
    return new, feedback, elite


def search(seed, mode, score):
    weights = np.full(D, K / D)
    best, winner = -1, None
    for turn in range(1, ROUNDS + 1):
        batch = sample(weights, seed, turn)
        scores = np.array([score(mask) for mask in batch], dtype=int)
        # Selecting a deployable subset always uses unshuffled validation feedback.
        idx = int(np.argmax(scores))
        if scores[idx] > best:
            best = int(scores[idx])
            winner = batch[idx].tolist()
        new, feedback, elite = update(weights, batch, scores, mode, seed, turn)
        yield dict(seed=seed, mode=mode, round=turn, before=weights.tolist(),
                   masks=batch.tolist(), correct=scores.tolist(),
                   feedback=feedback.tolist(), elite=elite.tolist(),
                   after=new.tolist(), best_correct=best, best_mask=winner)
        weights = new
