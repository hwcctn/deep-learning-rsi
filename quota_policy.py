"""Learn the number of uniform draws from observed one-round gains."""
from itertools import combinations
from operator import index

ACTIONS = (4, 0, 8)
FIELDS = ("best", "overlap")


def features(masks, best):
    """Use only the eight previous proposals and the validation record."""
    groups = [frozenset(mask) for mask in masks]
    if len(groups) != 8:
        raise ValueError("Expected eight candidate masks")
    overlap = sum(len(a & b) for a, b in combinations(groups, 2))
    return {"best": int(best), "overlap": overlap}


def _count(value):
    """Accept integer scalars, including integer types from array libraries."""
    if isinstance(value, bool):
        raise ValueError("Expected a nonnegative integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError("Expected a nonnegative integer") from exc
    if value < 0:
        raise ValueError("Expected a nonnegative integer")
    return value


def _winner(totals):
    # list.index keeps the first maximum in ACTIONS order.
    value = max(totals)
    return ACTIONS[totals.index(value)], value


def fit(rows):
    """Maximize total development gain over constants and all valid stumps."""
    data = []
    for row in rows:
        gains = tuple(_count(value) for value in row["gains"])
        if len(gains) != len(ACTIONS):
            raise ValueError("Expected gains for q=4, 0, 8 in that order")
        data.append((_count(row["best"]), _count(row["overlap"]), gains))
    n = len(data)
    if not n:
        raise ValueError("At least one development state is required")

    totals = [sum(row[2][j] for row in data) for j in range(len(ACTIONS))]
    constant, gain = _winner(totals)
    policy = dict(n=n, field=None, threshold=None, left=constant, right=constant,
                  gain=gain, constant=constant, constant_gain=gain)
    minimum = (n + 9) // 10
    for column, field in enumerate(FIELDS):
        ordered = sorted(data, key=lambda row: row[column])
        left = [0] * len(ACTIONS)
        right = totals.copy()
        # Move one row at a time, but only split after the last tied value.
        for size, row in enumerate(ordered, 1):
            for j, value in enumerate(row[2]):
                left[j] += value
                right[j] -= value
            if size > n - minimum:
                break
            if size < minimum or row[column] == ordered[size][column]:
                continue
            a, ga = _winner(left)
            b, gb = _winner(right)
            if ga + gb > policy["gain"]:
                policy.update(field=field, threshold=row[column], left=a,
                              right=b, gain=ga + gb)
    return policy


def decide(policy, state):
    """Apply a frozen policy without consulting any counterfactual gains."""
    field = policy["field"]
    if field is None or state[field] <= policy["threshold"]:
        return policy["left"]
    return policy["right"]
