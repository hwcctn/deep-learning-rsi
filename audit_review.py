"""Recompute validation scores from packed predictions and replay each decision."""
import argparse
from fractions import Fraction
from pathlib import Path
from statistics import mean, median, stdev

import review as x
from review import q, np
from audit_shift import equal, logs, read, require, tasks


def decode(rec, seed, task):
    require((rec["seed"], rec["task"]) == (seed, task), "Prediction order")
    cache = {}
    for mask, bits in rec["predictions"]:
        key = tuple(mask)
        require(len(bits) == x.N//4 and key not in cache, "Duplicate mask or bad vector")
        data = np.frombuffer(bytes.fromhex(bits), dtype=np.uint8)
        cache[key] = np.unpackbits(data, bitorder="big")
        require(len(cache[key]) == x.N, "Prediction length")
    return cache


def reconstruct(method, flip, noisy, ids, truth):
    # Independent implementation of the threshold and review restrictions.
    n = {"raw": 0, "repair64": 64, "adjust16": 16, "adjust64": 64,
         "both64": 64, "known": 0}[method]
    errors = [i for i in ids[:n] if noisy[i] != truth[i]]
    wrong = len(errors)
    rate = Fraction(min(wrong, n//2), n) if n else Fraction(0)
    scored = noisy.copy()
    corrected = 0
    if method in ("repair64", "both64"):
        scored[errors] ^= 1
        corrected = wrong
    if method in ("repair64", "raw"):
        rate = Fraction(0)
    elif method == "both64":
        rate *= Fraction(7, 8)
    elif method == "known":
        rate = Fraction(flip, 100)
    threshold = int(365*(1-rate) + 147*rate)
    return scored, threshold, [n, wrong, corrected]


def verify(folder):
    require(x.N == 512 and len(set(x.SEEDS)) == len(x.SEEDS), "Invalid setup")
    x.check_search(folder)
    require(q.load(folder, "evaluation.json") == q.hashes(folder, ("manifest.json", "summary.csv")),
            "Changed test scores or search manifest")
    choices = q.load(folder, "choices.json")
    stats = read(folder, "rounds.csv", x.ROUNDS)
    checks = read(folder, "checks.csv", x.CHECKS)
    costs = read(folder, "cost.csv", x.shift.COST)
    rows = read(folder, "summary.csv", x.SUMMARY)
    jobs = tasks(x.SEEDS)
    total = len(jobs)*len(x.FLIPS)*len(x.METHODS)
    require(len(choices) == len(checks) == len(rows) == total and
            len(stats) == total*q.ROUNDS and len(costs) == len(jobs), "Missing records")
    streams = {m: logs(folder, m) for m in ("predictions", "reviews", *x.METHODS)}
    k = 0
    for i, (seed, task) in enumerate(jobs):
        cache = decode(next(streams["predictions"]), seed, task)
        seen, tests = set(), {}
        truth = q.data(seed, task, "val")[1]
        draws = np.random.default_rng([seed, 15]).random(x.N)
        ids = np.random.default_rng([seed, 16]).permutation(x.N)[:64]
        queries = 0
        first = None
        for f in x.FLIPS:
            noisy = np.where(draws < f/100, 1-truth, truth)
            review = next(streams["reviews"])
            require(review == dict(seed=seed, task=task, flip_pct=f, rows=ids.tolist(),
                                   observed=noisy[ids].tolist(), verified=truth[ids].tolist()),
                    "Review sample or verified labels changed")
            clean_control = None
            for m in x.METHODS:
                labels, limit, checked = reconstruct(m, f, noisy, ids, truth)
                key = [seed, task, f, m, limit]
                equal(checks[k], key+checked, "Review counts or threshold")
                rule = dict(field="best", threshold=limit, left=8, right=0)

                def score(mask):
                    nonlocal queries
                    queries += 1
                    name = tuple(mask.tolist())
                    seen.add(name)
                    require(name in cache, "Missing validation predictions")
                    return int(x.N-np.count_nonzero(cache[name] ^ labels))

                trace = list(q.trajectory(seed, "learned", rule, score))
                if first is None:
                    first = trace[0]["masks"]
                require(first == trace[0]["masks"], "Unpaired initialization")
                if not f:
                    if clean_control is None:
                        clean_control = trace
                    require(trace == clean_control, "Noiseless trajectories differ")
                for j, r in enumerate(trace):
                    saved = next(streams[m])
                    require(saved == x.compact(r, task, f, m, limit),
                            f"Replay mismatch {key}, round {j+1}")
                    expected = 4 if not j else (8 if trace[j-1]["best_correct"] <= limit else 0)
                    require(r["quota"] == expected, "Quota decision")
                    equal(stats[k*q.ROUNDS+j], x.round_row(saved), "Round table")
                best = trace[-1]["best_mask"]
                val = trace[-1]["best_correct"]
                slots = sum(r["quota"] for r in trace[1:])
                require(choices[k] == dict(zip(x.KEY, key), mask=best, val_correct=val,
                                           uniform_slots=slots), "Final selection")
                count = int(rows[k]["test_correct"])
                require(0 <= count <= q.SIZES["test"] and
                        tests.setdefault(tuple(best), count) == count, "Invalid test count")
                hit = len(set(best).intersection(q.targets(seed, task)))
                equal(rows[k], key+[val, count, q.SIZES["test"], slots, hit, " ".join(map(str, best))],
                      "Test summary")
                k += 1
        require(seen == set(cache), "Unused prediction record")
        require(queries == len(x.FLIPS)*len(x.METHODS)*q.ROUNDS*q.POPULATION, "Unequal budget")
        equal(costs[i], [seed, task, queries, len(seen), queries-len(seen)], "Training budget")
    require(all(next(it, None) is None for it in streams.values()), "Trailing log entries")
    print(f"Recomputed {len(stats)*q.POPULATION} validation scores and verified {len(stats)} "
          f"rounds and {len(rows)} selections (no training).")
    print({field: sum(int(r[field]) for r in costs) for field in x.shift.COST[2:]})
    return rows


def paired(rows):
    idx = {(int(r["seed"]), r["task"], int(r["flip_pct"]), r["method"]):
           Fraction(100*int(r["test_correct"]), int(r["n_test"])) for r in rows}
    noisy = [f for f in x.FLIPS if f]
    print("Test accuracy (%), equal weight by task:", *x.METHODS)
    for flips in [[f] for f in x.FLIPS]+[noisy]:
        print(flips, *(f"{float(mean(idx[s,t,f,m] for s in x.SEEDS for t in q.TASKS for f in flips)):.6f}"
                       for m in x.METHODS))
    for a, b in (("both64", "repair64"), ("adjust64", "raw"), ("adjust64", "adjust16"),
                 ("both64", "adjust64")):
        def effect(s, task):
            return mean(idx[s, task, f, a]-idx[s, task, f, b] for f in noisy)
        diff = [mean(effect(s, t) for t in q.TASKS) for s in x.SEEDS]
        wins, ties = sum(v > 0 for v in diff), diff.count(0)
        print(f"{a} - {b}: {float(mean(diff)):+.5f} pp, sample SD {stdev(diff):.5f}, "
              f"median {float(median(diff)):+.5f}, W/T/L {wins}/{ties}/{len(diff)-wins-ties}")
        for t in q.TASKS:
            print(f"  {t}: {float(mean(effect(s, t) for s in x.SEEDS)):+.5f} pp")


def show_case(folder, rows, case):
    seed, task, flip = case
    def match(r):
        return (r["seed"], r["task"], r["flip_pct"]) == (seed, task, flip)
    records = list(filter(match, read(folder, "rounds.csv", x.ROUNDS)))
    checks = list(filter(match, read(folder, "checks.csv", x.CHECKS)))
    require(len(checks) == len(x.METHODS), "Unknown seed/task/flip combination")
    for m in ("repair64", "both64"):
        check = next(r for r in checks if r["method"] == m)
        print(m, "wrong / reviewed:", check["wrong"], "/", check["reviewed"],
              "threshold:", check["threshold"])
        print("round | uniform slots | best correct | targets in best")
        for r in records:
            if r["method"] == m:
                print(r["round"], r["quota"], r["best_correct"], r["targets_in_best"], sep=" | ")
        final = next(r for r in rows if match(r) and r["method"] == m)
        print("Test:", final["test_correct"], "/", final["n_test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--case", nargs=3, metavar=("SEED", "TASK", "FLIP"))
    args = parser.parse_args()
    summary = verify(args.folder)
    paired(summary)
    if args.case:
        show_case(args.folder, summary, args.case)
    if args.compare:
        verify(args.compare)
        for name in (*x.FILES, "summary.csv"):
            require(q.digest(args.folder/name) == q.digest(args.compare/name), "Rerun differs: "+name)
        print("Review samples, predictions, search results, costs and test scores match byte for byte.")
