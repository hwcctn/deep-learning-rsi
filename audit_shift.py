"""Replay the validation-shift study, then compare a separate full training run."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean, median, stdev

import shift as x
from shift import q


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(folder, name, columns):
    with (folder/name).open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == list(columns), "Columns: "+name)
        return list(rows)


def logs(folder, name):
    with (folder/(name+".jsonl")).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def tasks(seeds):
    return [(s, t) for s in seeds for t in q.TASKS]


def equal(row, expected, note):
    require(list(row.values()) == list(map(str, expected)), note)


class Replay:
    """Use a new cache ledger for each seed/task. Never refit during replay."""

    def __init__(self, seed, task):
        self.seed, self.task = seed, task
        self.queries = 0
        self.cache = {}
        self.first = None

    def check(self, stream, method, n, flip, policy, develop):
        trace = [next(stream) for _ in range(q.ROUNDS)]
        label = f"{self.seed}/{self.task}/{method}/{n}/{flip}"
        values = []
        for j, rec in enumerate(trace):
            vectors = ("uniform_correct", "guided_correct") if j and develop else ("correct",)
            for field in vectors:
                v = rec[field]
                require(len(v) == q.POPULATION and all(type(a) is int and 0 <= a <= n for a in v),
                        "Invalid validation counts "+label)
                values.extend(v)
        it = iter(values)

        def score(mask):
            count = next(it)
            seen = self.cache.setdefault(tuple(mask), {})
            require(seen.setdefault((n, flip), count) == count, "Conflicting score "+label)
            self.queries += 1
            return count

        run = x.trajectory(self.seed, method, policy, score, develop)
        for r, saved in zip(run, trace, strict=True):
            require(x.compact(r, self.task, n, flip, method) == saved,
                    f"Replay mismatch {label} round={r['round']}")
        require(next(it, None) is None, "Unused feedback "+label)
        if self.first is None:
            self.first = trace[0]["masks"]
        require(self.first == trace[0]["masks"], "First candidate pairing "+label)
        return trace

    def cost(self):
        return [self.seed, self.task, self.queries, len(self.cache), self.queries-len(self.cache)]


def training(folder):
    base, final = x.check_learn(folder)
    rules = x.start(base)
    examples = {k: [] for k in rules}
    history = []
    stream = logs(folder, "development")
    costs = read(folder, "dev_cost.csv", x.COST)
    require(len(costs) == len(tasks(x.DEV)), "Development coverage")
    for start in range(0, len(x.DEV), x.BLOCK):
        seeds = x.DEV[start:start+x.BLOCK]
        for i, (s, t) in enumerate(tasks(seeds), start*len(q.TASKS)):
            replay = Replay(s, t)
            for n, f in x.CONDITIONS:
                name = x.environment(n, f)
                trace = replay.check(stream, "refit", n, f, rules[name], True)
                examples[name].extend(q.example(r) for r in trace[1:])
            equal(costs[i], replay.cost(), "Development budget")
        rules = {k: q.fit(v) for k, v in examples.items()}
        history.append(dict(batch=len(history)+1, seeds=list(seeds), rules=rules))
    require(next(stream, None) is None, "Trailing development rows")
    require(q.load(folder, "policies.json") == dict(base=base, history=history),
            "Policy history changed")
    require(rules == final, "Final policy mismatch")
    return base, rules, costs


def verify(folder):
    require(set(x.DEV).isdisjoint(x.HELD), "Split overlap")
    base, rules, dev_cost = training(folder)
    x.check_search(folder)
    require(q.load(folder, "evaluation.json") == q.hashes(folder, ("manifest.json", "summary.csv")),
            "Changed evaluation results")
    choices = q.load(folder, "choices.json")
    table = read(folder, "rounds.csv", x.ROUND)
    summary = read(folder, "summary.csv", x.SUMMARY)
    cost = read(folder, "cost.csv", x.COST)
    jobs = tasks(x.HELD)
    total = len(jobs)*len(x.CONDITIONS)*len(x.METHODS)
    require(len(choices) == len(summary) == total and len(table) == total*q.ROUNDS and
            len(cost) == len(jobs), "Evaluation coverage")
    streams = {m: logs(folder, m) for m in x.METHODS}
    k = 0
    for i, (s, t) in enumerate(jobs):
        replay = Replay(s, t)
        test_counts = {}
        for n, f in x.CONDITIONS:
            trajectories = {}
            for method in x.METHODS:
                policy = x.policy_for(method, base, rules, n, f)
                trace = replay.check(streams[method], method, n, f, policy, False)
                trajectories[method] = [{a: b for a, b in r.items() if a != "method"} for r in trace]
                for j, rec in enumerate(trace):
                    equal(table[k*q.ROUNDS+j], x.round_row(rec), "Round statistics")
                choice = x.choice(trace)
                require(choices[k] == choice, "Wrong saved choice")
                count = int(summary[k]["test_correct"])
                require(0 <= count <= q.SIZES["test"], "Test count out of range")
                require(test_counts.setdefault(tuple(choice["mask"]), count) == count,
                        "Inconsistent test refit")
                equal(summary[k], x.summary_row(choice, count), "Wrong summary")
                k += 1
            if n == q.SIZES["val"]:
                require(trajectories["raw"] == trajectories["rate"], "512 control differs")
        equal(cost[i], replay.cost(), "Transfer budget")
    require(all(next(stream, None) is None for stream in streams.values()), "Trailing log")
    print(f"Verified {len(table)} transfer rounds, {k} scores and all policy updates (no training).")
    for label, rows in (("development", dev_cost), ("transfer", cost)):
        print(label, {field: sum(int(r[field]) for r in rows) for field in x.COST[2:]})
    return summary


def paired(rows):
    index = {(int(r["seed"]), r["task"], int(r["n_val"]), int(r["flip_pct"]), r["method"]):
             Fraction(int(r["test_correct"])*100, int(r["n_test"])) for r in rows}

    def score(s, n, f, method):
        return mean(index[s, t, n, f, method] for t in q.TASKS)

    def delta(a, b, conditions):
        return [mean(score(s, n, f, a)-score(s, n, f, b) for n, f in conditions) for s in x.HELD]

    print("Percent, task-balanced. Methods:", *x.METHODS)
    for n, f in x.CONDITIONS:
        print(n, f, *(f"{float(mean(score(s, n, f, m) for s in x.HELD)):.5f}" for m in x.METHODS))
    for a, b, conditions in [
            ("rate", "raw", [(n, f) for n, f in x.CONDITIONS if n != 512]),
            ("refit", "rate", [(n, f) for n, f in x.CONDITIONS if f == 20])]:
        diff = delta(a, b, conditions)
        wins = sum(v > 0 for v in diff)
        ties = diff.count(0)
        print(f"{a} - {b} {conditions}: {float(mean(diff)):+.5f} pp, "
              f"sample SD {stdev(diff):.5f}, median {float(median(diff)):+.5f}, "
              f"W/T/L={wins}/{ties}/{len(diff)-wins-ties}")
        for task in q.TASKS:
            effect = mean(index[s, task, n, f, a] - index[s, task, n, f, b]
                          for s in x.HELD for n, f in conditions)
            print(f"  {task}: {float(effect):+.5f} pp")
    for task in q.TASKS:
        print(task, "test %", *x.METHODS)
        for n, f in x.CONDITIONS:
            print(n, f, *(f"{float(mean(index[s,task,n,f,m] for s in x.HELD)):.5f}"
                           for m in x.METHODS))


def compare(a, b):
    for name in (*x.LEARN_FILES, *x.SEARCH_FILES, "summary.csv"):
        require(q.digest(a/name) == q.digest(b/name), "Rerun differs: "+name)
    print("All policy, cost, trajectory, selection and evaluation data match byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    paired(verify(args.folder))
    if args.compare:
        verify(args.compare)
        compare(args.folder, args.compare)
