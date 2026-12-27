"""Verify the four updates and all transfer decisions from saved validation counts."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

import quota as q
from quota_policy import fit


def require(ok, where):
    if not ok:
        raise ValueError(where)


def records(folder, name):
    with (folder / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_csv(folder, name, header):
    with (folder / name).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == list(header), f"Wrong columns in {name}")
        return list(reader)


def replay(trace, s, t, mode, policy, training=False):
    context = f"{s}/{t}/{mode}"
    require(len(trace) == q.ROUNDS, context+" budget")
    stream = []
    for i, record in enumerate(trace):
        fields = ("uniform_correct", "guided_correct") if training and i else ("correct",)
        for key in fields:
            scores = record[key]
            require(len(scores) == q.POPULATION and
                    all(type(v) is int and 0 <= v <= q.SIZES["val"] for v in scores),
                    context+" scores")
            stream.extend(scores)
    it = iter(stream)
    replayed = q.trajectory(s, mode, policy, lambda _: next(it), develop=training)
    for rec, saved in zip(replayed, trace, strict=True):
        require(dict(task=t, **rec) == saved, context+f" round {rec['round']}")
    require(next(it, None) is None, context+" unused scores")


def check_learning(folder):
    q.check_learn(folder)
    decisions, policy, history = [], None, []
    dev = records(folder, "development.jsonl")
    pos = 0
    for start in range(0, len(q.DEV), q.BLOCK):
        seeds = q.DEV[start:start+q.BLOCK]
        for s, t, _, _ in q.jobs(seeds, policy, True):
            trace = dev[pos:pos+q.ROUNDS]
            replay(trace, s, t, "learned", policy, True)
            decisions.extend(q.example(rec) for rec in trace[1:])
            pos += q.ROUNDS
        policy = fit(decisions)
        history.append(dict(batch=len(history)+1, seeds=list(seeds), policy=policy))
    require(pos == len(dev), "Unexpected development records")
    require(history == q.load(folder, "policies.json"), "Wrong policy history")
    print(f"Verified {len(dev)} development rounds and {len(history)} policy updates")
    if policy["field"]:
        field, cut = policy["field"], policy["threshold"]
        for side in (True, False):
            for task in q.TASKS:
                branch = [r for r in dev if r["state"] and r["task"] == task and
                          (r["state"][field] <= cut) == side]
                totals = [sum(r["gains"][j] for r in branch) for j in range(len(q.ACTIONS))]
                print(task, field, "<=" if side else ">", cut, "n=", len(branch),
                      "gain by q", dict(zip(q.ACTIONS, totals)))
    return policy


def verify(folder):
    policy = check_learning(folder)
    q.check_search(folder)
    require(q.load(folder, "evaluation.json") == q.hashes(folder, ("manifest.json", "summary.csv")),
            "Evaluation files changed")
    choices = q.load(folder, "choices.json")
    table = read_csv(folder, "rounds.csv", q.COLUMNS)
    summary = read_csv(folder, "summary.csv", q.SUMMARY)
    traces = {m: records(folder, m+".jsonl") for m in q.MODES}
    tasks = [(s, t) for s in q.HELD for t in q.TASKS]
    n = len(tasks)*len(q.MODES)
    require(len(choices) == len(tasks) and len(table) == n*q.ROUNDS and len(summary) == n,
            "Wrong transfer budget")
    require(all(len(log) == len(tasks)*q.ROUNDS for log in traces.values()), "Wrong trace size")
    k = 0
    for i, (s, t) in enumerate(tasks):
        masks = {}
        start = i*q.ROUNDS
        first = traces["fixed4"][start]
        cols = q.targets(s, t)
        for mode in q.MODES:
            trace = traces[mode][start:start+q.ROUNDS]
            replay(trace, s, t, mode, policy)
            require(all(first[key] == trace[0][key] for key in ("masks", "correct", "before")),
                    "Unpaired first round")
            for j, r in enumerate(trace):
                require(list(table[k*q.ROUNDS+j].values()) == list(map(str, q.round_row(r))),
                        f"Round table {s}/{t}/{mode}/{j+1}")
                control = traces["fixed8"][start+j]
                for field in ("masks", "correct"):
                    a = r["quota"]
                    require(r[field][:a] == control[field][:a], f"Uniform prefix {s}/{t}/{mode}")
            mask = trace[-1]["best_mask"]
            masks[mode] = mask
            row = summary[k]
            count = int(row["test_correct"])
            require(0 <= count <= q.SIZES["test"], "Out of range test score")
            slots = sum(r["quota"] for r in trace[1:])
            expected = [s, t, mode, slots, trace[-1]["best_correct"], q.SIZES["val"],
                        count, q.SIZES["test"], " ".join(map(str, cols)), len(set(mask) & set(cols)),
                        " ".join(map(str, mask))]
            require(list(row.values()) == list(map(str, expected)), f"Summary {s}/{t}/{mode}")
            k += 1
        require(choices[i] == dict(seed=s, task=t, masks=masks), f"Choices {s}/{t}")
    print(f"Verified {len(table)} transfer rounds and {len(summary)} refit rows; no retraining")
    return summary


def contrast(values):
    w = sum(x > 0 for x in values)
    t = values.count(0)
    return (f"{mean(values):+.4f} pp, SD {stdev(values):.4f}, "
            f"W/T/L={w}/{t}/{len(values)-w-t}")


def describe(rows):
    index = {(int(r["seed"]), r["task"], r["mode"]): r for r in rows}
    acc = {key: 100*int(r["test_correct"])/int(r["n_test"]) for key, r in index.items()}
    for t in q.TASKS:
        for m in q.MODES:
            group = [index[s, t, m] for s in q.HELD]
            values = [acc[s, t, m] for s in q.HELD]
            slots = mean(int(r["uniform_slots"]) for r in group)
            print(f"{t} {m}: test {mean(values):.4f}%, SD {stdev(values):.4f}, "
                  f"mean uniform slots (rounds 2-10) {slots:.2f}")
        diffs = [acc[s, t, "learned"] - acc[s, t, "fixed4"] for s in q.HELD]
        print(t, "learned - fixed4:", contrast(diffs))
    for base in q.MODES[:-1]:
        diffs = [mean(acc[s, t, "learned"] - acc[s, t, base] for t in q.TASKS) for s in q.HELD]
        print("Seed-paired learned - "+base+":", contrast(diffs))
        if base == "fixed4":
            loo = [mean(diffs[:i]+diffs[i+1:]) for i in range(len(diffs))]
            print(f"Median {median(diffs):+.4f} pp; leave-one-seed-out mean range "
                  f"{min(loo):+.4f} to {max(loo):+.4f} pp")


def compare(a, b):
    for name in (*q.TRAIN_FILES, *q.SEARCH_FILES, "summary.csv"):
        require(q.digest(a / name) == q.digest(b / name), f"Mismatch: {name}")
    print("Development, policy, transfer and test data match byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    describe(verify(args.folder))
    if args.compare:
        verify(args.compare)
        compare(args.folder, args.compare)
