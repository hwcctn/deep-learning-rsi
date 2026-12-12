"""Replay controller decisions and recompute the paired statistics from saved logs."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, stdev

from run import ROOT, digest
from controller import MODES, POPULATION, ROUNDS, search
from model import D, anova, read_data, split
from controller import K


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read_table(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    for name, sha in meta["sha256"].items():
        check(digest(folder / name) == sha, f"Changed search file: {name}")
    import hashlib
    for name, sha in meta["code_lf_sha256"].items():
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(content).hexdigest() == sha, f"Code changed: {name}")
    x, y = read_data("train")
    _, ty = read_data("test")
    decisions = json.loads((folder / "choices.json").read_text())
    trace = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    rounds = read_table(folder, "rounds.csv")
    rows = read_table(folder, "summary.csv")
    seeds = meta["seeds"]
    check(len(trace) == len(rounds) == len(seeds) * len(MODES) * ROUNDS, "Round count")
    check(len(rows) == len(seeds) * (3 + len(MODES)), "Summary count")
    results = {(int(r["seed"]), r["method"]): r for r in rows}
    pos = 0
    for seed in seeds:
        train, val = split(y, seed)
        choice = decisions[str(seed)]
        check(choice["validation_indices"] == sorted(val.tolist()), "Validation split")
        masks = choice["subsets"]
        check(masks["full"] == list(range(D)), "Full subset")
        check(masks["anova"] == anova(x[train], y[train], K).tolist(), "ANOVA")
        check(masks["initial"] == trace[pos]["masks"][0], "Initial subset")
        first = trace[pos]
        for mode in MODES:
            check(all(first[k] == trace[pos][k] for k in ("masks", "correct")), "Paired start")
            counts = iter(n for row in trace[pos:pos+ROUNDS] for n in row["correct"])
            for state in search(seed, mode, lambda _: next(counts)):
                state["n_val"] = len(val)
                check(trace[pos] == state, f"Controller replay failed: line {pos+1}")
                check(all(0 <= n <= len(val) for n in state["correct"]), "Invalid score")
                check(len(state["correct"]) == POPULATION, "Population")
                row = rounds[pos]
                check((int(row["seed"]), row["mode"], int(row["round"])) ==
                      (seed, mode, state["round"]), "CSV index")
                check(abs(float(row["mean_val"])-mean(state["correct"])/len(val)) < 1e-8,
                      "CSV mean")
                check(abs(float(row["best_val"])-state["best_correct"]/len(val)) < 1e-8,
                      "CSV best")
                check(list(map(int, row["winner"].split())) == state["best_mask"], "Winner")
                check(int(row["unique"]) == len(set(map(tuple, state["masks"]))), "Diversity")
                pos += 1
            check(masks[mode] == state["best_mask"], "Final subset")
            check(int(results[seed, mode]["val_correct"]) == state["best_correct"], "Refit")
        for method, mask in masks.items():
            row = results[seed, method]
            check(list(map(int, row["features"].split())) == mask, "Summary mask")
            for key, n in (("val", len(val)), ("test", len(ty))):
                count = int(row[key + "_correct"])
                check(int(row["n_" + key]) == n and 0 <= count <= n, "Denominator")
                check(abs(float(row[key + "_acc"]) - count/n) < 1e-8, "Accuracy")
    print(f"Replayed {pos} rounds, {pos * POPULATION} candidate decisions.")
    return seeds, results, rounds


def describe(seeds, results, rounds):
    def scores(method, field):
        return [100 * float(results[s, method][field]) for s in seeds]

    def sd(values):
        return f"{stdev(values):.3f}" if len(values) > 1 else "n/a"

    print("method     val%    test%   test_sd   Jaccard")
    for method in (*MODES, "initial", "anova", "full"):
        va, te = scores(method, "val_acc"), scores(method, "test_acc")
        sets = [set(results[s, method]["features"].split()) for s in seeds]
        overlap = [len(a & b)/len(a | b) for a, b in combinations(sets, 2)]
        jac = f"{mean(overlap):.3f}" if overlap else "n/a"
        print(f"{method:10} {mean(va):6.3f}  {mean(te):6.3f}  {sd(te):>7}   {jac}")
    for other in ("frozen", "shuffled", "initial", "anova", "full"):
        diffs = [a-b for a, b in zip(scores("adaptive", "test_acc"), scores(other, "test_acc"))]
        print(f"adaptive - {other:9} {mean(diffs):+.3f} pp, sd={sd(diffs)}, "
              f"W/T/L={sum(v>0 for v in diffs)}/{diffs.count(0)}/{sum(v<0 for v in diffs)}")
    for mode in MODES:
        for turn in (1, ROUNDS):
            group = [r for r in rounds if r["mode"] == mode and int(r["round"]) == turn]
            print(mode, turn, *(f"{key}={100*mean(float(r[key]) for r in group):.4f}%"
                                for key in ("mean_val", "best_val")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--compare", type=Path, help="Compare all choices, logs and scores")
    args = parser.parse_args()
    describe(*audit(args.folder))
    if args.compare:
        for name in ("choices.json", "trace.jsonl", "rounds.csv", "summary.csv"):
            check(digest(args.folder / name) == digest(args.compare / name), f"Differs: {name}")
        print("All four result files match byte for byte.")
