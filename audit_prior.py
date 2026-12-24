"""Verify each logged transition and summarize the paired initialization experiment."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from prior import METHODS, STARTS, POLICIES, COLUMNS, SEARCH_FILES, check_search, trajectory, round_row
from audit import check, read_table
from model import read_data, split, anova
from controller import K, POPULATION, ROUNDS
from run import digest


def trace(folder):
    return [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]


def validate(folder, baseline=None):
    seeds = check_search(folder)["seeds"]
    check(seeds and len(set(seeds)) == len(seeds), "Missing or duplicate seeds")
    x, y = read_data("train")
    _, ty = read_data("test")
    choices = json.loads((folder / "choices.json").read_text())
    check(set(choices) == set(map(str, seeds)), "Unexpected seeds")
    logs = trace(folder)
    rounds = read_table(folder, "rounds.csv")
    rows = read_table(folder, "summary.csv")
    scores = {(int(r["seed"]), r["method"]): r for r in rows}
    check(len(rows) == len(scores) == len(seeds) * len(METHODS), "Summary size")
    check(len(logs) == len(rounds) == len(rows) * ROUNDS, "Round count")
    check(json.loads((folder / "evaluation.json").read_text()) ==
          {"summary.csv": digest(folder / "summary.csv")}, "Changed summary")
    if baseline:
        old = {(r["seed"], r["mode"], r["round"]): r for r in trace(baseline)}
        old_scores = {(int(r["seed"]), r["method"]): r for r in read_table(baseline, "summary.csv")}
    pos = 0
    for seed in seeds:
        tr, va = split(y, seed)
        top = anova(x[tr], y[tr], K)
        choice = choices[str(seed)]
        check(choice["validation_indices"] == sorted(va.tolist()), "Split mismatch")
        check(choice["train_anova"] == top.tolist(), "Training ANOVA mismatch")
        check(set(choice["subsets"]) == set(METHODS), "Methods mismatch")
        first = {}
        for method in METHODS:
            start, mode = method.split("_")
            group = logs[pos:pos + ROUNDS]
            counts = iter(n for r in group for n in r["correct"])
            for state in trajectory(seed, method, top, lambda mask: next(counts)):
                state["n_val"] = len(va)
                check(state == logs[pos], f"Trace mismatch at line {pos+1}")
                check(all(0 <= n <= len(va) for n in state["correct"]), "Invalid correct count")
                expected = dict(zip(COLUMNS, map(str, round_row(state, top))))
                check(rounds[pos] == expected, f"Round CSV mismatch at line {pos+2}")
                if state["round"] == 1:
                    key = (state["masks"], state["correct"])
                    check(first.setdefault(start, key) == key, "Unpaired starting batch")
                if baseline and start == "uniform":
                    prior_log = old[seed, mode, state["round"]]
                    check(state == dict(prior_log, start=start), "Changed uniform trajectory")
                pos += 1
            row = scores[seed, method]
            check(choice["subsets"][method] == state["best_mask"] ==
                  list(map(int, row["features"].split())), "Final subset mismatch")
            check(int(row["val_correct"]) == state["best_correct"], "Changed validation accuracy")
            for field, n in (("val", len(va)), ("test", len(ty))):
                count = int(row[field + "_correct"])
                check(0 <= count <= n and int(row["n_" + field]) == n, "Wrong denominator")
                check(row[field + "_acc"] == f"{count/n:.9f}", "Accuracy mismatch")
            if baseline and start == "uniform":
                check(row == dict(old_scores[seed, mode], method=method), "Changed uniform result")
    print(f"Verified {len(logs)} rounds, {len(logs)*POPULATION} candidates and {len(rows)} refits.")
    if baseline:
        print("All uniform trajectories and refits match the original experiment.")
    return seeds, scores, rounds


def contrast(seeds, scores, group, field="test"):
    values = []
    for seed in seeds:
        frozen, adaptive = [scores[seed, f"{group}_{mode}"] for mode in POLICIES]
        diff = int(adaptive[field + "_correct"]) - int(frozen[field + "_correct"])
        values.append(100 * diff / int(frozen["n_" + field]))
    return values


def describe(seeds, scores, rounds):
    def sd(v):
        return f"{stdev(v):.3f}" if len(v) > 1 else "n/a"

    print("method  val%  test%  test_sd  new_val%(1,10)  ANOVA_overlap(1,10)")
    for method in METHODS:
        va, te = [[100 * float(scores[s, method][k]) for s in seeds]
                  for k in ("val_acc", "test_acc")]
        ends = [mean(float(r[k]) for r in rounds if r["method"] == method
                     and int(r["round"]) == turn) * scale
                for k, scale in (("mean_val", 100), ("mean_overlap", 1))
                for turn in (1, ROUNDS)]
        print(f"{method:17} {mean(va):.3f} {mean(te):.3f} {sd(te)}",
              *(f"{x:.4f}" for x in ends))
    for metric in ("val", "test"):
        uniform, prior = [contrast(seeds, scores, group, metric) for group in STARTS]
        interaction = [p-u for p, u in zip(prior, uniform)]
        for name, v in zip(("uniform", "prior", "prior - uniform"), (uniform, prior, interaction)):
            wins, losses = sum(x > 0 for x in v), sum(x < 0 for x in v)
            print(f"{metric} {name}: {mean(v):+.4f} pp, SD={sd(v)}, "
                  f"positive/zero/negative={wins}/{len(v)-wins-losses}/{losses}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results_prior"))
    parser.add_argument("--baseline", type=Path, help="Original results for checking uniform arms")
    parser.add_argument("--compare", type=Path, help="A separate rerun of the four arms")
    args = parser.parse_args()
    describe(*validate(args.folder, args.baseline))
    if args.compare:
        for name in (*SEARCH_FILES, "summary.csv", "evaluation.json"):
            check(digest(args.folder / name) == digest(args.compare / name), f"Differs: {name}")
        print("All search and evaluation results match byte for byte.")
