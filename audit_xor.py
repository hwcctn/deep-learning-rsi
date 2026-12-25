"""Replay decisions from validation counts. Use --compare for a separate full fit."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from xor import (COLUMNS, FILES, HALF, MODES, POPULATION, ROUNDS, SIZES, SUMMARY,
                 check_search, dataset, digest, hits, rank_binary, read_traces,
                 row, signal, stats, trajectory)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_table(path, columns):
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames == list(columns), f"Wrong columns: {path}")
        return list(rows)


def verify(folder):
    seeds = check_search(folder)["seeds"]
    require(seeds and len(set(seeds)) == len(seeds) and min(seeds) >= 0, "Invalid seeds")
    choices = json.loads((folder / "choices.json").read_text(encoding="utf-8"))
    require(list(choices) == list(map(str, seeds)), "Check choices and seed order")
    logs = read_traces(folder)
    require(set(logs) == {(s, m) for s in seeds for m in MODES}, "Check log coverage")
    rounds = read_table(folder / "rounds.csv", COLUMNS)
    require(len(rounds) == len(seeds)*len(MODES)*ROUNDS, "Wrong number of rounds")
    cursor = 0
    for seed in seeds:
        pair = signal(seed)
        expected = {"anova": rank_binary(*dataset(seed, "train"))}
        for mode in MODES:
            records = logs[seed, mode]
            require(len(records) == ROUNDS, f"Wrong log size: {seed} {mode}")
            scores = [n for r in records for n in r["correct"]]
            require(len(scores) == ROUNDS*POPULATION and all(
                type(n) is int and 0 <= n <= SIZES["val"] for n in scores), "Invalid counts")
            stream = iter(scores)
            replay = trajectory(seed, mode, lambda _: next(stream))
            for rec, saved in zip(replay, records, strict=True):
                where = f"seed={seed}, mode={mode}, round={rec['round']}"
                require(rec == saved, f"Decision mismatch: {where}")
                require(list(rounds[cursor].values()) == list(map(str, row(rec, pair))),
                        f"Round table mismatch: {where}")
                cursor += 1
                control = logs[seed, "frozen"][rec["round"]-1]
                n = POPULATION if rec["round"] == 1 else (HALF if mode == "mixed" else 0)
                for k in ("masks", "correct"):
                    require(rec[k][:n] == control[k][:n], f"Unpaired {k}: {where}")
            expected[mode] = records[-1]["best_mask"]
        require(choices[str(seed)] == {"pair": pair, "subsets": expected},
                f"Selection mismatch: {seed}")

    hashes = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    require(hashes == {"summary.csv": digest(folder / "summary.csv")}, "Summary changed")
    results = read_table(folder / "summary.csv", SUMMARY)
    methods = (*MODES, "anova")
    require([(r["seed"], r["mode"]) for r in results] ==
            [(str(s), m) for s in seeds for m in methods], "Check evaluation coverage")
    accuracy = {}
    for item in results:
        seed, mode = int(item["seed"]), item["mode"]
        mask = choices[str(seed)]["subsets"][mode]
        pair = signal(seed)
        val, test = int(item["val_correct"]), int(item["test_correct"])
        require(int(item["n_val"]) == SIZES["val"] and int(item["n_test"]) == SIZES["test"]
                and 0 <= test <= SIZES["test"] and 0 <= val <= SIZES["val"], "Invalid score")
        require(item["features"] == " ".join(map(str, mask)) and
                int(item["selected_hit"]) == int(set(pair) <= set(mask)), "Wrong mask")
        first, total = "", ""
        if mode in MODES:
            records = logs[seed, mode]
            first, total = stats(records, pair)
            require(val == records[-1]["best_correct"], "Refit validation mismatch")
        require([item["first_hit"], item["hits"]] == [str(first), str(total)], "Wrong hits")
        accuracy[seed, mode] = 100 * test / SIZES["test"]
    print(f"Verified {cursor} rounds and {len(results)} evaluation rows (no retraining)")
    return seeds, logs, results, accuracy


def describe(seeds, logs, results, accuracy):
    early = {s for s in seeds if hits(logs[s, "frozen"][0], signal(s))}
    for mode in (*MODES, "anova"):
        rows = [r for r in results if r["mode"] == mode]
        vals = [accuracy[s, mode] for s in seeds]
        kept = sum(int(r["selected_hit"]) for r in rows)
        sd = f"{stdev(vals):.4f}" if len(vals) > 1 else "NA"
        print(f"{mode}: selected={kept}/{len(rows)}, test={mean(vals):.4f}%, sd={sd} pp")
        if mode in MODES:
            found = sum(bool(r["first_hit"]) for r in rows)
            repeated = sum(hits(rec, signal(s)) for s in early for rec in logs[s, mode][1:])
            trials = len(early) * (ROUNDS - 1) * POPULATION
            print(f"  discovered={found}, first round={len(early)}, "
                  f"later discovery among misses={found-len(early)}/{len(seeds)-len(early)}, "
                  f"subsequent hits among early successes={repeated}/{trials}")
    for a, b in [("adaptive", "frozen"), ("mixed", "frozen"), ("mixed", "adaptive")]:
        diff = [accuracy[s, a] - accuracy[s, b] for s in seeds]
        counts = [sum(x > 0 for x in diff), diff.count(0), sum(x < 0 for x in diff)]
        sd = f"{stdev(diff):.4f}" if len(diff) > 1 else "NA"
        print(f"{a} - {b}: {mean(diff):+.4f} pp, sd={sd} pp, W/T/L={counts}")


def compare(first, second):
    for file in (*FILES, "summary.csv"):
        require(digest(first / file) == digest(second / file), f"Run differs: {file}")
    print("All search and evaluation data files match byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    describe(*verify(args.folder))
    if args.compare:
        verify(args.compare)
        compare(args.folder, args.compare)
