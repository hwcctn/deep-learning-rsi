"""Can validation feedback find and retain a hidden XOR interaction?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform

# Sets the same single-thread BLAS limits as the digit experiments.
from run import ROOT, digest, dump
from controller import K, POPULATION, ROUNDS, ELITE, sample, update
from xor_model import BinaryMLP, predict, D, HIDDEN, EPOCHS, BATCH, RATE
import numpy as np

MODES = ("frozen", "adaptive", "mixed")
SIZES = {"train": 2048, "val": 512, "test": 2048}
STREAMS = {"train": 11, "val": 12, "test": 13}
HALF = POPULATION // 2
FILES = ("choices.json", "rounds.csv", *(f"{mode}.jsonl" for mode in MODES))
COLUMNS = ("seed", "mode", "round", "hits", "mean_val", "best_correct", "best_hit")
SUMMARY = ("seed", "mode", "first_hit", "hits", "selected_hit", "val_correct",
           "n_val", "test_correct", "n_test", "features")


def signal(seed):
    return sorted(np.random.default_rng([seed, 10]).choice(D, 2, replace=False).tolist())


def dataset(seed, part):
    rng = np.random.default_rng([seed, STREAMS[part]])
    x = 2.0 * rng.integers(0, 2, (SIZES[part], D), dtype=np.int8) - 1.0
    i, j = signal(seed)
    return x, (x[:, i] != x[:, j]).astype(int)


def rank_binary(x, y):
    """Training-only ANOVA. Degrees of freedom are the same for all columns."""
    within = np.zeros(D)
    between = np.zeros(D)
    center = x.mean(axis=0)
    for label in (0, 1):
        group = x[y == label]
        avg = group.mean(axis=0)
        within += ((group - avg) ** 2).sum(axis=0)
        between += len(group) * (avg - center) ** 2
    f = between / np.maximum(within, 1e-12)
    return sorted(np.argsort(-f, kind="stable")[:K].tolist())


def trajectory(seed, mode, score):
    """No signal indices, training labels or test samples in this interface."""
    if mode not in MODES:
        raise ValueError(mode)
    uniform = np.full(D, K / D)
    weights = uniform.copy()
    best = -1
    for turn in range(1, ROUNDS + 1):
        masks = sample(weights, seed, turn)
        if mode == "mixed":
            masks[:HALF] = sample(uniform, seed, turn)[:HALF]
        counts = np.array([score(mask) for mask in masks], dtype=int)
        idx = int(counts.argmax())
        if counts[idx] > best:
            best, winner = int(counts[idx]), masks[idx].tolist()
        rule = "adaptive" if mode == "mixed" else mode
        new, _, elite = update(weights, masks, counts, rule, seed, turn)
        yield dict(seed=seed, mode=mode, round=turn, before=weights.tolist(),
                   masks=masks.tolist(), correct=counts.tolist(), elite=elite.tolist(),
                   after=new.tolist(), best_correct=best, best_mask=winner)
        weights = new


def hits(record, pair):
    return sum(set(pair).issubset(mask) for mask in record["masks"])


def row(record, pair):
    mean = sum(record["correct"]) / (POPULATION * SIZES["val"])
    return (record["seed"], record["mode"], record["round"], hits(record, pair),
            f"{mean:.9f}", record["best_correct"], int(set(pair) <= set(record["best_mask"])))


def search_seed(seed):
    x, y = dataset(seed, "train")
    vx, vy = dataset(seed, "val")
    model = BinaryMLP(x, y, seed)

    def score(mask):
        return int((predict(model.fit(mask), vx, mask) == vy).sum())

    logs = {m: list(trajectory(seed, m, score)) for m in MODES}
    selected = {m: trace[-1]["best_mask"] for m, trace in logs.items()}
    selected["anova"] = rank_binary(x, y)
    return logs, selected


def config():
    return dict(modes=list(MODES), sizes=SIZES, dimensions=D, features=K,
                rounds=ROUNDS, population=POPULATION, elite=ELITE, mixed_uniform=HALF,
                hidden=HIDDEN, epochs=EPOCHS, batch=BATCH, rate=RATE)


def sources():
    files = ("xor.py", "xor_model.py", "run.py", "model.py", "controller.py")
    return {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in files}


def logged_trials(folder, trials, seeds):
    choices = {}
    for seed, (logs, selected) in zip(seeds, trials, strict=True):
        pair = signal(seed)
        choices[str(seed)] = dict(pair=pair, subsets=selected)
        for mode in MODES:
            with (folder / f"{mode}.jsonl").open("a", encoding="utf-8", newline="\n") as log:
                for rec in logs[mode]:
                    log.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    yield row(rec, pair)
        print(f"seed={seed}: {len(MODES)*ROUNDS*POPULATION} candidates", flush=True)
    dump(folder / "choices.json", choices)


def select(folder, seeds, workers=1):
    if not seeds or min(seeds) < 0 or len(seeds) != len(set(seeds)) or workers < 1:
        raise ValueError("Use distinct nonnegative seeds and a positive worker count")
    folder.mkdir(parents=True, exist_ok=False)
    version = sources()
    with (folder / "rounds.csv").open("x", encoding="utf-8", newline="") as table:
        writer = csv.writer(table, lineterminator="\n")
        writer.writerow(COLUMNS)
        if workers == 1:
            writer.writerows(logged_trials(folder, map(search_seed, seeds), seeds))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                writer.writerows(logged_trials(folder, pool.map(search_seed, seeds), seeds))
    if version != sources():
        raise ValueError("Source files changed during search")
    dump(folder / "manifest.json", dict(
        python=platform.python_version(), numpy=np.__version__, seeds=list(seeds),
        config=config(), code_lf_sha256=version,
        sha256={f: digest(folder / f) for f in FILES}))


def check_search(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if meta["config"] != config() or meta["code_lf_sha256"] != sources():
        raise ValueError("Code or configuration changed")
    if meta["sha256"] != {f: digest(folder / f) for f in FILES}:
        raise ValueError("Search records changed")
    return meta


def read_traces(folder):
    traces = {}
    for m in MODES:
        with (folder / f"{m}.jsonl").open(encoding="utf-8") as file:
            for line in file:
                rec = json.loads(line)
                traces.setdefault((rec["seed"], m), []).append(rec)
    return traces


def stats(records, pair):
    ns = [hits(r, pair) for r in records]
    first = next((i for i, n in enumerate(ns, 1) if n), "")
    return first, sum(ns)


def evaluate(folder):
    meta = check_search(folder)
    choices = json.loads((folder / "choices.json").read_text(encoding="utf-8"))
    logs = read_traces(folder)
    with (folder / "summary.csv").open("x", encoding="utf-8", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(SUMMARY)
        for seed in meta["seeds"]:
            model = BinaryMLP(*dataset(seed, "train"), seed)
            vx, vy = dataset(seed, "val")
            tx, ty = dataset(seed, "test")
            pair = signal(seed)
            for mode, mask in choices[str(seed)]["subsets"].items():
                params = model.fit(mask)
                val = int((predict(params, vx, mask) == vy).sum())
                test = int((predict(params, tx, mask) == ty).sum())
                first, count = "", ""
                if mode in MODES:
                    records = logs[seed, mode]
                    if val != records[-1]["best_correct"] or mask != records[-1]["best_mask"]:
                        raise ValueError("Refit differs from search")
                    first, count = stats(records, pair)
                out.writerow([seed, mode, first, count, int(set(pair) <= set(mask)),
                              val, len(vy), test, len(ty), " ".join(map(str, mask))])
    dump(folder / "evaluation.json", {"summary.csv": digest(folder / "summary.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("replication_xor"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(50)))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("search", "evaluate", "both"), default="both")
    args = parser.parse_args()
    if args.stage != "evaluate":
        select(args.out, args.seeds, args.workers)
    if args.stage != "search":
        evaluate(args.out)
