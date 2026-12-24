"""Paired experiment: training-only ANOVA initialization x validation feedback."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

# Import run before NumPy to use the original single-thread BLAS settings.
from run import ROOT, digest, dump, evaluate
from controller import K, ELITE, ROUNDS, POPULATION, sample, update
from model import D, BATCH, EPOCHS, HIDDEN, RATE, Evaluator, anova, predict, read_data, split
import numpy as np

STARTS = ("uniform", "prior")
POLICIES = ("frozen", "adaptive")
METHODS = tuple(f"{start}_{mode}" for start in STARTS for mode in POLICIES)
SEARCH_FILES = ("choices.json", "trace.jsonl", "rounds.csv")
SOURCES = ("controller.py", "model.py", "run.py", "prior.py")
COLUMNS = ("seed", "method", "round", "mean_val", "best_val", "mean_overlap", "winner")


def initial_weights(start, top):
    uniform = np.full(D, K / D)
    if start == "uniform":
        return uniform
    if start != "prior":
        raise ValueError(start)
    indicator = np.zeros(D)
    indicator[top] = 1.0
    # An equal-weight mixture of uniform preferences and the training ANOVA mask.
    return (uniform + indicator) / 2


def trajectory(seed, method, top, score):
    """Only the initial preferences differ from controller.search."""
    if method not in METHODS:
        raise ValueError(method)
    start, mode = method.split("_")
    weights = initial_weights(start, top)
    best = -1
    for turn in range(1, ROUNDS + 1):
        masks = sample(weights, seed, turn)
        counts = np.array([score(mask) for mask in masks], dtype=int)
        idx = int(np.argmax(counts))
        if counts[idx] > best:
            best, winner = int(counts[idx]), masks[idx].tolist()
        new, feedback, elite = update(weights, masks, counts, mode, seed, turn)
        yield dict(seed=seed, start=start, mode=mode, round=turn, before=weights.tolist(),
                   masks=masks.tolist(), correct=counts.tolist(), feedback=feedback.tolist(),
                   elite=elite.tolist(), after=new.tolist(), best_correct=best, best_mask=winner)
        weights = new


def round_row(state, top):
    n = state["n_val"]
    overlap = np.isin(state["masks"], top).sum() / POPULATION
    return [state["seed"], state["start"] + "_" + state["mode"], state["round"],
            f"{np.mean(state['correct']) / n:.9f}", f"{state['best_correct'] / n:.9f}",
            f"{overlap:.3f}", " ".join(map(str, state["best_mask"]))]


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in SOURCES}


def config():
    return dict(methods=list(METHODS), features=K, rounds=ROUNDS, population=POPULATION,
                elite=ELITE, hidden=HIDDEN, epochs=EPOCHS, batch=BATCH, rate=RATE,
                prior="0.5 * K / D + 0.5 * train_anova_top_k_indicator")


def select(folder, seeds):
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Choose distinct nonnegative seeds")
    folder.mkdir(parents=True, exist_ok=False)
    x, y = read_data("train")
    choices = {}
    with (folder / "trace.jsonl").open("x", encoding="utf-8", newline="\n") as log, \
            (folder / "rounds.csv").open("x", encoding="utf-8", newline="") as table:
        rows = csv.writer(table, lineterminator="\n")
        rows.writerow(COLUMNS)
        for seed in seeds:
            tr, va = split(y, seed)
            top = anova(x[tr], y[tr], K)
            evaluator = Evaluator(x[tr], y[tr], seed)
            vx, vy = x[va], y[va]

            def score(mask):
                return int((predict(evaluator.fit(mask), vx, mask) == vy).sum())

            selected = {}
            for method in METHODS:
                for record in trajectory(seed, method, top, score):
                    record["n_val"] = len(va)
                    log.write(json.dumps(record, separators=(",", ":")) + "\n")
                    rows.writerow(round_row(record, top))
                selected[method] = record["best_mask"]
            choices[str(seed)] = dict(validation_indices=sorted(va.tolist()),
                                      train_anova=top.tolist(), subsets=selected)
            table.flush()
            log.flush()
            print(f"seed={seed}: {len(METHODS) * ROUNDS * POPULATION} candidates", flush=True)
    dump(folder / "choices.json", choices)
    dump(folder / "manifest.json", dict(
        python=platform.python_version(), numpy=np.__version__, seeds=list(seeds),
        config=config(), code_lf_sha256=source_hashes(),
        sha256={name: digest(folder / name) for name in SEARCH_FILES}))


def check_search(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if meta["code_lf_sha256"] != source_hashes() or meta["config"] != config():
        raise ValueError("Search code or configuration changed")
    if meta["sha256"] != {name: digest(folder / name) for name in SEARCH_FILES}:
        raise ValueError("Search records changed")
    return meta


def evaluate_selected(folder):
    check_search(folder)
    # Refit all selected subsets once using exactly the original evaluation code.
    evaluate(folder)
    dump(folder / "evaluation.json", {"summary.csv": digest(folder / "summary.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("replication_prior"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--stage", choices=["search", "evaluate", "both"], default="both")
    args = parser.parse_args()
    if args.stage != "evaluate":
        select(args.out, args.seeds)
    if args.stage != "search":
        evaluate_selected(args.out)
