"""Search first and evaluate the sealed choices in a separate phase."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from controller import ELITE, K, MODES, POPULATION, ROUNDS, search
from model import BATCH, D, EPOCHS, HIDDEN, RATE, Evaluator, anova, predict, read_data, split

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")


def select(folder, seeds):
    x, y = read_data("train")
    choices = {}
    with (folder / "trace.jsonl").open("w", encoding="utf-8", newline="\n") as log, \
            (folder / "rounds.csv").open("w", encoding="utf-8", newline="") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["seed", "mode", "round", "mean_val", "best_val", "winner", "unique"])
        for seed in seeds:
            tr, va = split(y, seed)
            evaluator = Evaluator(x[tr], y[tr], seed)
            vx, vy = x[va], y[va]

            def score(mask):
                return int((predict(evaluator.fit(mask), vx, mask) == vy).sum())

            selected = {"anova": anova(x[tr], y[tr], K).tolist(), "full": list(range(D))}
            choices[str(seed)] = {"validation_indices": sorted(va.tolist()), "subsets": selected}
            for mode in MODES:
                for record in search(seed, mode, score):
                    selected.setdefault("initial", record["masks"][0])
                    n = len(va)
                    record["n_val"] = n
                    log.write(json.dumps(record, separators=(",", ":")) + "\n")
                    rows.writerow([seed, mode, record["round"],
                                   f"{np.mean(record['correct']) / n:.9f}",
                                   f"{record['best_correct'] / n:.9f}",
                                   " ".join(map(str, record["best_mask"])),
                                   len(set(map(tuple, record["masks"])))])
                    selected[mode] = record["best_mask"]
                print(f"seed={seed} {mode} selected on validation", flush=True)
            log.flush()
            file.flush()
    dump(folder / "choices.json", choices)
    dump(folder / "manifest.json", {
        "python": platform.python_version(), "numpy": np.__version__,
        "seeds": list(seeds), "features": K, "rounds": ROUNDS,
        "population": POPULATION, "elite": ELITE, "modes": MODES,
        "hidden": HIDDEN, "epochs": EPOCHS, "batch": BATCH, "rate": RATE,
        "sha256": {name: digest(folder / name) for name in
                   ("choices.json", "trace.jsonl", "rounds.csv")},
        "code_lf_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()
                                               .replace(b"\r\n", b"\n")).hexdigest()
                           for name in ("controller.py", "model.py", "run.py")}
    })


def evaluate(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Search file changed: {name}")
    choices = json.loads((folder / "choices.json").read_text())
    x, y = read_data("train")
    tx, ty = read_data("test")
    with (folder / "summary.csv").open("x", encoding="utf-8", newline="") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["seed", "method", "val_acc", "test_acc", "features",
                       "val_correct", "n_val", "test_correct", "n_test"])
        for seed in manifest["seeds"]:
            tr, va = split(y, seed)
            selected = choices[str(seed)]
            if selected["validation_indices"] != sorted(va.tolist()):
                raise ValueError("Split changed")
            evaluator = Evaluator(x[tr], y[tr], seed)
            for name, mask in selected["subsets"].items():
                params = evaluator.fit(mask)
                val = int((predict(params, x[va], mask) == y[va]).sum())
                test = int((predict(params, tx, mask) == ty).sum())
                rows.writerow([seed, name, f"{val/len(va):.9f}", f"{test/len(ty):.9f}",
                               " ".join(map(str, mask)), val, len(va), test, len(ty)])
    print("Evaluation complete:", folder / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("replication"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--stage", choices=["search", "evaluate", "both"], default="both")
    args = parser.parse_args()
    if args.stage != "evaluate":
        if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
            parser.error("Use distinct nonnegative seeds")
        args.out.mkdir(parents=True, exist_ok=False)
        select(args.out, args.seeds)
    if args.stage != "search":
        evaluate(args.out)
