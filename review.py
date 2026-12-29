"""Apply a one-time validation label review to the transferred quota policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from fractions import Fraction
import hashlib
from pathlib import Path
import platform

import shift
from shift import q
import numpy as np

SEEDS = tuple(range(500, 532))
FLIPS = (0, 10, 20, 30)
BUDGET = {"raw": 0, "repair64": 64, "adjust16": 16, "adjust64": 64, "both64": 64, "known": 0}
METHODS = tuple(BUDGET)
N = q.SIZES["val"]
KEY = ("seed", "task", "flip_pct", "method", "threshold")
ROUNDS = KEY + ("round", "quota", "best_correct", "mean_val", "targets_in_best")
SUMMARY = KEY + ("val_correct", "test_correct", "n_test", "uniform_slots", "selected_targets", "features")
CHECKS = KEY + ("reviewed", "wrong", "corrected")
FILES = ("checks.csv", "rounds.csv", "cost.csv", "choices.json", "reviews.jsonl",
         "predictions.jsonl", *(m+".jsonl" for m in METHODS))


def sample_ids(seed):
    return np.random.default_rng([seed, 16]).permutation(N)[:64]


def validation(seed, task):
    """Simulator only. The decision rule never receives the clean vector."""
    x, y = q.data(seed, task, "val")
    draws = np.random.default_rng([seed, 15]).random(N)
    ids = sample_ids(seed)
    labels = {f: y ^ (draws < f/100) for f in FLIPS}
    return x, labels, ids, y[ids]


def prepare(base, method, labels, ids, verified, *, known_pct=None):
    """Only the known-rate reference can use the injected flip probability."""
    if (method == "known") != (known_pct is not None):
        raise ValueError("Invalid access to the noise setting")
    n = BUDGET[method]
    if len(labels) != N or len(ids) != n or len(verified) != n or len(set(ids)) != n:
        raise ValueError("Review size or duplicate indices")
    if any(i < 0 or i >= N for i in ids):
        raise ValueError("Invalid review index")
    wrong = int(np.count_nonzero(labels[ids] != verified)) if n else 0
    estimate = min(Fraction(wrong, n), Fraction(1, 2)) if n else Fraction(0)
    repair = method in ("repair64", "both64")
    if method == "known":
        if known_pct not in FLIPS:
            raise ValueError("Unknown noise reference")
        noise = Fraction(known_pct, 100)
    elif method == "both64":
        noise = estimate * Fraction(N-n, N)
    elif method.startswith("adjust"):
        noise = estimate
    else:
        noise = Fraction(0)
    threshold = base["threshold"]
    limit = int(threshold + (N-2*threshold)*noise)
    scored = labels.copy()
    if repair:
        scored[ids] = verified
    return dict(base, threshold=limit), scored, wrong, (wrong if repair else 0)


def settings(base, method, flip, noisy, ids, verified):
    m = BUDGET[method]
    ref = {"known_pct": flip} if method == "known" else {}
    return prepare(base, method, noisy, ids[:m], verified[:m], **ref)


def pack(pred):
    return np.packbits(pred, bitorder="big").tobytes().hex()


def keys(record):
    return [record[k] for k in KEY]


def compact(r, task, flip, method, limit):
    fields = ("seed", "round", "quota", "masks", "correct", "elite", "best_correct", "best_mask")
    return dict(task=task, flip_pct=flip, method=method, threshold=limit,
                **{k: r[k] for k in fields})


def choice(trace):
    last = trace[-1]
    return dict(zip(KEY, keys(last)), mask=last["best_mask"], val_correct=last["best_correct"],
                uniform_slots=sum(r["quota"] for r in trace[1:]))


def round_row(r):
    hits = len(set(q.targets(r["seed"], r["task"])) & set(r["best_mask"]))
    return keys(r)+[r["round"], r["quota"], r["best_correct"],
                    f"{sum(r['correct'])/(q.POPULATION*N):.9f}", hits]


def record_review(seed, task, flip, labels, ids, verified):
    return dict(seed=seed, task=task, flip_pct=flip, rows=ids.tolist(),
                observed=labels[ids].tolist(), verified=verified.tolist())


def run_task(job):
    seed, task, base = job
    model = q.BinaryMLP(*q.data(seed, task, "train"), seed)
    x, labels, ids, verified = validation(seed, task)
    cache = {}
    queries = 0
    traces, checks, reviews = [], [], []

    def score(mask):
        nonlocal queries
        queries += 1
        key = tuple(mask.tolist())
        if key not in cache:
            cache[key] = q.predict(model.fit(mask), x, mask).astype(np.uint8)
        return int(np.count_nonzero(cache[key] == scored))

    for f in FLIPS:
        reviews.append(record_review(seed, task, f, labels[f], ids, verified))
        for m in METHODS:
            rule, scored, wrong, corrected = settings(base, m, f, labels[f], ids, verified)
            checks.append([seed, task, f, m, rule["threshold"], BUDGET[m], wrong, corrected])
            traces.append([compact(r, task, f, m, rule["threshold"])
                           for r in q.trajectory(seed, "learned", rule, score)])
    preds = dict(seed=seed, task=task, predictions=[[list(k), pack(p)] for k, p in cache.items()])
    cost = [seed, task, queries, len(cache), queries-len(cache)]
    return traces, checks, reviews, preds, cost


def provenance():
    files = ("review.py", "shift.py", "shift_data.py", "quota.py", "quota_policy.py",
             "xor.py", "xor_model.py", "controller.py", "model.py", "run.py")
    return dict(code_lf_sha256={name: hashlib.sha256(
        (q.ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in files},
        base=shift.base_rule(), source_policies=q.digest(shift.BASE/"policies.json"),
        seeds=list(SEEDS), tasks=list(q.TASKS), flip_pct=list(FLIPS), review_sizes=BUDGET)


def select(folder, mapper):
    source = provenance()
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(s, t, source["base"]) for s in SEEDS for t in q.TASKS]
    choices = []
    with ExitStack() as stack:
        def new(name):
            return stack.enter_context((folder/name).open("x", encoding="utf-8", newline=""))

        tables = [shift.writer(new(name+".csv"), header) for name, header in
                  (("checks", CHECKS), ("rounds", ROUNDS), ("cost", shift.COST))]
        logs = {k: new(k+".jsonl") for k in ("reviews", "predictions", *METHODS)}
        for i, (traces, checks, reviews, preds, cost) in enumerate(mapper(run_task, jobs), 1):
            tables[0].writerows(checks)
            tables[2].writerow(cost)
            logs["reviews"].writelines(map(q.log_line, reviews))
            logs["predictions"].write(q.log_line(preds))
            for trace in traces:
                tables[1].writerows(map(round_row, trace))
                logs[trace[0]["method"]].writelines(map(q.log_line, trace))
                choices.append(choice(trace))
            if i % 8 == 0:
                print(f"Searched {i}/{len(jobs)} tasks", flush=True)
    if provenance() != source:
        raise ValueError("Settings changed during search")
    q.dump(folder/"choices.json", choices)
    q.dump(folder/"manifest.json", dict(python=platform.python_version(), numpy=np.__version__,
           provenance=source, sha256=q.hashes(folder, FILES)))


def check_search(folder):
    info = q.load(folder, "manifest.json")
    if info["provenance"] != provenance() or info["sha256"] != q.hashes(folder, FILES):
        raise ValueError("Search data, settings or source changed")


def evaluate_task(job):
    seed, task, items = job
    model = q.BinaryMLP(*q.data(seed, task, "train"), seed)
    x, labels, ids, verified = validation(seed, task)
    tx, ty = q.data(seed, task, "test")
    rows = []
    for item in items:
        f, m, mask = item["flip_pct"], item["method"], item["mask"]
        scored = labels[f].copy()
        if m in ("both64", "repair64"):
            scored[ids] = verified
        params = model.fit(mask)
        correct = int((q.predict(params, x, mask) == scored).sum())
        if correct != item["val_correct"]:
            raise ValueError("Different validation result on retraining")
        test = int((q.predict(params, tx, mask) == ty).sum())
        hits = len(set(q.targets(seed, task)) & set(mask))
        rows.append(keys(item)+[correct, test, len(ty), item["uniform_slots"], hits,
                                " ".join(map(str, mask))])
    return rows


def evaluate(folder, mapper):
    check_search(folder)
    choices = q.load(folder, "choices.json")
    jobs = [(s, t, [c for c in choices if (c["seed"], c["task"]) == (s, t)])
            for s in SEEDS for t in q.TASKS]
    with (folder/"summary.csv").open("x", encoding="utf-8", newline="") as file:
        out = shift.writer(file, SUMMARY)
        for rows in mapper(evaluate_task, jobs):
            out.writerows(rows)
    q.dump(folder/"evaluation.json", q.hashes(folder, ("manifest.json", "summary.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("replication_review"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("search", "evaluate", "all"), default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")

    def run(mapper):
        if args.stage in ("search", "all"):
            select(args.out, mapper)
        if args.stage in ("evaluate", "all"):
            evaluate(args.out, mapper)

    if args.workers == 1:
        run(map)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            run(pool.map)
