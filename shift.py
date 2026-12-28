"""Transfer a quota rule across validation sample sizes and label noise."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
import platform

import quota as q
from shift_data import SIZES, FLIPS, CONDITIONS, Scorer, validation
import numpy as np

DEV = tuple(range(300, 324))
HELD = tuple(range(400, 432))
BLOCK = 6
METHODS = ("fixed4", "raw", "rate", "refit")
BASE = q.ROOT / "results_quota"
LEARN_FILES = ("development.jsonl", "policies.json", "dev_cost.csv")
SEARCH_FILES = ("choices.json", "rounds.csv", "cost.csv", *(m+".jsonl" for m in METHODS))
COST = ("seed", "task", "queries", "fits", "cache_hits")
KEY = ("seed", "task", "n_val", "flip_pct", "method")
ROUND = KEY + ("round", "quota", "best_correct", "mean_val", "targets_in_best")
SUMMARY = KEY + ("val_correct", "test_correct", "n_test", "uniform_slots",
                 "selected_targets", "features")


def environment(n, flip):
    return f"{n}_{flip}"


def base_rule():
    # Use the last trained rule, not the best retrospective checkpoint.
    original = q.check_learn(BASE)
    if (original["field"], original["left"], original["right"]) != ("best", 8, 0):
        raise ValueError("Expected the fourth experiment's count rule")
    return {k: original[k] for k in ("field", "threshold", "left", "right")}


def scaled(rule, n):
    return dict(rule, threshold=rule["threshold"] * n // q.SIZES["val"])


def start(rule):
    return {environment(n, f): scaled(rule, n) for n, f in CONDITIONS}


def policy_for(method, rule, policies, n, flip):
    if method == "raw":
        return rule
    if method == "rate":
        return scaled(rule, n)
    if method == "refit":
        return policies[environment(n, flip)]
    if method == "fixed4":
        return None
    raise ValueError(method)


def trajectory(seed, method, policy, score, develop):
    mode = "fixed4" if method == "fixed4" else "learned"
    return q.trajectory(seed, mode, policy, score, develop=develop)


def compact(rec, task, n, flip, method):
    # The omitted branch masks and weights are exactly reproducible from seed
    # and prior scores. Keep both score vectors for every development fork.
    keys = ("seed", "round", "state", "quota", "masks", "correct", "elite",
            "best_correct", "best_mask", "uniform_correct", "guided_correct", "gains")
    return dict(task=task, n_val=n, flip_pct=flip, method=method,
                **{k: rec[k] for k in keys if k in rec})


def run_task(job):
    seed, task, rule, policies, develop = job
    scorer = Scorer(seed, task)
    logs = []
    for n, flip in CONDITIONS:
        def score(mask):
            return scorer.score(mask, n, flip)
        for method in (("refit",) if develop else METHODS):
            policy = policy_for(method, rule, policies, n, flip)
            trace = trajectory(seed, method, policy, score, develop)
            logs.append([compact(r, task, n, flip, method) for r in trace])
    return logs, [seed, task, scorer.queries, scorer.fits, scorer.queries-scorer.fits]


def key(rec):
    return [rec[k] for k in KEY]


def round_row(r):
    hit = len(set(q.targets(r["seed"], r["task"])) & set(r["best_mask"]))
    return key(r) + [r["round"], r["quota"], r["best_correct"],
                     f"{sum(r['correct']) / (q.POPULATION*r['n_val']):.9f}", hit]


def choice(trace):
    last = trace[-1]
    return dict(zip(KEY, key(last)), mask=last["best_mask"], val_correct=last["best_correct"],
                uniform_slots=sum(r["quota"] for r in trace[1:]))


def provenance():
    files = ("shift.py", "shift_data.py", "quota.py", "quota_policy.py", "xor.py",
             "xor_model.py", "controller.py", "model.py", "run.py")
    return dict(code_lf_sha256={
        name: hashlib.sha256((q.ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in files}, base_policies=q.digest(BASE/"policies.json"),
        dev=list(DEV), held=list(HELD), block=BLOCK, tasks=list(q.TASKS),
        methods=list(METHODS), sizes=list(SIZES), flip_pct=list(FLIPS))


def writer(file, header):
    out = csv.writer(file, lineterminator="\n")
    out.writerow(header)
    return out


def jobs(seeds, rule, policies, develop):
    return [(s, t, rule, policies, develop) for s in seeds for t in q.TASKS]


def learn(folder, mapper):
    if set(DEV) & set(HELD) or len(DEV) % BLOCK:
        raise ValueError("Check split")
    rule = base_rule()
    policies = start(rule)
    examples = {k: [] for k in policies}
    history = []
    source = provenance()
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/"development.jsonl").open("x", encoding="utf-8", newline="\n") as log, \
            (folder/"dev_cost.csv").open("x", encoding="utf-8", newline="") as costs:
        out = writer(costs, COST)
        for i in range(0, len(DEV), BLOCK):
            seeds = DEV[i:i+BLOCK]
            for logs, cost in mapper(run_task, jobs(seeds, rule, policies, True)):
                out.writerow(cost)
                for trace in logs:
                    first = trace[0]
                    name = environment(first["n_val"], first["flip_pct"])
                    examples[name].extend(q.example(r) for r in trace[1:])
                    log.writelines(q.log_line(r) for r in trace)
            policies = {k: q.fit(rows) for k, rows in examples.items()}
            history.append(dict(batch=len(history)+1, seeds=list(seeds), rules=policies))
            log.flush()
            print("Fitted batch", len(history), flush=True)
    if source != provenance():
        raise ValueError("Source changed during learning")
    q.dump(folder/"policies.json", dict(base=rule, history=history))
    q.dump(folder/"development.json", dict(python=platform.python_version(), numpy=np.__version__,
           provenance=source, sha256=q.hashes(folder, LEARN_FILES)))


def check_learn(folder):
    info = q.load(folder, "development.json")
    if info["provenance"] != provenance() or info["sha256"] != q.hashes(folder, LEARN_FILES):
        raise ValueError("Development data, configuration or source changed")
    archive = q.load(folder, "policies.json")
    if base_rule() != archive["base"]:
        raise ValueError("Source policy changed")
    return archive["base"], archive["history"][-1]["rules"]


def select(folder, mapper):
    rule, policies = check_learn(folder)
    work = jobs(HELD, rule, policies, False)
    choices = []
    with (folder/"rounds.csv").open("x", encoding="utf-8", newline="") as rounds, \
            (folder/"cost.csv").open("x", encoding="utf-8", newline="") as costs:
        out, cost_table = writer(rounds, ROUND), writer(costs, COST)
        for i, (logs, cost) in enumerate(mapper(run_task, work), 1):
            cost_table.writerow(cost)
            for trace in logs:
                method = trace[0]["method"]
                with (folder/(method+".jsonl")).open("a", encoding="utf-8", newline="\n") as f:
                    f.writelines(q.log_line(r) for r in trace)
                out.writerows(map(round_row, trace))
                choices.append(choice(trace))
            if i % 8 == 0:
                print(f"Searched {i}/{len(work)} tasks", flush=True)
    check_learn(folder)
    q.dump(folder/"choices.json", choices)
    q.dump(folder/"manifest.json", q.hashes(folder, ("development.json", *SEARCH_FILES)))


def check_search(folder):
    check_learn(folder)
    if q.load(folder, "manifest.json") != q.hashes(folder, ("development.json", *SEARCH_FILES)):
        raise ValueError("Search records changed")


def summary_row(item, correct):
    target = q.targets(item["seed"], item["task"])
    mask = item["mask"]
    return key(item) + [item["val_correct"], correct, q.SIZES["test"], item["uniform_slots"],
                        len(set(target) & set(mask)), " ".join(map(str, mask))]


def evaluate_task(job):
    seed, task, choices = job
    model = q.BinaryMLP(*q.data(seed, task, "train"), seed)
    vx, labels = validation(seed, task)
    tx, ty = q.data(seed, task, "test")
    rows = []
    for item in choices:
        n, flip, mask = item["n_val"], item["flip_pct"], item["mask"]
        params = model.fit(mask)
        pred = q.predict(params, vx, mask)[:n]
        if int((pred == labels[n, flip]).sum()) != item["val_correct"]:
            raise ValueError("Refit differs from search")
        test = int((q.predict(params, tx, mask) == ty).sum())
        rows.append(summary_row(item, test))
    return rows


def evaluate(folder, mapper):
    check_search(folder)
    choices = q.load(folder, "choices.json")
    work = [(s, t, [c for c in choices if (c["seed"], c["task"]) == (s, t)])
            for s in HELD for t in q.TASKS]
    with (folder/"summary.csv").open("x", encoding="utf-8", newline="") as file:
        out = writer(file, SUMMARY)
        for rows in mapper(evaluate_task, work):
            out.writerows(rows)
    q.dump(folder/"evaluation.json", q.hashes(folder, ("manifest.json", "summary.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("replication_shift"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=("learn", "search", "evaluate", "all"), default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")

    def run(mapper):
        for stage, function in [("learn", learn), ("search", select), ("evaluate", evaluate)]:
            if args.stage in (stage, "all"):
                function(args.out, mapper)

    if args.workers == 1:
        run(map)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            run(pool.map)
