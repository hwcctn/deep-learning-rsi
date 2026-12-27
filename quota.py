"""Learn an exploration rule on development tasks, then transfer only that rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import platform

# Import before NumPy. Each worker uses one BLAS thread.
from run import ROOT, digest, dump
from controller import K, POPULATION, ROUNDS, ELITE, sample, update
from quota_policy import ACTIONS, features, fit, decide
from xor import SIZES, STREAMS, signal
from xor_model import BinaryMLP, predict, BATCH, D, EPOCHS, HIDDEN, RATE
import numpy as np

TASKS = ("xor", "vote")
MODES = ("fixed0", "fixed4", "fixed8", "learned")
DEV = tuple(range(100, 132))
HELD = tuple(range(200, 250))
BLOCK = 8
TRAIN_FILES = ("development.jsonl", "policies.json")
SEARCH_FILES = ("choices.json", "rounds.csv", *(m+".jsonl" for m in MODES))
COLUMNS = ("seed", "task", "mode", "round", "quota", "mean_val", "best_correct",
           "overlap", "best_targets")
SUMMARY = ("seed", "task", "mode", "uniform_slots", "val_correct", "n_val",
           "test_correct", "n_test", "targets", "selected_targets", "features")


def targets(seed, task):
    if task == "xor":
        return signal(seed)
    if task == "vote":
        rng = np.random.default_rng([seed, 14])
        return sorted(rng.choice(D, 9, replace=False).tolist())
    raise ValueError(task)


def data(seed, task, part):
    rng = np.random.default_rng([seed, STREAMS[part]])
    x = 2.0 * rng.integers(0, 2, (SIZES[part], D), dtype=np.int8) - 1.0
    cols = targets(seed, task)
    y = x[:, cols[0]] != x[:, cols[1]] if task == "xor" else x[:, cols].sum(axis=1) > 0
    return x, y.astype(int)


def proposal(weights, seed, turn, q):
    """Use the same noise as controller.sample; allocate only eight slots at transfer."""
    if q not in ACTIONS:
        raise ValueError(q)
    rng = np.random.default_rng([seed, 3, turn])
    keys = rng.gumbel(size=(POPULATION, D))
    keys[:q] += np.log(K / D)
    keys[q:] += np.log(weights)
    return np.sort(np.argsort(-keys, axis=1, kind="stable")[:, :K], axis=1)


def gains(best, uniform, guided):
    return [max(0, max(uniform[:q] + guided[q:]) - best) for q in ACTIONS]


def action(mode, state, policy):
    if mode not in MODES:
        raise ValueError(mode)
    if state is None:
        return 4
    if mode == "learned":
        return 4 if policy is None else decide(policy, state)
    return int(mode[-1])


def trajectory(seed, mode, policy, score, *, develop=False):
    """Decide before drawing or scoring. Fork-only outcomes never enter update()."""
    weights = np.full(D, K / D)
    best, state = -1, None
    for turn in range(1, ROUNDS + 1):
        q = action(mode, state, policy)
        extra = {}
        if develop and turn > 1:
            uniform = sample(np.full(D, K / D), seed, turn)
            guided = sample(weights, seed, turn)
            a = [score(m) for m in uniform]
            b = [score(m) for m in guided]
            masks = np.concatenate([uniform[:q], guided[q:]])
            counts = a[:q] + b[q:]
            extra = dict(uniform_masks=uniform.tolist(), guided_masks=guided.tolist(),
                         uniform_correct=a, guided_correct=b, gains=gains(best, a, b))
        else:
            masks = proposal(weights, seed, turn, q)
            counts = [score(m) for m in masks]
        idx = int(np.argmax(counts))
        if counts[idx] > best:
            best, winner = counts[idx], masks[idx].tolist()
        new, _, elite = update(weights, masks, counts, "adaptive", seed, turn)
        yield dict(seed=seed, mode=mode, round=turn, state=state, quota=q,
                   before=weights.tolist(), masks=masks.tolist(), correct=counts,
                   elite=elite.tolist(), after=new.tolist(), best_correct=best,
                   best_mask=winner, **extra)
        state = features(masks.tolist(), best)
        weights = new


def run_task(job):
    seed, task, policy, develop = job
    model = BinaryMLP(*data(seed, task, "train"), seed)
    vx, vy = data(seed, task, "val")

    def score(mask):
        return int((predict(model.fit(mask), vx, mask) == vy).sum())

    modes = ("learned",) if develop else MODES
    return {mode: [dict(task=task, **rec) for rec in
                   trajectory(seed, mode, policy, score, develop=develop)] for mode in modes}


def log_line(rec):
    return json.dumps(rec, separators=(",", ":")) + "\n"


def example(rec):
    return dict(**rec["state"], gains=rec["gains"])


def round_row(rec):
    state = features(rec["masks"], rec["best_correct"])
    hit = len(set(targets(rec["seed"], rec["task"])).intersection(rec["best_mask"]))
    return [rec["seed"], rec["task"], rec["mode"], rec["round"], rec["quota"],
            f"{sum(rec['correct']) / (POPULATION*SIZES['val']):.9f}", rec["best_correct"],
            state["overlap"], hit]


def hashes(folder, names):
    return {name: digest(folder / name) for name in names}


def provenance():
    sources = ("quota.py", "quota_policy.py", "xor.py", "xor_model.py",
               "controller.py", "model.py", "run.py")
    return dict(code_lf_sha256={
        name: hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in sources}, config=dict(
        development=list(DEV), held_out=list(HELD), tasks=list(TASKS), modes=list(MODES),
        actions=list(ACTIONS), block=BLOCK, sizes=SIZES, d=D, k=K, elite=ELITE, rounds=ROUNDS,
        population=POPULATION, hidden=HIDDEN, epochs=EPOCHS, batch=BATCH, rate=RATE))


def load(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def jobs(seeds, policy, develop):
    return [(s, t, policy, develop) for s in seeds for t in TASKS]


def learn(folder, mapper):
    if set(DEV) & set(HELD) or len(DEV) % BLOCK:
        raise ValueError("Invalid split")
    folder.mkdir(parents=True, exist_ok=False)
    start = provenance()
    policy, history, rows = None, [], []
    with (folder / "development.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for i in range(0, len(DEV), BLOCK):
            seeds = DEV[i:i+BLOCK]
            for trial in mapper(run_task, jobs(seeds, policy, True)):
                for r in trial["learned"]:
                    log.write(log_line(r))
                    if r["state"] is not None:
                        rows.append(example(r))
            policy = fit(rows)
            history.append(dict(batch=i//BLOCK+1, seeds=list(seeds), policy=policy))
            log.flush()
            print("Batch", len(history), policy, flush=True)
    if start != provenance():
        raise ValueError("Code changed during learning")
    dump(folder / "policies.json", history)
    dump(folder / "development.json", dict(**start, python=platform.python_version(),
         numpy=np.__version__, sha256=hashes(folder, TRAIN_FILES)))


def check_learn(folder):
    meta = load(folder, "development.json")
    if any(meta[k] != v for k, v in provenance().items()):
        raise ValueError("Controller code or configuration changed")
    if meta["sha256"] != hashes(folder, TRAIN_FILES):
        raise ValueError("Development data or policy changed")
    return load(folder, "policies.json")[-1]["policy"]


def select(folder, mapper):
    policy = check_learn(folder)
    chosen = []
    work = jobs(HELD, policy, False)
    with (folder / "rounds.csv").open("x", encoding="utf-8", newline="") as table:
        writer = csv.writer(table, lineterminator="\n")
        writer.writerow(COLUMNS)
        for (seed, task, _, _), trial in zip(work, mapper(run_task, work), strict=True):
            masks = {}
            for mode, records in trial.items():
                with (folder / (mode+".jsonl")).open("a", encoding="utf-8", newline="\n") as f:
                    for rec in records:
                        f.write(log_line(rec))
                        writer.writerow(round_row(rec))
                masks[mode] = records[-1]["best_mask"]
            chosen.append(dict(seed=seed, task=task, masks=masks))
            if len(chosen) % 10 == 0:
                print(f"Selected {len(chosen)}/{len(work)} held-out tasks", flush=True)
    check_learn(folder)
    dump(folder / "choices.json", chosen)
    dump(folder / "manifest.json", hashes(folder, ("development.json", *SEARCH_FILES)))


def check_search(folder):
    check_learn(folder)
    if load(folder, "manifest.json") != hashes(folder, ("development.json", *SEARCH_FILES)):
        raise ValueError("Search data changed")


def evaluate(folder):
    check_search(folder)
    with (folder / "rounds.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with (folder / "summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(SUMMARY)
        for item in load(folder, "choices.json"):
            s, t = item["seed"], item["task"]
            model = BinaryMLP(*data(s, t, "train"), s)
            vx, vy = data(s, t, "val")
            tx, ty = data(s, t, "test")
            cols = targets(s, t)
            for mode, mask in item["masks"].items():
                params = model.fit(mask)
                val = int((predict(params, vx, mask) == vy).sum())
                test = int((predict(params, tx, mask) == ty).sum())
                trace = [r for r in rows if (r["seed"], r["task"], r["mode"]) == (str(s), t, mode)]
                if val != int(trace[-1]["best_correct"]):
                    raise ValueError("Validation score not reproducible")
                # Round 1 is identical for all q. Count discretionary slots only.
                slots = sum(int(r["quota"]) for r in trace[1:])
                writer.writerow([s, t, mode, slots, val, len(vy), test, len(ty),
                                 " ".join(map(str, cols)), len(set(cols) & set(mask)),
                                 " ".join(map(str, mask))])
    dump(folder / "evaluation.json", hashes(folder, ("manifest.json", "summary.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("learn", "search", "evaluate", "all"), default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("replication_quota"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")

    def run_stages(mapper):
        if args.stage in ("learn", "all"):
            learn(args.out, mapper)
        if args.stage in ("search", "all"):
            select(args.out, mapper)

    if args.workers == 1 or args.stage == "evaluate":
        run_stages(map)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            run_stages(pool.map)
    if args.stage in ("evaluate", "all"):
        evaluate(args.out)
