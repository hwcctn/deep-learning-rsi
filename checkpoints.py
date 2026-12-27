"""Post-hoc transfer check. Evaluate earlier rules without selecting a winner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
from statistics import mean

import quota as q
from audit_quota import records, read_csv, replay, require

HEAD = ("seed", "task", "batch", "val_correct", "test_correct", "n_test")
OUT = "history"


def plan(root):
    """Reuse runs only for identical decisions at every possible state."""
    q.check_search(root)
    policies = q.load(root, "policies.json")

    def signature(p):
        return tuple(p[k] for k in ("field", "threshold", "left", "right"))

    last = signature(policies[-1]["policy"])
    used = {last: "learned"}
    for n in (0, 4, 8):
        used.setdefault((None, None, n, n), "fixed"+str(n))
    sources, new = ["fixed4"], {}
    for rec in policies:
        p, batch = rec["policy"], rec["batch"]
        source = used.setdefault(signature(p), f"batch{batch}")
        if source.startswith("batch"):
            new.setdefault(source, p)
        sources.append(source)
    return sources, new


def run_one(args):
    s, t, policies = args
    model = q.BinaryMLP(*q.data(s, t, "train"), s)
    vx, vy = q.data(s, t, "val")

    def score(mask):
        return int((q.predict(model.fit(mask), vx, mask) == vy).sum())

    return {name: [dict(task=t, **r) for r in q.trajectory(s, "learned", p, score)]
            for name, p in policies.items()}


def inventory(root, new):
    names = [OUT+"/"+name+".jsonl" for name in new]
    code = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return dict(script=hashlib.sha256(code).hexdigest(),
                traces=q.hashes(root, ["manifest.json", *names]))


def generate(root, mapper):
    sources, new = plan(root)
    folder = root / OUT
    folder.mkdir(exist_ok=False)
    tasks = [(s, t, new) for s in q.HELD for t in q.TASKS]
    for result in mapper(run_one, tasks):
        for name, trace in result.items():
            with (folder / (name+".jsonl")).open("a", encoding="utf-8", newline="\n") as f:
                f.writelines(q.log_line(r) for r in trace)
    q.dump(folder / "manifest.json", inventory(root, new))
    # All selections are recorded. Only now use test examples and published scores.
    extra = {name: records(folder, name+".jsonl") for name in new}
    scores = original(root)
    with (folder / "summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEAD)
        for i, (s, t, _) in enumerate(tasks):
            model = q.BinaryMLP(*q.data(s, t, "train"), s)
            vx, vy = q.data(s, t, "val")
            tx, ty = q.data(s, t, "test")
            for name, log in extra.items():
                winner = log[(i+1)*q.ROUNDS-1]
                mask = winner["best_mask"]
                params = model.fit(mask)
                val = int((q.predict(params, vx, mask) == vy).sum())
                test = int((q.predict(params, tx, mask) == ty).sum())
                require(val == winner["best_correct"], "Refit mismatch")
                scores[s, t, name] = (val, test)
            for batch, name in enumerate(sources):
                writer.writerow([s, t, batch, *scores[s, t, name], len(ty)])
    q.dump(folder / "evaluation.json", q.hashes(folder, ("summary.csv", "manifest.json")))


def original(root):
    require(q.load(root, "evaluation.json") == q.hashes(root, ("manifest.json", "summary.csv")),
            "Main evaluation changed")
    return {(int(r["seed"]), r["task"], r["mode"]):
            (int(r["val_correct"]), int(r["test_correct"]))
            for r in read_csv(root, "summary.csv", q.SUMMARY)}


def audit(root):
    sources, new = plan(root)
    folder = root / OUT
    require(q.load(folder, "manifest.json") == inventory(root, new), "History changed")
    require(q.load(folder, "evaluation.json") == q.hashes(folder, ("summary.csv", "manifest.json")),
            "History evaluation changed")
    scores = original(root)
    tasks = [(s, t) for s in q.HELD for t in q.TASKS]
    logs = {name: records(folder, name+".jsonl") for name in new}
    require(all(len(log) == len(tasks)*q.ROUNDS for log in logs.values()), "Wrong budget")
    rows = read_csv(folder, "summary.csv", HEAD)
    require(len(rows) == len(tasks)*len(sources), "Wrong number of scores")
    for i, (s, t) in enumerate(tasks):
        for name, log in logs.items():
            trace = log[i*q.ROUNDS:(i+1)*q.ROUNDS]
            replay(trace, s, t, "learned", new[name])
            scores[s, t, name] = trace[-1]["best_correct"], None
        for batch, name in enumerate(sources):
            r = rows[i*len(sources)+batch]
            val, test = scores[s, t, name]
            if test is None:
                test = int(r["test_correct"])
                require(0 <= test <= q.SIZES["test"], "Invalid test count")
                scores[s, t, name] = val, test
            require(list(r.values()) == list(map(str, (s, t, batch, val, test, q.SIZES["test"]))),
                    "Incorrect checkpoint mapping")
    for batch, name in enumerate(sources):
        acc = [mean(scores[s, t, name][1] * 100 / q.SIZES["test"] for s in q.HELD)
               for t in q.TASKS]
        print(f"Batch {batch} ({name}): xor {acc[0]:.4f}%, vote {acc[1]:.4f}%, "
              f"balanced {mean(acc):.4f}%")
    return [*(n+".jsonl" for n in new), "summary.csv"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit", action="store_true", help="Only replay recorded runs")
    parser.add_argument("--compare", type=Path, help="Check an independent run; implies --audit")
    args = parser.parse_args()
    if not args.audit and not args.compare:
        if args.workers == 1:
            generate(args.root, map)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                generate(args.root, pool.map)
    files = audit(args.root)
    if args.compare:
        audit(args.compare)
        require(q.hashes(args.root / OUT, files) == q.hashes(args.compare / OUT, files),
                "Checkpoint rerun differs")
        print("All checkpoint data match byte for byte.")
