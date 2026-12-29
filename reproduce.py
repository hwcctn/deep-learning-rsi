"""Audit packaged logs, or refit and compare experiments in a fresh directory."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# Study, runner, original directory, audit script, plot script, generated charts.
STUDIES = {
    "digits": ("run.py", "results", "audit.py", "plot.py", ("learning.svg", "selection.svg")),
    "prior": ("prior.py", "results_prior", "audit_prior.py", "plot_prior.py", ("feedback_gain.svg",)),
    "xor": ("xor.py", "results_xor", "audit_xor.py", "plot_xor.py", ("discovery.svg",)),
    "quota": ("quota.py", "results_quota", "audit_quota.py", "plot_quota.py", ("quota.svg",)),
    "shift": ("shift.py", "results_shift", "audit_shift.py", "plot_shift.py", ("shift.svg",)),
    "review": ("review.py", "results_review", "audit_review.py", "plot_review.py", ("review.svg",)),
}


def call(*args):
    print(">", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def reproduce(study="all", out=None, workers=1):
    if workers < 1 or study not in ("all", *STUDIES):
        raise ValueError("Invalid study or worker count")
    if out is not None:
        out = Path(out).resolve()
        out.mkdir(parents=True, exist_ok=False)
    for name, (runner, original, audit, plot, charts) in STUDIES.items():
        if study != "all" and name != study:
            continue
        baseline = ["--baseline", "results"] if name == "prior" else []
        if out is None:
            call(audit, original, *baseline)
            if name == "quota":
                call("checkpoints.py", original, "--audit")
            continue
        target = out / original
        jobs = ["--workers", str(workers)] if name in ("xor", "quota", "shift", "review") else []
        call(runner, "--out", target, *jobs)
        call(audit, original, *baseline, "--compare", target)
        if name == "quota":
            call("checkpoints.py", target, *jobs)
            call("checkpoints.py", original, "--compare", target)
        call(plot, target)
        for filename in charts:
            if (target/filename).read_bytes() != (ROOT/original/filename).read_bytes():
                raise ValueError(f"Chart differs: {target/filename}")
        print(name, "charts match", flush=True)
    print("Log replay passed (no training)." if out is None else
          f"Refit and comparison passed. New files: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", *STUDIES), default="all")
    parser.add_argument("--out", type=Path, help="Refit in a new directory. Omit for replay only.")
    parser.add_argument("--workers", type=int, default=1, help="Workers for the synthetic studies")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    if args.out is not None and args.out.exists():
        parser.error("Choose a new directory; existing runs are never overwritten")
    reproduce(args.study, args.out, args.workers)
