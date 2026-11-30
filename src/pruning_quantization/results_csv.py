"""Read and write results CSVs, and pick the best configuration for later experiments.

    python results_csv.py best --stage e3b,e3c --keys criterion ratios --exclude prune=fine
prints the winner as run.py flags, e.g. "--criterion l1 --ratios sens".
"""

import argparse
import csv
import fcntl
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results" / "results.csv"
SELECTION_SETS = ("val_serengeti", "val_gzcd")
SPEEDUPS = (2, 3, 4)  # compare pruning at 2×, 3×, and 4× fewer MACs
BITOPS_BUDGET = 1.10  # mixed INT8/FP16 may use up to 10% more BitOPs than all-INT8
FP16_GAIN = 0.005  # min val mAP gain for more FP16 blocks


def read_rows(path=RESULTS):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_rows(rows, path=RESULTS):
    """Append rows under a file lock, since array tasks write at the same time. New columns rewrite the header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = read_rows(path)
        header = list(existing[0].keys()) if existing else []
        new = [k for r in rows for k in r if k not in header]
        header += list(dict.fromkeys(new))
        mode = "w" if new or not existing else "a"
        with open(path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=header, restval="")
            if mode == "w":
                writer.writeheader()
                writer.writerows(existing)
            writer.writerows(rows)


def write_csv(path, rows):
    """Write rows (dicts with the same keys) as a CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def read_csv(path):
    """Read a CSV from write_csv, with numbers parsed."""
    return pd.read_csv(path, keep_default_na=False).to_dict("records")


def best(stages, keys, path=RESULTS, exclude=None):
    """
    Pick the configuration (runs sharing the `keys` values) with the highest score; within FP16_GAIN of the best, the
    fewest FP16 blocks wins.
    :param stages: comma-separated stage ids
    :param exclude: {column: value} of runs that can't win
    :return: {key: winning value}
    """
    scores = config_scores(stages, keys, path, exclude)
    if not scores:
        raise SystemExit(f"no complete {stages} results on {SELECTION_SETS}")
    winner = max(sorted(scores), key=scores.get)  # ties go to the first in sorted order
    if "fp16_layers" in keys:
        k = keys.index("fp16_layers")
        close = [cfg for cfg in sorted(scores) if scores[cfg] >= scores[winner] - FP16_GAIN]
        winner = min(close, key=lambda cfg: (int(cfg[k] or 0), -scores[cfg]))
    return dict(zip(keys, winner))


def config_scores(stages, keys, path=RESULTS, exclude=None):
    """
    Score each configuration by val mAP, averaged over the selection sets.
    - Pruning: val mAP interpolated on log(MACs) at each of SPEEDUPS, averaged. It must reach every budget.
    - INT8 runs over BITOPS_BUDGET × all-INT8 BitOPs don't count.
    - A configuration needs results for every (eval set, input size) its rivals have.
    :return: {tuple of key values: score}
    """
    stages = set(stages.split(","))
    rows = read_rows(path)
    runs = defaultdict(lambda: defaultdict(list))  # configuration → eval set → rows
    for r in rows:
        if r.get("stage") not in stages or r.get("eval_set") not in SELECTION_SETS or r.get("mAP") in ("", None):
            continue
        if any(r.get(k) == v for k, v in (exclude or {}).items()):
            continue
        if r.get("w_bits") == "8" and float(r["bitops"]) > BITOPS_BUDGET * 8 * 8 * float(r["macs"]):
            continue
        runs[tuple(r.get(k, "") for k in keys)][r["eval_set"]].append(r)
    required = set().union(*(_cells(by_set) for by_set in runs.values()))
    scores = {}
    for cfg, by_set in runs.items():
        per_set = [_set_score(rows, set_rows) for set_rows in by_set.values()]
        if _cells(by_set) == required and not any(math.isnan(x) for x in per_set):
            scores[cfg] = sum(per_set) / len(per_set)
    return scores


def _cells(by_set):
    """The (eval set, input size) pairs a configuration has results for."""
    return {(eval_set, r["img"]) for eval_set, set_rows in by_set.items() for r in set_rows}


def _set_score(rows, set_rows):
    """A configuration's val mAP on one eval set: at the MAC budgets if pruned, else the mean."""
    maps = [float(r["mAP"]) for r in set_rows]
    if not any(r.get("pct") for r in set_rows):
        return sum(maps) / len(maps)
    first = set_rows[0]
    unpruned = max(  # the unpruned model at the same input size
        float(r["macs"]) for r in rows if r.get("img") == first["img"] and r.get("base_model") == first["base_model"] and not r.get("prune")
    )
    log_macs, maps = zip(*sorted((math.log(float(r["macs"])), m) for r, m in zip(set_rows, maps)))
    budgets = [math.log(unpruned / s) for s in SPEEDUPS]
    if min(budgets) < log_macs[0] or max(budgets) > log_macs[-1]:
        return float("nan")  # doesn't reach every budget
    return float(np.mean(np.interp(budgets, log_macs, maps)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    b = p.add_subparsers(required=True).add_parser("best")
    b.add_argument("--stage", required=True, help="stage id(s), comma-separated")
    b.add_argument("--keys", nargs="+", required=True, help="run.py settings (argparse names, e.g. w_gran)")
    b.add_argument("--path", default=str(RESULTS))
    b.add_argument("--exclude", nargs="*", default=[], help="column=value pairs of runs that are not candidates")
    a = p.parse_args()
    winner = best(a.stage, a.keys, a.path, exclude=dict(e.split("=", 1) for e in a.exclude))
    print(" ".join(f"--{k.replace('_', '-')} {v}" for k, v in winner.items() if v))


if __name__ == "__main__":
    main()
