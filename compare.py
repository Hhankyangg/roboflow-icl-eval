"""Matched RoboDojo episode comparisons against an existing model's raw logs."""

import argparse
import csv
import json
import statistics
from pathlib import Path


def table(path, method):
    rows = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != method:
                continue
            key = (row["task"], int(row["seed"]), int(row["layout"]))
            if key in rows:
                raise ValueError(f"Duplicate {key} in {path}")
            if row["success"] not in ("0", "1") or row["interrupted"] not in ("0", "1"):
                raise ValueError(f"Unscored or invalid {key} in {path}")
            score = float(row["score100"])
            if not 0 <= score <= 100:
                raise ValueError(key)
            rows[key] = int(row["success"]), score, int(row["interrupted"])
    if not rows:
        raise ValueError(f"No rows for {method} in {path}")
    return rows


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("Task/seed/layout sets differ. Do not compare partial runs.")
    delta = [a[k][0] - b[k][0] for k in a]
    return dict(
        n=len(a),
        success_delta_pp=100 * statistics.mean(delta),
        score_delta=statistics.mean(a[k][1] - b[k][1] for k in a),
        wins=delta.count(1),
        losses=delta.count(-1),
        ties=delta.count(0),
        interruptions=[sum(v[2] for v in t.values()) for t in (a, b)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate_csv", "candidate", "baseline_csv", "baseline"):
        parser.add_argument(name)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                table(args.candidate_csv, args.candidate),
                table(args.baseline_csv, args.baseline),
            ),
            indent=2,
        )
    )
