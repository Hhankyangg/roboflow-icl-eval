"""Run paired, sequential RoboDojo experiments, isolating each attempt."""

import argparse
import collections
import csv
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

from prepare import (
    CODE,
    SETTING,
    PAIRS,
    WINDOWS,
    data_root,
    prepare,
    read,
    refdir,
    write,
)
from roboicl.paths import results_root
from roboicl.retrieval_pool import locked_pool
from roboicl.reference_setting import GENERALIZATION_TASKS, load_reference_setting, setting_for
from roboicl.policy.provider_compat import validate_endpoint


def expand(plan):
    setting = load_reference_setting(SETTING)
    refs = [r["task"] for r in setting["one_shot_references"]]
    opened = [r["task"] for r in setting["zero_shot_tasks"]]
    if plan["tasks"] == "available":
        plan["tasks"] = [t for t in refs if t != "organize_table"]
    if plan["tasks"] == "open":
        plan["tasks"] = opened
    if set(plan) != {"tasks", "methods", "seeds", "layouts", "selection_seed"}:
        raise ValueError("See plans/pilot.json for the exact plan schema")
    for name in ("tasks", "methods", "seeds", "layouts"):
        v = plan[name]
        if not isinstance(v, list) or not v or len(set(v)) != len(v):
            raise ValueError(f"Expected a non-empty unique list for {name}")
    if any(
        type(i) is not int or i < 0
        for i in plan["seeds"] + plan["layouts"] + [plan["selection_seed"]]
    ):
        raise ValueError("Expected nonnegative integer indices")
    if set(plan["methods"]) - set(WINDOWS) - set(PAIRS) - {"zero"}:
        raise ValueError("Unknown selection method")
    if set(plan["methods"]) & set(PAIRS):
        for task in plan["tasks"]:
            locked_pool(task)
    allowed = refs + opened if plan["methods"] == ["zero"] else refs + list(GENERALIZATION_TASKS)
    if set(plan["tasks"]) - set(allowed):
        raise ValueError("Unknown task or one-shot method requested on Open")
    return list(
        itertools.product(*(plan[k] for k in ("tasks", "seeds", "layouts", "methods")))
    )


def profile(task, method, seed, endpoint, model):
    base = "zero_shot_b25" if method == "zero" else "one_shot_j12_b12"
    p = read(CODE / f"configs/protocols/{base}.json")
    p.update(endpoint=endpoint, model=model)
    # AutoDL rejects the upstream 30m cache duration for this model.
    if model == "gpt-6.3-astra" and urlsplit(endpoint).hostname == "www.autodl.art":
        p["harness_overrides"]["prompt_cache_ttl"] = "5m"
    stream = os.getenv("ASTRA_STREAM", "1")
    if stream not in ("0", "1"):
        raise ValueError("ASTRA_STREAM must be 0 or 1")
    if stream == "0":
        p["provider_stream"] = False
    tool_choice = os.getenv("ASTRA_TOOL_CHOICE", "act")
    if tool_choice not in ("act", "required"):
        raise ValueError("ASTRA_TOOL_CHOICE must be act or required")
    if tool_choice == "required":
        p["harness_overrides"]["tool_choice"] = tool_choice
    calibration = os.getenv("ROBOICL_HEAD_INTRINSICS", "runtime")
    if calibration not in ("runtime", "robodojo"):
        raise ValueError("ROBOICL_HEAD_INTRINSICS must be runtime or robodojo")
    if calibration == "robodojo":
        p["harness_overrides"]["head_intrinsics"] = calibration
    if method == "official" and task in GENERALIZATION_TASKS:
        p.update(reference_setting=setting_for(task), id="reconstructed-generalization-v1")
    if method not in ("zero", "official"):
        p.update(
            reference_setting=str(refdir(task, method, seed) / "setting.json"),
            id="dataflow-" + method,
        )
    if method in PAIRS:
        p.update(shot_count=2, train_chunk_count=6)
    if os.getenv("ASTRA_REASONING_EFFORT"):
        effort = os.environ["ASTRA_REASONING_EFFORT"]
        if effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError("Invalid ASTRA_REASONING_EFFORT")
        p["harness_overrides"]["reasoning_effort"] = effort
    return p


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def score(attempt, layout):
    files = list(attempt.glob("*/status.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one status.json in {attempt}")
    status = read(files[0])
    if (
        status["status"] not in ("scored", "scored_with_error")
        or status["returncode"] != 0
    ):
        raise ValueError(f"Unscored attempt {attempt}")
    result = read(files[0].with_name("result.json"))
    (d,) = result["details"].values()
    if (
        d["layout_id"] != layout
        or type(d["success"]) is not bool
        or type(d["score"]) not in (int, float)
        or not 0 <= d["score"] <= 1
    ):
        raise ValueError(f"Invalid evaluator details in {attempt}")
    error = bool(
        result.get("policy_error")
        or d.get("policy_error")
        or d.get("interrupted")
        or status["status"] == "scored_with_error"
    )
    return dict(
        success=int(d["success"]),
        score100=d["score"] * 100,
        interrupted=int(error),
        path=str(files[0].parent),
    )


def summarize(root, jobs):
    rows, groups = [], collections.defaultdict(list)
    for case, folder, _ in jobs:
        t, s, l, m = case
        row = dict(task=t, seed=s, layout=l, method=m)
        result = folder / "done.json"
        if result.exists():
            row.update(score(folder / read(result)["attempt"], l))
        rows.append(row)
        groups[m].append(row)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames="task seed layout method success score100 interrupted path".split(),
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for m, items in groups.items():
        done = [r for r in items if "success" in r]
        summary[m] = dict(
            planned=len(items),
            scored=len(done),
            interrupted=sum(r["interrupted"] for r in done),
            success_rate=statistics.mean(r["success"] for r in done) if done else None,
            mean_score100=statistics.mean(r["score100"] for r in done)
            if done
            else None,
        )
    write(root / "summary.json", summary)
    print(root, json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices="plan prepare dry replay capture run report".split()
    )
    parser.add_argument("plan", nargs="?", default="smoke")
    parser.add_argument("--limit", type=int, help="Maximum new scored rollout attempts")
    args = parser.parse_args()
    path = (
        Path(args.plan)
        if args.plan.endswith(".json")
        else CODE / "plans" / (args.plan + ".json")
    )
    plan = read(path)
    cases = expand(plan)
    print(f"{len(cases)} rollouts", plan, flush=True)
    if args.phase == "plan":
        return
    seed = plan["selection_seed"]
    if args.phase == "prepare":
        for task in plan["tasks"]:
            prepare(task, plan["methods"], seed)
        return
    if args.phase == "run" and (
        args.limit is None or args.limit < 1 or not os.getenv("ASTRA_API_KEY")
    ):
        parser.error(
            "run requires ASTRA_API_KEY and --limit N (episodes, not API calls)"
        )
    endpoint = os.getenv("ASTRA_ENDPOINT", "")
    model = os.getenv("ASTRA_MODEL", "")
    if args.phase in ("run", "report") and not (endpoint and model):
        parser.error(
            "Set ASTRA_ENDPOINT and ASTRA_MODEL. Use the same settings for report."
        )
    endpoint = endpoint or "https://offline.invalid/v1/responses"
    model = model or "offline"
    parts = urlsplit(validate_endpoint("responses", endpoint))
    if (
        parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or (
            parts.scheme != "https" and parts.hostname not in ("localhost", "127.0.0.1")
        )
    ):
        parser.error("Use HTTPS (or localhost), no credentials/query string in URL")
    gpu = int(os.getenv("GPU", "0"))
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=CODE
    ).strip()
    root = results_root()
    jobs = []
    for case in cases:
        t, s, l, m = case
        p = profile(t, m, seed, endpoint, model)
        ref = None if m == "zero" else refdir(t, m, seed)
        starts = (
            read(ref / "selection.json")["starts"]
            if m not in ("official", "zero")
            else None
        )
        identity = dict(
            case=case,
            revision=revision,
            profile=p,
            starts=starts,
            assets=read(CODE / "configs/data.lock.json")["assets"]["revision"],
        )
        folder = root / "cases" / f"{t}_{m}_s{s}_l{l}_{digest(identity)}"
        cmd = [
            sys.executable,
            "-m",
            "roboicl.run",
            t,
            "--shots",
            str(p["shot_count"]),
            "--seed",
            str(s),
            "--layout",
            str(l),
            "--gpu",
            str(gpu),
            "--profile",
            str(folder / "profile.json"),
            "--data-root",
            str(data_root()),
        ]
        if ref:
            cmd += ["--reference", str(ref)]
        jobs.append((case, folder, cmd))
        if args.phase != "report":
            write(folder / "profile.json", p)
            write(folder / "identity.json", identity)
    report = root / "reports" / (path.stem + "-" + digest([str(j[1]) for j in jobs]))
    if args.phase == "report":
        return summarize(report, jobs)
    if args.phase in ("run", "capture"):
        if read(data_root() / ".roboicl-assets.json")["scope"] != "complete-tree":
            parser.error("Real runs need the complete asset installation")
        if subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=CODE):
            parser.error(
                "Tracked code changed. Commit the experiment version before execution."
            )
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = 0
        for case, folder, cmd in jobs:
            done = folder / "done.json"
            if args.phase == "run" and done.exists():
                score(folder / read(done)["attempt"], case[2])
                print("resume: already scored", case)
                continue
            print(args.phase, case, folder, flush=True)
            if args.phase in ("dry", "replay"):
                with (folder / "dry.json").open("w") as f:
                    subprocess.run(cmd + ["--dry-run"], stdout=f, check=True, cwd=CODE)
                if args.phase == "replay" and case[3] != "zero":
                    subprocess.run(
                        [sys.executable, "replay.py", str(folder / "dry.json")],
                        check=True,
                        cwd=CODE,
                    )
                continue
            with (folder / ".lock").open("a") as case_lock:
                fcntl.flock(case_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.phase == "run" and done.exists():
                    continue
                attempt = Path(tempfile.mkdtemp(prefix=args.phase + "-", dir=folder))
                cmd += ["--results-root", str(attempt)]
                if args.phase == "capture":
                    subprocess.run(cmd + ["--capture-only"], check=True, cwd=CODE)
                    return
                try:
                    subprocess.run(cmd, check=True, cwd=CODE)
                    result = score(attempt, case[2])
                    write(done, {"attempt": attempt.name, **result})
                finally:
                    summarize(report, jobs)
                if result["interrupted"]:
                    raise RuntimeError(
                        "Evaluator scored a policy interruption. Inspect logs before continuing."
                    )
                count += 1
                if count >= args.limit:
                    break
        if args.phase == "run":
            summarize(report, jobs)


if __name__ == "__main__":
    main()
