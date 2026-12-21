"""Generate locked RoboDojo references with the actual DataFlow window operators."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from roboicl.paths import CODE, data_root
from roboicl.config import reference_path, load_task
from roboicl.reference_setting import load_reference_setting, reference_record

SETTING = "configs/references/one_shot_j12_b12.json"
PAIRS = ("pair_random", "pair_knn", "pair_mmr")
WINDOWS = ("official", "random", "uniform", "event_coverage")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def candidates(path, row):
    import h5py
    import numpy as np
    from roboicl.policy.reference_data import tensor_at
    from selection.types import WindowCandidate

    bounds = read(CODE / "configs/shared_harness.json")
    bounds["max_rotation_rad"] = (
        load_task(row["task"])
        .get("harness_overrides", {})
        .get("max_rotation_rad", bounds["max_rotation_rad"])
    )
    h = row["reference_horizon"]
    with h5py.File(path) as f:
        n = len(f["action/left_ee_poses"])
        if (
            n != row["source"]["total_frames"]
            or f["additional_info/frequency"][()] != 25
        ):
            raise ValueError("Source length or control frequency differs from protocol")
        # Cache the small pose streams only. RGB stays on disk.
        data = {
            f"{kind}/{arm}_ee_{field}": f[f"{kind}/{arm}_ee_{field}"][:]
            for arm in ("left", "right")
            for kind in ("state", "action")
            for field in ("poses", "joint_states")
        }
    for i in range(n - h):
        a = np.asarray(tensor_at(data, i, h))
        if not np.isfinite(a).all() or np.any(
            (a[:, [6, 13]] < 0) | (a[:, [6, 13]] > 1)
        ):
            continue
        events = 0
        for arm, offset in (("left", 0), ("right", 7)):
            speed = np.linalg.norm(a[:, offset : offset + 3], axis=1)
            angle = np.linalg.norm(a[:, offset + 3 : offset + 6], axis=1)
            if (
                speed.max() > bounds["max_translation_m"] + 1e-6
                or angle.max() > bounds["max_rotation_rad"] + 1e-6
            ):
                break
            opening = np.r_[
                data[f"state/{arm}_ee_joint_states"][i, 0], a[:, offset + 6]
            ]
            events += int(np.count_nonzero(abs(np.diff(opening)) >= 0.1))
            events += int(np.count_nonzero(np.diff(speed > 1e-4)))
        else:
            yield WindowCandidate(
                row["source"]["sha256"], i, i + h, i / 25, (i + h) / 25, events
            )


def refdir(task, method, seed):
    if method == "official":
        row = reference_record(load_reference_setting(SETTING), task)
        return reference_path(data_root(), task, row["reference_horizon"], 12)
    return (
        data_root()
        / "selected"
        / task
        / (
            f"random-{seed}"
            if method == "random"
            else (f"{method}-{seed}" if method in PAIRS else method)
        )
    )


def prepare(task, methods, seed):
    if methods == ["zero"]:
        return
    from roboicl.reference import build, verify
    from selection.operators import get_operator
    from selection.types import WindowRequest

    os.environ["ROBOICL_DATA_ROOT"] = str(data_root())
    if any(m in PAIRS for m in methods):
        from retrieval import pairs

        pairs(task, [m for m in methods if m in PAIRS], seed)
        methods = [m for m in methods if m not in PAIRS]
        if not methods:
            return
    base = load_reference_setting(SETTING)
    base.pop("_path")
    row = reference_record(base, task)
    src = row["source"]
    source = data_root() / src["install_path"]
    subprocess.run(
        [
            sys.executable,
            "setup/fetch_reference.py",
            task,
            "--data-root",
            str(data_root()),
        ],
        check=True,
        cwd=CODE,
    )
    pool = list(candidates(source, row)) if set(methods) - {"official", "zero"} else []
    seen = {tuple(row["selected_action_starts"]): "official"}
    for method in methods:
        if method in ("official", "zero"):
            continue
        selected = get_operator("window." + method).select(
            pool, WindowRequest(12, seed=seed)
        )
        starts = [s.item.start for s in selected.items]
        out = refdir(task, method, seed)
        manifest = copy.deepcopy(base)
        record = reference_record(manifest, task)
        record["selected_action_starts"] = starts
        manifest["id"] = f"dataflow-{task}-{out.name}-v1"
        manifest["train"].update(selector=method, implementation=selected.operator.name)
        report = dict(
            task=task,
            method=method,
            starts=starts,
            eligible=len(pool),
            events=[s.item.event_score for s in selected.items],
            same_as=seen.get(tuple(starts)),
            source_sha256=src["sha256"],
        )
        seen.setdefault(tuple(starts), method)
        if out.exists():
            if read(out / "setting.json") != manifest or not verify(out)["passed"]:
                raise ValueError(f"Stale reference, inspect {out}")
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                stage = Path(tmp) / "reference"
                build(
                    task,
                    source,
                    stage,
                    src["sha256"],
                    row["reference_horizon"],
                    12,
                    src["install_path"],
                    starts,
                    manifest["id"],
                )
                write(stage / "setting.json", manifest)
                write(stage / "selection.json", report)
                stage.rename(out)
        print(json.dumps(report), flush=True)
