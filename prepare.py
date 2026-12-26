"""Generate locked RoboDojo references with the actual DataFlow window operators."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from dataclasses import replace

from roboicl.paths import CODE, data_root
from roboicl.config import reference_path, load_task
from roboicl.reference_setting import load_reference_setting, reference_record, setting_for

SETTING = "configs/references/one_shot_j12_b12.json"
PAIRS = ("pair_random", "pair_knn", "pair_mmr")
WINDOWS = ("official", "random", "uniform", "event_coverage", "action_diversity", "visual_change")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def with_visual_change(path, pool):
    """Read only TRAIN frames. Model inputs retain the original encoding."""
    import h5py
    import numpy as np
    from PIL import Image
    from roboicl.reference import decode_image_bit
    from roboicl.policy.astra_policy import CAMERAS

    frames = sorted({i for w in pool for i in (w.start, w.stop)})
    totals = np.zeros(len(pool), dtype=np.int64)
    with h5py.File(path) as f:
        for camera in CAMERAS:
            rgb = f[f"vision/{camera}/colors"]
            images = {}
            for i in frames:
                im = Image.fromarray(decode_image_bit(rgb[i])).convert("RGB")
                images[i] = np.asarray(im.resize((64, 48), Image.Resampling.BOX), dtype=np.int16)
            for j, window in enumerate(pool):
                totals[j] += np.abs(images[window.stop] - images[window.start]).sum()
    scale = len(CAMERAS) * 64 * 48 * 3 * 255
    return [replace(w, visual_change=int(total) / scale) for w, total in zip(pool, totals)]


def candidates(path, row, action_features=False):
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
        if action_features:
            feature = a.copy()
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
            if action_features:
                feature[:, offset : offset + 3] /= bounds["max_translation_m"]
                feature[:, offset + 3 : offset + 6] /= bounds["max_rotation_rad"]
                feature[:, offset + 6] = np.diff(opening)
        else:
            yield WindowCandidate(
                row["source"]["sha256"], i, i + h, i / 25, (i + h) / 25, events,
                action_feature=tuple(feature.ravel().tolist()) if action_features else None,
            )


def refdir(task, method, seed):
    if method == "official":
        row = reference_record(load_reference_setting(setting_for(task)), task)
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
    base = load_reference_setting(setting_for(task))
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
    pool = []
    if set(methods) - {"official", "zero"}:
        pool = list(candidates(source, row, action_features="action_diversity" in methods))
    if "visual_change" in methods:
        pool = with_visual_change(source, pool)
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
        if method in ("action_diversity", "visual_change"):
            report["scores"] = [s.score for s in selected.items]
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
