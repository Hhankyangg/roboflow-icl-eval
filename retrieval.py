"""Two-shot paired retrieval using a task prototype from TRAIN RGB alone."""

from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np
import h5py
from PIL import Image

from prepare import (
    setting_for,
    candidates,
    data_root,
    load_reference_setting,
    read,
    refdir,
    reference_record,
    write,
)
from roboicl.retrieval_pool import locked_pool
from roboicl.reference import build, decode_image_bit, file_sha256
from roboicl.policy.train_reference_bundle import bundle_digest, verify_reference_bundle
from roboicl.policy.train_reference_checks import (
    train_calibration_profile,
    training_summary,
)
from selection.types import (
    EpisodeCandidate,
    EpisodeRequest,
    SelectionQuery,
    WindowRequest,
)
from selection.operators import get_operator


def source_for(item, pool):
    source = (
        data_root()
        / ("runtime-data" if pool["task"] == "deposit_coin" else "retrieval-data")
        / pool["task"]
        / "train"
        / Path(item["repository_path"]).name
    )
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{endpoint}/datasets/RoboDojo-Benchmark/RoboDojo/resolve/{pool['revision']}/{item['repository_path']}"
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            partial = Path(tmp) / source.name
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    "--max-time",
                    "1800",
                    "-o",
                    str(partial),
                    url,
                ],
                check=True,
            )
            if file_sha256(partial) != item["sha256"]:
                raise ValueError(f"Unexpected download: {source.name}")
            partial.replace(source)
    if file_sha256(source) != item["sha256"]:
        raise ValueError(f"Source hash mismatch: {source}")
    return source


def pairs(task, methods, seed):
    pool = locked_pool(task)
    row = reference_record(load_reference_setting(setting_for(task)), task)
    h = row["reference_horizon"]
    choices, children = [], {}
    with tempfile.TemporaryDirectory() as scratch:
        for item in pool["episodes"]:
            source = source_for(item, pool)
            key = item["sha256"]
            with h5py.File(source) as f:
                rgb = decode_image_bit(f["vision/cam_head/colors"][0])
                x = np.asarray(
                    Image.fromarray(rgb).resize((32, 24), Image.Resampling.BOX),
                    dtype=float,
                ).ravel()
                x /= np.linalg.norm(x)
                n = len(f["action/left_ee_poses"])
            windows = list(
                candidates(source, dict(row, source=dict(item, total_frames=n)))
            )
            selected = get_operator("window.uniform").select(windows, WindowRequest(6))
            starts = [s.item.start for s in selected.items]
            out = Path(scratch) / key
            build(
                task,
                source,
                out,
                key,
                h,
                6,
                str(source.relative_to(data_root())),
                starts,
                "pair-child",
            )
            single = read(out / "train_reference_bundle.json")
            children[key] = single["episodes"][0]
            choices.append(
                EpisodeCandidate(
                    key, single["instruction"], tuple(windows), tuple(x.tolist())
                )
            )
    centroid = np.mean([c.embedding for c in choices], axis=0)
    request = EpisodeRequest(
        2, SelectionQuery(single["instruction"], tuple(centroid.tolist())), seed=seed
    )
    for method in methods:
        op = get_operator("episode." + method.removeprefix("pair_"))
        items = op.select(choices, request).items
        episodes = [children[i.item] for i in items]
        refs = [
            dict(
                episode=e["source_episode"],
                sha256=e["sha256"],
                starts=e["selected_action_starts"],
            )
            for e in episodes
        ]
        setting = dict(
            schema="dataflow.pair.v1",
            task=task,
            method=method,
            pool=pool,
            seed=seed,
            query="mean L2-normalized TRAIN head RGB frame 0, BOX 32x24",
            relevance_weight=request.relevance_weight,
            references=refs,
        )
        bundle = dict(
            single,
            episodes=episodes,
            examples=[a for e in episodes for a in e["examples"]],
            n_shots=2,
            train_image_count=24,
            reference_setting_id=method,
            source_sha256s=[r["sha256"] for r in refs],
            source_episode_list=[r["episode"] for r in refs],
        )
        bundle["sha256"] = bundle_digest(bundle)
        report = verify_reference_bundle(bundle, train_calibration_profile())
        dest = refdir(task, method, seed)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if (
                read(dest / "setting.json") != setting
                or read(dest / "train_reference_bundle.json") != bundle
            ):
                raise ValueError(f"Stale pair at {dest}")
        else:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp) / "reference"
                write(stage / "setting.json", setting)
                write(
                    stage / "selection.json",
                    dict(starts=refs, scores=[i.score for i in items]),
                )
                write(stage / "train_reference_bundle.json", bundle)
                write(stage / "verification.json", training_summary(report))
                stage.rename(dest)
        print(method, bundle["source_episode_list"], flush=True)
