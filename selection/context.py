"""Portable context artifacts, semantic validation and atomic publication."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .benchmarks import BenchmarkProfile, CartesianAdapter, validate_horizon
from .source import json_bytes, safe_child

SCHEMA = "corepipe.icl.context.v1"


@dataclass(frozen=True)
class ContextPack:
    document: dict
    assets: dict[str, bytes]

    def __post_init__(self):
        # Own a JSON-native copy, so in-memory and relocated round trips agree.
        object.__setattr__(self, "document", json.loads(json_bytes(self.document)))
        object.__setattr__(self, "assets", dict(self.assets))


def image_count(document):
    profile = BenchmarkProfile.from_dict(document["profile"])
    per_observation = 1 if profile.image_layout == "triptych" else len(profile.cameras)
    return sum(
        (2 * len(e["examples"]) + int(e.get("terminal_observation") is not None))
        * per_observation
        for e in document["episodes"]
    )


def validate_context(pack):
    document, assets = pack.document, pack.assets
    json_bytes(document)  # Also rejects NaN/Inf in metadata and numeric values.
    if (
        document.get("schema") != SCHEMA
        or not isinstance(document.get("instruction"), str)
        or not document["instruction"].strip()
    ):
        raise ValueError("invalid ICL context schema or instruction")
    profile = BenchmarkProfile.from_dict(document["profile"])
    adapter = CartesianAdapter(profile)
    horizon = document["horizon"]
    validate_horizon(horizon)
    episodes = document.get("episodes")
    if (
        not isinstance(episodes, list)
        or not episodes
        or len({e["key"] for e in episodes}) != len(episodes)
    ):
        raise ValueError("context needs distinct episodes")
    used = set()

    def observation(value):
        if type(value["frame"]) is not int or value["frame"] < 0:
            raise ValueError("invalid context observation frame")
        if set(value["images"]) != {name for _, name in profile.cameras}:
            raise ValueError("context observation camera set differs from profile")
        for arm in profile.arms:
            state = value["state"]
            pose = np.asarray(state[f"{arm.side}_ee_pose"], dtype=float)
            grip = np.asarray(state[f"{arm.side}_ee_joint_state"], dtype=float)
            if (
                pose.shape != (7,)
                or not np.isfinite(pose).all()
                or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-5)
                or grip.shape != (1,)
                or not np.isfinite(grip).all()
                or not 0 <= grip[0] <= 1
            ):
                raise ValueError("invalid context state pose or gripper")
            if arm.joint_indices:
                joints = np.asarray(state[f"{arm.side}_arm_joint_state"], dtype=float)
                if (
                    joints.shape != (len(arm.joint_indices),)
                    or not np.isfinite(joints).all()
                ):
                    raise ValueError("invalid context joint state")
        for path in value["images"].values():
            if (
                not isinstance(path, str)
                or not path.startswith("assets/")
                or not path.endswith(".jpg")
            ):
                raise ValueError(
                    "context images must be stored below assets/ as JPEG files"
                )
            safe_child(Path("/context"), path)
            if path not in assets:
                raise ValueError(f"missing context image: {path}")
            with Image.open(BytesIO(assets[path])) as img:
                if img.format != "JPEG" or img.mode != "RGB":
                    raise ValueError("context images must be RGB JPEG")
                size = (320, 240) if profile.name == "robotwin" else (640, 480)
                if profile.image_layout == "triptych" and img.size != size:
                    raise ValueError(
                        f"triptych camera tiles must be native {size}"
                    )
                img.load()
            used.add(path)

    total = 0
    for episode in episodes:
        previous = -1
        examples = episode.get("examples", [])
        if (
            not examples
            or type(episode["total_frames"]) is not int
            or not episode["instruction"].strip()
        ):
            raise ValueError("invalid context episode")
        for example in examples:
            start, end = example["start"], example["result"]
            observation(start)
            observation(end)
            if (
                start["frame"] < previous
                or end["frame"] != start["frame"] + horizon
                or end["frame"] >= episode["total_frames"]
                or not np.isclose(
                    end["timestamp"] - start["timestamp"],
                    horizon / profile.control_hz,
                    atol=1e-6,
                )
            ):
                raise ValueError(
                    "context window is unordered, overlapping or has a mismatched clock"
                )
            if len(example["actions"]) != horizon:
                raise ValueError("context action horizon differs from observations")
            if any(
                type(v) not in (float, int) for row in example["actions"] for v in row
            ):
                raise ValueError(
                    "context actions must contain numeric values, not booleans"
                )
            adapter.decode_actions(example["actions"], start["state"])
            previous = end["frame"]
            total += 1
        terminal = episode.get("terminal_observation")
        if terminal is not None:
            observation(terminal)
            if (
                terminal["frame"] != episode["total_frames"] - 1
                or terminal["frame"] <= previous
            ):
                raise ValueError(
                    "extra terminal observation must be the true final frame after all chunks"
                )
    if total != document["total_windows"] or used != set(assets):
        raise ValueError("context window count or asset inventory mismatch")
    budget = document["budget"]
    if (
        type(budget["max_images"]) is not int
        or type(budget["reserved_live_images"]) is not int
        or budget["max_images"] < 1
        or budget["reserved_live_images"] < 0
        or image_count(document) + budget["reserved_live_images"] > budget["max_images"]
    ):
        raise ValueError("context plus reserved LIVE images exceeds image budget")
    if (
        type(budget["max_text_bytes"]) is not int
        or budget["max_text_bytes"] < 1
        or len(json_bytes(document)) > budget["max_text_bytes"]
    ):
        raise ValueError("context exceeds conservative serialized-text budget")
    return profile


def write_context(pack, output):
    """Validate all inputs, build privately, then publish once to a new directory."""
    pack = ContextPack(pack.document, pack.assets)
    validate_context(pack)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"context output must be new: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    document = deepcopy(pack.document)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as directory:
        staged = Path(directory) / "context"
        staged.mkdir()
        data = {"context.json": json_bytes(document), **pack.assets}
        for relative, content in data.items():
            path = safe_child(staged, relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        seal = {
            "schema": SCHEMA,
            "files": {
                k: hashlib.sha256(v).hexdigest() for k, v in sorted(data.items())
            },
        }
        (staged / "complete.json").write_bytes(json_bytes(seal))
        # A concurrent creator must not be overwritten, even with an empty dir.
        with output.with_name(f".{output.name}.publish.lock").open("a") as lock:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"context output already exists: {output}")
            os.rename(staged, output)
    return output


def load_context(root):
    root = Path(root).resolve()
    seal = json.loads((root / "complete.json").read_text())
    if seal.get("schema") != SCHEMA or "context.json" not in seal.get("files", {}):
        raise ValueError("unsealed ICL context")
    files = {}
    for relative, digest in seal["files"].items():
        path = safe_child(root, relative)
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"context file hash mismatch: {relative}")
        files[relative] = content
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(files) | {"complete.json"}:
        raise ValueError("context has unsealed extra files")
    document = json.loads(files.pop("context.json"))
    pack = ContextPack(document, files)
    validate_context(pack)
    return pack
