"""Extracted DataFlow ContextPack helpers. Core storage is not required for playback."""

import json
from pathlib import Path


def json_bytes(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def safe_child(root, relative):
    if (
        not isinstance(relative, str)
        or not relative
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError(f"invalid relative asset path: {relative!r}")
    result = (Path(root) / relative).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError(f"asset leaves its publication: {relative!r}")
    return result
