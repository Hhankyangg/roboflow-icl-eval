"""Read the same versioned TRAIN pool during selection and launch."""
import json
from .paths import CODE


def locked_pool(task):
    configs = CODE / "configs"
    original = json.loads((configs / "pool.json").read_text())
    excluded = []
    if task == original["task"]:
        pool = original
    else:
        others = json.loads((configs / "retrieval-pools.json").read_text())
        if task not in others["tasks"]:
            raise ValueError(f"No locked retrieval pool for {task}")
        excluded = others["excluded_initial_windows"].get(task, [])
        pool = dict(task=task, revision=others["revision"], episodes=others["tasks"][task])
    revision = json.loads((configs / "data.lock.json").read_text())["assets"]["revision"]
    episodes = pool["episodes"]
    if (pool["revision"] != revision or len(episodes) != 4
            or len({item["sha256"] for item in episodes}) != 4):
        raise ValueError(f"Unexpected retrieval pool for {task}")
    # Only skip recordings where frame zero fails the task's action constraints.
    indices = [i for i in range(4 + len(excluded)) if i not in excluded]
    if len(indices) != 4 or indices[-1] != 3 + len(excluded):
        raise ValueError(f"Invalid exclusion list for {task}")
    for i, item in zip(indices, episodes):
        expected = f"data/RoboDojo/{task}/arx_x5/data/episode_{i:07d}.hdf5"
        if item["episode"] != i or item["repository_path"] != expected:
            raise ValueError(f"Unexpected TRAIN source for {task}")
    return pool
