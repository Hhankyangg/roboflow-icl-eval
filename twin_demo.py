"""Build a one-shot RoboTwin 2.0 ALOHA pack from the clean release's joint drive targets."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import yaml

from selection.benchmarks import Arm, BenchmarkProfile
from selection.context import ContextPack, SCHEMA, write_context
from selection.operators import get_operator
from selection.robotwin import CAMERAS, RoboTwinAdapter
from selection.types import WindowCandidate, WindowRequest

ORDER = ("cam_left_wrist", "cam_head", "cam_right_wrist")
SIDES = ("left", "right")
H = 2
K = 12


def rot(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def fk(urdf, cfg, arm, targets):
    """Map recorded ALOHA drive targets to RoboTwin get_arm_pose's source EE."""
    i = SIDES.index(arm)
    names = cfg["arm_joints_name"][i]
    root = cfg["robot_pose"][0]
    base = np.eye(4)
    base[:3, 3] = root[:3]
    base[:3, :3] = rot(root[3:]).as_matrix()
    chain = []
    by_child = {j.find("child").get("link"): j for j in urdf.findall("joint")}
    link = cfg["move_group"][i]
    while link in by_child:
        joint = by_child[link]
        chain.append(joint)
        link = joint.find("parent").get("link")
    transform = np.tile(base, (len(targets), 1, 1))
    for joint in reversed(chain):
        o = joint.find("origin")
        step = np.eye(4)
        step[:3, 3] = np.fromstring(o.get("xyz"), sep=" ")
        step[:3, :3] = Rotation.from_euler("xyz", np.fromstring(o.get("rpy"), sep=" ")).as_matrix()
        transform = transform @ step
        if joint.get("type") != "fixed":
            col = names.index(joint.get("name"))
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
            transform[:, :3, :3] = transform[:, :3, :3] @ Rotation.from_rotvec(targets[:, col, None] * axis).as_matrix()
    # FK gives link6 directly. global_trans_matrix converts SAPIEN's *joint*
    # frame to that link frame and would apply an extra half-turn here.
    orientation = transform[:, :3, :3] @ np.array(cfg["delta_matrix"])
    pos = transform[:, :3, 3] + orientation[:, :, 0] * (cfg["gripper_bias"] - 0.12)
    return np.column_stack((pos, np.roll(Rotation.from_matrix(orientation).as_quat(), 1, axis=1)))


def gripper_events(openings):
    """TRAIN only. Index transitions by their source frame, like window starts."""
    x = np.asarray(openings, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected normalized gripper drive targets")
    delta = np.diff(x)
    direction = np.where(np.abs(delta) > 1e-6, np.sign(delta), 0)
    markers = set()
    i = 0
    while i < len(delta):
        end = i + 1
        while end < len(delta) and direction[end] == direction[i]:
            end += 1
        distance = abs(x[end] - x[i])
        if direction[i] and distance >= 0.1 - 1e-9:
            # Mark the first command, half-travel crossing and last command
            # once each, regardless of the sampling rate or move duration.
            travel = np.abs(x[i + 1:end + 1] - x[i])
            half = i + int(np.argmax(travel >= distance / 2))
            markers.update((i, half, end - 1))
        i = end
    return sorted(markers)


def windows(states, commands, profile, key, markers):
    adapter = RoboTwinAdapter(profile)
    hz = profile.control_hz
    for t in range(len(states) - H):
        rows, events = [], 0
        for j in range(t, t + H):
            row = []
            for s in SIDES:
                name = s + "_ee_pose"
                prev = np.array((states if j == t else commands)[j][name])
                nxt = np.array(commands[j + 1][name])
                omega = (rot(nxt[3:]) * rot(prev[3:]).inv()).as_rotvec()
                row.extend([*(nxt[:3] - prev[:3]), *omega, commands[j+1][s + "_ee_joint_state"][0]])
            rows.append(row)
        a = np.asarray(rows)
        if any(np.linalg.norm(a[:, off:off+3], axis=1).max() > limit
               for off, limit in [(0, .03), (7, .03), (3, .15), (10, .15)]):
            continue
        for s, off in zip(SIDES, (0, 7)):
            events += sum(t <= j < t + H for j in markers[s])
            events += np.count_nonzero(np.diff(np.linalg.norm(a[:, off:off+3], axis=1) > 1e-4))
        for idx, target in enumerate(adapter.decode_actions(rows, states[t]), t + 1):
            for s in SIDES:
                k = s + "_ee_pose"
                x, y = target[k], commands[idx][k]
                if not np.allclose(x[:3], y[:3], atol=1e-7) or abs(np.dot(x[3:], y[3:])) < .999999:
                    raise ValueError("Command round trip failed")
        yield WindowCandidate(key, t, t+H, t/hz, (t+H)/hz, int(events)), a.tolist()


def training_caption(task, descriptions):
    """Use a fixed TRAIN caption, with no access to the evaluation scene."""
    if task == "adjust_bottle":
        return next(x for x in descriptions if "upright" in x.lower() and
                    not any(w in x.lower() for w in ("left", "right arm", "right hand", "without")))
    # Prefer the first side-neutral instruction from the demonstration.
    valid = [x.strip() for x in descriptions if x.strip() and "{" not in x]
    if not valid:
        raise ValueError("No usable TRAIN description")
    return next((x for x in valid if not any(w in x.lower().split() for w in ("left", "right"))), valid[0])


def prepare(root, demo, output, task="adjust_bottle", episode=0):
    sys.path.insert(0, str(root / "data"))
    from decode_image_bit import decode_image_bit
    src = demo / f"data/episode{episode}.hdf5"
    key = hashlib.sha256(src.read_bytes()).hexdigest()
    desc = json.loads((demo / f"instructions/episode{episode}.json").read_text())["seen"]
    # Keep TRAIN caption distinct from the LIVE instruction generated by the evaluator.
    caption = training_caption(task, desc)
    folder = root / "assets/embodiments/aloha-agilex"
    cfg = yaml.safe_load((folder / "config.yml").read_text())
    model = ElementTree.parse(folder / cfg["urdf_path"])
    profile = BenchmarkProfile("robotwin", tuple(Arm(s,f"arm.{s}.source_eef",tuple(range(6))) for s in SIDES),
        tuple((CAMERAS[k],k) for k in ORDER), 250 / 15, .03, .15, .055, image_layout="triptych",
        frame_description="RoboTwin ALOHA world source EE (get_arm_pose), nominal TRAIN sampling interval",
        execution_mode="waypoint")
    with h5py.File(src) as f:
        n = len(f["endpose/left_endpose"])
        states = [{} for _ in range(n)]
        commands = [{} for _ in range(n)]
        for s in SIDES:
            q = f[f"joint_action/{s}_arm"][:]
            goal = fk(model, cfg, s, q)
            obs = f[f"endpose/{s}_endpose"][:]
            gap = np.linalg.norm(obs[:,:3]-goal[:,:3], axis=1)
            angle = (rot(goal[:,3:])*rot(obs[:,3:]).inv()).magnitude()
            print(s,"FK error m/rad, median/max",np.median(gap),gap.max(),np.median(angle),angle.max())
            if np.median(gap) > .015 or np.median(angle) > .1:
                raise ValueError("Unexpected EE or quaternion convention")
            for i in range(n):
                states[i][s+"_arm_joint_state"] = q[i].tolist()
                states[i][s+"_ee_pose"] = obs[i].tolist()
                states[i][s+"_ee_joint_state"] = [float(f[f"endpose/{s}_gripper"][i])]
                commands[i][s+"_ee_pose"] = goal[i].tolist()
                commands[i][s+"_ee_joint_state"] = [float(f[f"joint_action/{s}_gripper"][i])]
        markers = {
            s: gripper_events([cmd[s + "_ee_joint_state"][0] for cmd in commands])
            for s in SIDES
        }
        items = list(windows(states, commands, profile, key, markers))
        pool = [x for x, _ in items]
        rows = {x.start:a for x,a in items}
        print("eligible",len(pool),"of",n-H,"events",sum(w.event_score for w in pool))
        if not pool or pool[0].start != 0 or pool[-1].stop != n-1:
            raise ValueError("Need valid start and terminal anchors")
        for folder_name, method, seed in (
            ("event_coverage", "event_coverage", 42),
            ("uniform", "uniform", 42),
            ("random", "random", 42),
            ("random_43", "random", 43),
            ("random_44", "random", 44),
        ):
            if task != "adjust_bottle" and seed != 42:
                continue
            selected = get_operator("window." + method).select(pool, WindowRequest(K, seed=seed))
            starts = [v.item.start for v in selected.items]
            assets = {}
            def observation(i):
                images = {}
                for k in ORDER:
                    array = decode_image_bit(f[f"observation/{CAMERAS[k]}/rgb"][i])
                    if array.shape != (240,320,3) or array.std() < 1:
                        raise ValueError("Unexpected demo camera")
                    buf = BytesIO()
                    Image.fromarray(array).save(buf,format="JPEG",quality=90,subsampling=0)
                    images[k] = path = f"assets/{k}_{i}.jpg"
                    assets[path] = buf.getvalue()
                return dict(frame=i,timestamp=i/profile.control_hz,images=images,state=states[i])
            examples = [dict(start=observation(t), result=observation(t+H),actions=rows[t]) for t in starts]
            provenance = dict(task=task,source=src.name,sha256=key,method=method,starts=starts,
                selection_seed=seed, gripper_rule="monotone_drive_v2",
                gripper_transitions=markers,
                gripper_events=[sum(t <= j < t + H for side in SIDES for j in markers[side])
                                for t in starts],
                targets="FK of joint drive targets at t+1, t+2", clock="nominal 250/15 Hz",
                events=[v.item.event_score for v in selected.items])
            document = dict(schema=SCHEMA,profile=profile.to_dict(),instruction=caption,horizon=H,
                 total_windows=K,episodes=[dict(key=key,total_frames=n,instruction=caption,examples=examples)],
                 budget=dict(max_images=50,reserved_live_images=6,max_text_bytes=400000),
                 provenance=provenance)
            write_context(ContextPack(document,assets),output/folder_name)
            print(folder_name, starts,provenance["events"])


def prepare_first_valid(root, demo, output, task, start=0):
    """Pick the first eligible TRAIN trajectory before any policy evaluation."""
    import tempfile

    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for episode in range(start, 50):
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / "contexts"
            try:
                prepare(root, demo, staged, task=task, episode=episode)
            except ValueError as exc:
                if str(exc) not in ("Need valid start and terminal anchors",
                                    "No usable TRAIN description",
                                    "not enough eligible action windows"):
                    raise
                print("Ineligible TRAIN", task, episode, str(exc))
                continue
            staged.rename(output)
            print("Selected TRAIN", task, episode)
            return episode
    raise ValueError(f"No eligible TRAIN episode for {task}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare a RoboTwin task from aloha-agilex_clean_50")
    for key in ["root", "demo", "output"]:
        parser.add_argument(key, type=Path)
    spec = json.loads((Path(__file__).parent / "configs/twin50.json").read_text())
    tasks = spec["tasks"]
    parser.add_argument("--task", choices=list(tasks), default="adjust_bottle")
    args = parser.parse_args()
    episode = tasks.get(args.task, {}).get("episode", spec["episode"])
    prepare_first_valid(args.root.resolve(), args.demo.resolve(), args.output.resolve(), args.task, episode)
