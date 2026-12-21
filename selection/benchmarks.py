"""Benchmark profiles and Cartesian adapters, independent of any simulator."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from .types import positive_int


@dataclass(frozen=True)
class Arm:
    side: str
    endpoint: str
    joint_indices: tuple[int, ...] = ()

    def __post_init__(self):
        if self.side not in ("left", "right") or self.endpoint not in (
            f"arm.{self.side}.flange",
            f"arm.{self.side}.tcp",
            f"arm.{self.side}.source_eef",
        ):
            raise ValueError(
                "arm needs a left/right side and a known flange/tcp/source_eef endpoint"
            )
        object.__setattr__(self, "joint_indices", tuple(self.joint_indices))
        if len(set(self.joint_indices)) != len(self.joint_indices) or any(
            type(i) is not int or not 0 <= i < 8 for i in self.joint_indices
        ):
            raise ValueError(
                "joint_indices must be distinct Core joint indices in [0, 7]"
            )

    @property
    def state_pose(self):
        return f"observation.state.endpoint.{self.endpoint}.pose"

    @property
    def command_pose(self):
        return f"command.endpoint.{self.endpoint}.pose"

    @property
    def state_gripper(self):
        return f"observation.state.gripper.{self.side}.opening"

    @property
    def command_gripper(self):
        return f"command.gripper.{self.side}.opening"

    @property
    def joints(self):
        return f"observation.state.arm.{self.side}.joint_position"


@dataclass(frozen=True)
class BenchmarkProfile:
    name: str
    arms: tuple[Arm, ...]
    # (Core slot without observation.images., policy camera name).
    cameras: tuple[tuple[str, str], ...]
    control_hz: float
    max_translation_m: float
    max_rotation_rad: float
    video_max_error_s: float
    image_layout: str = "separate"
    # Explicit reviewed rigid mapping from Core's episode frame to policy frame.
    policy_from_core: tuple[tuple[float, ...], ...] = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    frame_description: str = "Core episode FLU frame"
    # control_hz describes the training rows. A native waypoint planner does
    # not promise that dispatching one target advances by 1/control_hz seconds.
    execution_mode: str = "fixed_rate"

    def __post_init__(self):
        object.__setattr__(self, "arms", tuple(self.arms))
        object.__setattr__(self, "cameras", tuple(tuple(c) for c in self.cameras))
        transform = np.asarray(self.policy_from_core, dtype=float)
        if (
            transform.shape != (4, 4)
            or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(
                transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-7
            )
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1)
        ):
            raise ValueError("policy_from_core must be a finite proper rigid transform")
        object.__setattr__(
            self,
            "policy_from_core",
            tuple(tuple(float(v) for v in row) for row in transform),
        )
        if (
            not self.name
            or not self.frame_description
            or not self.arms
            or len({a.side for a in self.arms}) != len(self.arms)
        ):
            raise ValueError(
                "profile requires a name, frame description and distinct arms"
            )
        if (
            not self.cameras
            or any(
                len(c) != 2 or any(not isinstance(s, str) or not s for s in c)
                for c in self.cameras
            )
            or len({c[0] for c in self.cameras}) != len(self.cameras)
            or len({c[1] for c in self.cameras}) != len(self.cameras)
        ):
            raise ValueError(
                "camera mapping must contain distinct nonempty source and policy names"
            )
        if any(
            not math.isfinite(v) or v <= 0
            for v in (
                self.control_hz,
                self.max_translation_m,
                self.max_rotation_rad,
                self.video_max_error_s,
            )
        ):
            raise ValueError(
                "rates, motion limits and video tolerance must be finite and positive"
            )
        if self.image_layout not in ("separate", "triptych"):
            raise ValueError("image_layout must be separate or triptych")
        if self.execution_mode not in ("fixed_rate", "waypoint"):
            raise ValueError("execution_mode must be fixed_rate or waypoint")
        if self.image_layout == "triptych" and tuple(c[1] for c in self.cameras) != (
            "cam_left_wrist",
            "cam_head",
            "cam_right_wrist",
        ):
            raise ValueError("triptych order must be left wrist, head, right wrist")

    @property
    def action_dim(self):
        return len(self.arms) * 7

    @property
    def state_columns(self):
        return tuple(
            k
            for a in self.arms
            for k in (
                a.state_pose,
                a.state_gripper,
                *((a.joints,) if a.joint_indices else ()),
            )
        )

    @property
    def command_columns(self):
        return tuple(k for a in self.arms for k in (a.command_pose, a.command_gripper))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        data = dict(value)
        data["arms"] = tuple(Arm(**a) for a in data["arms"])
        return cls(**data)


class BenchmarkAdapter(Protocol):
    profile: BenchmarkProfile

    def to_policy_observation(self, native_obs, *, step, feedback=None) -> dict: ...
    def to_native_action(self, target, *, native_obs=None): ...
    def to_policy_action(self, native_action) -> dict: ...


class CartesianAdapter:
    """Core absolute command poses -> world-delta demonstrations and absolute targets.

    Native adapters consume the resulting named position/quaternion targets. No
    state differences are substituted for absent source control commands.
    """

    def __init__(self, profile: BenchmarkProfile):
        self.profile = profile

    def pose(self, value):
        pose = np.asarray(value, dtype=float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise ValueError("Core pose must contain six finite values")
        transform = np.asarray(self.profile.policy_from_core)
        position = transform[:3, :3] @ pose[:3] + transform[:3, 3]
        rotation = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_rotvec(
            pose[3:]
        )
        return position, rotation

    def observation_state(self, columns, index):
        state = {}
        for arm in self.profile.arms:
            position, rotation = self.pose(columns[arm.state_pose][index])
            state[f"{arm.side}_ee_pose"] = [
                *position.tolist(),
                *rotation.as_quat(scalar_first=True).tolist(),
            ]
            state[f"{arm.side}_ee_joint_state"] = np.asarray(
                columns[arm.state_gripper][index], dtype=float
            ).tolist()
            if arm.joint_indices:
                state[f"{arm.side}_arm_joint_state"] = np.asarray(
                    columns[arm.joints][index], dtype=float
                )[list(arm.joint_indices)].tolist()
        return state

    def action_tensor(self, columns, start, stop):
        rows = []
        previous = {
            a.side: self.pose(columns[a.state_pose][start]) for a in self.profile.arms
        }
        for index in range(start, stop):
            row = []
            for arm in self.profile.arms:
                position, rotation = self.pose(columns[arm.command_pose][index])
                old_position, old_rotation = previous[arm.side]
                delta_position = position - old_position
                delta_rotation = (rotation * old_rotation.inv()).as_rotvec()
                gripper = float(
                    np.asarray(columns[arm.command_gripper][index]).reshape(-1)[0]
                )
                if (
                    np.linalg.norm(delta_position)
                    > self.profile.max_translation_m + 1e-7
                    or np.linalg.norm(delta_rotation)
                    > self.profile.max_rotation_rad + 1e-7
                    or not 0 <= gripper <= 1
                ):
                    raise ValueError(
                        "source action exceeds benchmark motion/gripper bounds"
                    )
                row.extend(
                    [*delta_position.tolist(), *delta_rotation.tolist(), gripper]
                )
                previous[arm.side] = position, rotation
            rows.append(row)
        return rows

    def decode_actions(self, tensor, state):
        values = np.asarray(tensor, dtype=float)
        if (
            values.ndim != 2
            or values.shape[1] != self.profile.action_dim
            or not len(values)
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid policy action tensor")
        targets = {
            a.side: np.asarray(state[f"{a.side}_ee_pose"], dtype=float)
            for a in self.profile.arms
        }
        result = []
        for row in values:
            command = {}
            for i, arm in enumerate(self.profile.arms):
                block, old = row[7 * i : 7 * i + 7], targets[arm.side]
                if (
                    old.shape != (7,)
                    or not np.isfinite(old).all()
                    or not np.isclose(np.linalg.norm(old[3:]), 1, atol=1e-5)
                    or np.linalg.norm(block[:3]) > self.profile.max_translation_m + 1e-7
                    or np.linalg.norm(block[3:6]) > self.profile.max_rotation_rad + 1e-7
                    or not 0 <= block[6] <= 1
                ):
                    raise ValueError(
                        "invalid observed pose or out-of-bounds policy action"
                    )
                rotation = Rotation.from_rotvec(block[3:6]) * Rotation.from_quat(
                    old[3:], scalar_first=True
                )
                target = np.r_[old[:3] + block[:3], rotation.as_quat(scalar_first=True)]
                targets[arm.side] = target
                command[f"{arm.side}_ee_pose"] = target.tolist()
                command[f"{arm.side}_ee_joint_state"] = [float(block[6])]
            result.append(command)
        return result

    def to_native_action(self, target, *, native_obs=None):
        return {k: np.asarray(v, dtype=np.float32) for k, v in target.items()}

    def to_policy_action(self, native_action):
        return {
            k: np.asarray(v, dtype=float).tolist() for k, v in native_action.items()
        }


class RoboDojoAdapter(CartesianAdapter):
    """Native RoboDojo observation and absolute-target action dictionaries."""

    def __init__(self, profile):
        super().__init__(profile)
        if profile.frame_description.startswith("REVIEW REQUIRED"):
            raise ValueError(
                "review the Core-to-RoboDojo frame transform and replace the profile template description"
            )
        if (
            [a.side for a in profile.arms] != ["left", "right"]
            or profile.control_hz != 25
            or any(
                a.endpoint != f"arm.{a.side}.flange" or len(a.joint_indices) != 6
                for a in profile.arms
            )
            or {c[1] for c in profile.cameras}
            != {"cam_head", "cam_left_wrist", "cam_right_wrist"}
            or profile.image_layout != "triptych"
            or profile.execution_mode != "fixed_rate"
        ):
            raise ValueError(
                "stock RoboICL requires the dual-arm RoboDojo 25Hz triptych profile"
            )

    def to_policy_observation(self, native_obs, *, step, feedback=None):
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        state = {
            key: native_obs["state"][key]
            for arm in self.profile.arms
            for key in (
                f"{arm.side}_ee_pose",
                f"{arm.side}_ee_joint_state",
                f"{arm.side}_arm_joint_state",
            )
        }
        feedback = feedback or {}
        if set(feedback) - {"executed_action", "controller_event", "max_episode_steps"}:
            raise ValueError("unsupported execution feedback fields")
        meta = {**feedback, "step": step}
        return {
            "state": state,
            "vision": {
                name: native_obs["vision"][name] for _, name in self.profile.cameras
            },
            "instruction": native_obs["instruction"],
            "astra_meta": meta,
        }


def validate_horizon(horizon):
    positive_int(horizon, "horizon")
    if horizon > 64:
        raise ValueError("horizon must be <= 64")
