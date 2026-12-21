"""RoboTwin 2.0 native observation and absolute EE waypoint adapter.

Contract checked against RoboTwin 11702113eb0ef07d57222e2de88770d020b925c5:
envs/_base_task.py and scripts/eval_policy_xpolicylab.py. No simulator import.
Native endpose is get_arm_pose(), including the robot's source EE offset; it
must be represented as source_eef in Core, rather than relabelled flange/TCP.
"""

import numpy as np

from .benchmarks import CartesianAdapter

CAMERAS = {
    "cam_head": "head_camera",
    "cam_left_wrist": "left_camera",
    "cam_right_wrist": "right_camera",
}
FEEDBACK_FIELDS = {"executed_action", "controller_event", "max_episode_steps"}


def _vector(value, width, name):
    values = np.asarray(value)
    if values.dtype.kind not in "fiu" or values.shape != (width,):
        raise ValueError(f"{name} must contain {width} finite values")
    values = values.astype(float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain {width} finite values")
    return values


def _pose(value, name):
    values = _vector(value, 7, name)
    if not np.isclose(np.linalg.norm(values[3:]), 1, atol=1e-5):
        raise ValueError(f"{name} requires a unit wxyz quaternion")
    return values


def _gripper(value):
    value = _vector(np.asarray(value).reshape(-1), 1, "gripper")[0]
    if not 0 <= value <= 1:
        raise ValueError("RoboTwin gripper opening must lie in [0, 1]")
    return float(value)


class RoboTwinAdapter(CartesianAdapter):
    """Default dual six-joint embodiment, with native or XPolicyLab input.

    Output is a native 16-D ee vector [left_xyz_wxyz, grip, right_xyz_wxyz,
    grip]. The official XPolicyLab client accepts this same flat vector with
    action_type=ee. Step/receipt metadata must be supplied by the environment
    caller; frequency metadata is never used to invent elapsed execution.
    """

    def __init__(self, profile, *, observation_format="native"):
        super().__init__(profile)
        if profile.frame_description.startswith("REVIEW REQUIRED"):
            raise ValueError(
                "review the Core-to-RoboTwin source EE frame mapping first"
            )
        if (
            [a.side for a in profile.arms] != ["left", "right"]
            or any(
                a.endpoint != f"arm.{a.side}.source_eef" or len(a.joint_indices) != 6
                for a in profile.arms
            )
            or {c[1] for c in profile.cameras} != set(CAMERAS)
            or profile.execution_mode != "waypoint"
        ):
            raise ValueError(
                "RoboTwin binding requires dual six-joint source_eef arms, three cameras and waypoint execution"
            )
        if observation_format not in ("native", "xpolicylab"):
            raise ValueError("observation_format must be native or xpolicylab")
        self.observation_format = observation_format

    def to_policy_action(self, native_action):
        values = _vector(native_action, 16, "RoboTwin ee action")
        target = {}
        for side, offset in (("left", 0), ("right", 8)):
            target[f"{side}_ee_pose"] = _pose(
                values[offset : offset + 7], side
            ).tolist()
            target[f"{side}_ee_joint_state"] = [_gripper(values[offset + 7])]
        return target

    def to_native_action(self, target, *, native_obs=None):
        # Missing arms/grippers are errors; no current-state fallback changes
        # the model's requested command at the deployment boundary.
        values = []
        for side in ("left", "right"):
            values.extend(_pose(target[f"{side}_ee_pose"], side))
            values.append(_gripper(target[f"{side}_ee_joint_state"]))
        return np.asarray(values, dtype=np.float32)

    def to_policy_observation(self, native_obs, *, step, feedback=None):
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        feedback = dict(feedback or {})
        if set(feedback) - FEEDBACK_FIELDS:
            raise ValueError("unsupported execution feedback fields")
        if "executed_action" in feedback:
            feedback["executed_action"] = self.to_policy_action(
                feedback["executed_action"]
            )
        instruction = native_obs.get("instruction") or native_obs.get("language")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("supply the active task instruction with the observation")
        state, vision = {}, {}
        for side in ("left", "right"):
            if self.observation_format == "native":
                pose = native_obs["endpose"][f"{side}_endpose"]
                grip = native_obs["endpose"][f"{side}_gripper"]
                joints = native_obs["joint_action"][f"{side}_arm"]
            else:
                pose = native_obs["state"][f"{side}_ee_pose"]
                grip = native_obs["state"][f"{side}_ee_joint_state"]
                joints = native_obs["state"][f"{side}_arm_joint_state"]
            state[f"{side}_ee_pose"] = _pose(pose, side).tolist()
            state[f"{side}_ee_joint_state"] = [_gripper(grip)]
            state[f"{side}_arm_joint_state"] = _vector(
                joints, 6, side + " joints"
            ).tolist()
        for _, policy_name in self.profile.cameras:
            pixels = (
                native_obs["observation"][CAMERAS[policy_name]]["rgb"]
                if self.observation_format == "native"
                else native_obs["vision"][policy_name]["color"]
            )
            pixels = np.asarray(pixels)
            if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
                raise ValueError("RoboTwin cameras must supply decoded uint8 HWC RGB")
            vision[policy_name] = {"color": pixels}
        return {
            "state": state,
            "vision": vision,
            "instruction": instruction,
            "astra_meta": {**feedback, "step": step},
        }

    def validate_policy_config(self, config):
        if (
            config.image_layout != self.profile.image_layout
            or config.image_detail != "original"
            or set(config.feedback_cameras) != set(CAMERAS)
            or set(config.demo_cameras) != set(CAMERAS)
            or config.feedback_frames != 1
            or config.ik_continuity_guard
        ):
            raise ValueError(
                "RoboTwin requires matching native image layout, original detail, three-camera current feedback and no RoboDojo IK guard"
            )

    def policy_prompt(self, config):
        return (
            "Control the RoboTwin 2.0 dual-arm robot from RGB, instruction and proprioception. "
            "Use exactly one act call per turn; execution_note records intent, not task success. "
            f"The EE frame is {self.profile.frame_description}. "
            "Use RoboTwin get_arm_pose() source EE poses, not an assumed flange or TCP. "
            "Positions are meters; state quaternions are [w,x,y,z]. "
            "Each action row has 14 numbers: [left_dx,dy,dz,rx,ry,rz,left_gripper,"
            "right_dx,dy,dz,rx,ry,rz,right_gripper]. Translation and rotation-vector "
            "increments are in world-aligned axes; rotations are radians, not Euler angles. "
            "Start from the latest observed EE pose; within a chunk accumulate from the "
            "previous requested target: p_next=p_previous+dxyz, q_next=exp(rotvec)*q_previous. "
            f"Per waypoint translation norm <= {config.max_translation_m} m and rotation "
            f"norm <= {config.max_rotation_rad} rad. Gripper targets are normalized opening: "
            "0 closed, 1 open. Gripper readings and tracking residuals do not prove grasp success. "
            + (
                f"Predict exactly {config.predict_horizon} waypoints per act. "
                if config.fixed_predict_horizon
                else f"Predict 1..{config.predict_horizon} waypoints per act. "
            )
            + f"Dispatch at most {config.execute_horizon} waypoints before replanning. "
            "The adapter converts increments to absolute EE targets for native take_action(..., "
            "action_type='ee'). Its planner uses a variable number of simulator substeps; "
            "one waypoint is not a fixed-duration servo command. TRAIN timestamps describe "
            "the source recordings, not a guaranteed LIVE execution rate. Receipts count native "
            "control attempts that returned, not proof the planner reached each target. Replan "
            "from the resulting observation after interruption. TRAIN examples are separate "
            "trajectories showing start observation, command chunk and result observation; "
            "adapt to current RGB rather than replaying coordinates. TRAJECTORY_GAP marks "
            "unshown history. OBSERVATION_END closes camera views, not the episode. Retained "
            "LIVE history describes observed execution and stated intent. Do not access "
            "simulator object truth, rewards or task implementation. Continue until the "
            "environment ends the episode."
        )
