"""Optional stock RoboICL policy binding; no simulator import or API request here.

The binding adds a validated Core-derived demonstration prefix to RoboICL's
existing dialogue Model. It does not manufacture an HDF5 verification report.
The extension hook is exercised against RoboICL revision 1b89788. Unsupported
camera/action/calibration contracts are rejected before a model request.
"""

import base64
import hashlib
import json
import math
import os
from copy import deepcopy
from io import BytesIO

from PIL import Image

from .benchmarks import RoboDojoAdapter
from .context import ContextPack, validate_context


def _images(observation, profile, assets):
    cameras = [name for _, name in profile.cameras]
    if profile.image_layout == "triptych":
        w, h = (320, 240) if profile.name == "robotwin" else (640, 480)
        canvas = Image.new("RGB", (3*w, h))
        for i, camera in enumerate(cameras):
            with Image.open(BytesIO(assets[observation["images"][camera]])) as image:
                canvas.paste(image, (i * w, 0))
        data = BytesIO()
        canvas.save(data, format="JPEG", quality=90, subsampling=0)
        images = [data.getvalue()]
    else:
        images = [assets[observation["images"][camera]] for camera in cameras]
    parts = [
        {
            "type": "input_image",
            "image_url": "data:image/jpeg;base64,"
            + base64.b64encode(raw).decode("ascii"),
            "detail": "original",
        }
        for raw in images
    ]
    if profile.image_layout == "separate":
        return [
            part
            for camera, picture in zip(cameras, parts, strict=True)
            for part in (
                {"type": "input_text", "text": f"camera={camera}"},
                picture,
            )
        ]
    return parts


def reference_messages(pack):
    """Render the observation -> act -> recorded-result grammar, preserving gaps."""
    profile = validate_context(pack)
    output = []

    def observation(value, source_id):
        return {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": json.dumps(
                        {
                            "source": "TRAIN",
                            "episode_id": source_id,
                            "observation_step": value["frame"],
                            "timestamp": value["timestamp"],
                            "robot_state": value["state"],
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                },
                *_images(value, profile, pack.assets),
                {
                    "type": "input_text",
                    "text": f"OBSERVATION_END step={value['frame']}",
                },
            ],
        }

    for episode in pack.document["episodes"]:
        source_id = hashlib.sha256(episode["key"].encode()).hexdigest()[:16]
        output.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": json.dumps(
                            {
                                "source": "TRAIN",
                                "episode_id": source_id,
                                "instruction": episode["instruction"],
                                "frame": profile.frame_description,
                                "boundary": "separate_demonstration_episode",
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
            }
        )
        previous = None
        for example in episode["examples"]:
            start, result = example["start"], example["result"]
            if previous != start["frame"]:
                output.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": json.dumps(
                                    {
                                        "type": "TRAJECTORY_GAP",
                                        "source": "TRAIN",
                                        "from_step": previous,
                                        "to_step": start["frame"],
                                        "meaning": "Unshown history; do not infer a continuous displayed transition.",
                                    }
                                ),
                            }
                        ],
                    }
                )
            output.append(observation(start, source_id))
            call_id = f"icl_{source_id}_{start['frame']}"
            output.append(
                {
                    "type": "function_call",
                    "name": "act",
                    "call_id": call_id,
                    "arguments": json.dumps(
                        {
                            "actions": example["actions"],
                            "execution_note": "Recorded demonstration command chunk.",
                        },
                        allow_nan=False,
                    ),
                }
            )
            output.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(
                        {
                            "source": "TRAIN",
                            "record_type": "commands_and_result_observation",
                            "action_step_interval_inclusive": [
                                start["frame"],
                                result["frame"] - 1,
                            ],
                            "resulting_step": result["frame"],
                            "result_state": result["state"],
                            "controller_events": None,
                            "success": None,
                        },
                        allow_nan=False,
                    ),
                }
            )
            output.append(observation(result, source_id))
            previous = result["frame"]
        terminal = episode.get("terminal_observation")
        if terminal is not None:
            output.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": json.dumps(
                                {
                                    "type": "TRAJECTORY_GAP",
                                    "source": "TRAIN",
                                    "from_step": previous,
                                    "to_step": terminal["frame"],
                                }
                            ),
                        }
                    ],
                }
            )
            output.append(observation(terminal, source_id))
        output.append(
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "END OF THIS DEMONSTRATION EPISODE."}
                ],
            }
        )
    output.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "END OF FIXED TASK REFERENCE. Subsequent observations belong to the active episode.",
                }
            ],
        }
    )
    return output


def make_policy_class():
    """Return a policy Model class for the existing XPolicyLab PolicyServer.

    Construct with `Model(model_cfg, context_provider=pack_or_callable)`. A
    callable receives only RoboICL's whitelisted initial observation and returns
    a ContextPack once per reset. Existing reset/update_obs/get_action transport,
    LIVE memory, action validation and receipts are inherited from RoboICL.
    Pass benchmark_adapter=RoboTwinAdapter(profile) for native RoboTwin IO.
    Those observations require explicit astra_meta.step and execution receipts.
    """
    from roboicl.policy.dialogue_policy import Model
    from roboicl.policy.image_budget import assert_image_budget

    class CoreContextModel(Model):
        def __init__(self, cfg, *, context_provider, benchmark_adapter=None):
            if os.environ.get("ASTRA_DEMO_MANIFEST"):
                raise ValueError(
                    "use one reference source: clear ASTRA_DEMO_MANIFEST for the Core context binding"
                )
            if not isinstance(context_provider, ContextPack) and not callable(
                context_provider
            ):
                raise TypeError("context_provider must be a ContextPack or a callable")
            self._icl_provider = context_provider
            self._icl_adapter = benchmark_adapter
            super().__init__(cfg)
            c = self.dialogue_config
            if (
                c.include_head_calibration
                or c.action_space != "ee_delta"
                or c.delta_frame != "world"
                or (benchmark_adapter is None and c.image_layout != "triptych")
                or c.image_profile != "native_jpeg"
                or c.max_context_images is None
                or not c.live_anchor_count
            ):
                raise ValueError(
                    "Core binding requires an experimental world-ee-delta/native-JPEG harness, "
                    "bounded LIVE anchors and include_head_calibration=false"
                )
            if benchmark_adapter is not None:
                benchmark_adapter.validate_policy_config(c)
                self.prompt = benchmark_adapter.policy_prompt(c)
                self.base_prompt = self.prompt

        def update_obs(self, obs):
            if self._icl_adapter is not None:
                meta = obs.get("astra_meta", {})
                if "step" not in meta or set(meta) - {
                    "step",
                    "executed_action",
                    "controller_event",
                    "max_episode_steps",
                }:
                    raise ValueError(
                        "supply an explicit benchmark step and supported execution receipts"
                    )
                obs = self._icl_adapter.to_policy_observation(
                    obs,
                    step=meta["step"],
                    feedback={k: v for k, v in meta.items() if k != "step"},
                )
            super().update_obs(obs)

        def get_action(self):
            targets = super().get_action()
            if self._icl_adapter is None:
                return targets
            return [self._icl_adapter.to_native_action(target) for target in targets]

        def _observed_state_safety_hold(self, reason):
            if self._icl_adapter is not None:
                # Stock fallback is a joint command, incompatible with a native
                # EE-only waypoint interface. Exhaustion terminates explicitly.
                return None
            return super()._observed_state_safety_hold(reason)

        def _initialize(self):
            if self.step != 0:
                raise ValueError(
                    "Core reference must bind to the first rollout observation"
                )
            pack = (
                self._icl_provider(deepcopy(self.archive[0]))
                if callable(self._icl_provider)
                else self._icl_provider
            )
            profile = validate_context(pack)
            if self._icl_adapter is None:
                RoboDojoAdapter(profile)
            elif self._icl_adapter.profile != profile:
                raise ValueError("context and benchmark adapter profiles differ")
            if pack.document["instruction"] != self.archive[0]["instruction"]:
                raise ValueError(
                    "Core context query differs from the active task instruction"
                )
            c = self.dialogue_config
            if pack.document["horizon"] != c.predict_horizon:
                raise ValueError(
                    "Core demonstration horizon differs from policy horizon"
                )
            if not (
                math.isclose(c.max_translation_m, profile.max_translation_m)
                and math.isclose(c.max_rotation_rad, profile.max_rotation_rad)
            ):
                raise ValueError(
                    "Core demonstration and LIVE policy must share motion limits"
                )
            for episode in pack.document["episodes"]:
                for example in episode["examples"]:
                    self._convert_tensor(example["actions"], example["start"]["state"])
            reference = reference_messages(pack)
            super()._initialize()
            fixed = self.messages[: self.fixed_prefix_length]
            live = self.messages[self.fixed_prefix_length :]
            for item in fixed:
                for part in item.get("content", []):
                    part.pop("prompt_cache_breakpoint", None)
            fixed.extend(reference)
            if c.cache_mode == "implicit":
                fixed[-1]["content"][-1]["prompt_cache_breakpoint"] = {
                    "mode": "explicit"
                }
            fixed_images = sum(
                part.get("type") == "input_image"
                for item in fixed
                for part in item.get("content", [])
            )
            budget = assert_image_budget(
                fixed_images,
                c.live_anchor_count,
                c.feedback_cameras,
                c.image_layout,
                max_images=min(
                    c.max_context_images, pack.document["budget"]["max_images"]
                ),
                retain_latest=c.live_retain_latest,
            )
            self.messages = fixed + live
            self.fixed_prefix_length = len(fixed)
            self.live_history_tail_start = len(self.messages)
            self.seen_call_ids.update(
                item["call_id"]
                for item in reference
                if item.get("type") == "function_call"
            )
            self.stable_prefix_hash = hashlib.sha256(
                json.dumps(
                    {
                        "model": self.model_name,
                        "instructions": self.prompt,
                        "tools": self.frozen_tools,
                        "prefix": fixed,
                        "effort": self.effort,
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            self.image_budget_plan = budget
            self._log(
                "icl_context.jsonl",
                {
                    "schema": pack.document["schema"],
                    "context_sha256": hashlib.sha256(
                        json.dumps(
                            pack.document, sort_keys=True, allow_nan=False
                        ).encode()
                    ).hexdigest(),
                    "budget": budget,
                    "provenance": pack.document["provenance"],
                },
            )

    return CoreContextModel
