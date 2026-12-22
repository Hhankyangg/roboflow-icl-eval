"""Offline wiring test. Reuse one TRAIN observation and stub the model's act call."""

from io import BytesIO
import base64
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from prepare import read, write
from roboicl.paths import configure_imports

configure_imports()
from roboicl.policy.dialogue_policy import Model


def replay(record):
    bundle = read(record["demo_manifest"])
    demo = bundle["episodes"][0]
    example = demo["examples"][0]
    from roboicl.policy.train_reference_checks import verify_training_manifest

    os.environ["ROBOICL_DATA_ROOT"] = record["data_root"]
    verification = verify_training_manifest(bundle)
    head = verification["episodes"][0]["head_reference"]
    vision = {
        k: {
            "color": np.asarray(
                Image.open(BytesIO(base64.b64decode(v.split(",")[1]))).convert("RGB")
            )
        }
        for k, v in example["prompt_images"].items()
    }
    state = example["state"]
    obs = dict(
        vision=vision,
        state=state,
        instruction=demo["instruction"],
        astra_meta={
            "step": 0,
            "max_episode_steps": 1000,
            "head_calibration_context": {
                "source": "TEST_RUNTIME",
                "camera_source": "offline fixture from TRAIN, no simulator",
                "head_reference": head,
                "initial_sample": {"step": 0, "head": head, "state": state},
            },
        },
    )
    with tempfile.TemporaryDirectory() as temp:
        harness = Path(temp) / "harness.json"
        write(harness, record["harness"])
        os.environ.update(
            ASTRA_API_KEY="offline",
            ASTRA_ENDPOINT="https://offline.invalid/v1/responses",
            ASTRA_LOG_DIR=temp,
            ASTRA_HARNESS_CONFIG=str(harness),
            ASTRA_DEMO_MANIFEST=record["demo_manifest"],
            ROBOICL_DATA_ROOT=record["data_root"],
        )
        model = Model({"model": "offline"})
        calls = []

        def response(payload):
            calls.append(payload)
            return {
                "output": [
                    {
                        "type": "function_call",
                        "name": "act",
                        "call_id": "offline_replay",
                        "arguments": json.dumps(
                            {
                                "actions": example["action_tensor"],
                                "execution_note": "fixture",
                            }
                        ),
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }

        model._request = response
        model.update_obs(obs)
        actions = model.get_action()
        if len(calls) != 1 or len(actions) != record["harness"]["execute_horizon"]:
            raise RuntimeError("Unexpected policy action count")
        if record["harness"].get("cache_mode") == "implicit":
            expected = record["harness"].get("prompt_cache_ttl", "30m")
            if calls[0]["prompt_cache_options"]["ttl"] != expected:
                raise RuntimeError("Cache TTL does not match the selected profile")
        print(
            record["robodojo_task"],
            record["harness_profile"]["id"],
            len(actions),
            "actions; offline only",
        )


if __name__ == "__main__":
    import sys

    replay(read(sys.argv[1]))
