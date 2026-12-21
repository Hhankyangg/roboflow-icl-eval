"""Local policy bridge into the pinned RoboTwin single-task evaluator."""

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from roboicl.paths import CODE, results_root
from roboicl.policy.dialogue_policy import Model
from selection.benchmarks import Arm, BenchmarkProfile
from selection.robotwin import RoboTwinAdapter, CAMERAS

REV = "11702113eb0ef07d57222e2de88770d020b925c5"


class LiveModel(Model):
    def _observed_state_safety_hold(self, reason):
        # A native EE planner cannot consume the RoboDojo joint hold.
        return None


class Bridge:
    def __init__(self, model_name, pack_dir=None):
        self.pending = None
        self.env = None
        config = {"model": model_name}
        self.pack = pack_dir
        if pack_dir:
            from selection.context import load_context, validate_context
            from selection.roboicl import make_policy_class

            pack = load_context(pack_dir)
            self.adapter = RoboTwinAdapter(validate_context(pack))
            self.model = make_policy_class()(
                config, context_provider=pack, benchmark_adapter=self.adapter
            )
        else:
            # No source timeline for zero-shot. The nominal training frequency is unused.
            profile = BenchmarkProfile(
                "robotwin",
                tuple(
                    Arm(s, f"arm.{s}.source_eef", tuple(range(6)))
                    for s in ("left", "right")
                ),
                tuple((v, k) for k, v in CAMERAS.items()),
                1,
                0.03,
                0.15,
                0.055,
                frame_description="native world source EE",
                execution_mode="waypoint",
            )
            self.adapter = RoboTwinAdapter(profile)
            self.model = LiveModel(config)
            self.adapter.validate_policy_config(self.model.dialogue_config)
            self.model.prompt = self.model.base_prompt = self.adapter.policy_prompt(
                self.model.dialogue_config
            )

    def observe(self, obs, *, task_env, instruction, **kwargs):
        self.env = task_env
        step = int(task_env.take_action_cnt)
        meta = {"step": step, "max_episode_steps": int(task_env.step_lim)}
        if self.pending is not None:
            before, target = self.pending
            if step != before + 1:
                raise ValueError("RoboTwin attempted action count changed unexpectedly")
            meta.update(
                executed_action=target,
                controller_event={"type": "native_waypoint_attempt_returned"},
            )
        elif step:
            raise ValueError("Missing previous action receipt")
        return dict(obs, instruction=instruction, astra_meta=meta)

    def call(self, *, func_name, obs=None):
        if func_name == "reset":
            self.pending = self.env = None
            self.model.reset()
        elif func_name == "update_obs":
            if not self.pack:
                meta = dict(obs["astra_meta"])
                obs = self.adapter.to_policy_observation(
                    obs, step=meta.pop("step"), feedback=meta
                )
            self.model.update_obs(obs)
            self.pending = None
        elif func_name == "get_action":
            if self.pending is not None:
                raise ValueError("Planner receipt required")
            (action,) = self.model.get_action()
            target = action if self.pack else self.adapter.to_native_action(action)
            self.pending = (int(self.env.take_action_cnt), target.copy())
            return [target]
        else:
            raise ValueError(func_name)

    def finish(self, task, seed, success):
        if self.pending is not None and self.env.take_action_cnt == self.pending[0] + 1:
            obs = self.observe(
                self.env.get_obs(),
                task_env=self.env,
                instruction=self.env.get_instruction(),
            )
            self.call(func_name="update_obs", obs=obs)
            self.model.finalize()
        with (Path(os.environ["ASTRA_LOG_DIR"]) / "episodes.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        task=task,
                        seed=int(seed),
                        success=bool(success),
                        pending=self.pending is not None,
                    )
                )
                + "\n"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--root", type=Path, default=CODE / "work/RoboTwin")
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--config", choices=["demo_clean", "demo_randomized"], default="demo_clean"
    )
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0 or not args.task.isidentifier():
        parser.error("Invalid task, seed or episode count")
    root = args.root.resolve()
    if (
        subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        != REV
    ):
        raise ValueError("Unexpected RoboTwin commit")
    if not (root / "envs" / (args.task + ".py")).is_file():
        raise FileNotFoundError(args.task)
    if not args.run:
        print("Task exists. Add --run for paid evaluation.")
        return
    from urllib.parse import urlsplit

    url = urlsplit(os.environ["ASTRA_ENDPOINT"])
    if (
        url.scheme != "https"
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        parser.error("Use HTTPS without embedded credentials")
    if not os.environ.get("ASTRA_API_KEY") or not os.environ.get("ASTRA_MODEL"):
        parser.error("Missing ASTRA_API_KEY or ASTRA_MODEL")
    folder = results_root() / "twin"
    folder.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.task + "-", dir=folder))
    print("RoboTwin logs", out, flush=True)
    os.environ.pop("ASTRA_DEMO_MANIFEST", None)
    os.environ.update(
        ASTRA_LOG_DIR=str(out),
        ASTRA_HARNESS_CONFIG=str(CODE / "configs/twin.json"),
        ASTRA_STREAM="1",
        ASTRA_API_MODE="responses",
    )
    bridge = Bridge(os.environ["ASTRA_MODEL"], args.pack)
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "scripts")]
    evaluator = importlib.import_module("eval_policy_xpolicylab")
    from test_render import Sapien_TEST

    Sapien_TEST()
    evaluator.build_policy_client = lambda config: bridge
    evaluator.robotwin_obs_to_xpolicylab = bridge.observe
    evaluator.notify_trial_end = lambda client, task, seed, success: client.finish(
        task, seed, success
    )
    evaluator.build_eval_save_dir = lambda *a: out
    sys.argv = [
        "eval_policy_xpolicylab.py",
        "--task_name",
        args.task,
        "--task_config",
        args.config,
        "--seed",
        str(args.seed),
        "--test_num",
        str(args.episodes),
        "--policy_name",
        "RoboICL",
        "--port",
        "0",
    ]
    config = evaluator.parse_args()
    config.update(action_type="ee")
    (out / "protocol.json").write_text(
        json.dumps(
            dict(
                config=config,
                revision=REV,
                model=os.environ["ASTRA_MODEL"],
                pack=str(args.pack) if args.pack else None,
            ),
            indent=2,
        )
    )
    evaluator.main(config)


if __name__ == "__main__":
    main()
