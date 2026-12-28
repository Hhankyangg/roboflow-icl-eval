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
    def __init__(self, model_name, pack_dir=None, bind_task=None):
        self.pending = None
        self.env = None
        config = {"model": model_name}
        self.pack = pack_dir
        if pack_dir:
            from selection.context import ContextPack, load_context, validate_context
            from selection.roboicl import make_policy_class

            pack = load_context(pack_dir)
            self.adapter = RoboTwinAdapter(validate_context(pack))
            provider = pack
            if bind_task:
                if pack.document["provenance"]["task"] != bind_task:
                    raise ValueError("TRAIN and LIVE tasks differ")
                # Only the query text comes from LIVE. The TRAIN caption, images,
                # commands and selected starts stay exactly as sealed.
                def provider(initial):
                    return ContextPack(dict(pack.document, instruction=initial["instruction"]), pack.assets)
            self.model = make_policy_class()(
                config, context_provider=provider, benchmark_adapter=self.adapter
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
                        steps=int(self.env.take_action_cnt),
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
    parser.add_argument("--pair", action="store_true", help="Native 320x240 clean ALOHA one-shot profile")
    parser.add_argument("--expect", type=Path, help="Match the seed and instruction of a no-API probe")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--probe", action="store_true", help="One simulated waypoint, no network or score")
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
    if args.pair and (not args.pack or args.episodes != 1
                      or args.config != "demo_clean"):
        parser.error("--pair requires a single clean rollout and --pack")
    if args.probe:
        os.environ.update(ASTRA_API_KEY="offline", ASTRA_ENDPOINT="https://offline.invalid/v1/responses")
        os.environ.setdefault("ASTRA_MODEL","offline")
    if not (args.run or args.probe):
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
    if args.pair:
        from roboicl.policy.observation_images import panel_size
        panel_size.set((320, 240))
    expected = json.loads(args.expect.read_text()) if args.expect else None
    folder = results_root() / ("probe" if args.probe else "twin")
    folder.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.task + "-", dir=folder))
    print("RoboTwin logs", out, flush=True)
    os.environ.pop("ASTRA_DEMO_MANIFEST", None)
    os.environ.update(
        ASTRA_LOG_DIR=str(out),
        ASTRA_HARNESS_CONFIG=str(CODE / ("configs/twin_pair.json" if args.pair else "configs/twin.json")),
        ASTRA_STREAM="0" if args.pair else os.environ.get("ASTRA_STREAM", "1"),
        ASTRA_API_MODE="responses",
    )
    bridge = Bridge(os.environ["ASTRA_MODEL"], args.pack, args.task if args.pair else None)
    os.environ.pop("ASTRA_API_KEY", None)  # never pass provider credentials to children
    if args.probe:
        def offline(payload):
            images = [v for item in payload["input"] for v in item.get("content", [])
                      if v.get("type") == "input_image"]
            if args.pair and (len(images) != 25 or payload["tool_choice"] != "required"):
                raise ValueError("Unexpected probe prompt")
            row = [0,0,.01,0,0,0,1,0,0,.01,0,0,0,1]
            print("Offline prompt images", len(images), flush=True)
            return dict(output=[dict(type="function_call",name="act",call_id="probe1",
                arguments=json.dumps(dict(actions=[row,row],execution_note="Probe upward waypoint")))],
                usage=dict(input_tokens=1,output_tokens=1))
        bridge.model._request = offline
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "scripts")]
    evaluator = importlib.import_module("eval_policy_xpolicylab")
    from test_render import Sapien_TEST

    Sapien_TEST()
    evaluator.build_policy_client = lambda config: bridge
    evaluator.robotwin_obs_to_xpolicylab = bridge.observe
    class ProbeComplete(Exception):
        pass

    def before(client, task, seed, instruction, action_type):
        case = dict(task=task,seed=int(seed),instruction=instruction,action_type=action_type)
        if expected and case != expected:
            raise RuntimeError("Trial seed or instruction differs from paired probe")
        target = out / f"case-{seed}.json"
        with target.open("x") as f:
            json.dump(case, f)
        print("Test case",case,flush=True)

    def finish(client, task, seed, success):
        env = client.env
        if args.probe:
            if env.take_action_cnt != 1 or client.pending is None:
                raise RuntimeError("Probe did not dispatch a waypoint")
            obs = client.observe(env.get_obs(), task_env=env, instruction=env.get_instruction())
            client.call(func_name="update_obs", obs=obs)
            client.model.finalize()
            states = [client.model.archive[i]["state"] for i in (0,1)]
            dz = [states[1][k+"_ee_pose"][2]-states[0][k+"_ee_pose"][2] for k in ("left","right")]
            print("No API. Observed displacements",dz,flush=True)
            (out / "probe.json").write_text(json.dumps(dict(seed=int(seed),dz=dz)))
            env.close_env()
            raise ProbeComplete
        if not success and env.take_action_cnt < env.step_lim:
            raise RuntimeError("Simulator ended early without a valid score")
        client.finish(task,seed,success)
        if client.pending is not None:
            raise RuntimeError("Missing final waypoint receipt")

    evaluator.prepare_policy_case = before
    evaluator.notify_trial_end = finish
    if args.probe:
        evaluator.is_episode_end = lambda env: env.take_action_cnt >= 1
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
    if args.pair:
        config["max_seed_attempts"] = 50
        if expected:
            # Expert planning may reject a different earlier seed on another
            # launch. Recheck the exact probe seed and never roll forward.
            original_eval = evaluator.eval_remote_policy

            def paired_eval(task_name, task_env, task_args, model_client, st_seed, **kwargs):
                seed = expected["seed"]
                if type(seed) is not int or not st_seed <= seed < st_seed + 50:
                    raise ValueError("Invalid probe seed")
                return original_eval(task_name, task_env, task_args, model_client, seed, **kwargs)

            config["max_seed_attempts"] = 1
            evaluator.eval_remote_policy = paired_eval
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
    try:
        evaluator.main(config)
    except ProbeComplete:
        if not args.probe:
            raise


if __name__ == "__main__":
    main()
