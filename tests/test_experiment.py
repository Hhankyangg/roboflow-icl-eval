from types import SimpleNamespace
import json
import numpy as np
import pytest

from experiment import expand, profile, score, summarize
from prepare import CODE, read, write
from twin import Bridge


def test_plans_and_endpoint():
    for name, count in dict(smoke=1, check=8, pilot=18, extended=189, open=8).items():
        jobs = expand(read(CODE / f"plans/{name}.json"))
        assert len(jobs) == len(set(jobs)) == count
    assert (
        profile("deposit_coin", "official", 42, "https://example.org/responses", "m")[
            "endpoint"
        ]
        == "https://example.org/responses"
    )
    with pytest.raises(ValueError):
        expand(dict(read(CODE / "plans/open.json"), methods=["random"]))


def test_response_stream_mode(monkeypatch, tmp_path):
    from roboicl.config import load_profile

    args = ("deposit_coin", "official", 42, "https://example.org/responses", "m")
    monkeypatch.delenv("ASTRA_STREAM", raising=False)
    default = profile(*args)
    monkeypatch.setenv("ASTRA_STREAM", "1")
    assert profile(*args) == default
    monkeypatch.setenv("ASTRA_STREAM", "0")
    nonstream = profile(*args)
    assert nonstream == dict(default, provider_stream=False)
    path = tmp_path / "profile.json"
    write(path, nonstream)
    assert load_profile(path)["provider_stream"] is False
    write(path, dict(default, provider_stream="false"))
    with pytest.raises(ValueError, match="provider_stream"):
        load_profile(path)
    monkeypatch.setenv("ASTRA_STREAM", "false")
    with pytest.raises(ValueError, match="ASTRA_STREAM"):
        profile(*args)


def test_cache_duration_is_provider_and_model_specific():
    from roboicl.policy.dialogue_policy import DialogueConfig

    def ttl(domain, model):
        p = profile("cover_blocks", "official", 42, "https://" + domain + "/api/v1/responses", model)
        return p["harness_overrides"].get("prompt_cache_ttl", "30m")

    assert ttl("www.autodl.art", "gpt-6.3-astra") == "5m"
    assert ttl("www.autodl.art", "gpt-6-astra") == "30m"
    assert ttl("example.org", "gpt-6.3-astra") == "30m"
    with pytest.raises(ValueError, match="prompt_cache_ttl"):
        DialogueConfig(prompt_cache_ttl="bad")


def test_interruption_and_missing_result(tmp_path):
    case = tmp_path / "test"
    run = case / "attempt" / "run"
    write(run / "status.json", {"status": "scored_with_error", "returncode": 0})
    write(
        run / "result.json",
        {"details": {"0": {"layout_id": 2, "success": False, "score": 0.2}}},
    )
    with pytest.raises(ValueError):
        score(run.parent, 1)
    write(case / "done.json", {"attempt": "attempt"})
    summarize(
        tmp_path,
        [
            (("task", 0, 2, "a"), case, None),
            (("task", 0, 3, "a"), tmp_path / "missing", None),
        ],
    )
    assert read(tmp_path / "summary.json")["a"] == dict(
        planned=2, scored=1, interrupted=1, success_rate=0, mean_score100=20
    )


def test_twin_policy(monkeypatch, tmp_path):
    monkeypatch.setenv("ASTRA_API_KEY", "dummy")
    monkeypatch.setenv("ASTRA_ENDPOINT", "https://offline.invalid/v1/responses")
    monkeypatch.setenv("ASTRA_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("ASTRA_HARNESS_CONFIG", str(CODE / "configs/twin.json"))
    monkeypatch.delenv("ASTRA_DEMO_MANIFEST", raising=False)
    client = Bridge("offline")
    obs = {"endpose": {}, "joint_action": {}, "observation": {}, "reward": 999}
    for side in ("left", "right"):
        obs["endpose"][side + "_endpose"] = [0, 0, 0, 1, 0, 0, 0]
        obs["endpose"][side + "_gripper"] = 0.5
        obs["joint_action"][side + "_arm"] = np.zeros(6)
    for cam in ("head_camera", "left_camera", "right_camera"):
        obs["observation"][cam] = {"rgb": np.full((48, 64, 3), 125, dtype=np.uint8)}
    env = SimpleNamespace(
        take_action_cnt=0,
        step_lim=2,
        get_obs=lambda: obs,
        get_instruction=lambda: "pick",
    )
    row = [0.01, 0, 0, 0, 0, 0, 0.3, -0.01, 0, 0, 0, 0, 0, 0.7]
    client.model._request = lambda payload: {
        "output": [
            {
                "type": "function_call",
                "name": "act",
                "call_id": "live1",
                "arguments": json.dumps(
                    {"actions": [row, row], "execution_note": "pick"}
                ),
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    client.call(func_name="reset")
    client.call(
        func_name="update_obs",
        obs=client.observe(obs, task_env=env, instruction="pick"),
    )
    assert "reward" not in client.model.archive[0]
    (target,) = client.call(func_name="get_action")
    assert np.allclose(
        target, [0.01, 0, 0, 1, 0, 0, 0, 0.3, -0.01, 0, 0, 1, 0, 0, 0, 0.7]
    )
    env.take_action_cnt = 1
    client.finish("test", 0, True)
    assert client.model.ledger[-1]["resulting_step"] == 1


def test_compare():
    from compare import compare

    a = {("coin", 0, 0): (1, 100, 0), ("coin", 0, 1): (0, 20, 1)}
    b = {("coin", 0, 0): (0, 20, 0), ("coin", 0, 1): (0, 0, 0)}
    assert compare(a, b) == dict(
        n=2,
        success_delta_pp=50,
        score_delta=50,
        wins=1,
        losses=0,
        ties=1,
        interruptions=[1, 0],
    )
    with pytest.raises(ValueError):
        compare(a, {})


def test_pair_protocol():
    jobs = expand(read(CODE / "plans/retrieval.json"))
    assert len(jobs) == 9
    assert (
        profile("deposit_coin", "pair_mmr", 42, "https://example.org/responses", "m")[
            "shot_count"
        ]
        == 2
    )
    with pytest.raises(ValueError):
        expand(dict(read(CODE / "plans/retrieval.json"), tasks=["organize_table"]))


def test_resume_keeps_real_failure_and_separates_models(monkeypatch, tmp_path):
    import experiment
    import sys

    monkeypatch.setenv("ROBOICL_RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("ASTRA_MODEL", "test-model")
    monkeypatch.setenv("ASTRA_ENDPOINT", "https://offline.invalid/v1/responses")
    monkeypatch.setenv("ASTRA_API_KEY", "offline")
    monkeypatch.setenv("ROBOICL_DATA_ROOT", str(tmp_path))
    write(tmp_path / ".roboicl-assets.json", dict(scope="complete-tree"))
    monkeypatch.setattr(sys, "argv", ["experiment.py", "run", "smoke", "--limit", "1"])
    monkeypatch.setattr(
        experiment.subprocess, "check_output", lambda *a, **kw: "revision"
    )
    monkeypatch.setattr(experiment.subprocess, "call", lambda *a, **kw: 0)
    calls = []

    def fake(cmd, **kwargs):
        calls.append(cmd)
        run = __import__("pathlib").Path(cmd[cmd.index("--results-root") + 1]) / "run"
        write(run / "status.json", dict(status="scored", returncode=0))
        write(
            run / "result.json",
            dict(details={"0": dict(layout_id=0, success=False, score=0.2)}),
        )

    monkeypatch.setattr(experiment.subprocess, "run", fake)
    experiment.main()
    experiment.main()
    assert len(calls) == 1
    monkeypatch.setenv("ASTRA_MODEL", "other")
    experiment.main()
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["0", "1"])
def test_request_stream_flag(mode, monkeypatch, tmp_path):
    from io import BytesIO
    from roboicl.policy.bounded_policy import Model

    monkeypatch.setenv("ASTRA_ENDPOINT", "https://offline.invalid/v1/responses")
    monkeypatch.setenv("ASTRA_API_KEY", "offline")
    monkeypatch.setenv("ASTRA_NETWORK_MODE", "system")
    monkeypatch.setenv("ASTRA_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("ASTRA_STREAM", mode)
    monkeypatch.delenv("ASTRA_DEMO_MANIFEST", raising=False)
    response = dict(status="completed", usage=dict(input_tokens=1, output_tokens=2))

    def reply(req, timeout):
        assert json.loads(req.data)["stream"] is (mode == "1")
        if mode == "1":
            event = json.dumps(dict(type="response.completed", response=response))
            body = BytesIO(f"data: {event}\n\n".encode())
            body.headers = {"Content-Type": "text/event-stream"}
        else:
            body = BytesIO(json.dumps(response).encode())
            body.headers = {"Content-Type": "application/json"}
        return body

    monkeypatch.setattr("urllib.request.urlopen", reply)
    model = Model({"model": "offline"})
    assert model._request({"input": []}) == response
    assert model.reported_tokens == 3


def test_required_act_compatibility(monkeypatch):
    from roboicl.policy.dialogue_policy import DialogueConfig, Model

    args = ("deposit_coin", "official", 42, "https://offline.invalid/responses", "m")
    monkeypatch.delenv("ASTRA_TOOL_CHOICE", raising=False)
    original = profile(*args)
    model = Model.__new__(Model)
    model.dialogue_config = DialogueConfig()
    model.frozen_tools = model._tools()
    assert model._act_choice() == {"type": "function", "name": "act"}
    monkeypatch.setenv("ASTRA_TOOL_CHOICE", "required")
    alt = profile(*args)
    assert alt["harness_overrides"].pop("tool_choice") == "required"
    assert alt == original
    model.dialogue_config = DialogueConfig(tool_choice="required")
    assert model._act_choice() == "required"
    act = model.frozen_tools[0]
    for tools in ([], [act, act], [dict(act, strict=False)], [dict(act, name="noop")]):
        model.frozen_tools = tools
        with pytest.raises(ValueError, match="strict act"):
            model._act_choice()
    monkeypatch.setenv("ASTRA_TOOL_CHOICE", "auto")
    with pytest.raises(ValueError, match="ASTRA_TOOL_CHOICE"):
        profile(*args)


def test_layout0_queue_is_paired_and_uses_no_other_layout():
    main = expand(read(CODE / "plans/layout0.json"))
    retrieval = expand(read(CODE / "plans/retrieval0.json"))
    opened = expand(read(CODE / "plans/open.json"))
    assert (len(main), len(retrieval), len(opened)) == (105, 3, 8)
    assert all(s == l == 0 for t, s, l, m in main + retrieval + opened)
    base = {c for c in expand(read(CODE / "plans/extended.json")) if c[2] == 0}
    assert base <= set(main)
    assert {m for t, s, l, m in set(main) - base} == {"visual_change", "action_diversity"}
    assert len(set(main + retrieval + opened)) == 116


def test_all_retrieval_tasks():
    from roboicl.retrieval_pool import locked_pool

    jobs = expand(read(CODE / "plans/retrieval_all0.json"))
    single = expand(read(CODE / "plans/layout0.json"))
    assert len(set(jobs)) == len(jobs) == 63
    assert {j[:3] for j in jobs} == {j[:3] for j in single}
    existing = set(expand(read(CODE / "plans/retrieval0.json")))
    assert len(set(jobs) - existing) == 60
    assert locked_pool("deposit_coin") == read(CODE / "configs/pool.json")
    for t, _, _, _ in jobs:
        assert locked_pool(t)["task"] == t
    with pytest.raises(ValueError, match="No locked retrieval pool"):
        locked_pool("organize_table")


def test_pair_pools_skip_invalid_initial_windows():
    from roboicl.retrieval_pool import locked_pool

    for task, expected in [("swap_blocks", [1, 2, 3, 5]), ("fill_egg_holder", [0, 1, 3, 4])]:
        episodes = locked_pool(task)["episodes"]
        assert [e["episode"] for e in episodes] == expected
        assert len({e["sha256"] for e in episodes}) == 4


def test_generalization_extension():
    from roboicl.reference_setting import load_reference_setting, reference_record

    jobs = expand(read(CODE / "plans/generalization0.json"))
    controls = expand(read(CODE / "plans/uniform0.json"))
    assert len(set(jobs)) == len(jobs) == 108
    assert len(set(controls)) == len(controls) == 21
    assert not {j[0] for j in jobs}.intersection(j[0] for j in controls)
    for task, seed, layout, method in jobs:
        assert seed == layout == 0
        if method == "official":
            p = profile(task, method, 42, "https://example.org/responses", "m")
            assert p["id"] == "reconstructed-generalization-v1"
            row = reference_record(load_reference_setting(p["reference_setting"]), task)
            assert row["category"] == "Generalization"
            assert row["selected_action_starts"][0] == 0
