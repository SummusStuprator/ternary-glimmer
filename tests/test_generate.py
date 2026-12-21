"""Exercise generation and resume without vLLM, network access or GPU allocation."""

import json
import sys
from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer

from scripts import generate_selfdata as generate


class FakeTokenizer:
    all_special_ids = ()
    calls = []

    def apply_chat_template(self, msgs, **kwargs):
        FakeTokenizer.calls.append(kwargs)
        return list(range(msgs))  # a string here plays a run the template cannot render


class FakeModel:
    params = []

    def __init__(self, **kwargs):
        self.limit = kwargs["max_model_len"]

    def generate(self, prompts, params):
        assert all(len(p["prompt_token_ids"]) + sp.max_tokens <= self.limit
                   for p, sp in zip(prompts, params, strict=True))
        FakeModel.params.extend(params)
        completion = SimpleNamespace(token_ids=[50], finish_reason="stop", stop_reason=7)
        return [SimpleNamespace(outputs=[completion]) for _ in prompts]


@pytest.fixture()
def fake_backend(monkeypatch):
    FakeTokenizer.calls.clear()
    FakeModel.params.clear()
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeModel, SamplingParams=SimpleNamespace))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda model: FakeTokenizer())
    monkeypatch.setattr(generate, "sampling_defaults",
                        lambda model: {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "stop_token_ids": [6, 7]})


def test_generation_resume_and_context_limit(fake_backend, monkeypatch, tmp_path):
    monkeypatch.setattr(generate, "prompts", lambda *args: iter([(11, None), (9, None), (3, None)]))
    cli = ["generate", "--model", "tiny", "--out-dir", str(tmp_path), "--free-ratio", "0",
           "--max-model-len", "10", "--batch", "1", "--tokens"]
    for target in ("1", "3", "3"):
        monkeypatch.setattr(sys, "argv", [*cli, target])
        generate.main()
    rows = [json.loads(row) for row in (tmp_path / "selfgen-00.jsonl").read_text().splitlines()]
    assert [row["prompt_index"] for row in rows] == [1, 2]
    assert rows[0]["primary_id"] == generate.prompt_id(9) != rows[1]["primary_id"]
    # The end-of-turn stop token is kept when the backend leaves it out.
    assert [row["input_ids"][-2:] for row in rows] == [[50, 7], [50, 7]]
    assert [len(row["input_ids"]) for row in rows] == [11, 5]
    monkeypatch.setattr(sys, "argv", [*cli, "5"])
    with pytest.raises(SystemExit, match="prompts exhausted"):
        generate.main()


def test_sampling_effort_and_tools_reach_the_template(fake_backend, monkeypatch, tmp_path):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    monkeypatch.setattr(generate, "prompts", lambda *args: iter([(4, tools), (5, None)]))
    monkeypatch.setattr(sys, "argv", ["generate", "--model", "tiny", "--out-dir", str(tmp_path),
                                      "--free-ratio", "0", "--batch", "2", "--tokens", "4"])
    generate.main()
    assert FakeTokenizer.calls[0]["tools"] == tools and "tools" not in FakeTokenizer.calls[1]
    assert {c["reasoning_effort"] for c in FakeTokenizer.calls} <= {"low", "medium", "high", "xhigh"}
    p = FakeModel.params[0]
    assert (p.temperature, p.top_p, p.top_k, p.stop_token_ids) == (1.0, 0.95, 64, [6, 7])
    rows = [json.loads(row) for row in (tmp_path / "selfgen-00.jsonl").read_text().splitlines()]
    assert all(row["strength"] in {"low", "medium", "high", "xhigh"} for row in rows)


def test_prompts_cycle_and_carry_tools(monkeypatch):
    rows = [{"conversations": [{"from": "system", "value": "s"}, {"from": "human", "value": "q1"},
                               {"from": "gpt", "value": "a"}]},
            {"messages": [{"role": "user", "content": "q2"}], "tools": '[{"type": "function"}]'},
            {"messages": [{"role": "assistant", "content": "no user turn"}]}]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: rows))
    got = list(generate.prompts("x", "train", 0, 1, passes=2))
    assert len(got) == 4
    assert got[0] == ([{"role": "system", "content": "s"}, {"role": "user", "content": "q1"}], None)
    assert got[1] == ([{"role": "user", "content": "q2"}], [{"type": "function"}])


def test_agent_steps_share_a_task_id_and_skip_unrenderable_runs(fake_backend, monkeypatch, tmp_path):
    steps = [(4, None, "repo__a-1"), ("bad", None, "repo__b-2"), (6, None, "repo__a-1"), (5, None, "repo__c-3")]
    monkeypatch.setattr(generate, "trajectories", lambda *args: iter(steps))
    monkeypatch.setattr(generate, "load_banned", lambda spec: set())
    cli = ["generate", "--model", "tiny", "--source", "agent", "--name", "agentic", "--out-dir", str(tmp_path),
           "--free-ratio", "0", "--max-model-len", "16", "--min-room", "4", "--batch", "1", "--tokens"]
    for target in ("2", "5"):
        monkeypatch.setattr(sys, "argv", [*cli, target])
        generate.main()
    rows = [json.loads(row) for row in (tmp_path / "agentic-00.jsonl").read_text().splitlines()]
    assert [(r["kind"], r["prompt_index"]) for r in rows] == [("agent", 0), ("agent", 2), ("agent", 3)]
    assert rows[0]["primary_id"] == rows[1]["primary_id"] == generate.prompt_id("repo__a-1")
    assert rows[2]["primary_id"] != rows[0]["primary_id"]


def test_chat_mode_does_not_swallow_template_errors(fake_backend, monkeypatch, tmp_path):
    monkeypatch.setattr(generate, "prompts", lambda *args: iter([("bad", None)]))
    monkeypatch.setattr(sys, "argv", ["generate", "--model", "tiny", "--out-dir", str(tmp_path),
                                      "--free-ratio", "0", "--batch", "1", "--tokens", "1"])
    with pytest.raises(TypeError):
        generate.main()


OPENHANDS = {"instance_id": "getmoto__moto-5321", "tools": [
    {"type": "function", "function": {"name": "execute_bash", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "finish", "parameters": None}}], "messages": [
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": "Fix the bug in moto."},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "execute_bash", "arguments": '{"command": "ls"}'}}]},
    {"role": "tool", "content": "OBSERVATION: setup.py", "tool_call_id": "c1", "name": None},
    {"role": "assistant", "content": "Done."}]}
SMITH = {"instance_id": "django-money__django-money.835c1ab8.func_pm__x", "messages": json.dumps([
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": str([{"type": "text", "text": "Fix MoneyWidget."}])},
    {"role": "assistant", "content": "Looking.", "tool_calls": [
        {"id": "t1", "function": {"name": "bash", "arguments": '{"command": "find ."}'}}]},
    {"role": "tool", "content": str([{"type": "text", "text": "OBSERVATION: ./a.py"}]), "tool_call_ids": ["t1"]},
    {"role": "assistant", "content": "Fixed."}])}
HERMES = {"tools": '[{"type": "function", "function": {"name": "get_feed", "parameters": {"type": "object"}}}]',
          "conversations": [
    {"from": "system", "value": "You call functions."},
    {"from": "human", "value": "Show the front door."},
    {"from": "gpt", "value": '<tool_call>\n{"name": "get_feed", "arguments": {"camera": "front"}}\n</tool_call>'},
    {"from": "tool", "value": '<tool_response>\n{"name": "get_feed", "content": {"url": "x"}}\n</tool_response>'},
    {"from": "gpt", "value": "Here it is."}]}
NEBIUS = {"instance_id": "AnalogJ__lexicon-336", "trajectory": [
    {"role": "system", "text": None}, {"role": "user", "text": "Solve the issue."},
    {"role": "ai", "text": "Let me run it."}, {"role": "user", "text": "Traceback ..."},
    {"role": "ai", "text": "Fixed."}]}


def test_recorded_runs_normalize_to_native_tool_calls():
    m = generate.normalize_trajectory(OPENHANDS)
    assert m[2]["tool_calls"][0]["function"] == {"name": "execute_bash", "arguments": {"command": "ls"}}
    assert m[3] == {"role": "tool", "content": "OBSERVATION: setup.py", "name": "execute_bash",
                    "tool_call_id": "c1"}
    tools = generate._agent_tools(OPENHANDS)
    assert tools[1]["function"]["parameters"] == {"type": "object", "properties": {}}
    m = generate.normalize_trajectory(SMITH)
    assert m[1]["content"] == "Fix MoneyWidget." and m[3]["content"] == "OBSERVATION: ./a.py"
    assert m[3]["name"] == "bash" and m[3]["tool_call_id"] == "t1"
    m = generate.normalize_trajectory(HERMES)
    assert m[2]["content"] == "" and m[2]["tool_calls"][0]["function"]["arguments"] == {"camera": "front"}
    assert m[3]["name"] == "get_feed" and m[3]["content"].startswith('{"name"')
    two = dict(HERMES, conversations=[*HERMES["conversations"][:2],
        {"from": "gpt", "value": '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
                                 '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>'},
        {"from": "tool", "value": '<tool_response>{"name": "a", "content": 1}</tool_response>\n'
                                  '<tool_response>{"name": "b", "content": 2}</tool_response>'}])
    m = generate.normalize_trajectory(two)
    assert [(x["name"], x["content"]) for x in m[3:]] == [("a", '{"name": "a", "content": 1}'),
                                                          ("b", '{"name": "b", "content": 2}')]
    assert [x["tool_call_id"] for x in m[3:]] == [c["id"] for c in m[2]["tool_calls"]]
    m = generate.normalize_trajectory(NEBIUS)
    assert [x["role"] for x in m] == ["user", "assistant", "user", "assistant"]
    assert generate.normalize_trajectory({"messages": [{"role": "narrator", "content": "?"}]}) is None
    bad_args = {"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{"}}]}]}
    assert generate.normalize_trajectory(bad_args) is None


def test_cuts_stop_before_an_assistant_turn_and_leave_out_eval_tasks():
    rng = __import__("random").Random(0)
    for row in (OPENHANDS, SMITH, HERMES, NEBIUS):
        for _ in range(10):
            msgs, tools, task = generate.cut_trajectory(row, rng)
            assert msgs[-1]["role"] in ("user", "tool") and any(x["role"] == "user" for x in msgs)
    assert generate.cut_trajectory(OPENHANDS, rng)[2] == "getmoto__moto-5321"
    assert generate.cut_trajectory(HERMES, rng)[2] == "Show the front door."
    swe_bench = dict(OPENHANDS, instance_id="django__django-11099")
    assert generate.cut_trajectory(swe_bench, rng, exclude=generate.SWE_BENCH_REPOS) is None
    assert generate.cut_trajectory(SMITH, rng, exclude=generate.SWE_BENCH_REPOS) is not None
    text = "the quick brown fox jumps over the lazy dog while the cat sleeps on the warm mat today"
    leaked = dict(NEBIUS, trajectory=[{"role": "user", "text": "Issue: " + text}, NEBIUS["trajectory"][2]])
    assert generate.cut_trajectory(leaked, rng, banned=generate.ngrams(text)) is None
    assert generate.cut_trajectory(NEBIUS, rng, banned=generate.ngrams(text)) is not None


def test_trajectory_sources_alternate_and_recut_each_pass(monkeypatch):
    sets = {"a": [OPENHANDS, NEBIUS], "b": [HERMES]}
    monkeypatch.setitem(sys.modules, "datasets",
                        SimpleNamespace(load_dataset=lambda name, config, **k: sets[name]))
    got = list(generate.trajectories("a,b", 0, 1, passes=2, seed=3))
    assert [t for _, _, t in got] == ["getmoto__moto-5321", "Show the front door.", "AnalogJ__lexicon-336"] * 2
    again = list(generate.trajectories("a,b", 0, 1, passes=2, seed=3))
    assert [len(m) for m, _, _ in again] == [len(m) for m, _, _ in got]  # resumable: same cuts


def test_resume_drops_truncated_tail_and_rejects_midfile_corruption(tmp_path):
    shard = tmp_path / "selfgen-00.jsonl"
    good = json.dumps({"input_ids": [1, 2], "new_tokens": 2, "kind": "chat", "prompt_index": 3}) + "\n"
    shard.write_text(good + '{"input_ids": [3, 4], "new_tok', encoding="utf-8")
    assert generate._resume_shard(str(shard)) == (2, 4)
    assert shard.read_text(encoding="utf-8") == good

    shard.write_text('{"bad\n' + good, encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        generate._resume_shard(str(shard))


def test_empty_completion_skipped_and_max_hours_stops_cleanly(fake_backend, monkeypatch, tmp_path):
    class MixedModel(FakeModel):
        def generate(self, prompts, params):
            return [
                SimpleNamespace(outputs=[SimpleNamespace(token_ids=[], finish_reason="stop", stop_reason=None)]),
                SimpleNamespace(outputs=[SimpleNamespace(token_ids=[50], finish_reason="stop", stop_reason=7)]),
            ][:len(prompts)]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=MixedModel, SamplingParams=SimpleNamespace))
    monkeypatch.setattr(generate, "prompts", lambda *args: iter([(3, None), (4, None), (5, None), (6, None)]))
    ticks = iter([0.0, 0.0, 4000.0])  # second batch hits --max-hours 1.0
    monkeypatch.setattr(generate.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(sys, "argv", ["generate", "--model", "tiny", "--out-dir", str(tmp_path),
                                      "--free-ratio", "0", "--batch", "2", "--tokens", "10", "--max-hours", "1.0"])
    generate.main()
    rows = [json.loads(row) for row in (tmp_path / "selfgen-00.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["prompt_index"] == 1

    class AllEmptyModel(FakeModel):
        def generate(self, prompts, params):
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[], finish_reason="stop", stop_reason=None)])
                    for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=AllEmptyModel, SamplingParams=SimpleNamespace))
    monkeypatch.setattr(generate, "prompts", lambda *args: iter([(3, None), (4, None)]))
    monkeypatch.setattr(generate.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(sys, "argv", ["generate", "--model", "tiny", "--out-dir", str(tmp_path / "empty"),
                                      "--free-ratio", "0", "--batch", "2", "--tokens", "10"])
    with pytest.raises(RuntimeError, match="only empty completions"):
        generate.main()
