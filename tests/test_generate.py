"""Exercise generation and resume without vLLM, network access or GPU allocation."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from transformers import AutoTokenizer

from scripts import generate_selfdata as generate


class FakeTokenizer:
    all_special_ids = ()
    calls: ClassVar[list] = []

    def apply_chat_template(self, msgs, **kwargs):
        FakeTokenizer.calls.append(kwargs)
        return list(range(msgs))  # a string here plays a run the template cannot render


class FakeModel:
    params: ClassVar[list] = []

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


def test_generation_resume_and_context_limit(fake_backend, monkeypatch, tmp_path, capsys):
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
    generate.main()  # prompts exhausted: the shard finishes cleanly with exit 0
    assert "prompts exhausted" in capsys.readouterr().out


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
    monkeypatch.setattr(generate, "trajectories", lambda *args, **kw: iter(steps))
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
            msgs, _tools, _task = generate.cut_trajectory(row, rng)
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


def test_agent_adapters_fix_nebius_hermes_smith_loops_and_caps(monkeypatch):
    rng = __import__("random").Random(0)
    # 1. Nebius stores its system instruction in system_prompt.
    nebius_sys = {"instance_id": "a__b-1", "target": True, "trajectory": [
        {"role": "system", "text": None, "system_prompt": "SETTING: autonomous programmer."},
        {"role": "user", "text": "Fix bug."},
        {"role": "ai", "text": "Done."}]}
    m = generate.normalize_trajectory(nebius_sys)
    assert m[0] == {"role": "system", "content": "SETTING: autonomous programmer."}

    # 2. Hermes legacy XML tool instructions are stripped so they do not conflict with native tools.
    hermes_xml = {
        "tools": HERMES["tools"],
        "conversations": [
            {"from": "system", "value": (
                "You are a function calling AI model. You are provided with function signatures within "
                "<tools> </tools> XML tags. You may call one or more functions to assist with the user query. "
                "Don't make assumptions about what values to plug into functions.\n"
                "<tools>\n[{\"name\": \"get_feed\"}]\n</tools>\n"
                "For each function call return a json object within <tool_call> </tool_call> tags:\n"
                "<tool_call>\n{\"name\": <n>, \"arguments\": <a>}\n</tool_call>\n"
            )},
            *HERMES["conversations"][1:],
        ],
    }
    m = generate.normalize_trajectory(hermes_xml)
    assert all(x["role"] != "system" for x in m), "pure XML boilerplate should be dropped"
    assert all("<tool_call>" not in x["content"] and "<tools>" not in x["content"] for x in m)

    # 3. SWE-smith gets declared tools automatically; unknown undeclared tools are rejected.
    _, smith_tools, _ = generate.cut_trajectory(SMITH, rng)
    assert {t["function"]["name"] for t in smith_tools} == {"bash", "str_replace_editor", "submit"}
    undeclared = {"instance_id": "x__y-1", "messages": [
        {"role": "user", "content": "Do it."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "mystery_tool", "arguments": "{}"}}]},
        {"role": "tool", "content": "ok", "tool_call_id": "c1", "name": "mystery_tool"},
        {"role": "assistant", "content": "Done."}]}
    # Any cut past the undeclared call must be rejected.
    assert generate.cut_trajectory(undeclared, __import__("random").Random(1)) is None or all(
        not x.get("tool_calls") for x in generate.cut_trajectory(undeclared, __import__("random").Random(1))[0])

    # 4. Loop detection: the same call three times in a row is a stall; different
    # calls that happen to get the same output (an error, empty output) are not.
    def history(commands):
        msgs = [{"role": "user", "content": "Fix."}]
        for i, cmd in enumerate(commands):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "function": {"name": "bash", "arguments": f'{{"command": "{cmd}"}}'}}]})
            msgs.append({"role": "tool", "content": "Permission denied", "tool_call_id": f"c{i}", "name": "bash"})
        return msgs
    assert not generate._is_looping_history(history(["ls 0", "ls 1", "ls 2", "ls 3"]))
    assert not generate._is_looping_history(history(["make", "make", "ls", "make"]))
    assert generate._is_looping_history(history(["ls", "make", "make", "make"]))

    # 5. resolved_only drops explicit False/0 labels while keeping unlabeled rows; max_per_task caps duplicates.
    failed = dict(OPENHANDS, resolved=False)
    failed_int = dict(OPENHANDS, resolved=0)
    passed_int = dict(OPENHANDS, resolved=1)
    assert generate.cut_trajectory(failed, rng, resolved_only=True) is None
    assert generate.cut_trajectory(failed_int, rng, resolved_only=True) is None
    assert generate.cut_trajectory(passed_int, rng, resolved_only=True) is not None
    assert generate.cut_trajectory(HERMES, rng, resolved_only=True) is not None
    monkeypatch.setitem(sys.modules, "datasets",
                        SimpleNamespace(load_dataset=lambda name, config, **k: [OPENHANDS, OPENHANDS, OPENHANDS]))
    capped = list(generate.trajectories("a", 0, 1, passes=1, seed=0, max_per_task=2))
    assert len(capped) == 2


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


def test_resume_repairs_complete_json_without_newline(tmp_path):
    shard = tmp_path / "selfgen-00.jsonl"
    shard.write_bytes(b'{"new_tokens": 2, "prompt_index": 0}')
    assert generate._resume_shard(str(shard)) == (2, 1)
    with shard.open("a", encoding="utf-8") as f:
        f.write('{"new_tokens": 3, "prompt_index": 1}\n')
    assert generate._resume_shard(str(shard)) == (5, 2)


@pytest.mark.parametrize("data", [[], [{"missing": "x"}], [{"text": ""}]])
def test_configured_decontamination_cannot_silently_disappear(data, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: data))
    with pytest.raises(ValueError, match="decontamination"):
        generate.load_banned("example||test|text")


def test_empty_completion_skipped_and_max_hours_stops_cleanly(fake_backend, monkeypatch, tmp_path):
    clock = [0.0]

    class MixedModel(FakeModel):
        def generate(self, prompts, params):
            clock[0] = 4000.0  # the next batch would start past --max-hours 1.0
            return [
                SimpleNamespace(outputs=[SimpleNamespace(token_ids=[], finish_reason="stop", stop_reason=None)]),
                SimpleNamespace(outputs=[SimpleNamespace(token_ids=[50], finish_reason="stop", stop_reason=7)]),
            ][:len(prompts)]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=MixedModel, SamplingParams=SimpleNamespace))
    monkeypatch.setattr(generate, "prompts", lambda *args: iter([(3, None), (4, None), (5, None), (6, None)]))
    monkeypatch.setattr(generate.time, "monotonic", lambda: clock[0])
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


def test_llama_server_sampling_switches_off_its_own_defaults():
    body = generate.server_sampling({"temperature": 1.0, "top_p": 0.95, "top_k": 64})
    assert (body["temperature"], body["top_p"], body["top_k"]) == (1.0, 0.95, 64)
    assert (body["min_p"], body["repeat_penalty"], body["dry_multiplier"], body["xtc_probability"]) == (0, 1, 0, 0)
    assert body["samplers"] == ["top_k", "temperature", "top_p"]
    assert body["return_tokens"] and not body["ignore_eos"] and body["stop"] == []
    assert generate.server_sampling({})["top_k"] == 0  # no top-k in the config: off, as in vLLM


def test_llama_server_answers_end_on_the_teacher_stop_tokens(monkeypatch):
    replies, sent = [], []

    def post(url, body, timeout, retries):
        sent.append(body)
        return replies.pop(0)

    monkeypatch.setattr(generate, "_post_retrying", post)
    # llama.cpp ends on a token the teacher does not stop at: the answer is resumed from there.
    replies[:] = [{"tokens": [5, 99], "stop_type": "eos"}, {"tokens": [9, 7], "stop_type": "eos"}]
    assert generate.server_complete("u", [1, 2], 10, {}, [7], seed=3) == ([5, 99, 9, 7], "stop", 1)
    assert sent[1]["prompt"] == [1, 2, 5, 99] and sent[1]["n_predict"] == 8 and sent[1]["seed"] != sent[0]["seed"]
    # It runs past a teacher stop token it does not know: cut after it.
    replies[:] = [{"tokens": [5, 7, 8], "stop_type": "limit"}]
    assert generate.server_complete("u", [1], 3, {}, [7], seed=0) == ([5, 7], "stop", 0)
    replies[:] = [{"tokens": [5, 6, 8], "stop_type": "limit"}]
    assert generate.server_complete("u", [1], 3, {}, [7], seed=0) == ([5, 6, 8], "length", 0)


class FakeServer:
    """A llama-server stand-in: answers [100 + prompt length, 7], slower for some prompts."""

    def __enter__(self):
        import http.server
        import threading
        import time as _time

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({"status": "ok"} if self.path == "/health" else {"total_slots": 3})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                n = len(body["prompt"])
                _time.sleep(0.05 * ((7 - n) % 3))  # later prompts often finish first
                self._send({"tokens": [100 + n, 7], "stop_type": "eos"})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __exit__(self, *exc):
        self.httpd.shutdown()


def test_llama_server_backend_writes_in_prompt_order_and_resumes(fake_backend, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(generate, "prompts", lambda *args: iter([(n, None) for n in range(3, 12)]))
    with FakeServer() as url:
        cli = ["generate", "--model", "tiny", "--out-dir", str(tmp_path), "--free-ratio", "0",
               "--backend", "llama-server", "--server-url", url, "--progress-every", "0.01", "--tokens"]
        for target in ("6", "14"):
            monkeypatch.setattr(sys, "argv", [*cli, target])
            generate.main()
    rows = [json.loads(row) for row in (tmp_path / "selfgen-00.jsonl").read_text().splitlines()]
    assert [r["prompt_index"] for r in rows] == list(range(7))
    assert all(r["input_ids"][-2:] == [100 + len(r["input_ids"]) - 2, 7] and r["finish"] == "stop" for r in rows)
    assert "generated +" in capsys.readouterr().out
    assert not (tmp_path / "selfgen-00.jsonl.lock").exists()


def test_server_request_timeout_is_propagated(monkeypatch, tmp_path):
    def timeout(*args):
        raise TimeoutError("request timed out")

    monkeypatch.setattr(generate, "wait_for_server", lambda *a: {"total_slots": 1})
    monkeypatch.setattr(generate, "server_complete", timeout)
    args = SimpleNamespace(server_url="test", server_wait=1, concurrency=1, shard=0, seed=0,
                           max_new=5, max_model_len=10, request_timeout=1, progress_every=10)
    with (tmp_path / "shard").open("w") as out:
        writer = generate.ShardWriter(out, "shard", 0, 10, 0, None, every=30)
        items = iter([([1], ("chat", None, 0, "p"))])
        with pytest.raises(TimeoutError, match="request timed out"):
            generate.run_server(args, writer, items, {}, [7], lambda: False)


def test_server_run_stops_without_waiting_for_a_stuck_request(monkeypatch, tmp_path):
    import threading
    import time
    release = threading.Event()

    def complete(url, ids, *rest):
        if ids == [1]:
            raise TimeoutError("request timed out")
        release.wait(60)  # a request stuck in a hung server
        return [7], "stop", 0

    monkeypatch.setattr(generate, "wait_for_server", lambda *a: {"total_slots": 2})
    monkeypatch.setattr(generate, "server_complete", complete)
    args = SimpleNamespace(server_url="test", server_wait=1, concurrency=2, shard=0, seed=0,
                           max_new=5, max_model_len=10, request_timeout=1, progress_every=10)
    try:
        with (tmp_path / "shard").open("w") as out:
            writer = generate.ShardWriter(out, "shard", 0, 10, 0, None, every=30)
            items = iter([([1], ("chat", None, 0, "p")), ([2], ("chat", None, 1, "q"))])
            t0 = time.monotonic()
            with pytest.raises(TimeoutError, match="request timed out"):
                generate.run_server(args, writer, items, {}, [7], lambda: False)
            assert time.monotonic() - t0 < 5
        stuck = [t for t in threading.enumerate() if t is not threading.current_thread() and t.is_alive()
                 and not t.daemon and t.name != "MainThread"]
        assert not stuck  # nothing left that would hold the process open at exit
    finally:
        release.set()


def test_shard_lock_blocks_a_second_writer_and_takes_over_abandoned_ones(tmp_path):
    import os
    shard = str(tmp_path / "selfgen-00.jsonl")
    first = generate.ShardLock(shard, stale=60, settle=0)
    first.acquire()
    with pytest.raises(SystemExit, match="being written by"):
        generate.ShardLock(shard, stale=60, settle=0).acquire()
    os.utime(first.path, (0, 0))  # untouched for ages: its machine dropped out
    second = generate.ShardLock(shard, stale=60, settle=0)
    second.acquire()
    first.release()  # the old run coming back must not delete the new owner's lock
    assert os.path.exists(second.path)
    second.release()
    assert not os.path.exists(second.path)


def test_config_supplies_the_settings_and_splits_the_tokens_over_shards():
    pilot = generate.config_defaults("configs/pilot.yaml", "generate", 15)
    assert pilot["model"] == "unsloth/Muse-Glimmer-1.5-30B" and pilot["tokens"] == pytest.approx(3e6)
    assert pilot["prompts"] == "mlabonne/open-perfectblend" and pilot["free_ratio"] == 0.15
    agent = generate.config_defaults("configs/phase2.yaml", "generate_agentic", 15)
    assert (agent["source"], agent["max_model_len"], agent["name"]) == ("agent", 32768, "agentic")
    assert agent["resolved_only"] is False and agent["max_per_task"] == 2
    assert agent["cut_budgets"] == "0:6656:0.7,6656:14336:0.3"
    with pytest.raises(SystemExit, match="no 'nope' section"):
        generate.config_defaults("configs/pilot.yaml", "nope", 1)


def test_a_run_whose_lock_was_taken_over_stops_before_writing(tmp_path):
    shard = str(tmp_path / "selfgen-00.jsonl")
    lock = generate.ShardLock(shard, stale=60, settle=0)
    lock.acquire()
    assert lock.beat() and not lock.lost
    with open(lock.path, "w", encoding="utf-8") as f:
        json.dump({"host": "elsewhere", "pid": 1, "token": "theirs"}, f)
    # No heartbeat has run since the takeover.
    assert not lock.lost
    with open(shard, "a", encoding="utf-8") as out:
        writer = generate.ShardWriter(out, shard, 0, 10, 0, lock, every=60)
        with pytest.raises(SystemExit, match="took over"):
            writer.add([1], ("chat", None, 0, "p"), [2, 7], "stop")
    lock.release()  # leaves the new owner's lock alone
    assert lock.lost
    assert json.loads(Path(lock.path).read_text(encoding="utf-8"))["token"] == "theirs"
    assert Path(shard).read_text(encoding="utf-8") == ""


def _long_run(turns=12):
    msgs = [{"role": "user", "content": "Fix the bug."}]
    for i in range(turns):
        msgs.append({"role": "assistant", "content": f"step {i}"})
        msgs.append({"role": "user", "content": f"result {i}"})
    msgs.append({"role": "assistant", "content": "done"})
    return msgs


def test_cut_points_fall_into_the_length_bands():
    assert generate.parse_budgets("0:6656:0.7, 6656:14336:0.3") == [(0, 6656, 0.7), (6656, 14336, 0.3)]
    for bad in ("6656:0:1", "0:10", "0:10:0", "a:b:c"):
        with pytest.raises(ValueError):
            generate.parse_budgets(bad)
    msgs = _long_run()
    points = [k for k, m in enumerate(msgs) if m["role"] == "assistant"]  # 1, 3, ..., 25
    renders = []

    def measure(prefix, tools):  # 1000 tokens per message
        renders.append(len(prefix))
        return 1000 * len(prefix)

    budgets = [(0, 6656, 1.0), (6656, 14336, 1.0)]
    seen = set()
    for seed in range(200):
        renders.clear()
        k = generate._pick_point(points, msgs, None, __import__("random").Random(seed), budgets, measure)
        assert 1000 * k <= 6656 or 6656 < 1000 * k <= 14336
        assert len(set(renders)) <= 10, "binary search, not a render per turn"
        seen.add(1000 * k > 6656)
    assert seen == {False, True}, "both bands are used"
    # A run too short for the long band still gives a short cut, and a run
    # whose first prompt is already too long gives none.
    short = msgs[:6]
    pts = [k for k in points if k < 6]
    assert all(generate._pick_point(pts, short, None, __import__("random").Random(s), [(6656, 14336, 1.0),
               (0, 6656, 0.01)], measure) in pts for s in range(20))
    assert generate._pick_point(points, msgs, None, __import__("random").Random(0), [(0, 500, 1.0)], measure) is None
    # Unrenderable prefixes count as too long.
    assert generate._pick_point(points, msgs, None, __import__("random").Random(0), budgets,
                                lambda p, t: None) is None


def test_cut_budgets_reach_the_trajectory_cutter(monkeypatch):
    row = {"messages": _long_run(), "instance_id": "o__r-1"}
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda name, config, **k: [row]))
    got = list(generate.trajectories("a", 0, 1, passes=3, seed=1, budgets=[(0, 4500, 1.0)],
                                     measure=lambda p, t: 1000 * len(p)))
    assert got and all(len(prefix) <= 4 for prefix, _, _ in got)


def test_cut_budgets_must_fit_the_context(tmp_path, monkeypatch, capsys):
    base = ["x", "--model", "m", "--out-dir", str(tmp_path), "--source", "agent", "--tokens", "10",
            "--max-model-len", "8192", "--min-room", "1024", "--cut-budgets"]
    for spec, message in (("0:7500:1", "leave min_room"), ("0:10", "min:max:weight")):
        monkeypatch.setattr(sys, "argv", [*base, spec])
        with pytest.raises(SystemExit):
            generate.main()
        assert message in capsys.readouterr().err


def test_cut_search_matches_a_full_scan():
    import random as _random
    rng = _random.Random(7)
    for _ in range(300):
        n = rng.randint(1, 60)
        sizes = sorted(rng.randint(500, 40000) for _ in range(n))
        msgs = [{"role": "user", "content": "x"}] * (n + 1)
        points = list(range(1, n + 1))
        lo = rng.randint(0, 20000)
        hi = lo + rng.randint(1, 15000)
        seen = []

        def measure(prefix, tools, sizes=sizes, seen=seen):
            seen.append(len(prefix))
            return sizes[len(prefix) - 1]

        inside = {p for p, s in zip(points, sizes, strict=True) if lo < s <= hi}
        got = generate._pick_point(points, msgs, None, _random.Random(1), [(lo, hi, 1.0)], measure)
        assert (got in inside) if inside else got is None
        assert len(set(seen)) <= 4 * max(1, n).bit_length() + 2


@pytest.mark.parametrize("module", ["scripts.generate_selfdata", "tg.utils"])
def test_exit_now_keeps_the_code_and_runs_exit_handlers(module):
    import subprocess
    code = (f"import atexit, {module} as m\n"
            "atexit.register(lambda: print('handler', flush=True))\n"
            "print('done', flush=True)\n"
            "m.exit_now(3)\n")
    r = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120)
    assert (r.returncode, r.stdout.split()) == (3, ["done", "handler"])


def test_prefetch_keeps_order_and_raises_producer_errors():
    assert list(generate.prefetch(iter(range(50)), 4)) == list(range(50))

    def broken():
        yield 1
        raise SystemExit("prompts gone")

    got = generate.prefetch(broken(), 2)
    assert next(got) == 1
    with pytest.raises(SystemExit, match="prompts gone"):
        next(got)
