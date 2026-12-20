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
        return list(range(msgs))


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
