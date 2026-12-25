"""Offline tests for pack: mixture, shards, dates, efforts, job flows Pythondry-run, resume. A Jinja template string stands in for the teacher'schat template and a fake tokenizer renders it, so no model is needed."""

import gzip
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import generate_selfdata as generate

TEMPLATE = """
{{- '' -}}
{%- set current_date = current_date | default('') -%}
{%- set reasoning_effort = reasoning_effort | default('medium') -%}
{%- if messages and messages[0].role == 'system' -%}
    {{- messages[0].content -}}
    {%- if current_date -%}{{- '\nCurrent date: ' ~ current_date ~ '.' -}}{%- endif -%}
    {{- '\nReasoning strength: ' ~ (8 if reasoning_effort == 'low' else
        32 if reasoning_effort == 'medium' else 256 if reasoning_effort == 'high' else 512) ~ '.' -}}
    {%- set ns = messages[1:] -%}
{%- else -%}
    {%- if current_date -%}{{- 'Current date: ' ~ current_date ~ '.\n' -}}{%- endif -%}
    {{- 'Reasoning strength: ' ~ (8 if reasoning_effort == 'low' else
        32 if reasoning_effort == 'medium' else 256 if reasoning_effort == 'high' else 512) ~ '.\n' -}}
    {%- set ns = messages -%}
{%- endif -%}
{%- for m in ns -%}
    {%- if m.role == 'user' -%}
        {{- '<|start|>user<|message|>' -}}
        {%- for p in (m.content if (m.content is string) == false else []) -%}
            {%- if p.type == 'image' -%}{{- '<|patch|>' -}}
            {%- elif p.type == 'text' -%}{{- p.text -}}
            {%- endif -%}
        {%- endfor -%}
        {%- if (m.content is string) == true -%}{{- m.content -}}{%- endif -%}
        {{- '<|end|>' -}}
    {%- elif m.role == 'tool' -%}
        {{- '<|start|>tool ' ~ (m.name or '') ~ '<|message|>' ~ m.content ~ '<|eot|>' -}}
    {%- elif m.role == 'assistant' -%}
        {%- if m.reasoning_content -%}
            {{- '<|start|>assistant to=self<|message|>' ~ m.reasoning_content ~ '<|eom|>' -}}
        {%- endif -%}
        {%- if m.tool_calls -%}
            {%- if m.content -%}{{- '<|start|>assistant to=commentary<|message|>' ~ m.content ~ '<|eom|>' -}}{%- endif -%}
            {%- for tc in m.tool_calls -%}
                {%- if tc.function.arguments is not mapping -%}
                    {{- raise_exception('arguments must be a mapping, as in the teacher template') -}}
                {%- endif -%}
                {{- '<|start|>assistant to=' ~ tc.function.name ~ '<|message|><atem:function_calls>'
                   ~ tc.function.arguments | tojson ~ '</atem:function_calls>' -}}
                {{- ('<|eot|>' if loop.last else '<|eom|>') -}}
            {%- endfor -%}
        {%- elif m.content -%}
            {{- '<|start|>assistant to=user<|message|>' ~ m.content ~ '<|eot|>' -}}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%}
"""


class TemplateTokenizer:
    """Renders TEMPLATE like the teacher's tokenizer would, with ids that are
    the characters of the rendered text (enough to test length limits)."""

    all_special_ids = ()
    bos_token_id = None

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=True, **kwargs):
        rendered = generate_jinja(TEMPLATE, msgs, add_generation_prompt, kwargs)
        if tokenize:
            return list(rendered.encode("utf-8"))
        return rendered

    def decode(self, tokens, **_):
        return bytes(tokens).decode("utf-8", errors="replace")

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))


def generate_jinja(source, msgs, add_generation_prompt, kwargs):
    from jinja2.sandbox import SandboxedEnvironment
    env = SandboxedEnvironment(autoescape=False)
    env.filters["tojson"] = json.dumps

    def raise_exception(message):
        raise ValueError(message)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(source).render(
        messages=msgs, add_generation_prompt=add_generation_prompt, **kwargs)


def test_fake_template_mimics_the_teacher_structure():
    tok = TemplateTokenizer()
    out = tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "sha256": "ab"}, {"type": "text", "text": "hi"}]}],
        add_generation_prompt=True, tokenize=False, current_date="2027-01-02", reasoning_effort="high")
    assert out == ("Current date: 2027-01-02.\nReasoning strength: 256.\n"
                   "<|start|>user<|message|><|patch|>hi<|end|><|start|>assistant")
    # current_date absent: the date line is dropped, as in the teacher's template
    assert tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=True,
                                   add_generation_prompt=True) == \
        list(b"Reasoning strength: 32.\n<|start|>user<|message|>hi<|end|><|start|>assistant")


def job(source, key, kind="chat", job_type="single", **extra):
    base = {"id": f"{source}:{key}", "source": source, "licence": "Apache-2.0", "kind": kind,
            "lang": "en", "job": job_type,
            "messages": [{"role": "user", "content": f"{source} {key} prompt"}]}
    base.update(extra)
    return base


def write_packs(path, sources: dict[str, list[dict]]):
    path.mkdir(parents=True, exist_ok=True)
    for name, jobs in sources.items():
        with gzip.open(path / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for j in jobs:
                f.write(json.dumps(j) + "\n")


MULTI_PACK = [dict(job("a", 5), samples=3)]


def make_ctx(tok, packs, shard=0, num_shards=1, seed=0, max_model_len=4096, mix=None,
              efforts="{}", caps="{}", backend="llama-server"):
    args = SimpleNamespace(packs=str(packs), mix=mix or "a:1,b:1", shard=shard, num_shards=num_shards,
                           seed=seed, template_kwargs="{}", max_model_len=max_model_len,
                           max_new=256, efforts_by_kind=efforts, max_new_by_effort=caps,
                           strength_key="reasoning_effort", backend=backend)
    if isinstance(caps, str):  # parsed inside caps_of_json; mirror that here
        args.max_new_by_effort = caps
    weights = generate.efforts_by_kind(json.loads(efforts))
    import collections
    ctx = generate.Ctx(args, tok, collections.Counter(), weights,
                       generate.caps_of_json(args), {"temperature": 1.0}, [7])
    ctx.vllm = backend == "vllm"
    return ctx


def mine_shard(jobs, shard, num_shards):
    return [j for j in jobs if generate.mine(j["id"], shard, num_shards)]


def test_shard_assignment_and_mixture_determinism(tmp_path):
    jobs_a = [job("a", i, kind="code") for i in range(40)]
    jobs_b = [job("b", i, kind="chat") for i in range(40)]
    write_packs(tmp_path, {"a": jobs_a, "b": jobs_b})
    args = SimpleNamespace(packs=str(tmp_path), mix="a:2,b:1", shard=1, num_shards=3, seed=7,
                           samples=1)
    from collections import Counter
    jobs12 = list(generate.pack_jobs(args, random.Random("s"), set()))
    jobs13 = list(generate.pack_jobs(args, random.Random("s"), set()))
    ids = [j["id"] for j, _no, _n in jobs12]
    assert ids == [j["id"] for j, _no, _n in jobs13]  # deterministic
    # only this shard's jobs, every job appears exactly once
    assert sorted(ids) == sorted({j["id"] for j in mine_shard(jobs_a, 1, 3) + mine_shard(jobs_b, 1, 3)})
    # weight 2:1 shows in the interleaving order, not the totals (both drain)
    counts = Counter(i.split(":")[0] for i in ids[:12])
    assert counts["a"] >= 2 * counts["b"] - 2


def test_resume_skips_finished_jobs_and_samples(tmp_path):
    jobs_a = [job("a", i) for i in range(20)]
    write_packs(tmp_path, {"a": jobs_a})
    shard_file = tmp_path / "selfgen-00.jsonl"
    done = {("a:0", 1), ("a:1", 1), ("a:2", 1)}
    for pid, sample in done:
        shard_file.open("a").write(json.dumps({"pack_id": pid, "sample": sample}) + "\n")
    args = SimpleNamespace(packs=str(tmp_path), mix="a:1", shard=0, num_shards=1, seed=0)
    ids = [j[0]["id"] for j in generate.pack_jobs(args, random.Random("s"),
                                                  generate.finished_ids(str(shard_file)))]
    assert all(i not in {"a:0", "a:1", "a:2"} for i in ids)

    write_packs(tmp_path / "again", {"a": MULTI_PACK})
    ids2 = [j[1] for j in generate.pack_jobs(
        SimpleNamespace(packs=str(tmp_path / "again"), mix="a:1", shard=0, num_shards=1, seed=0),
        random.Random("s"), {("a:5", 1)})]
    assert ids2 == [2, 3]  # the remaining samples of a half-done multi-sample job


def test_dates_are_deterministic_windowed_and_sometimes_empty():
    import datetime
    dates = {generate.sample_date(f"x:{i}") for i in range(400)}
    assert "" in dates  # the 5% empty share
    nonempty = [d for d in dates if d]
    first = datetime.date(2026, 3, 1).isoformat()
    last = datetime.date(2027, 12, 31).isoformat()
    assert min(nonempty) >= first and max(nonempty) <= last
    assert generate.sample_date("x:5") == generate.sample_date("x:5")


def test_efforts_follow_kind_weights_and_job_override(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path, efforts=json.dumps({"code": "1/0/0/0", "chat": "0/0/0/1"}))
    assert all(ctx.effort(job("a", i, kind="code")) == "low" for i in range(20))
    assert all(ctx.effort(job("a", i, kind="chat")) == "xhigh" for i in range(20))
    assert ctx.effort(job("a", 0, kind="chat", effort="medium")) == "medium"  # the job wins


def test_single_flow_renders_date_effort_and_answers(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    j = job("a", "one", kind="chat")
    row = generate.drive_job(j, 1, ctx, make_fake_complete("Sure thing.", "stop"))
    text = bytes(row.ids).decode()
    assert row.meta["pack_id"] == "a:one" and row.meta["job"] == "single"
    assert f"Current date: {row.meta['date']}" in text
    assert "Reasoning strength:" in text
    assert row.new == list(b"Sure thing.<|eot|>") or row.new[-1] == 7


def make_fake_complete(answer: bytes | str, finish="stop", stop_id=7):
    """A complete() whose answer text is fixed; trailing stop ids are added."""
    if isinstance(answer, str):
        answer = list(answer.encode())
    def complete(ask, sampling):
        ids = list(answer) + ([stop_id] if finish == "stop" else [])
        return ids, finish
    return complete


def test_chain_flow_appends_clean_answers_to_history(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    # the packs' shape: the first user turn is in the messages, the later ones in turns
    j = job("a", "c1", kind="chat", job_type="chain", turns=["Two?"],
            messages=[{"role": "user", "content": "One?"}])
    raw1 = "to=user<|message|>First answer<|eot|>"
    raw2 = "to=user<|message|>Second answer<|eot|>"
    answers = iter([raw1, raw2])
    asks = []
    def complete(ask, sampling):
        asks.append(bytes(ask.ids).decode() if ask.ids is not None else ask.text)
        return list(next(answers).encode()) + [7], "stop"
    row = generate.drive_job(j, 1, ctx, complete)
    assert len(asks) == 2
    assert "First answer" not in asks[0] and "One?" in asks[0]
    assert "First answer" in asks[1] and "Two?" in asks[1]
    # the template renders history itself: the raw recipient header is not echoed
    assert asks[1].count("to=user<|message|>") == 1  # only the generation prompt's header
    assert bytes(row.ids).decode().endswith("<|start|>user<|message|>Two?<|end|><|start|>assistant")
    assert bytes(row.new).decode() == "to=user<|message|>Second answer<|eot|>" + chr(7)


def test_chain_flow_strips_prior_reasoning_from_history(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    j = job("a", "c2", kind="chat", job_type="chain", turns=["Two?"],
            messages=[{"role": "user", "content": "One?"}])
    raws = ["to=self<|message|>let me think<|eom|>to=user<|message|>First<|eot|>",
            "to=user<|message|>Second<|eot|>"]
    answers = iter(raws)
    def complete(ask, sampling):
        return list(next(answers).encode()) + [7], "stop"
    row = generate.drive_job(j, 1, ctx, complete)
    prompt = bytes(row.ids).decode()
    # history holds the reasoning as reasoning_content; the template re-renders it once
    assert prompt.count("to=self<|message|>let me think<|eom|>") == 1
    # the final row ends with the last answer appended to the last rendered prompt
    assert prompt.endswith("<|start|>assistant")
    assert bytes(row.new).decode() == "to=user<|message|>Second<|eot|>" + chr(7)


def test_self_flow_asks_for_a_user_message_then_answers_it(tmp_path, monkeypatch):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path, efforts=json.dumps({"self": "1/0/0/0"}))
    monkeypatch.setenv("TG_SELF_PROMPTS", json.dumps(["Write a message about {domain} in {lang}."]))
    generate._self_instruction.list = None  # a previous test may have cached the list
    j = job("a", "s1", kind="self", job_type="self")
    asks = []
    def complete(ask, sampling):
        asks.append((ask.tag, bytes(ask.ids).decode()))
        if ask.tag == "sample":
            return list(b"to=self<|message|>A cook.<|eom|>to=user<|message|>"
                        b"\"How do I cook pasta al dente?\"<|eot|>") + [7], "stop"
        return list(b"to=user<|message|>Boil salty water.<|eot|>") + [7], "stop"
    row = generate.drive_job(j, 1, ctx, complete)
    assert [tag for tag, _ in asks] == ["sample", ""]
    request = asks[0][1]
    assert "Write a message about " in request and "{domain}" not in request and "{lang}" not in request
    prompt = bytes(row.ids).decode()
    # the request and the teacher's reasoning about it never enter the row; the message does, unquoted
    assert "Write a message" not in prompt and "A cook." not in prompt
    assert row.meta["user"] == "How do I cook pasta al dente?"
    assert prompt.count("How do I cook pasta al dente?") == 1 and '"How do I' not in prompt
    assert row.meta["effort"] == "low"


def test_self_flow_rejects_bad_samples(tmp_path, monkeypatch):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    monkeypatch.setenv("TG_SELF_PROMPTS", json.dumps(["Write a message about {domain}."]))
    generate._self_instruction.list = None
    j = job("a", "s2", kind="self", job_type="self")
    ctx.remember("How long should I boil an egg for a soft yolk and a firm white?")
    bad = [("Sure, here is a message you could send.", "stop"), ("short", "stop"),
           ("I can't write that.", "stop"), ("A message that was cut off in the middle of", "length"),
           ("How long should I boil an egg for a soft yolk and a firm white?", "stop"),  # near duplicate
           ("", "stop"), ("Here is one: what is a roux?", "stop"), ("Of course! What is a roux?", "stop")]
    answers = iter(bad)
    requests = set()
    def complete(ask, sampling):
        if ask.tag == "sample":
            requests.add(bytes(ask.ids).decode())
            text, finish = next(answers)
            return list(f"to=user<|message|>{text}<|eot|>".encode()) + [7], finish
        raise AssertionError("no answer request should happen")
    row = generate.drive_job(j, 1, ctx, complete)
    assert row is None
    assert ctx.notes["self samples rejected"] == generate.SELF_MAX_TRIES
    assert ctx.notes["self jobs dropped after rejected samples"] == 1
    assert len(requests) > 1  # a retry draws a new domain


def test_self_instruction_fills_domain_and_language_and_keeps_other_braces(monkeypatch):
    import random
    monkeypatch.setenv("TG_SELF_PROMPTS", json.dumps(["Help with {domain} in {lang}, e.g. {x: 1}."]))
    generate._self_instruction.list = None
    text = generate._self_instruction(random.Random(1))
    assert "{domain}" not in text and "{lang}" not in text and "{x: 1}" in text
    monkeypatch.delenv("TG_SELF_PROMPTS")
    generate._self_instruction.list = None
    text = generate._self_instruction(random.Random(1))
    assert text.startswith("Write one message that a real person might send") and "{" not in text
    generate._self_instruction.list = None


def test_unquote_strips_only_a_pair_around_the_whole_message():
    assert generate.unquote('"How do I cook rice?"') == "How do I cook rice?"
    assert generate.unquote("\u201cWie koche ich Reis?\u201d") == "Wie koche ich Reis?"
    assert generate.unquote("\u00abComment cuire le riz ?\u00bb") == "Comment cuire le riz ?"
    kept = '"Hi Sarah," is how my email starts. Can you make it "friendlier"?'
    assert generate.unquote(kept) == kept
    assert generate.unquote('"') == '"'


def test_persona_flow_two_stages_and_clean_row(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    j = job("a", "p1", kind="persona", job_type="persona", persona="a gardener",
            topic="tomatoes", lang="en")
    asks_text = []
    def complete(ask, sampling):
        asks_text.append(bytes(ask.ids).decode())
        if "gardener" in asks_text[-1]:
            return list(b"to=user<|message|>Which tomato varieties grow in pots?<|eot|>"
) + [7], "stop"
        return list(b"to=user<|message|>Determinate bush varieties.<|eot|>") + [7], "stop"
    row = generate.drive_job(j, 1, ctx, complete)
    assert "gardener" in asks_text[0]  # stage 1 renders the persona request
    assert "gardener" not in bytes(row.ids).decode()  # the instruction never enters the row
    assert "Which tomato varieties grow in pots?" in bytes(row.ids).decode()


def test_persona_and_doctask_requests_cut_off_are_dropped(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    asks = []

    def cut(ask, sampling):  # stage 1 runs out of tokens in the middle of the request
        asks.append(ask.max_new)
        return list(b"to=user<|message|>Which tomato varieties grow in"), "length"
    j = job("a", "p9", kind="persona", job_type="persona", persona="a gardener", lang="en")
    assert generate.drive_job(j, 1, ctx, cut) is None
    assert asks == [generate.SELF_REQUEST_MAX] and ctx.notes["persona requests rejected"] == 1
    j = job("a", "d9", kind="science", job_type="doctask", doc="A short document. " * 20, lang="en")
    asks.clear()
    assert generate.drive_job(j, 1, ctx, cut) is None
    assert asks[0] == min(generate.DOCTASK_LIST_MAX, ctx.args.max_model_len - 1) or asks[0] > 1024
    assert ctx.notes["doctask task lists rejected"] == 1


def test_answers_that_end_on_the_tokenizers_eos_parse_like_eot():
    for end in ("<|eot|>", "<|end_of_text|>", "<|eot|><|end_of_text|>", ""):
        assert generate.split_answer(f"to=self<|message|>think<|eom|>to=user<|message|>Hi there{end}") == \
            ("think", "Hi there", None)
        assert generate.split_answer(f"Plain answer{end}") == (None, "Plain answer", None)
    # nothing but reasoning: no content, as with <|eom|> (the flows drop it)
    assert generate.split_answer("to=self<|message|>think<|end_of_text|>") == ("think", "", None)
    assert generate.history_answer("to=user<|message|>Done.<|end_of_text|>")["content"] == "Done."


def test_doctask_flow_builds_a_task_conversation(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    doc = "Chapter one. The bridge opened in 1901. Chapter two. tolls ended in 1923."
    j = job("a", "d1", kind="science", job_type="doctask", doc=doc, lang="en")
    task_list = json.dumps([
        {"request": "When did the tolls end?", "type": "extraction"},
        {"request": "Summarise the document in one sentence.", "type": "summary"},
        {"request": "Comment on the dates.", "type": "critique"}])
    asks_text = []
    def complete(ask, sampling):
        asks_text.append(bytes(ask.ids).decode())
        if len(asks_text) == 1:
            return list(task_list.encode()) + [7], "stop"
        return list(f"to=user<|message|>Answer {len(asks_text)}.<|eot|>".encode()) + [7], "stop"
    row = generate.drive_job(j, 1, ctx, complete)
    assert row is not None
    assert len(asks_text) == 4  # the task request plus three answers
    assert "When did the tolls end?" in asks_text[1]
    # history grows: the second task already holds the first answer
    assert "Summarise" in asks_text[2] and "Answer 2" in asks_text[2]
    assert ctx.notes.get("doctask task lists rejected", 0) in (0, 1)


def test_image_flow_sends_the_marker_and_base64(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    (images / "aa.bb").write_bytes(b"aa")
    j = job("a", "i1", kind="image", job_type="image", images=["aa"],
            messages=[{"role": "user", "content": [
                {"type": "image", "sha256": "aa"}, {"type": "text", "text": "What is this?"}]}])
    seen = []
    def complete(ask, sampling):
        seen.append(ask)
        return list(b"to=user<|message|>A cat.<|eot|>") + [7], "stop"
    row = generate.drive_job(j, 1, ctx, complete)
    ask = seen[0]
    assert ask.images == [b"aa"] or ask.images == ["YWE="]  # the payload, read unchanged
    assert generate.MEDIA_MARKER in ask.text and "<|patch|>" not in ask.text
    assert row.ids is None  # a text row
    assert row.prompt == ask.text
    assert row.answer == "to=user<|message|>A cat.<|eot|>"  # raw answer, stop ids stripped


def test_image_flow_skips_without_a_projector(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path, backend="llama-server")
    ctx.vision = False
    j = job("a", "i2", kind="image", job_type="image", images=["aa"],
            messages=[{"role": "user", "content": [{"type": "image", "sha256": "aa"}]}])
    row = generate.drive_job(j, 1, ctx, lambda ask, sampling: ([], "stop"))
    assert row is None
    assert ctx.notes["image jobs skipped: no projector"] == 1
    ctx.vllm = True
    assert generate.drive_job(j, 1, ctx, lambda ask, sampling: ([], "stop")) is None
    assert ctx.notes["image jobs need llama-server"] == 1


def test_overlong_prompt_is_skipped_and_counted(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path, max_model_len=200)
    j = job("a", "big", kind="chat", messages=[{"role": "user", "content": "x" * 400}])
    row = generate.drive_job(j, 1, ctx, make_fake_complete("Nope", "stop"))
    assert row is None
    assert ctx.notes["prompts skipped as overlong"] == 1


def test_multi_sample_jobs_draw_fresh_dates_and_efforts(tmp_path):
    j = job("a", "m1", kind="chat", samples=2)
    dates = {generate.sample_date(f"{j['id']}:{n}") for n in (1, 2)}
    assert len(dates) == 2  # sample 2 gets its own date bucket
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path, efforts=json.dumps(
        {"chat": ".25/.25/.25/.25"}), mix="a:1")
    flows = [generate.flow_of(j, n, ctx) for n in (1, 2)]
    assert flows[0] is not flows[1]


# --------------------------------------------------------------------- end to end

class FakePackServer:
    """A llama-server stand-in that answers every request with a fixed reply."""

    def __enter__(self):
        import http.server
        import threading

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
                self._send({"status": "ok"} if self.path == "/health"
                           else {"total_slots": 2, "modalities": {"vision": True}})

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self._send({"tokens": list(b"to=user<|message|>Reply.<|eot|>") + [7],
                            "stop_type": "eos"})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __exit__(self, *exc):
        self.httpd.shutdown()


def pack_cli(tmp_path, url, extra=()):
    return ["generate", "--model", "tiny", "--out-dir", str(tmp_path), "--free-ratio", "0",
            "--backend", "llama-server", "--server-url", url, "--progress-every", "0.01",
            "--template-kwargs", "{}", "--dry-run", "0",
            "--packs", str(tmp_path / "packs"), "--mix", "a:1", *extra, "--tokens"]


def test_end_to_end_pack_run_writes_rows_and_finishes_cleanly(tmp_path, monkeypatch, capsys):
    import sys as _sys

    from transformers import AutoTokenizer
    write_packs(tmp_path / "packs", {"a": [job("a", i, kind="chat") for i in range(4)]})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda model: TemplateTokenizer())
    monkeypatch.setattr(generate, "sampling_defaults",
                        lambda model: {"stop_token_ids": [7]})
    with FakePackServer() as url:
        cli = pack_cli(tmp_path, url)
        monkeypatch.setattr(_sys, "argv", [*cli, "999999"])  # the packs can never fill this
        generate.main()  # exhaustion finishes cleanly, exit 0
    rows = [json.loads(r) for r in (tmp_path / "selfgen-00.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    assert all(r["pack_id"].startswith("a:") and r["date"] is not None for r in rows)
    assert "prompts exhausted" in capsys.readouterr().out


def test_end_to_end_resume_skips_written_jobs(tmp_path, monkeypatch):
    import sys as _sys

    from transformers import AutoTokenizer
    write_packs(tmp_path / "packs", {"a": [job("a", i, kind="chat") for i in range(4)]})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda model: TemplateTokenizer())
    monkeypatch.setattr(generate, "sampling_defaults", lambda model: {"stop_token_ids": [7]})
    with FakePackServer() as url:
        cli = pack_cli(tmp_path, url)
        monkeypatch.setattr(_sys, "argv", [*cli, "100"])
        generate.main()
        rows = (tmp_path / "selfgen-00.jsonl").read_text().splitlines()
        (tmp_path / "selfgen-00.jsonl").write_text("\n".join(rows[:2]) + "\n")  # drop two rows
        monkeypatch.setattr(_sys, "argv", [*cli, "100"])
        generate.main()  # the same four rows again: only the two dropped are rewritten
    rows = [json.loads(r) for r in (tmp_path / "selfgen-00.jsonl").read_text().splitlines()]
    # rows arrive in completion order; each job is written exactly once
    assert sorted(r["pack_id"] for r in rows) == [f"a:{i}" for i in range(4)]


def test_dry_run_renders_jobs_without_a_server(tmp_path, monkeypatch, capsys):
    import sys as _sys

    from transformers import AutoTokenizer
    write_packs(tmp_path / "packs", {"a": [job("a", i, kind="chat") for i in range(3)]})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda model: TemplateTokenizer())
    monkeypatch.setattr(generate, "sampling_defaults", lambda model: {"stop_token_ids": [7]})
    monkeypatch.setattr(_sys, "argv",
                        ["generate", "--model", "tiny", "--out-dir", str(tmp_path),
                         "--free-ratio", "0", "--backend", "llama-server",
                         "--template-kwargs", "{}", "--packs", str(tmp_path / "packs"),
                         "--mix", "a:1", "--dry-run", "2", "--tokens", "100"])
    generate.main()
    out = capsys.readouterr().out
    assert "dry run walked 2 jobs; nothing written" in out
    assert not (tmp_path / "selfgen-00.jsonl").read_text().strip()  # opened, but empty


def test_samples_needs_packs_and_pack_mode_needs_llama_server(tmp_path, monkeypatch, capsys):
    import sys as _sys

    from transformers import AutoTokenizer
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda model: TemplateTokenizer())
    monkeypatch.setattr(generate, "sampling_defaults", lambda model: {"stop_token_ids": [7]})
    monkeypatch.setattr(_sys, "argv",
                        ["generate", "--model", "tiny", "--out-dir", str(tmp_path),
                         "--free-ratio", "0", "--batch", "1", "--samples", "2", "--tokens", "5"])
    with pytest.raises(SystemExit, match="--samples needs --packs"):
        generate.main()
    write_packs(tmp_path / "packs", {"a": [job("a", 0)]})
    monkeypatch.setattr(_sys, "argv",
                        ["generate", "--model", "tiny", "--out-dir", str(tmp_path),
                         "--free-ratio", "0", "--packs", str(tmp_path / "packs"),
                         "--mix", "a:1", "--tokens", "5"])
    with pytest.raises(SystemExit):
        generate.main()
    assert "llama-server" in capsys.readouterr().err



def test_auto_mix_reads_the_manifest(tmp_path):
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"sources": [
        {"name": "a", "kept": 30, "error": None}, {"name": "b", "kept": 10, "weight": 5, "error": None},
        {"name": "empty", "kept": 0, "error": None}, {"name": "broken", "kept": 9, "error": "OSError: x"}]}))
    assert generate.auto_pack_mix(str(tmp_path)) == [("a", 30.0), ("b", 5.0)]
    with pytest.raises(SystemExit):
        generate.auto_pack_mix(str(tmp_path / "missing"))


def test_bands_split_every_job_between_profiles():
    short = {"id": "a", "messages": [{"role": "user", "content": "x" * 100}]}
    long_doc = {"id": "b", "doc": "y" * (generate.BAND_CHARS + 1), "messages": []}
    long_tools = {"id": "c", "messages": [{"role": "user", "content": "q"}],
                  "tools": [{"type": "function", "function": {"name": "f", "description": "d" * generate.BAND_CHARS}}]}
    assert generate.job_band(short) == "short"
    assert generate.job_band(long_doc) == "long" and generate.job_band(long_tools) == "long"


def test_fit_slot_lowers_the_planned_length_to_the_servers_slots(capsys):
    args = SimpleNamespace(shard=0, max_model_len=131072)
    generate.fit_slot(args, {"default_generation_settings": {"n_ctx": 32768}})
    assert args.max_model_len == 32768 and "becomes 32768" in capsys.readouterr().out
    generate.fit_slot(args, {"default_generation_settings": {"n_ctx": 524288}})  # never raised
    generate.fit_slot(args, {})
    assert args.max_model_len == 32768


def test_template_messages_parses_tool_arguments_without_touching_the_job():
    msgs = [{"role": "user", "content": "list files"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}},
                {"id": "c2", "type": "function", "function": {"name": "noop", "arguments": ""}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.py"}]
    out = generate.template_messages(msgs)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"cmd": "ls"}
    assert out[1]["tool_calls"][1]["function"]["arguments"] == {}
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == '{"cmd": "ls"}'  # the pack job is unchanged
    msgs[1]["tool_calls"][0]["function"]["arguments"] = "[1, 2]"
    assert generate.template_messages(msgs) is None


def test_agent_jobs_with_json_string_arguments_render(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    msgs = [{"role": "user", "content": "list files"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.py"}]
    ids = ctx.render(msgs, effort="low")
    assert ids and '"cmd": "ls"' in tok.decode(ids)
    msgs[1]["tool_calls"][0]["function"]["arguments"] = "not json"
    assert ctx.render(msgs, effort="low") is None
    assert ctx.notes["jobs with tool arguments that are not JSON objects"] == 1


def test_split_answer_reads_the_teacher_tool_calls():
    # shapes the real teacher wrote in the end-to-end test: a call is addressed to its tool by name
    bare = (' to=bash<|message|><atem:function_calls>\n<atem:invoke name="bash">\n'
            '<atem:parameter name="command">sed -n \'352,362p\' monai/data/utils.py</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>')
    reasoning, content, calls = generate.split_answer(bare)
    assert reasoning is None and content == ""
    assert calls == [{"id": "call_0", "type": "function",
                      "function": {"name": "bash", "arguments": {"command": "sed -n '352,362p' monai/data/utils.py"}}}]
    no_args = (' to=browser_snapshot<|message|><atem:function_calls>\n<atem:invoke name="browser_snapshot">\n'
               '</atem:invoke>\n</atem:function_calls><|eot|>')
    assert generate.split_answer(no_args)[2][0]["function"] == {"name": "browser_snapshot", "arguments": {}}
    full = (' to=self<|message|>Need the missing values.<|eom|><|start|>assistant to=commentary<|message|>'
            'Checking the data quality.<|eom|><|start|>assistant to=python<|message|><atem:function_calls>\n'
            '<atem:invoke name="python">\n<atem:parameter name="code">print(df.isnull().sum())</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>')
    reasoning, content, calls = generate.split_answer(full)
    assert reasoning == "Need the missing values." and content == "Checking the data quality."
    assert calls[0]["function"]["name"] == "python"
    msg = generate.history_answer(full)
    assert msg["tool_calls"] == calls and msg["reasoning_content"] == "Need the missing values."
    # an empty message to a tool, with no call in it, is still structure the template cannot produce
    assert generate.split_answer(" to=bash<|message|><|eot|>") is None


def test_image_rows_keep_the_exact_answer_tokens(tmp_path):
    path = tmp_path / "shard"
    with path.open("w") as out:
        writer = generate.ShardWriter(out, "shard", 0, 10_000, 0, None, every=30)
        row = generate.Row(None, {"kind": "image", "job": "image", "_hidden": 1}, [5, 6, 7], "stop")
        row.prompt, row.answer = "<|start|>user<|message|><__media__>What is it?", "to=user<|message|>A cat."
        generate.write_row(writer, row)
    stored = json.loads(path.read_text().splitlines()[0])
    assert stored["answer_ids"] == [5, 6, 7] and stored["new_tokens"] == 3
    assert stored["answer"] == "to=user<|message|>A cat." and "_hidden" not in stored
    assert "input_ids" not in stored  # trainers still skip it as an image row


def test_persona_flow_names_the_topic_and_the_language(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    # the packs' shape: build_packs keeps the topic in meta
    j = job("a", "p2", kind="persona", job_type="persona", persona="a gardener in Osaka",
            lang="ja", messages=[], meta={"topic": "growing tomatoes on a balcony"})
    asks = []
    def complete(ask, sampling):
        asks.append(bytes(ask.ids).decode())
        return list(b"to=user<|message|>A request.<|eot|>") + [7], "stop"
    generate.drive_job(j, 1, ctx, complete)
    assert "Topic: growing tomatoes on a balcony" in asks[0] and "None" not in asks[0]
    assert "Write the request in Japanese." in asks[0]


def test_chain_flow_keeps_the_answered_turns_when_a_later_turn_does_not_fit(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path, max_model_len=4096)
    j = job("a", "c3", kind="chat", job_type="chain", turns=["Two?", "x" * 20000],
            messages=[{"role": "user", "content": "One?"}])
    asks = []
    def complete(ask, sampling):
        asks.append(bytes(ask.ids).decode())
        return list(f"to=user<|message|>Answer {len(asks)}<|eot|>".encode()) + [7], "stop"
    row = generate.drive_job(j, 1, ctx, complete)
    assert len(asks) == 2  # the third turn never fits
    assert row is not None and bytes(row.ids).decode() == asks[1]
    assert "Two?" in asks[1] and "Answer 1" in asks[1]
    assert ctx.notes["chains cut at the context"] == 1


def test_chain_flow_ends_at_a_cut_answer_and_keeps_it(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path)
    j = job("a", "c4", kind="chat", job_type="chain", turns=["Two?", "Three?"],
            messages=[{"role": "user", "content": "One?"}])
    asks = []
    def complete(ask, sampling):
        asks.append(bytes(ask.ids).decode())
        if len(asks) == 2:
            return list(b"to=self<|message|>a long thought that ran out"), "length"
        return list(b"to=user<|message|>Fine.<|eot|>") + [7], "stop"
    row = generate.drive_job(j, 1, ctx, complete)
    assert len(asks) == 2 and row.finish == "length"
    assert bytes(row.ids).decode() == asks[1]


def test_doctask_flow_skips_malformed_tasks_and_places_the_document(tmp_path):
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, tmp_path, max_model_len=100_000)
    doc = "The bridge opened in 1901. Tolls ended in 1923."
    # an entry that is not an object, and an empty first task, must neither stop the job
    # nor keep the document out of the first task that is asked
    tasks = json.dumps([5, ["x"], {"request": ""}, {"request": "When did tolls end?"},
                        "Summarise it.", {"request": "List the dates."}])
    for n in range(8):  # several job ids, so every document layout is drawn
        j = job("a", f"d{n}", kind="science", job_type="doctask", doc=doc, lang="de")
        asks = []
        def complete(ask, sampling, asks=asks):
            asks.append(bytes(ask.ids).decode())
            if len(asks) == 1:
                return list(tasks.encode()) + [7], "stop"
            return list(f"to=user<|message|>Answer {len(asks)}.<|eot|>".encode()) + [7], "stop"
        row = generate.drive_job(j, 1, ctx, complete)
        assert row is not None and len(asks) == 4
        assert "Write at least one task in German." in asks[0]
        assert "When did tolls end?" in asks[1] and doc in asks[1]


def test_a_failing_flow_ends_only_its_job_when_notes_are_kept():
    import collections
    def flow():
        yield generate.Ask(ids=[1], seed=1)
        raise ValueError("bad teacher answer")
    notes = collections.Counter()
    live = generate.LiveJob(flow(), notes)
    assert live.deliver([1], "x", "stop") is None and live.row is None
    assert notes["jobs failed (ValueError)"] == 1
    with pytest.raises(ValueError):
        generate.LiveJob(flow()).deliver([1], "x", "stop")


def test_pack_mode_finishes_the_answers_in_progress_at_the_time_limit(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    packs = tmp_path / "packs"
    write_packs(packs, {"a": [job("a", k) for k in range(3)]})
    tok = TemplateTokenizer()
    started, release, flag = [], threading.Event(), {"out": False}

    def complete(url, ids, max_tokens, sampling, stop_ids, seed, timeout=0):
        started.append(seed)
        release.wait(10)
        return list(b"to=user<|message|>Done.<|eot|>") + [7], "stop", 0

    def out_of_time():
        if len(started) >= 2 and not flag["out"]:
            flag["out"] = True
            threading.Timer(0.3, release.set).start()  # the two running answers end after the limit
        return flag["out"]

    monkeypatch.setattr(generate, "wait_for_server", lambda *a: {"total_slots": 2})
    monkeypatch.setattr(generate, "server_complete", complete)
    args = SimpleNamespace(dry_run=0, packs=str(packs), mix="a:1", seed=0, shard=0, num_shards=1,
                           server_url="test", server_wait=1, concurrency=2, progress_every=0.05,
                           request_timeout=5, efforts_by_kind="{}", max_new_by_effort="{}",
                           backend="llama-server", template_kwargs="{}", max_model_len=4096,
                           max_new=64, strength_key="reasoning_effort", band="all", samples=1)
    path = tmp_path / "shard"
    with path.open("w") as out:
        writer = generate.ShardWriter(out, str(path), 0, 10 ** 6, 0, None, every=30)
        assert generate.run_pack_mode(args, tok, writer, {"temperature": 1.0}, [7], out_of_time) is False
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2  # both answers in progress were kept; the queued job never started
    assert len(started) == 2 and len(set(started)) == 2  # each job samples with its own seed


def test_every_built_job_runs_through_its_flow(tmp_path):
    """The packs the builder writes, run through the generator's flows: the contract
    between the two (field names, where the first chain turn and the persona topic
    live, jobs without text) is checked on real build output, not hand-made jobs."""
    import collections

    from scripts import build_packs as bp
    fixtures = Path(__file__).parent / "fixtures" / "packs"
    out = tmp_path / "packs"
    bp.build("configs/packs.yaml", str(out), scale=1.0, seed=1234, workers=1,
             fixture_dir=str(fixtures), eval_dir=str(fixtures / "eval"))
    tok = TemplateTokenizer()
    ctx = make_ctx(tok, out, max_model_len=10 ** 7)
    ctx.vision = False
    tasks = json.dumps([{"request": f"Task {n}?", "type": "summary"} for n in range(3)])
    rows, by_type = 0, collections.Counter()
    for path in sorted(out.glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            jobs = [json.loads(line) for line in f]
        for j in jobs:
            asks = []
            def complete(ask, sampling, asks=asks, j=j):
                asks.append(bytes(ask.ids).decode() if ask.ids is not None else ask.text)
                if "Return only a JSON list" in asks[-1]:
                    return list(tasks.encode()) + [7], "stop"
                if j["job"] == "self" and len(asks) == 1:
                    return list(f"to=user<|message|>How do I fix bug {j['id']}?<|eot|>".encode()) + [7], "stop"
                return list(b"to=user<|message|>A full answer to the request.<|eot|>") + [7], "stop"
            row = generate.drive_job(j, 1, ctx, complete)
            if j["job"] == "image":
                continue  # needs a vision server
            assert row is not None, (j["id"], dict(ctx.notes))
            rows += 1
            by_type[j["job"]] += 1
            prompts = "\n".join(asks)
            assert "Topic: None" not in prompts and "{domain}" not in prompts
            if j["job"] == "persona":
                assert f"Topic: {j['meta']['topic']}" in asks[0]
            if j["job"] == "chain":
                first = next(m["content"] for m in j["messages"] if m["role"] == "user")
                assert first in asks[0] and len(asks) == 1 + len(j["turns"])
    assert not [k for k in ctx.notes if k.startswith("jobs failed")]
    assert {"single", "chain", "agentcut", "self", "persona", "doctask"} <= set(by_type)
    assert by_type["self"] > 1


def test_pack_mode_gives_up_on_answers_that_outlast_the_drain_limit(tmp_path, monkeypatch):
    import threading
    import time
    packs = tmp_path / "packs"
    write_packs(packs, {"a": [job("a", k) for k in range(3)]})
    hang, started = threading.Event(), []

    def complete(url, ids, max_tokens, sampling, stop_ids, seed, timeout=0):
        started.append(seed)
        hang.wait(10)  # a long answer still being written
        return list(b"to=user<|message|>Done.<|eot|>") + [7], "stop", 0

    monkeypatch.setattr(generate, "wait_for_server", lambda *a: {"total_slots": 2})
    monkeypatch.setattr(generate, "server_complete", complete)
    monkeypatch.setattr(generate, "DRAIN_SECONDS", 0.3)
    args = SimpleNamespace(dry_run=0, packs=str(packs), mix="a:1", seed=0, shard=0, num_shards=1,
                           server_url="test", server_wait=1, concurrency=2, progress_every=0.05,
                           request_timeout=5, efforts_by_kind="{}", max_new_by_effort="{}",
                           backend="llama-server", template_kwargs="{}", max_model_len=4096,
                           max_new=64, strength_key="reasoning_effort", band="all", samples=1)
    path = tmp_path / "shard"
    t0 = time.monotonic()
    with path.open("w") as out:
        writer = generate.ShardWriter(out, str(path), 0, 10 ** 6, 0, None, every=30)
        assert generate.run_pack_mode(args, TemplateTokenizer(), writer, {"temperature": 1.0}, [7],
                                      lambda: len(started) >= 2) is False
    hang.set()
    assert time.monotonic() - t0 < 5
    assert writer.notes["answers dropped after the drain limit"] >= 1


@pytest.mark.parametrize("error,note", [(lambda: generate.ServerRejected(400, "failed to load image"), "400"),
                                        (lambda: generate.RequestTimedOut(5), "timeout")])
def test_a_request_the_server_refuses_ends_only_its_job(tmp_path, monkeypatch, error, note):
    packs = tmp_path / "packs"
    write_packs(packs, {"a": [job("a", k) for k in range(6)]})
    calls = []

    def complete(url, ids, max_tokens, sampling, stop_ids, seed, timeout=0):
        calls.append(seed)
        if len(calls) == 2:  # say, an image llama-server cannot read, or an answer that took too long
            raise error()
        return list(b"to=user<|message|>Done.<|eot|>") + [7], "stop", 0

    monkeypatch.setattr(generate, "wait_for_server", lambda *a: {"total_slots": 1})
    monkeypatch.setattr(generate, "server_complete", complete)
    args = SimpleNamespace(dry_run=0, packs=str(packs), mix="a:1", seed=0, shard=0, num_shards=1,
                           server_url="test", server_wait=1, concurrency=1, progress_every=0.05,
                           request_timeout=5, efforts_by_kind="{}", max_new_by_effort="{}",
                           backend="llama-server", template_kwargs="{}", max_model_len=4096,
                           max_new=64, strength_key="reasoning_effort", band="all", samples=1)
    path = tmp_path / "shard"
    with path.open("w") as out:
        writer = generate.ShardWriter(out, str(path), 0, 10 ** 6, 0, None, every=30)
        generate.run_pack_mode(args, TemplateTokenizer(), writer, {"temperature": 1.0}, [7], lambda: False)
    assert len(path.read_text().splitlines()) == 5
    assert writer.notes[f"jobs failed (llama-server {note})"] == 1


def test_a_server_that_refuses_everything_stops_the_run(tmp_path, monkeypatch):
    packs = tmp_path / "packs"
    write_packs(packs, {"a": [job("a", k) for k in range(80)]})

    def complete(*a, **k):
        raise generate.ServerRejected(400, "bad request")

    monkeypatch.setattr(generate, "wait_for_server", lambda *a: {"total_slots": 4})
    monkeypatch.setattr(generate, "server_complete", complete)
    args = SimpleNamespace(dry_run=0, packs=str(packs), mix="a:1", seed=0, shard=0, num_shards=1,
                           server_url="test", server_wait=1, concurrency=4, progress_every=0.05,
                           request_timeout=5, efforts_by_kind="{}", max_new_by_effort="{}",
                           backend="llama-server", template_kwargs="{}", max_model_len=4096,
                           max_new=64, strength_key="reasoning_effort", band="all", samples=1)
    path = tmp_path / "shard"
    with path.open("w") as out, pytest.raises(RuntimeError, match="in a row"):
        writer = generate.ShardWriter(out, str(path), 0, 10 ** 6, 0, None, every=30)
        generate.run_pack_mode(args, TemplateTokenizer(), writer, {"temperature": 1.0}, [7], lambda: False)


def test_client_errors_are_not_retried_and_say_so(monkeypatch):
    import io
    import urllib.error
    def refuse(url, body, timeout):
        raise urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(b"image too large"))
    monkeypatch.setattr(generate, "_request", refuse)
    with pytest.raises(generate.ServerRejected, match="400: image too large"):
        generate._post_retrying("http://x/completion", {}, 1, 5)


def test_an_answer_that_times_out_is_not_asked_again_but_a_dropped_connection_is(monkeypatch):
    # The same request with the same seed would take as long again; a resumed shard would meet it
    # again too, so it ends its own job (see run_pack_mode) instead of the shard.
    import urllib.error
    calls = []

    def slow(url, body, timeout):
        calls.append(timeout)
        raise urllib.error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr(generate, "_request", slow)
    monkeypatch.setattr(generate.time, "sleep", lambda s: None)
    with pytest.raises(generate.ServerRejected, match="no answer within 7 s"):
        generate._post_retrying("http://x/completion", {}, 7, 5)
    with pytest.raises(generate.RequestTimedOut):
        monkeypatch.setattr(generate, "_request", lambda *a: (_ for _ in ()).throw(TimeoutError("read")))
        generate._post_retrying("http://x/completion", {}, 7, 5)
    assert calls == [7]
    calls.clear()

    def drops_twice(url, body, timeout):
        calls.append(timeout)
        if len(calls) < 3:
            raise urllib.error.URLError(ConnectionRefusedError("refused"))
        return {"tokens": [1]}

    monkeypatch.setattr(generate, "_request", drops_twice)
    assert generate._post_retrying("http://x/completion", {}, 7, 5) == {"tokens": [1]}
    assert len(calls) == 3


def cut_jobs(runs=12, cuts=2):
    """agentcut jobs as build_packs writes them: run r's cuts are "a:r:cut0", "a:r:cut1", ..."""
    out = []
    for r in range(runs):
        for c in range(cuts):
            out.append(job("a", f"{r}:cut{c}", kind="code", job_type="agentcut",
                           messages=[{"role": "user", "content": f"run {r} history"},
                                     *[{"role": "assistant", "content": f"step {k}"} for k in range(c)]]))
    return out


def test_a_skipped_cut_passes_the_turn_to_the_next_cut_of_its_run(tmp_path, monkeypatch):
    packs = tmp_path / "packs"
    jobs = []
    for r in range(5):  # cut1 is too long for the server, cut0 and cut2 are fine
        for c, extra in enumerate(("", "x" * 6000, "")):
            jobs.append(job("a", f"{r}:cut{c}", kind="code", job_type="agentcut",
                            messages=[{"role": "user", "content": f"run {r} history{extra}"},
                                      *[{"role": "assistant", "content": f"step {k}"} for k in range(c)]]))
    write_packs(packs, {"a": jobs})
    asked = []

    def complete(url, ids, max_tokens, sampling, stop_ids, seed, timeout=0):
        asked.append(bytes(ids).decode())
        return list(b"to=user<|message|>Done.<|eot|>") + [7], "stop", 0

    monkeypatch.setattr(generate, "wait_for_server", lambda *a: {"total_slots": 4})
    monkeypatch.setattr(generate, "server_complete", complete)
    args = SimpleNamespace(dry_run=0, packs=str(packs), mix="a:1", seed=0, shard=0, num_shards=1,
                           server_url="test", server_wait=1, concurrency=4, progress_every=0.05,
                           request_timeout=5, efforts_by_kind="{}", max_new_by_effort="{}",
                           backend="llama-server", template_kwargs="{}", max_model_len=4096,
                           max_new=64, strength_key="reasoning_effort", band="all", samples=1)
    path = tmp_path / "shard"
    with path.open("w") as out:
        writer = generate.ShardWriter(out, str(path), 0, 10 ** 6, 0, None, every=30)
        assert generate.run_pack_mode(args, TemplateTokenizer(), writer, {"temperature": 1.0}, [7],
                                      lambda: False) is None
    assert len(path.read_text().splitlines()) == 10  # cut0 and cut2 of every run
    assert sum("step 1" in a for a in asked) == 5 and not any("x" * 6000 in a for a in asked)


def test_cuts_of_one_agent_run_share_shard_order_date_and_effort(tmp_path):
    assert generate.run_key("hermes:77:cut1") == "hermes:77" == generate.run_key("hermes:77:cut")
    assert generate.run_key("a:cutlery") == "a:cutlery" and generate.run_key("a:5") == "a:5"
    jobs = cut_jobs()
    for n in (2, 3, 5):
        for r in range(12):
            shards = {s for s in range(n) for c in range(2) if generate.mine(f"a:{r}:cut{c}", s, n)}
            assert len(shards) == 1  # both cuts on one shard
    write_packs(tmp_path, {"a": jobs})
    args = SimpleNamespace(packs=str(tmp_path), mix="a:1", shard=0, num_shards=1, seed=3, samples=1)
    ids = [j["id"] for j, _no, _n in generate.pack_jobs(args, random.Random("s"), set())]
    assert sorted(ids) == sorted(j["id"] for j in jobs)
    for k in range(0, len(ids), 2):  # each run's cuts back to back, in cut order
        assert ids[k].endswith(":cut0") and ids[k + 1] == ids[k][:-1] + "1"
    assert ids != [j["id"] for j in jobs]  # the runs themselves are shuffled
    ctx = make_ctx(TemplateTokenizer(), tmp_path, efforts=json.dumps({"code": "1/1/1/1"}))
    for r in range(12):
        a, b = (next(j for j in jobs if j["id"] == f"a:{r}:cut{c}") for c in (0, 1))
        assert ctx.effort(a) == ctx.effort(b)
    seen = []
    def flow(job, ctx_, date, effort, sample_no):
        seen.append((job["id"], date))
    real = generate.JOB_FLOWS["agentcut"]
    generate.JOB_FLOWS["agentcut"] = flow
    try:
        for j in jobs[:4]:
            list(generate.flow_of(j, 1, ctx))
    finally:
        generate.JOB_FLOWS["agentcut"] = real
    assert seen[0][1] == seen[1][1] and seen[2][1] == seen[3][1]


def test_pack_mode_sends_a_cut_only_after_the_one_before_it_is_answered(tmp_path, monkeypatch):
    import threading
    import time
    packs = tmp_path / "packs"
    write_packs(packs, {"a": cut_jobs(runs=6)})
    tok = TemplateTokenizer()
    lock, running, order, overlap = threading.Lock(), set(), [], []

    def complete(url, ids, max_tokens, sampling, stop_ids, seed, timeout=0):
        text = bytes(ids).decode()
        run = next(f"run {r} " for r in range(6) if f"run {r} " in text)
        with lock:
            if run in running:
                overlap.append(run)
            running.add(run)
            order.append((run, text.count("step ")))
        time.sleep(0.02)
        with lock:
            running.discard(run)
        return list(b"to=user<|message|>Done.<|eot|>") + [7], "stop", 0

    monkeypatch.setattr(generate, "wait_for_server", lambda *a: {"total_slots": 4})
    monkeypatch.setattr(generate, "server_complete", complete)
    args = SimpleNamespace(dry_run=0, packs=str(packs), mix="a:1", seed=0, shard=0, num_shards=1,
                           server_url="test", server_wait=1, concurrency=4, progress_every=0.05,
                           request_timeout=5, efforts_by_kind="{}", max_new_by_effort="{}",
                           backend="llama-server", template_kwargs="{}", max_model_len=4096,
                           max_new=64, strength_key="reasoning_effort", band="all", samples=1)
    path = tmp_path / "shard"
    with path.open("w") as out:
        writer = generate.ShardWriter(out, str(path), 0, 10 ** 6, 0, None, every=30)
        assert generate.run_pack_mode(args, tok, writer, {"temperature": 1.0}, [7], lambda: False) is None
    assert len(path.read_text().splitlines()) == 12  # every cut answered, none lost while waiting
    assert not overlap  # never two cuts of one run at once
    for r in range(6):  # and each run's first cut before its second
        steps = [n for run, n in order if run == f"run {r} "]
        assert steps == [0, 1]
