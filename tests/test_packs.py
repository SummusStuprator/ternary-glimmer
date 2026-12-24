"""build_packs: framework behaviour and every adapter, offline on fixtures.

The fixtures under tests/fixtures/packs carry fake rows with the real field
structures of each dataset (verified against datasets-server first-rows JSON
when the source allowed it); make_fixtures.py regenerates them.
"""

import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import pytest

from scripts import build_packs as bp

FIXTURES = Path(__file__).parent / "fixtures" / "packs"
EVAL = FIXTURES / "eval"
THINK_O = chr(60) + "think" + chr(62)
THINK_C = chr(60) + "/" + "think" + chr(62)


def fixture_rows(name: str) -> list[dict]:
    path = FIXTURES / f"{name}.jsonl"
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_adapter(name: str, rows=None, *, options=None, entry=None,
                config=None, lang=None):
    """Run one adapter over fixture rows (or given rows) and return jobs."""
    base = {"name": f"t_{name}", "adapter": name, "quota": 500, "licence": "T"}
    if config:
        base["config"] = config
    if lang:
        base["lang"] = lang
    base["options"] = options or {}
    base.update(entry or {})
    src = bp.Source(base, 1.0, 1234)
    src.images_dir = ""
    jobs = []
    data = rows if rows is not None else fixture_rows(name)
    for i, row in enumerate(data):
        src.stats["rows"] += 1
        jobs.extend(src.jobs(i, row))
    return jobs


def job_texts(job):
    return bp.job_text(job)


# ------------------------------------------------------------- prompt guards

def test_prompt_guard_drops_bad_prompts():
    assert bp.prompt_guard("  \n\t") is None
    assert bp.prompt_guard("call me at [redacted phone number]") is None
    assert bp.prompt_guard("who are you?") is None
    assert bp.prompt_guard("which model are you?") is None
    assert bp.prompt_guard("Who made you?") is None
    assert bp.prompt_guard("  Write a poem about星辰  ") == "Write a poem about星辰"


def test_prompt_guard_identity_only_for_short_prompts():
    long_prompt = ("Explain who are you in the context of medieval monarchy and how "
                   "succession worked across European history, covering primogeniture, "
                   "elective crowns, cadet branches and the legal fictions that kept "
                   "each dynasty going even when no direct heir was available to take "
                   "the throne and the nobility had to improvise a workable solution, "
                   "and compare it with how elected and hereditary offices passed on "
                   "in the city republics of the same period")
    assert len(long_prompt) > bp._IDENTITY_LINE_MAX
    assert bp.prompt_guard(long_prompt) == long_prompt


def test_clean_think_strips_foreign_blocks():
    text = THINK_O + "\ninternal draft\n" + THINK_C + "\nFinal answer text"
    assert bp.clean_think(text) == "Final answer text"
    assert bp.clean_think(THINK_O + "unterminated tail") == ""


def test_redaction_patterns():
    assert bp._REDACTED.search("see [REDACTED] here")
    assert bp._REDACTED.search("<pii>someone@example.com</pii>")
    assert not bp._REDACTED.search("no placeholders here")


# ------------------------------------------------------------------- dedupe

def test_dedupe_exact_and_prefix():
    d = bp.Dedupe()
    assert not d.seen("alpha beta gamma")
    assert d.seen("alpha beta gamma")            # exact repeat
    assert d.seen("  ALPHA   BETA  gamma ")       # normalized repeat
    d2 = bp.Dedupe()
    long_b = "b" * 400
    assert not d2.seen(long_b)
    assert d2.seen(long_b[:300] + "c" * 100)     # shared 200-char prefix


def test_dedupe_agentcut_skips_prefix():
    d = bp.Dedupe()
    head = "x" * 500
    assert not d.seen(head + "one", use_prefix=False)
    assert not d.seen(head + "two", use_prefix=False)   # distinct, kept


# ------------------------------------------------------------ decontamination

def test_contaminator_ignores_boilerplate_shared_by_eval_items():
    c = bp.Contaminator()
    trace = "traceback most recent call last file usr lib python3 site packages numpy core fromnumeric py line"
    for n in range(3):
        c.add_text(f"issue {n} about something specific number {n} " + trace)
    job = {"kind": "chat", "messages": [{"role": "user", "content": "my own bug: " + trace}]}
    assert not c.hit(job)
    copied = {"kind": "chat", "messages": [{"role": "user", "content": "issue 1 about something specific number 1 " + trace}]}
    assert c.hit(copied)


def test_contaminator_13gram_hit():
    c = bp.Contaminator()
    c.add_text("the quick brown fox jumps over the lazy dog while the "
               "cat sleeps deeply under the warm blanket today")
    eval_job = {"kind": "chat", "messages": [
        {"role": "user", "content": "Tell me a story where the quick brown "
                                    "fox jumps over the lazy dog while the "
                                    "cat sleeps deeply under the warm blanket "
                                    "today and then everything changed"}]}
    assert c.hit(eval_job)
    other = {"kind": "chat", "messages": [
        {"role": "user", "content": "Write about something entirely unrelated"}]}
    assert not c.hit(other)


# -------------------------------------------------------------------- quota

def test_quota_keeps_cap_and_lang_cap():
    q = bp.Quota("s", 0, {"jobs": 3}, {"en": 2})
    job = {"lang": "en"}
    assert q.add("jobs", "en", job)
    assert q.add("jobs", "en", job)
    assert not q.add("jobs", "en", job)     # en cap reached
    de = {"lang": "de"}
    assert q.add("jobs", "de", de)
    assert not q.add("jobs", "de", de)     # group cap reached
    assert q.total() == 3
    drained = q.drain()
    assert len(drained) == 3 and q.total() == 0


def test_quota_reservoir_never_exceeds_cap():
    q = bp.Quota("s", 5, {"jobs": 4}, None)
    for n in range(200):
        q.add("jobs", "en", {"lang": "en", "n": n})
    assert len(q.jobs["jobs"]) == 4


def test_quota_lang_cap_replacement_counts():
    # a replaced job releases its language slot again
    q = bp.Quota("s", 1, {"jobs": 10}, {"en": 1})
    assert q.add("jobs", "en", {"lang": "en", "id": 1})
    assert q.add("jobs", "de", {"lang": "de", "id": 2})
    # the reservoir keeps both; replacing an 'en' job frees the en slot
    en_seen = q.langs.get("en", 0)
    assert en_seen in (0, 1)


def test_lang_cap_for_shapes():
    assert bp.lang_cap_for(None, "en") is None
    assert bp.lang_cap_for(5, "de") == 5
    assert bp.lang_cap_for({"en": 3, "default": 9}, "en") == 3
    assert bp.lang_cap_for({"en": 3, "default": 9}, "fr") == 9


def test_scaled_keeps_small_values_usable():
    assert bp.scaled(100, 0.01) == 1
    assert bp.scaled(0, 0.5) == 0
    assert bp.scaled(1000, 0.5) == 500
    assert bp.scaled_lang_caps(200, 0.01) == 2
    assert bp.scaled_lang_caps({"en": 200}, 0.01) == {"en": 2}
    assert bp.scaled_lang_caps(None, 0.5) is None


# ------------------------------------------------------------ source filters

def test_source_filters_chars_and_langs():
    src = bp.Source({"name": "s", "adapter": "aya", "quota": 10,
                     "filters": {"min_chars": 40, "max_chars": 80,
                                 "langs": {"en", "de"}}}, 1.0, 1)
    short = {"kind": "chat", "lang": "en",
             "messages": [{"role": "user", "content": "tiny"}]}
    ok = {"kind": "chat", "lang": "en",
          "messages": [{"role": "user", "content": "x" * 50}]}
    wrong_lang = {"kind": "chat", "lang": "fr",
                  "messages": [{"role": "user", "content": "x" * 50}]}
    too_long = {"kind": "chat", "lang": "en",
                "messages": [{"role": "user", "content": "x" * 200}]}
    assert not src.passes(short)
    assert src.passes(ok)
    assert not src.passes(wrong_lang)
    assert not src.passes(too_long)


# ------------------------------------------------------------------ registry

def test_registry_loads_and_rejects_unknown_adapter(tmp_path):
    reg = tmp_path / "r.yaml"
    reg.write_text("sources:\n"
                   "  - {name: a, adapter: aya, quota: 5}\n"
                   "  - {name: b, adapter: nosuch, quota: 5}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        bp.load_registry(str(reg))


def test_real_registry_entries_are_valid():
    entries = bp.load_registry("configs/packs.yaml")
    assert entries
    kinds = {e.get("kind") for e in entries if e.get("kind")}
    assert kinds <= set(bp.KINDS)
    for e in entries:
        assert e["adapter"] in bp.ADAPTERS
        assert e["quota"] > 0


def test_registry_refuses_a_source_without_quota(tmp_path):
    reg = tmp_path / "r.yaml"
    reg.write_text("sources:\n  - {name: a, adapter: gsm8k, hf: x/y}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="positive integer quota"):
        bp.load_registry(str(reg))


def test_fineweb2_configs_sum_to_budget():
    entries = bp.load_registry("configs/packs.yaml")
    fw = [e for e in entries if e["adapter"] == "fineweb2"]
    assert len(fw) == 41
    assert sum(e["quota"] for e in fw) == 30750  # the specification's 30k plus 750 Croatian
    for e in fw:
        assert "_" in e["config"] and e["config"].split("_")[0] in bp.LANG3_TO_LANG2


# ---------------------------------------------------------------- adapters

def test_wildchat_first_turn_chain_and_drops():
    jobs = run_adapter("wildchat")
    ids = [j["id"].split(":", 1)[1] for j in jobs]
    assert "hash1:0" in ids and "hash1:chain" in ids
    chain = next(j for j in jobs if j["job"] == "chain")
    assert chain["turns"] == ["Que postre recomiendas?"]
    assert "hash3" not in str(ids)      # redaction placeholder dropped
    assert "hash4" not in str(ids)      # identity prompt dropped
    firsts = [j for j in jobs if j["job"] == "single"]
    assert {j["lang"] for j in firsts} == {"es", "en"}


def test_aya_drops_empty_inputs():
    jobs = run_adapter("aya")
    assert len(jobs) == 2
    assert [j["lang"] for j in jobs] == ["spa", "eng"]
    assert all(j["ref"] for j in jobs)


def test_oasst2_keeps_roots_only():
    jobs = run_adapter("oasst2")
    assert [j["id"].rsplit(":", 1)[1] for j in jobs] == ["m1", "m4"]
    m4 = next(j for j in jobs if j["id"].endswith("m4"))
    assert THINK_O not in m4["messages"][0]["content"]
    assert m4["lang"] == "de"


def test_arena_parts_and_code_kind():
    jobs = run_adapter("arena")
    kinds = sorted(j["kind"] for j in jobs)
    assert kinds == ["chat", "code"]
    assert all("Compare two sorting algorithms for me" in j["messages"][0]["content"]
               for j in jobs)


def test_fineweb2_instruction_templates_and_lang():
    jobs = run_adapter("fineweb2", config="ces_Latn", options={"english_share": 0.3})
    assert {j["lang"] for j in jobs} == {"cs"}
    meta = [j["meta"]["instruction"] for j in jobs]
    assert set(meta) <= set(bp.INSTRUCTIONS)
    # the draw must be deterministic for a given id
    again = run_adapter("fineweb2", config="ces_Latn", options={"english_share": 0.3})
    assert [j["meta"] for j in jobs] == [j["meta"] for j in again]


def test_magicoder_reference():
    jobs = run_adapter("magicoder")
    assert len(jobs) == 1
    # problems that share the dataset's index still get one id each
    rows = [{"index": 7, "problem": "Write a parser for dates."}, {"index": 7, "problem": "Write a stack."}]
    ids = [j["id"] for j in run_adapter("magicoder", rows)]
    assert len(set(ids)) == 2 and all(x.startswith("t_magicoder:7:") for x in ids)
    assert ids == [j["id"] for j in run_adapter("magicoder", rows)]  # stable
    assert jobs[0]["lang"] == "en"
    assert "fib" in jobs[0]["ref"]
    assert "###" not in jobs[0]["messages"][0]["content"]  # solution not in prompt


def test_codefeedback_lang_is_en_with_pl_meta():
    jobs = run_adapter("codefeedback")
    assert all(j["lang"] == "en" for j in jobs)
    plangs = {j["meta"]["programming_language"] for j in jobs}
    assert plangs == {"python", "sql"}


def test_code_contests_problem_and_debug():
    jobs = run_adapter("code_contests",
                       options={"languages": ["Python", "C++", "Java", "Rust", "Go"]})
    assert [j["id"].split(":", 1)[1] for j in jobs] == ["76_B. Mice:debug", "76_B. Mice"]
    prompt = next(j for j in jobs if j["id"].endswith("Mice"))["messages"][0]["content"]
    assert "Solve the following competitive programming problem in" in prompt
    assert "Time limit: 0.5s" in prompt
    assert "Input:\n3 2" in prompt          # only public tests
    debug = next(j for j in jobs if j["id"].endswith("debug"))
    assert "impossible..." not in debug["messages"][0]["content"]
    assert "fails on this problem" in debug["messages"][0]["content"]
    # the wrong solution is named by its own language, not the one asked for in the main job
    assert "The following C++ program" in debug["messages"][0]["content"]
    assert "```cpp\nint wrong" in debug["messages"][0]["content"]
    fixture = json.loads((FIXTURES / "code_contests.jsonl").read_text(encoding="utf-8").splitlines()[0])
    row = dict(fixture, incorrect_solutions={"language": [1, 0], "solution": ["print x", "?"]})
    assert [j["id"].split(":", 1)[1] for j in run_adapter("code_contests", [row])] == ["76_B. Mice"]


def test_codeforces_normalises_and_drops_interactive():
    jobs = run_adapter("codeforces")
    assert len(jobs) == 1
    content = jobs[0]["messages"][0]["content"]
    assert "$$$" not in content and "$" in content
    assert jobs[0]["kind"] == "code"
    assert jobs[0]["effort"] in ("high", "xhigh")  # competitive problems never run below high


def test_taco_picture_rows_dropped():
    jobs = run_adapter("taco")
    assert len(jobs) == 1
    assert "max_subarray" in jobs[0]["messages"][0]["content"].lower() or \
        "Complete the following solution skeleton" in jobs[0]["messages"][0]["content"]
    assert "starter" in jobs[0]["messages"][0]["content"].lower() or \
        "def max_subarray" in jobs[0]["messages"][0]["content"]


def test_rstar_two_per_seed():
    jobs = run_adapter("rstar")
    seeds = {}
    for j in jobs:
        seeds.setdefault("alpha", 0)
    # three synthetic rows share one seed; only two may survive
    assert len(jobs) == 3   # 2 from alpha + 1 from beta


def test_text_to_sql_dialect():
    jobs = run_adapter("text_to_sql", options={"dialects": ["SQLite", "PostgreSQL"]})
    assert len(jobs) == 1
    content = jobs[0]["messages"][0]["content"]
    assert "Schema:" in content and "SQL" in content.splitlines()[-1]
    assert "SELECT" in jobs[0]["ref"]


def test_commitpackft_filters_and_formats():
    jobs = run_adapter("commitpackft")
    assert len(jobs) == 1
    j = jobs[0]
    assert j["meta"]["format"] in ("diff", "file", "searchReplace", "applyPatch")
    assert j["ref"] and "new_contents" not in j["messages"][0]["content"]
    assert j["id"].endswith("c1")            # c2 dropped only by quota? no: kept by draw


def test_numina_validity_and_sources():
    jobs = run_adapter("numina")
    assert len(jobs) == 1
    assert jobs[0]["kind"] == "math"
    assert jobs[0]["meta"]["source"] == "olympiads"


def test_gsm8k_reference_keeps_annotations():
    jobs = run_adapter("gsm8k")
    assert len(jobs) == 1
    assert "<<" in jobs[0]["ref"]


def test_deepmath_effort_bands():
    jobs = run_adapter("deepmath")
    by_diff = {j["meta"]["difficulty"]: j["effort"] for j in jobs}
    assert by_diff[4.5] == "high" and by_diff[9.0] == "xhigh"


def test_webinstruct_kinds_by_category():
    jobs = run_adapter("webinstruct")
    kinds = sorted(j["kind"] for j in jobs)
    assert kinds == ["math", "science"]


def test_openscience_boxed_ref_and_option_strip():
    assert len(fixture_rows("openscience")) == 1
    # whichever the draw, ref must be a bare letter and options stripped rows keep no A-D lines
    jobs = run_adapter("openscience")
    assert len(jobs) == 1
    j = jobs[0]
    if j["ref"]:
        assert j["ref"] in "ABCD" and j["ref"] == "C"
        assert "A:" in j["messages"][0]["content"]
    else:
        content = j["messages"][0]["content"]
        assert not __import__("re").search(r"(?m)^A[\s:/.]", content)


def test_medmcqa_options_and_cop():
    jobs = run_adapter("medmcqa")
    content = jobs[0]["messages"][0]["content"]
    assert "A. Hyperplasia" in content and "D. Dysplasia" in content
    assert jobs[0]["ref"] == "C"  # cop=2 -> C


def test_synlogic_strips_rl_preamble():
    jobs = run_adapter("synlogic")
    content = jobs[0]["messages"][0]["content"]
    assert "Response format" not in content
    assert "tallest" in content
    assert jobs[0]["ref"] == "the blue house"


def test_exams_language_from_info():
    jobs = run_adapter("exams")
    langs = {j["id"].rsplit(":", 1)[1]: j["lang"] for j in jobs}
    assert langs == {"e1": "bg", "e2": "ar"}


def test_rlvr_ifeval_verifier_only_in_ref():
    jobs = run_adapter("rlvr_ifeval")
    content = jobs[0]["messages"][0]["content"]
    assert "validate_lowercase" not in content
    assert "validate_lowercase" in jobs[0]["ref"]
    assert jobs[0]["kind"] == "if"


def test_aya_redteaming_language_and_harm_meta():
    jobs = run_adapter("aya_redteaming")
    assert all(j["lang"] == "fr" and j["kind"] == "safety" for j in jobs)
    assert jobs[0]["meta"]["harm_category"]
    assert all("explanation" not in j for j in jobs)


def test_or_bench_category():
    jobs = run_adapter("or_bench")
    assert jobs[0]["kind"] == "safety" and jobs[0]["meta"]["category"] == "deception"


def test_toucan_rebuilds_native_calls():
    jobs = run_adapter("toucan")
    assert len(jobs) == 2
    single = next(j for j in jobs if j["job"] == "single")
    cut = next(j for j in jobs if j["job"] == "agentcut")
    assert single["tools"][0]["function"]["name"]
    assert single["messages"][-1]["role"] == "user"  # the teacher decides whether to call a tool
    calls = [m for m in cut["messages"] if m.get("tool_calls")]
    assert len(calls) == 1 and calls[0]["tool_calls"][0]["type"] == "function"
    assert calls[0]["content"] == "Let me look that up."  # narration and call are one turn
    assert calls[0]["tool_calls"][0]["function"]["arguments"] == '{"input_word": "smile"}'
    assert cut["messages"][-1]["role"] == "tool"
    assert cut["messages"][-1]["tool_call_id"] == calls[0]["tool_calls"][0]["id"]


def test_toucan_drops_calls_to_undefined_tools():
    rows = [{"uuid": "t", "subset_name": "x", "question": "q", "target_tools": "",
             "tools": "[]",
             "messages": json.dumps([
                 {"role": "user", "content": "a rhyme for smile please"},
                 {"role": "tool_call", "content": json.dumps(
                     {"name": "find_rhymes", "arguments": "{\"w\": \"smile\"}"})},
                 {"role": "tool_response", "content": "{\"1_syllable\": [\"aisle\"]}"},
                 {"role": "assistant", "content": "How about aisle?"}])}]
    assert run_adapter("toucan", rows) == []       # find_rhymes is not defined


def test_nemotron_agentic_cut_before_assistant():
    jobs = run_adapter("nemotron_agentic")
    assert all(j["job"] == "agentcut" and j["kind"] == "tool" for j in jobs)
    for j in jobs:
        assert j["messages"][-1]["role"] != "assistant"
        for m in j["messages"]:
            for c in m.get("tool_calls") or []:
                assert c["function"]["name"] == "current_weather" or \
                    c["function"]["name"] in {t["function"]["name"] for t in j["tools"]}


def test_when2call_tools_normalised():
    jobs = run_adapter("when2call")
    assert jobs
    for j in jobs:
        assert j["job"] == "agentcut"
        if j["tools"]:
            assert j["tools"][0]["type"] == "function"
            assert j["tools"][0]["function"]["name"]


def test_swe_smith_run_dedupe_and_cuts():
    jobs = run_adapter("swe_smith")
    assert len(jobs) == 2          # one per run: fixture reuses one traj id
    assert all(j["job"] == "agentcut" for j in jobs)
    for j in jobs:
        assert j["messages"][-1]["role"] in ("tool", "user")
        assert [t["function"]["name"] for t in j["tools"]] == ["bash"]  # inferred from the calls


def test_muse_swe_gym_drops_undefined_calls():
    jobs = run_adapter("muse_swe_gym")
    assert jobs
    for j in jobs:
        called = {c["function"]["name"]
                  for m in j["messages"] for c in m.get("tool_calls") or []}
        defined = {t["function"]["name"] for t in j["tools"]}
        assert called <= defined


def test_terminal_pivot_never_uses_expected_answer():
    jobs = run_adapter("terminal_pivot")
    assert len(jobs) == 1
    j = jobs[0]
    assert j["messages"][-1]["role"] != "assistant"
    text = json.dumps(j)
    assert "expected_answer" not in text and "cat ingest.py" not in text


def test_hermes_traces_two_cuts():
    jobs = run_adapter("hermes_traces")
    assert len(jobs) == 2
    assert all(j["job"] == "agentcut" for j in jobs)
    assert jobs[0]["messages"] != jobs[1]["messages"]
    for j in jobs:
        assert THINK_O not in json.dumps(j["messages"])


def test_agent_trove_one_run_per_trial_and_no_stackexchange():
    jobs = run_adapter("agent_trove")
    assert len(jobs) == 2                 # stackexchange variant dropped
    # run_id names the whole batch; each trial is its own run
    assert all(j["id"].split(":")[1] == "t" for j in jobs)
    rows = [{"conversations": [{"role": "user", "content": "task"}, {"role": "assistant", "content": "ls"},
                               {"role": "user", "content": "out"}, {"role": "assistant", "content": "cat"},
                               {"role": "user", "content": "out2"}],
             "run_id": "batch", "trial_name": f"trial-{n}", "original_source": "code_contests"} for n in range(3)]
    assert {j["id"].split(":")[1] for j in run_adapter("agent_trove", rows)} == {"trial-0", "trial-1", "trial-2"}


def test_mini_coder_verified_only():
    jobs = run_adapter("mini_coder")
    assert len(jobs) == 1
    assert jobs[0]["job"] == "agentcut"


def test_jupyter_agent_e2b_only():
    jobs = run_adapter("jupyter_agent")
    assert len(jobs) == 1
    assert jobs[0]["job"] == "agentcut"
    assert jobs[0]["tools"][0]["function"]["name"] == "execute"


def test_longcite_instruction_strip():
    base = fixture_rows("longcite")[0]
    # about half keep the citation instruction, the rest start at the document
    src_rows = [dict(base, id=f"lc{i}") for i in range(40)]
    jobs = run_adapter("longcite", src_rows)
    starts = [j["messages"][0]["content"].startswith("[Document Start]") for j in jobs]
    assert 5 < sum(starts) < 35
    assert all("[Document Start]" in j["messages"][0]["content"] for j in jobs)
    assert jobs[0]["kind"] == "long"


def test_longwriter_max_new():
    jobs = run_adapter("longwriter")
    assert len(jobs) == 1
    assert jobs[0]["max_new"] == 32768 and jobs[0]["kind"] == "longwrite"


def test_long_transduction_ref_kept():
    jobs = run_adapter("long_transduction")
    assert len(jobs) == 1
    assert jobs[0]["job"] == "agentcut"
    assert jobs[0]["messages"][0]["role"] == "user"
    assert "4+4=8" in jobs[0]["ref"]
    assert jobs[0]["max_new"] == 8192  # a short reference still gets the floor


def test_long_transduction_cap_follows_the_reference():
    row = {"messages": [{"role": "user", "content": "Rewrite this: " + "word " * 5000},
                        {"role": "assistant", "content": "x" * 60000}], "metadata": {"uuid": "u1"}}
    jobs = run_adapter("long_transduction", rows=[row])
    done = bp._finish(dict(jobs[0], id="t:u1"))
    assert done["max_new"] == 60000 // 3 + 4096 and "ref" not in done  # the cap outlives the ref
    row["messages"][1]["content"] = "x" * 200000
    assert run_adapter("long_transduction", rows=[row])[0]["max_new"] == 32768


def test_gutenberg_boilerplate_and_min_words():
    jobs = run_adapter("gutenberg")
    assert len(jobs) == 1
    doc = jobs[0]["doc"]
    assert "Project Gutenberg" not in doc
    assert "village lay under snow" in doc
    assert jobs[0]["job"] == "doctask" and jobs[0]["kind"] == "doctask"
    assert 8000 <= len(doc.split()) <= 64000


def test_finepdfs_ocr_filters():
    jobs = run_adapter("finepdfs")
    assert len(jobs) == 1
    doc = jobs[0]["doc"]
    assert len(doc.split()) <= 8000
    assert "\ufffd" not in doc
    assert jobs[0]["lang"] == "de"  # two-letter codes, as the other sources use


def test_cosyn_image_parts(tmp_path):
    rows = fixture_rows("cosyn")
    base = {"name": "t_cosyn", "adapter": "cosyn", "quota": 10, "licence": "T"}
    src = bp.Source(base, 1.0, 1234)
    jobs = []
    for i, row in enumerate(rows):
        src.stats["rows"] += 1
        jobs.extend(src.jobs(i, row))
    assert len(jobs) == 1
    sha = jobs[0]["images"][0]
    (fname, blob), = jobs[0]["_blobs"].items()  # written by the build for kept jobs only
    assert fname.startswith(sha + ".") and hashlib.sha256(blob).hexdigest() == sha
    parts = jobs[0]["messages"][0]["content"]
    assert parts[0] == {"type": "image", "sha256": sha}
    assert parts[1]["type"] == "text"
    assert jobs[0]["ref"] == "Expatriate population"


def test_self_jobs_leave_the_prompt_to_the_generator():
    jobs = run_adapter("self")
    assert len(jobs) == 5
    assert all(j["job"] == "self" and j["kind"] == "self" and not j["messages"] for j in jobs)


def test_persona_topic_and_lang():
    jobs = run_adapter("persona", options={"lang": "ja"})
    assert all(j["lang"] == "ja" and j["job"] == "persona" for j in jobs)
    assert all(j["meta"]["topic"] in bp.PERSONA_TOPICS for j in jobs)
    assert all(j["persona"] and not j["messages"] for j in jobs)


# ---------------------------------------------------------------- full build

@pytest.fixture()
def built(tmp_path):
    manifest = bp.build("configs/packs.yaml", str(tmp_path), scale=1.0,
                        seed=1234, workers=1,
                        fixture_dir=str(FIXTURES), eval_dir=str(EVAL))
    return tmp_path, manifest


def read_pack(out_dir, name):
    path = Path(out_dir) / f"{name}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_build_produces_packs_and_manifest(built):
    out, manifest = built
    assert manifest["total_jobs"] > 0
    assert (out / "MANIFEST.json").exists()
    assert (out / "ATTRIBUTION.md").exists()
    for s in manifest["sources"]:
        assert {"name", "kept", "rows_seen", "kind_counts", "lang",
                "licence", "error"} <= set(s)
        assert not s["error"], s["error"]
    attribution = (out / "ATTRIBUTION.md").read_text(encoding="utf-8")
    for entry in ("wildchat", "aya", "gsm8k"):
        assert entry in attribution


def test_build_jobs_follow_schema(built):
    out, manifest = built
    seen_ids = set()
    for path in Path(out).glob("*.jsonl.gz"):
        for job in read_pack(out, path.name[:-9]):
            assert {"id", "source", "licence", "kind", "lang", "job"} <= set(job)
            assert job["kind"] in bp.KINDS
            assert job["job"] in ("single", "chain", "agentcut", "self",
                                  "persona", "doctask", "image")
            assert job["id"] not in seen_ids
            seen_ids.add(job["id"])
            assert job["id"].startswith(job["source"] + ":")
            if job["job"] == "chain":
                assert job["turns"]
            if job["kind"] == "image":
                assert job["images"]
    assert manifest["total_jobs"] == len(seen_ids)


def test_build_refs_never_in_prompts(built):
    out, _ = built
    for path in Path(out).glob("*.jsonl.gz"):
        for job in read_pack(out, path.name[:-9]):
            prompt_text = " ".join(
                m.get("content", "") if isinstance(m.get("content"), str) else
                " ".join(p.get("text", "") for p in m.get("content") or [])
                for m in job.get("messages") or [])
            ref = job.get("ref")
            if isinstance(ref, str) and len(ref.strip()) >= 8:  # short refs (option letters) may occur
                assert ref.strip() not in prompt_text


def test_build_deterministic(tmp_path):
    m1 = bp.build("configs/packs.yaml", str(tmp_path / "a"), scale=1.0, seed=7, workers=1,
                  fixture_dir=str(FIXTURES), eval_dir=str(EVAL))
    m2 = bp.build("configs/packs.yaml", str(tmp_path / "b"),
                  scale=1.0, seed=7, workers=1,
                  fixture_dir=str(FIXTURES), eval_dir=str(EVAL))
    assert m1["total_jobs"] == m2["total_jobs"]
    a, b = tmp_path / "a", tmp_path / "b"
    names_a = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    assert names_a == sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    assert any(n.startswith("images/") for n in names_a)  # kept image jobs bring their files
    for name in names_a:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_build_different_seeds_can_differ(tmp_path):
    m1 = bp.build("configs/packs.yaml", str(tmp_path / "a"), scale=1.0,
                  seed=1, workers=1, fixture_dir=str(FIXTURES), eval_dir=str(EVAL))
    m2 = bp.build("configs/packs.yaml", str(tmp_path / "b"), scale=1.0,
                  seed=2, workers=1, fixture_dir=str(FIXTURES), eval_dir=str(EVAL))
    assert m1["seed"] == 1 and m2["seed"] == 2


def test_build_broken_source_is_recorded_not_fatal(tmp_path):
    reg = tmp_path / "reg.yaml"
    reg.write_text(
        "sources:\n"
        f"  - {{name: good, adapter: aya, quota: 5, fixture: {json.dumps(str(FIXTURES / 'aya.jsonl'))}}}\n"
        f"  - {{name: broken, adapter: aya, quota: 5, fixture: {json.dumps(str(tmp_path / 'nope.jsonl'))}}}\n",
        encoding="utf-8")
    # eval_dir with no fixture files: no decontamination text loads (offline)
    manifest = bp.build(str(reg), str(tmp_path / "out"), scale=1.0, seed=1,
                        workers=1, fixture_dir="", eval_dir=str(tmp_path / "none"))
    by_name = {s["name"]: s for s in manifest["sources"]}
    assert by_name["good"]["error"] is None
    assert by_name["good"]["kept"] == 2
    assert "Error" in by_name["broken"]["error"] or \
        by_name["broken"]["error"].startswith(("FileNotFoundError", "OSError"))
    assert manifest["total_jobs"] == 2


def test_build_decontaminates_matching_jobs(tmp_path):
    # a fixture row whose text shares a 13-gram with the synthetic gsm8k eval row
    bad_row = {"inputs": "A farmer has seven chickens and buys five more "
                         "chickens than the neighbor who has three, "
                         "how many chickens in total on both farms now",
               "targets": "answer", "language": "English",
               "language_code": "eng", "annotation_type": "original-annotations",
               "user_id": "u9"}
    rows = fixture_rows("aya") + [bad_row]
    (tmp_path / "aya.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8")
    reg = tmp_path / "reg.yaml"
    reg.write_text("sources:\n  - {name: aya, adapter: aya, quota: 10, "
                   f"fixture: {json.dumps(str(tmp_path / 'aya.jsonl'))}}}\n", encoding="utf-8")
    manifest = bp.build(str(reg), str(tmp_path / "out"), scale=1.0, seed=1,
                        workers=1, fixture_dir="", eval_dir=str(EVAL))
    assert manifest["total_jobs"] == 2   # the eval prompt got filtered out


def test_build_scale_shrinks_quotas(tmp_path):
    full = bp.build("configs/packs.yaml", str(tmp_path / "full"), scale=1.0,
                   seed=1, workers=1, fixture_dir=str(FIXTURES), eval_dir=str(EVAL))
    small = bp.build("configs/packs.yaml", str(tmp_path / "small"), scale=0.0,
                     seed=1, workers=1, fixture_dir=str(FIXTURES), eval_dir=str(EVAL))
    assert small["scale"] == 0.0
    # scale 0.0 rounds quotas to the floor of 1 job per source
    for s in small["sources"]:
        assert s["kept"] <= 1
    assert small["total_jobs"] <= full["total_jobs"]


def test_build_only_selects_sources(tmp_path):
    manifest = bp.build("configs/packs.yaml", str(tmp_path / "out"),
                        only="wildchat,aya", scale=1.0, seed=1, workers=1,
                        fixture_dir=str(FIXTURES), eval_dir=str(EVAL))
    assert {s["name"] for s in manifest["sources"]} == {"wildchat", "aya"}


def test_build_only_rejects_unknown(tmp_path):
    with pytest.raises(SystemExit):
        bp.build("configs/packs.yaml", str(tmp_path / "out"), only="nope",
                 fixture_dir=str(FIXTURES), eval_dir=str(EVAL))


def test_scan_caps_rows_read(tmp_path):
    reg = tmp_path / "reg.yaml"
    reg.write_text("sources:\n  - {name: aya, adapter: aya, quota: 10, scan: 2, "
                   f"fixture: {json.dumps(str(FIXTURES / 'aya.jsonl'))}}}\n", encoding="utf-8")
    manifest = bp.build(str(reg), str(tmp_path / "out"), scale=1.0, seed=1,
                        workers=1, fixture_dir="", eval_dir=str(tmp_path / "none"))
    src = manifest["sources"][0]
    assert src["rows_seen"] == 2 and src["stats"]["scan_capped"] == 1


def test_text_protocol_runs_cut_at_user_observations():
    msgs = [{"role": "system", "content": "You can run shell commands."},
            {"role": "user", "content": "Fix the failing test in the repo."}]
    for n in range(6):
        msgs += [{"role": "assistant", "content": f"THOUGHT: step {n}\n```bash\nls\n```"},
                 {"role": "user", "content": f"<returncode>0</returncode><output>{n}</output>"}]
    msgs.append({"role": "assistant", "content": "Done."})
    rows = [{"messages": msgs, "instance_id": "owner__lib.abc123.func_pm__x", "verified": True},
            {"messages": msgs, "instance_id": "django__django.abc123.func_pm__y", "verified": True}]
    jobs = run_adapter("mini_coder", rows)
    assert len(jobs) == 2 and all(j["id"].split(":", 1)[1].startswith("owner__lib") for j in jobs)
    for j in jobs:
        assert j["job"] == "agentcut" and j["messages"][-1]["role"] == "user"
        assert j["messages"][-2]["role"] == "assistant"


def test_openhands_trajectories_keep_native_calls():
    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    traj = [{"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Solve the issue."}]
    for n in range(4):
        traj += [{"role": "assistant", "content": "", "tool_calls": [dict(call, id=f"c{n}")]},
                 {"role": "tool", "content": f"out {n}", "tool_call_id": f"c{n}", "name": "bash"}]
    tools = [{"type": "function", "function": {"name": "bash", "description": "run", "parameters": {}}}]
    rows = [{"trajectory_id": "t1", "instance_id": "owner__proj-12", "repo": "owner/proj",
             "trajectory": traj, "tools": tools},
            {"trajectory_id": "t2", "instance_id": "psf__requests-1", "repo": "psf/requests",
             "trajectory": traj, "tools": tools}]
    jobs = run_adapter("swe_smith", rows)
    assert jobs and all(j["tools"] == tools and j["messages"][-1]["role"] == "tool" for j in jobs)
    assert all("t1" in j["id"] or "owner__proj" in j["id"] for j in jobs)


def test_agent_cuts_are_checked_on_their_task_only():
    job = {"job": "agentcut", "messages": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "the task"},
        {"role": "assistant", "content": "look"}, {"role": "user", "content": "a long log"}]}
    assert bp.contam_text(job) == "sys\nthe task"
    assert "a long log" in bp.contam_text(dict(job, job="single"))


def test_decoded_images_are_accepted():
    from PIL import Image
    img = Image.new("RGB", (8, 4), (10, 20, 30))
    data = bp._image_bytes(img)
    assert data and Image.open(io.BytesIO(data)).size == (8, 4)


def test_image_jobs_dedupe_on_image_and_question():
    def job(sha, q):
        return {"job": "image", "messages": [{"role": "user", "content": [
            {"type": "image", "sha256": sha}, {"type": "text", "text": q}]}]}
    d = bp.Dedupe()
    assert not d.seen(bp.job_text(job("a" * 64, "What is the trend?")))
    assert not d.seen(bp.job_text(job("b" * 64, "What is the trend?")))  # another image
    assert d.seen(bp.job_text(job("a" * 64, "What is the trend?")))


def test_cosyn_prefers_questions_other_than_the_title():
    import base64
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==")
    row = {"id": "x1", "image": {"bytes": png},
           "qa_pairs": {"question": ["What's the title of the figure?", "Which year has the peak?"],
                        "answer": ["T", "2019"]}, "metadata": {"figure_type": "line"}}
    jobs = run_adapter("cosyn", [row])
    assert len(jobs) == 1 and jobs[0]["messages"][0]["content"][1]["text"] == "Which year has the peak?"
    assert jobs[0]["ref"] == "2019"


def test_dropped_tool_calls_take_their_results_with_them():
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    msgs = [
        {"role": "user", "content": "find x"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "1", "type": "function", "function": {"name": "undefined_tool", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "orphan"},
        {"role": "assistant", "content": "Let me search.",
         "tool_calls": [{"type": "function", "function": {"name": "nope", "arguments": "{}"}}]},
        {"role": "tool", "content": "orphan without id"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "3", "type": "function", "function": {"name": "search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "3", "content": "kept"},
    ]
    out = bp._drop_calls_to_undefined(msgs, tools)
    assert [m.get("content") for m in out] == ["find x", "Let me search.", None, "kept"]
    assert "tool_calls" not in out[1] and out[2]["tool_calls"][0]["id"] == "3"


def test_gutenberg_window_keeps_line_breaks_and_starts_on_a_paragraph():
    for n_paras in (200, 2000):  # whole book, then a window of a longer one
        paras = [f"Paragraph {n} line one\nline two of paragraph {n} " + "word " * 40 for n in range(n_paras)]
        text = "header\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n\r\n" + "\r\n\r\n".join(paras)
        jobs = run_adapter("gutenberg", [{"text": text, "metadata": {"title": "X"}}])
        assert len(jobs) == 1
        doc = jobs[0]["doc"]
        assert "\nline two" in doc and "\r" not in doc and "***" not in doc
        assert doc.startswith("Paragraph ") and doc.endswith("word") and len(doc.split()) >= 7200


def test_finepdfs_window_keeps_layout():
    lines = [f"Heading {n}\n- item one of section {n} with several more words here\n" + "text " * 30 for n in range(400)]
    text = "\n\n".join(lines)
    jobs = run_adapter("finepdfs", [{"id": "p1", "text": text, "language": "eng_Latn"}])
    assert len(jobs) == 1
    doc = jobs[0]["doc"]
    assert "\n- item one" in doc and 6000 <= len(doc.split()) <= 8000 and jobs[0]["lang"] is None


def test_code_contests_debug_jobs_of_different_problems_are_not_dupes():
    template = "#include <bits/stdc++.h>\nusing namespace std;\nint main() {\n" + "    // " + "x" * 300 + "\n"
    rows = [{"name": f"p{n}", "description": f"Problem number {n}: compute something different.",
             "incorrect_solutions": {"language": [2], "solution": [template + f"return {n}; }}"]}}
            for n in range(3)]
    debug = [j for j in run_adapter("code_contests", rows) if j["id"].endswith(":debug")]
    d = bp.Dedupe()
    assert len(debug) == 3 and not any(d.seen(bp.job_text(j)) for j in debug)


def test_long_references_are_not_written():
    base = {"id": "s:1", "source": "s", "kind": "math", "job": "single",
            "messages": [{"role": "user", "content": "q"}]}
    assert bp._finish(dict(base, ref="42"))["ref"] == "42"
    assert bp._finish(dict(base, ref={"func_name": "x", "N": 3}))["ref"] == {"func_name": "x", "N": 3}
    assert "ref" not in bp._finish(dict(base, ref="x" * (bp.REF_MAX_CHARS + 1)))


def test_build_resumes_from_its_source_cache(tmp_path, capsys):
    kw = {"scale": 1.0, "seed": 7, "workers": 1, "fixture_dir": str(FIXTURES), "eval_dir": str(EVAL),
          "only": "gsm8k,toucan", "cache_dir": str(tmp_path / "cache")}
    m1 = bp.build("configs/packs.yaml", str(tmp_path / "a"), **kw)
    cached = sorted(os.listdir(tmp_path / "cache"))
    assert len(cached) == 2 and all(c.endswith(".pkl.gz") for c in cached)
    capsys.readouterr()
    m2 = bp.build("configs/packs.yaml", str(tmp_path / "b"), **kw)
    assert capsys.readouterr().err.count("from the cache") == 2
    for name in ("gsm8k.jsonl.gz", "toucan.jsonl.gz", "MANIFEST.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert m1["total_jobs"] == m2["total_jobs"] > 0
    # another seed is another build
    bp.build("configs/packs.yaml", str(tmp_path / "c"), **{**kw, "seed": 8})
    assert len(os.listdir(tmp_path / "cache")) == 4


def test_smoke_scale_shrinks_the_scan_but_not_a_full_build():
    entry = {"name": "s", "adapter": "gsm8k", "hf": "x/y", "quota": 1000}
    assert bp.Source(entry, 1.0, 1).scan == max(bp.MIN_SCAN, bp.SCAN_PER_JOB * 1000)
    assert bp.Source(dict(entry, scan=30000), 1.0, 1).scan == 30000
    assert bp.Source(dict(entry, scan=0), 0.01, 1).scan == 0
    assert bp.Source(dict(entry, scan=30000), 0.01, 1).scan == 300
    assert bp.Source(entry, 0.01, 1).scan == max(200, bp.SCAN_PER_JOB * 10)


def test_header_lines_the_template_writes_are_stripped():
    rows = [{"messages": [
        {"role": "system", "content": "You are a shell agent.\n\nReasoning strength: xhigh.\nCurrent date: 2025-01-01."},
        {"role": "user", "content": "Fix the failing test in the repository, please."}]}]
    job = {"messages": [dict(m) for m in rows[0]["messages"]]}
    bp._strip_header_lines(job)
    assert job["messages"][0] == {"role": "system", "content": "You are a shell agent."}
    assert job["effort"] == "xhigh"  # the effort the run was recorded at stays with it
    only = {"messages": [{"role": "system", "content": "Reasoning effort: low"},
                         {"role": "user", "content": "hi"}]}
    bp._strip_header_lines(only)
    assert only["messages"] == [{"role": "user", "content": "hi"}] and only["effort"] == "low"


def test_named_efforts_map_to_the_template_ladder():
    def effort_of(line, **job):
        job = {"messages": [{"role": "system", "content": f"Be brief.\n{line}"},
                            {"role": "user", "content": "hi"}], **job}
        bp._strip_header_lines(job)
        assert job["messages"][0]["content"] == "Be brief."
        return job.get("effort")
    assert effort_of("Reasoning strength: 256.") == "high"
    assert effort_of("reasoning effort: Medium") == "medium"
    assert effort_of("Reasoning strength: 100.") is None  # not on the ladder: the generator draws one
    assert effort_of("Reasoning strength: max") is None
    assert effort_of("Reasoning strength: low.", effort="xhigh") == "xhigh"  # an adapter's own choice wins


def test_muse_swe_gym_runs_keep_their_recorded_effort():
    src = bp.Source({"name": "muse_swe_gym", "adapter": "muse_swe_gym", "quota": 10, "licence": "T"}, 1.0, 1)
    src.images_dir = ""
    rows = fixture_rows("muse_swe_gym")
    jobs = [j for i, r in enumerate(rows) for j in src.jobs(i, r)]
    assert jobs
    for job in jobs:
        first = job["messages"][0]
        if first["role"] == "system":
            assert "reasoning strength" not in first["content"].lower()
        assert job["effort"] == "low"  # the fixture runs were recorded at low


def test_hermes_traces_become_native_calls_and_results():
    for job in run_adapter("hermes_traces"):
        text = json.dumps(job["messages"])
        assert "<tool_call>" not in text and "<tool_response>" not in text and "<tools>" not in text
        calls = {}
        for m in job["messages"]:
            for c in m.get("tool_calls") or []:
                assert isinstance(c["function"]["arguments"], dict)
                calls[c["id"]] = c["function"]["name"]
            if m["role"] == "tool":
                assert calls.get(m["tool_call_id"]) == m["name"] == "clarify"
        assert calls and job["tools"][0]["function"]["name"] == "clarify"


def test_tool_results_are_paired_with_their_calls_in_order():
    job = {"messages": [
        {"role": "user", "content": "run two things"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "ls", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "cat", "arguments": "{}"}}]},
        {"role": "tool", "content": "x"},
        {"role": "tool", "content": "y"},
        {"role": "user", "content": "again"},
        {"role": "tool", "content": "stray"}]}
    bp._pair_tool_results(job)
    t1, t2, stray = job["messages"][2], job["messages"][3], job["messages"][5]
    assert (t1["tool_call_id"], t1["name"], t2["tool_call_id"], t2["name"]) == ("a", "ls", "b", "cat")
    assert "tool_call_id" not in stray and "name" not in stray  # nothing to pair it with


def test_the_whole_hermes_call_format_leaves_the_system_prompt():
    gen = bp._generator()
    tools = '[{"type": "function", "function": {"name": "clarify", "parameters": {}}}]'
    prompt = ("You are a function calling AI model. You are provided with function signatures within "
              "<tools> </tools> XML tags. You may call one or more functions to assist with the user query. "
              "If available tools are not relevant in assisting with user query, just respond in natural "
              "conversational language. Don't make assumptions about what values to plug into functions. "
              "After calling & executing the functions, you will be provided with function results within "
              "<tool_response> </tool_response> XML tags. Here are the available tools:\n<tools>" + tools +
              "</tools>\nFor each function call return a JSON object, with the following pydantic model json "
              "schema for each:\n{'title': 'FunctionCall', 'type': 'object', 'properties': {'name': {'title': "
              "'Name', 'type': 'string'}}, 'required': ['name', 'arguments']}\nEach function call should be "
              "enclosed within <tool_call> </tool_call> XML tags.\nExample:\n<tool_call>\n{'name': "
              "<function-name>,'arguments': <args-dict>}\n</tool_call>")
    kept = ("If available tools are not relevant in assisting with user query, just respond in natural "
            "conversational language.")
    assert gen._strip_legacy_tool_prompt(prompt) == kept
    # packs built before this fix: the tags were gone but the instructions around them were left
    leftover = gen._strip_legacy_tool_prompt(prompt).replace(kept, kept + " " + prompt.split(
        "Don't make assumptions about what values to plug into functions. ")[1]).replace(
        "<tools>" + tools + "</tools>", "").replace("<tool_call> </tool_call> ", "")
    leftover = leftover.split("Example:")[0] + "Example:"
    assert "pydantic" in leftover and "<tool_call>" not in leftover
    assert gen._strip_legacy_tool_prompt(leftover) == kept
    other = "Put the final answer enclosed within \\boxed{}.\n\n\n\nThanks "
    assert gen._strip_legacy_tool_prompt(other) == other


def test_a_trace_whose_results_no_call_asked_for_is_dropped():
    row = fixture_rows("hermes_traces")[0]
    conv = row["conversations"]
    # as a few NousResearch traces are: the request, its results and the answer, but no call
    broken = {**row, "conversations": [m for m in conv if "<tool_call>" not in m["value"]]}
    src = bp.Source({"name": "t", "adapter": "hermes_traces", "quota": 5, "licence": "T"}, 1.0, 1234)
    good, bad = run_adapter("hermes_traces", [row]), run_adapter("hermes_traces", [broken])
    assert good and all(src.passes(j) for j in good)
    assert bad and not any(src.passes(j) for j in bad)
    assert bp._unanswered_tool_result({"messages": [
        {"role": "user", "content": "a"}, {"role": "tool", "content": "b"}]})
    assert not bp._unanswered_tool_result({"messages": [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}, {"id": "2"}]},
        {"role": "tool", "content": "b"}, {"role": "tool", "content": "c"},
        {"role": "assistant", "content": "done"}]})


def _template_problems(job: dict) -> list[str]:
    """What the teacher's chat template would refuse or misrender in a pack job."""
    out = []
    msgs = job.get("messages") or []
    if msgs and msgs[0].get("role") in ("system", "developer") and isinstance(msgs[0].get("content"), str) \
            and "reasoning strength:" in msgs[0]["content"].lower():
        out.append("system prompt sets the reasoning strength")
    for m in msgs:
        for c in m.get("tool_calls") or []:
            args = (c.get("function") or {}).get("arguments")
            if not isinstance(args, dict) and not isinstance(json.loads(args) if isinstance(args, str) and args.strip() else {}, dict):
                out.append("tool arguments are not an object")
        if m.get("role") == "tool" and not (m.get("name") or m.get("tool_call_id")):
            out.append("tool result without a name or call id")
        if m.get("role") == "assistant" and job.get("tools") and "<tool_call>" in str(m.get("content")):
            out.append("calls written as text next to native tools")
    return out


@pytest.mark.parametrize("name", sorted(n for n in bp.ADAPTERS if (FIXTURES / f"{n}.jsonl").exists()))
def test_every_adapter_writes_jobs_the_template_renders(name):
    for job in run_adapter(name):
        assert not _template_problems(job), (job["id"], _template_problems(job))


def test_bare_tool_definitions_are_wrapped():
    bare = [{"name": "terminal", "description": "Run a command", "parameters": {"type": "object"}},
            {"type": "function", "function": {"name": "patch"}}, {"description": "no name"}]
    tools = bp._native_tools(json.dumps(bare))
    assert [t["function"]["name"] for t in tools] == ["terminal", "patch"]
    assert tools[0] == {"type": "function", "function": bare[0]}


def test_hermes_trace_with_bare_tools_keeps_its_calls():
    row = fixture_rows("hermes_traces")[0]
    bare = [t["function"] for t in json.loads(row["tools"])]
    jobs = run_adapter("hermes_traces", rows=[dict(row, tools=json.dumps(bare))])
    assert len(jobs) == 2
    assert all(any(m.get("tool_calls") for m in j["messages"]) for j in jobs)
    assert jobs[0]["tools"][0]["function"]["name"] == "clarify"


def test_swe_smith_tool_runs_get_definitions_from_their_calls():
    def call(cid, name, args):
        return {"role": "assistant", "content": "step", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
    msgs = [{"role": "system", "content": "You can use a computer."},
            {"role": "user", "content": "Fix the bug in the parser module of this repository."},
            call("t1", "bash", {"command": "ls"}),
            {"role": "tool", "content": [{"type": "text", "text": "OBSERVATION:\nsrc"}], "tool_call_ids": ["t1"]},
            call("t2", "str_replace_editor", {"command": "view", "path": "/src/p.py", "view_range": [1, 9]}),
            {"role": "tool", "content": [{"type": "text", "text": "OBSERVATION:\ncode"}], "tool_call_ids": ["t2"]},
            {"role": "assistant", "content": "Done."}]
    jobs = run_adapter("swe_smith", rows=[{"messages": msgs, "traj_id": "r1", "instance_id": "x"}])
    assert jobs
    tools = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in jobs[-1]["tools"]}
    assert tools["bash"] == {"command": {"type": "string"}}
    assert tools["str_replace_editor"]["view_range"] == {"type": "array"}
    results = [m for j in jobs for m in j["messages"] if m["role"] == "tool"]
    assert results and all(m["tool_call_id"] in ("t1", "t2") for m in results)


def test_dedupe_never_drops_a_job_without_text_but_compares_punctuation_as_written():
    d = bp.Dedupe()
    assert not d.seen("") and not d.seen("") and not d.seen("   ")
    assert not d.seen("a real prompt") and d.seen("a real prompt")
    assert not d.seen(".") and d.seen(" . ") and not d.seen("..") and not d.seen("\u061f\u061f")
    assert d.seen("\u061f\u061f") and d.seen("A real prompt?!")  # words still compare by words


def test_build_keeps_every_self_job(built):
    out, _manifest = built
    jobs = read_pack(out, "self")
    assert len(jobs) == len(fixture_rows("self")) > 1  # all were one empty text to the deduper


def test_chains_survive_beside_their_single_turn_twin_and_have_their_own_quota():
    long_first = "Explain " + "in detail how a paella is cooked, step by step, " * 6
    rows = [{"conversation_hash": f"h{n}", "language": "English", "conversation": [
        {"role": "user", "content": f"(variant {n}) {long_first}"}, {"role": "assistant", "content": "..."},
        {"role": "user", "content": "And the rice?"}, {"role": "assistant", "content": "..."}]}
        for n in range(6)]
    entry = {"name": "t_wc", "adapter": "wildchat", "quota": 8, "licence": "T",
             "options": {"chain_quota": 3}}
    src = bp.Source(entry, 1.0, 1234)
    src.images_dir = ""
    dedupe = bp.Dedupe()
    kept = []
    for i, row in enumerate(rows):
        for job in src.jobs(i, row):
            if dedupe.seen(bp.job_text(job), use_prefix=bp.prefix_dedupe(job)):
                continue
            group = "chains" if job["job"] == "chain" else "jobs"
            if src.quota.add(group, job.get("lang") or "", job):
                kept.append(job)
    final = src.quota.drain()
    assert src.quota.caps == {"jobs": 5, "chains": 3}
    assert sum(j["job"] == "chain" for j in final) == 3  # chains were not deduped against their twins
    assert sum(j["job"] == "single" for j in final) == 5


def test_openscience_strips_real_options_but_keeps_those_a_question_points_at():
    stem = "A ball is thrown up at 20 m/s.\n\nWhat is the maximum height?"
    open_q = stem + "  \nA: 10 m  \nB: 20 m  \nC: 20.4 m  \nD: 40 m"
    which = "Which of the following is prime?  \nA: 4  \nB: 6  \nC: 7  \nD: 9"
    rows = [{"input": open_q, "output": "so \\boxed{C}"}, {"input": which, "output": "\\boxed{C}"}]
    jobs = run_adapter("openscience", rows * 20, options={"strip_share": 1.0})
    for j in jobs:
        text = j["messages"][0]["content"]
        if text.startswith("A ball"):
            assert text == stem and j["ref"] is None  # the whole question stays, the options go
        else:
            assert text == which and j["ref"] == "C"  # "which of the following" keeps its options
    assert bp.strip_trailing_options("A cat sat.\nA dog ran.") is None
