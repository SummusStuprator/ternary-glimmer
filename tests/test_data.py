import json

import torch

from tg.data import _token_docs, packed_batches


def _write_shards(tmp_path, n_files=2, rows=40):
    k = 0
    for f in range(n_files):
        with open(tmp_path / f"selfgen-{f:02d}.jsonl", "w") as fh:
            for _ in range(rows):
                fh.write(json.dumps({"input_ids": [k % 250 + 1] * 30, "new_tokens": 30, "kind": "chat"}) + "\n")
                k += 1


def test_pretokenized_jsonl_glob(tmp_path):
    _write_shards(tmp_path)
    src = [{"type": "jsonl", "path": str(tmp_path / "selfgen-*.jsonl"), "weight": 1.0, "holdout_mod": 10}]
    train = next(packed_batches(src, None, seq_len=64, batch_size=2))
    assert train.shape == (2, 64)
    assert (train == 0).any(), "EOS (id 0 without a tokenizer) separates documents"
    held = list(packed_batches(src, None, seq_len=31, batch_size=1, holdout=True))
    assert held, "expected a nonempty held-out split"
    train_docs = {int(x) for b in packed_batches(src, None, seq_len=31, batch_size=1, max_batches=60)
                  for x in b[0, :1]}
    held_docs = {int(b[0, 0]) for b in held}
    assert not train_docs & held_docs, "held-out rows must never reach training"


def _one_source(tmp_path, lengths):
    with open(tmp_path / "selfgen-00.jsonl", "w") as fh:
        fh.writelines(json.dumps({"input_ids": [n + 1] * (length - 1)}) + "\n" for n, length in enumerate(lengths))  # EOS (0) makes `length`
    return [{"type": "jsonl", "path": str(tmp_path / "selfgen-*.jsonl"), "weight": 1.0}]


def test_long_documents_are_cut_from_their_end(tmp_path):
    rows = list(packed_batches(_one_source(tmp_path, [25]), None, seq_len=8, batch_size=1,
                               positions=True, max_batches=3))
    # 25 tokens: rows [1:9], [9:17], [17:25]; the one-token start waits in the buffer.
    for ids, pos in rows:
        assert pos.tolist() == [list(range(8))]
    assert rows[-1][0].tolist() == [[1] * 7 + [0]], "the last row ends where the document ends"
    assert all(x[0].tolist() == [[1] * 8] for x in rows[:2])


def test_positions_restart_at_every_document(tmp_path):
    src = _one_source(tmp_path, [3, 4, 5, 6])
    for ids, pos in packed_batches(src, None, seq_len=8, batch_size=2, positions=True, max_batches=20):
        for i in range(ids.shape[0]):
            t, p = ids[i].tolist(), pos[i].tolist()
            for k in range(1, len(t)):
                new_doc = t[k - 1] == 0
                assert (p[k] == 0) == new_doc, (t, p)
                if not new_doc:
                    assert t[k] in (t[k - 1], 0) and p[k] == p[k - 1] + 1
    plain = next(packed_batches(src, None, seq_len=8, batch_size=2))
    assert torch.is_tensor(plain) and plain.shape == (2, 8)


def test_short_documents_never_split_and_pad_is_masked(tmp_path):
    src = _one_source(tmp_path, [6, 6, 6, 6])
    rows = list(packed_batches(src, None, seq_len=8, batch_size=1, positions=True,
                               return_mask=True, pack_bins=2, max_batches=4))
    assert len(rows) == 4
    for ids, pos, mask in rows:
        # Each 6-token doc stays intact at positions 0..5; the 2 trailing pads are masked off.
        assert pos[0, :6].tolist() == list(range(6))
        assert pos[0, 6:].tolist() == [0, 0]
        assert mask[0].tolist() == [True] * 6 + [False] * 2
        assert ids[0, 5].item() == 0


def test_overlength_generated_doc_keeps_prompt_context(tmp_path):
    path = tmp_path / "agentic-00.jsonl"
    prompt = [10] * 110
    answer = [20] * 40
    path.write_text(json.dumps({"input_ids": prompt + answer, "new_tokens": len(answer),
                                "kind": "agent", "finish": "length"}) + "\n")
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0}]
    ids, pos, mask = next(packed_batches(src, None, seq_len=40, batch_size=1,
                                         positions=True, return_mask=True, max_batches=1))
    toks = ids[0].tolist()
    assert mask.all() and pos[0].tolist() == list(range(40))
    assert toks.count(10) == 10 and toks.count(20) == 30, "must keep prompt context alongside answer"
    assert 0 not in toks, "finish=length must not fabricate an EOS token"


def test_generated_finish_flag_controls_eos(tmp_path):
    path = tmp_path / "selfgen-00.jsonl"
    rows = [
        {"input_ids": [5, 6, 7], "new_tokens": 1, "finish": "stop"},
        {"input_ids": [8, 9, 10], "new_tokens": 1, "finish": "length"},
        {"input_ids": [11, 12], "new_tokens": 1},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    from tg.data import _token_docs
    got = list(_token_docs({"type": "jsonl", "path": str(path)}, None, 0, 1, 0, holdout=True))
    assert got == [[5, 6, 7], [8, 9, 10], [11, 12, 0]]


def test_overlength_generated_doc_trains_every_token_once(tmp_path):
    path = tmp_path / "agentic-00.jsonl"
    doc = list(range(3, 153))  # 110 prompt + 40 answer tokens, all distinct
    path.write_text(json.dumps({"input_ids": doc, "new_tokens": 40, "kind": "agent", "finish": "length"}) + "\n")
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0}]
    rows = [(ids[0][mask[0]].tolist()) for ids, pos, mask in
            packed_batches(src, None, seq_len=40, batch_size=1, positions=True, return_mask=True, max_batches=8)]
    assert rows[0] == doc[100:140], "first the answer's start with the prompt right before it"
    assert sorted(rows[1] + rows[2]) == doc[20:100], "the rest of the prompt as full rows from its end"
    # The 20-token start and 10-token end wait in a bin (the stream repeats
    # the file meanwhile) and are packed together; nothing is dropped.
    assert {t for r in rows for t in r} == set(doc)


def test_length_band_selects_documents(tmp_path):
    path = tmp_path / "agentic-00.jsonl"
    with open(path, "w") as fh:
        fh.writelines(json.dumps({"input_ids": [n] * n, "new_tokens": 5, "finish": "stop"}) + "\n" for n in (10, 30, 50))
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0, "min_tokens": 20, "max_tokens": 40}]
    ids, mask = next(packed_batches(src, None, seq_len=64, batch_size=1, return_mask=True, max_batches=1))
    assert set(ids[0][mask[0]].tolist()) == {30}
    empty = [{**src[0], "min_tokens": 60, "max_tokens": 0}]
    try:
        next(packed_batches(empty, None, seq_len=64, batch_size=1, max_batches=1))
    except ValueError as e:
        assert "no usable training rows" in str(e)
    else:
        raise AssertionError("a band no row falls into must fail")


def test_band_is_applied_after_the_eos_append(tmp_path):
    path = tmp_path / "selfgen-00.jsonl"
    # 9 real tokens + the appended EOS (id 0 without a tokenizer) = a 10-token doc
    path.write_text(json.dumps({"input_ids": [5] * 9}) + "\n")
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0, "min_tokens": 10, "max_tokens": 10}]
    ids, mask = next(packed_batches(src, None, seq_len=16, batch_size=1, return_mask=True, max_batches=1))
    assert set(ids[0][mask[0]].tolist()) == {5, 0}, "the band must count the appended EOS"
    dropped = [{**src[0], "min_tokens": 11}]
    counters = {}
    try:
        next(packed_batches(dropped, None, seq_len=16, batch_size=1, max_batches=1, counters=counters))
    except ValueError:
        pass
    assert counters.get("short") == 1


def test_image_rows_are_skipped_and_counted(tmp_path):
    path = tmp_path / "selfgen-00.jsonl"
    rows = [{"input_ids": [1, 2, 3], "images": ["a" * 64]},
            {"input_ids": [4, 5, 6]},
            {"input_ids": [7, 8, 9], "images": []}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0}]
    counters = {}
    docs = [d for d, _ in _token_docs(src[0], None, 0, 1, 0, True, with_meta=True, counters=counters)]
    assert sorted(d[0] for d in docs) == [4, 7]
    assert counters == {"images": 1}, "only rows with a nonempty images list are skipped"


def test_overlong_band_drops_are_counted(tmp_path):
    path = tmp_path / "selfgen-00.jsonl"
    path.write_text("".join(json.dumps({"input_ids": [n] * n}) + "\n" for n in (5, 50)))
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0, "max_tokens": 10}]
    counters = {}
    docs = list(_token_docs(src[0], None, 0, 1, 0, True, counters=counters))
    assert [len(d) for d in docs] == [6]  # 5 tokens + EOS
    assert counters.get("overlong") == 1


def test_jsonl_rows_shuffle_globally_within_a_buffer(tmp_path):
    from tg.data import _rows

    path = tmp_path / "selfgen-00.jsonl"
    n = 300
    path.write_text("".join(json.dumps({"input_ids": [i + 1], "id": str(i)}) + "\n" for i in range(n)))
    src = {"type": "jsonl", "path": str(path), "shuffle_buffer": 50}
    got = [r["id"] for r in _rows(src, 0, 1, 7, False)]
    assert sorted(got, key=int) == [str(i) for i in range(n)], "the buffer must not drop rows"
    assert got != [str(i) for i in range(n)], "rows must leave the buffer in shuffled order"
    # a small buffer still yields every row exactly once
    src2 = {**src, "shuffle_buffer": 3}
    got2 = [r["id"] for r in _rows(src2, 0, 1, 7, False)]
    assert sorted(got2, key=int) == [str(i) for i in range(n)]
    # holdout streams stay in file order
    assert [r["id"] for r in _rows(src, 0, 1, 7, True)] == [str(i) for i in range(n)]


def test_cursor_continues_mid_file_without_repeats(tmp_path):
    from tg.data import _rows

    path = tmp_path / "selfgen-00.jsonl"
    n = 120
    path.write_text("".join(json.dumps({"input_ids": [i + 1], "id": str(i)}) + "\n" for i in range(n)))
    src = {"type": "jsonl", "path": str(path), "shuffle_buffer": 20}
    cursor = {}
    it = _rows(src, 0, 1, 3, False, cursor=cursor)
    first = [next(it)["id"] for _ in range(30)]
    del it  # simulate a stop mid-epoch; the cursor keeps the consumed lines
    assert cursor and sum(cursor.values()) >= 30
    rest = [r["id"] for r in _rows(src, 0, 1, 3, False, cursor=cursor)]
    assert not (set(first) & set(rest)), "resumed rows must not repeat before the epoch ends"
    assert set(first) | set(rest) <= {str(i) for i in range(n)}
    assert cursor == {"_epoch": 1}, "the cursor marks the finished epoch"
    again = [r["id"] for r in _rows(src, 0, 1, 3, False, cursor=cursor)]
    assert sorted(again, key=int) == [str(i) for i in range(n)], "a different epoch restarts at line 1"
    assert cursor == {"_epoch": 1}


def test_packed_batches_cursor_and_counters(tmp_path):
    path = tmp_path / "selfgen-00.jsonl"
    n = 60
    path.write_text("".join(json.dumps({"input_ids": [i + 1] * 5, "id": str(i)}) + "\n" for i in range(n)))
    src = [{"type": "jsonl", "path": str(path), "weight": 1.0, "shuffle_buffer": 10}]
    cursor, counters = {}, {"images": 0}
    first = [int(b[0][0, 0]) for b in packed_batches(src, None, seq_len=8, batch_size=1, max_batches=3,
                                                  positions=True, return_mask=True,
                                                  cursor=cursor, counters=counters)]
    assert len(first) == 3 and cursor and "0" in cursor
    rest = [int(b[0][0, 0]) for b in packed_batches(src, None, seq_len=8, batch_size=1, max_batches=5,
                                                positions=True, return_mask=True, cursor=cursor)]
    assert not (set(first) & set(rest)), "a resumed stream must not repeat documents"
    assert set(first) | set(rest) <= set(range(1, n + 1))
    assert "0" in cursor and any(k != "_epoch" for k in cursor["0"]), "mid-epoch cursor tracks lines per file"

