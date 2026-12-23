import json

import torch

from tg.data import packed_batches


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
