import json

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
