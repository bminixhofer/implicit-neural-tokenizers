# Data prep

Builds the stores the INT trains on, on a TPU host node: corpus in `/dev/shm`,
uploads with `gcloud storage rsync`. Env overrides (`GCS_ROOT`, `STAGE`, `BUILD`,
`SPLIT`, `DEST`, `NUM_EXAMPLES`, `PY`) are in `common.sh`.

| case | tokenizers | examples | shards | default DEST |
|---|---|---|---|---|
| 10   | top-10   | 4,000   | 1  | `$GCS_ROOT/prep_tok10` |
| 100  | top-100  | 40,000  | 4  | `$GCS_ROOT/prep_tok100` |
| 1000 | all 1000 | 400,000 | 16 | `$GCS_ROOT/prep_tok1000` |

Tokenizer subsets are the first n rows of the likes-sorted
`benjamin/tokenizers_top1000_dedup_v2` (built by `scripts/upload_top_tokenizers.py`).
`SPLIT=test` builds the held-out store (test ids continue at 1000; 10k examples,
1 shard, `_eval` suffix on DEST).

```bash
# 1. Corpus (once, tokenizer-count independent)
./prepare_text.sh
./prepare_words.sh

# 2. On each build node: stage inputs into /dev/shm
./stage_inputs.sh

# 3. Vocab + tokfun per case (same tokenizer count for both)
./prepare_vocab.sh 100
./prepare_tokfun.sh 100 0 1 2 3            # or split shards across nodes:
./prepare_tokfun.sh 1000 0 1 2 3           #   node A
./prepare_tokfun.sh 1000 4 5 6 7           #   node B, etc.
```

Training takes `--vocab_data_dir=DEST/vocab` and the comma-separated
`--tokfun_data_dir=DEST/tokfun_shard0,...`. A tokfun shard holds one full trie set
in RAM (~58 GB at 100 tokenizers), so shards run sequentially per node.
