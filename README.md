# 🌀 Implicit Neural Tokenizers (INTs)

Code and pretrained models for **Implicit Neural Tokenizers**, neural surrogates for subword tokenizers that make the tokenizer trainable end-to-end alongside any LLM.

[![arXiv](https://img.shields.io/badge/arXiv-2612.26601-b31b1b.svg)](https://arxiv.org/abs/2612.26601)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/collections/benjamin/implicit-neural-tokenizers)

![INT tokenizer space and end-to-end results](assets/tokenizer_space.png)

An INT represents a family of subword tokenizers inside one byte-level neural network conditioned on a 64-dimensional tokenizer embedding `e`. From any embedding `e` in this continuous tokenizer space, a single breadth-first search (BFS) over the byte prefix trie reconstructs both a finite vocabulary `F(e)` and a Uni-context-gram tokenization function `G(e)` (along with a predicted text normalizer). Once reconstructed, tokenizing text runs Viterbi decoding over the cached scores without calling the neural network, so a trained INT LLM materializes back into a standard static subword tokenizer at inference time.

## Pretrained models (PyTorch)

To load a trained INT, reconstruct tokenizers, or inspect the embedding space, you only need `torch` and `transformers`.

| Model | Reference tokenizers | Hidden / FFN | Mean ref. vocab F1 | Training tokenizers |
|---|---|---|---|---|
| [`benjamin/int-1000`](https://huggingface.co/benjamin/int-1000) | 1,000 | 768 / 2048 | 94.3 ± 0.2% | [collection](https://huggingface.co/collections/benjamin/int-1000-training-tokenizers-6b1fd2968764a3cd46a8be8d) |
| [`benjamin/int-100`](https://huggingface.co/benjamin/int-100) | 100 | 384 / 1024 | 99.1 ± 0.4% | [collection](https://huggingface.co/collections/benjamin/int-100-training-tokenizers-6b1fd288490f94167f6c8288) |
| [`benjamin/int-10`](https://huggingface.co/benjamin/int-10) | 10 | 192 / 512 | 98.3 ± 0.3% | [collection](https://huggingface.co/collections/benjamin/int-10-training-tokenizers-6b1fd26371bfb89b0621f298) |

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("benjamin/int-1000", trust_remote_code=True)
if torch.cuda.is_available():
    model = model.cuda()

e_gpt2 = model.to_embedding("openai-community/gpt2")
tok = model.from_embedding(e_gpt2)

text = "Implicit Neural Tokenizers make subword tokenizers trainable end-to-end."
ids = tok.encode(text)
print(tok.tokenize(text))
print(tok.decode(ids))

# Interpolate directly in PyTorch or NumPy
e_xlmr = model.to_embedding("BAAI/bge-m3")
tok_mid = model.from_embedding(0.5 * e_gpt2 + 0.5 * e_xlmr)
print(tok_mid.tokenize(text))

# Save the materialized tokenizer to disk (no neural network needed to reload)
tok.save_pretrained("./gpt2_reconstructed")
```

`model.tokenizer_names` lists the reference tokenizers in row order, `model.embeddings` gives the full `(N, 64)` embedding table, and `tok.scores`, `tok.k1`, `tok.k2` expose the reconstructed Uni-context-gram parameters.

## How end-to-end training works

![Subword LLM vs INT LLM](assets/int_method.png)

In joint training (`scripts/train_rl.py`), a Gaussian policy over the tokenizer embedding `e` (starting at the LLM's original tokenizer) samples candidate tokenizers each step. The INT decodes each candidate into a vocabulary and Uni-context-gram tokenization function, a hash Embedding Prediction Hypernetwork (EPHN, `zett/model.py`) predicts input/output embeddings for the changing vocabulary, and the LLM and hypernetwork train by standard backpropagation. The tokenizer policy is updated via natural policy gradient using the log ratio of sequence NLL under the original tokenizer to the sampled tokenizer (plus a compression term for tokenizer transfer).

## Environment and installation

The training and RL stack is written with PyTorch modules executed on JAX/XLA through [`torchax`](https://github.com/google/torchax), paired with a small PyO3 Rust extension (`rust_utils/`) for trie membership, Viterbi/CRF decoding, and ALM alignment. All training runs in the paper were developed and tested on Cloud TPUs (v4). Because execution goes through JAX, the training code is expected to work on GPUs as well (`requirements.gpu.lock` pins a CUDA 12 environment, though GPU runs have not been tested end-to-end; in-loop vLLM generation uses `tpu-inference` on TPU). Standalone INT inference via `int/hf/` runs in plain PyTorch on CPU or GPU and needs none of the forks below.

There is no unpinned `requirements.txt`; exact Python 3.12 environments are pinned in `requirements.lock` (TPU) and `requirements.gpu.lock` (CUDA 12).

**Important:** training, data preparation, and `scripts/eval.py` require a custom fork of Hugging Face `tokenizers` ([`bminixhofer/tokenizers`](https://github.com/bminixhofer/tokenizers) at `88438a382be13957a58dabcb624d51ff2afb9c96`, which exposes `id_to_bytes` and `normalized_bytes`) and a small patch on `torchax` ([`bminixhofer/torchax`](https://github.com/bminixhofer/torchax), branch `v0.0.11-pzett`, adding `tensor.view(dtype)`). Install the `tokenizers` fork last with `--no-deps` so nothing overwrites it with stock `tokenizers`.

To install into a fresh Python 3.12 virtualenv (needs `uv` and a Rust toolchain for `rust_utils` and the `tokenizers` fork):

```bash
# 1. Sync pinned PyPI packages (use requirements.gpu.lock on CUDA 12)
uv venv --python 3.12 && source .venv/bin/activate
uv pip sync requirements.lock --index-strategy unsafe-best-match
uv pip install -e . --no-deps

# 2. Build the local Rust extension
maturin develop --release -m rust_utils/Cargo.toml

# 3. Install pinned git dependencies (--no-deps)
uv pip install --no-deps "git+https://github.com/bminixhofer/torchax.git@a87687c279fecab922ddd2d5cee2a631290553c5"
uv pip install --no-deps "git+https://github.com/EleutherAI/lm-evaluation-harness.git@6632cb788facbbbe9b47a5133bfec6a67aee5ee8"
# TPU generation tasks (GSM-Hard, Code FIM) also use the tpu-inference fork:
# uv pip install --no-deps "git+https://github.com/bminixhofer/tpu-inference.git@f110500e485353805e28ad0ef6642c1ff02ff262"

# 4. Build and install the patched tokenizers fork LAST (do not overwrite with stock tokenizers)
git clone https://github.com/bminixhofer/tokenizers /tmp/tokenizers-fork
git -C /tmp/tokenizers-fork checkout 88438a382be13957a58dabcb624d51ff2afb9c96
maturin build --release -m /tmp/tokenizers-fork/bindings/python/Cargo.toml -o /tmp/tokenizers-wheels
uv pip install --no-deps --force-reinstall /tmp/tokenizers-wheels/tokenizers-*.whl
```

Run the CPU unit test suite to verify the installation:

```bash
JAX_PLATFORMS=cpu pytest int/tests
```

## Reproducing the paper

Runnable scripts for every main-paper pipeline live in `experiments/`, backed by 8 YAML configs in `configs/` (`int_1000.yaml`, `rl_base.yaml`, `rl_llama.yaml`, `rl_cute.yaml`, `rl_gsm_arith.yaml`, `rl_oolong.yaml`, `rl_code_fim.yaml`, `rl_transfer.yaml`). Every script accepts environment overrides (e.g. `DATA_ROOT`, `STORAGE_DIR`, `INT_CHECKPOINT`, `PY`).

### 1. Create the INT pretraining dataset

```bash
./experiments/01_prepare_int_data.sh 1000   # or 10 / 100
```

This runs four stages matching Appendix C of the paper:

1. **Multilingual text corpus (`scripts/prepare_text_zarr.py`):** samples 20 GB of raw UTF-8 text: 20% English (`epfml/FineWeb-HQ`), 70% across 300 languages from `HuggingFaceFW/fineweb-2` (temperature-smoothed at alpha = 0.3), and 10% across 50 programming languages from `bigcode/the-stack-dedup`.
2. **Synthetic word stream (`scripts/prepare_words_zarr.py`):** builds 2 GB of multilingual word streams from Kaikki/Wiktextract, mixed 50/50 with natural text during tokenization-function training so rare words and subwords are well covered.
3. **Tokenizer suite (`scripts/upload_top_tokenizers.py`, optional via `BUILD_TOKENIZERS=1`):** crawls Hugging Face models ordered by likes, filters degenerate tokenizers, deduplicates by canonical JSON and behavioural fingerprint on the corpus, and augments the top 772 with 228 monolingual tokenizers from Goldfish (1,000 train + held-out eval). The 10- and 100-tokenizer suites take the first 10 and 100 rows of the same dataset.
4. **Vocabulary and tokenization-function stores (`scripts/prepare_vocab_zarr.py`, `scripts/prepare_tokfun_zarr.py`):** packs reference trie paths (with off-trie dead states) into `vocab.zarr` and gold tokenizations + candidate pools into 16 shards (`tokfun_shard0..15`, or 1 / 4 shards for 10 / 100 tokenizers). For multi-node TPU data prep, see `scripts/data_prep_tpu/README.md`.

### 2. Pretrain the INT

```bash
./experiments/02_train_int.sh 1000   # or 10 / 100
```

Uses `configs/int_1000.yaml` (12 layers, hidden size 768, FFN 2048, GRU state 64, embedding dim 64, Uni-context-gram context dim 8, 400k steps, Muon on backbone matrices + Adam on embeddings/norms/heads). Passing `10` or `100` scales hidden size, FFN width, and steps proportionally (192/512 for 4k steps and 384/1024 for 40k steps).

To export a trained Orbax checkpoint to the standalone PyTorch Hugging Face format (with forward, BFS, and Viterbi parity checks against JAX):

```bash
python scripts/export_hf_int.py \
    --checkpoint ./checkpoints/int_1000 \
    --output-dir ./hf_int_1000 \
    --repo-id <org/model-name> \
    --verify-jax
```

### 3. Prepare downstream task data

```bash
./experiments/03_prepare_task_data.sh all   # or: cute | gsm_arith | oolong | code_fim | transfer | tokenizers
```

Builds the training Zarrs, exported `lm-evaluation-harness` benchmarks, and fixed-tokenizer baselines for all four end-to-end tasks (Bolmo CUTE character understanding, GSM8K-derived arithmetic / GSM-Hard, 64 KB OOLONG-synth with Thai distractor noise, OpenCoder Python FIM / HumanEval-FIM) and for cross-lingual transfer (FineWeb-2 Greek, Korean, Turkish, Hebrew plus 128k purpose-trained BPE baselines). Checked-in task YAMLs in `eval_tasks/` default to `STORAGE_DIR=/mnt/disks/persist`; running `03_prepare_task_data.sh` with a custom `STORAGE_DIR` rewrites those parquet paths automatically.

### 4. Fit the initial search covariance

Moving uniformly in the 64-dimensional tokenizer embedding space wastes samples on directions that barely change how a specific task's text is segmented (for instance, directions that only affect scripts absent from the task). To align initial exploration with task segmentation distance (Appendix G), we fit a task-specific covariance matrix `Sigma_0` before RL training:

```bash
# Uses benjamin/int-1000 by default (or override INT_CHECKPOINT=<hf_repo_or_orbax_ckpt>)
./experiments/04_build_init_cov.sh cute qwen3
# For transfer languages, pass the language code as the third argument:
./experiments/04_build_init_cov.sh transfer qwen3 ell_Grek
```

This runs three scripts:
1. `scripts/prepare_chord_archive.py` samples 32 KB of task training text and normalizes it with the reference tokenizer's normalizer.
2. `scripts/cache_pool_bitmaps.py` BFS-decodes all 1,000 reference tokenizers in the INT table and records per-byte token-boundary bitmaps on that 32 KB sample.
3. `scripts/make_init_cov.py` fits ridge regression (`ridge=30`) from embedding offsets within radius 8 of the reference tokenizer to boundary-bitmap differences (`J`), and saves the trace-normalized covariance `Sigma_0 = sigma * (J^T J + 0.01 * a_1 * I)` (where `a_1` is the top eigenvalue of `J^T J`).

Precomputed covariances for all 4 main tasks x 2 models plus all 4 transfer languages are already checked into `configs/es_init_cov/`, so you only need step 4 when adding a new task or using a newly trained INT checkpoint.

### 5. End-to-end task adaptation (Section 4.1, Table 1)

```bash
# Usage: ./experiments/05_train_rl.sh <cute|gsm_arith|oolong|code_fim> <qwen3|llama> [learned|fixed|no_reward|policy_grad] [seed]
# Defaults to INT_CHECKPOINT=benjamin/int-1000 (supports HF repo IDs, local HF exports, and Orbax checkpoints)
./experiments/05_train_rl.sh cute qwen3 learned 1234
./experiments/05_train_rl.sh code_fim llama learned 1234

# Baselines (Table 1 reports 3-seed means over seeds 1234, 1235, 1236)
./experiments/05_train_rl.sh cute qwen3 fixed 1234
./experiments/05_train_rl.sh cute qwen3 no_reward 1234
```

Every run trains for 2,000 steps (full LLM fine-tuning at LR `1e-5`, hash EPHN with Muon/Adam, 16 sampled tokenizers per step). Passing `policy_grad` runs the Appendix J ablation that updates the INT backbone parameters via sampled BFS and sampled CRF.

### 6. Cross-lingual tokenizer transfer (Section 4.2, Figure 3)

```bash
# Usage: ./experiments/06_train_transfer.sh <ell_Grek|kor_Hang|tur_Latn|heb_Hebr> [learned|manual] [seed]
./experiments/06_train_transfer.sh ell_Grek learned 1234
./experiments/06_train_transfer.sh ell_Grek manual 1234
```

Trains Qwen3-1.7B with LoRA (`r=64`, `alpha=32`, LR `1e-4`) via pure Approximate Likelihood Matching (ALM) self-distillation from the unmodified base model. The `learned` arm optimizes the INT embedding with compression weight `2.0`; the `manual` arm swaps in the purpose-trained 128k BPE tokenizer for that language.

### 7. Offline evaluation and swap-back

```bash
# Full 4,000-row OOLONG evaluation at step 2000
./experiments/07_eval.sh ./checkpoints/rl/oolong_qwen3_learned_s1234 2000 oolong_v2_tha2048_n8_s2k_64kb

# Transfer evaluation with the original Qwen3 tokenizer swapped back in
SWAP_TOKENIZER=Qwen/Qwen3-1.7B-Base \
  ./experiments/07_eval.sh ./checkpoints/transfer/transfer_ell_Grek_qwen3_learned_s1234 2000 \
  belebele_ell_Grek global_mmlu_s1000_el include_base_44_greek
```

## Repository layout

| Path | Contents |
|---|---|
| `experiments/` | End-to-end shell scripts reproducing INT data prep, INT pretraining, task data prep, initial covariance fitting, RL adaptation, transfer, and evaluation |
| `configs/` | 8 paper YAML configs (`int_1000`, `rl_base`, `rl_llama`, `rl_cute`, `rl_gsm_arith`, `rl_oolong`, `rl_code_fim`, `rl_transfer`) and precomputed `es_init_cov/*.npz` |
| `int/` | INT model (`model.py`), semi-Markov CRF (`crf.py`, `crf_device.py`, `host_decode.py`), BFS reconstruction (`infer.py`), data loaders, Orbax and HF checkpoint loaders (`checkpoint.py`), and tests (`int/tests/`) |
| `int/hf/` | Standalone PyTorch Hugging Face modeling files (`configuration_int.py`, `modeling_int.py`) |
| `zett/` | Joint RL training on top of an LLM: config (`rl_config.py`), natural policy gradient (`cma.py`), tokenizer sampler (`sampler.py`), hash EPHN (`model.py`), LLM + LoRA (`llm.py`, `lora.py`), ALM/CE losses (`losses.py`), full-INT policy gradient (`pg.py`), bits-per-byte scorer (`bpb_eval.py`), and eval (`evaluation.py`, `vllm_engine.py`) |
| `rust_utils/` | PyO3 Rust extension for trie membership, CRF decoding, and ALM alignment |
| `eval_tasks/` | `lm-evaluation-harness` task YAMLs (CUTE, GSM-Hard, OOLONG, HumanEval-FIM, Global-MMLU, drop-in and in-domain PPL) |
| `scripts/` | Python entry points called by `experiments/`, Hugging Face export (`export_hf_int.py`, `create_hf_collections.py`), and embedding-space probes |

## License

Licensed under the [Apache License 2.0](LICENSE).

## Citation

```
@misc{minixhofer2026implicitneuraltokenizers,
      title={Implicit Neural Tokenizers}, 
      author={Benjamin Minixhofer and Clara Meister and Omer Goldman and Anna Korhonen and Edoardo M. Ponti},
      year={2026},
      eprint={2612.26601},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.26601}, 
}
```
