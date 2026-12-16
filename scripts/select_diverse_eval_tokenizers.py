"""Pick a diverse subset of the held-out ("test") tokenizers for the probes.

Diversity = vocab Jaccard distance. Greedy farthest-point: start from the tokenizer
with the largest mean distance to all others, then repeatedly add the one whose
minimum distance to the chosen set is largest. Prints the chosen ids plus a
`--eval_tokenizer_ids` line.

Filters: `--min-vocab` (default 10000) and `--exclude`.
"""
import json
import tyro
import numpy as np
from tokenizers import Tokenizer
from int.utils import get_dataset, TOKENIZER_META_COLUMNS


def vocab_of(row) -> set[str]:
    t = {k: json.loads(v) if v is not None else None
         for k, v in row.items() if k not in TOKENIZER_META_COLUMNS}
    model = t.get("model")
    if isinstance(model, dict) and model.get("dropout"):
        model["dropout"] = None
    return set(Tokenizer.from_str(json.dumps(t)).get_vocab().keys())


def main(
    tokenizers_dataset: str = "benjamin/tokenizers_top1000_dedup_v2",
    split: str = "test",
    n: int = 10,
    min_vocab: int = 10_000,
    exclude: tuple[int, ...] = (),
):
    """`min_vocab` drops toy / domain vocabularies (sub-10k: chemberta, the *-1M nano LMs);
    `exclude` is a manual override."""
    ds = get_dataset(tokenizers_dataset, split)
    rows = [(int(r["tokenizer_id"]), r["tokenizer_name"], vocab_of(r)) for r in ds]
    rows = [r for r in rows if len(r[2]) >= min_vocab and r[0] not in exclude]
    ids = [r[0] for r in rows]
    names = [r[1] for r in rows]
    vocabs = [r[2] for r in rows]
    m = len(vocabs)
    dist = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            inter = len(vocabs[i] & vocabs[j])
            union = len(vocabs[i]) + len(vocabs[j]) - inter
            dist[i, j] = dist[j, i] = 1 - inter / union

    chosen = [int(dist.mean(1).argmax())]
    while len(chosen) < n:
        mind = dist[:, chosen].min(1)
        mind[chosen] = -1
        chosen.append(int(mind.argmax()))

    print(f"{'id':>5} {'vocab':>7} {'min_d_to_chosen':>16} {'nearest':>8}  name")
    for c in chosen:
        others = [o for o in chosen if o != c]
        near = others[int(dist[c, others].argmin())]
        print(f"{ids[c]:>5} {len(vocabs[c]):>7} {dist[c, others].min():>16.3f} "
              f"{ids[near]:>8}  {names[c]}")
    print("\nfor contrast, first n ids:")
    for c in range(n):
        print(f"{ids[c]:>5} {len(vocabs[c]):>7} {dist[c, :n][np.arange(n) != c].min():>16.3f} "
              f"{'':>8}  {names[c]}")
    print("\n--eval_tokenizer_ids " + " ".join(str(ids[c]) for c in sorted(chosen)))


if __name__ == "__main__":
    tyro.cli(main)
