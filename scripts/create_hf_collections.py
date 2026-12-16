#!/usr/bin/env python3
"""Create HuggingFace Hub collections for the INT training tokenizers (10, 100, 1000)
and register the INT models in the main Implicit Neural Tokenizers collection.

All training tokenizers are taken in exact row order from the training dataset
(default: ``benjamin/tokenizers_top1000_dedup_v2``):
  - 10   -> rows 0..9
  - 100  -> rows 0..99
  - 1000 -> rows 0..999 (top 772 like-ordered HF tokenizers + 228 Goldfish)
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from int.utils import get_dataset


DEFAULT_DATASET = "benjamin/tokenizers_top1000_dedup_v2"
DEFAULT_MAIN_COLLECTION = "benjamin/implicit-neural-tokenizers-6b1c2a8a3b73efb7f871b50a"

COLLECTION_SPECS = {
    10: (
        "INT-10 Training Tokenizers",
        "The 10 subword tokenizers used to train Implicit Neural Tokenizer (INT-10).",
    ),
    100: (
        "INT-100 Training Tokenizers",
        "The 100 subword tokenizers used to train Implicit Neural Tokenizer (INT-100).",
    ),
    1000: (
        "INT-1000 Training Tokenizers",
        "The 1,000 subword tokenizers (772 top HF + 228 Goldfish) used to train INT-1000.",
    ),
}


def find_or_create_collection(
    api: HfApi,
    *,
    namespace: str,
    title: str,
    description: str,
    private: bool,
):
    for col in api.list_collections(owner=namespace):
        if col.title == title:
            return api.get_collection(col.slug)
    return api.create_collection(
        title=title,
        namespace=namespace,
        description=description,
        private=private,
        exists_ok=True,
    )


def populate_collection(
    api: HfApi,
    *,
    slug: str,
    repo_ids: list[str],
    item_type: str = "model",
    delay: float = 0.0,
) -> tuple[int, list[tuple[str, str]]]:
    """Add ``repo_ids`` to ``slug`` in order, skipping existing items and logging errors."""
    col = api.get_collection(slug)
    existing = {item.item_id for item in col.items}
    added = 0
    failed: list[tuple[str, str]] = []

    for idx, repo_id in enumerate(repo_ids):
        if repo_id in existing:
            continue
        for attempt in range(4):
            try:
                api.add_collection_item(
                    collection_slug=slug,
                    item_id=repo_id,
                    item_type=item_type,
                    exists_ok=True,
                )
                existing.add(repo_id)
                added += 1
                break
            except HfHubHTTPError as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status == 429 or (status is not None and status >= 500):
                    wait = 2.0 * (2 ** attempt)
                    print(f"  [{idx + 1}/{len(repo_ids)}] rate-limited/5xx ({status}) on {repo_id}, retrying in {wait:.0f}s...", flush=True)
                    time.sleep(wait)
                    continue
                failed.append((repo_id, f"HTTP {status}: {str(e).splitlines()[0][:120]}"))
                break
            except Exception as e:
                failed.append((repo_id, f"{type(e).__name__}: {str(e)[:120]}"))
                break
        if delay > 0:
            time.sleep(delay)
        if (idx + 1) % 50 == 0 or idx + 1 == len(repo_ids):
            print(
                f"  [{slug}] progress {idx + 1}/{len(repo_ids)} "
                f"(present={len(existing)}, newly_added={added}, failed={len(failed)})",
                flush=True,
            )
    return len(existing), failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", type=str, default="benjamin")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--main-collection", type=str, default=DEFAULT_MAIN_COLLECTION)
    parser.add_argument("--models", type=str, nargs="*", default=[])
    parser.add_argument("--public", action="store_true", help="Create public collections (default: private)")
    parser.add_argument("--delay", type=float, default=0.05, help="Pause between API requests in seconds")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    api = HfApi()
    ds = get_dataset(args.dataset, "train")
    all_names = [str(ds[i]["tokenizer_name"]) for i in range(len(ds))]

    summary: dict[str, dict] = {"tokenizer_collections": {}, "main_collection": {}}

    for size in args.sizes:
        title, description = COLLECTION_SPECS[size]
        col = find_or_create_collection(
            api,
            namespace=args.namespace,
            title=title,
            description=description,
            private=not args.public,
        )
        url = f"https://huggingface.co/collections/{col.slug}"
        print(f"Populating {title!r} -> {url} ({size} tokenizers)...", flush=True)
        present, failed = populate_collection(
            api,
            slug=col.slug,
            repo_ids=all_names[:size],
            item_type="model",
            delay=args.delay,
        )
        print(f"Done {title!r}: {present}/{size} present, {len(failed)} failed.", flush=True)
        if failed:
            for rid, err in failed[:15]:
                print(f"  SKIPPED {rid}: {err}")
        summary["tokenizer_collections"][str(size)] = {
            "slug": col.slug,
            "url": url,
            "requested": size,
            "present": present,
            "failed": failed,
        }

    if args.main_collection and (args.models or summary["tokenizer_collections"]):
        print(f"Updating main collection {args.main_collection}...", flush=True)
        main_failed = []
        if args.models:
            _, f_m = populate_collection(
                api, slug=args.main_collection, repo_ids=args.models, item_type="model", delay=args.delay
            )
            main_failed.extend(f_m)
        col_slugs = [info["slug"] for info in summary["tokenizer_collections"].values()]
        if col_slugs:
            _, f_c = populate_collection(
                api, slug=args.main_collection, repo_ids=col_slugs, item_type="collection", delay=args.delay
            )
            main_failed.extend(f_c)
        summary["main_collection"] = {
            "slug": args.main_collection,
            "url": f"https://huggingface.co/collections/{args.main_collection}",
            "failed": main_failed,
        }

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote summary to {args.summary_out}")


if __name__ == "__main__":
    main()
