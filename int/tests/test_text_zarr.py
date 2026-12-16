import importlib.util
import io
import types
from multiprocessing.pool import ThreadPool
from pathlib import Path
import sys

import numpy as np
import pytest

from int.dataset import (
    MixedMultilingualTextDataset,
    MultilingualTextDataset,
    load_text_metadata,
    normalize_text_data_mix,
)


MODULE_PATH = Path(__file__).parents[2] / "scripts" / "prepare_text_zarr.py"
SPEC = importlib.util.spec_from_file_location("pzett_prepare_data_zarr", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
prepare_data = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prepare_data
SPEC.loader.exec_module(prepare_data)


def test_split_utf8_chunks_preserves_boundaries_and_drops_tail():
    chunks, dropped = prepare_data.split_utf8_chunks("abcéxyz", chunk_bytes=4)

    assert chunks == ["abc", "éxy"]
    assert [len(chunk.encode("utf-8")) for chunk in chunks] == [3, 4]
    assert dropped == 1


def test_iter_language_chunks_streams_without_jsonl(monkeypatch):
    class FakeColumn:
        def to_pylist(self):
            return ["abcdX", "ééé"]

    class FakeBatch:
        def column(self, name):
            assert name == "text"
            return FakeColumn()

    class FakeParquetFile:
        def __init__(self, fh):
            pass

        def iter_batches(self, batch_size, columns):
            assert batch_size == 8
            assert columns == ["text"]
            yield FakeBatch()

    class FakeFs:
        def open(self, path, mode):
            assert path == "datasets/repo/data.parquet"
            assert mode == "rb"
            return io.BytesIO()

    monkeypatch.setattr(prepare_data.pq, "ParquetFile", FakeParquetFile)
    stats = {
        "n_docs": 0,
        "n_chunks": 0,
        "downloaded_bytes": 0,
        "retained_bytes": 0,
        "dropped_tail_bytes": 0,
    }

    chunks = list(prepare_data.iter_language_chunks(
        FakeFs(), "repo", "lang", [("data.parquet", 1)], "text",
        target_chunks=2, chunk_bytes=4, parquet_batch_size=8, stats=stats,
    ))

    assert chunks == ["abcd", "éé"]
    assert stats == {
        "n_docs": 2,
        "n_chunks": 2,
        "downloaded_bytes": 11,
        "retained_bytes": 8,
        "dropped_tail_bytes": 3,
    }


def test_iter_language_chunks_stops_exactly_at_target(monkeypatch):
    class FakeColumn:
        def to_pylist(self):
            # First document alone yields three full chunks.
            return ["aaaabbbbcccc", "dddd"]

    class FakeBatch:
        def column(self, name):
            return FakeColumn()

    class FakeParquetFile:
        def __init__(self, fh):
            pass

        def iter_batches(self, batch_size, columns):
            yield FakeBatch()

    class FakeFs:
        def open(self, path, mode):
            return io.BytesIO()

    monkeypatch.setattr(prepare_data.pq, "ParquetFile", FakeParquetFile)
    stats = {k: 0 for k in
             ("n_docs", "n_chunks", "downloaded_bytes", "retained_bytes", "dropped_tail_bytes")}

    chunks = list(prepare_data.iter_language_chunks(
        FakeFs(), "repo", "lang", [("data.parquet", 1)], "text",
        target_chunks=2, chunk_bytes=4, parquet_batch_size=8, stats=stats,
    ))

    # Stops mid-document at exactly target_chunks, never touching the 2nd doc.
    assert chunks == ["aaaa", "bbbb"]
    assert stats["n_chunks"] == 2
    assert stats["n_docs"] == 1


@pytest.mark.parametrize("target_chunks", [3, 7, 100])
def test_iter_language_chunks_identical_under_eager_mapper(monkeypatch, target_chunks):
    """A pool mapper must not change one chunk or one counter.

    The pool is eager -- it cleans a whole parquet batch, including documents past
    the point the serial run stops on -- so this pins that the surplus is discarded
    rather than counted or emitted.
    """
    docs = ["aaaabbbbcc", "ddddeeee", None, "ffffgggghhhh", "ii", "jjjjkkkk", "llll"]

    class FakeBatch:
        def __init__(self, rows):
            self.rows = rows

        def column(self, name):
            return types.SimpleNamespace(to_pylist=lambda: self.rows)

    class FakeParquetFile:
        def __init__(self, fh):
            pass

        def iter_batches(self, batch_size, columns):
            for start in range(0, len(docs), batch_size):
                yield FakeBatch(docs[start:start + batch_size])

    class FakeFs:
        def open(self, path, mode):
            return io.BytesIO()

    monkeypatch.setattr(prepare_data.pq, "ParquetFile", FakeParquetFile)

    def run(mapper):
        stats = {k: 0 for k in
                 ("n_docs", "n_chunks", "downloaded_bytes", "retained_bytes",
                  "dropped_tail_bytes")}
        chunks = list(prepare_data.iter_language_chunks(
            FakeFs(), "repo", "lang", [("a.parquet", 1)], "text",
            target_chunks=target_chunks, chunk_bytes=4, parquet_batch_size=3,
            stats=stats, mapper=mapper,
        ))
        return chunks, stats

    serial_chunks, serial_stats = run(map)
    with ThreadPool(4) as pool:
        pooled_chunks, pooled_stats = run(pool.map)

    assert pooled_chunks == serial_chunks
    assert pooled_stats == serial_stats
    assert serial_stats["n_chunks"] == min(target_chunks, len(serial_chunks))


def test_bytes_to_chunks_rounds_to_nearest_row():
    assert prepare_data.bytes_to_chunks(8192, 4096) == 2
    assert prepare_data.bytes_to_chunks(10000, 4096) == 2  # 2.44 -> 2
    assert prepare_data.bytes_to_chunks(11000, 4096) == 3  # 2.69 -> 3
    assert prepare_data.bytes_to_chunks(2047, 4096) == 0   # rounds away


def _write_store(path: Path):
    root = prepare_data._create_text_store(
        path, n_rows=4, chunk_bytes=4, embedding_dim=2, chunk_rows=2,
    )
    prepare_data._write_text_rows(
        root, 0,
        ["abc", "é", "wxyz"],
        np.asarray([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
        language_ids=[0, 0, 0],
        chunk_bytes=4,
    )
    prepare_data._write_text_rows(
        root, 3,
        ["rust"],
        np.asarray([[7, 8]], dtype=np.float32),
        language_ids=[1],
        chunk_bytes=4,
    )
    root.attrs.update({
        "format_version": 1,
        "chunk_bytes": 4,
        "embedding_dim": 2,
        "languages": ["text", "code"],
        "shuffle_seed": 7,
    })
    return root


def test_store_keeps_configured_chunk_rows_independent_of_n_rows(tmp_path):
    root = prepare_data._create_text_store(
        tmp_path / "text.zarr", n_rows=5, chunk_bytes=4, embedding_dim=2, chunk_rows=128,
    )

    assert root["text_bytes"].chunks == (128, 4)
    assert root["text_len"].chunks == (128,)
    assert root["embedding"].chunks == (128, 2)
    assert root["language_id"].chunks == (128,)


def test_zarr_text_loader_decodes_batched_rows(tmp_path):
    _write_store(tmp_path / "text.zarr")

    dataset = MultilingualTextDataset(str(tmp_path), embedding_dim=2, verbose=False)
    batch = dataset.get_batch(np.asarray([3, 1]))

    assert len(dataset) == 4
    assert dataset.chunk_bytes == 4
    assert batch["text"] == ["rust", "é"]
    np.testing.assert_array_equal(batch["embedding"], [[7, 8], [3, 4]])
    np.testing.assert_array_equal(batch["lang_code"], [[False, True], [True, False]])


def test_write_text_rows_accepts_mixed_language_batch(tmp_path):
    root = prepare_data._create_text_store(
        tmp_path / "text.zarr", n_rows=2, chunk_bytes=4, embedding_dim=2, chunk_rows=2,
    )
    prepare_data._write_text_rows(
        root, 0,
        ["abc", "rust"],
        np.asarray([[1, 2], [3, 4]], dtype=np.float32),
        language_ids=[0, 1],
        chunk_bytes=4,
    )

    np.testing.assert_array_equal(root["language_id"][:], [0, 1])


def test_mixed_text_dataset_samples_from_multiple_stores(tmp_path):
    store_a = tmp_path / "a.zarr"
    root_a = prepare_data._create_text_store(
        store_a, n_rows=2, chunk_bytes=4, embedding_dim=2, chunk_rows=2,
    )
    prepare_data._write_text_rows(
        root_a, 0,
        ["aaaa", "aaab"],
        np.asarray([[1, 1], [1, 2]], dtype=np.float32),
        language_ids=[0, 0],
        chunk_bytes=4,
    )
    root_a.attrs.update({
        "format_version": 1,
        "chunk_bytes": 4,
        "embedding_dim": 2,
        "languages": ["eng_Latn"],
        "language_rows": {"eng_Latn": 2},
    })

    store_b = tmp_path / "b.zarr"
    root_b = prepare_data._create_text_store(
        store_b, n_rows=2, chunk_bytes=4, embedding_dim=2, chunk_rows=2,
    )
    prepare_data._write_text_rows(
        root_b, 0,
        ["bbbb", "bbbc"],
        np.asarray([[2, 1], [2, 2]], dtype=np.float32),
        language_ids=[0, 0],
        chunk_bytes=4,
    )
    root_b.attrs.update({
        "format_version": 1,
        "chunk_bytes": 4,
        "embedding_dim": 2,
        "languages": ["eng_Latn"],
        "language_rows": {"eng_Latn": 2},
    })

    ds = MixedMultilingualTextDataset(
        (str(store_a), str(store_b)),
        embedding_dim=2,
        mix=(0.0, 1.0),
        seed=0,
        verbose=False,
    )
    batch = ds.sample_batch(4)

    assert set(batch["text"]) <= {"bbbb", "bbbc"}
    np.testing.assert_array_equal(batch["source_id"], [1, 1, 1, 1])


def test_mixed_text_dataset_rejects_incompatible_languages(tmp_path):
    store_a = tmp_path / "a.zarr"
    root_a = prepare_data._create_text_store(
        store_a, n_rows=1, chunk_bytes=4, embedding_dim=2, chunk_rows=1,
    )
    root_a.attrs.update({
        "format_version": 1,
        "chunk_bytes": 4,
        "embedding_dim": 2,
        "languages": ["eng_Latn"],
        "language_rows": {"eng_Latn": 1},
    })
    store_b = tmp_path / "b.zarr"
    root_b = prepare_data._create_text_store(
        store_b, n_rows=1, chunk_bytes=4, embedding_dim=2, chunk_rows=1,
    )
    root_b.attrs.update({
        "format_version": 1,
        "chunk_bytes": 4,
        "embedding_dim": 2,
        "languages": ["deu_Latn"],
        "language_rows": {"deu_Latn": 1},
    })

    with pytest.raises(ValueError, match="incompatible languages"):
        MixedMultilingualTextDataset(
            (str(store_a), str(store_b)), embedding_dim=2, verbose=False,
        )


def test_normalize_text_data_mix_validates_shape_and_mass():
    np.testing.assert_allclose(normalize_text_data_mix(2, (1, 3)), [0.25, 0.75])
    with pytest.raises(ValueError, match="2 sources"):
        normalize_text_data_mix(2, (1,))
    with pytest.raises(ValueError, match="positive mass"):
        normalize_text_data_mix(2, (0, 0))


def test_load_text_metadata_rejects_unknown_format(tmp_path):
    import zarr

    root = zarr.open_group(str(tmp_path / "text.zarr"), mode="w")
    root.attrs["format_version"] = 2

    with pytest.raises(ValueError, match="format_version"):
        load_text_metadata(str(tmp_path))
