#!/usr/bin/env python
"""A multi-worker coordinated map cuts its contiguous worker shards at equal data bytes, not equal rows, and writes
what a single-process run writes: row order, indices and a resumed partial cache included."""

import glob
import os

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict

from halo.data.pipeline.coordinated_map import _row_data_bytes, coordinated_map

_WORKERS = 4

# Eight heavy documents first, then twenty-four light ones: equal rows would give worker 0 every heavy one.
_TEXTS = ["h" * 1000] * 8 + ["l" * 10] * 24


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


def _tagged(batch, indices, rank):
    return {"length": [len(text) for text in batch["text"]], "index": indices, "rank": [rank] * len(indices)}


def _map(dataset, num_proc):
    return coordinated_map(
        dataset, _tagged, desc="tag", num_proc=num_proc, batched=True, batch_size=3, with_indices=True, with_rank=True
    )


def _rows_without_rank(mapped: Dataset) -> pa.Table:
    return mapped.with_format("arrow")[:].drop_columns(["rank"])


def test_worker_shards_hold_equal_bytes_and_the_single_process_rows():
    dataset = Dataset.from_dict({"text": _TEXTS})
    pooled = _map(dataset, _WORKERS)
    assert type(pooled) is Dataset  # the view reaches no caller: its shard bounds would follow the result
    bytes_per_rank = np.bincount(pooled["rank"], weights=pooled["length"], minlength=_WORKERS)
    heaviest_row = max(len(text) for text in _TEXTS)
    assert bytes_per_rank.max() - bytes_per_rank.min() <= heaviest_row, bytes_per_rank
    assert pooled["index"] == list(range(len(_TEXTS)))
    assert _rows_without_rank(pooled) == _rows_without_rank(_map(dataset, 1))


def test_an_indices_mapping_is_weighed_in_its_own_row_order():
    """A selection reverses the rows: the light documents now sit first, so the first worker takes most of them."""
    dataset = Dataset.from_dict({"text": _TEXTS}).select(range(len(_TEXTS) - 1, -1, -1))
    pooled = _map(dataset, _WORKERS)
    rows_per_rank = np.bincount(pooled["rank"], minlength=_WORKERS)
    assert rows_per_rank[0] > len(_TEXTS) // _WORKERS, rows_per_rank
    assert pooled["length"] == [len(text) for text in reversed(_TEXTS)]


def test_a_partly_cached_map_resumes_on_the_same_bounds(tmp_path):
    dataset = Dataset.from_dict({"text": _TEXTS})
    first = _map(dataset, _WORKERS)
    shard_files = sorted(glob.glob(str(tmp_path / "cache-*_of_*.arrow")))
    assert len(shard_files) == _WORKERS
    os.remove(shard_files[1])
    assert _map(dataset, _WORKERS).with_format("arrow")[:] == first.with_format("arrow")[:]


def test_every_split_of_a_dataset_dict_is_balanced_and_an_empty_one_maps():
    splits = DatasetDict({"train": Dataset.from_dict({"text": _TEXTS}), "test": Dataset.from_dict({"text": []})})
    pooled = _map(splits, _WORKERS)
    rows_per_rank = np.bincount(pooled["train"]["rank"], minlength=_WORKERS)
    assert rows_per_rank[0] <= 2, rows_per_rank
    assert len(pooled["test"]) == 0


def test_one_heavy_row_still_leaves_every_worker_a_row():
    """Its bytes alone pass every equal-bytes cut, which would hand all but the last worker no row."""
    texts = ["h" * 1000] + ["l"] * 7
    pooled = _map(Dataset.from_dict({"text": texts}), _WORKERS)
    assert np.bincount(pooled["rank"], minlength=_WORKERS).min() >= 1
    assert _rows_without_rank(pooled) == _rows_without_rank(_map(Dataset.from_dict({"text": texts}), 1))


def test_row_bytes_sum_nested_values_and_skip_nulls():
    messages = pa.array(
        [
            [{"role": "ab", "turn": 1}],
            None,
            [{"role": "abcd", "turn": 2}, {"role": None, "turn": 3}],
            [],
        ],
        type=pa.list_(pa.struct([("role", pa.string()), ("turn", pa.int32())])),
    )
    np.testing.assert_array_equal(_row_data_bytes(messages), [2 + 4, 0, 4 + 4 + 0 + 4, 0])
    np.testing.assert_array_equal(_row_data_bytes(messages.slice(2)), [12, 0])
    tokens = pa.array([[1, 2, 3], None, [4]], type=pa.list_(pa.int32()))
    np.testing.assert_array_equal(_row_data_bytes(tokens), [12, 0, 4])
    np.testing.assert_array_equal(_row_data_bytes(tokens.slice(1)), [0, 4])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
