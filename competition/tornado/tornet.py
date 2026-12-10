"""TorNet samples from the jakeryderv/tornet parquet mirror: the catalog, and each sample's lowest-sweep, last-frame
reflectivity, radial velocity and range-folding mask.

The mirror holds the official release (Zenodo, CC BY 4.0) row for row: the same 203,133 files and train/test split,
and arrays equal to the NetCDF originals. A sample's label is its last frame's, which equals `category == "TOR"`.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "jakeryderv/tornet"
REVISION = "a48b6534f7c2275cbb2430738ae788a219abf895"
META = (
    "filename",
    "partition",
    "category",
    "label",
    "episode_id",
    "event_id",
    "ef_number",
    "az_lower",
    "az_upper",
    "rng_lower",
    "rng_upper",
)
ARRAYS = ("DBZ", "VEL", "range_folded_mask")
SHAPE = (4, 120, 240, 2)  # frames, azimuths, range gates, sweeps


@dataclass(frozen=True)
class Sample:
    filename: str
    category: str  # TOR, WRN (warned, no tornado) or NUL (random storm)
    label: int  # 1 for a tornado in the last frame
    episode_id: int
    event_id: int
    az_lower: float  # degrees clockwise from north, first and last azimuth centre
    az_upper: float
    rng_lower: float  # metres, first and last range-gate centre
    rng_upper: float
    dbz: np.ndarray  # (120, 240) float32, NaN where no data
    vel: np.ndarray
    folded: np.ndarray  # (120, 240) bool


def _download(path: str) -> str:
    return hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION)


def shard_paths(split: str) -> dict[tuple[int, int], str]:
    """Repo path of every data shard of `split`, keyed by (year, shard index) as the catalog names them."""
    paths = {}
    for path in HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION):
        parts = path.split("/")
        if len(parts) == 4 and parts[:2] == ["data", split] and path.endswith(".parquet"):
            paths[(int(parts[2]), int(parts[3].split("-")[1]))] = path
    return paths


def read_catalog() -> dict[str, list]:
    """The mirror's catalog as columns: filename, partition, category, label, episode_id, event_id, shard, ..."""
    return pq.read_table(_download("catalog.parquet")).to_pydict()


def _last_frame_lowest_sweep(column) -> np.ndarray:
    """(rows, 120, 240) float32 from a column of fixed (4, 120, 240, 2) nested lists, without a Python-object copy."""
    flat = column.combine_chunks() if hasattr(column, "combine_chunks") else column
    for _ in range(len(SHAPE)):
        flat = flat.flatten()
    values = np.asarray(flat.to_numpy(zero_copy_only=False)).reshape(-1, *SHAPE)
    return values[:, -1, :, :, 0].astype(np.float32)


def read_shard(path: str, wanted: set[str] | None = None) -> Iterator[Sample]:
    """The samples of one data shard (a repo path such as data/test/2013/part-00000-of-00003.parquet), row group by
    row group; with `wanted`, only those filenames."""
    pf = pq.ParquetFile(_download(path))
    for group in range(pf.metadata.num_row_groups):
        names = pf.read_row_group(group, columns=["filename"]).column("filename").to_pylist()
        if wanted is not None and wanted.isdisjoint(names):
            continue
        table = pf.read_row_group(group, columns=[*META, *ARRAYS])
        meta = table.select(list(META)).to_pydict()
        dbz, vel = (_last_frame_lowest_sweep(table.column(c)) for c in ("DBZ", "VEL"))
        folded = _last_frame_lowest_sweep(table.column("range_folded_mask")) > 0
        for i, name in enumerate(meta["filename"]):
            if wanted is not None and name not in wanted:
                continue
            yield Sample(
                filename=name,
                category=meta["category"][i],
                label=int(meta["label"][i]),
                episode_id=int(meta["episode_id"][i]),
                event_id=int(meta["event_id"][i]),
                az_lower=float(meta["az_lower"][i]),
                az_upper=float(meta["az_upper"][i]),
                rng_lower=float(meta["rng_lower"][i]),
                rng_upper=float(meta["rng_upper"][i]),
                dbz=dbz[i],
                vel=vel[i],
                folded=folded[i],
            )
