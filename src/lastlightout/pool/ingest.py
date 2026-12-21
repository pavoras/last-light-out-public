"""Orchestrator-side creation of immutable, hold-out-filtered pool versions."""

import os
import shutil
import uuid
from pathlib import Path

from .protocol import hash_file, identifier, number, require, validate_data, write_json


def ingest_data(storage, version, sources, max_bytes):
    """Filter each local Parquet source before writing a content-addressed shard."""
    identifier(version)
    number(max_bytes, 1, integer=True)
    require(len(sources) > 0, "at least one source shard required")
    from lastlightout.f3 import check_no_holdout, read_drop_holdout
    import pyarrow.parquet as pq

    data_root = Path(storage) / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    destination = data_root / version
    require(not destination.exists(), "data version already exists")
    temporary = data_root / (".pending-" + uuid.uuid4().hex)
    temporary.mkdir()
    shards = {}
    total = 0
    try:
        for index, source in enumerate(sources):
            result = read_drop_holdout(str(source))
            check_no_holdout(result.kept)
            if not result.kept.num_rows:
                continue
            path = temporary / f"shard-{index}.parquet"
            pq.write_table(result.kept, path)
            with open(path, "r+b") as stream:
                os.fsync(stream.fileno())
            checksum = hash_file(path)
            size = path.stat().st_size
            require(checksum not in shards, "duplicate ingested shard")
            total += size
            require(total <= max_bytes, "data version exceeds size cap")
            path.rename(temporary / (checksum + ".parquet"))
            shards[checksum] = {"sha256": checksum, "size": size, "held_out_rows": 0}
        manifest = {"version": version, "max_bytes": max_bytes, "shards": list(shards.values())}
        validate_data(manifest)
        write_json(temporary / "manifest.json", manifest)
        temporary.rename(destination)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
