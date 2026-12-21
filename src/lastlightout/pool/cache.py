"""Content-addressed, versioned cache for immutable non-held-out shards."""

import os
import shutil
import stat
import uuid
from pathlib import Path

from .inputs import InputDataError, load_shard
from .protocol import hash_file, plain_path, read_json, require, validate_data, write_json


def prepare_cache(storage, cache, data):
    if data is None:
        return []
    validate_data(data)
    source = Path(storage) / "data" / data["version"]
    plain_path(source)
    plain_path(source / "manifest.json")
    try:
        stored = read_json(source / "manifest.json")
        validate_data(stored)
        require(stored == data, "data manifest mismatch")
    except ValueError as exc:
        raise InputDataError("invalid ingested data manifest") from exc
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "version.json"
    previous = read_json(marker) if marker.exists() else None
    if previous and previous["version"] == data["version"]:
        require(previous == data, "immutable data version changed")
    paths = []
    for shard in data["shards"]:
        name = shard["sha256"] + ".parquet"
        target = cache / name
        already_verified = previous == data and target.exists()
        if already_verified:
            require(plain_path(target).st_size == shard["size"], "cached shard size changed")
        else:
            if target.exists():
                require(stat.S_ISREG(plain_path(target).st_mode)
                        and target.stat().st_size == shard["size"]
                        and hash_file(target) == shard["sha256"], "cached shard corrupt")
                load_shard(target, columns=["source_id"])
            else:
                original = source / name
                info = plain_path(original)
                if not stat.S_ISREG(info.st_mode) or info.st_size != shard["size"]:
                    raise InputDataError("invalid source shard size or type")
                # Check source IDs through the existing loader before copying any bytes.
                load_shard(original, columns=["source_id"])
                temporary = cache / (".pending-" + uuid.uuid4().hex)
                try:
                    with open(original, "rb") as src, open(temporary, "xb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                        dst.flush()
                        os.fsync(dst.fileno())
                    if temporary.stat().st_size != shard["size"] or hash_file(temporary) != shard["sha256"]:
                        raise InputDataError("input hash mismatch")
                    temporary.rename(target)
                finally:
                    temporary.unlink(missing_ok=True)
        paths.append(target)
    if previous != data:
        temporary = cache / (".pending-" + uuid.uuid4().hex)
        try:
            write_json(temporary, data)
            os.replace(temporary, marker)
        finally:
            temporary.unlink(missing_ok=True)
        for path in cache.glob("*.parquet"):
            if path not in paths:
                path.unlink()
    return paths
