import pytest

from lastlightout.pool import cache
from lastlightout.pool.inputs import Inputs, InputDataError
from lastlightout.pool.protocol import PoolError, hash_file, write_json


def version(tmp_path, name, cells):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from lastlightout.holdout import CELL_SHIFT

    data = tmp_path / "share" / "data" / name
    data.mkdir(parents=True)
    shard = data / "temporary.parquet"
    pq.write_table(pa.table({"source_id": [cell * CELL_SHIFT for cell in cells]}), shard)
    sha = hash_file(shard)
    target = data / (sha + ".parquet")
    shard.rename(target)
    manifest = {"version": name, "max_bytes": 1000000,
                "shards": [{"sha256": sha, "size": target.stat().st_size}]}
    write_json(data / "manifest.json", manifest)
    return manifest, target


def test_cache_verifies_once_per_version(tmp_path, monkeypatch):
    from lastlightout.holdout import cell_is_held_out

    cell = next(cell for cell in range(100) if not cell_is_held_out(cell))
    data, original = version(tmp_path, "v1", [cell])
    calls = []
    loader = cache.load_shard

    def counted(path, columns=None):
        calls.append(path)
        return loader(path, columns=columns)

    monkeypatch.setattr(cache, "load_shard", counted)
    paths = cache.prepare_cache(tmp_path / "share", tmp_path / "cache", data)
    assert calls == [original]
    original.unlink()
    assert cache.prepare_cache(tmp_path / "share", tmp_path / "cache", data) == paths
    assert len(calls) == 1
    new, _ = version(tmp_path, "v2", [cell])
    assert new["shards"] == data["shards"]
    assert cache.prepare_cache(tmp_path / "share", tmp_path / "cache", new) == paths
    assert calls[-1] == paths[0]
    assert len(calls) == 2


def test_synthetic_heldout_shard_never_copied(tmp_path):
    from lastlightout.holdout import cell_is_held_out

    held_cell = next(cell for cell in range(100) if cell_is_held_out(cell))
    data, _ = version(tmp_path, "v1", [held_cell])
    with pytest.raises(ValueError, match="held-out"):
        cache.prepare_cache(tmp_path / "share", tmp_path / "cache", data)
    assert not list((tmp_path / "cache").glob("*.parquet"))


def test_cache_rejects_bad_hash(tmp_path):
    from lastlightout.holdout import cell_is_held_out

    cell = next(cell for cell in range(100) if not cell_is_held_out(cell))
    data, original = version(tmp_path, "v1", [cell])
    # A valid, non-held-out Parquet with a deliberately incorrect content address.
    old = original.with_name("0" * 64 + ".parquet")
    original.rename(old)
    data["shards"][0]["sha256"] = "0" * 64
    (old.parent / "manifest.json").unlink()
    write_json(old.parent / "manifest.json", data)
    with pytest.raises(PoolError, match="hash mismatch"):
        cache.prepare_cache(tmp_path / "share", tmp_path / "cache", data)
    assert not list((tmp_path / "cache").glob("*.parquet"))


def test_bound_entry_loader_cannot_return_heldout_data(tmp_path, monkeypatch):
    import io
    import json
    import sys
    from lastlightout.pool import entrypoints
    from lastlightout.holdout import cell_is_held_out
    held = next(cell for cell in range(100) if cell_is_held_out(cell))
    safe = next(cell for cell in range(100) if not cell_is_held_out(cell))
    data, original = version(tmp_path, "v1", [safe, held])
    # Simulate a shard that was substituted after the cache's one-time check.
    local = tmp_path / "cache"
    local.mkdir()
    original.rename(local / original.name)
    inputs = Inputs(local, data)
    with pytest.raises(InputDataError, match="held-out"):
        inputs.read(0)
    with pytest.raises(PoolError, match="index"):
        inputs.read(str(local / original.name))
    # The dispatcher exposes only the bound loader to a trusted entry function.
    def try_entry(output, *, inputs):
        inputs.read(0)

    monkeypatch.setattr(entrypoints, "selftest", try_entry)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({
        "entry": "selftest", "args": {}, "output": str(tmp_path),
        "cache_root": str(local), "data": data, "memory_bytes": 1_000_000_000,
    })))
    # Keep pytest's own process limit unchanged on POSIX.
    if entrypoints.os.name != "nt":
        import resource
        monkeypatch.setattr(resource, "setrlimit", lambda *args: None)
    with pytest.raises(InputDataError, match="held-out"):
        entrypoints.main()
