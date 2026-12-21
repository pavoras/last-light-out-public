"""Bound input loader for trusted pool entry points."""

from pathlib import Path

from .protocol import PoolError, plain_path, require, validate_data


class InputDataError(PoolError):
    """A job-level input integrity or hold-out error."""


def load_shard(path, columns=None):
    """Use the project's locked reader and reject any shard with held-out rows."""
    from lastlightout.f3 import DataError, HoldoutViolation, check_no_holdout, read_drop_holdout
    try:
        result = read_drop_holdout(str(path), columns=columns)
        if result.n_held_out:
            raise InputDataError("pool shard contains held-out rows")
        check_no_holdout(result.kept)
        return result.kept
    except InputDataError:
        raise
    except (DataError, HoldoutViolation, ValueError, TypeError) as exc:
        raise InputDataError("pool shard failed the locked loader") from exc


class Inputs:
    """Only indexed, validated shards are exposed to an entry function."""

    def __init__(self, cache_root, data):
        if data is not None:
            validate_data(data)
        self._root = Path(cache_root)
        self._shards = tuple(item["sha256"] for item in data["shards"]) if data else ()

    def __len__(self):
        return len(self._shards)

    def read(self, index, columns=None):
        require(type(index) is int and 0 <= index < len(self), "invalid input shard index")
        path = self._root / (self._shards[index] + ".parquet")
        plain_path(path)
        return load_shard(path, columns=columns)
