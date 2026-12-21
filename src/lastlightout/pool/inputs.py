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

    __slots__ = ("_read", "_count")

    def __init__(self, cache_root, data):
        if data is not None:
            validate_data(data)
        root = Path(cache_root)
        shards = tuple(item["sha256"] for item in data["shards"]) if data else ()
        self._count = len(shards)

        def read(index, columns):
            require(type(index) is int and 0 <= index < len(shards), "invalid input shard index")
            path = root / (shards[index] + ".parquet")
            plain_path(path)
            return load_shard(path, columns=columns)

        self._read = read

    def __len__(self):
        return self._count

    def read(self, index, columns=None):
        return self._read(index, columns)
