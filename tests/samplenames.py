"""Names of S1 files for synthetic shards: the readers accept only names of the sample."""
from pathlib import Path, PurePosixPath

_LIST = Path(__file__).resolve().parents[1] / "experiments" / "S1" / "files.txt"
STEMS = sorted(PurePosixPath(p).stem for p in _LIST.read_text(encoding="ascii").split())


def stem(i, k=0):
    return STEMS[10 * i + k]


def shard(i, k=0):
    return stem(i, k) + ".parquet"
