"""Shared by the programs of the Kaggle runs: tar files with hashes, reports, comparison of values."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
REPORT = "report.json"


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, doc) -> None:
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pack(path, files) -> dict:
    """Uncompressed tar of ``files`` {name in the tar: path}; its size and sha256."""
    tmp = Path(f"{path}.tmp")
    with tarfile.open(tmp, "w") as t:
        for name, file in sorted(files.items()):
            t.add(file, arcname=name, recursive=False)
    os.replace(tmp, path)
    return {"bytes": os.path.getsize(path), "sha256": sha256(path), "files": len(files)}


def unpack(path, info, out) -> None:
    """The files of a tar below ``out``, after a check of its sha256."""
    if not Path(path).is_file() or sha256(path) != info["sha256"]:
        raise ValueError(f"{Path(path).name} is missing or differs from the report")
    with tarfile.open(path) as t:
        if sum(m.isfile() for m in t) != info["files"]:
            raise ValueError(f"{Path(path).name} has another number of files")
        t.extractall(out, filter="data")


def reports(folder, stage) -> list[tuple[Path, dict]]:
    """(folder, report) of all attached outputs of a stage."""
    out = []
    for path in sorted(Path(d) / REPORT for d, _, names in os.walk(folder, followlinks=True) if REPORT in names):
        doc = read_json(path)
        if doc.get("format") == f"llo-kaggle-{stage}/1":
            out.append((path.parent, doc))
    return out


def values_sha256(path) -> str:
    """Hash of the values of a series file: names, types and bytes of its columns or arrays, not of the file."""
    import numpy as np
    from lastlightout import sample
    if str(path).endswith(".npz"):
        cols = sample.arrays(path)[0]
    else:
        tab = sample.table(path)
        cols = {k: tab.column(k).to_numpy() for k in tab.column_names}
        if any(tab.column(k).null_count for k in cols):
            raise ValueError("missing values in a series file")
    h = hashlib.sha256()
    for name in sorted(cols):
        a = np.ascontiguousarray(cols[name])
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode() + a.tobytes())
    return h.hexdigest()


def series_values(j2, stem) -> dict:
    """{file: hash of its values} of one archive file in a folder of visit series."""
    files = sorted(p for p in Path(j2).glob(f"{stem}.*") if p.suffix in (".parquet", ".npz"))
    if len(files) != 8:
        raise ValueError(f"{stem}: {len(files)} series files instead of 8")
    return {p.name: values_sha256(p) for p in files}


def machine() -> dict:
    import platform
    import shutil
    import llvmlite
    import numba
    import numpy
    import psutil
    import pyarrow
    return {"python": platform.python_version(), "platform": platform.platform(), "cpus": os.cpu_count(),
            "numba_cpu": llvmlite.binding.get_host_cpu_name(), "ram_bytes": psutil.virtual_memory().total,
            "free_scratch_bytes": shutil.disk_usage(".").free,
            "versions": {m.__name__: m.__version__ for m in (numpy, numba, pyarrow)}}
