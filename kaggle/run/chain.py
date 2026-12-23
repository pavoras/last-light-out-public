"""Stage ``chain``: commands of the repository one after another on the visit series of earlier runs.

Started by kernel.py. The attached outputs of stage ``series`` must hold every file of the list; they are unpacked
into the folder {chain} (m1, j2). At most one output of an earlier run of this stage may be attached: its folders
{table} and {results} are taken over, and the commands go on where they stopped. A folder ``table`` among the
inputs (made elsewhere: values of the archive) is put into {table} as well; it must not replace a file. Each command is a list of a
script and its arguments, in which {chain}, {table}, {results} and {run} (the inputs in run.bin) are replaced. A
command with ``--workers`` above 1 must come after one of the same program and step without it that writes into
{warm}, a folder that is thrown away: there one process compiles the functions, for a single file. The
first command that fails ends the run. {table} and {results} are packed in any case and listed with their
sha256 in report.json; ``complete`` there says whether all commands ended with return code 0.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import series as S  # noqa: E402

import s2_batch as B  # noqa: E402

FORMAT = "llo-kaggle-chain/1"
KEPT = ("table", "results")
CLOSED = ("reveal",)            # opened only at home, by hand


def fill(command, places) -> list[str]:
    """A command with its folders; only programs in scripts/ and none that opens a closed list."""
    if not command[0].startswith("scripts/") or ".." in command[0] or not (C.ROOT / command[0]).is_file():
        raise ValueError(f"{command[0]} is not a program of the repository")
    if set(command) & set(CLOSED):
        raise ValueError("a closed list is not opened here")
    out = []
    for word in command:
        for name, path in places.items():
            word = word.replace("{" + name + "}", str(path))
        out.append(word)
    return out


def check_commands(commands) -> None:
    """Every command is allowed, and compiled by one process before several use it."""
    warm = set()
    for c in commands:
        fill(c, {})
        step = (c[0], c[1] if len(c) > 1 and not c[1].startswith("-") else "")
        several = any(w.startswith("--workers=") for w in c) or "--workers" in c and c[c.index("--workers") + 1] != "1"
        if several and step not in warm:
            raise ValueError(f"{' '.join(step)}: no command with one process and {{warm}} before it")
        if not several and any("{warm}" in w for w in c):
            warm.add(step)


def take_table(given, table) -> int:
    """Copy the files of an input folder to {table}; one that is there already is refused. Number of files."""
    files = [p for p in Path(given).rglob("*") if p.is_file()] if Path(given).is_dir() else []
    there = [p for p in files if (table / p.relative_to(given)).exists()]
    if there:
        raise SystemExit(f"{len(there)} files of the input are in the table already, first {there[0].name}")
    for p in files:
        to = table / p.relative_to(given)
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, to)
    return len(files)


def take_series(cfg, chain) -> None:
    """Visit series of all files of the list, from the attached outputs, each compared with its report."""
    want = {S.stem_of(i): i for i in S.read_manifest(Path(cfg["run"]) / "manifest.csv", cfg["role"])}
    if cfg["only"]:
        want = {s: want[s] for s in cfg["only"]}
    got, codes = {}, set()
    for folder, doc in C.reports(cfg["input"], "series"):
        if doc["bin"]["m1"] != cfg["bin"]["m1"] or doc["bin"]["cut_cells.csv"] != cfg["bin"]["cut_cells.csv"]:
            raise SystemExit("series with other settings")
        codes.add(doc["code_sha256"])
        for stem, rec in doc["files"].items():
            if stem in got or stem in want and rec["md5"] != want[stem]["md5"]:
                raise SystemExit(f"{stem} is attached twice, or was made from another file")
            got[stem] = rec
        for name, info in doc["tars"].items():
            C.unpack(folder / name, info, chain / "j2")
    if len(codes) != 1 or set(want) - set(got):
        raise SystemExit(f"{len(set(want) - set(got))} files without series, {len(codes)} states of their code")
    for stem, rec in got.items():
        st = B.read_stamp(chain / "j2" / B.stamp_name(stem, "J2"))
        if st["content_sha256"] != rec["stamp_sha256"]:
            raise SystemExit(f"{stem}: stamp differs from the report")
        B.verify_files(chain / "j2", st["files"], stem)
    shutil.copytree(Path(cfg["run"]) / "m1", chain / "m1")
    C.say(f"series of {len(got)} files")


def run_command(args, seconds) -> int:
    """Return code of a program; with all its processes ended after ``seconds`` (code -1)."""
    p = subprocess.Popen([sys.executable, *args], cwd=C.ROOT, start_new_session=os.name != "nt")
    try:
        return p.wait(timeout=max(1.0, seconds))
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            p.kill()
        else:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        return -1


def main(cfg) -> int:
    os.chdir(cfg["scratch"])
    scratch, out = Path(cfg["scratch"]), Path(cfg["output"])
    places = {"chain": scratch / "chain", "table": scratch / "table", "results": scratch / "results", "warm": scratch / "warm", "run": cfg["run"]}
    check_commands(cfg["commands"])
    commands = [fill(c, places) for c in cfg["commands"]]
    before = C.reports(cfg["input"], "chain")
    if len(before) > 1:
        raise SystemExit("more than one earlier output of this stage")
    for k in ("chain", "warm", *KEPT):
        places[k].mkdir()
    for folder, doc in before:
        for name, info in doc["tars"].items():
            C.unpack(folder / name, info, scratch)
        C.say(f"folders of the earlier run at commit {doc['commit'][:12]}")
    n = take_table(Path(cfg["run"]) / "table", places["table"])
    if n:
        C.say(f"{n} files put into the table")
    take_series(cfg, places["chain"])
    report = {"format": FORMAT, "commit": cfg["commit"], "bin": cfg["bin"], "bin_sha256": cfg["bin_sha256"], "tars": {},
              "machine": C.machine(), "commands": [], "failed": {}, "crashed": [], "stopped": None, "complete": False}
    for given, args in zip(cfg["commands"], commands):
        left = cfg["started"] + cfg["stop_h"] * 3600 - time.time()
        if left < 60:
            report["stopped"] = "time"
            break
        C.say("start: " + " ".join(given))
        t0 = time.time()
        code = run_command(args, left)
        report["commands"].append({"command": given, "code": code, "seconds": round(time.time() - t0, 1)})
        C.say(f"code {code}, {time.time() - t0:.0f} s")
        if code:
            report["stopped"] = "time" if code == -1 else "failed"
            report["failed"][" ".join(given)] = code
            if code not in (-1, 1, 2):
                report["crashed"].append(" ".join(given))
            break
    report["complete"] = len(report["commands"]) == len(commands) and not report["failed"]
    for k in KEPT:
        files = {p.relative_to(scratch).as_posix(): p for p in places[k].rglob("*") if p.is_file()}
        if files:
            report["tars"][f"{k}.tar"] = C.pack(out / f"{k}.tar", files)
    C.write_json(out / C.REPORT, report)
    C.say(f"end: complete={report['complete']} commands={len(report['commands'])}/{len(commands)} stopped={report['stopped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(C.read_json(sys.argv[1])))
