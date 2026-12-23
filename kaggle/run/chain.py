"""Stage ``chain``: commands of the repository one after another on the visit series of earlier runs.

Started by kernel.py. The attached outputs of stage ``series`` must hold every file of the list; they are unpacked
into the folder {chain} (m1, j2). At most one output of an earlier run of this stage may be attached: its folders
{table} and {results} are taken over. It must be complete, or have had the same commands, which then go on where they
stopped; its commands and their return codes stand in the new report under ``earlier``. A folder ``table`` among the
inputs (made elsewhere: values of the archive) is put into {table} as well; it must not replace a file, and with
a lock it may hold only what the steps that ask the archive write (``FETCHED``). Each command is a list of a
script and its arguments, in which {chain}, {table}, {results} and {run} (the inputs in run.bin) are replaced. A
command with ``--workers`` above 1 must come after one of the same program and step without it that writes into
{warm}, a folder that is thrown away: there one process compiles the functions, for a single file. The
first command that fails ends the run. {table} and {results} are packed in any case and listed with their
sha256 in report.json; ``complete`` there says whether all commands ended with return code 0.

Only the steps in ``STEPS`` are taken: none of them prints or opens the selected stars or their number. The test files
(role ``test``) and the rehearsal (role ``s1``) need a lock. Then every command must name it with ``--lock``, and the
files with ``--files`` or ``--role``; the programs check it. The series of S1 for the rehearsal are not attached but in
run.bin. With a lock the text of the programs goes to details.txt in the output, and the log shows return codes only.
"""
from __future__ import annotations

import contextlib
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
# program: its steps, and the option that names the files. Whatever opens a list of selected stars, or needs one that is
# open (reveal, losses, the final limit, the inspection), runs only at home, by hand
STEPS = {"scripts/population_table.py": (("catalogue", "stars", "table"), "--files"),
         "scripts/noise_widths.py": (("",), "--files"),
         "scripts/neighbour_cut.py": (("fetch", "table"), "--files"),
         "scripts/run_search.py": (("search", "expected"), "--files"),
         "scripts/s6_completeness.py": (("run",), "--role")}


# folders and files of a table that are made outside the session. Each folder has a run.lock of its own; the other parts of
# a table are bound to the lock by a file that would not be seen to be missing
FETCHED = ("catalogue", "catalogue_manifest.tsv", "neighbours", "neighbours_manifest.tsv")


def step_of(command) -> tuple[str, str]:
    return command[0], command[1] if len(command) > 1 and not command[1].startswith("-") else ""


def values(command, option) -> list[str]:
    """All values given to an option, also as one word with ``=`` or with a shortened name."""
    out = []
    for i, w in enumerate(command):
        name, eq, value = w.partition("=")
        if len(name) > 2 and option.startswith(name):
            out.append(value if eq else "".join(command[i + 1:i + 2]))
    return out


def check_lock(command, role, lock) -> None:
    """A command for test files or the rehearsal names them and the lock of the run; any other command names no lock."""
    given, (_, option) = values(command, "--lock"), STEPS[command[0]]
    files = values(command, option)
    if lock is None:
        if given or set(files) & {"test", "s1", "rehearsal"}:
            raise ValueError("test files and the rehearsal need a run with a lock")
    elif given != [lock] or files != [role if option == "--role" else C.files_option(role)]:
        raise ValueError(f"{' '.join(step_of(command))}: not with the lock and the files of this run")


def compiles_first(program) -> bool:
    """The program itself compiles its functions before it starts other processes (scripts/compiled.py)."""
    return "compiled.start(__name__)" in (C.ROOT / program).read_text(encoding="utf-8")


def fill(command, places) -> list[str]:
    """A command with its folders; only the steps that are allowed."""
    if step_of(command)[1] not in STEPS.get(command[0], ((),))[0]:
        raise ValueError(f"{' '.join(step_of(command))} is not run here")
    out = []
    for word in command:
        for name, path in places.items():
            word = word.replace("{" + name + "}", str(path))
        out.append(word)
    return out


def check_commands(commands, role="open", lock=None) -> None:
    """Every command is allowed, and compiled by one process before several use it."""
    warm = set()
    for c in commands:
        fill(c, {})
        check_lock(c, role, lock)
        step = step_of(c)
        several = any(w.startswith("--workers=") for w in c) or "--workers" in c and c[c.index("--workers") + 1] != "1"
        if several and step not in warm and not compiles_first(c[0]):
            raise ValueError(f"{' '.join(step)}: no command with one process and {{warm}} before it")
        if not several and any("{warm}" in w for w in c):
            warm.add(step)


def check_table(given) -> None:
    """With a lock an input folder for {table} holds nothing but the fetched values."""
    other = sorted(p.name for p in Path(given).iterdir() if p.name not in FETCHED) if Path(given).is_dir() else []
    if other:
        raise SystemExit(f"with a lock the table takes only {', '.join(FETCHED)}, not {', '.join(other)}")


def take_table(given, table, lock=None) -> int:
    """Copy the files of an input folder to {table}; one that is there already is refused. Number of files."""
    if lock:
        check_table(given)
    files = [p for p in Path(given).rglob("*") if p.is_file()] if Path(given).is_dir() else []
    there = [p for p in files if (table / p.relative_to(given)).exists()]
    if there:
        raise SystemExit(f"{len(there)} files of the input are in the table already, first {there[0].name}")
    for p in files:
        to = table / p.relative_to(given)
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, to)
    return len(files)


def take_s1(cfg, chain) -> None:
    """Visit series of S1 from run.bin, for the rehearsal: all files of S1, each compared with its stamp."""
    from lastlightout import testlock
    want = {Path(p).stem for p, r in testlock.roles().values() if r == "s1"}
    shutil.move(Path(cfg["run"]) / "j2", chain / "j2")
    missing = [s for s in want if not (chain / "j2" / B.stamp_name(s, "J2")).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} files of S1 without series")
    for stem in sorted(want):
        B.verify_files(chain / "j2", B.read_stamp(chain / "j2" / B.stamp_name(stem, "J2"))["files"], stem)
    shutil.copytree(Path(cfg["run"]) / "m1", chain / "m1")
    C.say(f"series of {len(want)} files of S1")


def take_series(cfg, chain) -> None:
    """Visit series of all files of the list, from the attached outputs, each compared with its report."""
    want = {S.stem_of(i): i for i in S.read_manifest(Path(cfg["run"]) / "manifest.csv", cfg["role"], cfg.get("lock"))}
    if cfg["only"]:
        want = {s: want[s] for s in cfg["only"]}
    got, codes = {}, set()
    for folder, doc in C.reports(cfg["input"], "series"):
        if doc["bin"]["m1"] != cfg["bin"]["m1"] or doc["bin"]["cut_cells.csv"] != cfg["bin"]["cut_cells.csv"]:
            raise SystemExit("series with other settings")
        if doc.get("lock_sha256") != cfg.get("lock_sha256"):
            raise SystemExit("series of another lock, or of none")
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


def run_command(args, seconds, log=None) -> int:
    """Return code of a program; with all its processes ended after ``seconds`` (code -1). ``log``: file for its text."""
    with open(log, "ab") if log else contextlib.nullcontext() as f:
        p = subprocess.Popen([sys.executable, *args], cwd=C.ROOT, start_new_session=os.name != "nt",
                             stdout=f, stderr=subprocess.STDOUT if log else None)
    try:
        return p.wait(timeout=max(1.0, seconds))
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            p.kill()
        else:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        return -1


def check_earlier(doc, cfg) -> None:
    """An earlier run is taken over with the same lock only, and incomplete only to go on with the same commands."""
    if doc.get("lock_sha256") != cfg.get("lock_sha256"):
        raise SystemExit("the earlier run had another lock, or none")
    if (doc["complete"] is not True or doc["failed"]) and doc.get("asked") != cfg["commands"]:
        raise SystemExit("the earlier run is not complete, and had other commands")


def main(cfg) -> int:
    os.chdir(cfg["scratch"])
    scratch, out = Path(cfg["scratch"]), Path(cfg["output"])
    places = {"chain": scratch / "chain", "table": scratch / "table", "results": scratch / "results", "warm": scratch / "warm", "run": cfg["run"]}
    check_commands(cfg["commands"], cfg["role"], cfg.get("lock"))
    commands = [fill(c, places) for c in cfg["commands"]]
    before = C.reports(cfg["input"], "chain")
    if len(before) > 1:
        raise SystemExit("more than one earlier output of this stage")
    for k in ("chain", "warm", *KEPT):
        places[k].mkdir()
    for folder, doc in before:
        check_earlier(doc, cfg)
        for name, info in doc["tars"].items():
            C.unpack(folder / name, info, scratch)
        C.say(f"folders of the earlier run at commit {doc['commit'][:12]}")
    n = take_table(Path(cfg["run"]) / "table", places["table"], cfg.get("lock"))
    if n:
        C.say(f"{n} files put into the table")
    (take_s1 if cfg["role"] == "s1" else take_series)(cfg, places["chain"])
    report = {"format": FORMAT, "commit": cfg["commit"], "bin": cfg["bin"], "bin_sha256": cfg["bin_sha256"], "tars": {}, "role": cfg["role"],
              **{k: cfg[k] for k in ("lock", "lock_sha256") if cfg.get("lock")},
              "machine": C.machine(), "asked": cfg["commands"], "commands": [],
              "earlier": [x for _, d in before for x in (*d.get("earlier", []), {k: d[k] for k in ("commit", "commands", "complete")})],
              "failed": {}, "crashed": [], "stopped": None, "complete": False}
    for given, args in zip(cfg["commands"], commands):
        left = cfg["started"] + cfg["stop_h"] * 3600 - time.time()
        if left < 60:
            report["stopped"] = "time"
            break
        C.say("start: " + " ".join(given))
        t0 = time.time()
        C.details(cfg, "start: " + " ".join(given)) if cfg.get("lock") else None
        code = run_command(args, left, out / C.DETAILS if cfg.get("lock") else None)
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
    sys.exit(C.guarded(main, C.read_json(sys.argv[1])))
