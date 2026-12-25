"""Stage ``orders``: random orders of all stars (scripts/t029_orders.py) on the finished table of a chain run.

Started by kernel.py. Exactly one attached output of stage ``chain`` must hold the table: complete, of the same role, and with
the lock of the committed expected number (none for the open files). Only its table is unpacked. At most one output of an earlier
run of this stage may be attached; it must have had the same table. The program goes on with its files and itself refuses those of other code, settings or lock.
``run`` computes the files, ``summary`` follows when all are there. {orders} and {results} are packed in any case and listed with
their sha256 in report.json; ``complete`` there says whether both ended with return code 0.
The test files need the lock of T029; then the text of the program goes to details.txt and the log shows return codes only.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chain as H  # noqa: E402
import common as C  # noqa: E402

FORMAT, SCRIPT, CONFIG = "llo-kaggle-orders/1", "scripts/t029_orders.py", "experiments/T029/config.json"
KEPT = ("orders", "results")


def check_lock(role, lock) -> None:
    """Open files without a lock, test files with that of the settings; nothing else."""
    if role not in ("open", "test") or lock != (C.read_json(C.ROOT / CONFIG)["lock"] if role == "test" else None):
        raise SystemExit("open files take no lock, the test files that of T029")


def commands(role, lock, workers) -> list[list[str]]:
    base = ["--table", "{table}", "--files", role, "--out", "{orders}", *(["--lock", lock] if lock else [])]
    return [[SCRIPT, "run", *base, "--workers", str(workers)], [SCRIPT, "summary", *base, "--result", f"{{results}}/experiments/T029/{role}.json"]]


def the_table(cfg):
    """(folder, report) of the chain run with the table."""
    before = C.read_json(C.ROOT / C.read_json(C.ROOT / CONFIG)["before"][cfg["role"]])
    found = [(f, d) for f, d in C.reports(cfg["input"], "chain") if "table.tar" in d["tars"]]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} outputs with a table instead of one")
    doc = found[0][1]
    if doc["complete"] is not True or doc["failed"] or doc.get("role", "open") != cfg["role"] or doc.get("lock_sha256") != before.get("lock_sha256"):
        raise SystemExit("the table is not complete, or not that of the committed expected number")
    return found[0]


def check_earlier(doc, cfg, table) -> None:
    """An earlier run is continued only with the same lock, files and table."""
    if doc.get("lock_sha256") != cfg.get("lock_sha256") or doc["role"] != cfg["role"]:
        raise SystemExit("the earlier run had another lock or other files")
    if doc["table"]["sha256"] != table["sha256"]:
        raise SystemExit("the earlier run had another table")


def main(cfg) -> int:
    os.chdir(cfg["scratch"])
    scratch, out, lock = Path(cfg["scratch"]), Path(cfg["output"]), cfg.get("lock")
    check_lock(cfg["role"], lock)
    places = {k: scratch / k for k in ("table", *KEPT)}
    for p in places.values():
        p.mkdir()
    folder, table = the_table(cfg)
    C.unpack(folder / "table.tar", table["tars"]["table.tar"], scratch)
    earlier = C.reports(cfg["input"], "orders")
    if len(earlier) > 1:
        raise SystemExit("more than one earlier output of this stage")
    for f, doc in earlier:
        check_earlier(doc, cfg, table["tars"]["table.tar"])
        if "orders.tar" in doc["tars"]:
            C.unpack(f / "orders.tar", doc["tars"]["orders.tar"], scratch)
    asked = commands(cfg["role"], lock, cfg["workers"])
    report = {"format": FORMAT, "commit": cfg["commit"], "bin": cfg["bin"], "bin_sha256": cfg["bin_sha256"], "tars": {}, "role": cfg["role"],
              **{k: cfg[k] for k in ("lock", "lock_sha256") if lock}, "machine": C.machine(), "table": table["tars"]["table.tar"],
              "asked": asked, "commands": [], "earlier": [{k: d[k] for k in ("commit", "commands", "complete")} for _, d in earlier],
              "failed": {}, "crashed": [], "stopped": None, "complete": False}
    for given in asked:
        left = cfg["started"] + cfg["stop_h"] * 3600 - time.time()
        if left < 60:
            report["stopped"] = "time"
            break
        args = [w if "{" not in w else w.format(**places) for w in given]
        C.say("start: " + " ".join(given))
        t0 = time.time()
        code = H.run_command(args, left, out / C.DETAILS if lock else None)
        report["commands"].append({"command": given, "code": code, "seconds": round(time.time() - t0, 1)})
        C.say(f"code {code}, {time.time() - t0:.0f} s")
        if code:
            report["stopped"] = "time" if code == -1 else "failed"
            report["failed"][given[1]] = code
            if code not in (-1, 1, 2):
                report["crashed"].append(given[1])
            break
    report["complete"] = len(report["commands"]) == len(asked) and not report["failed"]
    for k in KEPT:
        files = {p.relative_to(scratch).as_posix(): p for p in places[k].rglob("*") if p.is_file() and not p.name.endswith(".tmp")}
        if files:
            report["tars"][f"{k}.tar"] = C.pack(out / f"{k}.tar", files)
    C.write_json(out / C.REPORT, report)
    C.say(f"end: complete={report['complete']} stopped={report['stopped']}")
    return 0


if __name__ == "__main__":
    sys.exit(C.guarded(main, C.read_json(sys.argv[1])))
