"""What the final run on the test files, and its rehearsal, demand of their lock.

``--files test`` stands for all test files of the sample, ``--files rehearsal`` for the validation cells of S1, on
which the same commands are tried once before. Both need ``--lock PATH``, a lock of ``testlock`` whose inputs hold,
from the first step on, everything the last step needs:

    experiments/S5/config.json      the configuration of the run
    experiments/S6/settings.json    settings of step 6, and the two completeness files that they name
    prereg/...final_limit...        the pre-registration
    the settings of T013 and T015, the noise model and the rule of the run statistic, which the chain reads

For the test files also the other results of the open files and the settings of steps 7 and 9 (``FIXED``), the bootstrap
values of the completeness, and the selected open stars with their inspection (``IF_THERE``) if such stars exist.

All of them lie in the repository, so that one lock holds on every computer. The frozen settings of S1 (M1) and the
list of cut cells lie outside; their hashes are in the configuration.

A test file that cannot be read at its source may be left out: ``LEFT_OUT``, {file: reason}, is then an input of
the lock as well. The number of files is what remains.
"""
from __future__ import annotations

import json

from . import testlock

KINDS = {"test": "test", "rehearsal": "s1"}         # --files: role of the files
CONFIG = "experiments/S5/config.json"
STEP6 = "experiments/S6/settings.json"
COMPLETENESS = ("completeness_settings", "completeness_results")
PREREG = "final_limit"
FIXED = ("experiments/S5/neighbours.json", "experiments/S5/expected.json", "experiments/S7/labels.json",
         "experiments/S7/inspection.json", "experiments/S9/config.json", "experiments/S9/ending.json")
IF_THERE = ("experiments/S7/selected_open.json", "experiments/S7/inspection_open.json")
LEFT_OUT = "experiments/S9/left_out.json"


def held(files, lock, config, used=()):
    """The checked lock for these files, None for all others. ``used``: further settings that the chain reads."""
    if str(files) not in KINDS:
        if lock is not None:
            raise testlock.LockError("a lock belongs to the test files or to the rehearsal")
        return None
    if lock is None:
        raise testlock.LockedFile(f"--files {files} needs --lock")
    out = testlock.open_lock(lock)
    if testlock._rel(config) != CONFIG:
        raise testlock.LockError(f"the final run takes {CONFIG} only")
    files_are_test = str(files) == "test"
    out.check(CONFIG, *used)
    step6 = json.loads(out.read(STEP6))
    for k in COMPLETENESS:
        name = step6.get(k) if isinstance(step6, dict) else None
        if not isinstance(name, str):
            raise testlock.LockError(f"the settings of step 6 have no {k}")
        out.check(name)
        if files_are_test and k == "completeness_results":
            out.check(name.removesuffix(".json") + "_bootstrap.csv")
    if files_are_test:
        out.check(*FIXED, *(p for p in IF_THERE if (testlock.ROOT / p).exists()))
    if not any(p.startswith("prereg/") and PREREG in p for p in out.inputs):
        raise testlock.LockError("the pre-registration is not an input of the lock")
    left_out(out)
    return out


def left_out(lock) -> dict:
    """{name of a test file: reason} of the files that the lock leaves out; a list that is there but no input is refused."""
    if LEFT_OUT not in lock.inputs:
        if (testlock.ROOT / LEFT_OUT).exists():
            raise testlock.LockError(f"{LEFT_OUT} is there, but not an input of the lock")
        return {}
    d = json.loads(lock.read(LEFT_OUT))
    if not isinstance(d, dict) or not d or not all(isinstance(v, str) and v.strip() for v in d.values()) \
            or {testlock.role(p) for p in d} != {"test"} or len({testlock.file_of(p)[0] for p in d}) != len(d):
        raise testlock.LockError(f"{LEFT_OUT}: test files, each once and with a reason")
    return d


def files_of(files, lock) -> list:
    """Archive paths of the test files or of the rehearsal, without those that the lock leaves out."""
    gone = {testlock.file_of(p)[0] for p in left_out(testlock.open_lock(lock))}
    return [p for p, r in testlock.roles().values() if r == KINDS[str(files)] and p not in gone]


def mark(lock) -> dict:
    """What a result carries: the sha256 of its lock, nothing without one."""
    return {} if lock is None else {"lock_sha256": lock.sha256}


def named(lock) -> dict:
    """The same for a result file, with the files that were left out."""
    return {} if lock is None else {**mark(lock), "files_left_out": left_out(lock)}


def path(lock):
    """The lock as it is handed to worker processes."""
    return None if lock is None else lock.path
