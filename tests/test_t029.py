"""Random orders of all stars (scripts/t029_orders.py) and their Kaggle stage: the numbers, what is refused, and the test file
of the synthetic repository of test_lockedrun.py with the lock of T029, at home and in a session."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kaggle" / "run"), str(ROOT / "scripts"), str(ROOT / "tests")]

import common as C  # noqa: E402
import orders as O  # noqa: E402
import t029_orders as T  # noqa: E402
from lastlightout import testlock as L  # noqa: E402
from test_kaggle_lock import Sessions, openings  # noqa: E402
from test_lockedrun import LOCK, TEST, full, repo, sha  # noqa: E402,F401

CFG = C.read_json(T.CONFIG)
SEARCH = {"confidence": .95, "bootstrap": 2000}


def test_numbers():
    n, h = np.array([200] * 1000 + [2000] * 50), np.zeros(1050, int)
    h[[0, 1, 2, 1000]] = 100, 1, 1, 500
    r = T.numbers(h, n, CFG, SEARCH, np.random.default_rng(1))
    g = stats.gamma.ppf
    assert r["expected"] == pytest.approx(.5 + .01 + .25) and r["stars_with_hits"] == 4
    assert r["largest_shares"] == [.5, .25, .005, .005]
    assert r["low"] == pytest.approx(g(.0125, 102) / 200 + g(.0125, 500) / 2000)
    assert r["high"] == pytest.approx(g(.9875, 103) / 200 + g(.9875, 501) / 2000)
    assert r["over_stars_low"] < r["low"] < r["expected"] < r["high"] < r["over_stars_high"]
    assert r["stars_by_orders"]["200"] == {"stars": 1000, "hits": 102, "with_hits": 3, "expected": pytest.approx(.51)}
    p, lam = r["probability"], r["expected"]
    assert p["5 or more"]["at_expected"]["poisson"] == pytest.approx(1 - sum(np.exp(-lam) * lam ** k / [1, 1, 2, 6, 24][k] for k in range(5)))
    assert p["6 or more"]["at_high"]["poisson"] > p["6 or more"]["at_expected"]["poisson"] and p["6 or more"]["at_high"]["bound_holds"]
    assert p["5 or more"]["at_expected"]["exact"] == 0             # four stars cannot give five
    many = T.numbers(np.full(45, 20), np.full(45, 200), CFG, SEARCH, np.random.default_rng(1))["probability"]     # 4.5 expected
    assert not many["5 or more"]["at_expected"]["bound_holds"] and many["6 or more"]["at_expected"]["bound_holds"]
    assert many["6 or more"]["at_expected"]["exact"] == pytest.approx(stats.binom.sf(5, 45, .1))
    assert many["6 or more"]["at_expected"]["exact"] < many["6 or more"]["at_expected"]["poisson"]


@pytest.mark.parametrize("kinds", [(200,), (200, 2000)])
def test_no_hit_at_all(kinds):
    n = np.repeat(kinds, 500)
    r = T.numbers(np.zeros(n.size, int), n, CFG, SEARCH, np.random.default_rng(1))
    assert r["expected"] == r["low"] == r["over_stars_low"] == r["over_stars_high"] == 0 and r["stars_with_hits"] == 0
    assert r["high"] == pytest.approx(sum(-np.log(.025 / len(kinds)) / k for k in kinds))
    assert r["probability"]["5 or more"]["at_expected"] == {"poisson": 0, "bound_holds": True, "exact": 0}


def test_exact_probability():
    p = [.9, .5, .2]
    assert [T.at_least(k, p) for k in (1, 2, 3, 4)] == pytest.approx([.96, .55, .09, 0])


@pytest.mark.parametrize("p,p_many", [([.3, .27] + [1e-6] * 20000, []), ([1e-6] * 20000, [.9, .1] + [1e-5] * 1000),
                                      ([2e-3] * 300 + [1e-5] * 10000, [.02] * 100), ([1e-7] * 20000, [])])
def test_the_limits_cover_the_sum_over_the_stars(p, p_many):
    """A few strong stars and many with very rare hits: each end fails in 2.5 % of the cases at most."""
    n, p, rng = np.r_[np.full(len(p), 200), np.full(len(p_many), 2000)].astype(int), np.r_[p, p_many], np.random.default_rng(3)
    ends = np.array([T.limits(rng.binomial(n, p), n, .95) for _ in range(1500)])
    # three standard errors of 1,500 cases on top
    assert (ends[:, 0] > p.sum()).mean() <= .037 and (ends[:, 1] < p.sum()).mean() <= .037


def test_an_earlier_run_has_the_same_table_lock_and_files():
    doc = {"role": "test", "lock_sha256": "l", "table": {"sha256": "t"}}
    O.check_earlier(doc, {"role": "test", "lock_sha256": "l"}, {"sha256": "t"})
    for change in ({"role": "open"}, {"lock_sha256": "x"}, {"table": {"sha256": "x"}}):
        with pytest.raises(SystemExit, match="another"):
            O.check_earlier({**doc, **change}, {"role": "test", "lock_sha256": "l"}, {"sha256": "t"})


def test_any_difference_to_the_earlier_hits_is_refused():
    sid, orders, hits = np.arange(4), np.array([2000, 200, 200, 200]), np.array([7, 0, 3, 1])
    old = {"source_id": sid, "orders": np.array([2000, 200, 0, 0]), "hits": np.array([7, 0, 0, 0])}
    assert T.same_as_before(sid, orders, hits, old) == 2
    for k, v in (("source_id", sid + 1), ("orders", np.array([2000, 2000, 0, 0])), ("hits", np.array([7, 1, 0, 0]))):
        with pytest.raises(T.B.ChainError):
            T.same_as_before(sid, orders, hits, {**old, k: v})


def test_locks():
    for files, lock, error in (("test", None, L.LockedFile), ("rehearsal", CFG["lock"], L.LockError), ("open", CFG["lock"], L.LockError)):
        with pytest.raises(error):
            T.load(files, lock)
    for role, lock in (("test", None), ("test", LOCK), ("open", CFG["lock"]), ("s1", None), ("s1", CFG["lock"])):
        with pytest.raises(SystemExit):
            O.check_lock(role, lock)
    O.check_lock("open", None), O.check_lock("test", CFG["lock"])


def as_chain(folder, table, role, lock=None, **more):
    """The table as an output of the stage ``chain``."""
    folder.mkdir()
    files = {f"table/{p.relative_to(table).as_posix()}": p for p in table.rglob("*") if p.is_file()}
    C.write_json(folder / C.REPORT, {"format": "llo-kaggle-chain/1", "commit": "0" * 40, "role": role, "complete": True, "failed": {},
                                     "tars": {"table.tar": C.pack(folder / "table.tar", files)}, **({"lock_sha256": lock} if lock else {}), **more})
    return folder


def own_lock(repo, leave_out=None):  # noqa: F811
    from test_testlock import git
    names = [T.CONFIG, T.RS.CONFIG, T.ROOT / CFG["before"]["test"], T.Q.CONFIG, T.X.R15.CONFIG, T.P.MODEL,
             *(p for p in T.VP.config_files(T.X.R15.RULE) if p.is_file())]
    names = sorted({p.resolve().relative_to(ROOT).as_posix() for p in names})
    repo.write(CFG["lock"], {"format": L.LOCK_FORMAT, "commit": git(repo.root, "rev-parse", "HEAD"), "code_sha256": repo.code, "inputs": {
        p: sha((repo.root / p).read_bytes().replace(b"\r\n", b"\n")) for p in names if p != leave_out}})
    repo.commit(CFG["lock"])


def test_the_test_file_at_home_and_in_a_session(repo):  # noqa: F811
    shutil.copytree(ROOT / "kaggle/run", repo.root / "kaggle/run", ignore=shutil.ignore_patterns("__pycache__", "dist"))
    for n in ("requirements-pool.txt", "env-lock.json"):
        shutil.copy(ROOT / n, repo.root / n)
    repo.write("experiments/T029/config.json", CFG)
    repo.commit()
    t, out, result = repo.base / "t", repo.base / "o", repo.base / "r.json"
    repo.ok(*repo.series("--files", "test", "--lock", LOCK))
    full(repo, "x", "test", LOCK, t, "experiments/S9")
    before = {p: p.read_bytes() for p in t.rglob("*") if p.is_file()}

    def cmd(step, lock=CFG["lock"], files="test", to=out):
        return ("t029_orders.py", step, "--table", t, "--files", files, "--out", to, *(("--lock", lock) if lock else ()),
                *(("--result", result) if step == "summary" else ()))

    refuse = lambda word, *a: _refuse(repo, word, *a)
    refuse("needs --lock", *cmd("run", None))
    refuse("lock file is missing", *cmd("run"))
    repo.commit("experiments/S9")
    refuse("only", *cmd("run", LOCK))
    own_lock(repo, CFG["before"]["test"])
    refuse("expected.json is not an input of the lock", *cmd("run"))
    own_lock(repo)
    assert not out.exists()
    # hits that differ
    stem, path = Path(TEST).stem, t / "expected" / f"{Path(TEST).stem}.npz"
    with np.load(path) as f:
        old = dict(f)
    np.savez_compressed(path, **{**old, "hits": old["hits"] + (old["orders"] > 0)})
    refuse("with other hits than before", *cmd("run"))
    assert not (out / f"{stem}.npz").exists()
    path.write_bytes(before[path])
    refuse("not complete", *cmd("summary"))
    text = repo.ok(*cmd("run"), alone=True) + repo.ok(*cmd("summary"), alone=True)
    assert stem not in text and {p: p.read_bytes() for p in t.rglob("*") if p.is_file()} == before
    with np.load(out / f"{stem}.npz") as f:
        new = dict(f)
    had = old["orders"] > 0
    assert 0 < had.sum() < had.size and (new["orders"] > 0).all() and (new["hits"][had] == old["hits"][had]).all()
    doc, key = C.read_json(result), sha((repo.root / CFG["lock"]).read_bytes())
    assert doc["lock_sha256"] == key and doc["earlier_numbers_the_same"] and doc["sets"]["RUWE given"]["stars"] <= had.size
    rows = [x.split(",") for x in (repo.root / L.LOG).read_text().splitlines()]
    assert {x[1] for x in rows if x[3] == "scripts/t029_orders.py"} == {TEST}
    # in a session: the same values; taken up again: nothing opened anew but the table
    s = Sessions(repo)
    s.base.mkdir()
    good = as_chain(s.base / "chain", t, "test", sha((repo.root / LOCK).read_bytes()))
    args = ("--role", "test", "--lock", CFG["lock"], "--workers", 1)
    one, _ = s.run("orders", *args, after=[good])
    assert C.read_json(s.base / "got1/results/experiments/T029/test.json") == doc
    with np.load(s.base / f"got1/orders/{stem}.npz") as f:
        assert all((f[k] == new[k]).all() for k in new)
    assert {x[1] for x in openings(one)} == {TEST} and {x[2] for x in openings(one)} == {key}
    two, _ = s.run("orders", *args, after=[good, one])
    assert C.read_json(two / C.REPORT)["earlier"][0]["complete"] and C.read_json(s.base / "got2/results/experiments/T029/test.json") == doc
    # the earlier run had another table
    old = shutil.copytree(one, s.base / "changed")
    d = C.read_json(old / C.REPORT)
    C.write_json(old / C.REPORT, {**d, "table": {**d["table"], "sha256": "0" * 64}})
    bad, _ = s.run("orders", *args, after=[good, old], code=4)
    assert "had another table" in (bad / C.DETAILS).read_text() and openings(bad) == []
    # a table of another lock
    bad = as_chain(s.base / "other", t, "test", "0" * 64)
    three, log = s.run("orders", *args, after=[bad], code=4)
    assert "ENDED BY SystemExit" in log and "not that of the committed" in (three / C.DETAILS).read_text() and openings(three) == []
    r = s.program("build.py", "orders", "--name", "x", "--role", "test", "--lock", LOCK, "--after", "a")
    assert r.returncode and "that of T029" in r.stderr


def _refuse(repo, word, *a):  # noqa: F811
    r = repo.alone(*a)
    assert r.returncode and word in r.stderr, r.stdout[-2000:] + r.stderr[-2000:]
