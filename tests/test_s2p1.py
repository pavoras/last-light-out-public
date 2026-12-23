"""Tests of S2P1 (src/lastlightout/s2p1.py, scripts/s2p1.py) on synthetic data only."""
import hashlib
import importlib.util
import json
import multiprocessing
import os
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))      # spawned workers inherit sys.path

from samplenames import shard  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
from lastlightout import s2p1 as S, synth, vproduct as VP  # noqa: E402
from lastlightout.holdout import cell_is_held_out  # noqa: E402

_spec = importlib.util.spec_from_file_location("s2p1_driver", ROOT / "scripts" / "s2p1.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

CFG = VP.load_config()
NS = np.array([1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 6, 9])      # transits of the 12 visits of a source
PART = {int(c): VP.cell_partition([c], CFG["devval_salt"])[0] for c in synth.open_cells(60)}
DEV = next(c for c, p in PART.items() if p == 0)
VAL = next(c for c, p in PART.items() if p == 1)
HELD = next(c for c in range(20_000, 30_000) if cell_is_held_out(c))


def make_rows(seed, n_src, cell=DEV, spread=.1, factor=1., offset=0., outliers=False):
    rng = np.random.default_rng(seed)
    n = np.tile(NS, n_src)
    visit = np.repeat(np.arange(n.size), n)
    src = visit // NS.size
    size = visit.size
    t = 1700. + 30. * (visit % NS.size) + .1 * (np.arange(size) - np.repeat(n.cumsum() - n, n))
    f, e = np.empty((3, size), np.float32), np.empty((3, size), np.float32)
    for b in range(3):
        flux = 10 ** (-.4 * (18.4 - synth.ZP[b]))
        sigma = .02 * flux * rng.uniform(1 - spread, 1 + spread, size)
        noise = rng.normal(size=size)
        if outliers:
            noise += (rng.random(size) < .05) * rng.choice([-15., 15.], size)
        st = np.median(sigma.reshape(n_src, -1), axis=1)
        f[b] = flux + sigma * noise + offset * st[src] * rng.normal(size=n.size)[visit]
        e[b] = sigma / factor
    return VP.Rows((cell << 43) + src, np.arange(size, dtype=np.int64), t, np.stack([t]*3),
                   f, e, np.zeros((4, size), np.int32))


def histograms(**kwargs):
    return [S.file_histograms(make_rows(i, 2500, **kwargs), CFG, seed=i)[0] for i in range(5)]


def reports(files=None, **kwargs):
    files = files or histograms(**kwargs)
    return [band["ranges"]["18-19"] for band in S.judge(files)["bands"].values()]


class Noise(unittest.TestCase):
    def test_gaussian(self):
        for spread in (.1, .3):
            for d in reports(spread=spread):
                assert all(c["judged"] for c in d["classes"].values())
                for m in d["fits"].values():
                    assert m["passes"] and abs(m["s"] - 1) < .03 and m["r"] <= .3, m

    def test_understated(self):
        for d in reports(factor=1.3):
            for m in d["fits"].values():
                assert m["passes"] and abs(m["s"] - 1.3) < .04, m

    def test_shared(self):
        for d in reports(offset=1.):
            for m in d["fits"].values():
                assert m["passes"] and m["r"] == 1 and abs(m["s"] - 1) < .03, m

    def test_outliers(self):
        files = histograms(outliers=True)
        for d in reports(files):
            assert d["fits"]["median"]["loss"] < d["fits"]["ivar"]["loss"]
        # The same visits in three G ranges, so that a band can select.
        for h in files:
            for key in ("visit_z", "error3"):
                h[key][:, 3:5] = h[key][:, 5:6]
        for band in S.judge(files)["bands"].values():
            assert band["model"]["estimator"] == "median", band["scores"]


class Histograms(unittest.TestCase):
    def test_scale_and_strict_tails(self):
        for sd in (.3, 1., 1.3, 5.):
            x = np.random.default_rng(42).normal(0, sd, 100000)
            h = np.bincount([S._bin(v) for v in x], minlength=S.NBIN)
            direct = np.diff(np.quantile(x / sd, [.16, .84]))[0] / 2
            assert abs(S.width(h) / sd / direct - 1) < .005
            self.assertAlmostEqual(S.beyond5(h), np.mean(abs(x) > 5))
        h = np.bincount([S._bin(v) for v in (-5.01, -5., 5., 5.01)], minlength=S.NBIN)
        assert S.beyond5(h) == .5

    def test_numpy_reference_and_mask(self):
        rows = make_rows(3, 1)
        rows.flags[1] = 4
        rows.f[1, 0] *= 2
        h, _ = S.file_histograms(rows, CFG)
        b, g = 1, 5
        splits = NS.cumsum()[:-1]
        f, e = rows.f[b].astype(float), rows.e[b].astype(float)
        groups = list(zip(np.split(f, splits), np.split(e, splits)))
        means, errors = [], []
        pairs = np.zeros_like(h["transit_z"][b, g])
        for fi, ei in groups:
            w = np.minimum(ei**-2, 4 * np.median(ei**-2))
            means.append(np.average(fi, weights=w))
            errors.append(np.linalg.norm(w * ei) / w.sum())
            for z in np.diff(fi) / np.hypot(ei[:-1], ei[1:]):
                pairs[S._n_class(len(fi)), S._bin(z)] += 1
        np.testing.assert_array_equal(pairs, h["transit_z"][b, g])
        expected = np.zeros_like(h["visit_z"][b, g, :, 0])
        for j, r in enumerate(S.GRID):
            se = np.hypot(errors, r * np.median(e))
            for i, n in enumerate(NS):
                base = CFG["_medvar"][11] * 11 / (1 / np.delete(se, i)).sum()**2
                z = (means[i] - np.median(np.delete(means, i))) / np.sqrt(se[i]**2 + base)
                expected[S._n_class(n), j, S._bin(z)] += 1
        np.testing.assert_array_equal(expected, h["visit_z"][b, g, :, 0])
        assert h["flags"][b, g, 0, 1, 2, 1].tolist() == [3, 0, 0, 1]
        assert h["gaussian"][b, g].sum() == 3 * NS.size

    def test_sign_of_ivar_minus_mean(self):
        n = np.tile(NS, 8)
        first = (n.cumsum() - n)[n == 2]
        for sign in (1, -1):
            rows = make_rows(3, 8, spread=0.)
            rows.f[:] = rows.f[:, :1].copy()
            # The more precise transit of a pair is the brighter (or fainter) one.
            rows.e[:, first] /= 1.5
            rows.f[:, first] += sign * 3 * rows.e[:, first]
            h, _ = S.file_histograms(rows, CFG)
            cell = S.judge([h])["bands"]["G"]["ranges"]["18-19"]["classes"]["2"]
            assert sign * cell["ivar_minus_mean"] > .5, cell["ivar_minus_mean"]

    def test_filtering_and_chunks(self):
        with self.assertRaises(VP.HoldoutViolation):
            S.file_histograms(make_rows(3, 1, cell=HELD), CFG)
        for cell, cuts in ((VAL, []), (DEV, [DEV])):
            h, c = S.file_histograms(make_rows(3, 1, cell), CFG, cuts)
            assert c["dev_sources"] == 0 and not any(a.any() for a in h.values())
        rows = make_rows(3, 8)
        rows.f[1, rows.t > 1700 + 30 * 6.5] = np.nan
        h, _ = S.file_histograms(rows, CFG)
        small, _ = S.file_histograms(rows, {**CFG, "block_rows": 47})
        for key in h:
            assert np.array_equal(h[key], small[key])
        assert not h["visit_z"][1].any()
        assert h["quiet"][1].sum() == 4 * 12 * 3 * len(S.GRID)

    def test_shard_loader(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.addCleanup(pa.set_cpu_count, pa.cpu_count())
        self.addCleanup(pa.set_memory_pool, pa.default_memory_pool())
        base = synth.make_table(n_sources=20, rows_per_source=50)

        def in_cell(cell):
            sid = (cell << 43) + base.column("source_id").to_numpy() % (1 << 43)
            i = base.column_names.index("source_id")
            return base.set_column(i, base.schema.field(i), pa.array(sid))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / shard(0)
            pq.write_table(pa.concat_tables([in_cell(cell) for cell in (DEV, HELD, VAL)]), p)
            want = {"input_sha256": J.sha256_file(p), "config_sha256": B.config_sha(D.CONFIG)}
            job = {"path": p, "want": want, "cut_cells": [], "out_dir": td, "unit": "a"}
            counts = D.compute(job)["counts"]
            assert counts["dev_rows"] == counts["held_out_rows_dropped"] == base.num_rows
            actual, _ = VP.load_npz(job["_tmp_files"]["a.npz"])
            seed = int(hashlib.sha256(b"a").hexdigest()[:16], 16)
            expected, _ = S.file_histograms(VP.extract_rows(in_cell(DEV)), CFG, seed=seed)
            assert actual["visit_z"].any()
            for key in expected:
                assert np.array_equal(actual[key], expected[key])


CLASSES = (0, 1, 2, 4)
FILE_W = {0: .6, 1: 1., 2: 1.5, 4: 1.3}


def put(h, c, i, j, g, w, med=0.):
    """Spikes at med -+ w give the width, a small one at med gives the median."""
    hist = h["visit_z"][0, g, c, i, j]
    hist[:] = 0
    hist[[S._bin(med - w), S._bin(med + w)]] = 1000
    hist[S._bin(med)] = 200


def handmade(ranges=(0, 1, 2)):
    """G band only. r = .5 fits exactly; the mean has the smallest scale."""
    h = {key: np.zeros(shape, np.uint32) for key, shape in S.SHAPES.items()}
    for g in ranges:
        for i, scale in enumerate((1.2, 1., 1.1)):
            for c in CLASSES:
                for j, r in enumerate(S.GRID):
                    put(h, c, i, j, g, scale * (1 if r == .5 else FILE_W[c]))
            h["error3"][0, g, i, S._bin(.6)] = 2000
    return h


def fail(h, estimator, g, w=2., med=0.):
    for j in range(len(S.GRID)):
        put(h, 1, estimator, j, g, w, med)


def select(h):
    return S.judge([h]*5)["bands"]["G"]


def peak_gb():
    """Peak committed memory and peak working set of this process (Windows)."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak_ws", "ws", "a", "b", "c", "d", "commit", "peak_commit")]

    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    c = Counters(cb=ctypes.sizeof(Counters))
    assert k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.peak_commit / 1e9, c.peak_ws / 1e9


def measured_compute(job):
    D.compute(job)
    return peak_gb()


def measured_judge(n):
    files = [{k: np.full(shape, 1, np.uint32) for k, shape in S.SHAPES.items()} for _ in range(n)]
    S.judge(files)
    return peak_gb()


@unittest.skipUnless(os.environ.get("LLO_MEMORY") and os.name == "nt", "set LLO_MEMORY=1")
class Memory(unittest.TestCase):
    def fresh(self, fn, arg):
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            commit, ws = pool.submit(fn, arg).result()
        print(f"{fn.__name__}: peak commit {commit:.2f} GB, working set {ws:.2f} GB")
        assert max(commit, ws) < 3

    def test_worker_8m_rows(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / shard(0)
            table = synth.make_table(n_sources=160_000, rows_per_source=50)
            sid = (DEV << 43) + table.column("source_id").to_numpy() % (1 << 43)
            i = table.column_names.index("source_id")
            table = table.set_column(i, table.schema.field(i), pa.array(sid))
            assert table.num_rows >= 8_000_000
            pq.write_table(table, p)
            del table
            want = {"input_sha256": J.sha256_file(p), "config_sha256": B.config_sha(D.CONFIG)}
            self.fresh(measured_compute, {"path": p, "want": want, "cut_cells": [],
                                          "out_dir": td, "unit": "a"})

    def test_judge_15_files(self):
        self.fresh(measured_judge, 15)


class Selection(unittest.TestCase):
    def test_fit_and_frozen_confirmation(self):
        h = handmade()
        frozen = {b: d["model"] for b, d in S.judge([h]*5)["bands"].items()}
        assert frozen["G"]["estimator"] == "mean"
        assert list(frozen["G"]["ranges"]) == list(S.G_LABELS[:3])
        fit = frozen["G"]["ranges"]["<13"]
        assert fit["r"] == .5 and abs(fit["s"] - 1) < .005
        assert S.judge([h]*5, frozen)["bands"]["G"]["confirmed"]
        fit["s"] = 1.3
        result = S.judge([h]*5, frozen)["bands"]["G"]
        assert not result["confirmed"] and result["model"] is None

    def test_several_ranges(self):
        h = handmade((0, 1, 2, 3))
        fail(h, 1, 3)                                  # one failed range is allowed
        band = select(h)
        assert band["model"]["estimator"] == "mean"
        assert list(band["model"]["ranges"]) == list(S.G_LABELS[:3])
        fail(h, 1, 2)                                  # two are not
        band = select(h)
        assert "mean" not in band["scores"] and band["model"]["estimator"] == "median"
        h = handmade()                                 # fewer than three passing
        for i in range(3):
            fail(h, i, 2)
        assert select(h)["model"] is None
        assert select(handmade((0, 1)))["model"] is None
        # Each estimator fails another range: only the one range common to all is pooled.
        h = handmade((0, 1, 2, 3))
        for i in range(3):
            fail(h, i, i)
        h["error3"][0, :3] = 0
        h["error3"][0, :3, :, S._bin(3.)] = 2000
        scores = select(h)["scores"]
        assert len(scores) == 3 and max(scores.values()) < 1.2
        h["error3"][:] = 0                             # the common range has no n=3 visit
        assert select(h)["model"] is None

    def test_achieved_error(self):
        h = handmade()
        base = select(h)["scores"]["mean"]
        for g in range(3):
            for j in range(len(S.GRID)):
                put(h, 2, 1, j, g, 1.08)
        band = select(h)
        model = band["ranges"]["<13"]["fits"]["mean"]
        assert abs(band["scores"]["mean"] / base - model["ratio3"] * model["s"]) < .01

    def test_median_condition(self):
        frozen = {"G": {"estimator": "mean", "ranges": {"<13": {"s": 1., "r": .5}}},
                  "BP": None, "RP": None}
        for med, ok in ((.05, True), (.2, False), (-.2, False)):
            h = handmade()
            for g in (0, 1):
                fail(h, 1, g, w=1., med=med)
            assert ("mean" in select(h)["scores"]) == ok
            assert S.judge([h]*5, frozen)["bands"]["G"]["confirmed"] == ok

    def test_judged_limits(self):
        h = handmade((0,))
        assert select(h)["ranges"]["<13"]["judged"]
        h["visit_z"] *= 2
        assert not S.judge([h]*4)["bands"]["G"]["ranges"]["<13"]["judged"]
        for c in (4, 0):                               # no n >= 5; only three classes
            small = handmade((0,))
            small["visit_z"][0, 0, c] = 0
            assert not select(small)["ranges"]["<13"]["judged"]

    def test_visits_per_file(self):
        big, few = handmade((0,)), handmade((0,))
        big["visit_z"] *= 2
        for each, ok in ((500, True), (499, False)):
            few["visit_z"][:] = 0
            few["visit_z"][0, 0, list(CLASSES), :, :, S.ZERO] = each
            cell = S.judge([big]*4 + [few])["bands"]["G"]["ranges"]["<13"]["classes"]["1"]
            assert cell["visits"] >= 10_000 and cell["files"] == 5 and cell["judged"] == ok

    def test_confirmation_limits(self):
        h = handmade()
        fit = {"s": 1., "r": .5}
        model = {"estimator": "mean", "ranges": {g: fit for g in S.G_LABELS[:3]}}
        frozen = {"G": model, "BP": None, "RP": None}
        for w, expected in ((1.2, True), (1.3, False)):
            # Eleven classes in the inner interval. The twelfth must meet the outer bound.
            put(h, 1, 1, S.GRID.index(.5), 2, w)
            assert S.judge([h]*5, frozen)["bands"]["G"]["confirmed"] == expected
        del model["ranges"]["14.5-16"]                 # a range without a model is not scored
        assert S.judge([h]*5, frozen)["bands"]["G"]["confirmed"]


class Driver(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = p = Path(tmp.name)
        self.draw, self.cuts = p / "draw.csv", p / "cuts.csv"
        self.draw.write_text("path,stratum\n" + "".join(
            f"a/{shard(i, k)},B{i//3+1}D{i%3+1}\n" for i in range(15) for k in range(3)))
        self.cuts.write_text("path,edge,cell\n")
        rows = [line.split(",") for line in self.draw.read_text().splitlines()[1:]]
        self.enterContext(patch.dict(S.LIST_SHA256, {
            key: hashlib.sha256("".join(n + "\n" for n in v).encode()).hexdigest()
            for key, v in zip(("measure", "confirm"), S.select_files(rows))}))
        self.names, self.hashes = D.lists(self.draw, p, write=True)
        self.args = (p, self.draw, self.cuts)
        self.state = {"code_sha256": "current", "dirty": False, "commit": "abc"}
        self.enterContext(patch.object(B, "git_state", return_value=self.state))
        self.enterContext(patch.object(D, "ROOT", p))
        self.git = self.enterContext(patch.object(D.subprocess, "check_output",
                                                  side_effect=OSError("uncommitted")))

    def test_lists(self):
        m, c = self.names.values()
        assert len(set(m + c)) == 30
        for key in self.names:
            assert self.hashes[key] == J.sha256_file(self.out / f"{key}.txt")
        for bad in (c, m[:14], [m[1], *m[1:]], m[::-1]):
            (self.out / "measure.txt").write_bytes("".join(n + "\n" for n in bad).encode())
            with self.assertRaises(B.ChainError):
                D.lists(self.draw, self.out)
        (self.out / "measure.txt").write_bytes("".join(n + "\n" for n in m).encode())
        (self.out / "confirm.txt").unlink()
        with self.assertRaises(B.ChainError):
            D.run("measure", self.out, *self.args)
        with self.assertRaises(ValueError):
            S.select_files([("same.parquet", i) for i in range(30)])

    def test_wrong_hash(self):
        with patch.dict(S.LIST_SHA256, {"confirm": "0" * 64}):
            for call in (lambda: D.lists(self.draw, self.out, write=True),
                         lambda: D.run("measure", self.out, *self.args),
                         lambda: D.judge(*self.args),
                         lambda: D.judge(*self.args, selection=self.out / "judge.json")):
                with self.assertRaisesRegex(B.ChainError, "differs from the plan"):
                    call()

    def test_confirmation_gate(self):
        find = self.enterContext(patch.object(D, "find_shard"))
        path = self.out / "judge.json"

        def refused(selection=path):
            with self.assertRaises(B.ChainError):
                D.run("confirm", self.out, *self.args, selection=selection)
            find.assert_not_called()

        refused(None)
        lineage = D.context("measure", *self.args, None)[3]
        doc = {"lineage": lineage, "stamps_sha256": "abc", "files": 15,
               "bands": S.judge([handmade()]*5)["bands"]}
        data = B.canonical(B.clean_json(doc))
        path.write_bytes(data)
        refused()
        self.git.side_effect = [data, b"M judge.json"]
        refused()
        for key in ("code_sha256", "list_sha256"):
            bad = B.canonical(B.clean_json({**doc, "lineage": {**lineage, key: "stale"}}))
            self.git.side_effect = [bad, b""]
            path.write_bytes(bad)
            refused()
        path.write_bytes(data)
        self.git.side_effect = [data, b""]
        find.side_effect = lambda _, name: (name, name)
        with patch.object(B, "run_units") as batch:
            D.run("confirm", self.out, *self.args, selection=path)
            assert len(batch.call_args.args[1]) == 15
            assert (self.out / D.LOCK).is_file()
            self.git.side_effect = [data, b""]
            D.run("confirm", self.out, *self.args, selection=path)     # same --out resumes
            other = self.out / "second"
            D.lists(self.draw, other, write=True)
            self.git.side_effect = [data, b""]
            find.reset_mock()
            with self.assertRaisesRegex(B.ChainError, "another --out"):
                D.run("confirm", self.out, other, self.draw, self.cuts, selection=path)
            find.assert_not_called()
            assert batch.call_count == 2

    def outputs(self, key, selection=None):
        for name in self.names[key]:
            (self.out / name).write_bytes(name.encode())
        with patch.object(B, "run_units") as batch:
            D.run(key, self.out, *self.args, selection=selection)
        _, units, folder = batch.call_args.args
        folder.mkdir()
        hist = handmade()
        for unit in units:
            stem, want = unit["name"], unit["want"]
            p = folder / f"{stem}.npz"
            VP.save_npz_det(p, hist, want)
            stamp = {"format": B.STAMP_FORMAT, "step": D.STEP, "unit": stem, "complete": True,
                     "record": {"dirty": False}, "want": want, "files": {p.name: J.sha256_file(p)},
                     "sizes": {p.name: p.stat().st_size}}
            stamp["content_sha256"] = B.content_sha256(stamp)
            J.write_json_atomic(folder / unit["stamp"], stamp)
        return folder, units

    def test_judge_and_resume(self):
        folder, units = self.outputs("measure")
        with patch.object(J, "low_priority"):
            assert D.run("measure", self.out, *self.args)["totals"]["skipped"] == 15
        rep = D.judge(*self.args)
        assert rep["bands"]["G"]["model"]["estimator"] == "mean"
        path = self.out / "judge.json"
        data = path.read_bytes()
        assert json.loads(data) == rep
        self.git.side_effect = [data, b"", data, b"", data, b""]
        self.outputs("confirm", path)
        assert D.main(["confirm-judge", "--strata", str(self.draw), "--out", str(self.out),
                       "--selection", str(path), "--cut-cells", str(self.cuts)]) == 0
        result = json.loads((self.out / "confirm-judge.json").read_bytes())
        assert result["bands"]["G"]["confirmed"] and path.read_bytes() == data
        with self.assertRaisesRegex(B.ChainError, "already been judged"):
            D.judge(*self.args, selection=path)

        unit = units[-1]
        stamp = B.read_stamp(folder / unit["stamp"])
        for change in ({"set": "confirm"}, {"code_sha256": "stale"}, {"shard": "foreign"},
                       {"input_sha256": units[0]["want"]["input_sha256"]}):
            bad = {**stamp, "want": {**unit["want"], **change}}
            bad["content_sha256"] = B.content_sha256(bad)
            J.write_json_atomic(folder / unit["stamp"], bad)
            with self.assertRaises(B.ChainError):
                D.judge(*self.args)
        (folder / unit["stamp"]).unlink()
        with self.assertRaises(B.ChainError):
            D.judge(*self.args)
