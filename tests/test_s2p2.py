"""Tests of S2P2 (src/lastlightout/s2p2.py, scripts/s2p2.py) on synthetic data only."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

from samplenames import shard  # noqa: E402
import s2_batch as B  # noqa: E402
import s2_j1 as J  # noqa: E402
import s2p1 as P  # noqa: E402
import s2p2 as D  # noqa: E402
import test_s2p1 as T  # noqa: E402
from lastlightout import s2p1 as S, s2p2 as M, synth, vproduct as VP  # noqa: E402

G, BP, RP = range(3)
LABEL, RANGE = "18-19", 5                       # make_rows puts every source at G 18.4
N_SRC = 2500
PLAIN = {"G": {LABEL: {"r": 0.}}, "BP": {LABEL: {"p": .08, "k": 15., "converged": True}},
         "RP": {LABEL: {"p": .08, "k": 15., "converged": True}}}


def outliers(rows, b, seed, shared=False):
    """8 % of the transits (or of whole visits, with one common deviation) at 15 sigma."""
    rng = np.random.default_rng(1000 + seed)
    flux = 10 ** (-.4 * (18.4 - synth.ZP[b]))
    if shared:
        n = np.tile(T.NS, rows.sid.size // T.NS.sum())
        extra = (rng.random(n.size) < .08) * rng.normal(0, 15 * .02 * flux, n.size)
        rows.f[b] += np.repeat(extra, n)
    else:
        rows.f[b] = flux + (rows.f[b] - flux) * np.where(rng.random(rows.sid.size) < .08, 15, 1)


def rows_first(seed):
    """G: shared offset, r = 1. BP: outliers. RP: outliers, errors understated by 2.5."""
    rows = T.make_rows(seed, N_SRC, offset=1.)
    other = T.make_rows(seed + 50, N_SRC, factor=2.5)
    rows.f[BP:], rows.e[BP:] = other.f[BP:], other.e[BP:]
    rows.e[BP] *= 2.5
    outliers(rows, BP, seed)
    outliers(rows, RP, seed + 50)
    return rows


def rows_second(seed):
    """Transit errors +-30 %. G: understated by 2.5. BP: outliers. RP: visit-shared outliers."""
    rows = T.make_rows(seed + 100, N_SRC, spread=.3)
    rows.e[G] /= 2.5
    outliers(rows, BP, seed)
    outliers(rows, RP, seed + 50, shared=True)
    return rows


@lru_cache
def first():
    return [S.file_histograms(rows_first(i), T.CFG, seed=i)[0] for i in range(5)]


@lru_cache
def first_params():
    files = first()
    return M.fit([h["visit_z"][1:, :, 0, 2, 0] for h in files], S.judge(files))


def simulate(make, params):
    par = M.param_array(params)
    return [M.file_histograms(make(i), T.CFG, par, seed=i)[0] for i in range(5)]


@lru_cache
def first_files():
    return simulate(rows_first, first_params())


def ranges(files, params):
    return [d["ranges"][LABEL] for d in M.select(files, params)["bands"].values()]


class Model(unittest.TestCase):
    def test_fit_and_prediction(self):
        params = first_params()
        assert params["G"] == {LABEL: {"r": 1.}}, params
        for band in ("BP", "RP"):
            fit = params[band][LABEL]
            assert fit["converged"] and abs(fit["p"] - .08) < .01 and abs(fit["k"] / 15 - 1) < .1, fit
        g, bp, rp = ranges(first_files(), params)
        for d, s in ((g, 1.), (bp, 1.), (rp, 2.5)):
            assert d["judged"] and abs(d["s"] / s - 1) < .04, d["s"]
            assert d["passes"], d
        for d in (bp, rp):
            assert abs(d["parameters"]["p"] / .08 - 1) < .25 and abs(d["parameters"]["k"] / 15 - 1) < .3
        assert abs(bp["classes"]["1"]["ratio"] - 1) < 1e-9 and not bp["classes"][">=8"]["judged"]

    def test_wrong_shared_part(self):
        d = ranges(simulate(rows_first, PLAIN), PLAIN)[G]
        assert d["judged"] and not d["passes"]
        assert not all(c["rule1"] for c in d["classes"].values())

    def test_unequal_errors_and_shared_outliers(self):
        single = [S.file_histograms(rows_second(i), T.CFG)[0]["visit_z"][1:, :, 0, 2, 0].copy()
                  for i in range(5)]
        params = {**M.fit(single, {"bands": {"G": {"ranges": {}}}}), "G": PLAIN["G"]}
        g, bp, rp = ranges(simulate(rows_second, params), params)
        assert g["passes"] and abs(g["s"] / 2.5 - 1) < .03, g
        assert bp["passes"], bp
        assert rp["judged"] and not rp["passes"]
        assert not any(rp["classes"][n]["rule3"] for n in ("3", "4", ">=5")), rp

    def test_noisy_baseline(self):
        """The singleton is compared with visits of twice its error: k is fitted too small."""
        n = np.array([1, 2, 2, 3, 3, 4, 5, 5])
        self.enterContext(patch.object(T, "NS", n))

        def rows(seed):
            r = T.make_rows(seed, N_SRC)
            rng = np.random.default_rng(1000 + seed)
            flux = 10 ** (-.4 * (18.4 - synth.ZP[BP]))
            twice = np.where(np.tile(np.repeat(n, n) > 1, N_SRC), 2, 1)
            wide = np.where(rng.random(twice.size) < .12, 12, 1)
            r.f[BP] = flux + (r.f[BP] - flux) * twice * wide
            r.e[BP] *= twice
            return r
        single = [S.file_histograms(rows(i), T.CFG)[0]["visit_z"][1:, :, 0, 2, 0].copy()
                  for i in range(5)]
        params = {**M.fit(single, {"bands": {"G": {"ranges": {}}}}), "RP": {}}
        fit = params["BP"][LABEL]
        d = M.select(simulate(rows, params), params)["bands"]["BP"]["ranges"][LABEL]
        cell = d["classes"]["4"]
        assert fit["k"] < 10 and d["parameters"]["k"] > fit["k"]
        assert cell["judged"] and cell["rule1"] and cell["rule3"], cell
        params["BP"][LABEL]["converged"] = False
        assert np.isnan(M.param_array(params)).all()
        empty = [{k: np.zeros(s, np.uint32) for k, s in M.shapes().items()}]
        assert not M.select(empty, params)["bands"]["BP"]["ranges"][LABEL]["judged"]

    def test_offset(self):
        def rows(seed):
            r = T.make_rows(seed, N_SRC)
            n = np.repeat(T.NS, T.NS)
            r.f[G, np.tile(n == 4, N_SRC)] *= 10 ** (.4 * .005)
            return r
        d = ranges(simulate(rows, PLAIN), PLAIN)[G]
        cell = d["classes"]["4"]
        assert cell["rule1"] and not cell["rule2"] and 3 < cell["median"] < 5.5, cell
        assert d["classes"]["1"]["rule2"] and not d["passes"]

    def test_observed_equals_s2p1(self):
        for old, new in zip(first(), first_files()):
            for b, mode in ((G, 1), (BP, 2), (RP, 2)):
                np.testing.assert_array_equal(old["visit_z"][b, RANGE, :, mode, 0],
                                              new["observed"][b, RANGE])

    def test_mixture_tail(self):
        """Values beyond the last bin are counted, not lost."""
        rng = np.random.default_rng(2)
        x = rng.normal(size=100_000) * np.where(rng.random(100_000) < .1, 40, 1)
        fit = M.fit_mixture(np.bincount([S._bin(v) for v in x], minlength=S.NBIN))
        assert abs(fit["p"] - .1) < .005 and abs(fit["k"] / 40 - 1) < .03, fit


def spread(files, models=None):
    """The same visits in three G ranges, so that a band can have a model. ``models``: keep
    only the chosen pair, as in confirmation outputs."""
    out = [{k: a.copy() for k, a in h.items()} for h in files]
    for h in out:
        for key in ("observed", "simulated"):
            h[key][:, 3:5] = h[key][:, 5:6]
        h["mmag"][3:5] = h["mmag"][5]
        if models:
            chosen = np.zeros(M.shapes(1)["simulated"], np.uint32)
            for b, band in enumerate(S.BANDS):
                for g, d in models[band]["ranges"].items():
                    pair = b and np.argmin([abs(p / d["p"] - 1) + abs(k / d["k"] - 1)
                                            for p, k in M.pairs(first_params()[band][LABEL])])
                    i = S.G_LABELS.index(g)
                    chosen[b, i, :, 0] = h["simulated"][b, i, :, pair]
            h["simulated"] = chosen
    return out


LABELS3 = S.G_LABELS[3:6]


class Selection(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(S, "N_BOOT", 20))

    def test_band_rules(self):
        params = {b: {g: d[LABEL] for g in LABELS3} for b, d in first_params().items()}
        empty = [{k: np.zeros(s, np.uint32) for k, s in M.shapes(n).items()} for n in (M.N_PAIR, 1)]
        files = spread(first_files()) + empty[:1]           # a file without sources
        frozen = {b: d["model"] for b, d in M.select(files, params)["bands"].items()}
        for band in S.BANDS:
            assert tuple(frozen[band]["ranges"]) == LABELS3
        par = M.frozen_array(frozen)
        assert np.isnan(par[:, [0, 1, 2, 6, 7]]).all() and np.isfinite(par[:, 3:6]).all()
        for h in files:                                     # two ranges are not enough
            h["observed"][:, 3] = 0
        assert all(d["model"] is None for d in M.select(files, params)["bands"].values())

        def confirmed(files, models=frozen):
            return [d["confirmed"] for d in M.confirm(files, models)["bands"].values()]

        files = spread(first_files(), frozen) + empty[1:]
        assert confirmed(files) == [True] * 3
        assert confirmed(files, {**frozen, "RP": None}) == [True, True, False]
        for scale, ok in ((1.15, True), (1.4, False)):      # 1 of 15 classes off by 13 %, or 29 %
            hist = [{k: a.copy() for k, a in h.items()} for h in files]
            for h in hist[:5]:
                x = h["simulated"][G, 3, 0, 0]
                k = np.flatnonzero(x)
                z = (S.EDGES[k] + S.EDGES[k + 1]) / 2 * scale
                h["simulated"][G, 3, 0, 0] = np.bincount([S._bin(v) for v in z], x[k], S.NBIN)
            assert confirmed(hist)[G] == ok
        # A fourth range without visits: 3 of 4 count. A fifth: 3 of 5 are too few.
        more = json.loads(json.dumps(frozen))
        for label, ok in (("19-20", True), (">=20", False)):
            for m in more.values():
                m["ranges"][label] = m["ranges"][LABEL]
            assert confirmed(files, more) == [ok] * 3
            if ok:      # the range without visits keeps no model
                assert "19-20" not in M.confirm(files, more)["bands"]["G"]["model"]["ranges"]
        for h in files:                                     # only three classes in one range
            h["observed"][:, 3, 2:4] = 0
        assert confirmed(files) == [False] * 3

    def test_invalid_models(self):
        good = {"ranges": {g: {"p": .1, "k": 9., "s": 1.} for g in LABELS3}}
        M.check_frozen({"G": None, "BP": good, "RP": None})
        bad = [{}, {"ranges": {}}, {"ranges": {**good["ranges"], "<13": good["ranges"][LABEL]}}]
        bad += [{"ranges": {**good["ranges"], LABEL: d}} for d in (
            {}, {"p": .1, "k": 9.}, {"p": .1, "k": 9., "s": None}, {"p": .1, "k": float("nan"), "s": 1.},
            {"p": .1, "k": 9., "s": 0.}, {"r": 1., "s": 1.})]
        for model in bad:
            with self.assertRaises(ValueError):
                M.confirm([], {"G": None, "BP": good, "RP": model})
        with self.assertRaises(ValueError):
            M.check_frozen(dict.fromkeys(S.BANDS))


class Shards(unittest.TestCase):
    def test_partitions(self):
        par = M.param_array(PLAIN)
        with self.assertRaises(VP.HoldoutViolation):
            M.file_histograms(T.make_rows(3, 1, cell=T.HELD), T.CFG, par)
        none = T.make_rows(3, 1).take(slice(0, 0))
        for rows, cuts in ((T.make_rows(3, 1, T.VAL), []), (T.make_rows(3, 1), [T.DEV]), (none, [])):
            h, c = M.file_histograms(rows, T.CFG, par, cuts)
            assert c["dev_sources"] == 0 and not any(a.any() for a in h.values())
        rows = T.make_rows(3, 8)
        h, _ = M.file_histograms(rows, T.CFG, par)
        small, _ = M.file_histograms(rows, {**T.CFG, "block_rows": 47}, par)
        for key in h:
            assert h[key].any() and np.array_equal(h[key], small[key])

    def test_loader(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.addCleanup(pa.set_cpu_count, pa.cpu_count())
        self.addCleanup(pa.set_memory_pool, pa.default_memory_pool())
        base = synth.make_table(n_sources=20, rows_per_source=50)
        params = {b: {g: d[LABEL] for g in S.G_LABELS[2:]} for b, d in PLAIN.items()}

        def in_cell(cell):
            i = base.column_names.index("source_id")
            sid = (cell << 43) + base.column(i).to_numpy() % (1 << 43)
            return base.set_column(i, base.schema.field(i), pa.array(sid))

        with tempfile.TemporaryDirectory() as td:
            for name, cells in (("a", (T.DEV, T.HELD, T.VAL)), ("b", (T.HELD,))):
                p = Path(td) / shard("ab".index(name))
                pq.write_table(pa.concat_tables([in_cell(c) for c in cells]), p)
                want = {"input_sha256": J.sha256_file(p), "config_sha256": B.config_sha(P.CONFIG),
                        "set": "measure"}
                job = {"path": p, "want": want, "cut_cells": [], "out_dir": td, "unit": name,
                       "params": params}
                counts = D.compute(job)["counts"]
                actual, _ = VP.load_npz(job["_tmp_files"][f"{name}.npz"])
                assert counts["held_out_rows_dropped"] == base.num_rows
                if name == "b":
                    assert counts["dev_rows"] == 0 and not actual["observed"].any()
                    continue
                seed = int(hashlib.sha256(b"a").hexdigest()[:16], 16)
                expected, _ = M.file_histograms(VP.extract_rows(in_cell(T.DEV)), T.CFG, M.param_array(params), seed=seed)
                assert actual["simulated"].any() and counts["dev_rows"] == base.num_rows
                for key in expected:
                    assert np.array_equal(actual[key], expected[key])


class Driver(unittest.TestCase):
    def setUp(self):
        first_files()       # cached; must be made before the shapes are patched below
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = p = Path(tmp.name)
        self.old, self.out = p / "s2p1", p / "s2p2"
        self.draw, self.cuts = p / "draw.csv", p / "cuts.csv"
        rows = [(f"a/{shard(i, k)}", f"B{i//3+1}D{i%3+1}") for i in range(15) for k in range(3)]
        self.draw.write_text("path,stratum\n" + "".join(f"{a},{b}\n" for a, b in rows))
        self.cuts.write_text("path,edge,cell\n")
        self.enterContext(patch.dict(S.LIST_SHA256, {
            key: hashlib.sha256("".join(n + "\n" for n in v).encode()).hexdigest()
            for key, v in zip(("measure", "confirm"), S.select_files(rows))}))
        self.enterContext(patch.dict(S.SHAPES, {"visit_z": (3, 8, 1, 3, 1, S.NBIN)}, clear=True))
        self.names, _ = P.lists(self.draw, self.old, write=True)
        for name in sum(self.names.values(), []):
            (p / name).write_bytes(name.encode())
        self.record(self.names["confirm"])
        self.args = (self.draw, self.cuts)
        self.enterContext(patch.object(S, "N_BOOT", 20))
        self.enterContext(patch.object(B, "git_state", return_value={
            "code_sha256": "current", "dirty": False, "commit": "abc"}))
        self.enterContext(patch.object(P, "ROOT", p))
        self.path = p / "experiments" / "S2P2" / "selection.json"
        self.enterContext(patch.object(D, "SELECTION", self.path))
        self.git = self.enterContext(patch.object(P.subprocess, "check_output",
                                                  side_effect=OSError("uncommitted")))

    def record(self, names):
        files = {n: {"sha256": J.sha256_file(self.root / n)} for n in sum(self.names.values(), [])}
        J.write_json_atomic(self.root / "result.json", {"files": files})
        keep = {n: files[n] for n in [*self.names["measure"], *names]}
        J.write_json_atomic(self.root / "result.json", {"files": keep})

    def commit(self, data, lock=True):
        def git(cmd, **_):
            if cmd[1] != "show":
                return b""
            if not cmd[2].endswith(D.LOCK):
                return data
            if lock:
                return self.path.with_name(D.LOCK).read_bytes()
            raise OSError("uncommitted")
        self.git.side_effect = git

    def outputs(self, module, out, key, hists, selection=None):
        with patch.object(B, "run_units") as batch:
            module.run(key, self.root, out, *self.args, selection=selection)
        _, units, folder = batch.call_args.args
        folder.mkdir()
        for i, unit in enumerate(units):
            stem, want = unit["name"], unit["want"]
            p = folder / f"{stem}.npz"
            VP.save_npz_det(p, hists[i % len(hists)], want)
            stamp = {"format": B.STAMP_FORMAT, "step": module.STEP, "unit": stem, "complete": True,
                     "record": {"dirty": False}, "want": want, "files": {p.name: J.sha256_file(p)},
                     "sizes": {p.name: p.stat().st_size}}
            stamp["content_sha256"] = B.content_sha256(stamp)
            J.write_json_atomic(folder / unit["stamp"], stamp)
        return folder, units

    def refused(self, text, call, *args, **kwargs):
        with self.assertRaisesRegex(B.ChainError, text):
            call(*args, **kwargs)

    def test_chain(self):
        # fit from S2P1 outputs
        hists = []
        for h in first():
            z = np.zeros(S.SHAPES["visit_z"], np.uint32)
            z[:, 3:6, 0, 2, 0] = h["visit_z"][:, 5:6, 0, 2, 0]
            hists.append({"visit_z": z})
        folder, units = self.outputs(P, self.old, "measure", hists)
        stamps = {u["name"]: B.read_stamp(folder / u["stamp"]) for u in units}
        old = {"lineage": P.context("measure", self.old, *self.args, None)[3],
               "stamps_sha256": "wrong",
               "bands": {"G": {"ranges": {g: {"fits": {"mean": {"r": 1.}}} for g in LABELS3}}}}
        J.write_json_atomic(self.old / "judge.json", old)
        self.refused("does not belong", D.fit, self.old, self.out, *self.args)
        old["stamps_sha256"] = B.stamps_set_sha(stamps)
        J.write_json_atomic(self.old / "judge.json", old)
        assert D.main(["fit", "--s2p1", str(self.old), "--out", str(self.out), "--strata",
                       str(self.draw), "--cut-cells", str(self.cuts)]) == 0
        params = json.loads((self.out / "params.json").read_bytes())["bands"]
        for b in S.BANDS:
            assert tuple(params[b]) == LABELS3
        assert abs(params["BP"][LABEL]["k"] / first_params()["BP"][LABEL]["k"] - 1) < 1e-3

        # measurement: only the shards of S2P1; resumed and judged
        first_name = self.root / self.names["measure"][0]
        content = first_name.read_bytes()
        first_name.write_bytes(b"another shard")
        (self.root / "result.json").unlink()
        self.refused("not the measure shard", D.run, "measure", self.root, self.out, *self.args)
        first_name.write_bytes(content)
        self.record(self.names["confirm"])
        folder, units = self.outputs(D, self.out, "measure", spread(first_files()))
        with patch.object(J, "low_priority"):
            m = D.run("measure", self.root, self.out, *self.args)
        assert m["totals"]["skipped"] == 15
        report = D.judge(self.out, *self.args)
        frozen = {b: d["model"] for b, d in report["bands"].items()}
        assert all(frozen.values())
        path, lock = self.path, self.path.with_name(D.LOCK)
        data = path.read_bytes()

        # confirmation gate
        def confirm(out=self.out, selection=path):
            return D.run("confirm", self.root, out, *self.args, selection=selection)

        def committed(doc):
            path.write_bytes(B.canonical(doc))
            self.commit(path.read_bytes())

        with patch.object(P, "find_shard") as find:
            self.refused("requires --selection", confirm, selection=None)
            self.refused("must be committed", confirm)
            self.commit(data + b" ")
            self.refused("differs from HEAD", confirm)
            self.commit(data)
            copy = self.root / "selection.json"
            copy.write_bytes(data)
            self.refused("requires --selection", confirm, selection=copy)
            for key in ("code_sha256", "list_sha256", "params_sha256"):
                committed({**report, "lineage": {**report["lineage"], key: "stale"}})
                self.refused("stale selection", confirm)
            bad = json.loads(data)
            bad["bands"]["RP"]["model"] = {}
            committed(bad)
            with self.assertRaisesRegex(ValueError, "invalid frozen"):
                confirm()
            bad = json.loads(data)
            bad["bands"]["RP"]["model"]["ranges"][LABEL]["s"] *= 1.01
            committed(bad)
            self.refused("does not follow", confirm)
            assert not lock.exists()
            path.write_bytes(data)
            self.commit(data, lock=False)
            self.refused("commit and push", confirm)        # writes the lock, opens nothing
            assert lock.is_file() and not find.called
            self.commit(data)
            find.side_effect = lambda *_: self.assertTrue(lock.is_file()) or self.fail("opened")
            with self.assertRaisesRegex(AssertionError, "opened"):
                confirm()                                   # the lock exists before any shard is read

        # confirmation shards: recorded, and none of the measurement
        self.record(self.names["confirm"][1:])
        with self.assertRaises((B.ChainError, KeyError)):
            confirm()
        name = self.root / self.names["confirm"][0]
        keep = name.read_bytes()
        name.write_bytes(first_name.read_bytes())
        self.record(self.names["confirm"])
        self.refused("not the confirm shard", confirm)
        (self.root / "result.json").unlink()
        name.write_bytes(keep)
        self.refused("no entry", confirm)
        self.record(self.names["confirm"])
        folder2, units2 = self.outputs(D, self.out, "confirm", spread(first_files(), frozen), path)
        assert units2[0]["job"]["params"] == frozen

        # another --out, even with a copy of the measurement, and a changed lock
        second = self.root / "second"
        shutil.copytree(self.out, second, ignore=shutil.ignore_patterns("confirm"))
        self.refused("another selection or --out", confirm, second)
        held = json.loads(lock.read_bytes())
        for key in held:
            J.write_json_atomic(lock, {**held, key: "x"})
            self.refused("another selection or --out", confirm)
        J.write_json_atomic(lock, held)
        self.refused("selection is fixed", D.judge, self.out, *self.args)

        # once only
        result = D.confirm_judge(self.out, *self.args, selection=path)
        assert all(d["confirmed"] for d in result["bands"].values()) and path.read_bytes() == data
        self.refused("already been judged", D.confirm_judge, self.out, *self.args, selection=path)
        self.refused("already been judged", confirm)

        # the measurement judgement refuses confirmation outputs
        lock.unlink()
        keep = (folder / units[0]["stamp"]).read_bytes()
        for want in (units2[0]["want"], {**units[0]["want"], "set": "confirm"}):
            bad = {**json.loads(keep), "want": want}
            bad["content_sha256"] = B.content_sha256(bad)
            J.write_json_atomic(folder / units[0]["stamp"], bad)
            self.refused("foreign", D.judge, self.out, *self.args)
        shutil.rmtree(folder)
        folder2.rename(folder)
        self.refused("unexpected", D.judge, self.out, *self.args)


if __name__ == "__main__":
    unittest.main()
