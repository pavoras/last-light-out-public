"""Tests of S2P3 (src/lastlightout/s2p3.py, scripts/s2p3.py) on synthetic data only."""
import hashlib
import json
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
import s2p2 as D2  # noqa: E402
import s2p3 as D  # noqa: E402
import test_s2p1 as T  # noqa: E402
from lastlightout import s2p1 as S, s2p3 as M, synth, vproduct as VP  # noqa: E402

BP, RP = 1, 2
LABEL, RANGE = "18-19", 5                       # make_rows puts every source at G 18.4
LABELS3 = S.G_LABELS[3:6]
PARAMS = {b: {LABEL: {"p": .08, "k": 15.}} for b in M.BANDS}


def rows(seed, n_src=2500):
    """Deviations of 15 sigma. BP: 6 % of the transits and 2 % of whole visits. RP: 8 % of
    the transits, no whole visits."""
    r = T.make_rows(seed, n_src)
    rng = np.random.default_rng(1000 + seed)
    n = np.tile(T.NS, n_src)
    for b, single, whole in ((BP, .06, .02), (RP, .08, 0.)):
        flux = 10 ** (-.4 * (18.4 - synth.ZP[b]))
        shared = (rng.random(n.size) < whole) * rng.normal(0, 15 * .02 * flux, n.size)
        r.f[b] = (flux + (r.f[b] - flux) * np.where(rng.random(r.sid.size) < single, 15, 1)
                  + np.repeat(shared, n))
    return r


@lru_cache
def files():
    par = M.param_array(PARAMS)
    return [M.file_histograms(rows(i), T.CFG, par, seed=i)[0] for i in range(5)]


class Model(unittest.TestCase):
    def test_q_and_prediction(self):
        report = M.select(files(), PARAMS)["bands"]
        bp, rp = (report[b]["ranges"][LABEL] for b in M.BANDS)
        assert abs(bp["parameters"]["q"] - .02) < .006, bp["parameters"]
        assert rp["parameters"]["q"] == 0, rp["parameters"]
        for d in (bp, rp):
            assert abs(d["parameters"]["s"] - 1) < .04 and not d["q_at_upper_end"]
            for n in "234":
                c = d["classes"][n]
                assert c["judged"] and c["rule1"] and c["rule3"] is not False, c
            assert d["passes"], d

    def test_single_share(self):
        """The share of deviating single transits stays P, whatever q is."""
        h = sum(f["simulated"][BP, RANGE] for f in files())
        assert np.isclose(M.param_array(PARAMS)[BP, RANGE, -1], (.08, 15., .06)).all()
        one, long = ([S.beyond5(x) for x in h[c]] for c in (0, 5))
        assert max(one) / min(one) < 1.1, one           # P + q would give a factor of 1.75
        assert long[0] < .002 and .035 < long[-1] < .06, long
        # Large shares and k: almost every deviation lies beyond 5. Independent events, with
        # P - q for the transits, would give .15 + .15 - .15^2 = .278 instead of .3.
        par = np.full((3, 8, 1, 3), np.nan)
        par[BP, RANGE, 0] = .3, 1000., .15
        one = sum(M.file_histograms(rows(i), T.CFG, par, seed=i)[0]["simulated"][BP, RANGE, 0, 0]
                  for i in range(5))
        assert abs(S.beyond5(one) - .3) < .008, S.beyond5(one)

    def test_middle_classes_do_not_enter(self):
        changed = [{k: a.copy() for k, a in h.items()} for h in files()]
        for h in changed:
            for a in h.values():
                a[:, :, 1:4] = 0
                a[:, :, 1:4, ..., 100] = 5000
        for b in (BP, RP):
            d = PARAMS["BP"][LABEL]
            assert M.calibrate(changed, b, RANGE, d) == M.calibrate(files(), b, RANGE, d)

    def test_q_limit(self):
        par = M.param_array({"BP": {LABEL: {"p": .02, "k": 9.}}, "RP": {}})
        assert np.isfinite(par[BP, RANGE, :5]).all() and np.isnan(par[BP, RANGE, 5:]).all()
        assert np.isnan(np.delete(par, BP, axis=0)).all()


class Shards(unittest.TestCase):
    def test_partitions(self):
        par = M.param_array(PARAMS)
        with self.assertRaises(VP.HoldoutViolation):
            M.file_histograms(T.make_rows(3, 1, cell=T.HELD), T.CFG, par)
        none = T.make_rows(3, 1).take(slice(0, 0))
        for r, cuts in ((T.make_rows(3, 1, T.VAL), []), (T.make_rows(3, 1), [T.DEV]), (none, [])):
            h, c = M.file_histograms(r, T.CFG, par, cuts)
            assert c["dev_sources"] == 0 and not any(a.any() for a in h.values())
        h, _ = M.file_histograms(rows(3, 8), T.CFG, par)
        small, _ = M.file_histograms(rows(3, 8), {**T.CFG, "block_rows": 47}, par)
        for key in h:
            assert h[key].any() and np.array_equal(h[key], small[key])

    def test_loader(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.addCleanup(pa.set_cpu_count, pa.cpu_count())
        self.addCleanup(pa.set_memory_pool, pa.default_memory_pool())
        base = synth.make_table(n_sources=20, rows_per_source=50)
        params = {b: {g: PARAMS[b][LABEL] for g in S.G_LABELS[2:]} for b in M.BANDS}

        def in_cell(cell):
            i = base.column_names.index("source_id")
            sid = (cell << 43) + base.column(i).to_numpy() % (1 << 43)
            return base.set_column(i, base.schema.field(i), pa.array(sid))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / shard(0)
            pq.write_table(pa.concat_tables([in_cell(c) for c in (T.DEV, T.HELD, T.VAL)]), p)
            want = {"input_sha256": J.sha256_file(p), "config_sha256": B.config_sha(P.CONFIG),
                    "set": "measure"}
            job = {"path": p, "want": want, "cut_cells": [], "out_dir": td, "unit": "a", "params": params}
            counts = D.compute(job)["counts"]
            actual, _ = VP.load_npz(job["_tmp_files"]["a.npz"])
            assert counts["held_out_rows_dropped"] == counts["dev_rows"] == base.num_rows
            seed = int(hashlib.sha256(b"a").hexdigest()[:16], 16)
            expected, _ = M.file_histograms(VP.extract_rows(in_cell(T.DEV)), T.CFG,
                                            M.param_array(params), seed=seed)
            for key in expected:
                assert expected[key].any() and np.array_equal(actual[key], expected[key])


def spread(models=None):
    """The same visits in three G ranges; ``models``: only the chosen q, as in confirmation."""
    out = []
    for f in files():
        h = {k: a.copy() for k, a in f.items()}
        for a in h.values():
            a[:, 3:5] = a[:, 5:6]
        if models:
            chosen = np.zeros(M.shapes(1)["simulated"], np.uint32)
            for band, m in models.items():
                b, q = S.BANDS.index(band), m["ranges"][LABEL]["q"]
                chosen[b, 3:6, :, 0] = h["simulated"][b, 3:6, :, M.Q_GRID.index(q)]
            h["simulated"] = chosen
        out.append(h)
    return out


class Confirmation(unittest.TestCase):
    def test_ranges_that_count(self):
        """Four frozen ranges, one without visits: the model keeps three, each with its q."""
        self.enterContext(patch.object(S, "N_BOOT", 20))
        params = {b: {g: PARAMS[b][LABEL] for g in LABELS3} for b in M.BANDS}
        frozen = {b: d["model"] for b, d in M.select(spread(), params)["bands"].items()}
        hists = spread(frozen)
        more = {b: {"ranges": {**m["ranges"], ">=20": m["ranges"][LABEL]}} for b, m in frozen.items()}
        for band, d in M.confirm(hists, more)["bands"].items():
            assert d["confirmed"] and d["ranges_counted"] == 3 and len(d["ranges"]) == 4
            assert d["model"] == frozen[band] and "q" in d["model"]["ranges"][LABEL]


class Driver(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = p = Path(tmp.name)
        self.old, self.out = p / "s2p2", p / "s2p3"
        self.draw, self.cuts = p / "draw.csv", p / "cuts.csv"
        table = [(f"a/{shard(i, k)}", f"B{i//3+1}D{i%3+1}") for i in range(15) for k in range(4)]
        self.draw.write_text("path,stratum\n" + "".join(f"{a},{b}\n" for a, b in table))
        self.cuts.write_text("path,edge,cell\n")
        measure, used = S.select_files(table)
        self.names = {"measure": measure, "used": used, "confirm": M.third_files(table)}
        sha = {k: hashlib.sha256("".join(n + "\n" for n in v).encode()).hexdigest()
               for k, v in self.names.items()}
        self.enterContext(patch.dict(S.LIST_SHA256, {"measure": sha["measure"], "confirm": sha["used"]}))
        self.enterContext(patch.object(M, "CONFIRM_SHA256", sha["confirm"]))
        self.enterContext(patch.object(S, "N_BOOT", 20))
        everything = sum(self.names.values(), [])
        for name in everything:
            (p / name).write_bytes(name.encode())
        self.record(everything)
        self.args = (self.draw, self.cuts)
        self.enterContext(patch.object(B, "git_state", return_value={
            "code_sha256": "current", "dirty": False, "commit": "abc"}))
        self.enterContext(patch.object(P, "ROOT", p))
        self.path = p / "experiments" / "S2P3" / "selection.json"
        self.lock = self.path.with_name(D.LOCK)
        self.enterContext(patch.object(D, "SELECTION", self.path))
        self.enterContext(patch.object(D2, "SELECTION", p / "experiments" / "S2P2" / "selection.json"))
        self.head = {}                              # committed files

        def git(cmd, **_):
            if cmd[1] != "show":
                return b""
            if cmd[2] not in self.head:
                raise OSError("uncommitted")
            return self.head[cmd[2]]
        self.enterContext(patch.object(P.subprocess, "check_output", side_effect=git))

    def record(self, names):
        J.write_json_atomic(self.root / "result.json", {"files": {
            n: {"sha256": J.sha256_file(self.root / n)} for n in names}})

    def commit(self, path):
        self.head["HEAD:" + path.relative_to(self.root).as_posix()] = path.read_bytes()

    def stamp(self, folder, step, stem, want, hist=None):
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / f"{stem}.npz"
        VP.save_npz_det(p, hist or {"x": np.zeros(1)}, want)
        st = {"format": B.STAMP_FORMAT, "step": step, "unit": stem, "complete": True,
              "record": {"dirty": False}, "want": want, "files": {p.name: J.sha256_file(p)},
              "sizes": {p.name: p.stat().st_size}}
        st["content_sha256"] = B.content_sha256(st)
        J.write_json_atomic(folder / B.stamp_name(stem, step), st)
        return st

    def outputs(self, key, hists, selection=None):
        with patch.object(B, "run_units") as batch:
            D.run(key, self.root, self.out, *self.args, selection=selection)
        _, units, folder = batch.call_args.args
        for i, u in enumerate(units):
            self.stamp(folder, D.STEP, u["name"], u["want"], hists[i % len(hists)])
        return units

    def s2p2_results(self):
        """params.json, confirmation stamps and the two committed results of S2P2."""
        self.old.mkdir()
        inputs = {Path(n).stem: J.sha256_file(self.root / n) for n in self.names["measure"]}
        J.write_json_atomic(self.old / "params.json", {"s2p1_inputs": inputs})
        ranges = {g: {"passes": False, "parameters": {"p": .08, "k": 15., "s": 1.}} for g in LABELS3}
        D2.SELECTION.parent.mkdir(parents=True)
        J.write_json_atomic(D2.SELECTION, {
            "lineage": {"params_sha256": J.sha256_file(self.old / "params.json")},
            "bands": {b: {"model": None, "ranges": {**ranges, ">=20": {"judged": False}}} for b in S.BANDS}})
        lineage = {"set": "confirm", "selection_sha256": J.sha256_file(D2.SELECTION)}
        stamps = {Path(n).stem: self.stamp(
            self.old / "confirm", D2.STEP, Path(n).stem,
            {**lineage, "shard": Path(n).stem, "input_sha256": J.sha256_file(self.root / n)})
            for n in self.names["used"]}
        confirmation = D2.SELECTION.with_name("confirmation.json")
        J.write_json_atomic(confirmation, {"lineage": lineage, "stamps_sha256": B.stamps_set_sha(stamps)})
        return confirmation

    def refused(self, text, call, *args, **kwargs):
        with self.assertRaisesRegex((B.ChainError, ValueError), text):
            call(*args, **kwargs)

    def test_lists(self):
        assert len(set(sum(self.names.values(), []))) == 45
        with patch.object(M, "CONFIRM_SHA256", "0" * 64):
            self.refused("differs from the plan", D.lists, self.draw)

    def test_chain(self):
        def fit():
            return D.fit(self.old, self.out, *self.args)

        confirmation = self.s2p2_results()
        self.refused("must be committed", fit)
        self.commit(D2.SELECTION)
        self.commit(confirmation)
        params = (self.old / "params.json").read_bytes()
        (self.old / "params.json").write_bytes(params + b" ")
        self.refused("do not belong", fit)
        (self.old / "params.json").write_bytes(params)
        doc = fit()
        assert doc["bands"] == {b: {g: {"p": .08, "k": 15.} for g in LABELS3} for b in M.BANDS}

        # an edited params.json is refused by every later command
        good = (self.out / "params.json").read_bytes()
        stem = Path(self.names["measure"][0]).stem
        for change in (lambda d: d["bands"]["RP"][LABEL].update(p=.09),
                       lambda d: d["bands"]["BP"][LABEL].update(k=14.),
                       lambda d: d["inputs"]["measure"].update({stem: "0" * 64}),
                       lambda d: d["inputs"]["used"].popitem()):
            bad = json.loads(good)
            change(bad)
            J.write_json_atomic(self.out / "params.json", bad)
            for call in (lambda: D.run("measure", self.root, self.out, *self.args),
                         lambda: D.judge(self.out, *self.args),
                         lambda: D.confirm_judge(self.out, *self.args, selection=self.path)):
                self.refused("edited params.json", call)
        (self.out / "params.json").write_bytes(good)

        # measurement: the shards of S2P1 only
        name = self.root / self.names["measure"][0]
        name.write_bytes(b"another shard")
        self.record(sum(self.names.values(), []))
        self.refused("not the measure shard", D.run, "measure", self.root, self.out, *self.args)
        name.write_bytes(name.name.encode())
        self.record(sum(self.names.values(), []))
        units = self.outputs("measure", spread())
        report = D.judge(self.out, *self.args)
        frozen = {b: d["model"] for b, d in report["bands"].items()}
        assert set(frozen) == set(M.BANDS) and all(frozen.values())
        data = self.path.read_bytes()

        def confirm(out=self.out, selection=self.path):
            return D.run("confirm", self.root, out, *self.args, selection=selection)

        def committed(change):
            bad = json.loads(data)
            change(bad)
            self.path.write_bytes(B.canonical(bad))
            self.commit(self.path)

        # gate: nothing is opened and no lock written before the selection is proven
        with patch.object(P, "find_shard", side_effect=AssertionError("opened")):
            self.refused("requires --selection", confirm, selection=None)
            self.refused("requires --selection", confirm, selection=D2.SELECTION)
            self.refused("must be committed", confirm)
            committed(lambda d: d["lineage"].update(params_sha256="stale"))
            self.refused("stale selection", confirm)
            for model in ({}, {"ranges": {}}, {"ranges": {g: {"p": .08, "k": 15., "s": 1.} for g in LABELS3}}):
                committed(lambda d: d["bands"]["RP"].update(model=model))
                self.refused("invalid frozen", confirm)
            committed(lambda d: d["bands"]["BP"]["model"]["ranges"][LABEL].update(q=.04))
            self.refused("does not follow", confirm)
            assert not self.lock.exists()
            self.path.write_bytes(data)
            self.commit(self.path)
            self.refused("commit and push", confirm)
            assert self.lock.is_file()
            self.commit(self.lock)
            with self.assertRaisesRegex(AssertionError, "opened"):
                confirm()

        # confirmation shards: recorded, and in no earlier step
        name = self.root / self.names["confirm"][0]
        for key in ("measure", "used"):
            name.write_bytes(self.names[key][3].encode())
            self.record(sum(self.names.values(), []))
            self.refused("not the confirm shard", confirm)
        name.write_bytes(name.name.encode())
        (self.root / "result.json").unlink()
        self.refused("no entry", confirm)
        self.record(sum(self.names.values(), []))
        units2 = self.outputs("confirm", spread(frozen), self.path)
        assert units2[0]["job"]["params"] == frozen

        # one lock, one --out, once
        held = self.lock.read_bytes()
        for key in json.loads(held):
            J.write_json_atomic(self.lock, {**json.loads(held), key: "x"})
            self.refused("another selection or --out", confirm)
        self.lock.write_bytes(held)
        self.refused("selection is fixed", D.judge, self.out, *self.args)
        result = D.confirm_judge(self.out, *self.args, selection=self.path)
        for b, d in result["bands"].items():
            assert d["confirmed"] and d["model"] == frozen[b]
        done, local = self.path.with_name(D.DONE), self.out / "confirm-judge.json"
        assert json.loads(done.read_bytes()) == {"confirm_judge_sha256": J.sha256_file(local)}
        content = local.read_bytes()
        local.unlink()                              # the local result is not what blocks a replay
        self.refused("is complete", D.confirm_judge, self.out, *self.args, selection=self.path)
        self.refused("is complete", confirm)
        local.write_bytes(content)
        done.unlink()
        self.refused("already been judged", D.confirm_judge, self.out, *self.args, selection=self.path)
        self.refused("already been judged", confirm)

        # the measurement judgement refuses confirmation outputs
        self.lock.unlink()
        self.stamp(self.out / "measure", D.STEP, units[0]["name"], {**units[0]["want"], "set": "confirm"})
        self.refused("foreign", D.judge, self.out, *self.args)


if __name__ == "__main__":
    unittest.main()
