"""Folder for compiled functions that belongs to the code in use.

numba keeps a compiled function until the file that defines it changes, not when a function it calls has changed in another file.
A program therefore has this line after its change of ``sys.path`` and before all other imports of this repository::

    import compiled; compiled.start(__name__)  # noqa: E402,E702

``start`` sets NUMBA_CACHE_DIR to a folder named by the hash of all files in src/lastlightout and scripts. A folder set by the caller
is kept. In a program that was started, not imported and not a worker, the functions of the search and of the completeness are then
compiled, once per folder: workers find them there.
"""
import os
import sys
import tempfile
from pathlib import Path

import s2_j1 as J

ROOT = Path(__file__).resolve().parents[1]
CACHES = Path(tempfile.gettempdir()) / "lastlightout-numba" / "all"
VARIABLE, DONE = "NUMBA_CACHE_DIR", "llo-compiled-"


def code(root=ROOT):
    """Hash of all source files."""
    root = Path(root)
    return J.code_sha256(root, sorted(p.relative_to(root).as_posix() for d in ("src/lastlightout", "scripts") for p in (root / d).rglob("*.py")))


def start(name, root=ROOT, caches=CACHES):
    main, sha = name == "__main__", code(root)[:16]
    if not os.environ.get(VARIABLE):
        if "numba" in sys.modules:
            if main:
                raise RuntimeError("numba was imported before its folder was set")
            return
        os.environ[VARIABLE] = str(Path(caches) / sha)
    if main:
        done = Path(os.environ[VARIABLE]) / (DONE + sha)
        if not done.is_file():
            warm()
            done.parent.mkdir(parents=True, exist_ok=True)
            done.touch()


def warm():
    """Calls the functions with a few made-up stars, in the types of the real ones (series read from a file cannot be written to)."""
    import numpy as np
    import t013 as Q
    import t016_forecast as X
    from lastlightout import t016 as W, t022 as Z
    (table, rule), n, rng = X.model(), 40, np.random.default_rng(1)
    off, med = np.arange(4, dtype=np.int64) * n, np.full(3, 17.0)
    vis = [np.sort(rng.uniform(1700, 3600, (3, n)), 1).ravel(), rng.normal(17, .004, 3 * n), np.full(3 * n, .004), np.full(3 * n, 2)]
    for v in (*vis, med):
        v.flags.writeable = False
    tcfg = Q.load_config()
    a, (o, t, x, p) = W.described(off, *vis, table, tcfg, rule, 4)
    Z.faint_visits(o, x, p, rule.l_min, rule.faint_mag, rule.s_min, rule.cn, rule.min_outside, rule.min_outside_frac)
    one = rule._replace(k_min=np.array([4]))
    Z.count(o, t, x, p, Z.seeds("warm", "blocks", np.arange(3)), 2, 30.0, .01, one, 4, [5.0], 1, 1000)
    curve = np.array([[14.0, 21.0], [-3.0, -1.5]])
    new = W.plant(off, *vis, med, table, W.EDGES, np.arange(3), np.full(3, 2000.0), np.full(3, 300.0), np.full(3, .3), 0, *curve, 5.0)
    W.described(*new, table, tcfg, rule, 4)
