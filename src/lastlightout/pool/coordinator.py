"""Desktop-local SQLite state machine and authenticated HTTP API."""

import hmac
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .protocol import (THERMAL_PAUSES, PoolError, canonical, digest, fields, fits, identifier, inventory,
                       number, plain_path, read_json, require, validate_job,
                       validate_data, validate_manifest, validate_progress, validate_resources,
                       validate_thermal, write_json)


def move_file(source, target):
    """Staging to results without a second write: rename on the same volume; copy (with
    fsync) only where rename fails, e.g. across volumes."""
    try:
        os.rename(source, target)
        return
    except OSError:
        if target.exists():
            raise
    with open(source, "rb") as stream, open(target, "xb") as out:
        shutil.copyfileobj(stream, out, 1024 * 1024)
        out.flush()
        os.fsync(out.fileno())


def check_content(directory, job):
    """Content barrier of the coordinator, independent of the producing process: results
    of fetch_reduce are re-read with the locked hold-out reader (zero held-out rows, row
    counts as recorded) before they are accepted."""
    if job["entry"] == "fetch_reduce":
        from .fetchreduce import verify_result
        verify_result(directory, job["args"])


class Coordinator:
    def __init__(self, database, storage, approved_commits, tokens, admin_token,
                 *, lease_s=600, clock=time.monotonic, wall_clock=time.time, worker_platforms=None,
                 release_backlog_max=3, allowed_list_sha256=None):
        self.storage = Path(storage)
        self.results = self.storage / "results"
        self.results.mkdir(parents=True, exist_ok=True)
        # Submissions are checked here, beside results/ on the same volume (so the final
        # rename stays a rename) but outside it: no reader of results/ sees an unchecked file.
        self.pending = self.storage / "pending"
        self.pending.mkdir(exist_ok=True)
        self.approved_commits = frozenset(approved_commits)
        self.tokens = dict(tokens)
        require(len({worker.casefold() for worker in self.tokens}) == len(self.tokens),
                "worker identifiers must be unique ignoring case")
        self.worker_platforms = dict.fromkeys(tokens, "windows-x86")
        self.worker_platforms.update(worker_platforms or {})
        require(self.worker_platforms.keys() == self.tokens.keys() and
                all(p in ("windows-x86", "kaggle-linux") for p in self.worker_platforms.values()),
                "invalid worker platform assignments")
        for worker in self.tokens:
            identifier(worker)
        require(all(isinstance(t, str) and t for t in [admin_token, *tokens.values()])
                and len(set([admin_token, *tokens.values()])) == len(tokens) + 1,
                "distinct nonempty tokens required")
        self.admin_token = admin_token
        # File lists a fetch_reduce job may name (its args.list_sha256); None: any, logged.
        self.allowed_list_sha256 = None
        if allowed_list_sha256 is not None:
            require(isinstance(allowed_list_sha256, (list, tuple, set, frozenset)) and all(
                isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in allowed_list_sha256),
                "allowed_list_sha256 must be a list of lowercase sha256 hex strings")
            self.allowed_list_sha256 = frozenset(allowed_list_sha256)
        self.lease_s = lease_s
        number(release_backlog_max, 1, 100000, integer=True)
        self.release_backlog_max = release_backlog_max
        self.clock = clock
        self.wall_clock = wall_clock
        self.lock = threading.RLock()
        Path(database).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(database, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS workers (
                id TEXT PRIMARY KEY, capabilities TEXT NOT NULL, seen REAL NOT NULL,
                progress TEXT, paused INTEGER NOT NULL DEFAULT 0, thermal TEXT, pause_reason TEXT
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, spec TEXT NOT NULL, state TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, attempt TEXT, worker TEXT,
                lease REAL, lease_mono REAL, manifest TEXT, error TEXT, queue_order INTEGER,
                release_streak INTEGER NOT NULL DEFAULT 0, release_progress REAL NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS attempts (
                id TEXT PRIMARY KEY, job TEXT NOT NULL, worker TEXT NOT NULL,
                claimed REAL NOT NULL, state TEXT NOT NULL, error TEXT,
                grace_used INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS data_versions (
                version TEXT PRIMARY KEY, manifest TEXT NOT NULL
            );
        """)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(workers)")}
        with self.db:
            for name in ("thermal", "pause_reason"):
                if name not in columns:
                    self.db.execute(f"ALTER TABLE workers ADD COLUMN {name} TEXT")
            job_columns = {row["name"] for row in self.db.execute("PRAGMA table_info(jobs)")}
            for name, definition in (("lease_mono", "REAL"), ("queue_order", "INTEGER"),
                                     ("release_streak", "INTEGER NOT NULL DEFAULT 0"),
                                     ("release_progress", "REAL NOT NULL DEFAULT 0")):
                if name not in job_columns:
                    self.db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")
            self.db.execute("UPDATE jobs SET queue_order=rowid WHERE queue_order IS NULL")
            if "grace_used" not in {row["name"] for row in self.db.execute("PRAGMA table_info(attempts)")}:
                self.db.execute("ALTER TABLE attempts ADD COLUMN grace_used INTEGER NOT NULL DEFAULT 0")
        self.live = {row["id"]: dict(row) for row in self.db.execute("SELECT * FROM workers")}
        self.leases = {}
        self.graced = set()
        for row in self.db.execute("""SELECT j.attempt,j.lease,j.lease_mono,a.grace_used FROM jobs j
                                      JOIN attempts a ON a.id=j.attempt WHERE j.state='running'"""):
            remaining = row["lease"] - self.wall_clock()
            if row["lease_mono"] is not None:
                # The monotonic clock is shared by processes on this boot. A
                # restart must not move that deadline even if wall time stalls.
                remaining = min(remaining, row["lease_mono"] - self.clock())
            # An old monotonic deadline or a backwards wall-clock step cannot
            # grant extra time. Only an unused, durable grace can do that.
            if not 0 <= remaining <= self.lease_s:
                remaining = 0
            self.leases[row["attempt"]] = self.clock() + remaining
            if row["grace_used"]:
                self.graced.add(row["attempt"])
        self.dirty = set()
        self.dirty_leases = set(self.leases)
        self.submitting = set()
        self.last_flush = self.clock()
        self.reconcile()
        self.last_tick = self.clock()
        self.last_wall = self.wall_clock()
        self._extend_leases(self.last_tick)
        with self.db:
            self._expire()
        self.last_cleanup = self.last_tick
        self.cleanup_staging()

    def close(self):
        with self.lock:
            self.db.close()

    def authenticate(self, worker, token, admin=False):
        expected = self.admin_token if admin else self.tokens.get(worker)
        return expected is not None and hmac.compare_digest(expected.encode(), token.encode())

    def enqueue(self, job):
        validate_job(job, self.approved_commits)
        if job["entry"] == "fetch_reduce":
            named = job["args"].get("list_sha256")
            if self.allowed_list_sha256 is not None:
                require(named in self.allowed_list_sha256, "fetch_reduce file list not allowed")
            else:
                logging.getLogger(__name__).warning(
                    "job %s: no allowed_list_sha256 configured, list_sha256=%s accepted",
                    job["job_id"], named)
        with self.lock, self.db:
            require(self.db.execute("SELECT 1 FROM jobs WHERE id=? COLLATE NOCASE", (job["job_id"],)).fetchone()
                    is None, "job already exists")
            if "data" in job:
                data = job["data"]
                version_dir = self.storage / "data" / data["version"]
                plain_path(version_dir)
                plain_path(version_dir / "manifest.json")
                stored = read_json(version_dir / "manifest.json")
                validate_data(stored)
                require(stored == data, "data version does not match the ingested manifest")
                encoded = canonical(data).decode()
                old = self.db.execute("SELECT manifest FROM data_versions WHERE version=? COLLATE NOCASE",
                                      (data["version"],)).fetchone()
                require(old is None or old["manifest"] == encoded, "immutable data version changed")
                self.db.execute("INSERT OR IGNORE INTO data_versions VALUES (?,?)",
                                (data["version"], encoded))
            self.db.execute("""INSERT INTO jobs(id,spec,state,queue_order)
                               VALUES (?,?,'open',(SELECT coalesce(max(queue_order),0)+1 FROM jobs))""",
                            (job["job_id"], canonical(job).decode()))
        return {"job_id": job["job_id"], "job_digest": digest(job)}

    def register(self, worker, capabilities):
        require(worker in self.tokens, "unknown worker")
        validate_resources(capabilities)
        require(capabilities["platform"] == self.worker_platforms[worker], "wrong worker platform")
        with self.lock, self.db:
            now = self.wall_clock()
            old = self.live.get(worker, {})
            row = dict(id=worker, capabilities=canonical(capabilities).decode(), seen=now,
                       progress=old.get("progress"), paused=old.get("paused", 0),
                       thermal=old.get("thermal"), pause_reason=old.get("pause_reason"))
            self.live[worker] = row
            self.db.execute("""INSERT INTO workers(id,capabilities,seen,progress,paused,thermal,pause_reason)
                VALUES (:id,:capabilities,:seen,:progress,:paused,:thermal,:pause_reason)
                ON CONFLICT(id) DO UPDATE SET capabilities=excluded.capabilities""", row)
            self.dirty.add(worker)
        return {"lease_s": self.lease_s}

    def _finish(self, row, state, error=None, manifest=None):
        self.db.execute("UPDATE attempts SET state=?,error=? WHERE id=?",
                        (state, error, row["attempt"]))
        job_state = state
        if state in ("lost", "error"):
            maximum = json.loads(row["spec"])["attempts_max"]
            job_state = "failed" if row["attempts"] >= maximum else "open"
        elif state == "released":
            job_state = "open"
            self.db.execute("UPDATE jobs SET attempts=max(0,attempts-1) WHERE id=?", (row["id"],))
            progress = self.live.get(row["worker"], {}).get("progress") if row["state"] == "running" else None
            progress = json.loads(progress) if progress else None
            value = (progress["step"] - 1 + progress["percent"] / 100) / progress["steps"] if progress else 0
            best = row["release_progress"]
            streak = 0 if value > best else row["release_streak"] + 1
            if streak >= self.release_backlog_max:
                self.db.execute("""UPDATE jobs SET queue_order=(SELECT max(queue_order)+1 FROM jobs)
                                   WHERE id=?""", (row["id"],))
                streak = 0
            self.db.execute("UPDATE jobs SET release_streak=?,release_progress=? WHERE id=?",
                            (streak, max(value, best), row["id"]))
        self.db.execute("""UPDATE jobs SET state=?,lease=NULL,lease_mono=NULL,error=?,manifest=?
                           WHERE id=?""", (job_state, error, manifest, row["id"]))
        self.leases.pop(row["attempt"], None)
        self.dirty_leases.discard(row["attempt"])
        self.graced.discard(row["attempt"])
        if job_state == "open":
            self.db.execute("UPDATE jobs SET attempt=NULL,worker=NULL WHERE id=?", (row["id"],))
        if row["worker"] in self.live:
            self.live[row["worker"]]["progress"] = None
            self.dirty.add(row["worker"])

    def _expire(self):
        now = self.clock()
        for row in self.db.execute("SELECT * FROM jobs WHERE state='running'").fetchall():
            if self.leases[row["attempt"]] <= now:
                self._finish(row, "lost", "lease expired")

    def _extend_leases(self, now):
        # Spend the one-time grace durably before renewing an in-memory lease.
        eligible = self.leases.keys() - self.graced
        with self.db:
            for attempt in eligible:
                self.db.execute("UPDATE attempts SET grace_used=1 WHERE id=?", (attempt,))
                self.db.execute("UPDATE jobs SET lease=?,lease_mono=? WHERE attempt=?",
                                (self.wall_clock() + self.lease_s, now + self.lease_s, attempt))
        for attempt in eligible:
            self.leases[attempt] = now + self.lease_s
            self.graced.add(attempt)
            self.dirty_leases.discard(attempt)

    def _check_gap(self):
        now, wall = self.clock(), self.wall_clock()
        elapsed, wall_elapsed = now - self.last_tick, wall - self.last_wall
        if elapsed > self.lease_s / 2 or abs(wall_elapsed - elapsed) > self.lease_s / 2:
            self._extend_leases(now)
        self.last_tick, self.last_wall = now, wall

    def tick(self):
        cleanup = False
        with self.lock, self.db:
            self._check_gap()
            self._expire()
            now = self.clock()
            if now - self.last_flush >= 60:
                for worker in self.dirty:
                    self.db.execute("""UPDATE workers SET seen=:seen,progress=:progress,
                                       paused=:paused,thermal=:thermal,pause_reason=:pause_reason
                                       WHERE id=:id""", self.live[worker])
                self.db.executemany("UPDATE jobs SET lease=?,lease_mono=? WHERE attempt=? AND state='running'",
                                    [(self.wall_clock() + max(0, self.leases[attempt] - now),
                                      self.leases[attempt], attempt)
                                     for attempt in self.dirty_leases])
                self.dirty.clear()
                self.dirty_leases.clear()
                self.last_flush = now
            if now - self.last_cleanup >= 3600:
                self.last_cleanup = now
                cleanup = True
        if cleanup:
            self.cleanup_staging()

    def claim(self, worker, capabilities=None):
        if capabilities is not None:
            validate_resources(capabilities)
        with self.lock, self.db:
            self._check_gap()
            self._expire()
        with self.lock, self.db:
            require(worker in self.live, "register first")
            record = self.live[worker]
            registered = json.loads(record["capabilities"])
            if capabilities is not None:
                require(all(capabilities[k] == registered[k] for k in ("platform", "env_lock", "gpu")),
                        "registration changed")
                require(all(capabilities[k] <= registered[k] for k in ("ram_gb", "disk_gb", "threads")),
                        "capability exceeds registration")
                registered = capabilities
            if record["thermal"]:
                registered = dict(registered, threads=min(registered["threads"],
                                                          json.loads(record["thermal"])["processes"]))
            if record["paused"] or self.db.execute(
                    "SELECT 1 FROM jobs WHERE worker=? AND state='running'", (worker,)).fetchone():
                return {"job": None}
            for row in self.db.execute("SELECT * FROM jobs WHERE state='open' ORDER BY queue_order,rowid").fetchall():
                job = json.loads(row["spec"])
                if "data" in job:
                    try:
                        validate_data(job["data"])
                    except PoolError:
                        self.db.execute("UPDATE jobs SET state='failed',error=? WHERE id=?",
                                        ("data version requires a new filtered ingest", row["id"]))
                        continue
                if job["commit"] not in self.approved_commits or not fits(job["requires"], registered):
                    continue
                attempt = uuid.uuid4().hex
                now = self.clock()
                lease = now + self.lease_s
                self.db.execute("""UPDATE jobs SET state='running',attempts=attempts+1,
                    attempt=?,worker=?,lease=?,lease_mono=?,error=NULL WHERE id=?""",
                                (attempt, worker, self.wall_clock() + self.lease_s, lease, row["id"]))
                self.db.execute("INSERT INTO attempts(id,job,worker,claimed,state,error) VALUES (?,?,?,?,'running',NULL)",
                                (attempt, row["id"], worker, self.wall_clock()))
                record.update(seen=self.wall_clock(), progress=None)
                self.dirty.add(worker)
                self.leases[attempt] = lease
                return {"job": job, "attempt_id": attempt, "job_digest": digest(job)}
            return {"job": None}

    def _current(self, worker, attempt):
        self._check_gap()
        row = self.db.execute("SELECT * FROM jobs WHERE attempt=? AND state='running'",
                              (attempt,)).fetchone()
        require(row is not None and row["worker"] == worker
                and self.leases[attempt] > self.clock(), "attempt no longer current")
        return row

    def heartbeat(self, worker, attempt=None, progress=None, paused=False, thermal=None, pause_reason=None):
        require(type(paused) is bool, "invalid paused flag")
        require(pause_reason is None or isinstance(pause_reason, str) and len(pause_reason) <= 500,
                "invalid pause reason")
        if progress is not None:
            validate_progress(progress)
        if thermal is not None:
            validate_thermal(thermal)
            require(thermal["throttle"] not in THERMAL_PAUSES or paused,
                    "thermal pause requires paused flag")
        with self.lock:
            require(worker in self.live, "register first")
            if thermal is not None:
                require(thermal["processes"] <= json.loads(self.live[worker]["capabilities"])["threads"],
                        "thermal process budget exceeds registration")
            if attempt is not None:
                self._current(worker, attempt)
                self.leases[attempt] = self.clock() + self.lease_s
                self.dirty_leases.add(attempt)
            self.live[worker].update(seen=self.wall_clock(), progress=canonical(progress).decode(),
                                     paused=int(paused), pause_reason=pause_reason)
            if thermal is not None:
                self.live[worker]["thermal"] = canonical(thermal).decode()
            self.dirty.add(worker)
        return {"ok": True}

    def fail(self, worker, attempt, error):
        require(isinstance(error, str) and 0 < len(error) <= 500, "invalid error")
        with self.lock, self.db:
            self._finish(self._current(worker, attempt), "error", error)
        return {"ok": True}

    def release(self, worker, attempt, error):
        require(isinstance(error, str) and 0 < len(error) <= 500, "invalid release reason")
        with self.lock, self.db:
            self._finish(self._current(worker, attempt), "released", error)
        return {"ok": True}

    def _verify_result(self, directory, job, attempt, expected=None, content=False):
        plain_path(directory)
        plain_path(directory / "result.json")
        manifest = read_json(directory / "result.json")
        validate_manifest(job, attempt, manifest)
        require(expected is None or manifest == expected, "result manifest changed")
        files = inventory(directory)
        del files["result.json"]
        require(files == manifest["files"], "result files changed")
        if content:
            check_content(directory, job)
        return manifest

    def submit(self, worker, manifest):
        require(isinstance(manifest, dict), "invalid manifest")
        attempt = manifest.get("attempt_id")
        with self.lock:
            accepted = self.db.execute("SELECT * FROM jobs WHERE attempt=? AND state='done'",
                                       (attempt,)).fetchone()
            if accepted is not None and accepted["worker"] == worker:
                require(json.loads(accepted["manifest"]) == manifest, "attempt already accepted")
                return {"ok": True, "already_done": True}
            row = self._current(worker, attempt)
            job = json.loads(row["spec"])
            if "data" in job:
                validate_data(job["data"])
            validate_manifest(job, attempt, manifest)
            require(attempt not in self.submitting, "submission already in progress")
            self.submitting.add(attempt)
        temporary = self.pending / (attempt + "-" + uuid.uuid4().hex)
        try:
            staging = self.storage / "staging" / worker / attempt
            plain_path(staging.parent)
            require(inventory(staging) == manifest["files"], "staging file set or hash mismatch")
            temporary.mkdir()
            for name in manifest["files"]:
                move_file(staging / name, temporary / name)
            require(inventory(temporary) == manifest["files"], "moved files changed")
            check_content(temporary, job)
            write_json(temporary / "result.json", manifest)
            with self.lock, self.db:
                current = self._current(worker, attempt)
                destination = self.results / job["job_id"]
                require(not destination.exists(), "result already exists")
                temporary.rename(destination)
                self._finish(current, "done", manifest=canonical(manifest).decode())
        finally:
            try:
                if temporary.exists():
                    # A rejected or interrupted submission gives the moved files back to
                    # staging (as copying left them there), then drops the rest.
                    for name in manifest["files"]:
                        try:
                            if (temporary / name).exists() and not (staging / name).exists():
                                os.rename(temporary / name, staging / name)
                        except OSError:
                            pass
                    shutil.rmtree(temporary)
            finally:
                with self.lock:
                    self.submitting.discard(attempt)
        return {"ok": True}

    def reconcile(self):
        with self.lock, self.db:
            for row in self.db.execute("SELECT * FROM jobs WHERE state IN ('done','running')").fetchall():
                directory = self.results / row["id"]
                if row["state"] == "running" and not directory.exists():
                    continue
                if row["state"] == "done" and not directory.exists():
                    self._finish(row, "released", "reconciliation: accepted result directory missing")
                    continue
                try:
                    manifest = self._verify_result(directory, json.loads(row["spec"]), row["attempt"],
                                                   json.loads(row["manifest"]) if row["manifest"] else None,
                                                   content=row["state"] == "running")
                except (OSError, ValueError, KeyError) as exc:
                    self._finish(row, "failed", f"reconciliation: {exc}", manifest=row["manifest"])
                else:
                    if row["state"] == "running":
                        self._finish(row, "done", manifest=canonical(manifest).decode())
        # Interrupted submissions: pending/ (and .pending-* inside results/ of older code).
        for parent, pattern in ((self.pending, "*"), (self.results, ".pending-*")):
            for directory in parent.glob(pattern):
                if (directory.is_dir() and not directory.is_symlink()
                        and directory.resolve().parent == parent.resolve()):
                    plain_path(directory)
                    shutil.rmtree(directory)

    def cleanup_staging(self):
        staging = self.storage / "staging"
        if not staging.is_dir():
            return
        try:
            plain_path(staging)
            with self.lock:
                current = set(self.leases) | self.submitting
            cutoff = self.wall_clock() - 86400
            for worker in staging.iterdir():
                try:
                    identifier(worker.name)
                    plain_path(worker)
                    if not worker.is_dir() or worker.resolve().parent != staging.resolve():
                        continue
                    for directory in worker.iterdir():
                        try:
                            if (not re.fullmatch(r"[0-9a-f]{32}", directory.name)
                                    or directory.name in current):
                                continue
                            info = plain_path(directory)
                            if (directory.is_dir() and info.st_mtime < cutoff
                                    and directory.resolve().parent == worker.resolve()):
                                shutil.rmtree(directory)
                        except (OSError, PoolError):
                            continue
                except (OSError, PoolError):
                    continue
        except (OSError, PoolError):
            pass

    def status(self):
        self.tick()
        with self.lock:
            counts = dict.fromkeys(("open", "running", "done", "failed"), 0)
            counts.update(dict(self.db.execute("SELECT state,count(*) FROM jobs GROUP BY state")))
            running = {r["worker"]: r["id"] for r in
                       self.db.execute("SELECT worker,id FROM jobs WHERE state='running'")}
            workers = [
                {"worker": worker, "heartbeat_age": max(0, self.wall_clock() - row["seen"]),
                 "job": running.get(worker), "paused": bool(row["paused"]),
                 "pause_reason": row["pause_reason"],
                 "thermal": json.loads(row["thermal"]) if row["thermal"] else None,
                 "progress": json.loads(row["progress"]) if row["progress"] and worker in running else None}
                for worker, row in sorted(self.live.items())
            ]
            failures = [dict(row) for row in self.db.execute(
                "SELECT id,error FROM jobs WHERE state='failed'")]
            return {"counts": counts, "workers": workers, "failures": failures}


class PoolServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, address, coordinator):
        self.coordinator = coordinator
        super().__init__(address, Handler)

    def service_actions(self):
        self.coordinator.tick()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, fmt, *args):
        pass

    def _reply(self, status, value):
        body = canonical(value)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._dispatch()

    def do_POST(self):
        self._dispatch()

    def _dispatch(self):
        coord = self.server.coordinator
        worker = self.headers.get("X-Worker", "")
        token = self.headers.get("Authorization", "").removeprefix("Bearer ")
        admin = self.path in ("/status", "/enqueue")
        if not coord.authenticate(worker, token, admin):
            self._reply(401, {"error": "unauthorized"})
            return
        try:
            if self.command == "GET" and self.path == "/status":
                result = coord.status()
            elif self.command == "POST":
                length = int(self.headers.get("Content-Length", "0"))
                number(length, 1, 4 * 1024 * 1024, integer=True)
                body = json.loads(self.rfile.read(length))
                require(isinstance(body, dict), "invalid body")
                if self.path == "/register":
                    result = coord.register(worker, body)
                elif self.path == "/claim":
                    fields(body, (), ("capabilities",))
                    result = coord.claim(worker, **body)
                elif self.path == "/heartbeat":
                    fields(body, (), ("attempt", "progress", "paused", "thermal", "pause_reason"))
                    result = coord.heartbeat(worker, **body)
                elif self.path == "/submit":
                    result = coord.submit(worker, body)
                elif self.path == "/fail":
                    fields(body, ("attempt", "error"))
                    result = coord.fail(worker, **body)
                elif self.path == "/release":
                    fields(body, ("attempt", "error"))
                    result = coord.release(worker, **body)
                elif self.path == "/enqueue":
                    result = coord.enqueue(body)
                else:
                    raise PoolError("unknown endpoint")
            else:
                raise PoolError("unknown endpoint")
        except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
            self._reply(409, {"error": str(exc)[:500]})
        else:
            self._reply(200, result)
