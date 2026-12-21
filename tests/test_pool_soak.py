"""Localhost process integration and an opt-in one-hour write-accounting soak."""

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

import pytest

from lastlightout.pool.protocol import Client, hash_file, read_json, write_json
from lastlightout.pool.resources import psutil
from lastlightout.pool.worker import checkout


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def no_network(monkeypatch):
    """This module explicitly exercises localhost, while keeping external calls blocked."""
    connect = socket.socket.connect

    def loopback_only(sock, address):
        if address[0] != "127.0.0.1":
            raise RuntimeError("only localhost permitted in pool integration tests")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)


def background(script, args, log):
    with open(log, "wb") as stream:
        return subprocess.Popen([sys.executable, "-B", str(ROOT / "scripts" / script), *args],
                                stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


@pytest.fixture
def local_pool(tmp_path):
    # Commit only the synthetic test repository, never the user's repository.
    origin = tmp_path / "origin"
    package = origin / "src" / "lastlightout"
    package.mkdir(parents=True)
    shutil.copyfile(ROOT / "src" / "lastlightout" / "__init__.py", package / "__init__.py")
    shutil.copytree(ROOT / "src" / "lastlightout" / "pool", package / "pool",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    subprocess.run(["git", "init", "-q", "-b", "main", str(origin)], check=True, timeout=30)
    subprocess.run(["git", "-C", str(origin), "add", "src"], check=True, timeout=30)
    subprocess.run(["git", "-C", str(origin), "-c", "user.name=Pool test",
                    "-c", "user.email=pool-test@example.invalid", "commit", "-qm", "Synthetic runner"],
                   check=True, timeout=30)
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "--no-hardlinks", "--quiet", str(origin), str(clone)],
                   check=True, capture_output=True, timeout=60)
    commit = subprocess.check_output(["git", "-C", str(clone), "rev-parse", "origin/main"],
                                     text=True).strip()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    platform = "windows-x86" if os.name == "nt" else "kaggle-linux"
    storage = tmp_path / "storage"
    admin = tmp_path / "coordinator.json"
    worker = tmp_path / "worker.json"
    lock = tmp_path / "env-lock.json"
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "pool_worker.py"),
                    "env-lock", "--output", str(lock)], check=True, timeout=15)
    write_json(admin, {"database": str(tmp_path / "queue.sqlite"), "storage": str(storage),
                       "bind": "127.0.0.1", "port": port, "url": url,
                       "approved_commits": [commit], "tokens": {"demo": "demo-token"},
                       "admin_token": "admin-token", "worker_platforms": {"demo": platform}})
    write_json(worker, {"worker": "demo", "token": "demo-token", "url": url,
                        "storage": str(storage), "clone": str(clone), "cache": str(tmp_path / "cache"),
                        "state_dir": str(tmp_path / "worker-state"), "env_lock": str(lock),
                        "capabilities": {"ram_gb": 1, "disk_gb": 1, "threads": 1,
                                         "gpu": False, "platform": platform},
                        "ram_reserve_gb": 0.1})
    spec = {"entry": "selftest", "args": {"seed": 42, "step_seconds": 1},
            "commit": commit, "requires": {"ram_gb": 0.3, "disk_gb": 0.01, "threads": 1,
                                          "gpu": False, "platform": platform,
                                          "env_lock": hash_file(lock)},
            "attempts_max": 1, "timeout_s": 30, "expected_write_bytes": 1000000}
    log = tmp_path / "coordinator.log"
    coordinator = background("pool_coord.py", ["--config", str(admin), "serve"], log)
    client = Client(url, "admin-token")
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                client.request("status", timeout=1)
                break
            except OSError:
                if time.monotonic() >= deadline or coordinator.poll() is not None:
                    pytest.fail(log.read_text(encoding="utf-8", errors="replace"))
                time.sleep(0.2)
        yield client, spec, storage, worker, admin
    finally:
        stop(coordinator)


def test_localhost_selftest(local_pool, tmp_path):
    client, spec, storage, worker_config, admin = local_pool
    client.request("enqueue", dict(spec, job_id="demo1"))
    log = tmp_path / "worker.log"
    worker = background("pool_worker.py", ["--config", str(worker_config), "--once"], log)
    try:
        worker.wait(timeout=60)
        console = log.read_text(encoding="utf-8", errors="replace")
        print(console)
        assert worker.returncode == 0, console
        assert client.request("status")["counts"] == {"open": 0, "running": 0, "done": 1, "failed": 0}
        result = storage / "results" / "demo1"
        summary = read_json(result / "summary.json")
        assert summary["count"] == sum(summary["histogram"]) == 1000
        assert summary["seed"] == 42
        manifest = read_json(result / "result.json")
        assert manifest["files"]["summary.json"]["sha256"] == hash_file(result / "summary.json")
        assert all(f"step {step}/3" in console for step in (1, 2, 3))
        status = subprocess.check_output([sys.executable, "-B", str(ROOT / "scripts" / "pool_coord.py"),
                                          "--config", str(admin), "status"], text=True, timeout=15)
        print(status)
        assert "done=1" in status
    finally:
        stop(worker)


def test_http_401_wrong_or_missing_token(local_pool):
    client, _, _, _, _ = local_pool
    for headers in ({}, {"Authorization": "Bearer wrong", "X-Worker": "demo"}):
        request = urllib.request.Request(client.url + "/claim", data=b"{}", headers=headers)
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=5)
        assert error.value.code == 401
        error.value.close()


def test_checkout_fetches_new_origin_main(local_pool, tmp_path):
    _, _, _, worker_config, _ = local_pool
    clone = Path(read_json(worker_config)["clone"])
    origin = tmp_path / "origin"
    (origin / "new.txt").write_text("new approved commit", encoding="utf-8")
    subprocess.run(["git", "-C", str(origin), "add", "new.txt"], check=True, timeout=30)
    subprocess.run(["git", "-C", str(origin), "-c", "user.name=Pool test",
                    "-c", "user.email=pool-test@example.invalid", "commit", "-qm", "New revision"],
                   check=True, timeout=30)
    commit = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD"], text=True).strip()
    checkout(clone, commit)
    assert (clone / "new.txt").exists()


def test_subprocess_timeout(local_pool, tmp_path):
    client, spec, storage, worker_config, _ = local_pool
    client.request("enqueue", dict(spec, job_id="timeout", timeout_s=1,
                                   args={"seed": 1, "step_seconds": 3}))
    log = tmp_path / "timeout.log"
    worker = background("pool_worker.py", ["--config", str(worker_config), "--once"], log)
    try:
        worker.wait(timeout=30)
        assert worker.returncode == 1
        assert "job timeout" in log.read_text(encoding="utf-8", errors="replace")
        assert client.request("status")["counts"]["failed"] == 1
        assert not (storage / "results" / "timeout").exists()
    finally:
        stop(worker)


def test_small_output_respects_real_write_amplification_cap(local_pool, tmp_path):
    client, spec, storage, worker_config, _ = local_pool
    client.request("enqueue", dict(spec, job_id="amplification"))
    log = tmp_path / "amplification.log"
    worker = background("pool_worker.py", ["--config", str(worker_config), "--once"], log)
    try:
        worker.wait(timeout=30)
        manifest = read_json(storage / "results" / "amplification" / "result.json")
        if manifest["writes"]["amplification"] is None:
            pytest.skip("psutil unavailable in worker interpreter")
        assert manifest["writes"]["amplification"] < 3
        assert worker.returncode == 0
        assert not client.request("status")["workers"][0]["paused"]
    finally:
        stop(worker)


@pytest.mark.skipif(os.environ.get("POOL_SOAK") != "1", reason="opt-in one-hour soak")
def test_one_hour_soak(local_pool, tmp_path):
    client, spec, storage, worker_config, _ = local_pool
    log = tmp_path / "soak.log"
    worker = background("pool_worker.py", ["--config", str(worker_config), "--duration-s", "3605"], log)
    start = time.monotonic()
    initial = psutil.disk_io_counters() if psutil is not None else None
    try:
        for index in range(60):
            job_id = f"soak-{index:02}"
            client.request("enqueue", dict(spec, job_id=job_id))
            deadline = start + (index + 1) * 60
            while time.monotonic() < deadline:
                status = client.request("status")
                assert status["counts"]["failed"] == 0
                assert not any(row["paused"] for row in status["workers"])
                assert worker.poll() is None
                time.sleep(min(5, max(0, deadline - time.monotonic())))
            assert (storage / "results" / job_id / "result.json").exists()
        worker.wait(timeout=20)
        assert worker.returncode == 0
        writes = [read_json(path)["writes"] for path in
                  sorted((storage / "results").glob("soak-*/result.json"))]
        assert len(writes) == 60
        process_bytes = [item["bytes"] for item in writes if item["bytes"] is not None]
        end = psutil.disk_io_counters() if psutil is not None else None
        host_bytes = end.write_bytes - initial.write_bytes if end and initial else "unavailable"
        print(f"machine={socket.gethostname()} process_tree_bytes="
              f"{sum(process_bytes) if process_bytes else 'unavailable'} "
              f"host_soak_bytes={host_bytes}")
    finally:
        stop(worker)
