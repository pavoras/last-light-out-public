"""LAN job pool v1.3.

Start from an installed copy of this package or the repository scripts:

    py scripts/pool_coord.py --config coordinator.json serve
    py scripts/pool_coord.py --config coordinator.json enqueue job.json
    py scripts/pool_worker.py --config laptop1.json
    py scripts/pool_coord.py --config coordinator.json status

Coordinator JSON (keep the database on desktop-local storage and tokens off SMB):

    {
      "bind": "127.0.0.1", "port": 8765,
      "url": "http://127.0.0.1:8765",
      "database": "C:/pool/queue.sqlite", "storage": "F:/LastLightOut",
      "approved_commits": ["<40-character git SHA>"],
      "admin_token": "<unique secret>",
      "tokens": {"laptop1": "<unique secret>", "kaggle": "<unique secret>"},
      "worker_platforms": {"kaggle": "kaggle-linux"},
      "release_backlog_max": 3
    }

Worker platforms default to windows-x86. Use the desktop's LAN address for bind and URL. Only
the orchestrator has the coordinator config. Assign a unique worker identity
and token per device and configure SMB permissions as in the worker spec.

Generate the platform environment lock using the exact Python installation
that will run the worker:

    py scripts/pool_worker.py env-lock --output env-lock.json

The repository root env-lock.json pins the Windows Python 3.14 environment.
requirements-pool.txt is its pinned installation list for Python packages.

The lock contains Python, numpy, pyarrow and numba versions (null if absent).
Write it in UTF-8. Its SHA-256 is required in every job and is checked against
installed versions at registration and before each run. Worker JSON:

    {
      "worker": "laptop1", "token": "<laptop1 secret>",
      "url": "http://127.0.0.1:8765", "storage": "F:/LastLightOut",
      "clone": "C:/pool/clone", "cache": "C:/pool/cache",
      "state_dir": "C:/pool/state", "env_lock": "C:/pool/env-lock.json",
      "capabilities": {"ram_gb": 4, "disk_gb": 10, "threads": 4,
                       "gpu": false, "platform": "windows-x86"},
      "ram_reserve_gb": 0.5, "daily_write_cap_bytes": 50000000000,
      "write_amplification_cap": 3, "log_max_bytes": 1000000, "log_backups": 2,
      "prelaunch_failures_max": 3, "prelaunch_backoff_s": 5, "max_pause_s": 7200,
      "thermal": {"libre_web_url": "http://127.0.0.1:8085/data.json",
                  "cpu_soft_c": 85, "cpu_hard_c": 92, "cpu_resume_c": 75,
                  "gpu_soft_c": 80, "gpu_hard_c": 87, "gpu_resume_c": 75}
    }

Give each worker a dedicated, clean clone with origin/main locally up to date.
The worker fetches origin/main and checks ancestry before checking out the requested SHA in detached
HEAD mode. Run one instance per identity, clone, cache, and state directory.
The config default requires the entry point runner at the approved commit.
For a pre-commit localhost demo only, set "bootstrap_selftest": true to use
the installed synthetic runner (its hash is recorded in result metadata).

Job JSON:

    {
      "job_id": "demo-1", "entry": "selftest", "args": {"seed": 42, "step_seconds": 2},
      "commit": "<approved 40-character git SHA>",
      "requires": {"ram_gb": 0.25, "disk_gb": 0.01, "threads": 1,
                   "gpu": false, "platform": "windows-x86",
                   "env_lock": "<SHA-256 of lock file>"},
      "attempts_max": 3, "timeout_s": 120, "expected_write_bytes": 1000000
    }

Entries: selftest (numeric args, deterministic summary.json) and fetch_reduce
(see pool/fetchreduce.py: archive files from the fixed ESA base URL, held-out rows
dropped in memory, one lossless Parquet per input plus fetch_reduce.json).
No scientific entry is enabled. Future entries reading pool data must use the existing locked
loader through the bound Inputs.read(index) API, with the appropriate strict
schema and output set. Entry functions receive an Inputs object and numeric
shard indices. Local cache paths stay inside the runner/loader.
Create data versions only through the orchestrator's filtered ingest:

    py scripts/pool_coord.py --config coordinator.json ingest v1 --max-bytes 1000000 SOURCE.parquet

An optional "data" object must equal the ingested immutable data/<version>/manifest.json:
{"version": "v1", "max_bytes": 1000000,
 "shards": [{"sha256": "<64 hex characters>", "size": 12345, "held_out_rows": 0}]}.
Ingest uses the project's locked hold-out filter before writing any shard.
Files are <sha256>.parquet. The coordinator and worker require zero held-out
rows recorded for every shard, and the bound loader checks the data itself.
The cache verifies them once per version and retains matching hashes across
version changes. Storage, clone, cache and lock paths come from local config.

The coordinator writes results/<job_id>/ only after matching the manifest
and exact expected outputs, with result.json containing provenance and
write accounting. Workers post progress in memory every 30 seconds. Leases
expire after 600 seconds of coordinator activity. A restart or sleep/clock
gap grants a fresh lease at most once per attempt, recorded durably.
Pre-launch worker failures release
the claim and refund the try, with exponential backoff and an operator-reset
pause after consecutive released attempts, including thermal pause timeouts.
Jobs released repeatedly without reaching new progress move to the queue tail.
Job-level data errors consume a try.
Accepted results absent after a restart reopen the job. Old inactive staging
directories are cleaned after 24 hours.
Kaggle orchestrator identities register with platform kaggle-linux and can
claim, heartbeat, stage and submit through the same HTTP API. The orchestrator
handles transfers and class-specific scientific reproducibility requirements.
Kaggle pulls are orchestrator-side, with a default 6 MB/s cap and large pulls
in the night window. The synthetic demo has zero cross-platform tolerance.

Use --once on the worker for a single claim attempt. A write cap breach pauses
claims until the worker is restarted by the operator. The daily host write
counter measures host activity from the first observation and checkpoints
changes at most every ten minutes. Amplification excludes pipe writes from
Windows job counters and uses a 64 MB minimum output denominator. When psutil is unavailable, write
measurement is skipped with a warning. Worker logs rotate by size.

Thermal config is optional. Every ten seconds the worker reads
LibreHardwareMonitor web JSON first (default port 8085 on Windows), then WMI
(optional WMI module or one reusable PowerShell CIM reader), then Windows ACPI thermal zones
or Linux psutil temperatures. ACPI zone readings are a CPU temperature proxy.
Constant ACPI values are discarded. Absent providers are re-probed no more
than every ten minutes. Stale readings over 60 seconds reduce the process
budget. The hottest reading per device enters a median of three. Missing CPU
temperature, or missing temperature on a configured/observed GPU, limits the
process budget to half the available cores, with a single warning.
Soft limits reduce the process budget one slot per sample to a minimum of
one, and enforce the corresponding CPU affinity on the active job tree.
Hard limits and battery operation suspend and resume the whole job tree.
AC is required, and a reported battery charge below 30% also pauses work.
Both hard-resume defaults are below 75 C. Each additional process slot is
restored after five continuous minutes below the soft limit minus 10 C.
Temperature and power state travel with the existing in-memory heartbeats.
The job timeout excludes suspended time and outputs are unchanged by pauses.
After the configured maximum pause (two hours by default), the worker stops
the job, refunds its claim and waits for safe conditions before claiming again.
On Windows, the kernel assigns the suspended process to the pre-created
kill-on-close job at creation. Ctrl+C terminates the job and refunds its claim.
Parallel entry points can use resources.available_cores() at task boundaries
to size their process concurrency to the current affinity limit.

The optional one-hour synthetic soak test can be enabled with the environment
variable POOL_SOAK=1 and run using pytest -s tests/test_pool_soak.py.
It reports host and process write measurements and uses temporary storage.
"""
