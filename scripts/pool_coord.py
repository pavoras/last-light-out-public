"""Run the desktop pool coordinator, enqueue jobs, and inspect its status."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lastlightout.pool.coordinator import Coordinator, PoolServer
from lastlightout.pool.protocol import Client, read_json


def print_status(status):
    print(f"{'WORKER':<20} {'HEARTBEAT':>10} {'JOB':<20} {'STEP / PROGRESS':<32} "
          f"{'ETA STEP':>10} {'ETA JOB':>10} {'CPU C':>6} {'GPU C':>6} {'PROCS':>5} "
          f"{'THROTTLE':<22} {'POWER':<12} {'TEMP AGE':>9} {'PAUSE REASON'}")
    for row in status["workers"]:
        p = row["progress"]
        progress = (f"{p['step']}/{p['steps']} {p['name']} {p['percent']:.0f}%" if p else
                    ("paused" if row["paused"] else "-"))
        eta = f"{p['eta_job']:.0f}s" if p else "-"
        eta_step = f"{p['eta_step']:.0f}s" if p else "-"
        thermal = row.get("thermal") or {}
        cpu = thermal.get("cpu_c")
        gpu = thermal.get("gpu_c")
        ac = thermal.get("ac_power")
        power = "AC" if ac is True else "battery" if ac is False else "?"
        if thermal.get("battery_percent") is not None:
            power += f" {thermal['battery_percent']:.0f}%"
        age = f"{thermal['age_s'] + row['heartbeat_age']:.0f}s" if "age_s" in thermal else "-"
        print(f"{row['worker']:<20} {row['heartbeat_age']:>9.0f}s "
              f"{row['job'] or '-':<20} {progress:<32} {eta_step:>10} {eta:>10} "
              f"{cpu if cpu is not None else '-':>6} {gpu if gpu is not None else '-':>6} "
              f"{thermal.get('processes', '-'):>5} {thermal.get('throttle', '-'): <22} {power:<12} "
              f"{age:>9} {row.get('pause_reason') or '-'}")
    print("  ".join(f"{key}={status['counts'][key]}" for key in ("open", "running", "done", "failed")))
    for row in status["failures"]:
        print(f"FAILED {row['id']}  {row['error']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve")
    sub.add_parser("status")
    enqueue = sub.add_parser("enqueue")
    enqueue.add_argument("job")
    ingest = sub.add_parser("ingest", help="build a filtered immutable data version")
    ingest.add_argument("version")
    ingest.add_argument("--max-bytes", type=int, required=True)
    ingest.add_argument("sources", nargs="+")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.command == "serve":
        coordinator = Coordinator(config["database"], config["storage"], config["approved_commits"],
                                  config["tokens"], config["admin_token"],
                                  worker_platforms=config.get("worker_platforms"),
                                  release_backlog_max=config.get("release_backlog_max", 3),
                                  allowed_list_sha256=config.get("allowed_list_sha256"))
        try:
            with PoolServer((config.get("bind", "127.0.0.1"), config.get("port", 8765)),
                            coordinator) as server:
                print(f"Pool coordinator listening on {server.server_address}", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        finally:
            coordinator.close()
    elif args.command == "ingest":
        from lastlightout.pool.ingest import ingest_data
        manifest = ingest_data(config["storage"], args.version, args.sources, args.max_bytes)
        print(f"Ingested {manifest['version']} with {len(manifest['shards'])} filtered shards")
    else:
        client = Client(config["url"], config["admin_token"])
        if args.command == "status":
            print_status(client.request("status"))
        else:
            result = client.request("enqueue", read_json(args.job))
            print(f"Enqueued {result['job_id']}  {result['job_digest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
