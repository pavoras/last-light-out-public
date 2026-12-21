"""Job schemas and immutable artifact manifests shared by the pool."""

import hashlib
import json
import math
import os
import re
import stat
import urllib.error
import urllib.request
from pathlib import Path


class PoolError(ValueError):
    pass


class APIError(PoolError):
    pass


class Client:
    def __init__(self, url, token, worker=""):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": "Bearer " + token, "X-Worker": worker,
                        "Content-Type": "application/json"}
        # LAN requests must not pass through a system HTTP proxy.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, endpoint, body=None, timeout=30):
        request = urllib.request.Request(self.url + "/" + endpoint,
                                         data=canonical(body) if body is not None else None,
                                         headers=self.headers)
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                raise APIError(json.load(error)["error"]) from None


PLATFORMS = {"windows-x86", "kaggle-linux"}
ENTRY_POINTS = {"selftest": ("summary.json",), "fetch_reduce": None}  # None: outputs follow args
# fetch_reduce: Gaia DR4 epoch-photometry archive files below one fixed base URL (in code).
EPOCH_RELPATH = re.compile(r"data/region=([0-9A-F]{1,8})/sector_([0-9]{3})/"
                           r"EpochPhotometry_\1_\2_[0-9]{3}\.parquet")
FETCH_MAX_FILES = 64
FETCH_MAX_FILE_BYTES = 250_000_000
FETCH_RECORD = "fetch_reduce.json"
# Sanitised failure summary a fetch_reduce child may print as {"error": ...}: file number,
# stage, exception type and an optional HTTP status; nothing else passes the worker.
ERROR_SUMMARY = re.compile(r"file [0-9]{1,2} of [0-9]{1,2} stage (download|reduce|resume|record): "
                           r"[A-Za-z][A-Za-z0-9_]{0,59}( [1-5][0-9][0-9])?")
PROGRESS_FIELDS = {"step", "steps", "name", "percent", "rate", "eta_step", "eta_job"}
THERMAL_PAUSES = {"thermal_pause", "battery_pause", "thermal_battery_pause"}
THERMAL_STATES = THERMAL_PAUSES | {"normal", "throttled", "no_sensor"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def hash_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise PoolError(message)


def fields(value, required, optional=()):
    require(isinstance(value, dict) and set(required) <= value.keys()
            and value.keys() <= set(required) | set(optional), "invalid object fields")


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value)
            and value.upper() not in {"CON", "PRN", "AUX", "NUL", *(
                f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(10))},
            "invalid identifier")
    return value


def hex_value(value, length=64):
    require(isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value),
            "invalid hash")


def number(value, lower=0, upper=10**15, integer=False):
    require(type(value) in ((int,) if integer else (int, float))
            and lower <= value <= upper and math.isfinite(value), "invalid number")


def validate_resources(value):
    fields(value, ("ram_gb", "disk_gb", "threads", "gpu", "platform", "env_lock"))
    number(value["ram_gb"], 0, 100000)
    number(value["disk_gb"], 0, 10000000)
    number(value["threads"], 1, 100000, integer=True)
    require(type(value["gpu"]) is bool, "gpu must be boolean")
    require(value["platform"] in PLATFORMS, "unknown platform")
    hex_value(value["env_lock"])


def validate_args(entry, args):
    require(isinstance(entry, str) and entry in ENTRY_POINTS, "unknown entry point")
    if entry == "selftest":
        fields(args, (), ("seed", "step_seconds"))
        number(args.get("seed", 0), 0, 2**32 - 1, integer=True)
        number(args.get("step_seconds", 1), 0, 60)
    elif entry == "fetch_reduce":
        # Only archive-relative paths of a strict pattern; never a URL, host or local path.
        # list_sha256 (optional): sha256 of the file list the job was cut from (provenance).
        fields(args, ("files", "md5_listing_sha256"), ("list_sha256",))
        hex_value(args["md5_listing_sha256"])
        if "list_sha256" in args:
            hex_value(args["list_sha256"])
        files = args["files"]
        require(isinstance(files, list) and 1 <= len(files) <= FETCH_MAX_FILES, "invalid file list")
        names = set()
        for item in files:
            fields(item, ("relpath", "bytes", "md5"))
            relpath = item["relpath"]
            require(isinstance(relpath, str) and relpath.isascii()
                    and EPOCH_RELPATH.fullmatch(relpath) is not None, "invalid archive path")
            number(item["bytes"], 1, FETCH_MAX_FILE_BYTES, integer=True)
            hex_value(item["md5"], 32)
            name = relpath.rsplit("/", 1)[1]
            require(name not in names, "duplicate archive file")
            names.add(name)


def expected_outputs(entry, args):
    """Exact output file names of a job (validated args)."""
    if entry == "fetch_reduce":
        return tuple(item["relpath"].rsplit("/", 1)[1] for item in args["files"]) + (FETCH_RECORD,)
    return ENTRY_POINTS[entry]


def validate_data(data):
    fields(data, ("version", "max_bytes", "shards"))
    identifier(data["version"])
    number(data["max_bytes"], 0, integer=True)
    require(isinstance(data["shards"], list), "invalid shards")
    seen = set()
    total = 0
    for shard in data["shards"]:
        fields(shard, ("sha256", "size"), ("held_out_rows",))
        hex_value(shard["sha256"])
        number(shard["size"], 1, integer=True)
        require(type(shard.get("held_out_rows")) is int and shard["held_out_rows"] == 0,
                "data shard requires held_out_rows = 0")
        require(shard["sha256"] not in seen, "duplicate shard")
        seen.add(shard["sha256"])
        total += shard["size"]
    require(total <= data["max_bytes"], "data version exceeds size cap")


def validate_job(job, approved_commits):
    fields(job, ("job_id", "entry", "args", "commit", "requires", "attempts_max",
                 "timeout_s", "expected_write_bytes"), ("data",))
    identifier(job["job_id"])
    validate_args(job["entry"], job["args"])
    hex_value(job["commit"], 40)
    require(job["commit"] in approved_commits, "commit not approved")
    validate_resources(job["requires"])
    require(job["requires"]["ram_gb"] > 0, "job needs positive memory cap")
    number(job["attempts_max"], 1, 100, integer=True)
    number(job["timeout_s"], 1, 7 * 86400)
    number(job["expected_write_bytes"], 1, integer=True)
    if "data" in job:
        validate_data(job["data"])


def fits(requires, capabilities):
    return (requires["platform"] == capabilities["platform"]
            and requires["env_lock"] == capabilities["env_lock"]
            and (not requires["gpu"] or capabilities["gpu"])
            and all(requires[key] <= capabilities[key] for key in ("ram_gb", "disk_gb", "threads")))


def validate_progress(progress):
    fields(progress, PROGRESS_FIELDS)
    number(progress["steps"], 1, 100000, integer=True)
    number(progress["step"], 1, progress["steps"], integer=True)
    require(isinstance(progress["name"], str) and
            re.fullmatch(r"[a-zA-Z0-9 _-]{1,60}", progress["name"]), "invalid step name")
    number(progress["percent"], 0, 100)
    for key in ("rate", "eta_step", "eta_job"):
        number(progress[key])


def validate_thermal(thermal):
    fields(thermal, ("cpu_c", "gpu_c", "processes", "throttle", "ac_power", "battery_percent"), ("age_s",))
    if "age_s" in thermal:
        number(thermal["age_s"])
    for key in ("cpu_c", "gpu_c"):
        if thermal[key] is not None:
            number(thermal[key], -20, 200)
    number(thermal["processes"], 1, 100000, integer=True)
    require(isinstance(thermal["throttle"], str) and thermal["throttle"] in THERMAL_STATES,
            "unknown thermal state")
    require(thermal["ac_power"] is None or type(thermal["ac_power"]) is bool, "invalid AC status")
    if thermal["battery_percent"] is not None:
        number(thermal["battery_percent"], 0, 100)


def plain_path(path):
    """Reject symlinks, junctions and other reparse points at a trust boundary."""
    info = path.lstat()
    require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info, "st_file_attributes", 0) & 0x400, "linked artifact")
    return info


def inventory(directory):
    require(stat.S_ISDIR(plain_path(directory).st_mode), "artifact directory required")
    result = {}
    for path in directory.iterdir():
        info = plain_path(path)
        require(stat.S_ISREG(info.st_mode), "artifact must be a regular file")
        result[path.name] = {"size": info.st_size, "sha256": hash_file(path)}
    return result


def validate_manifest(job, attempt, manifest):
    fields(manifest, ("attempt_id", "job_digest", "files", "versions", "cpu_flags", "writes"))
    require(manifest["attempt_id"] == attempt, "wrong attempt id")
    require(manifest["job_digest"] == digest(job), "wrong job digest")
    files = manifest["files"]
    fields(files, expected_outputs(job["entry"], job["args"]))
    for info in files.values():
        fields(info, ("size", "sha256"))
        number(info["size"], 0, integer=True)
        hex_value(info["sha256"])
    require(isinstance(manifest["versions"], dict) and
            all(isinstance(k, str) and isinstance(v, str) for k, v in manifest["versions"].items()),
            "invalid versions")
    require(isinstance(manifest["cpu_flags"], list) and
            all(isinstance(flag, str) for flag in manifest["cpu_flags"]), "invalid CPU flags")
    fields(manifest["writes"], ("bytes", "amplification", "host_daily_bytes"))
    for value in manifest["writes"].values():
        if value is not None:
            number(value)


def write_json(path, value):
    with open(path, "xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
