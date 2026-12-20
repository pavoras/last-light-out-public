"""Phase 0 probe: can a Kaggle notebook reach the Gaia DR4 bulk archive, how fast,
and what does one epoch-photometry Parquet file contain? Prints counts only."""
import hashlib, json, os, platform, shutil, sys, time, urllib.request

URL = ("https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/data/"
       "region=000/sector_001/EpochPhotometry_000_001_001.parquet")
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
res = {"python": sys.version.split()[0], "platform": platform.platform(),
       "cpus": os.cpu_count()}
try:
    res["mem_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
except Exception as e:
    res["mem_gb"] = repr(e)
for p in ("/kaggle/working", "/kaggle/tmp", "/tmp"):
    if os.path.isdir(p):
        res[f"disk_free_gb:{p}"] = round(shutil.disk_usage(p).free / 1e9, 1)
for m in ("numpy", "pandas", "pyarrow", "polars", "astropy", "scipy"):
    try:
        res[f"v:{m}"] = __import__(m).__version__
    except Exception:
        res[f"v:{m}"] = None

req = urllib.request.Request(URL, headers={"User-Agent": "research-probe/0.1"})
t0 = time.time(); h = hashlib.sha256(); n = 0
path = os.path.join(OUT, "probe.parquet")
try:
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
        res["http_status"] = r.status
        res["last_modified"] = r.headers.get("Last-Modified")
        while chunk := r.read(1 << 20):
            f.write(chunk); h.update(chunk); n += len(chunk)
    dt = time.time() - t0
    res.update(bytes=n, seconds=round(dt, 1), mb_per_s=round(n / dt / 1e6, 1),
               sha256=h.hexdigest())
except Exception as e:
    res["download_error"] = repr(e)

if os.path.exists(path) and n:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    md = pf.metadata
    res.update(rows=md.num_rows, row_groups=md.num_row_groups,
               columns=[f"{c.name}:{c.type}" for c in pf.schema_arrow])
    t = pf.read(columns=["source_id"]).column("source_id").to_pylist()
    ids = set(t)
    res["unique_source_id"] = len(ids)
    hp12 = {s // 34359738368 for s in ids}  # source_id // 2**35 = HEALPix level-12 nested index
    res["healpix12_min"], res["healpix12_max"], res["healpix12_n"] = min(hp12), max(hp12), len(hp12)
    os.remove(path)

print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT, "probe.json"), "w"), indent=1)
