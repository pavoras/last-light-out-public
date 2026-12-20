"""Shared helpers for Phase 0 access probes (plain HTTP, anonymous)."""
import hashlib, os, time, datetime, requests
PROBE = r"D:\LastLightOut\raw\probe"
UA = "research-probe/0.1 (generic; anonymous test)"
TAP = "https://gea.esac.esa.int/tap-server/tap"

def manifest(url, path, headers):
    b = open(path, "rb").read()
    line = "\t".join([url[:300], str(len(b)), headers.get("Last-Modified", ""),
                      hashlib.sha256(b).hexdigest(),
                      datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")])
    mf = os.path.join(PROBE, "MANIFEST.tsv")
    if not os.path.exists(mf):
        open(mf, "w").write("url\tbytes\tlast_modified\tsha256\tutc\n")
    open(mf, "a").write(line + "\n")

def get(url, name, method="GET", timeout=300, **kw):
    t = time.time()
    r = requests.request(method, url, headers={"User-Agent": UA}, timeout=timeout, **kw)
    dt = time.time() - t
    p = os.path.join(PROBE, name)
    open(p, "wb").write(r.content)
    manifest(r.url if method == "GET" else url + " " + str(kw.get("data", ""))[:200], p, r.headers)
    return r, dt

def adql(q, name, maxrec=None):
    d = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}
    if maxrec: d["MAXREC"] = maxrec
    r, dt = get(TAP + "/sync", name, method="POST", data=d)
    return r, dt
