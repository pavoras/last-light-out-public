import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from probe_lib import *
import csv, io, statistics
r, dt = adql("SELECT SUM(CAST(phot_g_n_obs AS BIGINT)) AS s, SUM(CAST(phot_bp_n_obs AS BIGINT)) AS sbp FROM gaiadr4.all_source_photometry", "tap_sum.csv"); print("sum", r.status_code, f"{dt:.1f}s", r.text.strip())
r, dt = adql("SELECT TOP 60000 source_id, phot_g_n_obs, phot_bp_n_obs FROM gaiadr4.all_source_photometry WHERE random_index_as < 3000000", "tap_sample.csv")
print("sample", r.status_code, f"{dt:.1f}s", len(r.content), "B", r.text.count("\n")-1, "rows")
rows = list(csv.DictReader(io.StringIO(r.text)))
if rows and "phot_g_n_obs" in rows[0]:
    v = sorted(int(x["phot_g_n_obs"]) for x in rows if x["phot_g_n_obs"])
    n=len(v); print("n",n,"median",v[n//2],"mean",sum(v)/n,"pct",[v[int(n*p)] for p in (.05,.25,.75,.95,.99)])
else: print(r.text[:500])
# async anonymous job
a = requests.post(TAP+"/async", data={"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"csv","PHASE":"RUN","QUERY":"SELECT TOP 10 source_id FROM gaiadr4.gaia_source"}, headers={"User-Agent":UA}, allow_redirects=False, timeout=60)
print("async", a.status_code, a.headers.get("Location"), a.text[:300])
