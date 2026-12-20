import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from probe_lib import *
qs = {
 "top10": "SELECT TOP 10 source_id, phot_g_mean_mag, phot_g_n_obs FROM gaiadr4.all_source_photometry",
 "cnt_gs": "SELECT COUNT(*) AS n FROM gaiadr4.gaia_source",
 "cnt_asp": "SELECT COUNT(*) AS n FROM gaiadr4.all_source_photometry",
 "cnt_nobs": "SELECT COUNT(*) AS n FROM gaiadr4.all_source_photometry WHERE phot_g_n_obs>0",
 "cnt_ingaia": "SELECT in_gaia_source, COUNT(*) AS n FROM gaiadr4.all_source_photometry GROUP BY in_gaia_source",
 "epoch_try": "SELECT TOP 5 * FROM gaiadr4.epoch_photometry",
}
for k, q in qs.items():
    try:
        r, dt = adql(q, f"tap_{k}.csv")
        print(k, r.status_code, f"{dt:.1f}s", len(r.content), "B"); print(r.text[:400])
    except Exception as e:
        print(k, "ERR", e)
