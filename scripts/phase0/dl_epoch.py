import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from probe_lib import *
import csv,io,re
N=int(sys.argv[1]); fmt=sys.argv[2] if len(sys.argv)>2 else "votable"
r,_=adql(f"SELECT TOP {N} source_id, phot_g_n_obs FROM gaiadr4.gaia_source WHERE random_index BETWEEN 100000 AND 2000000 AND phot_g_mean_mag BETWEEN 15 AND 18 ORDER BY random_index",f"ids_{N}.csv")
S=[x["source_id"] for x in csv.DictReader(io.StringIO(r.text))]
u="https://gea.esac.esa.int/data-server/data?ID="+",".join("Gaia+DR4+"+s for s in S)+"&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&DATA_STRUCTURE=DATAMODEL_GAIA&FORMAT="+fmt
rr,dt=get(u,f"dlep_{N}.{fmt}.bin",timeout=600)
t=rr.content
print(N,len(S),"ids",rr.status_code,f"{dt:.1f}s",len(t),"B",rr.headers.get("Content-Type"),rr.headers.get("Content-Encoding"))
print("TR count",t.count(b"<TR"), t[:200] if rr.status_code!=200 else "")
