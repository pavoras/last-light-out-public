import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from probe_lib import *
import csv, io
BASE="https://gea.esac.esa.int/data-server"
def ids(n, off=0):
    r,_=adql(f"SELECT TOP {n} source_id FROM gaiadr4.all_source_photometry WHERE random_index_as BETWEEN 1000 AND 100000 AND phot_g_n_obs>100 ORDER BY random_index_as", f"ids_{n}.csv")
    return [x["source_id"] for x in csv.DictReader(io.StringIO(r.text))]
mode=sys.argv[1]; n=int(sys.argv[2])
S=ids(n); print(len(S),"ids", S[:2])
idp=",".join("Gaia+DR4+"+s for s in S)
if mode=="links":
    r,dt=get(f"{BASE}/datalink/links?ID="+"&ID=".join("Gaia+DR4+"+s for s in S[:1]),"dl_links_1.xml"); print(r.status_code,dt,len(r.content)); print(r.text[:1500])
else:
    fmt=sys.argv[3] if len(sys.argv)>3 else "csv"
    url=f"{BASE}/data?ID={idp}&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&LINKING_PARAMETER=SOURCE_ID&FORMAT={fmt}"
    r,dt=get(url if len(url)<8000 else url,f"dl_ep_{n}.{ 'zip'}")
    print(r.status_code,f"{dt:.1f}s",len(r.content),"B",r.headers.get("Content-Type"),r.headers.get("Content-Disposition")); print(r.content[:300] if r.status_code!=200 else "")
