import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from probe_lib import *
U="https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/data/region=000/sector_001/EpochPhotometry_000_001_001.parquet"
SIZE=225906003
# tail for footer (schema), small
r=requests.get(U,headers={"User-Agent":UA,"Range":f"bytes={SIZE-3_000_000}-{SIZE-1}"},timeout=120)
open(PROBE+r"\ep_tail.bin","wb").write(r.content); manifest(U+" [range tail 3MB]",PROBE+r"\ep_tail.bin",r.headers); print("tail",r.status_code,len(r.content))
# speed: 150 MB range
N=150_000_000; t=time.time(); b=bytearray()
with requests.get(U,headers={"User-Agent":UA,"Range":f"bytes=0-{N-1}"},stream=True,timeout=120) as r:
    print(r.status_code,r.headers.get("Content-Range"))
    for c in r.iter_content(1<<20):
        b+=c
        if time.time()-t>120: break
dt=time.time()-t; p=PROBE+r"\speedtest.bin"; open(p,"wb").write(b)
print(len(b),f"{dt:.1f}s",f"{len(b)/dt/1e6:.2f} MB/s = {len(b)*8/dt/1e6:.0f} Mbit/s")
manifest(U+" [range 0-%d speedtest]"%(N-1),p,r.headers); os.remove(p)
