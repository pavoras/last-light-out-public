import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from bulk_probe import *
B="https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/"
for f in ["_data_file_sizes.txt","_MD5SUM.txt"]:
    r,dt=get(B+f,"ep_"+f); print(f,r.status_code,f"{dt:.1f}s",len(r.content),r.headers.get("Last-Modified"))
cp,ct,tr=ls("Gaia/gdr4/Photometry/EpochPhotometry/data/","ls_ep_data.xml"); print(len(cp),cp[:5],ct[:5],tr)
