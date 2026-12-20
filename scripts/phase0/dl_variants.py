import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from probe_lib import *
s="1808465833330802688"
V=[f"ID=Gaia+DR4+{s}&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&DATA_STRUCTURE=DATAMODEL_STANDARD&FORMAT=csv",
   f"ID=Gaia+DR4+{s}&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&DATA_STRUCTURE=DATAMODEL_GAIA&FORMAT=votable",
   f"ID=Gaia+DR4+{s}&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&FORMAT=csv"]
for i,v in enumerate(V):
    try:
        rr,dt=get("https://gea.esac.esa.int/data-server/data?"+v,f"dlv4_{i}.bin"); print(i,rr.status_code,f"{dt:.1f}s",len(rr.content),rr.content[:150])
    except Exception as e: print(i,"ERR",str(e)[:100])
