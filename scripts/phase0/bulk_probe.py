import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from probe_lib import *
import re
S3="https://gaia-dr4.eu-1.cdn77-storage.com/"
def ls(prefix, name, token=None):
    u=S3+"?prefix="+prefix+"&delimiter=/"+("&marker="+token if token else "")
    r,dt=get(u,name); t=r.text
    cp=re.findall(r"<CommonPrefixes><Prefix>([^<]*)",t)
    ct=[(k,int(s),lm) for k,lm,s in re.findall(r"<Contents><Key>([^<]*)</Key><LastModified>([^<]*)</LastModified>.*?<Size>(\d+)</Size>",t)]
    return cp,ct,"<IsTruncated>true" in t
if __name__=="__main__":
    for f in ["_catalogue_sizes.txt","_citation.txt"]:
        r,dt=get("https://cdn.gea.esac.esa.int/Gaia/gdr4/"+f,"gdr4"+f); print("==",f,r.status_code,f"{dt:.1f}s",len(r.content)); print(r.text)
