"""Add manifest lines for probe files fetched with curl before the Python helper existed."""
import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0])
from probe_lib import *
U={"tables.xml":TAP+"/tables","caps.xml":TAP+"/capabilities","caps.h":TAP+"/capabilities [headers]","async_top10.csv":TAP+"/async/<job>/results/result",
 "ls_.xml":"https://gaia-dr4.eu-1.cdn77-storage.com/?prefix=&delimiter=/","ls_Gaia_.xml":"https://gaia-dr4.eu-1.cdn77-storage.com/?prefix=Gaia/&delimiter=/","ls_Gaia_gdr4_.xml":"https://gaia-dr4.eu-1.cdn77-storage.com/?prefix=Gaia/gdr4/&delimiter=/"}
for f,u in U.items(): manifest(u,os.path.join(PROBE,f),{})
