"""Per-type factors from ALL Scottish openings, frozen for the Jeju test: actual load / same-type incumbent mean (91 days before)."""
import json, numpy as np
from pathlib import Path
src=(Path(__file__).parent/"scotland_forecaster_split.py").read_text(encoding="utf-8").split("PP={}; out={}")[0]
exec(src)
NN={s_:np.array([z[5] for z in S],float) for s_,S in SETS.items()}; out={}
for nm,col in (("type mean",0),("council mean",1)):
    for w in ("first28","mature"):
        for ft in (0,1):
            for s_ in SETS:
                q=np.array([z[4] for z in SETS[s_]])==ft; y,p,n=Y[s_][w][q],X[s_][q][:,col],NN[s_][q]; r=ci(*rat(y*n,p*n,L[s_][q])); out["|".join((nm,w,"fast" if ft else "AC",s_))]=dict(n=int(q.sum()),**r); print(nm,w,"fast" if ft else "AC",s_,q.sum(),{k:round(v,3) for k,v in r.items()})
(R/"results/scotland_type_factors.json").write_text(json.dumps(out,indent=1))
