"""Stage 1 for Jeju: keep only stations whose identifier was newly issued. No usage data."""
import pandas as pd, json
from pathlib import Path
R=Path(__file__).resolve().parents[2]; c=pd.read_parquet(R/"data_cache/jeju_candidates.parquet"); g=pd.read_parquet(R/"data_cache/jeju_chargers.parquet")
D=pd.Timedelta; T0=g.a.min()
# JD series: 4-character prefix + serial. ME series: project year/round (ME183, ME18A, ME19Y, ME20B) + hexadecimal serial
def split(s): return (s[:4],int(s[4:])) if s.startswith("JD") else (s[:5],int(s[5:],16)) if s.startswith("ME") and len(s)==8 else (s,0)
f=g.groupby("sid").a.min(); k=pd.DataFrame([split(s) for s in f.index],index=f.index,columns=["pre","num"]); k["a"]=f
base=k[k.a<=T0+D(days=30)].groupby("pre").num.agg(["max","size"]); print(base)
c["pre"]=[split(s)[0] for s in c.sid]; c["num"]=[split(s)[1] for s in c.sid]; c["top"]=c.pre.map(base["max"]); c["share_old_above"]=[((k.pre==p)&(k.a<=T0+D(days=30))&(k.num>n)).sum() for p,n in zip(c.pre,c.num)]
c["new_id"]=c.share_old_above==0; c["bus"]=c.typ.fillna("").str.contains("버스")
def ev(x):
    x=x.sort_values(["sid","a"]); return int(((x.sid!=x.sid.shift())|((x.a-x.a.shift())>D(days=30))).sum())
out={}
for nm,m in {"all candidates":c.a.notna(),"no swap, no bus":~c.swap&~c.bus,"+ newly issued id":~c.swap&~c.bus&c.new_id,"+ fewer than 5 stations that day":~c.swap&~c.bus&c.new_id&(c.same_day<5),"no id rule, fewer than 5 stations that day":~c.swap&~c.bus&(c.same_day<5)}.items():
    x=c[m]; out[nm]=dict(chargers=len(x),stations=int(x.sid.nunique()),events=ev(x)); print(nm,out[nm])
x=c[~c.swap&~c.bus&c.new_id]; print(x.groupby([x.a.dt.to_period("M"),"op"]).sid.nunique()); print("not newly issued:",sorted(c[~c.new_id].sid.unique()))
json.dump(out,(R/"results/jeju_stage1_counts.json").open("w"),indent=1)
