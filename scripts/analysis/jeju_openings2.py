"""Stage 1 for Jeju: how many first appearances can be openings. Dates and identifiers only."""
import pandas as pd, numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[2]; g=pd.read_parquet(R/"data_cache/jeju_chargers.parquet"); p=pd.read_parquet(R/"data_cache/jeju_presence.parquet")
T0,T1=p.date.min(),p.date.max(); D=pd.Timedelta
c=g[(g.a>=T0+D(days=60))&(g.b>=g.a+D(days=182))].copy(); print("late first appearance",(g.a>=T0+D(days=60)).sum(),"| and seen 182+ days later",len(c),"| latest usable",(T1-D(days=182)).date())
# re-used site: another charger at the same station (or same name) seen before, and whether one vanished around that time
def prior(r):
    o=g[((g.sid==r.sid)|(g.sname==r.sname))&(g.key!=r.key)]; e=o[o.a<r.a-D(days=14)]
    return pd.Series(dict(site_before=len(e)>0,swap=bool(((e.b>=r.a-D(days=60))&(e.b<=r.a+D(days=14))).any())))
c=c.join(c.apply(prior,axis=1))
day=c.groupby(["op","a"]).sid.nunique(); al=g[g.a>=T0+D(days=60)].groupby(["op","a"]).sid.nunique()
c["same_day"]=[al[(o,a)] for o,a in zip(c.op,c.a)]
c["win7"]=[g[(g.op==o)&((g.a-a).abs()<=D(days=3))].sid.nunique() for o,a in zip(c.op,c.a)]
print(c.groupby("op")[["site_before","swap"]].sum()); print(c.groupby([c.a.dt.to_period("M"),"op"]).agg(chargers=("key","size"),stations=("sid","nunique"),max_same_day=("same_day","max"),max_7d=("win7","max"),swap=("swap","sum"),site_before=("site_before","sum")).to_string())
def events(x):
    x=x.sort_values(["sid","a"]); new=(x.sid!=x.sid.shift())|((x.a-x.a.shift())>D(days=30)); return new.cumsum()
def count(x): return len(x),(events(x).nunique() if len(x) else 0)
print("rule: chargers, opening events")
print("all",count(c)); print("no swap",count(c[~c.swap]))
for k in (3,5,10): print(f"no swap, <{k} stations same operator same day",count(c[~c.swap&(c.same_day<k)]))
for k in (5,10): print(f"no swap, <{k} stations same operator within 3 days either side",count(c[~c.swap&(c.win7<k)]))
print("no swap, <5 same day, new site",count(c[~c.swap&(c.same_day<5)&~c.site_before]))
# regularity: how often is the charger used right after first appearance (presence only), and gaps in old chargers' presence
pr=p.set_index("date").groupby("key"); old=g[(g.a<=T0+D(days=30))&(g.b>=T1-D(days=30))]; print("old chargers",len(old),"share of days present",round(float((old.n/((old.b-old.a).dt.days+1)).median()),2))
gap=p.sort_values(["key","date"]); gap["g"]=gap.groupby("key").date.diff().dt.days; m=gap.groupby("key").g.max(); print("old chargers with a silent gap of 60+ days",int((m.reindex(old.key)>=60).sum()),"of",len(old))
print("batch days"); print(al[al>=4].to_string())
c.to_parquet(R/"data_cache/jeju_candidates.parquet")
