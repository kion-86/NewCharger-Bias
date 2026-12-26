"""Clean sessions and identify real openings (docs/SCOTLAND_PILOT_PROTOCOL.md). Gate 1."""
import pandas as pd, numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[2]; I=R/"data_raw/chargeplace_scotland/CPID_information"
def clean():
    a=pd.read_parquet(R/"data_cache/scotland_sessions.parquet"); a=a[a.h.between(1/60,72)&(a.kwh>=.1)&(a.kwh/a.h<=350)]
    a=a.sort_values(["cp","kwh","h","t"]); s=(a.cp==a.cp.shift())&(a.kwh==a.kwh.shift())&((a.h-a.h.shift()).abs()<1e-6)&((a.t-a.t.shift()).dt.total_seconds()<=60)
    a=a[~s]; a["d"]=(a.t.dt.normalize()-pd.Timestamp("2022-10-01")).dt.days; return a[a.d.between(0,547)]
def info():
    out={}
    for f,c in (("CPID_and_postcode","Postcode"),("CPID_and_local_authority","local_authority"),("CPID_and_charger_speed","Connector_Type"),("CPID_and_UR_Classification","UR8Class"),("CPID_and_SIMD","Rankv2"),("CPID_and_GA","GAccRank")):
        x=pd.read_excel(I/f"{f}.xlsx"); out[c]=x.assign(CPID=x.CPID.astype(str)).drop_duplicates("CPID").set_index("CPID")[c]
    return pd.DataFrame(out).rename(columns=dict(Postcode="pc",local_authority="la",Connector_Type="sp",UR8Class="ur",Rankv2="simd",GAccRank="ga"))
def panel():
    a=clean(); f=a.groupby("cp").d.agg(first="min",last="max").join(info()); f["fast"]=f.sp.ne("AC")&f.sp.notna()
    E=a.pivot_table(index="d",columns="cp",values="kwh",aggfunc="sum",fill_value=0).reindex(range(548),fill_value=0)[f.index].to_numpy(float)
    n=a.groupby("d").size().reindex(range(548),fill_value=0); ok=(n>=.2*n.median()).to_numpy(); return a,f,E,ok
def openings(f,verbose=True):
    day=lambda s:(pd.Timestamp(s)-pd.Timestamp("2022-10-01")).days; num=pd.to_numeric(f.index.to_series().where(f.index.str.fullmatch(r"\d{5}")),errors="coerce")
    thr=num[f["first"]<day("2022-12-01")].quantile(.95); steps=[]
    c=f["first"].between(day("2022-12-01"),day("2023-10-01"))&~f["first"].between(day("2023-09-24"),day("2023-09-30")); steps.append(("first seen in window",c.sum()))
    c&=num>thr; steps.append((f"id > {thr:.0f}",c.sum())); c&=f.pc.notna()&f.la.notna(); steps.append(("has postcode and council",c.sum()))
    rep=pd.Series([bool(((f.pc==r.pc)&(f.index!=i)&((f["last"]-r["first"]).abs()<=30)).any()) if ok_ else False for (i,r),ok_ in zip(f.iterrows(),c)],f.index)
    c&=~rep; steps.append(("no closure at the postcode",c.sum())); c&=f["last"]>=f["first"]+182; steps.append(("still used after 182 days",c.sum()))
    ev=[]
    for pc,g in f[c].sort_values("first").groupby("pc"):
        cur=[]
        for i,r in g.iterrows():
            if cur and r["first"]-f["first"][cur[0]]>28: ev.append(cur); cur=[]
            cur.append(i)
        ev.append(cur)
    rows=[dict(cps=e,day0=int(max(f["first"][i] for i in e))+1,pc=f.pc[e[0]],la=f.la[e[0]],fast=bool(f.fast[e].any()),n=len(e),other=int(((f.pc==f.pc[e[0]])&(f["first"]<min(f["first"][i] for i in e))).sum())) for e in ev]
    o=pd.DataFrame(rows); o=o[(o.day0+182<=548)].reset_index(drop=True); steps.append(("openings with 182 days",len(o)))
    if verbose:
        for s in steps: print(*s)
        print("fast",o.fast.sum(),"councils",o.la.nunique(),"points",o.n.sum(),"at a new postcode",(o.other==0).sum()); print(o.la.value_counts().to_dict()); print("points per opening",o.n.value_counts().to_dict())
    return o
if __name__=="__main__":
    a,f,E,ok=panel(); print("sessions",len(a),"missing days",(~ok).sum()); openings(f)
