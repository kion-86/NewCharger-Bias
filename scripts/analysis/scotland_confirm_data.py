"""Stage A: unify ids, keep public points, list confirmation openings. No loads are computed."""
import re, pandas as pd, numpy as np, openpyxl
from pathlib import Path
import scotland_openings as P
R=P.R; D=R/"data_raw/chargeplace_scotland_2024_2026/reports"; T0=pd.Timestamp("2022-10-01"); LAST=pd.Timestamp("2026-10-31"); NT=(LAST-T0).days+1; day=lambda s:(pd.Timestamp(s)-T0).days
def xlsx_reports(verbose=False):
    out=[]
    for p in sorted(D.glob("*.xlsx")):
        ws=openpyxl.load_workbook(p,read_only=True,data_only=True).worksheets[0]; hd=None; n=0; blank=0
        for r in ws.iter_rows(values_only=True):
            if all(v is None for v in r):
                blank+=1
                if blank>300: break
                continue
            blank=0; low=[re.sub(r"[^a-z]","",str(v).lower()) if v is not None else "" for v in r]
            if hd is None:
                i=next((k for k,c in enumerate(low) if c in("comid","cpid","displayid","chargepointid")),None)
                if i is not None:
                    hd=(i,next((k for k,c in enumerate(low) if c.startswith("localauth")),None),next((k for k,c in enumerate(low) if c.startswith("postcode")),None)); head=[c for c in low if c]
                continue
            v=r[hd[0]] if hd[0]<len(r) else None
            if v is None: continue
            g=lambda k:str(r[k]).strip() if k is not None and k<len(r) and r[k] is not None else None
            out.append((re.sub(r"\.0$","",str(v).strip()),g(hd[1]),g(hd[2]),p.stem[:6])); n+=1
        if verbose: print(p.stem[:60],n,"header",None if hd is None else head[:9])
    return pd.DataFrame(out,columns=["com","la","pc","m"])
def build(verbose=False):
    rep=pd.read_parquet(R/"data_cache/scotland_reports.parquet"); x=xlsx_reports(verbose)
    m=rep[rep.com!=rep.disp].drop_duplicates("disp",keep="last").set_index("disp").com; both=set(rep.com); d2c={k:v for k,v in m.items() if k not in both}; c2d=rep.drop_duplicates("com",keep="last").set_index("com").disp
    a=P.clean()[["cp","t","h","kwh","d"]].assign(site="",ty=""); o=pd.read_parquet(R/"data_cache/scotland_official_sessions.parquet"); o=o[(o.t>="2024-03-31")]
    o=o[o.h.between(1/60,72)&(o.kwh>=.1)&(o.kwh/o.h<=350)]; o["cp"]=o.cp.map(lambda c:d2c.get(c,c)); a["cp"]=a.cp.map(lambda c:d2c.get(c,c))
    o["d"]=(o.t.dt.normalize()-T0).dt.days; o=o[o.d.between(day("2024-04-01"),NT-1)]
    s=pd.concat([a[a.d<day("2024-04-01")],o[["cp","t","h","kwh","d","site","ty"]]],ignore_index=True).sort_values(["cp","kwh","h","t"])
    q=(s.cp==s.cp.shift())&(s.kwh==s.kwh.shift())&((s.h-s.h.shift()).abs()<1e-3)&((s.t-s.t.shift()).dt.total_seconds()<=60); s=s[~q]
    pub=set(rep[rep["cat"]=="Public"].com)|{d2c.get(c,c) for c in x.com}
    f=s.groupby("cp").d.agg(first="min",last="max"); old=P.info(); f=f.join(old); f["disp"]=[c2d.get(c,c) for c in f.index]
    r2=pd.concat([rep[["com","la","pc"]],x[["com","la","pc"]].assign(com=x.com.map(lambda c:d2c.get(c,c)))]); 
    for k in ("la","pc"): f[k]=f[k].fillna(pd.Series(f.index.map(r2.dropna(subset=[k]).drop_duplicates("com").set_index("com")[k]),f.index))
    f["la"]=f.la.astype("string").str.strip().replace({"Dundee":"Dundee City","Aberdeen":"Aberdeen City","Glasgow":"Glasgow City","Edinburgh":"City of Edinburgh","Edinburgh City":"City of Edinburgh","Western Isles":"Na h-Eileanan an Iar","Comhairle nan Eilean Siar":"Na h-Eileanan an Iar"}).astype(object)
    z=s[s.site!=""]; f["site"]=z.groupby("cp").site.agg(lambda v:v.value_counts().index[0]); ty=z[z.ty!=""].groupby("cp").ty.agg(lambda v:v.value_counts().index[0])
    f["public"]=f.index.isin(pub)|(f["first"]<day("2024-04-01")); f["rapid"]=ty.map(lambda t:any(k in t for k in ("rapid","ccs","chademo","dc_"))); f["fast"]=np.where(f.sp.notna(),f.sp.ne("AC"),f.rapid.fillna(False).astype(bool)).astype(bool)
    f["key"]=f.pc.where(f.pc.notna(),f.site.str.lower().str.strip()); return s,f,rep,x
def candidates(f,verbose=True):
    num=pd.to_numeric(pd.Series(f.disp,f.index).where(pd.Series(f.disp,f.index).astype(str).str.fullmatch(r"\d{5}")),errors="coerce"); st=[]
    c=f["first"].between(day("2023-10-02"),NT-184); st.append(("first seen 2023-10-02 or later, 182 days possible",c.sum()))
    c&=f.public; st.append(("public",c.sum())); c&=num>60691; st.append(("id > 60691",c.sum())); c&=f.key.notna()&f.la.notna(); st.append(("site and council known",c.sum()))
    rep=pd.Series(False,f.index)
    for i in f.index[c]: rep[i]=((f.key==f.key[i])&(f.index!=i)&((f["last"]-f["first"][i]).abs()<=30)).any()
    c&=~rep; st.append(("no closure at the site",c.sum())); n=c.sum(); c&=f["last"]>=f["first"]+182; st.append(("still used after 182 days",c.sum()))
    ev=[]
    for _,g in f[c].sort_values("first").groupby("key"):
        cur=[]
        for i,r in g.iterrows():
            if cur and r["first"]-f["first"][cur[0]]>28: ev.append(cur); cur=[]
            cur.append(i)
        ev.append(cur)
    o=pd.DataFrame([dict(cps=e,day0=int(max(f["first"][i] for i in e))+1,la=f.la[e[0]],fast=bool(f.fast[e].any()),n=len(e),key=f.key[e[0]]) for e in ev]); o=o[o.day0+182<=NT].reset_index(drop=True); st.append(("openings",len(o)))
    if verbose:
        for s in st: print(*s)
    return o
if __name__=="__main__":
    s,f,rep,x=build(True); g=s.groupby("d").size().reindex(range(NT),fill_value=0); pubs=s[s.cp.isin(f.index[f.public])]; gp=pubs.groupby("d").size().reindex(range(NT),fill_value=0)
    print("missing/low days",[(str((T0+pd.Timedelta(days=int(i))).date()),int(v)) for i,v in gp.items() if v<.35*gp.median()])
    m=(T0+pd.to_timedelta(np.arange(NT),"D")).strftime("%Y-%m"); print("public sessions per day by month",gp.groupby(m).mean().round(0).astype(int).to_dict())
    o=candidates(f); mo=(T0+pd.to_timedelta(o.day0,"D")).dt.strftime("%Y-%m"); print("by month",mo.value_counts().sort_index().to_dict()); print("strict (2024-04 on)",int((o.day0>day("2024-04-01")).sum()),"fast",int(o.fast.sum()),"points",int(o.n.sum()),"councils",o.la.nunique()); print(o.la.value_counts().to_dict()); print("points per opening",o.n.value_counts().to_dict())
    print("first-appearance days with >=5 candidate points",pd.Series([f["first"][i] for e in o.cps for i in e]).value_counts().head(8).rename(lambda d:str((T0+pd.Timedelta(days=int(d))).date())).to_dict())
    print("all councils",sorted(f.la.dropna().unique()))
    for nd in ("2024-06-30","2025-12-31","2026-04-30"): print("old points alive to",nd,int(((f["first"]<=30)&(f["last"]>=day(nd))&f.public).sum()))
    o["listed"]=[min([day(t) for t in ["2024-04-01"] if False] or [0]) for _ in range(len(o))]
