"""Parse the ChargePlace Scotland workbooks to data_cache/scotland_sessions.parquet and report data quality."""
import datetime as dt, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import openpyxl, pandas as pd, numpy as np
R=Path(r"E:\OneDrive\Codex_project\SiphonCF"); D=R/"data_raw/chargeplace_scotland"
def dur(v):
    if isinstance(v,(int,float)): return float(v)*24
    if isinstance(v,dt.timedelta): return v.total_seconds()/3600
    if isinstance(v,dt.datetime): return (v-dt.datetime(1899,12,30)).total_seconds()/3600 if v.year<1950 else np.nan
    if isinstance(v,dt.time): return v.hour+v.minute/60+v.second/3600
    m=re.fullmatch(r"\s*(?:(\d+)\s*days?,?\s*)?(\d+):(\d+)(?::(\d+))?(?:\.\d+)?\s*",str(v))
    return int(m[1] or 0)*24+int(m[2])+int(m[3])/60+int(m[4] or 0)/3600 if m else np.nan
def start(d,t):
    if isinstance(d,str):
        d=pd.to_datetime(d,dayfirst=True,errors="coerce"); d=None if pd.isna(d) else d.to_pydatetime()
    if isinstance(d,(int,float)): d=dt.datetime(1899,12,30)+dt.timedelta(days=float(d))
    if not isinstance(d,dt.datetime): return pd.NaT
    h=dur(t); 
    return dt.datetime(d.year,d.month,d.day)+dt.timedelta(hours=h) if h==h and h<24 else pd.NaT
def parse(p):
    ws=openpyxl.load_workbook(p,read_only=True,data_only=True); out=[]; info=[]
    for sh in ws.worksheets:
        it=sh.iter_rows(values_only=True); hd=[str(x).strip().lower() if x is not None else "" for x in next(it)]
        ix={k:next((i for i,c in enumerate(hd) if c.startswith(k)),None) for k in ("cpid","consum","durat","start","time","amount")}
        if ix["cpid"] is None: info.append((sh.title,hd)); continue
        info.append((sh.title,hd,ix)); 
        for r in it:
            g=lambda k:r[ix[k]] if ix[k] is not None and ix[k]<len(r) else None
            if g("cpid") is None: continue
            out.append((str(g("cpid")).strip().removesuffix(".0"),g("consum"),dur(g("durat")),start(g("start"),g("time")),g("amount")))
    f=pd.DataFrame(out,columns=["cp","kwh","h","t","amt"]); f["file"]=p.stem
    for c in ("kwh","amt"): f[c]=pd.to_numeric(f[c],errors="coerce")
    return f,p.stem,info
if __name__=="__main__":
    fs=sorted((D/"Sessions_from_CPS").glob("*.xlsx"),key=lambda p:-p.stat().st_size)
    with ProcessPoolExecutor(9) as e: rs=list(e.map(parse,fs))
    for f,n,i in rs: print(n,len(f),"bad time",f.t.isna().sum(),"bad dur",f.h.isna().sum(),"range",f.t.min(),f.t.max(),[x[1] for x in i])
    a=pd.concat([r[0] for r in rs]).sort_values(["cp","t"]).reset_index(drop=True); a["t"]=pd.to_datetime(a.t)
    a.to_parquet(R/"data_cache/scotland_sessions.parquet"); print(a.shape,a.cp.nunique())
