"""Stage A: parse official ChargePlace Scotland files (Apr 2024 - Oct 2026). Prints counts and dates only."""
import datetime as dt, re, csv, io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, openpyxl, pandas as pd
R=Path(__file__).resolve().parents[2]; D=R/"data_raw/chargeplace_scotland_2024_2026"
E0=dt.datetime(1899,12,30)
def dur(v):
    if v is None or v=="": return np.nan
    if isinstance(v,dt.timedelta): return v.total_seconds()/3600
    if isinstance(v,dt.datetime): return (v-E0).total_seconds()/3600 if v.year<1950 else np.nan
    if isinstance(v,dt.time): return v.hour+v.minute/60+v.second/3600
    if isinstance(v,(int,float)): return ("num",float(v))
    s=str(v).strip(); m=re.fullmatch(r"(?:(\d+)\s*days?,?\s*)?(\d+):(\d+)(?::(\d+))?(?:\.\d+)?",s)
    if m: return int(m[1] or 0)*24+int(m[2])+int(m[3])/60+int(m[4] or 0)/3600
    m=re.fullmatch(r"(19\d\d)-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d).*",s)
    if m: return (dt.datetime(*map(int,m.groups()))-E0).total_seconds()/3600
    try: return ("num",float(s))
    except ValueError: return np.nan
def when(v):
    if isinstance(v,dt.datetime): return v
    if isinstance(v,(int,float)): return E0+dt.timedelta(days=float(v))
    s=str(v).strip() if v is not None else ""
    for f in ("%Y-%m-%d %H:%M:%S","%d/%m/%Y %H:%M","%d/%m/%Y %H:%M:%S","%Y-%m-%d %H:%M","%Y-%m-%dT%H:%M:%S"):
        try: return dt.datetime.strptime(s[:19],f)
        except ValueError: pass
    return pd.NaT
def rows(p):
    if p.suffix==".csv":
        b=p.read_bytes()
        try: t=b.decode("utf-8-sig")
        except UnicodeDecodeError: t=b.decode("cp1252")
        yield from csv.reader(io.StringIO(t)); return
    ws=openpyxl.load_workbook(p,read_only=True,data_only=True).worksheets[0]; blank=0
    for r in ws.iter_rows(values_only=True):
        if all(x is None for x in r):
            blank+=1
            if blank>3000: return
            continue
        blank=0; yield r
def parse(p):
    it=rows(p); hd=[re.sub(r"[^a-z]","",str(x).lower()) if x is not None else "" for x in next(it)]
    find=lambda *k:next((i for i,c in enumerate(hd) if any(c.startswith(q) for q in k)),None)
    ix=dict(cp=find("cpid","displayid","chargingpointid"),kwh=find("consum"),h=find("duration"),t=find("start"),site=find("site"),ty=find("connectortype","chargingtype"))
    note=""
    if ix["h"] is None: ix["h"]=ix["t"]-1; note=f"no duration header, using column {ix['h']} ({hd[ix['h']]!r})"
    out=[]
    for r in it:
        g=lambda k:r[ix[k]] if ix[k] is not None and ix[k]<len(r) else None
        if g("cp") in (None,""): continue
        out.append((re.sub(r"\.0$","",str(g("cp")).strip()),g("kwh"),dur(g("h")),when(g("t")),str(g("site") or "").strip(),str(g("ty") or "").strip().lower()))
    f=pd.DataFrame(out,columns=["cp","kwh","h","t","site","ty"]); n=f.h.map(lambda v:isinstance(v,tuple))
    if n.any():
        x=f.h[n].map(lambda v:v[1]); sec=x.median()>5; f.loc[n,"h"]=x/3600 if sec else x*24; note+=f" numeric durations {n.mean():.3f} read as {'seconds' if sec else 'days'}"
    f["h"]=f.h.astype(float); f["kwh"]=pd.to_numeric(f.kwh,errors="coerce"); f["t"]=pd.to_datetime(f.t); f["file"]=p.stem
    return f,note
if __name__=="__main__":
    fs=sorted((D/"sessions").iterdir(),key=lambda p:-p.stat().st_size)
    with ProcessPoolExecutor(9) as e: rs=list(e.map(parse,fs))
    for f,n in sorted(rs,key=lambda x:x[0].file[0]):
        m=f.t.dt.strftime("%Y-%m").value_counts().head(3).to_dict(); print(f.file[0][:44],len(f),"cps",f.cp.nunique(),"bad t/h/kwh",f.t.isna().sum(),f.h.isna().sum(),f.kwh.isna().sum(),m,"types",f.ty.value_counts().head(4).to_dict(),n)
    a=pd.concat([r[0] for r in rs],ignore_index=True); a.to_parquet(R/"data_cache/scotland_official_sessions.parquet"); print(a.shape)
