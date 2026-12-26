"""Stage A: ID systems and station universes. No loads."""
import pandas as pd, numpy as np, re, openpyxl
from pathlib import Path
R=Path(__file__).resolve().parents[2]; D=R/"data_raw/chargeplace_scotland_2024_2026/reports"
a=pd.read_parquet(R/"data_cache/scotland_official_sessions.parquet",columns=["cp","t","site","file"]); b=pd.read_parquet(R/"data_cache/scotland_sessions.parquet",columns=["cp","t"])
rep=[]
for p in sorted(D.glob("*.csv")):
    try: x=pd.read_csv(p,dtype=str,encoding="utf-8-sig")
    except UnicodeDecodeError: x=pd.read_csv(p,dtype=str,encoding="cp1252")
    x=x.iloc[:,:12]; x.columns=["month","com","disp","owner","la","pc","domain","n","kwh","faults","up","cat"]; rep.append(x.assign(file=p.stem)[["month","com","disp","owner","la","pc","domain","cat","file"]])
rep=pd.concat(rep,ignore_index=True); print(rep.groupby("file").agg(n=("com","size"),com=("com","nunique"),disp=("disp","nunique"),same=("com",lambda s:(s==rep.loc[s.index,"disp"]).mean())).to_string()); print(rep.cat.value_counts().to_dict(),rep.domain.value_counts().head(5).to_dict())
com,disp=set(rep.com),set(rep.disp); df=rep[rep.com!=rep.disp].drop_duplicates(["com","disp"]); print("com!=disp pairs",len(df)); print(df[["com","disp","la","cat"]].sample(12,random_state=0).to_string()); print("a com id that is another point's display id",len((set(df.com)&disp)))
a["m"]=a.t.dt.strftime("%Y-%m"); S={m:set(g.cp) for m,g in a.groupby("m") if len(g)>5000}; b["m"]=b.t.dt.strftime("%Y-%m"); S|={m:set(g.cp) for m,g in b.groupby("m") if len(g)>5000}
onlycom,onlydisp=set(df.com)-disp,set(df.disp)-com; cat=rep.drop_duplicates("disp",keep="last").set_index("disp").cat; catc=rep.drop_duplicates("com",keep="last").set_index("com").cat
prev=set()
for m in sorted(S):
    s=S[m]; c=pd.Series({x:cat.get(x,catc.get(x,"none")) for x in s}).value_counts().to_dict(); print(m,len(s),"never before",len(s-prev),"| only-com ids",len(s&onlycom),"only-display ids",len(s&onlydisp),"| APT",sum(x.startswith("APT") for x in s),c); prev|=s
rep.to_parquet(R/"data_cache/scotland_reports.parquet")

