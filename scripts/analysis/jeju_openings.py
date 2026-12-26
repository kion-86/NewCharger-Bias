"""Stage 1 for Jeju: identifiers, types and dates only. Sessions, duration, energy and fee are never loaded."""
import pandas as pd, numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[2]; F=R/"data_raw/jeju_daily_sealed/jeju_daily_20221130.csv"
raw=F.open("rb").readline()
for enc in ("utf-8-sig","cp949"):
    try: head=raw.decode(enc).strip(); break
    except UnicodeDecodeError: pass
print(enc,head)
C={"운영기관":"op","충전소 아이디":"sid","충전소 이름":"sname","충전기 아이디":"cid","충전기 타입":"typ","충전 일자":"date"}
d=pd.read_csv(F,encoding=enc,usecols=list(C),dtype=str).rename(columns=C)
print(len(d)); print(d.isna().sum().to_dict())
d["date"]=pd.to_datetime(d.date,errors="coerce"); print("bad dates",d.date.isna().sum(),d.date.min(),d.date.max())
d["key"]=d.sid.str.strip()+"|"+d.cid.str.strip()
print("exact duplicate charger-days",d.duplicated(["key","date"]).sum(),"with same type",d.duplicated(["key","date","typ"]).sum())
print("chargers",d.key.nunique(),"stations",d.sid.nunique()); print(d.groupby("op").agg(rows=("key","size"),chargers=("key","nunique"),a=("date","min"),b=("date","max")))
print(d.groupby("typ").key.nunique())
print("types per charger",d.groupby("key").typ.nunique().value_counts().to_dict(),"names per station",d.groupby("sid").sname.nunique().value_counts().to_dict())
n=d.drop_duplicates(["key","date"]).groupby(["op","date"]).size().unstack(0)
n=n.reindex(pd.date_range(d.date.min(),d.date.max())); print("days without any row",n.index[n.isna().all(axis=1)].strftime("%F").tolist()[:60])
print("active chargers per day, monthly median/min"); print(n.resample("MS").agg(["median","min"]).to_string())
g=d.groupby("key").agg(op=("op","first"),sid=("sid","first"),sname=("sname","first"),typ=("typ","first"),a=("date","min"),b=("date","max"),n=("date","nunique")).reset_index()
print("first appearances per month"); print(g.groupby([g.a.dt.to_period("M"),"op"]).size().unstack(fill_value=0).to_string())
print("last appearances per month"); print(g.groupby([g.b.dt.to_period("M"),"op"]).size().unstack(fill_value=0).to_string())
print("largest first-appearance days"); print(g.groupby(["a","op"]).size().sort_values(ascending=False).head(25).to_string())
g.to_parquet(R/"data_cache/jeju_chargers.parquet"); d[["key","date"]].drop_duplicates().to_parquet(R/"data_cache/jeju_presence.parquet")
