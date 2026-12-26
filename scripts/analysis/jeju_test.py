"""Jeju test, frozen in docs/JEJU_PROTOCOL.md.
--dry : synthetic energy, no usage column read (planted: new = 0.5 x old, first week 0.6 of that)
--qc  : reads energy, reports on OLD chargers only
--run : the test, once. Writes results/jeju_test.json"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
MODE=sys.argv[1]; R=Path(__file__).resolve().parents[2]; F=R/"data_raw/jeju_daily_sealed/jeju_daily_20221130.csv"; rng=np.random.default_rng(1); D=pd.Timedelta
FAC=json.loads((R/"results/scotland_type_factors.json").read_text()); B=5000
AGG="sum"; CAP={0:7*24*1.1,1:100*24*1.1}   # kWh/day per charger: above = recording error, set to missing-as-cap
# ---- chargers, calendar (stage-1 tables only)
g=pd.read_parquet(R/"data_cache/jeju_chargers.parquet").set_index("key"); p=pd.read_parquet(R/"data_cache/jeju_presence.parquet"); T0,T1=p.date.min(),p.date.max(); NT=(T1-T0).days+1
g["F"]=(g.a-T0).dt.days; g["L"]=(g.b-T0).dt.days; g["bus"]=g.typ.fillna("").str.contains("버스"); g["fast"]=(g.typ!="완속").astype(int); g["grp"]=(g.op=="환경부")*2+g.fast
p["op"]=p.key.map(g.op); n=p.groupby(["date","op"]).size().unstack(); ok=(n>=.5*n.rolling(57,center=True,min_periods=20).median()).all(axis=1).reindex(pd.date_range(T0,T1),fill_value=False).to_numpy(); ok[(pd.Timestamp("2022-06-23")-T0).days:]=False
I={k:i for i,k in enumerate(g.index)}; F0,L0,G,BUS,FA=(g[c].to_numpy() for c in ("F","L","grp","bus","fast")); SID=g.sid.to_numpy()
# ---- openings: the frozen main sample
exec((Path(__file__).parent/"jeju_openings3.py").read_text(encoding="utf-8").split("def ev(x)")[0].split("import pandas as pd, json")[1].replace("from pathlib import Path","").replace("R=Path(__file__).resolve().parents[2]; ","").replace("g=pd","g_=pd").replace("g.a.min()","g_.a.min()").replace("g.groupby","g_.groupby").replace("; print(base)",""))
x=c[~c.swap&~c.bus&c.new_id].sort_values(["sid","a"]).copy(); x["e"]=((x.sid!=x.sid.shift())|((x.a-x.a.shift())>D(days=30))).cumsum()
ev=[dict(m=np.array([I[k] for k in q.key]),d0=int(q.a.max().toordinal()-T0.toordinal())+1,sid=q.sid.iloc[0],a=q.a.min(),strict=bool((q.same_day<5).all()),site_before=bool(q.site_before.any())) for _,q in x.groupby("e")]
print("openings",len(ev),"chargers",len(x),"strict",sum(e["strict"] for e in ev),"| days not used",int((~ok).sum()),"by group (0/1 province slow/fast, 2/3 ministry slow/fast)",np.bincount(G[np.concatenate([e["m"] for e in ev])],minlength=4),"old",np.bincount(G[(F0<=30)&(L0>=300)&~BUS],minlength=4))
# ---- energy matrix
if MODE=="--dry":
    base=rng.gamma(2,10,len(g)); E=rng.gamma(1.,1.,(NT,len(g)))*base; pp=np.zeros((NT,len(g)),bool); pp[(p.date-T0).dt.days,p.key.map(I)]=True
    for e in ev: E[:,e["m"]]*=.5; E[e["d0"]:e["d0"]+7,e["m"]]*=.6
    for i in range(len(g)): E[:F0[i],i]=0; E[L0[i]+1:,i]=0
else:
    C={"충전소 아이디":"sid","충전기 아이디":"cid","충전기 타입":"typ","충전 일자":"date","충전량":"kwh"}; d=pd.read_csv(F,encoding="cp949",usecols=list(C),dtype=str).rename(columns=C); d["i"]=(d.sid.str.strip()+"|"+d.cid.str.strip()).map(I); d["t"]=(pd.to_datetime(d.date)-T0).dt.days; d["kwh"]=pd.to_numeric(d.kwh.str.replace(",",""),errors="coerce")
    if MODE=="--qc":
        old=(F0<=30)&(L0>=300)&~BUS; d=d[old[d.i]]; f=FA[d.i]; print("OLD chargers",int(old.sum()),"rows",len(d),"missing",int(d.kwh.isna().sum()),"negative",int((d.kwh<0).sum()),"zero",int((d.kwh==0).sum())); print(d.groupby(G[d.i]).kwh.describe(percentiles=[.01,.5,.99,.999]).round(1).to_string())
        k=d.groupby(["i","t"]).kwh.agg(["size","nunique","sum","max"]); w=k[k["size"]>1]; print("charger-days with several rows",len(w),"all rows identical and nonzero",int(((w.nunique_ if False else w["nunique"])==1).mul(w["max"]>0).sum()),"only one nonzero",int((w["sum"]==w["max"]).sum()))
        s=k["sum"]; ff=FA[s.index.get_level_values(0)]; print("above cap slow",int((s[ff==0]>CAP[0]).sum()),"fast",int((s[ff==1]>CAP[1]).sum()))
        a=np.zeros((NT,len(g))); a[s.index.get_level_values(1),s.index.get_level_values(0)]=s; m=pd.DataFrame({q:a[:,old&(G==q)].mean(1) for q in range(4) if (old&(G==q)).any()},index=pd.date_range(T0,T1)); print(m.resample("MS").mean().round(1).to_string()); sys.exit()
    s=d.groupby(["i","t"]).kwh.agg(AGG); E=np.zeros((NT,len(g))); E[s.index.get_level_values(1),s.index.get_level_values(0)]=s.fillna(0); E=np.minimum(np.maximum(E,0),np.array([CAP[v] for v in FA]))
# ---- one row per (real or masked) opening
W=dict(w1=(0,7),first28=(7,35),mature=(91,182))
def row(m,d0,old):
    y=E[:,m].sum(1); peer=np.zeros(NT); o2=old.copy(); o2[m]=False; fo={"council":np.zeros(2),"type":np.zeros(2)}; pr=0.; lo=max(0,d0-91); wb=np.arange(lo,d0)[ok[lo:d0]]
    for q in np.unique(G[m]):
        z=E[:,o2&(G==q)].mean(1); k=(G[m]==q).sum(); peer+=k*z; v=k*z[wb].mean(); pr+=v; ft="fast" if q%2 else "AC"
        for a,b in (("council","council mean"),("type","type mean")): fo[a]+=v*np.array([FAC[f"{b}|{w}|{ft}|real"]["est"] for w in ("first28","mature")])
    r=dict(n=len(m),fc=pr)
    for w,(a,b) in W.items():
        u=np.arange(d0+a,min(d0+b,NT)); u=u[ok[u]]; r["y_"+w],r["p_"+w]=(y[u].mean(),peer[u].mean()) if len(u)>=(b-a)/2 else (np.nan,np.nan)
    for a in fo: r[f"s_{a}_first28"],r[f"s_{a}_mature"]=fo[a]
    return r
real,mask=[],[]
for j,e in enumerate(ev):
    old=(F0<=30)&(L0>=e["d0"]+182)&~BUS; inf=dict(j=j,cs=e["sid"],cw=str(e["a"].to_period("W")),strict=e["strict"],site_before=e["site_before"],ministry=bool(G[e["m"][0]]>=2),fast=bool(FA[e["m"]].all()),wave=e["a"].strftime("%Y%m")); real.append({**row(e["m"],e["d0"],old),**inf}); k=t=0
    while k<20 and t<600:
        t+=1; m=np.concatenate([rng.choice(np.where(old&(G==q))[0],(G[e["m"]]==q).sum(),replace=False) for q in np.unique(G[e["m"]])]); h=np.arange(max(1,e["d0"]-11),e["d0"]+10); h=h[E[h,rng.choice(m)]>0]
        if len(h)==0: continue
        d0=int(rng.choice(h))+1
        if d0+182>NT: d0=min(d0,NT-182)
        mask.append({**row(m,d0,old),**inf}); k+=1
real,mask=pd.DataFrame(real),pd.DataFrame(mask); ys=["y_w1","y_first28","y_mature"]; print("incomplete windows dropped: real",int(real[ys].isna().any(axis=1).sum()),"masked",int(mask[ys].isna().any(axis=1).sum())); real,mask=real.dropna(subset=ys),mask.dropna(subset=ys)
def test(r,m):
    out={}
    for cl in ("cs","cw"):
        las=sorted(set(r[cl])); ix={v:i for i,v in enumerate(las)}; m_=m[m.j.isin(r.j)]; lr,lm=r[cl].map(ix).to_numpy(),m_[cl].map(ix).to_numpy(); K=len(las); BB=np.random.default_rng(3).multinomial(K,np.ones(K)/K,B).astype(float)
        def rat(a,b,l): a,b=np.asarray(a,float),np.asarray(b,float); return np.r_[a.sum()/b.sum(),(BB@np.bincount(l,a,K))/(BB@np.bincount(l,b,K))]
        ci=lambda v:dict(est=float(v[0]),lo=float(np.nanpercentile(v[1:],2.5)),hi=float(np.nanpercentile(v[1:],97.5)))
        o=dict(clusters=K,openings=len(r),masked=len(m_)); S=dict(real=(r,lr),masked=(m_,lm)); v={}
        for s,(z,l) in S.items():
            v[s,"ramp"]=rat(z.y_w1/z.p_w1,z.y_mature/z.p_mature,l); v[s,"gap"]=rat(z.y_mature-z.p_mature,z.n,l); v[s,"gap_rel"]=rat(z.y_mature,z.p_mature,l)
            for w in ("first28","mature"):
                y=z["y_"+w]; v[s,"level_"+w]=rat(y,z.n,l); v[s,"forecast_"+w]=rat(z.fc,z.n,l); v[s,"bias_"+w]=rat(z.fc-y,z.n,l); v[s,"relbias_"+w]=rat(z.fc-y,y,l); v[s,"mae_"+w]=rat((z.fc-y).abs(),z.n,l)
                for a in ("council","type"):
                    q=z[f"s_{a}_{w}"]; v[s,f"scaled_{a}_change_{w}"]=rat((q-y).abs()-(z.fc-y).abs(),(z.fc-y).abs(),l); v[s,f"scaled_{a}_relbias_{w}"]=rat(q-y,y,l); v[s,f"scaled_{a}_mae_{w}"]=rat((q-y).abs(),z.n,l)
        for (s,k),u in v.items(): o[f"{k}|{s}"]=ci(u)
        for k in {k for _,k in v}: o[k+"|diff"]=ci(v["real",k]-v["masked",k])
        out[cl]=o
    H=dict(H1=("ramp|diff",-1),H2=("bias_first28|diff",1),H3=("gap|real",-1),H4=("scaled_council_change_first28|real",-1)); out["verdict"]={}
    for h,(k,sg) in H.items():
        a,b=out["cs"][k],out["cw"][k]; good=lambda c:min(sg*c["lo"],sg*c["hi"])>0
        out["verdict"][h]="opposite" if sg*a["est"]<=0 else "consistent" if good(a) and good(b) else "same sign, uncertain"
    return out
sub=dict(main=real.n>0,strict=real.strict,province=~real.ministry,ministry=real.ministry,fast=real.fast,slow=~real.fast,new_site=~real.site_before,without_march2021=real.wave!="202103"); res={k:test(real[s],mask) for k,s in sub.items() if s.sum()>=8}
fm=lambda c:f"{c['est']:+.2f} [{c['lo']:+.2f},{c['hi']:+.2f}]"
for k,r in res.items():
    print("\n##",k,r["cs"]["openings"],"openings",r["cs"]["masked"],"masked |",r["cs"]["clusters"],"stations",r["cw"]["clusters"],"weeks",r["verdict"])
    for q in (["ramp|real","ramp|masked","ramp|diff","level_first28|real","level_first28|masked","forecast_first28|real","bias_first28|real","bias_first28|masked","bias_first28|diff","relbias_first28|real","relbias_first28|masked","level_mature|real","level_mature|masked","gap|real","gap|masked","gap|diff","gap_rel|real","gap_rel|masked","bias_mature|real","mae_first28|real","mae_first28|masked","scaled_council_mae_first28|real","scaled_council_change_first28|real","scaled_council_change_first28|masked","scaled_council_relbias_first28|real","scaled_type_change_first28|real","scaled_council_change_mature|real","scaled_council_relbias_mature|real"] if k in("main","strict") else ["ramp|diff","bias_first28|diff","gap|real","gap_rel|real","scaled_council_change_first28|real"]): print(f"  {q:42s} station {fm(r['cs'][q])}  week {fm(r['cw'][q])}")
if MODE=="--run": (R/"results/jeju_test.json").write_text(json.dumps(res,indent=1),encoding="utf-8"); real.to_parquet(R/"data_cache/jeju_real_rows.parquet"); mask.to_parquet(R/"data_cache/jeju_masked_rows.parquet")
