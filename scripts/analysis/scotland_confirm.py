"""Stage B, run once (docs/SCOTLAND_CONFIRM_PROTOCOL.md). Writes results/scotland_confirm.json."""
import json, re, numpy as np, pandas as pd
from scipy.optimize import minimize
import scotland_openings as P, scotland_confirm_data as C
KS,DS=(3,10,30),(3,7,14,28); R=P.R; NT=C.NT; rng=np.random.default_rng(1)
q_=lambda k:k/(k+1); gr=np.arange(0,8.01,.02)
def padd(Y): m=max(map(len,Y)); return np.array([np.r_[y,np.full(m-len(y),np.nan)] for y in Y])
def costs(K,PF,k): z=np.asarray(K)[:,None]-PF; return np.nanmean(np.where(np.isnan(z),np.nan,np.maximum(z,0)+k*np.maximum(-z,0)),1)
def hind(Y,k): return np.array([costs([np.quantile(y,q_(k))],y[None],k)[0] for y in Y])
# ---- rules fitted on the 96 pilot openings only
_,pf,pE,pok=P.panel(); po=P.openings(pf,False); ix={c:i for i,c in enumerate(pf.index)}; pick=lambda y,ok,a,b:y[a:b][ok[a:b]]
pY=[pE[:,[ix[c] for c in r.cps]].sum(1) for r in po.itertuples()]; pfut=[pick(y,pok,d+91,d+182) for y,d in zip(pY,po.day0)]; PF=padd(pfut); Np,Fp=po.n.to_numpy(float),po.fast.to_numpy()
rules={}
for k in KS:
    best=lambda fun,X:min((minimize(fun,x,method="Nelder-Mead",options=dict(maxiter=600,xatol=1e-3,fatol=1e-3)) for x in X),key=lambda z:z.fun).x
    cf=[abs(best(lambda b:costs(abs(b[0])*Np[Fp==t],PF[Fp==t],k).sum(),[[10],[40],[120]])[0]) for t in (False,True)]
    for d in DS:
        oq=np.array([np.quantile(pick(y,pok,z,z+d),q_(k)) for y,z in zip(pY,po.day0)]); base=np.array(cf)[Fp.astype(int)]*Np
        m=gr[np.argmin([costs(v*oq,PF,k).sum() for v in gr])]; b=np.abs(best(lambda b:costs(abs(b[0])*oq+abs(b[1])*base,PF,k).sum(),[[m,.1],[.5,.7],[.1,1]])); rules[d,k]=dict(mult=float(m),own=float(b[0]),share=float(b[1]),fixed_ac=cf[0],fixed_fast=cf[1])
print("frozen main rule",rules[7,10],flush=True)
# ---- confirmation sample
s,f,rep,x=C.build(); f["la"]=f.la.replace({"Stirling Council":"Stirling","Comhairle Nan Eilean Siar":"Na h-Eileanan an Iar"})
norm=lambda v:re.sub(r"[^a-z0-9]","",str(v).lower()); sn=f.site.map(lambda v:norm(v) if isinstance(v,str) else None)
s2p=pd.DataFrame(dict(sn=sn,pc=f.pc)).dropna().groupby("sn").pc.agg(lambda v:v.value_counts().index[0]); f["key"]=f.pc.where(f.pc.notna(),sn.map(s2p)).fillna(sn)
src=open(C.__file__).read(); src=src[src.index("def candidates"):src.index('if __name__')].replace("<=30)).any()","<=90)).any()"); exec(src,C.__dict__); o=C.candidates(f)
f=f[f.public]; I={c:i for i,c in enumerate(f.index)}; t=s[s.cp.isin(f.index)]; E=np.zeros((NT,len(f))); np.add.at(E,(t.d.to_numpy(),t.cp.map(I).to_numpy()),t.kwh.to_numpy())
g=pd.Series(np.bincount(t.d,minlength=NT)); ok=(g>=.5*g.rolling(57,center=True,min_periods=20).median()).to_numpy(); print("missing days",int((~ok).sum()))
F0,L0,FA,LA=f["first"].to_numpy(),f["last"].to_numpy(),f.fast.to_numpy(),np.array([v if isinstance(v,str) else "" for v in f.la],dtype=object); print("old points with a council",int(((F0<=30)&(LA!="")).sum()),"of",int((F0<=30).sum())); pilot={c for e in po.cps for c in e}; assert not any(c in pilot for e in o.cps for c in e)
def early_late(y,net,d0,n): m=lambda v,a,b:v[a:b][ok[a:b]].mean() if ok[a:b].any() else np.nan; return m(y,d0,d0+n)/m(net,d0,d0+n),m(y,d0+91,d0+182)/m(net,d0+91,d0+182),m(y,d0,d0+n),m(y,d0+91,d0+182)
real,ps,fell=[],[],0
for j,r in enumerate(o.itertuples()):
    old=(F0<=30)&(L0>=r.day0+182)&(FA==r.fast); net=E[:,old].mean(1); real.append((E[:,[I[c] for c in r.cps]].sum(1),net,r.day0,r.la,r.fast,r.n,j))
    pool=np.where(old&(LA==r.la))[0]
    if len(pool)<max(5,r.n): pool=np.where(old)[0]; fell+=1
    k=tries=0
    while k<20 and tries<400:
        tries+=1; p=rng.choice(pool,r.n,replace=False); c=np.where(E[r.day0-11:r.day0+10,p[0]]>0)[0]
        if len(c)==0: continue
        d0=r.day0-11+int(rng.choice(c))+1
        if d0+182>NT: continue
        ps.append((E[:,p].sum(1),net,d0,r.la,r.fast,r.n,j)); k+=1
print("openings",len(real),"masked",len(ps),"network-wide pools",fell,flush=True)
las=sorted(set(o.la)); Lr=np.array([las.index(z[3]) for z in real]); Lp=np.array([las.index(z[3]) for z in ps]); B=np.array([np.bincount(rng.integers(0,len(las),len(las)),minlength=len(las)) for _ in range(5000)])
fut=[pick(z[0],ok,z[2]+91,z[2]+182) for z in real]; futp=[pick(z[0],ok,z[2]+91,z[2]+182) for z in ps]; QF,QP=padd(fut),padd(futp)
def by(v,L): return np.bincount(L,v,len(las))
def rat(a,b,L): A,Q=by(a,L),by(b,L); return a.sum()/b.sum(),(B@A)/np.maximum(B@Q,1e-9)
def ci(p,b): return dict(est=float(p),lo=float(np.nanpercentile(b,2.5)),hi=float(np.nanpercentile(b,97.5)))
def pv(b): b=b[np.isfinite(b)]; return float(min(1,2*min((b<=0).mean(),(b>=0).mean())+2/len(b)))
def run(mr,mp,full=False):
    o_={}; lr,lp=Lr[mr],Lp[mp]; ir,ip=np.where(mr)[0],np.where(mp)[0]
    for n in DS:
        T=np.array([early_late(*real[i][:3],n) for i in ir]); U=np.array([early_late(*ps[i][:3],n) for i in ip]); a,b=np.isfinite(T).all(1),np.isfinite(U).all(1)
        r1,b1=rat(T[a,0],T[a,1],lr[a]); r2,b2=rat(U[b,0],U[b,1],lp[b]); o_[f"ramp{n}"]=dict(real=ci(r1,b1),masked=ci(r2,b2),diff=ci(r1-r2,b1-b2),p=pv(b1-b2),raw_real=float(T[a,2].sum()/T[a,3].sum()),raw_masked=float(U[b,2].sum()/U[b,3].sum()))
        for k in KS:
            if not full and not(n==7 and k==10): continue
            oq=lambda S,i_:np.array([np.quantile(v,q_(k)) if len(v) else 0. for v in (pick(S[i][0],ok,S[i][2],S[i][2]+n) for i in i_)]); qr,qp=oq(real,ir),oq(ps,ip); w=rules[n,k]
            cr,hr,cp,hp=costs(qr,QF[mr],k),hind([fut[i] for i in ir],k),costs(qp,QP[mp],k),hind([futp[i] for i in ip],k)
            a1,c1=rat(cr,hr,lr); a2,c2=rat(cp,hp,lp); N=o.n.to_numpy(float)[mr]; base=np.where(o.fast.to_numpy()[mr],w["fixed_fast"],w["fixed_ac"])*N
            K=dict(simple=w["own"]*qr+w["share"]*base,mult=w["mult"]*qr,fixed=base); e=dict(excess_real=ci(a1-1,c1-1),excess_masked=ci(a2-1,c2-1),diff=ci(a1-a2,c1-c2),p=pv(c1-c2),own_cost=float(cr.mean()),hindsight=float(hr.mean()))
            for m,v in K.items(): v=costs(v,QF[mr],k); r_,b_=rat(v,cr,lr); e[m]=dict(cost=float(v.mean()),vs_own=ci(r_-1,b_-1),p=pv(b_-1))
            o_[f"d{n}_k{k}"]=e
    return o_
allr,allp=np.ones(len(real),bool),np.ones(len(ps),bool); jp=np.array([z[6] for z in ps]); out=dict(n=len(real),points=int(o.n.sum()),councils=len(las),fast=int(o.fast.sum()),rules={f"d{a}_k{b}":v for (a,b),v in rules.items()},main=run(allr,allp,True))
M=out["main"]; ps_=dict(H1=M["ramp7"]["p"],H2=M["d7_k10"]["p"],H3=M["d7_k10"]["simple"]["p"]); order=sorted(ps_,key=ps_.get); h=0
holm={}
for i,q in enumerate(order): h=max(h,min(1,ps_[q]*(3-i))); holm[q]=h
sign=dict(H1=M["ramp7"]["diff"]["est"]<0,H2=M["d7_k10"]["diff"]["est"]>0,H3=M["d7_k10"]["simple"]["vs_own"]["est"]<0); out["tests"]={q:dict(p=ps_[q],holm=holm[q],direction=bool(sign[q]),supported=bool(sign[q] and holm[q]<.05)) for q in ps_}; print(json.dumps(out["tests"]))
r2=pd.concat([rep.assign(m=rep.file.str[:6])[["com","m"]],x[["com","m"]]]); fr=r2.groupby("com").m.min(); mon=lambda m:int(m[:4])*12+int(m[4:])
def early(e): return any(c in fr.index and mon(fr[c])-1<=mon((C.T0+pd.Timedelta(days=int(F0[I[c]]))).strftime("%Y%m"))-2 for c in e)
kv=f.key.to_numpy(object); subs=dict(strict=o.day0.to_numpy()>C.day("2024-04-01"),AC=~o.fast.to_numpy(),fast=o.fast.to_numpy(),not_listed_early=np.array([not early(e) for e in o.cps]),new_site=np.array([not ((kv==r.key)&(F0<min(F0[I[c]] for c in r.cps)-28)).any() for r in o.itertuples()]),single=o.n.to_numpy()==1)
out["subsets"]={n:dict(n=int(m.sum()),**run(m,m[jp])) for n,m in subs.items()}
# post hoc: masked openings with similar mature load
mat=np.array([v.mean() for v in fut]); matp=np.array([v.mean() for v in futp]); keep=np.zeros(len(ps),bool)
for j in range(len(real)):
    c=np.where(jp==j)[0]; c=c[np.argsort(np.abs(np.log((matp[c]+.5)/(mat[j]+.5))))[:5]]; keep[c]=True
near=np.array([np.abs(np.log((matp[(jp==j)&keep]+.5)/(mat[j]+.5))).max()<np.log(1.5) if ((jp==j)&keep).any() else False for j in range(len(real))])
out["posthoc_volume_matched"]=dict(n=int(near.sum()),mean_real=float(mat[near].mean()),mean_masked=float(matp[keep&near[jp]].mean()),mean_real_all=float(mat.mean()),mean_masked_all=float(matp.mean()),**run(near,keep&near[jp]))
out["network_wide_pools"]=fell
cv=lambda S:[round(float(np.nansum([early_late(z[0],z[1],z[2]+a,14)[0] for z in S if ok[z[2]+a:z[2]+a+14].any()])/np.nansum([early_late(z[0],z[1],z[2],7)[1] for z in S if ok[z[2]+a:z[2]+a+14].any()])),3) for a in range(0,91,14)]
def curve(S): 
    out_=[]
    for a in range(0,182,14):
        nu=de=0
        for z in S:
            if z[2]+a+14<=NT and ok[z[2]+a:z[2]+a+14].any(): v=early_late(z[0],z[1],z[2],7)[1]; w_=ok[z[2]+a:z[2]+a+14]; nu+=z[0][z[2]+a:z[2]+a+14][w_].mean()/z[1][z[2]+a:z[2]+a+14][w_].mean(); de+=v
        out_.append(round(float(nu/de),3))
    return out_
out["curve"]=dict(real=curve(real),masked=curve(ps)); (R/"results/scotland_confirm.json").write_text(json.dumps(out,indent=1))
fm=lambda c:f"{c['est']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}]"
for k,v in M.items():
    if k[0]=="r": print(k,"real",fm(v["real"]),"masked",fm(v["masked"]),"diff",fm(v["diff"]),"raw %.2f/%.2f"%(v["raw_real"],v["raw_masked"]))
    else: print(k,"excess real",fm(v["excess_real"]),"masked",fm(v["excess_masked"]),"diff",fm(v["diff"]),"| simple",fm(v["simple"]["vs_own"]),"mult",fm(v["mult"]["vs_own"]),"fixed",fm(v["fixed"]["vs_own"]))
for n,v in out["subsets"].items(): print(n,v["n"],"ramp7",fm(v["ramp7"]["real"]),"vs",fm(v["ramp7"]["masked"]),"diff",fm(v["ramp7"]["diff"]),"ramp28",fm(v["ramp28"]["real"]),"excess diff",fm(v["d7_k10"]["diff"]),"simple",fm(v["d7_k10"]["simple"]["vs_own"]))
print(out["curve"])

v=out['posthoc_volume_matched']; print('volume matched',v['n'],{k:round(v[k],1) for k in ('mean_real','mean_masked','mean_real_all','mean_masked_all')},'ramp7',fm(v['ramp7']['real']),fm(v['ramp7']['masked']),'excess',fm(v['d7_k10']['excess_real']),fm(v['d7_k10']['excess_masked']),'diff',fm(v['d7_k10']['diff']),'simple',fm(v['d7_k10']['simple']['vs_own']))

