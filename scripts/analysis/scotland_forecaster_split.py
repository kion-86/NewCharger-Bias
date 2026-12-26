"""Post hoc, absolute errors and split of the bias: do cold-start forecasters look different on masked and on real openings? Site mean daily load; same rules, unseen councils."""
import json, numpy as np, contextlib, io
from pathlib import Path
src=(Path(__file__).parent/"scotland_confirm.py").read_text().split("def run(mr,mp")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
from sklearn.ensemble import HistGradientBoostingRegressor as H
m=lambda v,a,b:v[a:b][ok[a:b]].mean() if ok[a:b].any() else np.nan
FAST=o.fast.to_numpy(); N=o.n.to_numpy(float); jp=np.array([z[6] for z in ps]); KEY=f.key.astype(str).to_numpy(); AREA=np.array([k.split()[0] if " " in k else k for k in KEY]); fold=np.arange(len(las))%5; rng.shuffle(fold)
# incumbents' load in the 91 days before day 0, never including the target points
def before(z,cps):
    d0=z[2]; ex=np.zeros(len(f),bool); ex[cps]=True; act=(F0<=d0-91)&(L0>=d0)&~ex&(FA==z[4]); lv=E[d0-91:d0][ok[d0-91:d0]].mean(0); key=KEY[cps[0]]; ar=AREA[cps[0]]; g=lv[act].mean()
    sh=lambda mk,k:(lv[act&mk].sum()+k*g)/((act&mk).sum()+k)
    return [g,sh(LA==z[3],5),sh(AREA==ar,3),sh(KEY==key,1),float(((F0<=d0-28)&(L0>=d0)&~ex&(KEY==key)).sum()),float(z[4]),float(z[5])]
ids=[[I[c] for c in e] for e in o.cps]
# masked points: recover the members from the stored series is impossible, so redraw them with the same rule
rng2=np.random.default_rng(2); PS=[]
for j,r in enumerate(o.itertuples()):
    old=(F0<=30)&(L0>=r.day0+182)&(FA==r.fast); pool=np.where(old&(LA==r.la))[0]
    if len(pool)<max(5,r.n): pool=np.where(old)[0]
    k=t_=0
    while k<10 and t_<200:
        t_+=1; p=rng2.choice(pool,r.n,replace=False); c=np.where(E[r.day0-11:r.day0+10,p[0]]>0)[0]
        if len(c)==0: continue
        d0=r.day0-11+int(rng2.choice(c))+1
        if d0+182<=NT: PS.append((E[:,p].sum(1),None,d0,r.la,r.fast,r.n,j,p)); k+=1
full=lambda z:all(ok[z[2]+a:z[2]+b].any() for a,b in ((0,7),(7,35),(91,182))); SETS={"real":[(*z,i) for z,i in zip(real,ids) if full(z)],"masked":[z for z in PS if full(z)]}; print({a:len(b) for a,b in SETS.items()}); X,Y,L={}, {}, {}
for s_,S in SETS.items():
    X[s_]=np.array([before(z,list(z[7]))+[m(z[0],z[2],z[2]+7)/z[5]] for z in S]); Y[s_]={w:np.array([m(z[0],z[2]+a,z[2]+b)/z[5] for z in S]) for w,(a,b) in dict(first28=(7,35),mature=(91,182)).items()}; L[s_]=np.array([las.index(z[3]) for z in S])
PP={}; out={}; NN={s_:np.array([z[5] for z in S],float) for s_,S in SETS.items()}
for w in ("first28","mature"):
    P={s_:{} for s_ in SETS}
    for s_ in SETS:
        x=X[s_]; P[s_]["type mean"]=x[:,0]; P[s_]["council mean"]=x[:,1]; P[s_]["nearby stations"]=x[:,2]; P[s_]["first 7 days"]=x[:,7]
        for nm,cols in (("trees, site only",list(range(7))),("trees, site + 7 days",list(range(8)))):
            p=np.zeros(len(x))
            for u in range(5):
                tr=fold[L["masked"]]!=u; te=fold[L[s_]]==u; p[te]=np.clip(H(loss="absolute_error",max_iter=150,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=40,early_stopping=False,random_state=0).fit(X["masked"][tr][:,cols],Y["masked"][w][tr]).predict(x[te][:,cols]),0,None)
            P[s_][nm]=p
    PP[w]=P; print("\ntarget",w,"mean load per point real %.1f masked %.1f"%tuple((Y[s_][w]*NN[s_]).sum()/NN[s_].sum() for s_ in SETS)); out[w]={}
    for nm in P["real"]:
        e={}
        for s_ in SETS:
            y,p,n_=Y[s_][w],P[s_][nm],NN[s_]; e[s_]=dict(wape=ci(*rat(np.abs(p-y)*n_,y*n_,L[s_])),bias=ci(*rat((p-y)*n_,y*n_,L[s_])))
        out[w][nm]=e; print(f"  {nm:22s}",*(f"{s_}: err {100*e[s_]['wape']['est']:.0f}% [{100*e[s_]['wape']['lo']:.0f},{100*e[s_]['wape']['hi']:.0f}] bias {100*e[s_]['bias']['est']:+.0f}% [{100*e[s_]['bias']['lo']:+.0f},{100*e[s_]['bias']['hi']:+.0f}] |" for s_ in SETS))



g=lambda e,k=1:f"{k*e['est']:.1f} [{k*e['lo']:.1f}, {k*e['hi']:.1f}]"
res={}
print("\nABSOLUTE ERROR, kWh/day per point; bias; bias split (real)")
for w in PP:
    for nm in PP[w]["real"]:
        r={}
        for s_ in SETS:
            y,p,n_=Y[s_][w],PP[w][s_][nm],NN[s_]; r[s_]=dict(mae=ci(*rat(np.abs(p-y)*n_,n_,L[s_])),bias=ci(*rat((p-y)*n_,n_,L[s_])))
        y1,ym,p,n_=Y["real"]["first28"],Y["real"]["mature"],PP["first28"]["real"][nm],NN["real"]
        if w=="first28": r["site_gap"]=ci(*rat((p-ym)*n_,n_,L["real"])); r["ramp"]=ci(*rat((ym-y1)*n_,n_,L["real"]))
        res[w+"|"+nm]=r
        print(w,nm,"| MAE real",g(r["real"]["mae"]),"masked",g(r["masked"]["mae"]),"| bias real",g(r["real"]["bias"]),"masked",g(r["masked"]["bias"]),("| lower mature level "+g(r["site_gap"])+" ramp "+g(r["ramp"])) if w=="first28" else "")
print("\nBY TYPE, council mean, first28")
for ft in (0,1):
    for s_ in SETS:
        q=np.array([z[4] for z in SETS[s_]])==ft; y,p,n_=Y[s_]["first28"][q],PP["first28"][s_]["council mean"][q],NN[s_][q]; ym=Y[s_]["mature"][q]
        a=rat(np.abs(p-y)*n_,n_,L[s_][q]); print("fast" if ft else "AC",s_,q.sum(),"level first28 %.1f mature %.1f forecast %.1f"%tuple((v*n_).sum()/n_.sum() for v in (y,ym,p)),"MAE",g(ci(*a)),"WAPE",g(ci(*rat(np.abs(p-y)*n_,y*n_,L[s_][q])),100))
print("\nSCALED: one factor per type learned from real openings in other councils")
T=np.array([z[4] for z in SETS["real"]]); lr=L["real"]
for w in PP:
    for nm in ("type mean","council mean","trees, site only"):
        y,p,n_=Y["real"][w],PP[w]["real"][nm],NN["real"]; q=np.zeros(len(y))
        for u in range(5):
            for ft in (0,1):
                tr=(fold[lr]!=u)&(T==ft); te=(fold[lr]==u)&(T==ft); q[te]=p[te]*(y[tr]*n_[tr]).sum()/(p[tr]*n_[tr]).sum()
        a,b=ci(*rat(np.abs(q-y)*n_,y*n_,lr)),ci(*rat(np.abs(p-y)*n_,y*n_,lr)); c=ci(*rat((q-y)*n_,y*n_,lr)); dd=ci(*rat((np.abs(q-y)-np.abs(p-y))*n_,np.abs(p-y)*n_,lr))
        res["scaled|"+w+"|"+nm]=dict(wape=a,bias=c,change=dd); print(w,nm,"WAPE",g(b,100),"->",g(a,100),"bias",g(c,100),"relative change",g(dd,100))
(R/"results/scotland_forecaster_split.json").write_text(json.dumps(res,indent=1))
