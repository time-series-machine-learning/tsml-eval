"""HC2.1 with LITETime as a fifth component, from results files, original splits.

Usage: python hc21_lite.py <UCR|Multiverse> <output folder>
Rebuilds HC2.1 (weights train accuracy ** 4, probabilities over class prior ** 0.5) and checks it
against the published scores. LITE has train files on 95 UCR problems only (see hc21_lite_own_weight.py), so here it gets the mean weight of the others.
"""
import sys, os
import numpy as np, pandas as pd
tag=sys.argv[1]; R=f"C:/Code/ShapeletBasedTSML/results/{'ucr' if tag=='UCR' else 'multiverse'}/"
B={"UCR":"D:/Results/Universe/UCR/","Multiverse":"D:/Results/Multiverse/"}[tag]
ST={"UCR":"D:/Results/STRIDER-final/UCR/ShapeletBased/STRIDER","Multiverse":"D:/Results/STRIDER-final/Multiverse-Iridis6-20261228/STRIDER-final-Multiverse/ShapeletBased/STRIDER"}[tag]
C={"Arsenal":B+"ConvolutionBased/Arsenal","DrCIF":B+"IntervalBased/DrCIF-500","STRIDER":ST,"TDE":B+"DictionaryBased/TDE"}
X={"LITE":B+"DeepLearning/"+("LITETime" if tag=="UCR" else "LITETime-MV"),"MRHydra":B+"ConvolutionBased/MRHydra","RDST":B+"ShapeletBased/RDST"}
def rd(p):
    with open(p) as f:
        f.readline(); f.readline(); h=f.readline().split(","); k=int(h[5]); y=[];q=[]
        for l in f:
            s=l.rstrip().split(",")
            if len(s)<3+k: continue
            y.append(int(float(s[0]))); q.append([float(v) for v in s[3:3+k]])
    return np.array(y),np.array(q),float(h[0]),float(h[1])
def sc(y,p,r=None):
    k=p.shape[1]; p=p/p.sum(1,keepdims=True); rng=np.random.RandomState(0)
    m=p.max(1,keepdims=True); h=np.array([rng.choice(np.flatnonzero(a)) for a in (p==m)]); acc=(h==y).mean()
    bal=np.mean([(h[y==c]==c).mean() for c in np.unique(y)]); return acc,bal,-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean()
out=[];skip=[]
for d in pd.read_csv(R+"problems.csv").iloc[:,0].unique():
    f=lambda r,s:f"{r}/Predictions/{d}/{s}Resample0.csv"
    need=[f(r,s) for r in C.values() for s in ("train","test")]+[f(r,"test") for r in X.values()]
    miss=[n for n in need if not os.path.exists(n)]
    if [m for m in miss if "RDST" not in m and "MRHydra" not in m]: skip.append((d,[m.split("/")[-4] for m in miss])); continue
    P={};w={}
    for n,r in C.items():
        yt,_,a,_=rd(f(r,"train")); w[n]=(a if a>=0 else np.nan)**4
        y,P[n],_,_=rd(f(r,"test"))
        if n=="STRIDER": k=P[n].shape[1]; prior=np.bincount(yt,minlength=k)/len(yt)
        elif n=="Arsenal": y0=y
        assert (y==y0).all()
    acc={}
    for n,r in X.items():
        if not os.path.exists(f(r,"test")): continue
        yy,p,a,t=rd(f(r,"test"))
        if len(yy)!=len(y) or (yy!=y).any() or p.shape[1]!=k: print("MISMATCH",d,n); continue
        P[n]=p; acc[n]=a
    def comb(W):
        q=sum(W[n]*P[n] for n in W)/np.maximum(prior,1e-12)**0.5; return q
    m=np.mean(list(w.values())); V={"HC2.1":w}
    if "LITE" in P:
        V.update({"+LITE":{**w,"LITE":m},"+LITE half":{**w,"LITE":m/2},"+LITE double":{**w,"LITE":2*m},"+LITE test acc (ceiling)":{**w,"LITE":acc["LITE"]**4}})
        o={n:v for n,v in w.items() if n!="Arsenal"}; V["LITE for Arsenal"]={**o,"LITE":np.mean(list(o.values()))}
    if "MRHydra" in P: V["+MR-Hydra"]={**w,"MRHydra":m}
    if "RDST" in P: V["+RDST"]={**w,"RDST":m}
    for n,W in V.items(): out.append((d,n)+sc(y,comb(W)))
    for n in ("LITE","MRHydra","Arsenal","STRIDER"):
        if n in P: out.append((d,n+" alone")+sc(y,P[n]))
    maj=np.tile(prior,(len(y),1)); u=np.bincount(y,minlength=k); out.append((d,"Majority",u.max()/len(y),1/(u>0).sum(),-np.log(np.clip(maj[np.arange(len(y)),y],1e-15,1)).mean()))
o=pd.DataFrame(out,columns=["dataset","method","acc","bal","ll"]); o.to_csv(sys.argv[2]+f"/lite_{tag}.csv",index=False)
print(tag,o.dataset.nunique(),"skipped",skip)
ref=pd.read_csv(R+"HC2.1.csv"); ref=ref[ref["resample"]==0].set_index("dataset"); mine=o[o.method=="HC2.1"].set_index("dataset"); j=mine.join(ref,how="inner")
print("check v published HC2.1: n",len(j),"max |acc|",(j.acc-j.accuracy).abs().max(),"max |bal|",(j.bal-j.balanced_accuracy).abs().max(),"max |ll|",(j.ll-j.log_loss).abs().max())
