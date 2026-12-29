"""HC2.1 with LITETime weighted by its own train accuracy, 95 UCR problems, train files in ResultsWorkingArea/HC3.

Usage: python hc21_lite_own_weight.py <first resample> <last + 1> <output csv>. Checked against the published HC2.1.
"""
import os,sys,glob,numpy as np,pandas as pd
lo,hi,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
O="C:/ResultsWorkingArea/HC3/LiteTime/Predictions/"; D="D:/Results/"
R=[D+"Universe/UCR/",D+"Universe/UCR-Hali-r10-29/"]+[p.replace("\\","/")+"/" for p in glob.glob(D+"STC/UCR142-completion*")+glob.glob(D+"STC/UCR142-completion/*")]
C={"Arsenal":"ConvolutionBased/Arsenal","DrCIF":"IntervalBased/DrCIF-500","TDE":"DictionaryBased/TDE"}
ST=D+"STRIDER-final/UCR/ShapeletBased/STRIDER/Predictions/"; NEW=D+"Universe/UCR/DeepLearning/LITETime/Predictions/"; MR=D+"Universe/UCR/ConvolutionBased/MRHydra/Predictions/"
def rd(p):
    with open(p) as f: f.readline(); f.readline(); h=f.readline().split(","); k=int(h[5]); a=[l.split(",") for l in f]
    a=[s for s in a if len(s)>=3+k]; return np.array([int(float(s[0])) for s in a]),np.array([[float(v) for v in s[3:3+k]] for s in a]),float(h[0])
def acc(p):
    with open(p) as f: f.readline(); f.readline(); return float(f.readline().split(",")[0])
def labs(p):
    with open(p) as f: f.readline(); f.readline(); k=int(f.readline().split(",")[5]); return np.array([int(float(l.split(",",1)[0])) for l in f if l.strip()]),k
def sc(y,p,r):
    p=p/p.sum(1,keepdims=True); rng=np.random.RandomState(r); m=p.max(1,keepdims=True)
    h=np.array([rng.choice(np.flatnonzero(a)) for a in (p==m)]); return (h==y).mean(),np.mean([(h[y==c]==c).mean() for c in np.unique(y)]),-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean()
def find(c,d,r):
    for q in R:
        b=q+C[c]+"/Predictions/"+d
        if os.path.exists(f"{b}/testResample{r}.csv") and os.path.exists(f"{b}/trainResample{r}.csv"): return b
ref=pd.read_csv("C:/Code/ShapeletBasedTSML/results/ucr/HC2.1.csv").set_index(["dataset","resample"]); rows=[];miss=[]
for d in sorted(os.listdir(O)):
    for r in range(lo,hi):
        b={c:find(c,d,r) for c in C}; b["STRIDER"]=ST+d
        if None in b.values() or not all(os.path.exists(f"{O}{d}/{s}Resample{r}.csv") for s in ("train","test")): miss.append((d,r)); continue
        P={};w={}
        for c,p in b.items(): y,P[c],_=rd(f"{p}/testResample{r}.csv"); w[c]=acc(f"{p}/trainResample{r}.csv")**4
        yt,k=labs(f"{O}{d}/trainResample{r}.csv"); pr=np.bincount(yt,minlength=k)/len(yt); yl,pl,_=rd(f"{O}{d}/testResample{r}.csv"); a=acc(f"{O}{d}/trainResample{r}.csv")
        assert (yl==y).all(),(d,r)
        P["LITE"]=pl; m=np.mean(list(w.values())); g=lambda W:sum(W[n]*P[n] for n in W)/np.maximum(pr,1e-12)**.5
        V={"HC2.1":w,"+LITE own weight":{**w,"LITE":a**4},"+LITE mean weight":{**w,"LITE":m},"LITE for Arsenal":{**{n:v for n,v in w.items() if n!="Arsenal"},"LITE":a**4}}
        for n,W in V.items(): rows.append((d,r,n)+sc(y,g(W),r))
        rows.append((d,r,"LITE alone")+sc(y,pl,r)); u=np.bincount(y,minlength=k); rows.append((d,r,"Majority",u.max()/len(y),1/(u>0).sum(),np.nan)); rows.append((d,r,"weight ratio",a**4/m,np.nan,np.nan))
        if r==0: P["LITE"]=rd(f"{NEW}{d}/testResample0.csv")[1]; rows.append((d,r,"+LITE own weight, new test")+sc(y,g(V["+LITE own weight"]),r))
        if os.path.exists(f"{MR}{d}/trainResample{r}.csv") and os.path.exists(f"{MR}{d}/testResample{r}.csv"):
            ym,P["MRHydra"],_=rd(f"{MR}{d}/testResample{r}.csv"); am=acc(f"{MR}{d}/trainResample{r}.csv"); rows.append((d,r,"MR-Hydra alone")+sc(y,P["MRHydra"],r))
            if am>=0 and (ym==y).all(): rows.append((d,r,"+MR-Hydra own weight")+sc(y,g({**w,"MRHydra":am**4}),r))
o=pd.DataFrame(rows,columns="dataset resample method acc bal ll".split()); o.to_csv(out,index=False)
j=o[o.method=="HC2.1"].set_index(["dataset","resample"]).join(ref); bad=(j.acc-j.accuracy).abs()>1e-9
print(lo,hi,"pairs",len(j),"missing",len(miss),"differ from published",int(bad.sum()),"max ll diff",(j.ll-j.log_loss).abs().max(),miss[:4])
