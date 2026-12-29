# HC2.1 v HC2 from orc's components, resamples part::3; usage mv30.py part out.csv
import sys,os,numpy as np,pandas as pd
part=int(sys.argv[1]); C="D:/Results/HC2-Components-Multiverse-Iridis6-20261229/HC2-Components-Multiverse/"
B={"Arsenal":C+"ConvolutionBased/Arsenal","DrCIF":C+"IntervalBased/DrCIF-500","TDE":C+"DictionaryBased/TDE","STC":C+"ShapeletBased/STC","STRIDER":"D:/Results/STRIDER-final/Multiverse-Iridis6-20261228/STRIDER-final-Multiverse/ShapeletBased/STRIDER"}
P=pd.read_csv("C:/Code/ShapeletBasedTSML/results/multiverse/problems.csv"); good=set(P[P.group=="resampled43"].dataset)
def rd(p,probs=True):
    with open(p) as f:
        f.readline(); f.readline(); h=f.readline().split(","); k=int(h[5]); a=[l.split(",") for l in f]
    a=[s for s in a if len(s)>=3+k] if probs else [s for s in a if len(s)>1]
    y=np.array([int(float(s[0])) for s in a]); return (y,np.array([[float(v) for v in s[3:3+k]] for s in a]) if probs else k,float(h[0]))
def sc(y,p,r):
    p=p/p.sum(1,keepdims=True); rng=np.random.RandomState(r); m=p.max(1,keepdims=True)
    h=np.array([rng.choice(np.flatnonzero(a)) for a in (p==m)]); return (h==y).mean(),np.mean([(h[y==c]==c).mean() for c in np.unique(y)]),-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean()
rows=[];miss={}
for d in sorted(good):
    for r in range(part,30,3):
        f={b:[f"{p}/Predictions/{d}/{s}Resample{r}.csv" for s in ("train","test")] for b,p in B.items()}
        if not all(os.path.exists(x) for v in f.values() for x in v): miss[d]=miss.get(d,0)+1; continue
        Q={};w={}
        for b,(tr,te) in f.items():
            yt,q,_=rd(te); Q[b]=q
            if b=="STRIDER": ytr,k,a=rd(tr,False); y1=yt
            else: a=float(open(tr).read(200000).split("\n",3)[2].split(",")[0]); 
            w[b]=a**4
            if b=="Arsenal": y=yt
            assert len(yt)==len(y) and (yt==y).all(),(d,r,b)
        pr=np.bincount(ytr,minlength=k)/len(ytr); pw=np.maximum(pr,1e-12)**.5
        for n,s in (("HC2","STC"),("HC2.1","STRIDER")): rows.append((d,r,n)+sc(y,sum(w[b]*Q[b] for b in ("Arsenal","DrCIF","TDE",s))/pw,r))
        for n in ("STC","STRIDER"): rows.append((d,r,n)+sc(y,Q[n],r))
        rows.append((d,r,"Majority",np.bincount(y).max()/len(y),1/len(np.unique(y)),np.nan))
pd.DataFrame(rows,columns="dataset resample method acc bal ll".split()).to_csv(sys.argv[2],index=False); print(part,len(rows)//5,"missing",miss)
