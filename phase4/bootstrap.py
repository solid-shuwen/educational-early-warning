"""Conditional student-cluster bootstrap of fixed out-of-fold predictions."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--results',default='results');p.add_argument('--reps',type=int,default=500);a=p.parse_args();out=Path(a.results)
d=pd.read_csv(out/'predictions.csv');d=d[d.scenario=='main'].copy();d['tie']=np.random.default_rng(1701).random(32593)[d.row_id];mods=sorted(d.code_module.unique());folds=[]
for _,f in d.groupby('fold'):
 f=f.reset_index(drop=True); y=f.y.to_numpy();g=pd.Categorical(f.code_module,categories=mods).codes;_,cluster=np.unique(f.id_student,return_inverse=True);n=cluster.max()+1
 ranks={m:np.lexsort((f.tie,-f[m])) for m in ['LR','XGB','module_education_risk','module_risk']};folds.append((y,g,cluster,n,ranks))
def choose(weights,rank,k):
 w=weights[rank]; prev=np.cumsum(w)-w;selected=np.minimum(w,np.maximum(0,k-prev));s=np.zeros(len(weights),dtype=int);s[rank]=selected;return s
def alloc(w,g,r,k,h):
 n=int(np.floor(h*k+.5));size=np.bincount(g,weights=w,minlength=len(mods));q=n*size/size.sum();cnt=np.floor(q).astype(int);cnt[np.argsort(-(q-cnt),kind='stable')[:n-cnt.sum()]]+=1;s=np.zeros(len(w),dtype=int)
 for j,kj in enumerate(cnt):
  if kj:s+=choose(w*(g==j),r,kj)
 return s+choose(w-s,r,k-s.sum())
policies=[('LR',0),('LR',.5),('XGB',0),('XGB',.75),('module_education_risk',0),('module_risk',0)]
rng=np.random.default_rng(2026);rows=[]
for b in range(-1,a.reps):
 pos=np.zeros(len(mods));tot={p:np.zeros(len(mods)) for p in policies}
 for y,g,cluster,n,ranks in folds:
  w=np.ones(len(y),dtype=int) if b==-1 else np.bincount(rng.integers(n,size=n),minlength=n)[cluster];k=int(np.floor(.1*w.sum()+.5));pos+=np.bincount(g,weights=w*y,minlength=len(mods))
  for m,h in policies:
   s=alloc(w,g,ranks[m],k,h);tot[m,h]+=np.bincount(g,weights=s*y,minlength=len(mods))
 def stats(p):
  t=tot[p];return np.array([t.sum()/pos.sum(),np.min(t[pos>=10]/pos[pos>=10])])
 for name,p1,p0 in [('XGB_vs_module_education',('XGB',0),('module_education_risk',0)),('XGB_vs_module',('XGB',0),('module_risk',0)),('LR_hybrid_050',('LR',.5),('LR',0)),('XGB_hybrid_075',('XGB',.75),('XGB',0))]:
  v=stats(p1)-stats(p0);rows.append([b,name,*v])
r=pd.DataFrame(rows,columns=['rep','comparison','overall_recall_diff','min_module_recall_diff']);r.to_csv(out/'bootstrap_draws.csv',index=False);summary=[]
for name,g in r.groupby('comparison'):
 for m in ['overall_recall_diff','min_module_recall_diff']:
  v=g.loc[g.rep>=0,m];summary.append([name,m,g.loc[g.rep==-1,m].iloc[0],v.quantile(.025),v.quantile(.975)])
pd.DataFrame(summary,columns=['comparison','metric','estimate','lower','upper']).to_csv(out/'bootstrap_summary.csv',index=False)
