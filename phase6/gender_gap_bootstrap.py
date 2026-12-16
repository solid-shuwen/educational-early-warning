import pandas as pd,numpy as np
from pathlib import Path
import sys; p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data');a=pd.read_csv(p/'phase2/results/main_predictions.csv');b=pd.read_csv(p/'phase4/results/predictions.csv');b=b[b.scenario.eq('main')].copy();b['tie']=np.random.default_rng(1701).random(32593)[b.row_id]
a=a[a.model.isin(['LR','LR_no_gender'])];x=a[a.model.eq('LR')].copy(); x=x.merge(a[a.model.eq('LR_no_gender')][['id','score']].rename(columns={'score':'LR_no_gender'}),on='id',validate='one_to_one').rename(columns={'score':'LR','id':'id_student','Gender':'gender'});x['tie']=x.id_student
for name,d in [('Portugal',x),('OULAD',b)]:
 folds=[]
 for _,g in d.groupby('fold'):
  y=g.y.to_numpy(); gender=pd.Categorical(g.gender).codes;_,cl=np.unique(g.id_student,return_inverse=True);ranks=[np.lexsort((g.tie,-g[m])) for m in ['LR','LR_no_gender']];folds.append((y,gender,cl,cl.max()+1,ranks))
 def gap(rep,rng):
  p=np.zeros(2); t=np.zeros((2,2))
  for y,g,cl,n,ranks in folds:
   w=np.ones(len(y),int) if not rep else np.bincount(rng.integers(n,size=n),minlength=n)[cl];k=int(np.floor(.1*w.sum()+.5));p+=np.bincount(g,weights=w*y,minlength=2)
   for j,r in enumerate(ranks):
    wr=w[r];s=np.minimum(wr,np.maximum(0,k-(np.cumsum(wr)-wr)));t[j]+=np.bincount(g[r],weights=s*y[r],minlength=2)
  r=t/p;return abs(r[1,1]-r[1,0])-abs(r[0,1]-r[0,0])
 rng=np.random.default_rng(1606);point=gap(False,rng);vals=np.array([gap(True,rng) for _ in range(1000)]); print(name,point,np.quantile(vals,[.025,.975]))
