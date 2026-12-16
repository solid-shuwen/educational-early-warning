import sys,json,zipfile,io,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
P=Path(sys.argv[2]);O=Path(__file__).parent/'results';O.mkdir(exist_ok=True)
raw=zipfile.ZipFile(sys.argv[1]).read('data.csv');D=pd.read_csv(io.BytesIO(raw),sep=';');D.columns=D.columns.str.strip();D['y']=(D.Target=='Dropout').astype(int);assert hashlib.sha256(raw).hexdigest()==json.loads((P/'audit.json').read_text())['sha256']
main=pd.read_csv(P/'main_predictions.csv');assert all(main.groupby('model').id.nunique()==len(D));assert np.array_equal(main.y.to_numpy(),D.y.to_numpy()[main.id.to_numpy()]);assert (main.groupby('id').fold.nunique()==1).all()
prog=np.sort(D.Course.unique());eligible=np.bincount(np.searchsorted(prog,D.Course),weights=D.y)>=10;models=['LR','XGB','Grade','Programme','RF'];alphas=[0,.25,.5,.75,1]
def half(x):return int(np.floor(x+.5))
def pick(s,g,k,h,ids):
 rank=np.lexsort((ids,-s));t=half(k*h);cnt=np.bincount(g,minlength=len(prog));ideal=cnt/len(g)*t;q=ideal.astype(int);q[np.lexsort((np.arange(len(q)),-(ideal-q)))[:t-q.sum()]]+=1
 sel=np.zeros(len(g),bool)
 for j in np.flatnonzero(q):sel[rank[g[rank]==j][:q[j]]]=True
 sel[rank[~sel[rank]][:k-sel.sum()]]=True;assert sel.sum()==k;return sel
def parts(df):
 out=[]
 for _,v in df.groupby('fold'):
  a=v.pivot(index='id',columns='model',values='score').sort_index();ids=a.index.to_numpy();d=D.iloc[ids];out.append((ids,d.y.to_numpy(),np.searchsorted(prog,d.Course),a[models].to_numpy()))
 return out
fs=parts(main)
def calc(f,m,b,h):
 k=tp=0;pos=np.zeros(len(prog));hit=pos.copy()
 for ids,y,g,s in f:
  n=half(b*len(y));sel=pick(s[:,m],g,n,h,ids);k+=n;tp+=y[sel].sum();pos+=np.bincount(g,weights=y,minlength=len(prog));hit+=np.bincount(g,weights=y*sel,minlength=len(prog))
 r=hit[eligible]/pos[eligible];return np.array([tp/pos.sum(),np.nanmin(r),np.nanmax(r)-np.nanmin(r),tp,k])
prior=pd.read_csv(P/'main_allocation_summary.csv');grid=[]
for scenario in ['main','repeat','resolved']:
 f=parts(pd.read_csv(P/f'{scenario}_predictions.csv'))
 for m in [0,1]:
  for b in [.05,.1,.2,.3]:
   for h in alphas:
    r=calc(f,m,b,h);grid.append([scenario,models[m],b,h,*r])
    if scenario=='main' and b==.1:
     p=prior[(prior.model==models[m])&(prior.alpha==h)].iloc[0];assert r[3]==p.tp and abs(r[1]-p['min'])<1e-10
G=pd.DataFrame(grid,columns=['scenario','model','budget','alpha','recall','min_programme_recall','programme_gap','tp','k']);G['pareto']=False
for _,g in G.groupby(['scenario','model','budget']):
 for i,r in g.iterrows():G.loc[i,'pareto']=not (((g.recall>=r.recall)&(g.min_programme_recall>=r.min_programme_recall))&((g.recall>r.recall)|(g.min_programme_recall>r.min_programme_recall))).any()
G.to_csv(O/'pareto_grid.csv',index=False)
spec=[('XGB_vs_grade_recall10',1,0,2,0,0),('XGB_vs_programme_recall10',1,0,3,0,0),('LR_h50_vs_global_recall',0,.5,0,0,0),('LR_h50_vs_global_minimum',0,.5,0,0,1),('XGB_h75_vs_global_recall',1,.75,1,0,0),('XGB_h75_vs_global_minimum',1,.75,1,0,1)]
def md(f):return [np.mean([roc_auc_score(y,s[:,1])-roc_auc_score(y,s[:,m]) for _,y,g,s in f]) for m in [0,4]]
base=[calc(fs,m,.1,h)[j]-calc(fs,n,.1,q)[j] for _,m,h,n,q,j in spec]+md(fs);rng=np.random.default_rng(20261216);reps=[]
for it in range(1000):
 f=[]
 for ids,y,g,s in fs:
  ii=rng.integers(0,len(y),len(y));f.append((np.arange(len(ii)),y[ii],g[ii],s[ii]))
 cache={(m,h):calc(f,m,.1,h) for m,h in {(m,h) for _,m,h,n,q,j in spec}|{(n,q) for _,m,h,n,q,j in spec}}
 reps.append([cache[m,h][j]-cache[n,q][j] for _,m,h,n,q,j in spec]+md(f))
R=np.array(reps);labels=[s[0] for s in spec]+['XGB_vs_LR_auc','XGB_vs_RF_auc'];pd.DataFrame({'contrast':labels,'estimate':base,'lower':np.quantile(R,.025,axis=0),'upper':np.quantile(R,.975,axis=0),'replicates':len(R)}).to_csv(O/'paired_bootstrap.csv',index=False);pd.DataFrame(R,columns=labels).to_csv(O/'bootstrap_draws.csv',index=False)
cal=[];bins=[]
for m in ['LR','XGB','RF','DT','Programme','Constant']:
 a=main[main.model==m];y=a.y.to_numpy();p=a.score.to_numpy();bi=np.minimum((p*10).astype(int),9);ece=0
 for j in np.unique(bi):
  ix=bi==j;n=ix.sum();pred=p[ix].mean();obs=y[ix].mean();ece+=n/len(y)*abs(pred-obs);bins.append([m,j,n,pred,obs])
 cal.append([m,brier_score_loss(y,p),log_loss(y,p),ece,p.mean(),y.mean()])
pd.DataFrame(cal,columns=['model','brier','logloss','ece10','mean_prediction','observed_rate']).to_csv(O/'calibration_summary.csv',index=False);pd.DataFrame(bins,columns=['model','bin','n','mean_prediction','observed_rate']).to_csv(O/'calibration_bins.csv',index=False)
print(pd.read_csv(O/'paired_bootstrap.csv').to_string(index=False));print(pd.read_csv(O/'calibration_summary.csv').to_string(index=False));print(G[(G.budget==.1)&(G.alpha.isin([0,.5,.75]))].to_string(index=False))
