from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).parent/'results'; m=pd.read_csv(O/'main_model_summary.csv'); b=pd.read_csv(O/'main_budget_summary.csv'); a=pd.read_csv(O/'main_allocation_summary.csv'); p=pd.read_csv(O/'main_predictions.csv')
# Tie-order sensitivity: use independent random permutation inside tied score blocks.
rng=np.random.default_rng(2026); rec=[]
for model,g in p.groupby('model'):
    folds=[(r.score.to_numpy(),r.y.to_numpy(),int(np.floor(.1*len(r)+.5))) for _,r in g.groupby('fold')]
    n=[]
    for i in range(500):
        n.append(sum(int(y[np.lexsort((rng.random(len(s)),-s))[:k]].sum()) for s,y,k in folds))
    rec.append(dict(model=model,mean_tp=np.mean(n),sd_tp=np.std(n,ddof=1),p025=np.quantile(n,.025),p975=np.quantile(n,.975)))
pd.DataFrame(rec).to_csv(O/'tie_sensitivity_10pct.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4.5)); mm=m[m.model.isin(['Grade','Programme','LR','DT','RF','XGB'])].sort_values('auc'); ax.barh(mm.model,mm.auc,xerr=mm.auc_sd); ax.set(xlim=(0,1),xlabel='ROC-AUC (mean; error bars: fold SD)'); fig.tight_layout(); fig.savefig(O/'model_auc.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.5));
for model in ['Grade','Programme','LR','DT','RF','XGB']:
    q=b[b.model==model]; ax.plot(q.budget*100,q.recall*100,marker='o',label=model)
ax.plot(b[b.model=='LR'].budget*100,b[b.model=='LR'].random_expected/1421*100,linestyle='--',label='Random (expected)'); ax.set(xlabel='Support capacity (%)',ylabel='Dropout coverage (%)'); ax.legend(ncol=2); fig.tight_layout(); fig.savefig(O/'budget_coverage.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.5));
for model in ['LR','RF','XGB']:
    q=a[a.model==model]; ax.plot(q['min']*100,q.recall*100,marker='o',label=model)
    for _,r in q.iterrows(): ax.annotate(f'{r.alpha:g}',(r['min']*100,r.recall*100),fontsize=8)
ax.set(xlabel='Minimum programme coverage (%)',ylabel='Overall coverage (%)'); ax.legend(title='Model; labels = quota share'); fig.tight_layout(); fig.savefig(O/'allocation_tradeoff.png',dpi=180); plt.close(fig)
