from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).parent/'results';G=pd.read_csv(O/'pareto_grid.csv');B=pd.read_csv(O/'calibration_bins.csv');S=pd.read_csv(O/'shap_importance.csv');A=pd.read_csv(O/'ablation_summary.csv')
fig,ax=plt.subplots(figsize=(7,5))
for m,v in G[(G.scenario=='main')&(G.budget==.1)].groupby('model'):
 ax.plot(v.min_programme_recall*100,v.recall*100,'o-',label=m)
 for _,r in v.iterrows():ax.annotate(f'{r.alpha:g}',(r.min_programme_recall*100,r.recall*100),xytext=(4,5),textcoords='offset points',fontsize=8)
ax.set(xlabel='Minimum programme recall (%)',ylabel='Overall recall (%)',title='Programme quotas at 10% capacity');ax.legend();fig.tight_layout();fig.savefig(O/'pareto.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(6,5));ax.plot([0,1],[0,1],'--',label='Ideal')
for m in ['LR','XGB','RF','DT']:
 v=B[B.model==m];ax.plot(v.mean_prediction,v.observed_rate,'o-',label=m)
ax.set(xlabel='Mean predicted probability',ylabel='Observed dropout rate',title='Out-of-fold calibration');ax.legend();fig.tight_layout();fig.savefig(O/'calibration.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5));s=S.head(10).iloc[::-1];ax.barh(s.feature,s.mean_abs_shap);ax.set(xlabel='Mean absolute grouped SHAP (log-odds)',title='XGBoost out-of-fold feature contributions');fig.tight_layout();fig.savefig(O/'shap.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5));a=A.sort_values('age_gap');ax.barh(a.variant,a.age_gap*100);ax.set(xlabel='Absolute age-group recall gap (percentage points)',title='Age proxy feature ablation at 10% capacity');fig.tight_layout();fig.savefig(O/'age_ablation.png',dpi=200);plt.close(fig)
