import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from xgboost import XGBClassifier
P=argparse.ArgumentParser();P.add_argument('zip');P.add_argument('--out',default='results');a=P.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.zip) as z:
 info=pd.read_csv(z.open('studentInfo.csv'),na_values='?'); reg=pd.read_csv(z.open('studentRegistration.csv'),na_values='?')
keys=['code_module','code_presentation','id_student']; data=info.merge(reg,on=keys,validate='one_to_one');data['y']=data.final_result.eq('Withdrawn').astype(int);data['row_id']=np.arange(len(data));data['season']=data.code_presentation.str[-1];data['year']=data.code_presentation.str[:4].astype(int)
eligible=data.date_registration.le(0)&~data.date_unregistration.le(0)
main=data.loc[eligible].copy(); unknown=main.y.eq(1)&main.date_unregistration.isna()
audit={'sha256':hashlib.sha256(Path(a.zip).read_bytes()).hexdigest(),'records':len(data),'unique_students':int(data.id_student.nunique()),'outcomes':data.final_result.value_counts().to_dict(),'imd_missing':int(data.imd_band.isna().sum()),'registration_missing':int(data.date_registration.isna().sum()),'registration_after_day0':int(data.date_registration.gt(0).sum()),'unregistered_by_day0':int(data.date_unregistration.le(0).sum()),'main_records':len(main),'main_students':int(main.id_student.nunique()),'main_outcomes':main.final_result.value_counts().to_dict(),'main_withdrawal_missing_date':int(unknown.sum())}; (out/'audit.json').write_text(json.dumps(audit,indent=2))
cat=['code_module','season','gender','region','highest_education','imd_band','age_band','disability'];num=['num_of_prev_attempts','studied_credits','date_registration']
def model(name,c,n):
 pre=ColumnTransformer([('cat',make_pipeline(SimpleImputer(strategy='constant',fill_value='Unknown'),OneHotEncoder(handle_unknown='ignore')),c),('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),n)])
 est={'LR':lambda:LogisticRegression(C=1,max_iter=500),'DT':lambda:DecisionTreeClassifier(max_depth=5,min_samples_leaf=50,random_state=42),'RF':lambda:RandomForestClassifier(n_estimators=100,max_depth=9,min_samples_leaf=20,n_jobs=2,random_state=42),'XGB':lambda:XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.05,subsample=.9,colsample_bytree=.9,n_jobs=2,random_state=42,eval_metric='logloss')}[name]()
 return make_pipeline(pre,est)
def hist(tr,te,cols):
 prior=tr.y.mean(); tab=tr.groupby(cols,dropna=False).y.agg(['sum','count']); p=(tab['sum']+10*prior)/(tab['count']+10);return te[cols].merge(p.rename('p').reset_index(),on=cols,how='left').p.fillna(prior).to_numpy()
def eval_split(d,scenario,seed=42,temporal=False,full=True):
 if temporal:
  te=d[d.year==2014];tr=d[(d.year==2013)&~d.id_student.isin(te.id_student)];splits=[(tr,te)]
 else:
  splits=[(d.iloc[t],d.iloc[v]) for t,v in StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(d,d.y,d.id_student)]
 res=[]
 for fold,(tr,te) in enumerate(splits):
  assert not set(tr.id_student)&set(te.id_student)
  p=te[['row_id','id_student','code_module','code_presentation','age_band','gender','disability','y']].copy();p['scenario']=scenario;p['fold']=fold;p['train_n']=len(tr);p['constant']=tr.y.mean();p['module_risk']=hist(tr,te,['code_module']);p['module_education_risk']=hist(tr,te,['code_module','highest_education']);p['attempts']=te.num_of_prev_attempts.to_numpy()
  for name in (['LR','DT','RF','XGB'] if full else ['LR','XGB']):
   p[name]=model(name,cat,num).fit(tr,tr.y).predict_proba(te)[:,1]
  if full:
   for label,remove in [('LR_no_age',['age_band']),('LR_no_gender',['gender']),('LR_no_both',['age_band','gender'])]:p[label]=model('LR',[c for c in cat if c not in remove],num).fit(tr,tr.y).predict_proba(te)[:,1]
   p['age_proxy']=model('LR',[c for c in cat if c!='age_band'],num).fit(tr,tr.age_band.ne('0-35').astype(int)).predict_proba(te)[:,1]
  res.append(p);print(scenario,fold,len(tr),len(te),flush=True)
 return pd.concat(res,ignore_index=True)
allpred=pd.concat([eval_split(main,'main'),eval_split(main,'seed2026',2026,full=False),eval_split(main.loc[~unknown],'known_withdrawal_dates',full=False),eval_split(main,'temporal2014',temporal=True,full=False)],ignore_index=True);allpred.to_csv(out/'predictions.csv',index=False)
rng=np.random.default_rng(1701);keys=rng.random(len(data));allpred['tie']=keys[allpred.row_id]
def rank(d,m):return d.sort_values([m,'tie'],ascending=[False,True])
def allocate(d,m,k,alpha):
 n=int(np.floor(alpha*k+.5));g=d.groupby('code_module').size();q=n*g/len(d);counts=np.floor(q).astype(int);left=n-counts.sum();counts.loc[(q-counts).sort_values(ascending=False,kind='stable').index[:left]]+=1
 sel=pd.concat([rank(d[d.code_module==c],m).head(v) for c,v in counts.items()]);return pd.concat([sel,rank(d.loc[~d.index.isin(sel.index)],m).head(k-len(sel))])
metrics=[];budgets=[];alloc=[];groups=[];proxy=[]
for scenario,d in allpred.groupby('scenario'):
 for fold,f in d.groupby('fold'):
  if f.age_proxy.notna().all():proxy.append([scenario,fold,roc_auc_score(f.age_band.ne('0-35'),f.age_proxy)])
  for m in ['constant','module_risk','module_education_risk','attempts','LR','DT','RF','XGB','LR_no_age','LR_no_gender','LR_no_both']:
   if f[m].isna().any():continue
   metrics.append([scenario,fold,m,len(f),int(f.y.sum()),roc_auc_score(f.y,f[m]),average_precision_score(f.y,f[m]),brier_score_loss(f.y,f[m]) if m!='attempts' else np.nan])
   for b in [.05,.1,.2,.3]:
    k=int(np.floor(b*len(f)+.5));s=rank(f,m).head(k);budgets.append([scenario,fold,m,b,k,int(s.y.sum()),int(f.y.sum()),k*f.y.mean()])
    if m not in ['LR','XGB','LR_no_age','LR_no_gender','LR_no_both']:continue
    for alpha in ([0,.25,.5,.75,1] if m in ['LR','XGB'] else [0]):
     s=allocate(f,m,k,alpha);alloc.append([scenario,fold,m,b,alpha,k,int(s.y.sum()),int(f.y.sum())]);
     for g in ['code_module','age_band','gender','disability']:
      for v,ff in f.groupby(g):
       ss=s[s[g]==v];groups.append([scenario,fold,m,b,alpha,g,v,len(ff),int(ff.y.sum()),len(ss),int(ss.y.sum())])
M=pd.DataFrame(metrics,columns=['scenario','fold','model','n','positives','auc','ap','brier']);M.to_csv(out/'fold_metrics.csv',index=False);M.groupby(['scenario','model'])[['auc','ap','brier']].mean().to_csv(out/'model_summary.csv')
B=pd.DataFrame(budgets,columns=['scenario','fold','model','budget','k','tp','positives','random_expected_tp']);B.to_csv(out/'fold_budgets.csv',index=False);bs=B.groupby(['scenario','model','budget'])[['k','tp','positives','random_expected_tp']].sum().reset_index();bs['recall']=bs.tp/bs.positives;bs['precision']=bs.tp/bs.k;bs.to_csv(out/'budget_summary.csv',index=False)
A=pd.DataFrame(alloc,columns=['scenario','fold','model','budget','alpha','k','tp','positives']);G=pd.DataFrame(groups,columns=['scenario','fold','model','budget','alpha','group_type','group','n','positives','selected','tp']);G.to_csv(out/'fold_groups.csv',index=False);gs=G.groupby(['scenario','model','budget','alpha','group_type','group'])[['n','positives','selected','tp']].sum().reset_index();gs['recall']=gs.tp/gs.positives;gs.to_csv(out/'group_summary.csv',index=False);aa=A.groupby(['scenario','model','budget','alpha'])[['k','tp','positives']].sum().reset_index();aa['recall']=aa.tp/aa.positives;aa['precision']=aa.tp/aa.k;minimum=gs[(gs.group_type=='code_module')&(gs.positives>=10)].groupby(['scenario','model','budget','alpha']).recall.min().rename('minimum_module_recall');aa=aa.merge(minimum.reset_index(),on=['scenario','model','budget','alpha']);aa.to_csv(out/'allocation_summary.csv',index=False);pd.DataFrame(proxy,columns=['scenario','fold','auc']).to_csv(out/'age_proxy.csv',index=False)
print('DONE',flush=True)
