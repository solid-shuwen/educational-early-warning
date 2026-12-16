import sys,zipfile,io,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from xgboost import XGBClassifier,DMatrix
P=Path(sys.argv[2]);O=Path(__file__).parent/'results';D=pd.read_csv(io.BytesIO(zipfile.ZipFile(sys.argv[1]).read('data.csv')),sep=';');D.columns=D.columns.str.strip();D['id']=np.arange(len(D));D['y']=(D.Target=='Dropout').astype(int)
C=[D.columns[i] for i in [0,1,3,4,5,7,8,9,10,11,13,14,17,20]];N=[D.columns[i] for i in [2,6,12,19]];F=C+N
main=pd.read_csv(P/'main_predictions.csv');params=pd.read_csv(P/'main_params.csv');blocks={'application':['Application mode','Application order','Previous qualification','Previous qualification (grade)'],'personal':['Marital status','Daytime/evening attendance'],'family':["Mother's qualification","Father's qualification","Mother's occupation","Father's occupation"]};variants={'full':F,'no_age':[f for f in F if f!='Age at enrollment']}
for name,block in blocks.items():variants['no_age_no_'+name]=[f for f in variants['no_age'] if f not in block]
variants['no_age_no_application_mode']=[f for f in variants['no_age'] if f!='Application mode']
variants['no_age_no_all_three']=[f for f in variants['no_age'] if f not in sum(blocks.values(),[])]
def pre(f):return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),[x for x in C if x in f]),('num',StandardScaler(),[x for x in N if x in f])])
contrib=[];ab=[];agepred=[];checks=[]
for i,v in main[main.model=='XGB'].groupby('fold'):
 v=v.sort_values('id');ids=v.id.to_numpy();te=D.iloc[ids];tr=D[~D.id.isin(ids)];y=te.y.to_numpy();age=te['Age at enrollment'].to_numpy()>=23
 for name,f in variants.items():
  model=make_pipeline(pre(f),LogisticRegression(solver='liblinear',C=1,max_iter=1000,random_state=42+i));model.fit(tr[f],tr.y);p=model.predict_proba(te[f])[:,1];sel=np.zeros(len(y),bool);sel[np.lexsort((ids,-p))[:int(np.floor(.1*len(y)+.5))]]=True;ab.append([i,name,roc_auc_score(y,p),average_precision_score(y,p),int((y*sel).sum()),int(y[~age].sum()),int(y[age].sum()),int((y*sel)[~age].sum()),int((y*sel)[age].sum())])
 for name,f in {'all_non_age':variants['no_age'],'application_mode_only':['Application mode'],**blocks}.items():
  model=make_pipeline(pre(f),LogisticRegression(solver='liblinear',C=1,max_iter=1000,random_state=42+i));model.fit(tr[f],tr['Age at enrollment']>=23);p=model.predict_proba(te[f])[:,1];agepred.append([i,name,roc_auc_score(age,p)])
 depth=json.loads(params[(params.fold==i)&(params.model=='XGB')].params.iloc[0])['xgbclassifier__max_depth'];enc=pre(F);X=enc.fit_transform(tr[F]);Z=enc.transform(te[F]);m=XGBClassifier(n_estimators=60,learning_rate=.08,subsample=.85,colsample_bytree=.85,n_jobs=1,random_state=42+i,eval_metric='logloss',max_depth=depth);m.fit(X,tr.y);p=m.predict_proba(Z)[:,1];checks.append(float(np.max(abs(p-v.score.to_numpy()))));sv=m.get_booster().predict(DMatrix(Z),pred_contribs=True)[:,:-1];start=0
 for f,cat in zip(C,enc.named_transformers_['cat'].categories_):
  contrib.extend((int(id),i,f,float(val)) for id,val in zip(ids,sv[:,start:start+len(cat)].sum(axis=1)));start+=len(cat)
 for j,f in enumerate(N):contrib.extend((int(id),i,f,float(val)) for id,val in zip(ids,sv[:,start+j]))
 print('fold',i,'max diff',checks[-1],flush=True)
A=pd.DataFrame(ab,columns=['fold','variant','auc','ap','tp','young_pos','older_pos','young_tp','older_tp']);A.to_csv(O/'ablation_folds.csv',index=False);a=A.groupby('variant').agg(auc=('auc','mean'),ap=('ap','mean'),tp=('tp','sum'),young_pos=('young_pos','sum'),older_pos=('older_pos','sum'),young_tp=('young_tp','sum'),older_tp=('older_tp','sum')).reset_index();a['young_recall']=a.young_tp/a.young_pos;a['older_recall']=a.older_tp/a.older_pos;a['age_gap']=abs(a.older_recall-a.young_recall);a.to_csv(O/'ablation_summary.csv',index=False)
pd.DataFrame(agepred,columns=['fold','block','auc']).to_csv(O/'age_proxy_folds.csv',index=False)
S=pd.DataFrame(contrib,columns=['id','fold','feature','shap_log_odds']);S['abs']=S.shap_log_odds.abs();S.groupby('feature').agg(mean_abs_shap=('abs','mean'),mean_signed_shap=('shap_log_odds','mean')).sort_values('mean_abs_shap',ascending=False).reset_index().to_csv(O/'shap_importance.csv',index=False);S.to_csv(O/'shap_values.csv',index=False);(O/'shap_reproduction.json').write_text(json.dumps({'max_prediction_difference_by_fold':checks},indent=2));assert max(checks)<1e-6
print(a.to_string(index=False));print(pd.DataFrame(agepred,columns=['fold','block','auc']).groupby('block').auc.mean());print(pd.read_csv(O/'shap_importance.csv').to_string(index=False))
