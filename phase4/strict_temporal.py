"""Train on 2013 presentations, evaluate October 2014 presentations only."""
from pathlib import Path
# use the exact shared preprocessing/model definitions, without running main experiments
src=Path(__file__).with_name('replicate.py').read_text();exec(src.split('allpred=pd.concat',1)[0])
# All 2013 presentations nominally end before October 2014 based on courses.csv durations;
# actual availability of finalized labels is not recorded.
te=main[main.code_presentation.eq('2014J')].copy();tr=main[(main.year==2013)&~main.id_student.isin(te.id_student)].copy();assert not set(tr.id_student)&set(te.id_student)
f=te[['row_id','id_student','code_module','code_presentation','age_band','gender','disability','y']].copy();f['module_risk']=hist(tr,te,['code_module']);f['module_education_risk']=hist(tr,te,['code_module','highest_education']);f['constant']=tr.y.mean();f['attempts']=te.num_of_prev_attempts.to_numpy()
for m in ['LR','XGB']:f[m]=model(m,cat,num).fit(tr,tr.y).predict_proba(te)[:,1]
f['tie']=np.random.default_rng(1701).random(len(data))[f.row_id];exec(src.split('def rank(d,m):',1)[1].split('metrics=[]',1)[0].join(['def rank(d,m):','']))
rows=[];ar=[]
for m in ['constant','module_risk','module_education_risk','attempts','LR','XGB']:
 for b in [.05,.1,.2,.3]:
  k=int(np.floor(b*len(f)+.5));s=rank(f,m).head(k);rows.append([m,b,len(tr),len(f),int(f.y.sum()),roc_auc_score(f.y,f[m]),average_precision_score(f.y,f[m]),k,int(s.y.sum())]);
  if m in ['LR','XGB']:
   for h in [0,.25,.5,.75,1]:
    s=allocate(f,m,k,h);v=f.groupby('code_module').y.sum();t=s.groupby('code_module').y.sum().reindex(v.index,fill_value=0);ar.append([m,b,h,k,int(s.y.sum()),int(f.y.sum()),(t[v>=10]/v[v>=10]).min()])
pd.DataFrame(rows,columns=['model','budget','train_n','test_n','positives','auc','ap','k','tp']).to_csv(out/'strict_temporal_metrics.csv',index=False);pd.DataFrame(ar,columns=['model','budget','alpha','k','tp','positives','minimum_module_recall']).to_csv(out/'strict_temporal_allocation.csv',index=False);f.drop(columns='tie').to_csv(out/'strict_temporal_predictions.csv',index=False)
