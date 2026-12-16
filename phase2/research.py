import sys, zipfile, hashlib, io, json
from pathlib import Path
import pandas as pd, numpy as np, sklearn, xgboost
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
O=Path(__file__).parent/'results'; O.mkdir(exist_ok=True)
raw=zipfile.ZipFile(sys.argv[1]).read('data.csv'); D=pd.read_csv(io.BytesIO(raw),sep=';'); D.columns=D.columns.str.strip(); D['id']=np.arange(len(D)); D['y']=(D.Target=='Dropout').astype(int)
C=[D.columns[i] for i in [0,1,3,4,5,7,8,9,10,11,13,14,17,20]]; N=[D.columns[i] for i in [2,6,12,19]]; F=C+N
norm=raw.decode('utf-8-sig').replace('\r\n','\n').replace('attendance\t','attendance').encode(); blob=hashlib.sha1(b'blob '+str(len(norm)).encode()+b'\0'+norm).hexdigest()
(O/'audit.json').write_text(json.dumps(dict(rows=len(D),features=F,labels=D.Target.value_counts().to_dict(),missing=int(D.isna().sum().sum()),duplicates=int(D.drop(columns=['id','y']).duplicated().sum()),sha256=hashlib.sha256(raw).hexdigest(),normalized_blob=blob,sklearn=sklearn.__version__,xgboost=xgboost.__version__),indent=2))
def fit(name,tr,te,seed,tune):
    f=[c for c in F if c not in {'LR_no_age':['Age at enrollment'],'LR_no_gender':['Gender'],'LR_no_both':['Age at enrollment','Gender']}.get(name,[])]; pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),[c for c in C if c in f]),('num',StandardScaler(),[c for c in N if c in f])])
    if name.startswith('LR'): m=LogisticRegression(solver='liblinear',max_iter=1000,random_state=seed); g={'logisticregression__C':[.1,1,10]}
    elif name=='DT': m=DecisionTreeClassifier(min_samples_leaf=15,random_state=seed); g={'decisiontreeclassifier__max_depth':[3,6,10]}
    elif name=='RF': m=RandomForestClassifier(n_estimators=60,min_samples_leaf=5,n_jobs=1,random_state=seed); g={'randomforestclassifier__max_depth':[6,12,None]}
    else: m=XGBClassifier(n_estimators=60,learning_rate=.08,subsample=.85,colsample_bytree=.85,n_jobs=1,random_state=seed,eval_metric='logloss'); g={'xgbclassifier__max_depth':[2,4,6]}
    p=make_pipeline(pre,m)
    if tune: p=GridSearchCV(p,g,scoring='average_precision',cv=StratifiedKFold(3,shuffle=True,random_state=seed+100),n_jobs=1,error_score='raise')
    else: p.set_params(**{k:v[1] for k,v in g.items()})
    p.fit(tr[f],tr.y); return p.predict_proba(te[f])[:,1],getattr(p,'best_params_',{k:v[1] for k,v in g.items()})
def top(a,k): return a.sort_values(['score','id'],ascending=[False,True]).head(k)
def hybrid(a,k,h):
    t=int(np.floor(k*h+.5)); size=a.groupby('Course').size(); ideal=size/len(a)*t; q=ideal.astype(int); order=sorted(q.index,key=lambda c:(-(ideal[c]-q[c]),c)); q.loc[order[:t-int(q.sum())]]+=1
    s=pd.concat([top(a[a.Course==c],n) for c,n in q.items()]); return pd.concat([s,top(a[~a.id.isin(s.id)],k-len(s))])
def run(d,seed,models,scenario,tune):
    M=[]; B=[]; A=[]; G=[]; P=[]; S=[]
    for fold,(i,j) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(d,d.y)):
        tr,te=d.iloc[i],d.iloc[j]; prev=tr.y.mean(); g=tr.groupby('Course').y.agg(['sum','count']); rates=(g['sum']+10*prev)/(g['count']+10)
        scores={'Grade':-te['Admission grade'].to_numpy(),'Programme':te.Course.map(rates).fillna(prev).to_numpy(),'Constant':np.full(len(te),prev)}
        for m in models:
            scores[m],params=fit(m,tr,te,seed+fold,tune); P.append(dict(fold=fold,model=m,params=json.dumps(params)))
        for m,p in scores.items():
            a=te[['id','y','Course','Gender','Age at enrollment','Scholarship holder','Daytime/evening attendance']].copy(); a['score']=p; a['age_group']=np.where(a['Age at enrollment']<23,'under23','23plus'); base=dict(fold=fold,model=m); pos=a.y.sum()
            M.append(dict(**base,n=len(a),positives=pos,auc=roc_auc_score(a.y,p),ap=average_precision_score(a.y,p),brier=brier_score_loss(a.y,p) if m!='Grade' else np.nan)); S.append(a.assign(**base))
            for b in [.05,.1,.2,.3]:
                k=int(np.floor(b*len(a)+.5)); B.append(dict(**base,budget=b,k=k,tp=top(a,k).y.sum(),positives=pos,random_expected=k*pos/len(a)))
            if m in models:
                k=int(np.floor(.1*len(a)+.5))
                for h in [0,.25,.5,.75,1]:
                    s=hybrid(a,k,h); assert len(s)==s.id.nunique()==k; A.append(dict(**base,alpha=h,k=k,tp=s.y.sum(),positives=pos)); z=a.assign(selected=a.id.isin(s.id).astype(int)); z['tp']=z.y*z.selected
                    for col in ['Course','Gender','age_group','Scholarship holder','Daytime/evening attendance']:
                        for v,r in z.groupby(col): G.append(dict(**base,alpha=h,group_type=col,group=v,n=len(r),positives=r.y.sum(),selected=r.selected.sum(),tp=r.tp.sum()))
        print(scenario,fold,flush=True)
    for name,arr in [('metrics',M),('budgets',B),('allocation',A),('groups',G),('params',P)]: pd.DataFrame(arr).to_csv(O/f'{scenario}_{name}.csv',index=False)
    pd.concat(S).to_csv(O/f'{scenario}_predictions.csv',index=False)
    pd.DataFrame(M).groupby('model').agg(auc=('auc','mean'),auc_sd=('auc','std'),ap=('ap','mean'),ap_sd=('ap','std'),brier=('brier','mean')).reset_index().to_csv(O/f'{scenario}_model_summary.csv',index=False)
    bs=pd.DataFrame(B).groupby(['model','budget'])[['k','tp','positives','random_expected']].sum().reset_index(); bs['recall']=bs.tp/bs.positives; bs['precision']=bs.tp/bs.k; bs.to_csv(O/f'{scenario}_budget_summary.csv',index=False)
    gs=pd.DataFrame(G).groupby(['model','alpha','group_type','group'])[['n','positives','selected','tp']].sum().reset_index(); gs['recall']=gs.tp/gs.positives; gs['fpr']=(gs.selected-gs.tp)/(gs.n-gs.positives); gs.to_csv(O/f'{scenario}_group_summary.csv',index=False)
    als=pd.DataFrame(A).groupby(['model','alpha'])[['k','tp','positives']].sum().reset_index(); als['recall']=als.tp/als.positives; als['precision']=als.tp/als.k; ex=gs[(gs.group_type=='Course')&(gs.positives>=10)].groupby(['model','alpha']).recall.agg(['min','max','mean','count']).reset_index(); als.merge(ex,on=['model','alpha']).to_csv(O/f'{scenario}_allocation_summary.csv',index=False)
if __name__=='__main__':
    scenario=sys.argv[2] if len(sys.argv)>2 else 'main'; models=['LR','DT','RF','XGB']
    if scenario=='main': run(D,42,models+['LR_no_age','LR_no_gender','LR_no_both'],'main',True)
    elif scenario=='repeat': run(D,2026,models,'repeat',False)
    elif scenario=='resolved': run(D[D.Target!='Enrolled'],42,models,'resolved',False)
    elif scenario=='lopo':
        l=[]
        for c,te in D.groupby('Course'):
            p,_=fit('LR',D[D.Course!=c],te,42,False); a=te.assign(score=p); k=int(np.floor(.1*len(te)+.5)); l.append(dict(course=c,n=len(te),positives=te.y.sum(),auc=roc_auc_score(te.y,p) if te.y.nunique()==2 else np.nan,k=k,tp=top(a,k).y.sum()))
        pd.DataFrame(l).to_csv(O/'leave_programme_out.csv',index=False)
