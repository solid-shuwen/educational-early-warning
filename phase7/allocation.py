from pathlib import Path
import sys
import numpy as np,pandas as pd
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data'); O=Path(__file__).parent/'results'; O.mkdir(exist_ok=True)
a=pd.read_csv(P/'phase2/results/main_predictions.csv'); a=a[a.model.isin(['LR','XGB'])].rename(columns={'Course':'group','id':'row','Gender':'gender','age_group':'age'}); a['person']=a.row;a['tie']=a.row
b=pd.read_csv(P/'phase4/results/predictions.csv').query("scenario=='main'").copy();b['tie']=np.random.default_rng(1701).random(32593)[b.row_id];b=b.rename(columns={'code_module':'group','row_id':'row','id_student':'person','age_band':'age'}); b=b.melt(id_vars=['row','person','group','gender','age','fold','tie','code_presentation','y'],value_vars=['LR','XGB'],var_name='model',value_name='score')
POL=['Global','Hybrid25','Hybrid50','Hybrid75','Headcount','Historical risk','One minimum','Equal50','Predicted coverage']
def apportion(weights,t,cap):
    # capped largest-remainder allocation; no labels from target cohort
    q=pd.Series(0,index=cap.index,dtype=int); w=weights.reindex(cap.index).fillna(0).clip(lower=0).astype(float)
    while t>0:
        avail=cap-q; active=avail>0; ww=w.where(active,0); ww=ww if ww.sum()>0 else active.astype(float)
        ideal=ww/ww.sum()*t; inc=np.minimum(np.floor(ideal).astype(int),avail); q+=inc;t-=int(inc.sum())
        if t:
            avail=cap-q; order=(ideal-inc).where(avail>0,-np.inf).sort_values(ascending=False,kind='stable').index; take=order[:min(t,int((avail>0).sum()))];q.loc[take]+=1;t-=len(take)
    return q

def choose(g,k,policy,hist=None):
    g=g.sort_values(['score','tie'],ascending=[False,True]); sizes=g.groupby('group').size(); groups={j:x for j,x in g.groupby('group')}; q=sizes*0
    if policy=='Global':return g.head(k)
    if policy=='Predicted coverage':
        # greedily give next slot to lowest expected fraction of risk mass covered; deterministic ties
        vals={j:x.score.to_numpy().clip(0,1) for j,x in groups.items()}; total={j:max(v.sum(),1e-12) for j,v in vals.items()}; cum={j:0. for j in groups}
        for _ in range(k):
            j=min((j for j in groups if q[j]<sizes[j]),key=lambda j:(cum[j]/total[j],-vals[j][q[j]],j));cum[j]+=vals[j][q[j]];q[j]+=1
    elif policy=='One minimum':
        q=apportion(pd.Series(1,index=sizes.index),min(k,len(sizes)),sizes)
    elif policy=='Historical risk':
        q=apportion(sizes*hist.reindex(sizes.index).fillna(hist.mean()),k,sizes)
    else:
        alpha={'Hybrid25':.25,'Hybrid50':.5,'Hybrid75':.75,'Headcount':1,'Equal50':.5}[policy];t=int(np.floor(k*alpha+.5));w=pd.Series(1,index=sizes.index) if policy=='Equal50' else sizes;q=apportion(w,t,sizes)
    s=pd.concat([groups[j].head(int(n)) for j,n in q.items()]);return pd.concat([s,g[~g.index.isin(s.index)].head(k-len(s))])

def measure(d,s):
    pos=d.groupby('group').y.sum(); tp=s.groupby('group').y.sum().reindex(pos.index,fill_value=0); rec=tp/pos.replace(0,np.nan); out={'n':len(d),'positive':int(d.y.sum()),'k':len(s),'tp':int(s.y.sum()),'recall':s.y.sum()/d.y.sum(),'precision':s.y.mean(),'unique_people':s.person.nunique(),'unserved_groups':int((s.groupby('group').size().reindex(pos.index,fill_value=0)==0).sum())}
    for th in [1,10,20,50]:
        r=rec[pos>=th];out.update({f'min{th}':r.min(),f'macro{th}':r.mean(),f'groups{th}':len(r)})
    return out
rows=[]; slices=[]; details=[]
for name,df in [('Portugal',a),('OULAD',b)]:
 for model,d in df.groupby('model'):
    for budget in [.05,.1,.2,.3]:
      for policy in POL:
        sel=[]
        for fold,g in d.groupby('fold'):
            tr=d[d.fold!=fold];hist=(tr.groupby('group').y.sum()+10*tr.y.mean())/(tr.groupby('group').size()+10);k=int(np.floor(budget*len(g)+.5));s=choose(g,k,policy,hist);assert len(s)==k and s.row.is_unique;sel.append(s)
        s=pd.concat(sel);rows.append(dict(dataset=name,model=model,budget=budget,policy=policy,**measure(d,s)))
        if budget==.1:
          for field in ['group','gender','age']:
            for val,g in d.groupby(field):
                ss=s[s[field]==val];tp=int(ss.y.sum());pos=int(g.y.sum());fp=len(ss)-tp;neg=len(g)-pos;slices.append(dict(dataset=name,model=model,policy=policy,field=field,value=val,n=len(g),positives=pos,k=len(ss),tp=tp,recall=tp/pos if pos else np.nan,precision=tp/len(ss) if len(ss) else np.nan,fpr=fp/neg if neg else np.nan,selection_rate=len(ss)/len(g)))
          details.append(dict(dataset=name,model=model,policy=policy,**measure(d,s)))
pd.DataFrame(rows).to_csv(O/'policy_comparison.csv',index=False);pd.DataFrame(slices).to_csv(O/'group_diagnostics.csv',index=False)
# Reallocate by presentation, diagnostic using saved OOF scores; no historical-label policy in this setting.
co=[]; people=[]
for model,d in b.groupby('model'):
 for policy in ['Global','Hybrid50','Headcount','One minimum','Equal50','Predicted coverage']:
    ss=[]
    for pres,g in d.groupby('code_presentation'):
        ss.append(choose(g,int(np.floor(.1*len(g)+.5)),policy))
    s=pd.concat(ss);co.append(dict(model=model,policy=policy,**measure(d,s)))
 # Person-presentation unit: max risk score, any withdrawal outcome; group is module of highest-score enrolment (only for descriptive allocation).
 d=d.sort_values(['score','tie'],ascending=[False,True]); y=d.groupby(['person','code_presentation']).y.max().rename('any_withdrawal'); u=d.drop_duplicates(['person','code_presentation']).drop(columns='y').merge(y,on=['person','code_presentation']).rename(columns={'any_withdrawal':'y'})
 for policy in ['Global','Hybrid50','Headcount','One minimum','Equal50','Predicted coverage']:
    ss=[]
    for pres,g in u.groupby('code_presentation'):
        ss.append(choose(g,int(np.floor(.1*len(g)+.5)),policy))
    s=pd.concat(ss);people.append(dict(model=model,policy=policy,**measure(u,s)))
pd.DataFrame(co).to_csv(O/'presentation_diagnostic.csv',index=False);pd.DataFrame(people).to_csv(O/'person_presentation_diagnostic.csv',index=False)
# Verify original result counts (the four baseline policies used identical allocation rule)
r=pd.DataFrame(rows);print(r.query("budget==0.1")[['dataset','model','policy','k','tp','min10','macro10','min50','unserved_groups']].to_string(index=False));print(pd.DataFrame(co)[['model','policy','k','tp','min10']].to_string(index=False));print(pd.DataFrame(people)[['model','policy','n','positive','k','tp','recall','min10']].to_string(index=False))
