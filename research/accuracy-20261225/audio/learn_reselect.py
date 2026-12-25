"""Small learned counterfactual verifier trained only on old P1 development clips.
Leave-one-clip-out calibration of gain/harm, no fresh-test labels in fitting.
"""
from joint_reselect import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pickle

def features_mod(mods):
 out=[]
 for m in mods:
  p=m['event'];out.append([m['delta'],m['delta_min'],m['rp'],m['re'],p['q'],m['oldq'],p['bp'],p['bo'],m['oldbp'],m['oldbo'],np.log1p(100*p['raw_gain']),np.log1p(100*p['weighted_gain']),p['coeff'],p['rise'],p['prior'],p['sources'],np.clip(m['gap'],-1,1),float(m['same_pitch']),float(m['kind']=='replace'),float(m['kind']=='trim'),float(m['kind']=='add'),np.log(max(.04,(p['offset_us']-p['onset_us'])/1e6))])
 return np.asarray(out,float)

def labels(v):
 ev=v['base'];ref=v['ref'];p0=dense_events(ev,ref,.05,False);e0=dense_events(ev,ref,.05,True);a=[];b=[];weights=[];n=Counter(m['event']['group_id']for m in v['mods'])
 for m in v['mods']:
  # A candidate must improve at least one target without losing the other.
  new=apply_mod(ev,m);p=dense_events(new,ref,.05,False);e=dense_events(new,ref,.05,True);dp=p[0]-p0[0];de=e[0]-e0[0]
  a.append(int((dp>0 or de>0)and dp>=0 and de>=0));b.append(int(dp<0 or de<0 or (p[1]>p0[1]and dp==0 and de==0)));weights.append(1/n[m['event']['group_id']])
 return np.asarray(a),np.asarray(b),np.asarray(weights)

def train(sets,cs):
 X=np.concatenate([sets[c]['X']for c in cs]);g=np.concatenate([sets[c]['gain']for c in cs]);h=np.concatenate([sets[c]['harm']for c in cs]);w=np.concatenate([sets[c]['weights']/max(sets[c]['weights'].sum(),1e-9)for c in cs]);sc=StandardScaler().fit(X,sample_weight=w);X=sc.transform(X);models=[]
 for y in [g,h]:
  wt=w.copy();wt[y==1]*=np.clip(wt[y==0].sum()/max(wt[y==1].sum(),1e-9),.3,30);wt*=len(wt)/wt.sum();model=LogisticRegression(C=.1,max_iter=500).fit(X,y,sample_weight=wt);models.append(model)
 return sc,models

def predict(v,model):
 sc,models=model;X=sc.transform(v['X']);return np.column_stack([m.predict_proba(X)[:,1]for m in models])

def select_learned_mods(v,probs,arm):
 th,margin,typ=arm;ev=v['base'];mods=v['mods'];g=probs[:,0];h=probs[:,1];score=g-margin*h;order=np.argsort(-score,kind='stable');sel=[]
 for i in order:
  if score[i]<th:break
  m=mods[i]
  if m['kind']=='replace'and abs(m['gap'])>.1 and not m['same_pitch']:continue
  if typ=='swap'and m['kind']=='add':continue
  if typ=='trim'and m['kind']!='trim':continue
  if all(not mod_conflict(ev,m,mods[j])for j in sel):sel.append(i)
 rem={mods[i]['block']for i in sel if mods[i]['kind']=='replace'};trims={mods[i]['block']:mods[i]['event']['onset_us']-5000 for i in sel if mods[i]['kind']=='trim'};out=[dict(e,offset_us=trims[j])if j in trims else e for j,e in enumerate(ev)if j not in rem]+[mods[i]['event']for i in sel];out=sorted(out,key=lambda e:(e['onset_us'],e['midi'],e['position']));assert feasible(out)or not feasible(ev);return out,Counter(mods[i]['kind']for i in sel)

def evaluate(sets,cs,probs,arm=None):
 rs=[];act=Counter();detail={}
 for c in cs:
  v=sets[c];p,k=(v['base'],Counter())if arm is None else select_learned_mods(v,probs[c],arm);a=metrics(p,v['ref']);rs.append(a);act.update(k);detail[c]=combine([a])
 return dict(combine(rs),actions=dict(act),per_clip=detail)

def run():
 with open(P/'reselect_private_cache.pkl','rb')as f:sets,dev,test=pickle.load(f)
 for c in dev+test:
  v=sets[c];v['X']=features_mod(v['mods'])
  if c in dev:v['gain'],v['harm'],v['weights']=labels(v);print('DEV_LABELS',c,len(v['mods']),int(v['gain'].sum()),int(v['harm'].sum()),flush=True)
 cv={}
 for c in dev:cv[c]=predict(sets[c],train(sets,[x for x in dev if x!=c]))
 db=evaluate(sets,dev,cv);grid=[]
 for arm in product([.2,.35,.5,.65,.8,.9],[.25,.5,.75,1.],['swap','all']):
  r=evaluate(sets,dev,cv,arm);grid.append({'arm':arm,'dev':{k:r[k]for k in ['pitch50','exact50','chords','actions']}})
 valid=[r for r in grid if r['dev']['pitch50']['precision']>=db['pitch50']['precision']-.005 and r['dev']['pitch50']['f1']>=db['pitch50']['f1'] and r['dev']['exact50']['f1']>db['exact50']['f1']]
 best=max(valid,key=lambda r:(r['dev']['exact50']['f1'],r['dev']['pitch50']['f1'],r['dev']['chords'][1]),default=None);arm=best['arm']if best else None;print('DEV',db['pitch50'],db['exact50'],best,flush=True)
 model=train(sets,dev);pr={c:predict(sets[c],model)for c in test};base=evaluate(sets,test,pr);after=evaluate(sets,test,pr,arm);print('TEST',base['pitch50'],base['exact50'],after['pitch50'],after['exact50'],after['actions'],flush=True)
 out={'protocol':'Train on old six P1 clips only; leave-one-P1-clip-out threshold selection, no fresh-test fitting. 22 features, logistic gain/harm, group and clip weighting. Predicted counterfactual reference gain/harm; test on 12 reused fresh recordings. No-op if no dev gate.','train_variants':sum(len(sets[c]['mods'])for c in dev),'train_gain_positive':sum(int(sets[c]['gain'].sum())for c in dev),'train_harm_positive':sum(int(sets[c]['harm'].sum())for c in dev),'dev_baseline':db,'grid':grid,'selection':best,'test_baseline':base,'test_selected':after};(P/'learn_reselect_result.json').write_text(json.dumps(out,indent=2))
 sc,models=model;np.savez_compressed(P/'learn_reselect_weights.npz',mean=sc.mean_,scale=sc.scale_,gain_coef=models[0].coef_,gain_intercept=models[0].intercept_,harm_coef=models[1].coef_,harm_intercept=models[1].intercept_)
if __name__=='__main__':run()
