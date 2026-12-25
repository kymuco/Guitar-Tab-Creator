"""Learn a compact residual verifier from P1 only; clip-level out-of-fold gates.
P2 is evaluated after selection, not used in fitting. Repeated research corpus.
"""
from residual_ledger import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def design(pp):
 return np.array([[p['q'],np.log1p(100*p['raw_gain']),np.log1p(100*p['weighted_gain']),p['coeff'],p['bp'],p['bo'],p['rise'],p['sources'],p['prior'],np.log(max(.035,(p['offset_us']-p['onset_us'])/1e6)),p['midi']/12,p['position'][1]/12] for p in pp],float)
def targets(v):
 hit=set(paired(v['ev'],v['ref']).values());missing=[r for i,r in enumerate(v['ref'])if i not in hit];pp=v['proposals'];n=Counter(x['group_id']for x in pp)
 pitch=[];exact=[];weight=[]
 for p in pp:
  match=[r for r in missing if r[2]==p['midi'] and abs(r[0]-p['onset_us']/1e6)<=.05];pitch.append(bool(match));exact.append(any(tuple(r[3:])==tuple(p['position'])for r in match));weight.append(1/n[p['group_id']])
 return np.array(pitch,int),np.array(exact,int),np.array(weight,float)
def train(sets,cs):
 X=np.concatenate([sets[c]['X']for c in cs]);a=np.concatenate([sets[c]['pitch']for c in cs]);b=np.concatenate([sets[c]['exact']for c in cs]);w=np.concatenate([sets[c]['w']for c in cs]);sc=StandardScaler().fit(X,sample_weight=w);X=sc.transform(X);models=[]
 for y in [a,b]:
  if len(np.unique(y))<2:raise ValueError('one-class training fold')
  # Balance the rare positive class, with cap to avoid excessive confidence.
  wt=w.copy();wt[y==1]*=min(30,wt[y==0].sum()/wt[y==1].sum());m=LogisticRegression(C=.3,max_iter=500).fit(X,y,sample_weight=wt);models.append(m)
 return sc,models
def predict(v,model):
 sc,models=model;z=sc.transform(v['X']);return np.column_stack([m.predict_proba(z)[:,1]for m in models])
def select_learned(v,arm,probs):
 threshold,exact_weight=arm;pp=v['proposals'];score=probs[:,0]*(1-exact_weight)+probs[:,1]*exact_weight;out=list(v['ev']);seen=set();n=0
 for i in np.argsort(-score,kind='stable'):
  if score[i]<threshold:break
  p=pp[i]
  if p['group_id']in seen:continue
  if any((e['midi']==p['midi'] and abs(e['onset_us']-p['onset_us'])<80000)or(e['position'][0]==p['position'][0]and conflict(e['onset_us'],e['offset_us'],p['onset_us'],p['offset_us']))for e in out):continue
  out.append(p);seen.add(p['group_id']);n+=1
 return sorted(out,key=lambda p:(p['onset_us'],p['midi'])),n

def eval_learned(sets,cs,arm,all_probs):
 a=[];b=[];cc=[];added=0;detail={}
 for c in cs:
  v=sets[c];pred,n=(v['ev'],0)if arm is None else select_learned(v,arm,all_probs[c]);x=dense_events(pred,v['ref'],.05,False);y=dense_events(pred,v['ref'],.05,True);k=chord_completeness(pred,v['ref']);a.append(x);b.append(y);cc.append(k);added+=n;detail[c]={'pitch':aggregate([x]),'exact':aggregate([y]),'chords':k,'added':n}
 return {'pitch':aggregate(a),'exact':aggregate(b),'chords':list(map(int,np.sum(cc,axis=0))),'added':added,'per_clip':detail}
def run():
 B=json.loads((D/'events.json').read_text());w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};sets={}
 for c in B:
  if c.endswith('scales_A'):continue
  p=c[3:5];y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);ev,raw,status,groups,q,z=baseline(c,y,banks[p],learner,w,qm,B,True);assert status=='calibrated';pp=proposals(ev,y,banks[p],raw,groups,q,z);v={'ev':ev,'proposals':pp,'ref':load_labels(c)[0],'X':design(pp),'y':y,'bank':banks[p],'prior':z};v['pitch'],v['exact'],v['w']=targets(v);sets[c]=v;print('DATA',c,len(ev),len(pp),int(v['pitch'].sum()),int(v['exact'].sum()),flush=True)
 dev=[c for c in sets if c.startswith('gt_P1')];test=[c for c in sets if c.startswith('gt_P2')];cv={}
 for c in dev:cv[c]=predict(sets[c],train(sets,[x for x in dev if x!=c]))
 base=eval_learned(sets,dev,None,cv);grid=[]
 for arm in product(np.arange(.25,.951,.05).round(2).tolist(),[0.,.25,.5,.75,1.]):
  v=eval_learned(sets,dev,arm,cv);grid.append({'arm':arm,'dev':{k:v[k]for k in ['pitch','exact','chords','added']}})
 valid=[r for r in grid if r['dev']['pitch']['precision']>=base['pitch']['precision']-.01 and r['dev']['pitch']['f1']>base['pitch']['f1'] and r['dev']['exact']['f1']>=base['exact']['f1']]
 best=max(valid,key=lambda v:(v['dev']['pitch']['f1'],v['dev']['exact']['f1'],v['dev']['chords'][1],-v['dev']['added']),default=None);arm=best['arm']if best else None
 print('DEV',base['pitch'],base['exact'],base['chords'],'SELECT',best,flush=True);model=train(sets,dev);pr={c:predict(sets[c],model)for c in test};before=eval_learned(sets,test,None,pr);after=eval_learned(sets,test,arm,pr);print('TEST',before['pitch'],before['exact'],before['chords'],after['pitch'],after['exact'],after['chords'],flush=True)
 out={'protocol':'P1 only train; leave-one-P1-clip-out score and selection; P2 separate player test, repeated prior corpus. No parameter selected on P2. Baseline retained on no gate pass.','dev_baseline':base,'grid':grid,'selection':best,'test_baseline':before,'test_selected':after,'train_variants':sum(len(sets[c]['X'])for c in dev),'train_positive_variants':sum(int(sets[c]['pitch'].sum())for c in dev),'train_exact_positive_variants':sum(int(sets[c]['exact'].sum())for c in dev)}
 # Exploratory predefined second pass: same 20/.5 calibration, no new thresholds.
 def joint_eval(cs,pp):
  a=[];b=[];k=[];moves=0;added=0;fallback=0
  for c in cs:
   v=sets[c];ev,n=(v['ev'],0)if arm is None else select_learned(v,arm,pp[c]);added+=n
   if n:
    sc,_=scores_for_events(ev,v['y'],v['bank']);pri=v['prior'][[e['_idx']for e in ev]];new,info=solve_graph(ev,pri+20*sc,np.ones(len(ev)),margin=.5,allow_drop=False,allow_trim=False);assert event_signature(new)==event_signature(ev)
    if info['optimal']:ev=new;moves+=info['moved']
    else:fallback+=1
   a.append(dense_events(ev,v['ref'],.05,False));b.append(dense_events(ev,v['ref'],.05,True));k.append(chord_completeness(ev,v['ref']))
  return {'pitch':aggregate(a),'exact':aggregate(b),'chords':list(map(int,np.sum(k,axis=0))),'moved':moves,'added':added,'fallback':fallback}
 out['joint_exploratory_dev']=joint_eval(dev,cv);out['joint_exploratory_test']=joint_eval(test,pr);print('JOINT',out['joint_exploratory_dev'],out['joint_exploratory_test'],flush=True)
 (P/'residual_learned_result.json').write_text(json.dumps(out,indent=2));sc,models=model;np.savez_compressed(P/'residual_learned_weights.npz',mean=sc.mean_,scale=sc.scale_,pitch_coef=models[0].coef_,pitch_intercept=models[0].intercept_,exact_coef=models[1].coef_,exact_intercept=models[1].intercept_)
if __name__=='__main__':run()
