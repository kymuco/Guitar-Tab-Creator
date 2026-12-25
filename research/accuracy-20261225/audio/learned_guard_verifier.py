"""Exploratory candidate-level verifier trained solely on P1 clips.
P2 evaluation is a repeated diagnostic; no new score/audio generation.
"""
from guard_integration_experiment import *
from repeat_core import distinct_peak,peak_indices
from collections import defaultdict
def features(v,x):
 e=x['event'];m=e['midi'];t=e['onset_us']/1e6;raw=v['raw'];ts=raw['times'];n=raw['note'][:,m-21];o=raw['onset'][:,m-21]
 def local(a,l,h):
  k=(ts>=t+l)&(ts<=t+h);return a[k]if k.any()else np.zeros(1)
 pre=local(n,-.10,-.035);aft=local(n,.005,.125);late=local(n,.10,.22);on=local(o,-.04,.04)
 same=[u for u in v['frozen']if u['midi']==m];near=min((abs(u['onset_us']/1e6-t)for u in same),default=1.)
 separate=1.
 if same and near<.25:
  j=int(np.argmin(abs(ts-t)));peaks=peak_indices(o,.25,.035,2)
  if len(peaks):
   j=int(min(peaks,key=lambda k:abs(ts[k]-t)));old=min(same,key=lambda u:abs(u['onset_us']/1e6-t))
   separate=float(abs(ts[j]-t)<=.045 and distinct_peak(ts,o,j,old['onset_us']/1e6,.075,.045,.5))
  else:separate=0.
 partner=min((abs(u['onset_us']/1e6-t)for u in v['frozen']if u['midi']!=m),default=1.)
 opts=x['opts'];g=float(max(vv[1]for vv in opts));p=float(opts[0][0]);margin=p-opts[1][0]if len(opts)>1 else 4.
 return np.r_[x['prob'],x['onset'],x['source']=='peak',x['strict'],x['base'],np.max(aft),np.mean(aft),np.max(pre),np.mean(pre),np.mean(aft)-np.mean(pre),np.mean(late),np.max(on),near,partner,separate,g,p,margin,(e['offset_us']-e['onset_us'])/1e6,float(len(opts))]
def prep_data(sets):
 for c,v in sets.items():
  v['guard_candidates'],_=candidates(v);base=v['frozen'];ref=v['ref'];hit=set(paired(base,ref).values())
  missing=[r for j,r in enumerate(ref)if j not in hit];q=v['guard_candidates']
  X=np.array([features(v,x)for x in q],float).reshape(-1,20);Y=np.array([any(r[2]==x['event']['midi']and abs(r[0]-x['event']['onset_us']/1e6)<=.05 for r in missing)for x in q],int)
  # Equal weight per approximate candidate attack, rather than repeating variants.
  key=[(x['event']['midi'],int(x['event']['onset_us']//50000))for x in q];cnt=Counter(key);W=np.array([1./cnt[k]for k in key])
  v.update(Xg=X,Yg=Y,Wg=W)
def train(sets,cs,C):
 X=np.concatenate([sets[c]['Xg']for c in cs]);Y=np.concatenate([sets[c]['Yg']for c in cs]);W=np.concatenate([sets[c]['Wg']for c in cs])
 if len(set(Y))<2:return None
 sc=StandardScaler().fit(X,sample_weight=W);m=LogisticRegression(C=C,max_iter=500).fit(sc.transform(X),Y,sample_weight=W);return sc,m
def prediction(v,model):
 if not len(v['Xg'])or model is None:return np.zeros(len(v['Xg']))
 return model[1].predict_proba(model[0].transform(v['Xg']))[:,1]
def apply_learned(v,p,thr,require_repeat):
 entries=[]
 for i,x in enumerate(v['guard_candidates']):
  if not x['strict']or p[i]<thr:continue
  if require_repeat and v['Xg'][i,14]<.5:continue
  opts=[(s,f)for rank,g,s,f in x['opts']]
  entries.append((x['event'],float(p[i]),opts))
 return append_guarded(v['frozen'],entries)
def eval(sets,cs,pr,thr,rr):
 z=[];changes=Counter();added=0
 for c in cs:
  v=sets[c];out,a=apply_learned(v,pr[c],thr,rr);added+=len(a);z.append(metrics(out,v['ref']))
  aa=set(paired(v['frozen'],v['ref']).values());bb=set(paired(out,v['ref']).values());ex1=exact_refs(v['frozen'],v['ref']);ex2=exact_refs(out,v['ref']);changes.update(pitch_recovered=len(bb-aa),pitch_lost=len(aa-bb),exact_recovered=len(ex2-ex1),exact_lost=len(ex1-ex2))
 return {'metrics':combine(z),'added':added,'changes':dict(changes)}
def main():
 sets,dev,test,transfer,fresh=pickle.load(open(P/'guard_private_cache.pkl','rb'));prep_data(sets)
 train_cs=[c for c in dev+test+transfer if c.startswith('gt_P1')];p2=[c for c in test+transfer if c.startswith('gt_P2')]
 counts={'train_clips':len(train_cs),'train_candidate_variants':sum(len(sets[c]['Yg'])for c in train_cs),'train_positive_variants':sum(int(sum(sets[c]['Yg']))for c in train_cs),'P2_clips':len(p2),'fresh_clips':len(fresh)}
 print('COUNTS',counts,flush=True)
 db=scores(sets,train_cs)['metrics'];base={'P2':scores(sets,p2),'fresh':scores(sets,fresh)}
 rows=[];models={}
 for C in [.1,.5]:
  pr={c:prediction(sets[c],train(sets,[k for k in train_cs if k!=c],C))for c in train_cs}
  models[C]=train(sets,train_cs,C)
  for th,repeat in product([.35,.5,.65,.75,.85,.9,.95],[False,True]):
   m=eval(sets,train_cs,pr,th,repeat);a=m['metrics'];ok=a['pitch50']['precision']>=db['pitch50']['precision']-.005 and a['pitch50']['f1']>db['pitch50']['f1']and a['exact50']['f1']>=db['exact50']['f1']and not m['changes']['pitch_lost']and not m['changes']['exact_lost']
   rows.append(dict(C=C,threshold=th,repeat=repeat,dev=m,ok=bool(ok)))
 good=[r for r in rows if r['ok']];best=max(good,key=lambda r:(r['dev']['metrics']['pitch50']['f1'],r['dev']['metrics']['exact50']['f1'],-r['dev']['added']),default=None)
 out={'counts':counts,'protocol':'P1 all 18 prior clips for this exploratory detector; clip-level leave-one-out. P2 old and fresh repeated evaluation, no independent new performer. No threshold selection on P2.','dev_baseline':db,'test_baseline':base,'arms':len(rows),'passing':len(good),'selected':best,'results':{}}
 if best:
  for k,cs in [('P2',p2),('fresh',fresh)]:out['results'][k]=eval(sets,cs,{c:prediction(sets[c],models[best['C']])for c in cs},best['threshold'],best['repeat'])
 print('RESULT',out['passing'],out['selected'],out['results'],flush=True);json.dump(out,open(P/'learned_guard_verifier_result.json','w'),indent=2)
if __name__=='__main__':main()
