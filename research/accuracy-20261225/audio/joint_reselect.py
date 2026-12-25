"""Counterfactual, local modifications to a frozen attack ledger.
Real numerical spectral fit comparisons; no original music generation.
Labels enter scoring and dev selection only, never candidate construction.
"""
from fresh_gt_verify import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from itertools import product
from collections import Counter,defaultdict

def overlap(e,p):
 return e['position'][0]==p['position'][0] and conflict(e['onset_us'],e['offset_us'],p['onset_us'],p['offset_us'])
def duplicate(e,p):
 return e['midi']==p['midi'] and abs(e['onset_us']-p['onset_us'])<80000

def blockers(ev,p):
 return [i for i,e in enumerate(ev)if overlap(e,p) or duplicate(e,p)]

def apply_mod(ev,m):
 p=m['event'];i=m['block'];kind=m['kind'];out=list(ev)
 if kind=='replace':out.pop(i)
 elif kind=='trim':out[i]=dict(out[i],offset_us=p['onset_us']-5000)
 out.append(p);return sorted(out,key=lambda e:(e['onset_us'],e['midi'],e['position']))

def feasible(ev):
 for i,a in enumerate(ev):
  for b in ev[i+1:]:
   if overlap(a,b) or duplicate(a,b):return False
 return True

def refs_classify(ev,groups,q,z,ref):
 # Diagnostic only: matched references removed by maximum pitch/time assignment.
 match=paired(ev,ref);unmatched=[r for i,r in enumerate(ref)if i not in set(match.values())];c=Counter(total=len(ref),matched=len(match),missing=len(unmatched));pm=set(match)
 for t,u,p,s,f in unmatched:
  vs=[v for g in groups for v in g if v['midi']==p and abs(v['onset_us']/1e6-t)<=.05]
  if not vs:
   c['no_candidate50']+=1
   if any(v['midi']==p and abs(v['onset_us']/1e6-t)<=.1 for g in groups for v in g):c['candidate_50_to_100']+=1
   continue
  c['candidate50']+=1
  if max(float(sigmoid(q[v['_idx']]))for v in vs)<.55:c['all_low_validity']+=1
  free=[];bs=[]
  for v in vs:
   k=dict(v,position=(s,f));b=blockers(ev,k);bs.append(b)
   if not b:free.append(v)
  if free:c['true_position_free']+=1
  else:
   c['true_position_blocked']+=1
   if any(b and not any(i in pm for i in b)for b in bs):c['blocked_only_unmatched_events']+=1
   if any(any(ev[i]['onset_us']+100000<v['onset_us'] and overlap(ev[i],dict(v,position=(s,f))) for i in b)for v,b in zip(vs,bs)):c['earlier_sustain_blocks']+=1
  if any(float(sigmoid(q[v['_idx']]))>=.55 for v in vs):c['some_validity_above_threshold']+=1
  if any(s-1 in sorted(valid_strings(p),key=lambda k:-z[v['_idx'],k])[:3] for v in vs):c['true_position_top3']+=1
 return dict(c)

def active_columns(ev,t,bank):
 # Observed interval, not all earlier events; a short attack is still a witness.
 keys=sorted(set((e['position'][0]-1,e['position'][1])for e in ev if e['onset_us']/1e6<=t+.03 and e['offset_us']/1e6>=t+.027))
 return np.stack([bank[k]for k in keys],1)if keys else np.empty((NB,0))

def net_error(z,X):
 r,_=fit_known(z,X);return float(r@r)

def build_mods(ev,y,bank,raw,groups,q,z,rweights):
 candidates=[];cache={};counter=Counter()
 for gi,g in enumerate(groups):
  m=g[0]['midi'];sources=len({v['source']for v in g});vs=sorted(g,key=lambda v:-q[v['_idx']])[:3]
  for v in vs:
   t=v['onset_us']/1e6;uu=v['offset_us']/1e6
   if not 0<=t<44.8 or uu-t<.045:continue
   # Existing pitch candidate is allowed to compete on onset or position.
   if v['onset_us']not in cache:
    s1=norm(spectrum(y,t+.012));s2=norm(spectrum(y,t+.058));s0=norm(spectrum(y,max(0,t-.115)));before=active_columns(ev,t,bank);baseerr=(net_error(s1,before),net_error(s2,before));cache[v['onset_us']]=(s1,s2,s0,baseerr)
   s1,s2,s0,baseerr=cache[v['onset_us']];bp,bo,_=local_support(raw,m,t)
   if np.linalg.norm(s1)<.5:continue
   for s in valid_strings(m):
    s=int(s);f=m-int(TUN[s]);p=dict(v,position=(s+1,f));b=blockers(ev,p)
    if len(b)>1:counter['multiple_blockers']+=1;continue
    if b and ev[b[0]]['midi']==p['midi'] and tuple(ev[b[0]]['position'])==tuple(p['position']) and abs(ev[b[0]]['onset_us']-p['onset_us'])<10000:continue
    if not b:kinds=['add'];block=-1
    else:
     block=b[0];old=ev[block];kinds=['replace']
     if overlap(old,p)and not duplicate(old,p)and old['onset_us']+100000<p['onset_us'] and p['onset_us']-old['onset_us']>=105000:kinds.append('trim')
    for kind in kinds:
     # Same active matrix for replacing or trimming a blocker at this observation;
     # trim is safer for an earlier independently detected attack.
     rest=[e for i,e in enumerate(ev)if i!=block];X=active_columns(rest,t,bank);template=bank[s,f]
     g1,c1=gains(s1,X,template);g2,c2=gains(s2,X,template);w1,_=gains(s1,X,template,True);w2,_=gains(s2,X,template,True)
     Y=np.column_stack([X,template]);newerr=(net_error(s1,Y),net_error(s2,Y));delta=(baseerr[0]-newerr[0]+baseerr[1]-newerr[1])/2
     before=ev[block]if block>=0 else None
     if before:
      oldq=float(sigmoid(q[before['_idx']]));oldbp,oldbo,_=local_support(raw,before['midi'],before['onset_us']/1e6);gap=t-before['onset_us']/1e6
     else:oldq=oldbp=oldbo=gap=0.
     row=dict(p,source='counterfactual',q=float(sigmoid(q[v['_idx']])),raw_gain=min(g1,g2),weighted_gain=min(w1,w2),coeff=min(c1,c2),bp=bp,bo=bo,rise=float(template@(s1-s0)),sources=sources,group_id=gi,prior=float(z[v['_idx'],s]));
     candidates.append(dict(event=row,block=block,kind=kind,delta=float(delta),delta_min=float(min(baseerr[0]-newerr[0],baseerr[1]-newerr[1])),oldq=oldq,oldbp=oldbp,oldbo=oldbo,gap=float(gap),same_pitch=bool(before and before['midi']==m)))
 if candidates:
  pr=frozen_predict([x['event']for x in candidates],rweights)
  for m,p in zip(candidates,pr):m['rp']=float(p[0]);m['re']=float(p[1])
 return candidates,dict(counter)

def mod_conflict(ev,a,b):
 # A baseline attack can be touched only once. Two new predictions must not conflict.
 if a['event']['group_id']==b['event']['group_id']:return True
 if a['block']>=0 and a['block']==b['block']:return True
 if overlap(a['event'],b['event'])or duplicate(a['event'],b['event']):return True
 # Trim changes an existing interval; other proposals were already checked
 # against its original, longer interval, so disjoint touched events remain safe.
 return False

def eligible(m,arm):
 # Fixed candidate verification and counterfactual fit thresholds. Require
 # independent acoustic score for additions, and a gain over existing fit for swaps.
 typ,thr,delta,weight,margin=arm
 p=m['event'];kind=m['kind'];v=.25*m['rp']+.75*m['re'];a=v>=thr and m['delta']>=delta
 if kind=='add'and typ!='all':return None
 if kind=='replace' and typ=='trim':return None
 if kind=='replace' and abs(m['gap'])>.10 and not m['same_pitch']:return None # avoid deleting earlier valid attack; use trim
 if not a:return None
 value=(v-.5)+weight*m['delta']+.10*p['q']-.05*max(0.,-p['prior'])
 if kind=='replace':value-=margin*m['oldq']+.10*m['oldbo']
 elif kind=='trim':value-=.08
 return value if value>0 else None

def select_mods(ev,mods,arm,method='greedy'):
 vals=[eligible(m,arm)for m in mods];idx=[i for i,v in enumerate(vals)if v is not None];idx.sort(key=lambda i:(-vals[i],i));sel=[]
 if method=='milp' and idx:
  edges=[];r=[];c=[]
  for i in range(len(idx)):
   for j in range(i+1,len(idx)):
    if mod_conflict(ev,mods[idx[i]],mods[idx[j]]):n=len(edges);edges.append((i,j));r.extend([n,n]);c.extend([i,j])
  constraints=LinearConstraint(coo_matrix((np.ones(len(r)),(r,c)),shape=(len(edges),len(idx))).tocsc(),-np.inf,1) if edges else None
  result=milp(-np.array([vals[i]for i in idx]),integrality=np.ones(len(idx)),bounds=Bounds(0,1),constraints=constraints,options={'time_limit':3.,'mip_rel_gap':0.})
  if result.success:sel=[idx[i]for i,x in enumerate(result.x)if x>.5]
  else:method='greedy'
 if method=='greedy':
  for i in idx:
   if all(not mod_conflict(ev,mods[i],mods[j])for j in sel):sel.append(i)
 removals={mods[i]['block']for i in sel if mods[i]['kind']=='replace'};trims={mods[i]['block']:mods[i]['event']['onset_us']-5000 for i in sel if mods[i]['kind']=='trim'};out=[dict(v,offset_us=trims[j])if j in trims else v for j,v in enumerate(ev)if j not in removals]+[mods[i]['event']for i in sel];out=sorted(out,key=lambda v:(v['onset_us'],v['midi'],v['position']));assert feasible(out) or not feasible(ev)
 return out,Counter(mods[i]['kind']for i in sel)

def frozen_base(c,y,bank,learner,w,qm,rw,B):
 ev,raw,status,groups,q,z=baseline(c,y,bank,learner,w,qm,B,True);assert status=='calibrated';pp=proposals(ev,y,bank,raw,groups,q,z);pr=frozen_predict(pp,rw)if pp else np.empty((0,2));added,n=select_learned({'ev':ev,'proposals':pp},(.95,.75),pr);joint=added
 if n:
  sc,_=scores_for_events(added,y,bank);pri=z[[e['_idx']for e in added]];candidate,info=solve_graph(added,pri+20*sc,np.ones(len(added)),margin=.5,allow_drop=False,allow_trim=False);assert event_signature(candidate)==event_signature(added)
  if info['optimal']:joint=candidate
 return joint,raw,groups,q,z

def score(sets,cs,arm=None,method='greedy'):
 rows=[];acts=Counter();per={}
 for c in cs:
  v=sets[c];p,k=(v['base'],Counter())if arm is None else select_mods(v['base'],v['mods'],arm,method);r=metrics(p,v['ref']);rows.append(r);acts.update(k);per[c]=combine([r])
 return dict(combine(rows),actions=dict(acts),per_clip=per)

def run():
 B=json.load(open(D/'events.json'));M=json.load(open(P.parent/'reselect_manifest.json'));w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));rw=dict(np.load(P/'residual_learned_weights.npz'));banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};sets={}
 dev=['gt_'+c for c in M['dev']];test=['gt_'+c for c in M['test']]
 for c in dev+test:
  p=c[3:5];y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);base,raw,groups,q,z=frozen_base(c,y,banks[p],learner,w,qm,rw,B);mods,info=build_mods(base,y,banks[p],raw,groups,q,z,rw);ref=load_labels(c)[0];diag=refs_classify(base,groups,q,z,ref);sets[c]={'base':base,'mods':mods,'ref':ref,'diag':diag,'info':info};print('DATA',c,len(base),len(mods),diag,flush=True)
 import pickle
 with open(P/'reselect_private_cache.pkl','wb')as f:pickle.dump((sets,dev,test),f)
 db=score(sets,dev);grid=[]
 for arm in product(['trim','swap','all'],[.75,.85,.95],[.0,.005,.02],[2.,6.],[.25,.65]):
  r=score(sets,dev,arm);grid.append({'arm':arm,'dev':{k:r[k]for k in ['pitch50','exact50','chords','actions']}})
 valid=[r for r in grid if r['dev']['pitch50']['precision']>=db['pitch50']['precision']-.005 and r['dev']['pitch50']['f1']>=db['pitch50']['f1'] and r['dev']['exact50']['f1']>db['exact50']['f1']]
 best=max(valid,key=lambda v:(v['dev']['exact50']['f1'],v['dev']['pitch50']['f1'],v['dev']['chords'][1]),default=None);arm=best['arm']if best else None
 print('DEV',db['pitch50'],db['exact50'],'SELECT',best,flush=True)
 before=score(sets,test);after=score(sets,test,arm);joint=score(sets,test,arm,'milp')if arm else before;diag=Counter()
 for c in test:diag.update(sets[c]['diag'])
 print('TEST',before['pitch50'],before['exact50'],after['pitch50'],after['exact50'],after['actions'],joint['pitch50'],joint['exact50'],joint['actions'],'DIAG',diag,flush=True)
 out={'protocol':'Previously learned residual-joint baseline. Counterfactual fit at candidate onset, possible one-blocker replacement/trim/add; frozen residual classifier, development six old P1 clips only, evaluate on twelve previously examined but no threshold fitted held-out fresh recordings. Greedy disjoint proposal selection and MILP upper objective ablation. Exact/pitch/time metrics both 50/100ms. Reference diagnostic not used in inference.','dev_base':db,'grid':grid,'selection':best,'test_baseline':before,'test_greedy':after,'test_milp':joint,'diagnostic':dict(diag),'per_clip_diagnostic':{c:sets[c]['diag']for c in test}}
 (P/'joint_reselect_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
