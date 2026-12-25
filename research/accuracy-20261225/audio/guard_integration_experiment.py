"""Evaluate new polyphony evidence only on existing acoustic proposals.
Frozen accepted attacks, durations and string-fret assignments are immutable.
No score/audio export or generation; aggregate metrics only.
"""
from repeat_experiment import *
from guard_ledger_core import eligible as guard_eligible,append_guarded,pair_support,duplicate,conflict
from residual_ledger import gains
from scipy.optimize import nnls
from itertools import product
import pickle,time
def peak_prob(v,w):
 X=(v['px']-w['mean'])/w['scale'];return sigmoid((X@w['coef'].T+w['intercept']).ravel())
def build_sets():
 B=json.load(open(D/'events.json'));M=json.load(open(P.parent/'reselect_manifest.json'));T=json.load(open(P.parent/'pitch_first_transfer_manifest.json'));F=json.load(open(P.parent/'guard_transfer_manifest.json'))
 w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w}
 qm=dict(np.load(P/'candidate_union_validity_weights.npz'));rw=dict(np.load(P/'residual_learned_weights.npz'));ww=dict(np.load(P/'pitch_first_extended_weights.npz'));pw=dict(np.load(P/'repeat_peak_verifier_weights.npz'))
 banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};sets={}
 dev=['gt_'+c for c in M['dev']];test=['gt_'+c for c in M['test']];transfer=['gt_'+c for c in T['test']];fresh=['gt_'+c for c in F['test']]
 for c in dev+test+transfer+fresh:
  while not (D/(c+'_tc.npy')).exists():time.sleep(1)
  time.sleep(.1)
  y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);bank=banks[c[3:5]]
  base,raw,groups,q,z=frozen_base(c,y,bank,learner,w,qm,rw,B);tc=np.load(D/(c+'_tc.npy'));flat,a,b=acoustic_design(groups,raw,tc,B[c]);ref=load_labels(c)[0];labels0,weight=candidate_targets(groups,flat,ref)
  pp,px=peak_proposals(raw,tc,y)
  for i,e in enumerate(pp):e['_idx']=len(z)+i
  X,ps,pa=prep(c,tc);pr,att=learner.predict(np.clip((X-w['mu'])/w['sd'],-6,6).astype(np.float32),ps,pa,.5)
  zz=.5*positional_scores(pp,softmax(ps),'early')+.5*positional_scores(pp,pr,'sustain')
  py=np.zeros(len(pp),int)
  for i in paired(pp,ref):py[i]=1
  sets[c]=dict(base=base,groups=groups,q=q,z=z,audio=y,bank=bank,ref=ref,core=a,extended=b,labels=labels0,weights=weight,raw=raw,proposals=pp,px=px,py=py,all_z=np.concatenate([z,zz]))
  print('DATA',c,len(groups),len(pp),len(ref),flush=True)
 for c in dev+test+transfer+fresh:
  v=sets[c]
  p=prob(v,train_model(sets,[k for k in dev if k!=c],'extended'),'extended')if c in dev else frozen_prob(v,ww)
  x,r=pitch_base(v,p);v.update(pitch_base=x,resolved_base=r,stage1_probs=p)
  peak=model_prob(v,model_train(sets,[k for k in dev if k!=c]))if c in dev else peak_prob(v,pw)
  selected,_=select(v,peak,[.8,.075,.5]);final,held,info=assign_new(v,selected,False)
  assert not held
  v.update(frozen=final,peak_probs=peak)
  print('BASE',c,len(final),metrics(final,v['ref'])['pitch50'],metrics(final,v['ref'])['exact50'],flush=True)
 pickle.dump((sets,dev,test,transfer,fresh),open(P/'guard_private_cache.pkl','wb'))
 return sets,dev,test,transfer,fresh
def positions(v,e):
 # Actual spectral residual, with the frozen sounding positions fixed.
 raw=v['raw'];base=v['frozen'];m=e['midi'];t=e['onset_us']/1e6;bank=v['bank'];prior=v['all_z'][e['_idx']]
 a=norm(spectrum(v['audio'],t+.012));b=norm(spectrum(v['audio'],t+.058))
 active=[x for x in base if x['onset_us']<=e['onset_us']+25000 and x['offset_us']>=e['onset_us']+50000]
 keys=sorted(set((x['position'][0]-1,x['position'][1])for x in active));X=np.stack([bank[k]for k in keys],axis=1)if keys else np.empty((NB,0))
 opts=[]
 for s in valid_strings(m):
  s=int(s);f=int(m-TUN[s]);e2=dict(e,position=(s+1,f))
  if any(conflict(x,e2)for x in base):continue
  templ=bank[s,f]
  g1,_=gains(a,X,templ);g2,_=gains(b,X,templ);g=min(g1,g2)
  opts.append((float(prior[s])+20*g,g,s+1,f))
 return sorted(opts,reverse=True)
def candidates(v):
 raw=v['raw'];base=v['frozen'];result=[];audit=Counter()
 # Each source is existing material, not a generated melody/note. Keep all variants
 # for independent test; same-pitch duplicate checks make acceptance non-destructive.
 pool=[(e,float(v['stage1_probs'][e['_idx']]),'group')for g in v['groups']for e in g]
 pool += [(e,float(p),'peak')for e,p in zip(v['proposals'],v['peak_probs'])]
 for e,pc,source in pool:
  if pc<.10:continue
  audit['considered']+=1
  if any(duplicate(e,x)for x in base):continue
  audit['not_in_baseline']+=1
  if not guard_eligible(raw,base,e,'review',.25):continue
  audit['review_pair']+=1
  strict=guard_eligible(raw,base,e,'strict',.25)
  normal=guard_eligible(raw,base,e,'base',.25)
  if strict:audit['strict_pair']+=1
  if normal:audit['old_pair']+=1
  if strict and not normal:audit['new_strict_evidence']+=1
  opts=positions(v,e)
  if not opts:audit['blocked']+=1;continue
  audit['free']+=1
  ts=raw['times'];m=e['midi'];mask=abs(ts-e['onset_us']/1e6)<=.040
  onset=float(np.max(raw['onset'][mask,m-21]))
  result.append(dict(event=e,prob=pc,source=source,strict=strict,base=normal,onset=onset,opts=opts))
 return result,dict(audit)
def apply(v,arm):
 mode,gt,pt,on,mg=arm;selected=[]
 for x in v['guard_candidates']:
  if mode=='strict'and not x['strict']:continue
  if mode=='base'and not x['base']:continue
  if x['prob']<(gt if x['source']=='group'else pt)or x['onset']<on:continue
  opts=[(s,f)for rank,g,s,f in x['opts']if g>=mg]
  if opts:selected.append((x['event'],x['prob'],opts))
 out,adds=append_guarded(v['frozen'],selected)
 assert all(any(x is y for y in out)for x in v['frozen'])
 assert len(out)==len(v['frozen'])+len(adds)
 return out,adds
def scores(sets,cs,arm=None):
 rows=[];added=0;detail={};changes=Counter()
 for c in cs:
  v=sets[c];o,a=apply(v,arm)if arm else(v['frozen'],[])
  m=metrics(o,v['ref']);rows.append(m);added+=len(a)
  op=set(paired(v['frozen'],v['ref']).values());np_=set(paired(o,v['ref']).values())
  oldex=exact_refs(v['frozen'],v['ref']);newex=exact_refs(o,v['ref'])
  ch={'pitch_recovered':len(np_-op),'pitch_lost':len(op-np_),'exact_recovered':len(newex-oldex),'exact_lost':len(oldex-newex)}
  changes.update(ch);detail[c]={'metric':combine([m]),'added':len(a),'changes':ch}
 return {'metrics':combine(rows),'added':added,'changes':dict(changes),'per_clip':detail}
def main():
 cache=P/'guard_private_cache.pkl'
 sets,dev,test,transfer,fresh=pickle.load(open(cache,'rb'))if cache.exists()else build_sets()
 for c,v in sets.items():
  v['guard_candidates'],v['audit']=candidates(v)
  print('CAND',c,v['audit'],flush=True)
 base={s:scores(sets,cs)for s,cs in [('dev',dev),('old',test),('transfer',transfer),('fresh',fresh)]}
 print('BASELINE',{k:(v['metrics']['pitch50']['tp'],v['metrics']['exact50']['tp'],v['metrics']['pitch50']['pred'])for k,v in base.items()},flush=True)
 baseline_reproduced=(base['old']['metrics']['pitch50']['tp']+base['transfer']['metrics']['pitch50']['tp']==1023 and base['old']['metrics']['exact50']['tp']+base['transfer']['metrics']['exact50']['tp']==770 and base['old']['metrics']['pitch50']['pred']+base['transfer']['metrics']['pitch50']['pred']==1100)
 db=base['dev']['metrics'];arms=list(product(['strict','review'],[.15,.25,.35],[.4,.6,.7],[.25,.35],[0.,.005,.015]))
 valid=[]
 for arm in arms:
  r=scores(sets,dev,arm);m=r['metrics']
  ok=m['pitch50']['precision']>=db['pitch50']['precision']-.005 and m['pitch50']['f1']>db['pitch50']['f1'] and m['exact50']['f1']>=db['exact50']['f1'] and not r['changes']['pitch_lost']and not r['changes']['exact_lost']
  if ok:valid.append((m['pitch50']['f1'],m['exact50']['f1'],-r['added'],arm,r))
 valid.sort(reverse=True,key=lambda x:x[:3])
 best=valid[0]if valid else None
 out={'baseline_reproduced':baseline_reproduced,'arms':len(arms),'passing':len(valid),'baseline':base,'selected_arm':best[3]if best else None,'candidate_audit':{c:v['audit']for c,v in sets.items()},'results':{}}
 for mode in ['strict','review']:
  row=next((r for r in valid if r[3][0]==mode),None)
  if row:
   out['results'][mode]={'arm':row[3],'dev':row[4],**{k:scores(sets,cs,row[3])for k,cs in [('old',test),('transfer',transfer),('fresh',fresh)]}}
   print('RESULT',mode,row[3],{k:(v['metrics']['pitch50'],v['metrics']['exact50'],v['added'],v['changes'])for k,v in out['results'][mode].items()if k!='arm'},flush=True)
 # Fixed, zero-fitting diagnostic upper bound for candidate coverage; no decision on heldout.
 for mode in ('strict','review'):
  arm=(mode,.1,.1,.25,0)
  out['results']['coverage_'+mode]={'arm':arm,**{k:scores(sets,cs,arm)for k,cs in [('dev',dev),('old',test),('transfer',transfer),('fresh',fresh)]}}
 print('passing',len(valid),'/',len(arms),'selected',out['selected_arm'],'baseline_reproduced',baseline_reproduced,flush=True)
 json.dump(out,open(P/'guard_integration_result.json','w'),indent=2)
if __name__=='__main__':main()
