"""Independent raw-onset peak witness appended to frozen pitch-first ledger.
No audio synthesis. No test labels used during fitting or threshold selection."""
from pitch_first_compare import *
from repeat_core import peak_indices,append_attacks
from harmonic_dynamics_core import PartialTracks
from pitch_first_core import assign_positions,attack_key
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def peak_proposals(raw,tc,y):
 ts=raw['times'];tr=PartialTracks(y,win=1024);p=[];X=[]
 tgrid=np.arange(len(tc))*H
 for m in range(40,85):
  n=raw['note'][:,m-21];o=raw['onset'][:,m-21];peaks=peak_indices(o)
  cs=[s for s in valid_strings(m) if m-int(TUN[s])<=19]
  anytc=np.max(np.stack([tc[:,s,m-int(TUN[s])+1]for s in cs]),0)if cs else np.zeros(len(tc))
  for h,k in enumerate(peaks):
   t=float(ts[k])
   if not 0<=t<44.8:continue
   def local(v,l,r):
    a=(ts>=t+l)&(ts<=t+r);return v[a]if a.any() else np.zeros(1)
   pre=local(n,-.08,-.02);post=local(n,-.01,.10);later=local(n,.08,.18);mx=float(post.max())
   if mx<.06:continue
   # End estimated only from observed activation; not a duration guarantee.
   end=k+1;threshold=max(.12,.35*mx);limit=min(len(n)-1,k+int(.45/max(1e-6,np.median(np.diff(ts)))))
   while end<limit and (n[end]>=threshold or end<=k+2):end+=1
   u=min(44.8, max(t+.035,float(ts[end])))
   if h+1<len(peaks)and float(ts[peaks[h+1]])-t>=.035:u=min(u,max(t+.035,float(ts[peaks[h+1]])))
   kk=(tgrid>=t-.02)&(tgrid<=t+.10);itc=anytc[kk];tcval=float(np.max(itc))if len(itc)else 0.
   x=np.r_[float(o[k]),mx,np.mean(post),np.max(pre),np.mean(pre),np.mean(later),mx-np.mean(pre),np.mean(post>=.3),np.mean(later>=.3),u-t,tcval,np.mean(itc)if len(itc)else 0.,float(ts[k]-ts[peaks[h-1]])if h>0 else 1.,float(ts[peaks[h+1]]-ts[k])if h+1<len(peaks)else 1.,np.max(local(o,-.12,-.04)),np.max(local(o,.04,.12)),tr.unary(m,t)]
   p.append({'midi':m,'onset_us':int(round(t*1e6)),'offset_us':int(round(u*1e6)),'peak_index':int(k),'source':'raw_onset_peak'});X.append(x)
 return p,np.asarray(X,float)
def model_train(ds,cs):
 X=np.concatenate([ds[c]['px']for c in cs]);Y=np.concatenate([ds[c]['py']for c in cs]);W=np.concatenate([np.full(len(ds[c]['py']),1/max(1,len(ds[c]['py'])))for c in cs]);sc=StandardScaler().fit(X,sample_weight=W);m=LogisticRegression(C=.2,max_iter=500).fit(sc.transform(X),Y,sample_weight=W*len(W)/W.sum());return sc,m
def model_prob(v,model):
 s,m=model;return m.predict_proba(s.transform(v['px']))[:,1]
def pitch_base(v,p):
 x=detect(v,p,['replace',.4,.1]);out,held,info=assign(v,x,False);assert not held;return x,out
def select(v,probs,arm):
 th,gap,valley=arm
 return append_attacks(v['pitch_base'],v['proposals'],probs,v['raw'],th,gap,valley)
def assign_new(v,x,trim):
 sc,_=scores_for_events(x,v['audio'],v['bank']);scores=v['all_z'][[e['_idx']for e in x]]+20*sc;preferred={attack_key(e):tuple(e['position'])for e in v['resolved_base']};out,held,info=assign_positions(x,scores,allow_trim=trim,preferred=preferred,margin=.5);return out,held,info
def eval_pitch(ds,cs,pr,arm):
 rs=[];extra=0;repeat=0
 for c in cs:
  v=ds[c];x,p=select(v,pr[c],arm)if arm else(v['pitch_base'],[]);extra+=len(p);repeat+=sum(e['repeat_nearby']for e in p);rs.append(dense_events(x,v['ref'],.05,False))
 return {'pitch50':aggregate(rs),'added':extra,'repeat_added':repeat}
def eval_resolved(ds,cs,pr,arm,trim):
 rows=[];ll=[];info=Counter();changes=Counter();details={}
 for c in cs:
  v=ds[c];x,p=select(v,pr[c],arm)if arm else(v['pitch_base'],[]);a,b,z=assign_new(v,x,trim)if arm else(v['resolved_base'],[],{'optimal':True,'resolved':len(v['resolved_base']),'held':0,'trimmed':0,'conflicts':0,'variables':0})
  ll.append(dense_events(x,v['ref'],.05,False));m=metrics(a,v['ref']);rows.append(m);info.update(z);d=compare_events(dict(v,base=v['resolved_base']),a);changes.update(d);details[c]={'metrics':combine([m]),'assignment':z,'changes':d}
 return {'ledger':aggregate(ll),'resolved':combine(rows),'assignment':dict(info),'changes':dict(changes),'per_clip':details}
def ref_domains(v,rows):
 ref=v['ref'];hit=set(paired(v['resolved_base'],ref).values());short=[j for j,r in enumerate(ref)if r[1]-r[0]<.1]
 near=[]
 for j in short:
  r=ref[j];p=[e for e in rows if e['midi']==r[2] and abs(e['onset_us']/1e6-r[0])<=.05]
  near.append(bool(p))
 return {'short_ref':len(short),'short_already_matched':sum(j in hit for j in short),'short_raw_peak_pool50':sum(near),'short_unmatched_raw_peak50':sum(n and j not in hit for j,n in zip(short,near))}
def run():
 B=json.load(open(D/'events.json'));M=json.load(open(P.parent/'reselect_manifest.json'));T=json.load(open(P.parent/'pitch_first_transfer_manifest.json'));w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));rw=dict(np.load(P/'residual_learned_weights.npz'));ww=dict(np.load(P/'pitch_first_extended_weights.npz'));banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};sets={}
 dev=['gt_'+c for c in M['dev']];test=['gt_'+c for c in M['test']];transfer=['gt_'+c for c in T['test']]
 for c in dev+test+transfer:
  y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);bank=banks[c[3:5]];base,raw,groups,q,z=frozen_base(c,y,bank,learner,w,qm,rw,B);tc=np.load(D/(c+'_tc.npy'));flat,a,b=acoustic_design(groups,raw,tc,B[c]);ref=load_labels(c)[0];labels0,weight=candidate_targets(groups,flat,ref)
  pp,px=peak_proposals(raw,tc,y)
  for i,e in enumerate(pp):e['_idx']=len(z)+i
  # New candidate position scores are calculated from continuous posterior over all strings.
  X,ps,pa=prep(c,tc);pr,att=learner.predict(np.clip((X-w['mu'])/w['sd'],-6,6).astype(np.float32),ps,pa,.5)
  zz=.5*positional_scores(pp,softmax(ps),'early')+.5*positional_scores(pp,pr,'sustain')
  # one-to-one actual raw peak reference classification, not reconstructed sound.
  py=np.zeros(len(pp),int)
  for i in paired(pp,ref):py[i]=1
  sets[c]=dict(base=base,groups=groups,q=q,z=z,audio=y,bank=bank,ref=ref,core=a,extended=b,labels=labels0,weights=weight,raw=raw,proposals=pp,px=px,py=py,all_z=np.concatenate([z,zz]))
  print('DATA',c,len(pp),int(py.sum()),len(ref),flush=True)
 # Prior pitch-first training OOF for dev, frozen weights for held-out.
 for c in dev:
  p=prob(sets[c],train_model(sets,[k for k in dev if k!=c],'extended'),'extended');x,r=pitch_base(sets[c],p);sets[c].update(pitch_base=x,resolved_base=r,stage1_probs=p)
 for c in test+transfer:
  p=frozen_prob(sets[c],ww);x,r=pitch_base(sets[c],p);sets[c].update(pitch_base=x,resolved_base=r,stage1_probs=p)
 out={'protocol':'30 GT clips; old six dev, 12 reused test, 12 previously used transfer (no new training here). Generate only observed Basic Pitch onset peaks + real short-window spectral features and max TabCNN pitch witness. Dev clip-OOF prior pitch-first, dev clip-OOF independent peak model; freeze model and threshold for 24 test clips. Preserve accepted attack ledger; near repeats require separate observed peak and valley. No source recording or per-note exports.','peak_support':{},'baseline':{},'separation_ablation':{},'grid':[]}
 for s,cs in [('dev',dev),('test',test),('transfer',transfer)]:
  z=Counter()
  for c in cs:z.update(ref_domains(sets[c],sets[c]['proposals']))
  out['peak_support'][s]=dict(z);out['baseline'][s]=eval_resolved(sets,cs,{},None,False);print('BASE',s,out['baseline'][s]['resolved']['pitch50'],out['baseline'][s]['resolved']['exact50'],dict(z),flush=True)
 assert out['baseline']['test']['resolved']['pitch50']['tp']==503 and out['baseline']['test']['resolved']['exact50']['tp']==376
 assert out['baseline']['transfer']['resolved']['pitch50']['tp']==517 and out['baseline']['transfer']['resolved']['exact50']['tp']==391
 # This is sensitivity, not selected threshold. Old frozen model, no added peaks.
 for sep in [.035,.055,.08,.1]:
  out['separation_ablation'][str(sep)]={}
  for s,cs in [('dev',dev),('test',test),('transfer',transfer)]:
   pp={c:sets[c]['stage1_probs']for c in cs};out['separation_ablation'][str(sep)][s]=pitch_metrics(sets,cs,pp,['replace',.4,sep])
 cv={c:model_prob(sets[c],model_train(sets,[k for k in dev if k!=c]))for c in dev};mod=model_train(sets,dev);ptest={c:model_prob(sets[c],mod)for c in test+transfer}
 db=out['baseline']['dev']['resolved']['pitch50'];de=out['baseline']['dev']['resolved']['exact50']
 for arm in product([.4,.5,.6,.7,.8,.9,.95,.98],[.035,.055,.075],[.5,.65,.85]):
  r=eval_pitch(sets,dev,cv,arm);out['grid'].append({'arm':arm,'dev':r})
 gate=[q for q in out['grid']if q['dev']['pitch50']['precision']>=db['precision']-.005 and q['dev']['pitch50']['f1']>db['f1']]
 # Assess top unique effect candidates, independent of test results.
 gate=sorted(gate,key=lambda r:(-r['dev']['pitch50']['f1'],-r['dev']['pitch50']['precision'],r['dev']['added']))
 chosen=[];seen=set()
 for v in gate:
  key=(v['dev']['pitch50']['tp'],v['dev']['pitch50']['pred'],v['dev']['repeat_added'])
  if key not in seen:chosen.append(v);seen.add(key)
  if len(chosen)==5:break
 out['stage2']=[]
 for row in chosen:
  arm=row['arm']
  for trim in [False,True]:
   q=eval_resolved(sets,dev,cv,arm,trim);a=q['resolved']['pitch50'];b=q['resolved']['exact50'];ok=a['f1']>=db['f1'] and a['precision']>=db['precision']-.005 and b['f1']>=de['f1'] and q['assignment']['held']==0
   out['stage2'].append({'arm':arm,'trim':trim,'admissible':ok,'dev':q});print('STAGE2',arm,trim,ok,a,b,flush=True)
 good=[v for v in out['stage2']if v['admissible']];best=max(good,key=lambda r:(r['dev']['resolved']['pitch50']['f1'],r['dev']['resolved']['exact50']['f1']),default=None)
 out['selection']={k:best[k]for k in ['arm','trim']}if best else None
 out['selected']={s:eval_resolved(sets,cs,ptest,best['arm'],best['trim'])if best else out['baseline'][s]for s,cs in [('test',test),('transfer',transfer)]}
 for s,r in out['selected'].items():print('FINAL',s,out['selection'],r['resolved']['pitch50'],r['resolved']['exact50'],r['changes'],flush=True)
 s,m=mod;np.savez_compressed(P/'repeat_peak_verifier_weights.npz',mean=s.mean_,scale=s.scale_,coef=m.coef_,intercept=m.intercept_)
 (P/'repeat_experiment_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
