"""Personalized spectral evidence inside preselection candidate lattice."""
from personal_calibration import *
from scipy.special import logit as logodds
def local_context(i,rep,q):
 t=rep[i]['onset_us'];p=rep[i]['midi'];ids=[j for j,e in enumerate(rep)if j!=i and e['midi']!=p and abs(e['onset_us']-t)<=65000 and q[j]>=float(logodds(.35))]
 ids=sorted(ids,key=lambda j:-q[j]);seen={p};out=[]
 for j in ids:
  m=rep[j]['midi']
  if m not in seen:out.append(j);seen.add(m)
  if len(out)==5:break
 return out

def residual_support(y,nuisance,d):
 y=norm(np.asarray(y,float));nuisance=np.asarray(nuisance,float);d=np.asarray(d,float)
 if nuisance.shape[1]:
  # Fit nuisance with nonnegative coefficients, ridge for collinear harmonics.
  gram=nuisance.T@nuisance+np.eye(nuisance.shape[1])*1e-6;L=np.linalg.cholesky(gram)
  a,_=nnls(L.T,np.linalg.solve(L,nuisance.T@y),maxiter=300);r=y-nuisance@a
 else:r=y
 return np.maximum(d.T@r,0.)**2/np.maximum(np.sum(d*d,axis=0),1e-10)

def pool_evidence(groups,q,y,bank):
 rep=[max(g,key=lambda e:q[e['_idx']])for g in groups]
 rq=np.array([q[e['_idx']]for e in rep]);N=sum(len(g)for g in groups)
 cal=np.full((N,6),-1e6);res=np.full((N,6),-1e6);gain=np.zeros(N);cache={};stats=Counter()
 for i,g in enumerate(groups):
  p=rep[i]['midi'];cs=valid_strings(p);context=local_context(i,rep,rq);cluster=tuple(sorted([i]+context))
  if cluster not in cache:
   templates=[];choices=[];strings=[]
   for j in cluster:
    m=rep[j]['midi'];s=valid_strings(m);strings.append(s);choices.append(list(range(len(templates),len(templates)+len(s))));templates.extend([bank[int(k),int(m-TUN[k])]for k in s])
   D=np.stack(templates,1);obs=spectrum(y,max(rep[j]['onset_us']for j in cluster)/1e6+.015)
   cache[cluster]=fit_costs(obs,D,choices,strings);stats['mixture_solves']+=1
  cost=cache[cluster][cluster.index(i)];z=-(cost-cost.min())
  nuisance=[]
  for j in context:
   m=rep[j]['midi'];nuisance.extend([bank[int(k),int(m-TUN[k])]for k in valid_strings(m)])
  Nu=np.stack(nuisance,1) if nuisance else np.empty((NB,0));D=np.stack([bank[int(k),int(p-TUN[k])]for k in cs],1);local={}
  for e in g:
   k=e['_idx'];cal[k,cs]=z;t=e['onset_us']//11000 # cache redundant actual timings, bin ~11ms
   if t not in local:local[t]=residual_support(spectrum(y,e['onset_us']/1e6+.015),Nu,D);stats['variant_solves']+=1
   v=local[t];res[k,cs]=v-v.max();gain[k]=v.max()
  stats['groups']+=1
 return {'mix':cal,'residual':res,'gain':gain},dict(stats)

def run():
 pools={p:calibrate(p)for p in ['P1','P2']};bank={p:make_bank(pool,5)[0]for p,pool in pools.items()}
 G=json.loads((P.parent/'chords/attack_manifest.json').read_text());B=json.loads((D/'events.json').read_text());meta={'gt_'+c:c[:2]for c in G if not c.endswith('scales_A')}
 w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));sets={};fixed=(1.2,.5,.7,.7,1.8,4,.65)
 for c,p in meta.items():
  tc=np.load(D/(c+'_tc.npy'));F=features(c,tc,[]);base=extract(F,states(F,fixed),fixed);raw=dict(np.load(D/(c+'_bp.npz')));x,ps,pa=prep(c,tc);pr,att=learner.predict(np.clip((x-w['mu'])/w['sd'],-6,6).astype(np.float32),ps,pa,.5)
  lv=decode_heads(pr,att,F['duration'],3,.65,False);tv=tc_events(tc,raw,F['duration']);events=[dict(v,source='fixed')for v in base]+bp_variants(B[c],tc)+tv+[dict(v,source='learned')for v in lv];events=[v for v in events if 0<=v['onset_us']/1e6<44.8 and v['offset_us']>v['onset_us'] and 40<=v['midi']<=84]
  groups=pool_groups(events);flat,X=group_features(groups,raw,tc,B[c]);z=.5*positional_scores(flat,softmax(ps),'early')+.5*positional_scores(flat,pr,'sustain');q=validity_predict(X,qm);ev,_=choose(*build_options(groups,q,z,3),.55,1.,'greedy')
  y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);prior=z[[e['_idx']for e in ev]]
  postscore=scores_for_events(ev,y,bank[p])[0];post,pp=solve_graph(ev,prior+20*postscore,np.ones(len(ev)),margin=.5,allow_drop=False,allow_trim=False)
  assert pp['optimal'] and event_signature(post)==event_signature(ev)
  evidence,stats=pool_evidence(groups,q,y,bank[p])
  # Two-pass refinement: use the reliable selected attack mixture to inform
  # all competing variants of its group, while the graph is still free to
  # change onset/position or choose another group.
  anchored=dict(mix=evidence['mix'].copy(),gain=evidence['gain'].copy(),anchor=np.zeros(len(flat)),position=np.zeros_like(z))
  group_by_index={e['_idx']:g for g in groups for e in g}
  for i,(e,pp0) in enumerate(zip(ev,post)):
   for v0 in group_by_index[e['_idx']]:
    k=v0['_idx'];anchored['mix'][k]=postscore[i];anchored['position'][k,pp0['position'][0]-1]=1.
   anchored['anchor'][e['_idx']]=1.
  sets[c]=dict(groups=groups,q=q,z=z,base=ev,post=post,evidence={'personal':evidence,'anchored':anchored},ref=load_labels(c)[0],duration=F['duration'],opts={},stats=stats)
  if p=='P2':
   sets[c]['evidence']['wrong']=pool_evidence(groups,q,y,bank['P1'])[0];sets[c]['evidence']['shuffle']=pool_evidence(groups,q,y,shuffled(bank['P2']))[0]
  print('DATA',c,len(groups),len(flat),len(ev),stats,flush=True)
 def evaluate(player,arm,detail=False):
  method,evid,mode,weight,bonus,threshold=arm;cs=[c for c in sets if meta[c]==player];pred={};info=Counter()
  for c in cs:
   v=sets[c]
   if method in ['base','post']:p=v[method];z0=dict(optimal=True,selected=len(p),options=0,groups=0,edges=0)
   else:
    key=(evid,mode,weight,bonus)
    if key not in v['opts']:
     if evid=='none':score=v['z'];q=v['q']
     else:
      e=v['evidence'][evid];score=v['z']+weight*e[mode];q=v['q']+bonus*(e['gain']-.05)
      if evid=='anchored':
       score+=.5*e['position'];q=v['q']+bonus*e['anchor']
     v['opts'][key]=build_options(v['groups'],q,score,3)
    p,z0=choose(*v['opts'][key],threshold,1.,method)
   pred[c]=p;info.update(z0);info['clips']+=1
  out={'exact50':aggregate([dense_events(pred[c],sets[c]['ref'],.05,True)for c in cs]),'pitch50':aggregate([dense_events(pred[c],sets[c]['ref'],.05,False)for c in cs]),'exact100':aggregate([dense_events(pred[c],sets[c]['ref'],.1,True)for c in cs]),'info':dict(info)}
  if detail:
   out['frame']=aggregate([frame_metric(pred[c],sets[c]['ref'],sets[c]['duration'])for c in cs]);out['per_clip']={c:aggregate([dense_events(pred[c],sets[c]['ref'],.05,True)])for c in cs}
  return out
 a0=('base','none','mix',0.,0.,.55);a1=('post','personal','mix',20.,0.,.55);db=evaluate('P1',a0);dp=evaluate('P1',a1)
 arms=[('greedy','none','mix',0.,0.,t)for t in [.4,.55,.7]]
 arms +=[('greedy','personal','mix',w,b,t)for w in [5.,20.,40.]for b in [0.,6.]for t in [.45,.55]]
 arms +=[('greedy','personal','residual',w,b,.55)for w in [5.,20.,40.]for b in [0.,6.]]
 arms += [('greedy','anchored','mix',w,b,.55)for w in [10.,20.,40.]for b in [0.,.5,1.]]
 grid=[]
 def measure(a):
  v=evaluate('P1',a);ok=v['pitch50']['tp']>=.95*db['pitch50']['tp'];return dict(arm=a,dev=v,admissible=bool(ok))
 for a in arms:
  g=measure(a);grid.append(g);print('DEV',a,g['dev']['exact50']['f1'],g['admissible'],flush=True)
 # Exact-solver ablation on the top two personal configurations chosen solely on dev.
 for v in sorted([g for g in grid if g['arm'][1]=='personal'and g['admissible']],key=lambda g:g['dev']['exact50']['f1'],reverse=True)[:2]:
  a=('graph',*v['arm'][1:]);g=measure(a);grid.append(g);print('DEV',a,g['dev']['exact50']['f1'],g['admissible'],flush=True)
 best=max((g for g in grid if g['arm'][1]=='personal'and g['admissible']),key=lambda g:g['dev']['exact50']['f1'],default=None)
 ctl=max((g for g in grid if g['arm'][1]=='none'and g['admissible']),key=lambda g:g['dev']['exact50']['f1'])
 anch=max((g for g in grid if g['arm'][1]=='anchored'and g['admissible']),key=lambda g:g['dev']['exact50']['f1'],default=None)
 if anch:
  aa=('graph',*anch['arm'][1:]);gg=measure(aa);grid.append(gg);print('DEV',aa,gg['dev']['exact50']['f1'],gg['admissible'],flush=True)
  if gg['admissible'] and gg['dev']['exact50']['f1']>anch['dev']['exact50']['f1']:anch=gg
 # Post-calibration is the strong control: keep it unless combined graph wins on dev.
 best_overall=max([v for v in [best,anch]if v is not None],key=lambda v:v['dev']['exact50']['f1']);selected=best_overall['arm']if best_overall['dev']['exact50']['f1']>dp['exact50']['f1'] else a1
 chosen={'base':a0,'post':a1,'selected':selected,'uncalibrated_selected':ctl['arm']}
 if anch:chosen['best_anchored']=anch['arm']
 if best:
  a=best['arm'];chosen['best_integrated']=a;chosen['wrong_control']=(a[0],'wrong',*a[2:]);chosen['shuffle_control']=(a[0],'shuffle',*a[2:])
 out=dict(protocol={'calibration':'30 known isolated notes from own separate scales_A; no test chord or scale Eb labels for inference','context':'before final selection; q>=.35 nearby groups, 65ms, at most 5 other distinct pitches','position':'exact local mixture residual or relaxed nuisance spectral residual','existence':'optional residual gain correction to frozen q; no new musical candidates','anchored':'two-pass alternative: assign actual selected mixture evidence to group alternatives, anchor position prior .5 and optional q anchor offset','selection':'P1 dev exact50, pitch TP >=95% of baseline; compare to post-calibration'},baseline_dev=db,post_dev=dp,grid=grid,selected_arm=selected,results={},stats={p:dict(sum((Counter(v['stats'])for c,v in sets.items()if meta[c]==p),Counter()))for p in ['P1','P2']})
 for n,a in chosen.items():
  v=evaluate('P2',a,True);out['results'][n]=dict(arm=a,test=v);print('TEST',n,a,v['exact50'],v['pitch50'],v['info'],flush=True)
 (P/'calibrated_union_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
