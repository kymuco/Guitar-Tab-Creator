"""Personal guitar spectral calibration. Existing, separate real isolated-note files.
Use spectral templates as numerical analysis; no audio reconstruction or generation.
"""
from candidate_union import *
from graph_release_diagnostic import paired
from scipy.optimize import nnls
import itertools,subprocess
NFFT=8192;WIN=2048;RATE=22050;NB=1859 # 5 kHz
def read_audio(p,limit=None):
 cmd=['ffmpeg','-v','error','-i',str(p)]
 if limit is not None:cmd+=['-t',str(limit)]
 cmd+=['-ac','1','-ar',str(RATE),'-f','f32le','pipe:1']
 return np.frombuffer(subprocess.check_output(cmd),dtype='<f4').copy()
WINDOW=np.hanning(WIN)
def spectrum(y,start):
 l=max(0,int(round(start*RATE)));z=y[l:l+WIN]
 if len(z)<WIN:z=np.pad(z,(0,WIN-len(z)))
 a=np.abs(np.fft.rfft(z*WINDOW,n=NFFT))[:NB];a[:int(45/RATE*NFFT)]=0;return a
def norm(v):return v/max(float(np.linalg.norm(v)),1e-10)
def shift_template(z,semitones):
 r=2**(semitones/12);x=np.arange(len(z));return np.interp(x/r,x,z,left=0.,right=0.)
def pick_anchors(frets,count):
 frets=sorted(set(frets));targets=np.linspace(0,20,count);left=set(frets);out=[]
 for t in targets:
  if not left:break
  f=min(left,key=lambda a:(abs(a-t),a));left.remove(f);out.append(f)
 return sorted(out)
def all_labels(path):
 j=json.loads(path.read_text());out=[]
 for a in j['annotations']:
  if a['namespace']!='note_midi':continue
  s=6-int(a['annotation_metadata']['data_source'])
  for r in a['data']:
   t=float(r['time']);u=t+float(r['duration']);p=int(round(r['value']));f=p-int(TUN[s-1])
   if 0<=f<=22 and u-t>=.14:out.append((t,u,p,s-1,f))
 return sorted(out)
def calibrate(player):
 path=P.parent/'chords/attack_data'/(player+'_scales_A');ref=all_labels(path.with_suffix('.jams'));y=read_audio(path.with_suffix('.wav'));pool=defaultdict(list)
 for i,(t,u,p,s,f) in enumerate(ref):
  # An isolated calibration observation, never from a test chord.
  l=t+.015;r=t+.015+WIN/RATE
  if u<r or any(j!=i and min(r,b)-max(l,a)>.02 for j,(a,b,*_) in enumerate(ref)):continue
  # No cherry picking by downstream score; first clean anchor and full median.
  z=spectrum(y,l)
  if np.linalg.norm(z)<1e-6:continue
  pool[(s,f)].append(norm(z))
 return pool
def make_bank(pool,per_string):
 table={};chosen={}
 for s in range(6):
  fs=sorted(f for k,f in pool if k==s);anchors=fs if per_string==0 else pick_anchors(fs,per_string);chosen[s]=anchors
  assert anchors
  for f in range(23):
   if f in anchors:
    v=norm(np.median(pool[(s,f)],axis=0))if per_string==0 else pool[(s,f)][0]
   else:
    a=min(anchors,key=lambda k:abs(k-f));lo=[k for k in anchors if k<=f];hi=[k for k in anchors if k>=f]
    if lo and hi and lo[-1]!=hi[0]:
     l,r=lo[-1],hi[0];z=(f-l)/(r-l)
     x=norm(np.median(pool[(s,l)],0)) if per_string==0 else pool[(s,l)][0];y=norm(np.median(pool[(s,r)],0))if per_string==0 else pool[(s,r)][0]
     v=(1-z)*norm(shift_template(x,f-l))+z*norm(shift_template(y,f-r))
    else:
     x=norm(np.median(pool[(s,a)],0))if per_string==0 else pool[(s,a)][0];v=shift_template(x,f-a)
   table[(s,f)]=norm(v)
 return table,chosen
def shuffled(bank):
 # Same pitch, wrong string/fret identity. Cyclic permutation; not new audio.
 out=dict(bank)
 for p in range(40,85):
  cs=[(int(s),int(p-TUN[s]))for s in valid_strings(p)]
  if len(cs)>1:
   for i,k in enumerate(cs):out[k]=bank[cs[(i+1)%len(cs)]]
 return out
def fit_costs(y,D,choices,strings):
 # Enumerate unique-string combinations; compare normalized spectrum residual.
 costs=[np.full(len(c),np.inf)for c in choices];combos=0
 y=norm(y);D=np.asarray(D,dtype=float);gram=D.T@D;cross=D.T@y
 for opts in itertools.product(*(range(len(c))for c in choices)):
  ss=[strings[k][j]for k,j in enumerate(opts)]
  if len(set(ss))!=len(ss):continue
  ids=[choices[k][j]for k,j in enumerate(opts)];G=gram[np.ix_(ids,ids)];h=cross[ids]
  # Equivalent small NNLS after Cholesky; ridge only stabilizes collinear spectra.
  L=np.linalg.cholesky(G+np.eye(len(ids))*1e-7);a,_=nnls(L.T,np.linalg.solve(L,h));v=max(0.,1-2*h@a+a@G@a);combos+=1
  for k,j in enumerate(opts):costs[k][j]=min(costs[k][j],v)
 if combos==0:return [np.zeros(len(c))for c in choices]
 for a in costs:
  finite=np.isfinite(a)
  if finite.any():a[~finite]=max(a[finite])+0.25
  else:a[:]=0
 return costs
def scores_for_events(events,y,bank):
 n=len(events);out=np.full((n,6),-1e6);i=0;info=Counter()
 while i<n:
  j=i+1
  while j<n and events[j]['onset_us']-events[i]['onset_us']<=65000:j+=1
  ids=list(range(i,j));i=j;group=[events[k]for k in ids];info['groups']+=1
  # Use a real window immediately after the latest attack in the group.
  t=max(e['onset_us']for e in group)/1e6;obs=spectrum(y,t+.015)
  if len(group)>6 or np.linalg.norm(obs)<1e-8:
   for k,e in zip(ids,group):out[k,valid_strings(e['midi'])]=0
   info['fallback']+=1;continue
  templates=[];choices=[];strings=[]
  for e in group:
   cs=valid_strings(e['midi']);strings.append(cs);choices.append(list(range(len(templates),len(templates)+len(cs))))
   templates.extend([bank[(int(s),int(e['midi']-TUN[s]))]for s in cs])
  D=np.stack(templates,axis=1);cost=fit_costs(obs,D,choices,strings)
  # Margin relative to best complete mixture with that candidate.
  for k,s,a in zip(ids,strings,cost):out[k,s]=-(a-a.min())
  info['notes']+=len(group)
 return out,dict(info)
def run():
 pools={p:calibrate(p)for p in ['P1','P2']};banks={};stats={}
 for p,pool in pools.items():
  stats[p]={'isolated_observations':sum(len(v)for v in pool.values()),'observed_positions':len(pool),'banks':{}}
  for n,mode in [('18',3),('30',5),('full',0)]:
   bank,anchors=make_bank(pool,mode);banks[p,n]=bank;stats[p]['banks'][n]={'anchors':sum(len(v)for v in anchors.values()),'observations':sum(len(pool[s,f])for s,fs in anchors.items()for f in fs)if mode==0 else sum(len(v)for v in anchors.values())}
 print('CALIBRATION',stats,flush=True)
 G=json.loads((P.parent/'chords/attack_manifest.json').read_text());B=json.loads((D/'events.json').read_text());meta={'gt_'+c:c[:2]for c in G if not c.endswith('scales_A')}
 w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));sets={};fixed=(1.2,.5,.7,.7,1.8,4,.65)
 for c,p in meta.items():
  tc=np.load(D/(c+'_tc.npy'));F=features(c,tc,[]);base=extract(F,states(F,fixed),fixed);raw=dict(np.load(D/(c+'_bp.npz')));x,ps,pa=prep(c,tc);pr,att=learner.predict(np.clip((x-w['mu'])/w['sd'],-6,6).astype(np.float32),ps,pa,.5)
  lv=decode_heads(pr,att,F['duration'],3,.65,False);tv=tc_events(tc,raw,F['duration']);events=[dict(v,source='fixed')for v in base]+bp_variants(B[c],tc)+tv+[dict(v,source='learned')for v in lv];events=[v for v in events if 0<=v['onset_us']/1e6<44.8 and v['offset_us']>v['onset_us'] and 40<=v['midi']<=84]
  groups=pool_groups(events);flat,X=group_features(groups,raw,tc,B[c]);z=.5*positional_scores(flat,softmax(ps),'early')+.5*positional_scores(flat,pr,'sustain');q=validity_predict(X,qm);ev,_=choose(*build_options(groups,q,z,3),.55,1.,'greedy');prior=z[[e['_idx']for e in ev]]
  y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);sets[c]=dict(events=ev,prior=prior,ref=load_labels(c)[0],duration=F['duration'],graph=build_graph(ev,False),evidence={})
  for n in ['18','30','full']:
   a,info=scores_for_events(ev,y,banks[p,n]);sets[c]['evidence'][n]=a
  # Controls evaluate only on held-out P2; tune no parameter using these.
  if p=='P2':
   for n in ['18','30','full']:
    sets[c]['evidence']['wrong_'+n]=scores_for_events(ev,y,banks['P1',n])[0]
    sets[c]['evidence']['shuf_'+n]=scores_for_events(ev,y,shuffled(banks['P2',n]))[0]
  print('DATA',c,len(ev),len(sets[c]['ref']),info,flush=True)
 def evaluate(player,arm,detail=False):
  n,weight,margin=arm;cs=[c for c in sets if meta[c]==player];pred={};info=Counter()
  for c in cs:
   v=sets[c];ev=v['events']
   if n=='base':p=ev;z={'moved':0,'optimal':True}
   else:p,z=solve_graph(ev,v['prior']+weight*v['evidence'][n],np.ones(len(ev)),margin=margin,allow_drop=False,allow_trim=False,graph=v['graph'])
   assert event_signature(p)==event_signature(ev);pred[c]=p;info.update({k:z[k]for k in ['moved','optimal']})
  ret={'exact50':aggregate([dense_events(pred[c],sets[c]['ref'],.05,True)for c in cs]),'pitch50':aggregate([dense_events(pred[c],sets[c]['ref'],.05,False)for c in cs]),'exact100':aggregate([dense_events(pred[c],sets[c]['ref'],.1,True)for c in cs]),'info':dict(info)}
  if detail:ret['frame']=aggregate([frame_metric(pred[c],sets[c]['ref'],sets[c]['duration'])for c in cs]);ret['per_clip']={c:aggregate([dense_events(pred[c],sets[c]['ref'],.05,True)])for c in cs}
  return ret
 a0=('base',0.,0.);db=evaluate('P1',a0);grid=[]
 for arm in [(n,w,m)for n in ['18','30','full']for w in [2.,5.,10.,20.,40.]for m in [0.,.5]]:
  v=evaluate('P1',arm);grid.append(dict(arm=arm,dev=v));print('DEV',arm,v['exact50']['f1'],v['info']['moved'],flush=True)
 best=max(grid,key=lambda g:g['dev']['exact50']['f1']);selected=best['arm']if best['dev']['exact50']['f1']>db['exact50']['f1']else a0
 chosen={'base':a0,'selected':selected}
 for n in ['18','30','full']:
  g=max((g for g in grid if g['arm'][0]==n),key=lambda v:v['dev']['exact50']['f1']);chosen[n]=g['arm']
 n,w,m=best['arm'];chosen['18_same_weight']=('18',w,m);chosen['full_same_weight']=('full',w,m);chosen['wrong_control']=('wrong_'+n,w,m);chosen['shuffled_control']=('shuf_'+n,w,m)
 out=dict(protocol={'calibration':'each player own scales_A only, complete calibration track excluded from dev and test','development':'6 other P1 clips; some used to train prior model; P2 all other 6 held out','test':'same frozen previous union greedy attacks','selection':'P1 exact F1; no-op unless improves','score':'min NNLS mixture reconstruction residual for candidate, sum prior'},calibration=stats,baseline_dev=db,grid=grid,selected_arm=selected,results={})
 for k,arm in chosen.items():
  v=evaluate('P2',arm,True);out['results'][k]=dict(arm=arm,test=v);print('TEST',k,arm,v['exact50'],v['info'],flush=True)
 diag=Counter()
 for c,v in sets.items():
  if meta[c]!='P2':continue
  pair=paired(v['events'],v['ref'])
  for i,j in pair.items():
   s=v['ref'][j][3]-1;midi=v['events'][i]['midi'];cs=valid_strings(midi);diag['matched']+=1
   for n,a in [('prior',v['prior'])]+[(k,v['evidence'][k])for k in ['18','30','full','wrong_full','shuf_full']]:
    order=sorted(cs,key=lambda k:-a[i,k]);diag[n+'_top1']+=int(s==order[0]);diag[n+'_top2']+=int(s in order[:2])
 out['conditional_diag']=dict(diag);print('DIAG',out['conditional_diag'],flush=True);(P/'personal_calibration_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
