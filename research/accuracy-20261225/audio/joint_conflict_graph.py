"""Joint event existence, duration, and string/fret choice; no audio generation.
Events are existing acoustic candidates. Drop choices remain available for manual review.
"""
from frozen_attack_hybrid import *
from scipy.optimize import milp, Bounds, LinearConstraint, minimize
from scipy.sparse import coo_matrix
from scipy.stats import rankdata

def conflict(t,u,v,w):
 return min(u,w)-max(t,v)>30000 or abs(t-v)<25000

def build_graph(events,allow_trim):
 n=len(events);opts=[];per=[[] for _ in events];t=np.array([e['onset_us']for e in events]);u=np.array([e['offset_us']for e in events])
 for i,e in enumerate(events):
  midi=e['midi'];ends=[int(u[i])]
  if allow_trim:
   cuts=np.unique(t[(t>=t[i]+75000)&(t<u[i]-30000)])
   if len(cuts)>3:cuts=cuts[[0,len(cuts)//2,-1]]
   ends+=list(map(int,cuts))
  for k in valid_strings(midi):
   for end in ends:
    index=len(opts);opts.append((i,int(k),end));per[i].append(index)
 rows=[];cols=[];nrow=0
 for p in per:
  rows.extend([nrow]*len(p));cols.extend(p);nrow+=1
 # Exclusion clauses: each pair has at most one selected alternative.
 exclusions=0
 for i in range(n):
  for j in range(i+1,n):
   if t[j]>u[i]+25000:break
   if not conflict(t[i],u[i],t[j],u[j]):continue
   s0=events[i]['position'][0]-1;s1=events[j]['position'][0]-1
   for a in per[i]:
    _,k,end=opts[a]
    for b in per[j]:
     _,l,end2=opts[b]
     if k!=l or not conflict(t[i],end,t[j],end2):continue
     # Preserve feasibility of the observed baseline, even if it had a conflict.
     # A conflict that already existed on the same string is not a new conflict.
     if k==s0==s1:continue
     rows.extend([nrow,nrow]);cols.extend([a,b]);nrow+=1;exclusions+=1
 A=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(nrow,len(opts))).tocsc()
 return opts,per,A,exclusions

def solve_graph(events,scores,keep,margin=.7,allow_drop=True,allow_trim=False,posterior=None,graph=None):
 n=len(events)
 if not n:return [],dict(removed=0,moved=0,trimmed=0,optimal=True,held_indices=[],variables=0,exclusions=0)
 opts,per,A,exclusions=build_graph(events,allow_trim) if graph is None else graph
 cost=np.empty(len(opts))
 for i,e in enumerate(events):
  base=e['position'][0]-1;valid=valid_strings(e['midi']);z=np.array(scores[i],float)-margin*(np.arange(6)!=base);mx=max(z[valid])
  for j in per[i]:
   _,s,end=opts[j];trim=0.
   if end!=e['offset_us']:
    fraction=(e['offset_us']-end)/max(1,e['offset_us']-e['onset_us']);support=0.
    if posterior is not None:
     a=max(0,int(round(end/1e6/H)));b=min(len(posterior),int(np.ceil(e['offset_us']/1e6/H)));f=e['midi']-int(TUN[s])
     if b>a:support=float(posterior[a:b,s,f+1].mean())
    trim=.20+.60*fraction+.80*support
   cost[j]=-(float(keep[i])+z[s]-mx-trim) if allow_drop else -(z[s]-mx-trim)
 # Event sum <= 1 when suppression is allowed; exactly one when it isn't.
 lo=np.full(A.shape[0],-np.inf);lo[:n]=0 if allow_drop else 1
 res=milp(cost,integrality=np.ones(len(opts)),bounds=Bounds(0,1),constraints=LinearConstraint(A,lo,np.ones(A.shape[0])),options={'time_limit':3.,'mip_rel_gap':0.0})
 if not res.success or res.x is None:
  # Conservative no-op on solver failure (not a successful optimization).
  return list(events),dict(removed=0,moved=0,trimmed=0,optimal=False,held_indices=[],variables=len(opts),exclusions=exclusions,status=int(res.status))
 ix={opts[j][0]:j for j in np.flatnonzero(res.x>.5)};out=[];held=[];moved=trimmed=0
 for i,e in enumerate(events):
  if i not in ix:held.append(i);continue
  _,s,end=opts[ix[i]];pos=(s+1,int(e['midi']-TUN[s]));moved+=int(pos!=tuple(e['position']));trimmed+=int(end!=e['offset_us'])
  out.append(dict(e,position=pos,offset_us=end,alternatives=[(int(k+1),int(e['midi']-TUN[k]))for k in valid_strings(e['midi'])]))
 # Independent verification of selected solution.
 assert len(out)+len(held)==n
 before=collision_pairs(events,overlap_matrix(events));oldids=[i for i in range(n)if i in ix]
 after={(oldids[a],oldids[b])for a,b in collision_pairs(out,overlap_matrix(out))}
 assert not after-before
 for e,i in zip(out,oldids):
  assert e['onset_us']==events[i]['onset_us'] and e['midi']==events[i]['midi'] and e['offset_us']<=events[i]['offset_us']
 return out,dict(removed=len(held),moved=moved,trimmed=trimmed,optimal=True,held_indices=held,variables=len(opts),exclusions=exclusions)

def label_pitch(events,ref):
 from collections import defaultdict
 a=defaultdict(list);b=defaultdict(list)
 for i,e in enumerate(events):
  if 0<=e['onset_us']/1e6<44.8:a[e['midi']].append(i)
 for j,r in enumerate(ref):b[r[2]].append(j)
 y=np.zeros(len(events),float);mask=np.array([e['onset_us']/1e6<44.8 for e in events])
 for p,ii in a.items():
  jj=b[p]
  if not jj:continue
  C=np.full((len(ii),len(jj)+len(ii)),100.);C[:,:len(jj)]=1000
  for k,i in enumerate(ii):
   for l,j in enumerate(jj):
    d=abs(events[i]['onset_us']/1e6-ref[j][0])
    if d<=.05:C[k,l]=d
  for k,l in zip(*linear_sum_assignment(C)):
   if l<len(jj)and C[k,l]<=.05:y[ii[k]]=1
 return y,mask

def raw_features(events,raw,tc,bp_events):
 bt=raw['times'];note=raw['note'];on=raw['onset'];out=[];ts=np.arange(len(tc))*H;bp={k:[e for e in v] for k,v in bp_events.items()}
 for i,e in enumerate(events):
  t=e['onset_us']/1e6;u=e['offset_us']/1e6;p=e['midi'];k=p-21;pos=e['position'];s,f=pos
  def window(a,b):
   l=max(0,min(len(bt)-1,np.searchsorted(bt,a)));r=max(l+1,min(len(bt),np.searchsorted(bt,b,'right')));return slice(l,r)
  w=window(t-.04,t+.06);w0=window(t-.17,t-.05);ws=window(t,min(u,t+.35));z=on[w,k]
  ca=valid_strings(p);a=max(0,min(len(tc)-1,int(round((t-.02)/H))));b=max(a+1,min(len(tc),int(np.ceil((min(u+.025,t+.14))/H))))
  own=float(tc[a:b,s-1,f+1].mean()) if f<20 else 0.
  cval=[float(tc[a:b,x,p-int(TUN[x])+1].mean()) if p-int(TUN[x])<20 else .004 for x in ca]
  vec=[np.log(max(u-t,.04)),float(z.max()),float(z.mean()),float(note[w,k].max()),float(note[ws,k].mean()),float(on[w0,k].max()),float(note[w0,k].mean()),own,max(cval),own/max(max(cval),.01)]
  for profile in ['default','short']:
   near=[v for v in bp[profile]if v['midi']==p and abs(v['onset_us']/1e6-t)<=.25]
   if near:
    q=min(near,key=lambda v:abs(v['onset_us']/1e6-t));vec.extend([abs(q['onset_us']/1e6-t),float(q['activation']),float(q['onset_activation'])])
   else:vec.extend([.30,0.,0.])
  close=[v for j,v in enumerate(events) if j!=i and v['midi']==p and abs(v['onset_us']/1e6-t)<.15]
  vec.extend([len(close),min([abs(v['onset_us']/1e6-t)for v in close],default=.2)])
  out.append(vec)
 x=np.asarray(out,dtype=float)
 if not len(x):return np.empty((0,36))
 # Per-track relative rank reduces dependence on global gain and tone.
 rank=np.stack([rankdata(x[:,j],method='average')/max(1,len(x)) for j in range(x.shape[1])],axis=1)
 return np.concatenate([x,rank],axis=1)

def train_validity(X,y,dom):
 mu=X.mean(0);sd=np.maximum(X.std(0),.05);Z=np.clip((X-mu)/sd,-6,6);Z=np.column_stack([Z,np.ones(len(Z))]);weights=np.array([.5/np.sum(dom==d)for d in dom])
 def fun(w):
  v=Z@w;loss=np.sum(weights*(np.logaddexp(0,v)-y*v))+.015*np.sum(w[:-1]**2);g=Z.T@(weights*(sigmoid(v)-y));g[:-1]+=.03*w[:-1];return loss,g
 res=minimize(fun,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B');assert res.success,res.message
 return dict(mu=mu,sd=sd,w=res.x)

def validity_predict(X,m):
 Z=np.column_stack([np.clip((X-m['mu'])/m['sd'],-6,6),np.ones(len(X))]);return Z@m['w']

def run():
 G=json.loads((P.parent/'guitarset/state_manifest.json').read_text());GT=json.loads((P.parent/'chords/attack_manifest.json').read_text());B=json.loads((D/'events.json').read_text());meta={}
 for c,r in G.items():meta['gs_'+c]=('gs',r['split'],r['player'])
 for c in GT:meta['gt_'+c]=('gt','test'if c.startswith('P2')else('dev'if c.endswith('chords_Set2_min')or c.endswith('scales_A')else'train'),c[:2])
 w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w}
 sets={};fixed=(1.2,.5,.7,.7,1.8,4,.65)
 for c,(dom,split,player) in meta.items():
  tc=np.load(D/(c+'_tc.npy'));F=features(c,tc,[]);events=extract(F,states(F,fixed),fixed);refs=load_labels(c)[0];raw=dict(np.load(D/(c+'_bp.npz')));X=raw_features(events,raw,tc,B[c]);y,mask=label_pitch(events,refs);sets[c]={'events':events,'refs':refs,'X':X,'y':y,'mask':mask,'duration':F['duration']}
  if split!='train':
   x,ps,pa=prep(c,tc);post=learner.predict(np.clip((x-w['mu'])/w['sd'],-6,6).astype(np.float32),ps,pa,1.)[0];rp=softmax(ps);rs=positional_scores(events,rp,'sustain');ls=positional_scores(events,post,'sustain')
   sets[c].update(scores={'raw':rs,'blend':.5*rs+.5*ls,'learned':ls},post=post,graph={False:build_graph(events,False),True:build_graph(events,True)})
  print('data',c,len(events),int(y.sum()),flush=True)
 train=[c for c,m in meta.items()if m[1]=='train'];X=np.concatenate([sets[c]['X'][sets[c]['mask']]for c in train]);y=np.concatenate([sets[c]['y'][sets[c]['mask']]for c in train]);dom=np.concatenate([np.repeat(meta[c][0],sets[c]['mask'].sum())for c in train]);validity=train_validity(X,y,dom)
 for c in sets:sets[c]['qlog']=validity_predict(sets[c]['X'],validity)
 np.savez_compressed(P/'joint_graph_validity_weights.npz',**validity)
 from scipy.special import logit as logodds
 def evaluate(arm,split,detail=False):
  kind,source,threshold,margin,trim=arm;out={}
  for d in ['gs','gt']:
   cs=[c for c,m in meta.items()if m[:2]==(d,split)];pred={};info=Counter()
   for c in cs:
    v=sets[c];e=v['events'];keep=v['qlog']-float(logodds(threshold))
    if kind=='baseline':p=e;r={'removed':0,'moved':0,'trimmed':0,'optimal':True,'variables':0,'exclusions':0}
    elif kind=='filter':
     p=[a for a,q in zip(e,keep)if q>=0];r={'removed':len(e)-len(p),'moved':0,'trimmed':0,'optimal':True,'variables':0,'exclusions':0}
    else:p,r=solve_graph(e,v['scores'][source],keep,margin,kind=='joint',trim,v['post'],v['graph'][trim])
    pred[c]=p;info.update({k:r[k]for k in ['removed','moved','trimmed','variables','exclusions']});info['optimal']+=int(r['optimal']);info['clips']+=1
   a=aggregate([dense_events(pred[c],sets[c]['refs'],.05,True)for c in cs]);p=aggregate([dense_events(pred[c],sets[c]['refs'],.05,False)for c in cs]);m={'exact50':a,'pitch50':p,'exact100':aggregate([dense_events(pred[c],sets[c]['refs'],.10,True)for c in cs]),'info':dict(info)}
   if detail:
    m['frame']=aggregate([frame_metric(pred[c],sets[c]['refs'],sets[c]['duration'])for c in cs]);m['per_clip']={c:aggregate([dense_events(pred[c],sets[c]['refs'],.05,True)])for c in cs}
   out[d]=m
  return out
 base=('baseline','raw',.5,.7,False);dev_base=evaluate(base,'dev');test_base=evaluate(base,'test',True)
 arms=[('filter','raw',q,.7,False)for q in [.25,.35,.5,.65,.8]]
 arms += [('assign',s,.5,.7,t)for s in ['raw','blend']for t in [False,True]]
 arms += [('joint',s,q,.7,t)for s in ['raw','blend']for q in [.35,.5,.65,.8]for t in [False,True]]
 grid=[]
 for a in arms:
  v=evaluate(a,'dev');ok=all(v[d]['pitch50']['tp']>=.95*dev_base[d]['pitch50']['tp'] for d in ['gs','gt']);grid.append(dict(arm=a,macro=float(macro(v)),admissible=bool(ok),dev=v))
  print('DEV',a,round(macro(v),5),ok,[(d,v[d]['info']['removed'],v[d]['info']['moved'],v[d]['info']['trimmed'])for d in ['gs','gt']],flush=True)
 def choose(kind,gate=True):
  z=[a for a in grid if a['arm'][0]==kind and (a['admissible']or not gate)];return max(z,key=lambda a:a['macro'])if z else None
 eligible=[a for a in grid if a['admissible']];best=max(eligible,key=lambda a:a['macro']);selected=best['arm']if best['macro']>macro(dev_base)else base
 out={'protocol':{'position_sources':['raw','equal mixture raw+learned dense state'],'dev_gate':'pitch TP >=95% of fixed state each domain','solver':'SciPy HiGHS exact MILP, 3s limit and no-op if not optimal','count':len(grid)},'train':{'clips':len(train),'events':len(y),'matched':int(y.sum())},'baseline_dev':dev_base,'baseline_test':test_base,'grid':grid,'selected_arm':selected,'results':{}}
 chosen={'selected':selected}
 for k in ['filter','assign','joint']:
  z=choose(k)
  if z is not None:chosen[k]=z['arm']
 z=choose('joint',False)
 if z is not None:chosen['joint_unrestricted']=z['arm']
 # Matched-filter ablation at the same q threshold as the selected graph.
 if 'joint'in chosen:
  a=chosen['joint'];chosen['same_threshold_filter']=('filter','raw',a[2],.7,False)
 for n,a in chosen.items():
  v=evaluate(a,'test',True);out['results'][n]={'arm':a,'test':v};print('TEST',n,a,[(d,v[d]['exact50']['f1'],v[d]['pitch50']['f1'],v[d]['info'])for d in ['gs','gt']],flush=True)
 print('SEL',selected,'BASE',macro(dev_base),flush=True)
 (P/'joint_conflict_graph_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
