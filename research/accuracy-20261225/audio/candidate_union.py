"""Union of real detector hypotheses and joint selection of attack, duration, position.
The candidate ledger preserves all source hypotheses; optimization considers a bounded subset.
"""
from joint_conflict_graph import *
from scipy.special import logit as logodds
SOURCES=['fixed','default','short','tc','learned']

def pool_groups(events,window=35000):
 groups=[]
 for p in sorted({e['midi']for e in events}):
  seq=sorted([e for e in events if e['midi']==p],key=lambda e:e['onset_us']);i=0
  while i<len(seq):
   j=i+1
   while j<len(seq)and seq[j]['onset_us']-seq[i]['onset_us']<=window:j+=1
   groups.append(seq[i:j]);i=j
 return sorted(groups,key=lambda g:(g[0]['onset_us'],g[0]['midi']))

def tc_events(tc,raw,duration):
 out=[];T=len(tc);state=tc.argmax(-1)
 for s in range(6):
  i=0
  while i<T:
   v=int(state[i,s]);j=i+1
   while j<T and state[j,s]==v:j+=1
   if v>0 and j-i>=3 and tc[i:j,s,v].mean()>=.45:
    f=v-1;m=int(TUN[s])+f
    if m<=84:
     t=i*H;u=min(j*H,duration);bt=raw['times'];a=raw['onset'][:,m-21];pks=find_peaks(a,height=.55,distance=7)[0]
     near=[float(bt[k])for k in pks if abs(bt[k]-t)<=.055];t=min(near,key=lambda x:abs(x-t))if near else t
     cuts=[t]+[float(bt[k])for k in pks if t+.10<=bt[k]<=u-.06];last=cuts[0];keep=[last]
     for q in cuts[1:]:
      if q-last>=.095:keep.append(q);last=q
     for x,y in zip(keep,keep[1:]+[u]):
      if y-x>=.045:out.append(dict(midi=m,onset_us=round(x*1e6),offset_us=round(y*1e6),position=(s+1,f),source='tc'))
   i=j
 return out

def bp_variants(B,tc):
 out=[]
 for k in ['default','short']:
  for e in B[k]:
   p=e['midi']
   if not 40<=p<=84:continue
   cs=[(int(s)+1,p-int(TUN[s]))for s in valid_strings(p)]
   if not cs:continue
   a=tc_scores(tc,e['onset_us']/1e6,cs);pos=cs[int(np.argmax(a))]
   out.append(dict(e,position=pos,source=k))
 return out

def group_matching(groups,refs,tol=.05,score=None,top=None):
 # Oracle diagnostic: one group permits one event. Position-constrained
 # oracle considers only top-K positions of each actual onset variant.
 from collections import defaultdict
 aa=defaultdict(list);bb=defaultdict(list)
 for i,g in enumerate(groups):aa[g[0]['midi']].append(i)
 for j,r in enumerate(refs):bb[r[2]].append(j)
 pairs={};at=0
 for p,ii in aa.items():
  jj=bb[p]
  if not jj:continue
  C=np.full((len(ii),len(jj)+len(ii)),100.);C[:,:len(jj)]=1000.
  for a,i in enumerate(ii):
   for b,j in enumerate(jj):
    t,u,m,s,f=refs[j];d=[]
    for v in groups[i]:
     if score is not None:
      z=score[v['_idx']];cs=valid_strings(p);rank=1+sum(z[k]>z[s-1]+1e-8 for k in cs)
      if rank>top:continue
     d.append(abs(v['onset_us']/1e6-t))
    if d and min(d)<=tol:C[a,b]=min(d)
  for a,b in zip(*linear_sum_assignment(C)):
   if b<len(jj)and C[a,b]<=tol:pairs[ii[a]]=jj[b]
 return pairs

def group_features(groups,raw,tc,B):
 flat=[];extra=[]
 for g in groups:
  present=[int(any(v['source']==s for v in g))for s in SOURCES]
  span=(g[-1]['onset_us']-g[0]['onset_us'])/1e6
  for v in g:
   v['_idx']=len(flat);flat.append(v);extra.append(present+[int(v['source']==s)for s in SOURCES]+[len(g),span,(v['onset_us']-g[0]['onset_us'])/1e6])
 if not flat:return flat,np.zeros((0,49))
 x=raw_features(flat,raw,tc,B);return flat,np.concatenate([x,np.asarray(extra)],axis=1)

def candidate_targets(groups,flat,ref):
 pair=group_matching(groups,ref);y=np.zeros(len(flat));weight=np.zeros(len(flat))
 for i,g in enumerate(groups):
  for v in g:
   j=v['_idx'];weight[j]=1/len(g)
   if i in pair and abs(v['onset_us']/1e6-ref[pair[i]][0])<=.05:y[j]=1
 return y,weight

def train_candidate(X,y,w,dom):
 mu=X.mean(0);sd=np.maximum(X.std(0),.05);Z=np.column_stack([np.clip((X-mu)/sd,-6,6),np.ones(len(X))]);ww=w.copy()
 for d in ['gs','gt']:ww[dom==d]*=.5/ww[dom==d].sum()
 def f(v):
  a=Z@v;l=np.sum(ww*(np.logaddexp(0,a)-y*a))+.012*np.sum(v[:-1]**2);g=Z.T@(ww*(sigmoid(a)-y));g[:-1]+=.024*v[:-1];return l,g
 r=minimize(f,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B');assert r.success
 return dict(mu=mu,sd=sd,w=r.x)

def build_options(groups,q,score,topk=3):
 # Bounded candidate lattice: best 4 validity variants + one fixed variant.
 # All source variants remain in the caller's ledger.
 opts=[];by_group=[];j=0
 for i,g in enumerate(groups):
  idx=[v.get('_idx',j+k) for k,v in enumerate(g)];j+=len(g)
  order=sorted(range(len(g)),key=lambda k:-q[idx[k]])[:4]
  fixed=[k for k in range(len(g))if g[k]['source']=='fixed']
  if fixed and not any(k in fixed for k in order):order.append(max(fixed,key=lambda k:q[idx[k]]))
  ids=[]
  for k in order:
   v=g[k];z=score[idx[k]];cs=valid_strings(v['midi']);rank=sorted(cs,key=lambda a:-z[a])[:topk];base=v['position'][0]-1
   if base in cs and base not in rank and v['source']in ['fixed','tc','learned']:rank.append(base)
   # Position evidence is relative to best string at this attack time.
   m=max(z[cs])
   for s in rank:
    p=(int(s+1),int(v['midi']-TUN[s]));ids.append(len(opts));opts.append((i,dict(v,position=p),float(q[idx[k]]),float(z[s]-m),int(s)))
  by_group.append(ids)
 # Group capacity 1. Same-string interval conflict and near-identical pitch
 # across adjacent groups; allow distinct pitch groups on different strings.
 rows=[];cols=[];edges=[];row=0
 for ids in by_group:rows.extend([row]*len(ids));cols.extend(ids);row+=1
 # options sorted by onset; bounded sweep (each interval can overlap later starts).
 idx=sorted(range(len(opts)),key=lambda a:opts[a][1]['onset_us'])
 for ii,a in enumerate(idx):
  ga,e,_,_,s=opts[a]
  for b in idx[ii+1:]:
   gb,v,_,_,k=opts[b]
   if v['onset_us']>e['offset_us']+25000:break
   if ga==gb:continue
   if (s==k and conflict(e['onset_us'],e['offset_us'],v['onset_us'],v['offset_us'])) or (e['midi']==v['midi'] and abs(e['onset_us']-v['onset_us'])<25000):
    edges.append((a,b));rows.extend([row,row]);cols.extend([a,b]);row+=1
 A=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(row,len(opts))).tocsc()
 return opts,A,edges

def choose(opts,A,edges,threshold=.5,weight=.7,method='graph'):
 if not opts:return [],dict(optimal=True,options=0,groups=0,edges=0,selected=0)
 # Objective balances observed attack validity and relative string evidence.
 val=np.array([q-float(logodds(threshold))+weight*r for g,e,q,r,s in opts]);groups={a[0]for a in opts};adj=defaultdict(set)
 for a,b in edges:adj[a].add(b);adj[b].add(a)
 def greedy():
  seen=set();chosen=set()
  for i in np.argsort(-val,kind='stable'):
   if val[i]<=1e-9:break
   g=opts[i][0]
   if g not in seen and not (adj[i]&chosen):chosen.add(i);seen.add(g)
  return chosen
 optimal=False
 if method=='graph':
  res=milp(-val,integrality=np.ones(len(opts)),bounds=Bounds(0,1),constraints=LinearConstraint(A,-np.inf,1),options={'time_limit':2.,'mip_rel_gap':0.})
  if res.success and res.x is not None:chosen=set(np.flatnonzero(res.x>.5));optimal=True
  else:chosen=greedy()
 else:chosen=greedy();optimal=True
 mask=np.zeros(len(opts));mask[list(chosen)]=1;assert np.max(A@mask,initial=0)<=1+1e-6
 pred=sorted([opts[i][1]for i in chosen],key=lambda v:(v['onset_us'],v['midi'],v['position']))
 return pred,dict(optimal=optimal,options=len(opts),groups=len(groups),edges=len(edges),selected=len(pred))

def run():
 G=json.loads((P.parent/'guitarset/state_manifest.json').read_text());GT=json.loads((P.parent/'chords/attack_manifest.json').read_text());B=json.loads((D/'events.json').read_text());meta={'gs_'+c:('gs',r['split'],r['player'])for c,r in G.items()}
 meta.update({'gt_'+c:('gt','test'if c.startswith('P2')else('dev'if c.endswith('chords_Set2_min')or c.endswith('scales_A')else'train'),c[:2])for c in GT})
 w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};old_valid=dict(np.load(P/'joint_graph_validity_weights.npz'));sets={};fixed=(1.2,.5,.7,.7,1.8,4,.65)
 for c,(dom,split,player) in meta.items():
  tc=np.load(D/(c+'_tc.npy'));F=features(c,tc,[]);base=extract(F,states(F,fixed),fixed);refs=load_labels(c)[0];raw=dict(np.load(D/(c+'_bp.npz')));x,ps,pa=prep(c,tc);pr,att=learner.predict(np.clip((x-w['mu'])/w['sd'],-6,6).astype(np.float32),ps,pa,.5)
  lv=decode_heads(pr,att,F['duration'],3,.65,False);tv=tc_events(tc,raw,F['duration']);events=[dict(v,source='fixed')for v in base]+bp_variants(B[c],tc)+tv+[dict(v,source='learned')for v in lv]
  events=[v for v in events if 0<=v['onset_us']/1e6<44.8 and v['offset_us']>v['onset_us'] and 40<=v['midi']<=84]
  groups=pool_groups(events);flat,X=group_features(groups,raw,tc,B[c]);y,sw=candidate_targets(groups,flat,refs);rp=softmax(ps)
  z=.5*positional_scores(flat,rp,'early')+.5*positional_scores(flat,pr,'sustain')
  oldX=raw_features(base,raw,tc,B[c]);oldq=sigmoid(validity_predict(oldX,old_valid));filtered=[e for e,q in zip(base,oldq)if q>=.35]
  sets[c]=dict(base=base,filtered=filtered,refs=refs,duration=F['duration'],groups=groups,flat=flat,X=X,y=y,sw=sw,score=z)
  print('data',c,len(base),len(flat),len(groups),flush=True)
 train=[c for c,m in meta.items()if m[1]=='train'];X=np.concatenate([sets[c]['X']for c in train]);y=np.concatenate([sets[c]['y']for c in train]);sw=np.concatenate([sets[c]['sw']for c in train]);dom=np.concatenate([np.repeat(meta[c][0],len(sets[c]['y']))for c in train]);m=train_candidate(X,y,sw,dom);np.savez_compressed(P/'candidate_union_validity_weights.npz',**m)
 for c,v in sets.items():
  if meta[c][1]=='train':continue
  q=validity_predict(v['X'],m);v['q']=q;v['options']=build_options(v['groups'],q,v['score'],3)
 def diag(split):
  out={}
  for d in ['gs','gt']:
   z=Counter()
   for c,v in sets.items():
    if meta[c][:2]!=(d,split):continue
    ref=v['refs'];z['ref']+=len(ref);z['variants']+=len(v['flat']);z['groups']+=len(v['groups'])
    for s in SOURCES:
     g=pool_groups([e for e in v['flat']if e['source']==s]);z[s+'_50']+=len(group_matching(g,ref));z[s+'_100']+=len(group_matching(g,ref,.1))
    z['union50']+=len(group_matching(v['groups'],ref));z['union100']+=len(group_matching(v['groups'],ref,.1));z['top2_50']+=len(group_matching(v['groups'],ref,.05,v['score'],2))
    # Option-pruned oracle: actual alternatives surviving shortlist and grouping.
    opt=v['options'][0];by=defaultdict(list)
    for i,e,q,r,s in opt:by[i].append(e)
    z['option_variants']+=len(opt)
    # For exact option oracle use same position explicit, not all possible positions.
    pos_score=np.full((len(opt),6),-1e6);og=[]
    for i,rows in sorted(by.items()):
     gg=[]
     for a in rows:
      b=dict(a,_idx=sum(len(g)for g in og)+len(gg));pos_score[b['_idx'],b['position'][0]-1]=0;gg.append(b)
     og.append(gg)
    z['pruned_exact50']+=len(group_matching(og,ref,.05,pos_score,1))
   out[d]=dict(z)
  return out
 def evaluate(a,split,detail=False):
  method,thr,wt=a;out={}
  for d in ['gs','gt']:
   cs=[c for c in sets if meta[c][:2]==(d,split)];pred={};info=Counter()
   for c in cs:
    v=sets[c]
    if method in ['base','filtered']:p=v['base'if method=='base'else 'filtered'];z=dict(optimal=True,options=0,groups=0,edges=0,selected=len(p))
    else:p,z=choose(*v['options'],thr,wt,method)
    pred[c]=p;info.update(z);info['clips']+=1
   e=aggregate([dense_events(pred[c],sets[c]['refs'],.05,True)for c in cs]);p=aggregate([dense_events(pred[c],sets[c]['refs'],.05,False)for c in cs])
   out[d]=dict(exact50=e,pitch50=p,exact100=aggregate([dense_events(pred[c],sets[c]['refs'],.1,True)for c in cs]),info=dict(info))
   if detail:out[d]['frame']=aggregate([frame_metric(pred[c],sets[c]['refs'],sets[c]['duration'])for c in cs])
  return out
 base=('base',.5,.7);filt=('filtered',.35,.7);db=evaluate(base,'dev');df=evaluate(filt,'dev');grid=[]
 for a in [(method,q,wt)for method in ['greedy','graph']for q in [.25,.4,.55,.7]for wt in [.5,1.]]:
  v=evaluate(a,'dev');ok=all(v[d]['pitch50']['tp']>=.95*db[d]['pitch50']['tp']for d in ['gs','gt']);grid.append(dict(arm=a,macro=float(macro(v)),admissible=bool(ok),dev=v));print('DEV',a,round(macro(v),5),ok,[(d,v[d]['info']['optimal'])for d in ['gs','gt']],flush=True)
 selected=filt;best=max((a for a in grid if a['admissible']),key=lambda a:a['macro'],default=None)
 if best and best['macro']>macro(df):selected=best['arm']
 out=dict(protocol={'group_span_ms':35,'capacity':1,'shortlist':'4 validity-ranked variants + fixed; top3 strings + source string','dev_gate':'95% pitch TP vs fixed in each domain','selection':'macro exact50 dev with prior filtered control'},train={'variants':len(y),'positive_variants':int(y.sum()),'clips':len(train)},oracle_dev=diag('dev'),oracle_test=diag('test'),baseline_dev=db,filtered_dev=df,grid=grid,selected_arm=selected,results={})
 chosen={'base':base,'previous_filter':filt,'selected':selected}
 for method in ['greedy','graph']:
  cand=[a for a in grid if a['arm'][0]==method and a['admissible']]
  if cand:chosen[method]=max(cand,key=lambda a:a['macro'])['arm']
  else:chosen[method+'_unrestricted']=max((a for a in grid if a['arm'][0]==method),key=lambda a:a['macro'])['arm']
 if 'graph'in chosen:chosen['greedy_same_threshold']=('greedy',*chosen['graph'][1:])
 for n,a in chosen.items():
  v=evaluate(a,'test',True);out['results'][n]={'arm':a,'test':v};print('TEST',n,a,[(d,v[d]['exact50']['f1'],v[d]['pitch50']['f1'],v[d]['info'])for d in ['gs','gt']],flush=True)
 print('ORACLE',out['oracle_test'],flush=True);(P/'candidate_union_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
