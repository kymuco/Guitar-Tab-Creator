"""Research: preserve all acoustic attack times/pitches/durations; re-rank string/fret only.
No audio output, no reference information in assignment. Dev selects the margin and state source.
"""
from learned_temporal_scaled import *
import time

def event_signature(events):
 return [(int(e['midi']),int(e['onset_us']),int(e['offset_us'])) for e in events]

def overlap_matrix(events):
 t=np.array([e['onset_us'] for e in events],np.int64);u=np.array([e['offset_us'] for e in events],np.int64)
 v=(np.minimum(u[:,None],u[None,:])-np.maximum(t[:,None],t[None,:])>30000)|(np.abs(t[:,None]-t[None,:])<25000)
 np.fill_diagonal(v,False);return v

def valid_strings(midi):
 return np.flatnonzero((midi-TUN>=0)&(midi-TUN<=22))

def positional_scores(events,probs,window='early',shift=0.):
 out=np.full((len(events),6),-1e6,np.float32);n=len(probs)
 for i,e in enumerate(events):
  t=e['onset_us']/1e6+shift;u=e['offset_us']/1e6+shift
  if window=='early':lo=t-.023;hi=min(u+.025,t+.140)
  else:lo=t+min(.050,max(0,(u-t)/4));hi=min(u,t+.50)
  a=max(0,min(n-1,int(round(lo/H))));b=max(a+1,min(n,int(np.ceil(hi/H))))
  m=int(e['midi'])
  for k in valid_strings(m):
   f=m-int(TUN[k]);out[i,k]=np.log(max(float(probs[a:b,k,f+1].mean()),.003))
 return out

def replace_positions(events,scores,margin=.7,guard=True,swap=False,ov=None):
 if not events:return []
 N=len(events);base=np.array([int(e['position'][0])-1 for e in events]);cur=base.copy();midi=np.array([e['midi']for e in events],int)
 obj=np.asarray(scores,dtype=float).copy();valid=(midi[:,None]-TUN[None,:]>=0)&(midi[:,None]-TUN[None,:]<=22);obj[~valid]=-1e6
 # Changing from a known state costs a fixed log-evidence margin.
 obj-=margin*(np.arange(6)[None,:]!=base[:,None])
 ov=overlap_matrix(events) if ov is None else ov
 for _ in range(2):
  order=np.argsort(-(obj.max(axis=1)-obj[np.arange(N),cur]),kind='stable')
  for i in order:
   for k in np.argsort(-obj[i],kind='stable'):
    if obj[i,k]<=obj[i,cur[i]]+1e-8:break
    if not valid[i,k]:continue
    blocked=np.flatnonzero(ov[i]&(cur==k)) if guard else np.empty(0,dtype=int)
    if len(blocked)==0:cur[i]=k;break
    if not swap or len(blocked)!=1:continue
    j=int(blocked[0]);l=int(cur[i])
    if not valid[j,l]:continue
    if obj[i,k]+obj[j,l]<=obj[i,l]+obj[j,k]+1e-8:continue
    other=ov[j]&(cur==l);other[i]=False
    if other.any():continue
    cur[i]=k;cur[j]=l;break
 out=[]
 for i,e in enumerate(events):
  k=int(cur[i]);m=int(midi[i]);p=(k+1,m-int(TUN[k]));out.append(dict(e,position=p,alternatives=[(int(s+1),int(m-TUN[s]))for s in valid_strings(m)]))
 assert event_signature(events)==event_signature(out)
 return out

def collision_pairs(events,ov):
 if not events:return set()
 s=np.array([e['position'][0]for e in events]);return set(zip(*np.where(np.triu(ov&(s[:,None]==s[None,:]),1))))

def macro(m):return np.mean([m[d]['exact50']['f1']for d in ['gs','gt']])
def countcomp(base,new,ref):
 # Match by pitch and attack time ONLY, independent of candidate positions. Individual attribution diagnostic.
 from collections import defaultdict
 aa=defaultdict(list);bb=defaultdict(list)
 for i,e in enumerate(base):
  if 0<=e['onset_us']/1e6<44.8:aa[e['midi']].append(i)
 for j,(t,u,p,s,f) in enumerate(ref):bb[p].append(j)
 ans=Counter()
 for p,ii in aa.items():
  jj=bb[p]
  if not jj:continue
  C=np.full((len(ii),len(jj)+len(ii)),100.);C[:,:len(jj)]=1000.
  for x,i in enumerate(ii):
   for y,j in enumerate(jj):
    d=abs(base[i]['onset_us']/1e6-ref[j][0])
    if d<=.05:C[x,y]=d
  for x,y in zip(*linear_sum_assignment(C)):
   if y>=len(jj)or C[x,y]>.05:continue
   i=ii[x];j=jj[y];r=tuple(ref[j][3:5]);a=tuple(base[i]['position'])==r;b=tuple(new[i]['position'])==r
   ans['matched']+=1;ans['repair']+=int(not a and b);ans['regress']+=int(a and not b);ans['both_correct']+=int(a and b);ans['both_wrong']+=int(not a and not b)
 return dict(ans)

def positional_diagnostic(events,ref,score,ov):
 # Pair by MIDI and attack time; never use true position for assignment.
 from collections import defaultdict
 aa=defaultdict(list);bb=defaultdict(list)
 for i,e in enumerate(events):
  if 0<=e['onset_us']/1e6<44.8:aa[e['midi']].append(i)
 for j,(t,u,p,s,f) in enumerate(ref):bb[p].append(j)
 current=np.array([e['position'][0]-1 for e in events],int);ans=Counter();pairs={}
 for p,ii in aa.items():
  jj=bb[p]
  if not jj:continue
  C=np.full((len(ii),len(jj)+len(ii)),100.);C[:,:len(jj)]=1000.
  for x,i in enumerate(ii):
   for y,j in enumerate(jj):
    d=abs(events[i]['onset_us']/1e6-ref[j][0])
    if d<=.05:C[x,y]=d
  for x,y in zip(*linear_sum_assignment(C)):
   if y>=len(jj)or C[x,y]>.05:continue
   pairs[ii[x]]=jj[y]
 for i,j in pairs.items():
  p=int(ref[j][2]);k=int(ref[j][3])-1;l=int(current[i]);r=score[i];cand=valid_strings(p);rank=1+int((r[cand]>r[k]+1e-8).sum())
  correct=tuple(events[i]['position'])==tuple(ref[j][3:5]);key='correct' if correct else 'wrong';ans[key]+=1
  ans[key+'_top1']+=int(rank==1);ans[key+'_top2']+=int(rank<=2)
  ans[key+'_true_beats_fixed']+=int(r[k]>r[l]+1e-8)
  if not correct:
   blockers=np.flatnonzero(ov[i]&(current==k));blocked=len(blockers)>0;ans['wrong_target_blocked']+=int(blocked)
   ans['wrong_true_beats_fixed_free']+=int(r[k]>r[l]+1e-8 and not blocked)
   if blocked:
    cats=set();a,b=ref[j][:2]
    for h in blockers:
     if h not in pairs:cats.add('unmatched')
     else:
      rr=ref[pairs[h]]
      if rr[3]-1!=k:cats.add('other_position')
      elif min(b,rr[1])-max(a,rr[0])<=.030 and abs(a-rr[0])>=.025:cats.add('duration_or_timing')
      else:cats.add('reference_overlap')
    for cat in cats:ans['blocked_has_'+cat]+=1
    if cats=={'unmatched'}:ans['blocked_only_unmatched']+=1
    if 'reference_overlap' not in cats:ans['blocked_no_reference_overlap']+=1
  else:ans['correct_other_beats_fixed']+=int(np.max(r[cand])>r[l]+1e-8)
 return dict(ans)

def run():
 G=json.loads((P.parent/'guitarset/state_manifest.json').read_text());GT=json.loads((P.parent/'chords/attack_manifest.json').read_text());meta={}
 for c,r in G.items():
  if r['split']!='train':meta['gs_'+c]=('gs',r['split'],r['player'])
 for c in GT:
  if c.startswith('P2'):meta['gt_'+c]=('gt','test','P2')
  elif c.endswith('chords_Set2_min') or c.endswith('scales_A'):meta['gt_'+c]=('gt','dev','P1')
 names=['gs_dense_only','gs_plus_weak_gt','gs_plus_dense_gt','pooled_state_only']
 models={}
 for n in names:
  w=dict(np.load(P/(n+'_scaled_weights.npz')));m=MultiTask(len(w['mu']));m.w={k:w[k]for k in m.w};models[n]=(m,w['mu'],w['sd'])
 refs={};base={};dur={};scores={};ovs={};post={};fixed=(1.2,.5,.7,.7,1.8,4,.65)
 for c in meta:
  tc=np.load(D/(c+'_tc.npy'));F=features(c,tc,[]);base[c]=extract(F,states(F,fixed),fixed);refs[c]=load_labels(c)[0];dur[c]=F['duration'];ovs[c]=overlap_matrix(base[c]);x,ps,pa=prep(c,tc)
  pp={'raw_prior':softmax(ps)}
  for n,(m,mu,sd) in models.items():pp[n]=m.predict(np.clip((x-mu)/sd,-6,6).astype(np.float32),ps,pa,1.)[0]
  for n,p in pp.items():
   for win in ['early','sustain']:
    scores[(c,n,win)]=positional_scores(base[c],p,win)
    scores[(c,n,win,'shift')]=positional_scores(base[c],p,win,1.5)
  print('data',c,len(base[c]),len(refs[c]),flush=True)
 def eval_(arm,split,detail=False,shift=False):
  out={};n,win,margin,swap=arm if arm else (None,None,0,False)
  for d in ['gs','gt']:
   clips=[c for c in meta if meta[c][:2]==(d,split)];z={};pred={}
   for c in clips:
    v=base[c] if arm is None else replace_positions(base[c],scores[(c,n,win,'shift') if shift else (c,n,win)],margin,True,swap,ovs[c]);pred[c]=v;assert event_signature(v)==event_signature(base[c]);assert not collision_pairs(v,ovs[c])-collision_pairs(base[c],ovs[c])
   z['exact50']=aggregate([dense_events(pred[c],refs[c],.05,True)for c in clips]);z['exact100']=aggregate([dense_events(pred[c],refs[c],.1,True)for c in clips]);z['pitch50']=aggregate([dense_events(pred[c],refs[c],.05,False)for c in clips])
   z['changes']=sum(sum(a['position']!=b['position'] for a,b in zip(base[c],pred[c]))for c in clips)
   if detail:
    z['frame']=aggregate([frame_metric(pred[c],refs[c],dur[c])for c in clips]);z['attribution']=dict(sum((Counter(countcomp(base[c],pred[c],refs[c]))for c in clips),Counter()));z['per_clip']={c:aggregate([dense_events(pred[c],refs[c],.05,True)])for c in clips}
   out[d]=z
  return out
 baseline_dev=eval_(None,'dev');baseline_test=eval_(None,'test',True)
 # Universal and source-specific dev selection. No parameters selected on test.
 arms=[(n,w,m,s)for n in ['raw_prior']+names for w in ['early','sustain'] for m in [0.,.7,1.4,2.3] for s in [False,True]]
 grid=[]
 for a in arms:
  v=eval_(a,'dev');grid.append((float(macro(v)),a,v))
  print('dev',a,round(macro(v),5),v['gs']['changes'],v['gt']['changes'],flush=True)
 best=max(grid,key=lambda q:(q[0],-sum(q[2][d]['changes']for d in ['gs','gt'])))
 b_learn=max((q for q in grid if q[1][0]!='raw_prior'),key=lambda q:q[0]);b_raw=max((q for q in grid if q[1][0]=='raw_prior'),key=lambda q:q[0])
 selected=best[1] if best[0]>macro(baseline_dev) else None
 out={'protocol':{'same_events':True,'dev_grid_count':len(grid),'guard':'no new same-string overlap >30ms or attacks within 25ms','selection':'macro exact50 dev, no-op unless improves','shift_control_seconds':1.5},'baseline_dev':baseline_dev,'baseline_test':baseline_test,'dev_grid':grid,'selected_arm':selected,'best_learned_dev':b_learn,'best_raw_dev':b_raw,'results':{}}
 for label,a in [('selected',selected),('best_learned',b_learn[1]),('best_raw',b_raw[1]),('best_any',best[1])]:
  out['results'][label]={'arm':a,'test':eval_(a,'test',True)}
 out['results']['shifted_learned']={'arm':b_learn[1],'test':eval_(b_learn[1],'test',True,True)}
 active=max((q for q in grid if q[1][0]!='raw_prior' and sum(q[2][d]['changes']for d in ['gs','gt'])>0),key=lambda q:q[0])
 out['results']['best_active_learned']={'arm':active[1],'dev':active[2],'test':eval_(active[1],'test',True)}
 out['score_diagnostic']={}
 for split in ['dev','test']:
  out['score_diagnostic'][split]={}
  for n in ['raw_prior']+names:
   for win in ['early','sustain']:
    out['score_diagnostic'][split][n+':'+win]={d:dict(sum((Counter(positional_diagnostic(base[c],refs[c],scores[(c,n,win)],ovs[c]))for c in meta if meta[c][:2]==(d,split)),Counter()))for d in ['gs','gt']}

 for k,r in out['results'].items():
  print('TEST',k,r['arm'],[(d,r['test'][d]['exact50']['f1'],r['test'][d]['frame']['f1'],r['test'][d]['changes'])for d in ['gs','gt']],flush=True)
 print('BASE',macro(baseline_dev),[(d,baseline_test[d]['exact50']['f1'])for d in ['gs','gt']],flush=True)
 (P/'frozen_attack_hybrid_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
