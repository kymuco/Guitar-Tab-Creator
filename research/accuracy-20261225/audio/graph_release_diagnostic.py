"""Diagnostic only. Reference mapping measures freed conflicts; never used to choose positions."""
from joint_conflict_graph import *
from collections import defaultdict
def paired(e,ref):
 a=defaultdict(list);b=defaultdict(list);pairs={}
 for i,v in enumerate(e):
  if 0<=v['onset_us']/1e6<44.8:a[v['midi']].append(i)
 for j,r in enumerate(ref):b[r[2]].append(j)
 for p,ii in a.items():
  jj=b[p]
  if not jj:continue
  C=np.full((len(ii),len(jj)+len(ii)),100.);C[:,:len(jj)]=1000
  for x,i in enumerate(ii):
   for y,j in enumerate(jj):
    d=abs(e[i]['onset_us']/1e6-ref[j][0])
    if d<=.05:C[x,y]=d
  for x,y in zip(*linear_sum_assignment(C)):
   if y<len(jj) and C[x,y]<=.05:pairs[ii[x]]=jj[y]
 return pairs
def run():
 G=json.loads((P.parent/'guitarset/state_manifest.json').read_text());GT=json.loads((P.parent/'chords/attack_manifest.json').read_text());B=json.loads((D/'events.json').read_text());meta={'gs_'+c:'gs'for c,r in G.items()if r['split']=='test'};meta.update({'gt_'+c:'gt'for c in GT if c.startswith('P2')})
 w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};model=dict(np.load(P/'joint_graph_validity_weights.npz'));z={'gs':Counter(),'gt':Counter()};fixed=(1.2,.5,.7,.7,1.8,4,.65)
 for c,d in meta.items():
  tc=np.load(D/(c+'_tc.npy'));F=features(c,tc,[]);e=extract(F,states(F,fixed),fixed);refs=load_labels(c)[0];raw=dict(np.load(D/(c+'_bp.npz')));X=raw_features(e,raw,tc,B[c]);q=sigmoid(validity_predict(X,model));kept=q>=.35;pair=paired(e,refs);x,ps,pa=prep(c,tc);post=learner.predict(np.clip((x-w['mu'])/w['sd'],-6,6).astype(np.float32),ps,pa,1.)[0];score=positional_scores(e,post,'sustain');ov=overlap_matrix(e);s0=np.array([v['position'][0]-1 for v in e]);cnt=z[d]
  for i,j in pair.items():
   r=refs[j];k=int(r[3])-1;old=s0[i]
   if tuple(e[i]['position'])==tuple(r[3:5]):continue
   cnt['wrong']+=1
   blocked=ov[i]&(s0==k);learned=score[i,k]>score[i,old]+1e-8
   if blocked.any():
    cnt['blocked']+=1
    if not kept[i]:cnt['wrong_blocked_held']+=1
    elif not (blocked&kept).any():
     cnt['freed_by_filter']+=1
     if learned:cnt['freed_and_learned_prefers_true']+=1
   if kept[i] and not (blocked&kept).any() and learned:cnt['kept_free_learned_prefers_true']+=1
 print({k:dict(v)for k,v in z.items()},flush=True)
 (P/'graph_release_diagnostic_result.json').write_text(json.dumps({k:dict(v)for k,v in z.items()},indent=2))
if __name__=='__main__':run()
