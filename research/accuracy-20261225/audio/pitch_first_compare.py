"""Reference-matched aggregate comparison of two frozen outputs."""
from pitch_first_experiment import *
from missed_note_audit import unmatched_wider,near_candidates
def exact_refs(ev,ref):
 # Hungarian assignment for exact pitch+string+fret, then minimum timing error.
 A=defaultdict(list);B=defaultdict(list);out=set()
 for i,e in enumerate(ev):A[(e['midi'],*e['position'])].append(i)
 for j,r in enumerate(ref):B[r[2:]].append(j)
 for k,ii in A.items():
  jj=B[k]
  if not jj:continue
  C=np.full((len(ii),len(jj)+len(ii)),10.);C[:,:len(jj)]=100.
  for a,i in enumerate(ii):
   for b,j in enumerate(jj):
    d=abs(ev[i]['onset_us']/1e6-ref[j][0])
    if d<=.05:C[a,b]=d
  for a,b in zip(*linear_sum_assignment(C)):
   if b<len(jj)and C[a,b]<=.05:out.add(jj[b])
 return out
def compare_events(v,new):
 e=v['base'];r=v['ref'];oldp=paired(e,r);newp=paired(new,r);a=set(oldp.values());b=set(newp.values());ex1=exact_refs(e,r);ex2=exact_refs(new,r);w=set(unmatched_wider(e,r,oldp,.1).values());z=Counter(old_pitch_matches=len(a),new_pitch_matches=len(b),pitch_recovered=len(b-a),pitch_lost=len(a-b),old_exact_matches=len(ex1),new_exact_matches=len(ex2),exact_recovered=len(ex2-ex1),exact_lost=len(ex1-ex2))
 for j in set(range(len(r)))-a:
  near=near_candidates(v['groups'],r[j],.05);wide=near_candidates(v['groups'],r[j],.1)
  cat='timing'if j in w else'filtered50'if near else'candidate50to100'if wide else'absent100'
  z['old_missing_'+cat]+=1;z['recovered_'+cat]+=int(j in b)
  if r[j][1]-r[j][0]<.1:z['old_missing_short']+=1;z['recovered_short']+=int(j in b)
 return dict(z)
def frozen_prob(v,weights):
 X=(v['extended']-weights['mean'])/weights['scale'];z=(X@weights['coef'].T+weights['intercept']).ravel();return sigmoid(z)
def run():
 sets,dev,test=pickle.load(open(P/'pitch_first_private_cache.pkl','rb'));selection=json.load(open(P/'pitch_first_result.json'))['selection'];assert selection=={'model':'extended','arm':['replace',.4,.1],'trim':False};w=dict(np.load(P/'pitch_first_extended_weights.npz'));out={'protocol':'Exact old and new frozen events, one-to-one ref matching. Aggregate only.','per_clip':{}}
 agg=Counter()
 for c in test:
  v=sets[c];p=frozen_prob(v,w);x=detect(v,p,selection['arm']);new,held,info=assign(v,x,False);assert not held;d=compare_events(v,new);agg.update(d);out['per_clip'][c]=d
 out['aggregate']=dict(agg);print(out['aggregate']);(P/'pitch_first_compare_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
