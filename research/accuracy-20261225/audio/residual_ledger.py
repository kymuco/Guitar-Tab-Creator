"""Second hypothesis: score only independent detector proposals; retain their attack times.
Compare raw vs perceptually weighted magnitude residual, no sound generation.
"""
from residual_recovery import *

def gains(z,X,template,weighted=False):
 # Weight weak spectral bins more heavily, bounded to limit noise amplification.
 if weighted:
  weight=1/np.sqrt(np.maximum(z,.035*z.max()+1e-9));z=norm(z*weight);X=X*weight[:,None];template=template*weight
  X=X/np.maximum(np.linalg.norm(X,axis=0),1e-9);template=norm(template)
 r,_=fit_known(z,X);co,err=nnls(np.column_stack([X,template]),z)
 return max(0.,float(r@r-err**2)),float(co[-1])

def proposals(ev,y,bank,raw,groups,q,z):
 out=[]
 for gi,g in enumerate(groups):
  m=g[0]['midi'];variants=sorted(g,key=lambda v:-q[v['_idx']])[:3];sources=len({e['source']for e in g})
  for v in variants:
   t=v['onset_us']/1e6;u=v['offset_us']/1e6
   if any(e['midi']==m and abs(e['onset_us']/1e6-t)<.08 for e in ev):continue
   active=[e for e in ev if e['onset_us']/1e6<=t+.025 and e['offset_us']/1e6>=t+.05]
   # Do not add to a sounding string, or duplicate a sustained pitch.
   if any(e['midi']==m for e in active):continue
   occupied={e['position'][0]-1 for e in active};keys=sorted(set((e['position'][0]-1,e['position'][1])for e in active));X=np.stack([bank[k]for k in keys],axis=1)if keys else np.empty((NB,0))
   s1=norm(spectrum(y,t+.012));s2=norm(spectrum(y,t+.058));s0=norm(spectrum(y,max(0,t-.115)));bp,bo,_=local_support(raw,m,t)
   if np.linalg.norm(s1)<.5:continue
   for s in valid_strings(m):
    s=int(s);f=m-int(TUN[s]);template=bank[(s,f)]
    if s in occupied or any(e['position'][0]==s+1 and conflict(e['onset_us'],e['offset_us'],v['onset_us'],v['offset_us'])for e in ev):continue
    g1,c1=gains(s1,X,template);g2,c2=gains(s2,X,template);w1,_=gains(s1,X,template,True);w2,_=gains(s2,X,template,True)
    out.append(dict(v,position=(s+1,f),source='residual_ledger',q=float(sigmoid(q[v['_idx']])),raw_gain=min(g1,g2),weighted_gain=min(w1,w2),coeff=min(c1,c2),bp=bp,bo=bo,rise=float(template@(s1-s0)),sources=sources,group_id=gi,prior=float(z[v['_idx'],s])))
 return out

def select(ev,pp,arm):
 mq,mg,kind,mbp,ms,weight=arm;out=list(ev);seen=set();n=0
 def rank(p):return p['q']+weight*np.sqrt(p[kind])+.03*p['prior']
 for p in sorted(pp,key=lambda p:-rank(p)):
  if p['q']<mq or p[kind]<mg or p['bp']<mbp or p['sources']<ms or p['group_id']in seen:continue
  if any((e['midi']==p['midi'] and abs(e['onset_us']-p['onset_us'])<80000)or(e['position'][0]==p['position'][0]and conflict(e['onset_us'],e['offset_us'],p['onset_us'],p['offset_us']))for e in out):continue
  out.append(p);seen.add(p['group_id']);n+=1
 return sorted(out,key=lambda v:(v['onset_us'],v['midi'])),n

def evaluate(sets,player,arm=None):
 pitch=[];exact=[];chord=[];added=0;detail={}
 for c,v in sets.items():
  if not c.startswith('gt_'+player):continue
  pred,n=(v['ev'],0)if arm is None else select(v['ev'],v['proposals'],arm)
  a=dense_events(pred,v['ref'],.05,False);b=dense_events(pred,v['ref'],.05,True);k=chord_completeness(pred,v['ref']);pitch.append(a);exact.append(b);chord.append(k);added+=n;detail[c]={'pitch':aggregate([a]),'exact':aggregate([b]),'chords':k,'added':n}
 return {'pitch':aggregate(pitch),'exact':aggregate(exact),'chords':list(map(int,np.sum(chord,axis=0))),'added':added,'per_clip':detail}

def run():
 B=json.loads((D/'events.json').read_text());w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};sets={}
 for c in B:
  if c.endswith('scales_A'):continue
  p=c[3:5];y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);ev,raw,status,groups,q,z=baseline(c,y,banks[p],learner,w,qm,B,True);assert status=='calibrated';pp=proposals(ev,y,banks[p],raw,groups,q,z);sets[c]={'ev':ev,'proposals':pp,'ref':load_labels(c)[0]};print('DATA',c,len(ev),len(pp),flush=True)
 base=evaluate(sets,'P1');grid=[]
 for arm in product([.2,.35,.5,.65],[.001,.005,.015,.035],['raw_gain','weighted_gain'],[.1,.25],[1,2],[.25,1.]):
  v=evaluate(sets,'P1',arm);grid.append({'arm':arm,'dev':{k:v[k]for k in ['pitch','exact','chords','added']}})
 valid=[r for r in grid if r['dev']['pitch']['precision']>=base['pitch']['precision']-.01 and r['dev']['pitch']['f1']>base['pitch']['f1'] and r['dev']['exact']['f1']>=base['exact']['f1']]
 best=max(valid,key=lambda v:(v['dev']['pitch']['f1'],v['dev']['exact']['f1'],v['dev']['chords'][1],-v['dev']['added']),default=None);arm=best['arm']if best else None
 print('DEV',base['pitch'],base['exact'],base['chords'],'SELECT',best,flush=True);before=evaluate(sets,'P2');after=evaluate(sets,'P2',arm);print('TEST',before['pitch'],before['exact'],before['chords'],after['pitch'],after['exact'],after['chords'],flush=True)
 diag={}
 for p in ['P1','P2']:
  vals=[]
  for c,v in sets.items():
   if not c.startswith('gt_'+p):continue
   a=dense_events(v['ev'],v['ref'],.05,False);b=dense_events(v['ev']+v['proposals'],v['ref'],.05,False);vals.append((b[0]-a[0],a[2]-a[0],len(v['proposals'])))
  diag[p]=list(map(int,np.sum(vals,axis=0)))
 print('POOL',diag,flush=True)
 (P/'residual_ledger_result.json').write_text(json.dumps({'protocol':'Same frozen personal calibrated union; variants from rejected five-source groups; P1 selection, P2 repeated research test, no threshold selection on P2; 50ms onset metrics','dev_baseline':base,'grid':grid,'selection':best,'test_baseline':before,'test_selected':after,'pool_diagnostic':diag},indent=2))
if __name__=='__main__':run()
