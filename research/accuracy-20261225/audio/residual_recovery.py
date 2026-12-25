"""Recover omitted constituent notes by numerical spectral residual evidence.
Uses only real separately calibrated recordings, never renders or generates audio.
Candidate onset anchored to existing observed group. No labels passed into proposal functions.
"""
from personalized_decode import *
from itertools import product
from scipy.optimize import nnls
import hashlib,time

# Use the exact previous union and personal calibration, no retraining.
def baseline(c,y,bank,learner,w,qm,B,ledger=False):
 tc=np.load(D/(c+'_tc.npy'));F=features(c,tc,[]);fixed=(1.2,.5,.7,.7,1.8,4,.65)
 base=extract(F,states(F,fixed),fixed);raw=dict(np.load(D/(c+'_bp.npz')));x,ps,pa=prep(c,tc)
 pr,att=learner.predict(np.clip((x-w['mu'])/w['sd'],-6,6).astype(np.float32),ps,pa,.5)
 lv=decode_heads(pr,att,F['duration'],3,.65,False);tv=tc_events(tc,raw,F['duration'])
 events=[dict(v,source='fixed')for v in base]+bp_variants(B[c],tc)+tv+[dict(v,source='learned')for v in lv]
 events=[v for v in events if 0<=v['onset_us']/1e6<44.8 and v['offset_us']>v['onset_us'] and 40<=v['midi']<=84]
 groups=pool_groups(events);flat,X=group_features(groups,raw,tc,B[c]);z=.5*positional_scores(flat,softmax(ps),'early')+.5*positional_scores(flat,pr,'sustain');q=validity_predict(X,qm)
 r=decode_personalized(groups,q,z,y,bank);return (r['selected'],raw,r['status'],groups,q,z) if ledger else (r['selected'],raw,r['status'])

def attack_groups(events,us=65000):
 i=0;out=[]
 while i<len(events):
  j=i+1
  while j<len(events) and events[j]['onset_us']-events[i]['onset_us']<=us:j+=1
  out.append(events[i:j]);i=j
 return out

def local_support(raw,m,t):
 ts=raw['times'];i=np.searchsorted(ts,t);lo=max(0,i-4);hi=min(len(ts),i+11)
 if hi<=lo:return 0.,0.,t
 a=raw['note'][lo:hi,m-21];on=raw['onset'][lo:hi,m-21];local=ts[lo:hi];near=np.abs(local-t)<=.065
 k=int(np.argmax(np.where(near,on,-1)))
 return float(a.max()),float(on[k]),float(local[k])

def fit_known(z,X):
 if not X.shape[1]:return z,np.empty(0)
 a,_=nnls(X,z);return z-X@a,a

def propose(ev,y,bank,raw):
 keys=sorted(k for k in bank if int(TUN[k[0]])+k[1]<=84);M=np.stack([bank[k]for k in keys],axis=1)
 rows=[]
 for g in attack_groups(ev):
  t0=float(np.median([e['onset_us']for e in g]))/1e6;t1=max(e['onset_us']for e in g)/1e6
  # Include sounding notes already present at the observation time. No ground truth.
  active=[e for e in ev if e['onset_us']/1e6<=t1+.02 and e['offset_us']/1e6>=t1+.065]
  # All recent attacks stay witnesses even if their estimated end is short.
  active=list({(e['onset_us'],e['midi'],tuple(e['position'])):e for e in active+g}.values())
  occupied={e['position'][0]-1 for e in active};pitches={e['midi']for e in active}
  if len(occupied)>=6:continue
  ks=sorted(set((e['position'][0]-1,e['position'][1])for e in active));X=np.stack([bank[k]for k in ks],axis=1)
  z=norm(spectrum(y,t1+.012));z2=norm(spectrum(y,t1+.058));zprev=norm(spectrum(y,max(0,t0-.115)))
  if np.linalg.norm(z)<.5:continue
  r,a=fit_known(z,X);r2,_=fit_known(z2,X)
  # A single-template incremental gain is a lower bound on full refit gain.
  # Exact NNLS re-fit computed for eight best candidate positions only.
  d=np.maximum(M.T@r,0);d2=np.maximum(M.T@r2,0)
  before=M.T@zprev;after=M.T@z
  candidates=[]
  for k,(s,f) in enumerate(keys):
   m=int(TUN[s])+f
   if s in occupied or m in pitches:continue
   if d[k]<.03:continue
   candidates.append(k)
  candidates=sorted(candidates,key=lambda k:-d[k]*max(.03,d2[k]))[:12]
  best_by_pitch={}
  for k in candidates:
   s,f=keys[k];m=int(TUN[s])+f;T=np.column_stack([X,M[:,k]])
   co,err=nnls(T,z);co2,err2=nnls(T,z2)
   gain=max(0,float(r@r-err**2));gain2=max(0,float(r2@r2-err2**2));bp,bo,bt=local_support(raw,m,t0)
   # Retiming is used only with genuine independent onset evidence.
   t=bt if bo>=.3 else t0
   row=dict(midi=m,position=(s+1,f),onset_us=round(t*1e6),offset_us=round(min(44.8,float(np.median([e['offset_us']for e in g]))/1e6)*1e6),source='residual',gain=gain,gain2=gain2,coeff=float(co[-1]),coeff2=float(co2[-1]),rise=float(after[k]-before[k]),bp=bp,bo=bo,group=len(g),anchor_us=round(t0*1e6))
   if row['offset_us']<row['onset_us']+50000:row['offset_us']=row['onset_us']+50000
   if m not in best_by_pitch or min(gain,gain2)>min(best_by_pitch[m]['gain'],best_by_pitch[m]['gain2']):best_by_pitch[m]=row
  rows.extend(best_by_pitch.values())
 return rows

def add(ev,proposals,arm):
 gain,coeff,bp,rise,min_group,limit=arm;out=list(ev);accepted=[];counts=Counter()
 for p in sorted(proposals,key=lambda p:-min(p['gain'],p['gain2'])):
  if p['group']<min_group or min(p['gain'],p['gain2'])<gain or min(p['coeff'],p['coeff2'])<coeff or p['bp']<bp or p['rise']<rise:continue
  if counts[p['anchor_us']]>=limit:continue
  if any((e['midi']==p['midi'] and abs(e['onset_us']-p['onset_us'])<80000) or (e['position'][0]==p['position'][0] and conflict(e['onset_us'],e['offset_us'],p['onset_us'],p['offset_us'])) for e in out):continue
  if not 0<=p['onset_us']<44800000:continue
  out.append(p);accepted.append(p);counts[p['anchor_us']]+=1
 return sorted(out,key=lambda p:(p['onset_us'],p['midi'])),accepted

def chord_completeness(pred,ref):
 # Complete reference polyphonic attack group: all distinct notes matched one-to-one within tolerance.
 # Group by first annotation onset, <=100 ms. Uses references only after inference.
 from collections import defaultdict
 matches={};aa=defaultdict(list);bb=defaultdict(list)
 for i,r in enumerate(ref):aa[r[2]].append((r[0],i))
 for i,e in enumerate(pred):bb[e['midi']].append((e['onset_us']/1e6,i))
 for p,a in aa.items():
  a=sorted(a);b=sorted(bb[p]);i=j=0
  while i<len(a) and j<len(b):
   d=b[j][0]-a[i][0]
   if d<-.05:j+=1
   elif d>.05:i+=1
   else:matches[a[i][1]]=b[j][1];i+=1;j+=1
 n=full=exact=0;i=0
 while i<len(ref):
  j=i+1
  while j<len(ref) and ref[j][0]-ref[i][0]<=.10:j+=1
  if j-i>=2:
   n+=1;full+=int(all(k in matches for k in range(i,j)));exact+=int(all(k in matches and tuple(pred[matches[k]]['position'])==tuple(ref[k][3:]) for k in range(i,j)))
  i=j
 return n,full,exact

def score(sets,player,arm=None):
 cs=[c for c in sets if c.startswith('gt_'+player)];pitch=[];exact=[];chord=[];added=0;detail={}
 for c in cs:
  v=sets[c];ev=v['ev'];pred,inc=(ev,[])if arm is None else add(ev,v['proposals'],arm)
  a=dense_events(pred,v['ref'],.05,False);b=dense_events(pred,v['ref'],.05,True);k=chord_completeness(pred,v['ref']);pitch.append(a);exact.append(b);chord.append(k);added+=len(inc)
  detail[c]={'pitch':aggregate([a]),'exact':aggregate([b]),'chords':k,'added':len(inc)}
 return {'pitch':aggregate(pitch),'exact':aggregate(exact),'chords':list(map(int,np.sum(chord,axis=0))),'added':added,'per_clip':detail}

def run():
 B=json.loads((D/'events.json').read_text());w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'))
 banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};sets={}
 for c in B:
  if c.endswith('scales_A'):continue
  p=c[3:5];y=read_audio(P.parent/'chords/attack_data'/(c[3:]+'.wav'),45);ev,raw,status=baseline(c,y,banks[p],learner,w,qm,B);assert status=='calibrated',status
  pro=propose(ev,y,banks[p],raw);sets[c]={'ev':ev,'proposals':pro,'ref':load_labels(c)[0]};print('DATA',c,len(ev),len(pro),len(sets[c]['ref']),flush=True)
 # Only P1 development determines arm. P2 was used in earlier research but not to tune this new stage.
 base=score(sets,'P1');grid=[]
 for arm in product([.001,.004,.012,.025],[.07,.12],[0.,.15,.3],[0.,.07],[1,2],[1]):
  r=score(sets,'P1',arm);grid.append({'arm':arm,'dev':{k:r[k]for k in ['pitch','exact','chords','added']}})
 valid=[r for r in grid if r['dev']['pitch']['precision']>=base['pitch']['precision']-.01 and r['dev']['pitch']['f1']>base['pitch']['f1'] and r['dev']['exact']['f1']>=base['exact']['f1']]
 best=max(valid,key=lambda v:(v['dev']['pitch']['f1'],v['dev']['exact']['f1'],v['dev']['chords'][1],-v['dev']['added']),default=None);arm=best['arm']if best else None
 print('DEV_BASE',base['pitch'],base['exact'],base['chords'],flush=True);print('SELECT',best,flush=True)
 before=score(sets,'P2');after=score(sets,'P2',arm);print('TEST_BEFORE',before,flush=True);print('TEST_AFTER',after,flush=True)
 pool_diag={}
 for player in ['P1','P2']:
  vals=[]
  for c,v in sets.items():
   if not c.startswith('gt_'+player):continue
   orig=dense_events(v['ev'],v['ref'],.05,False);upper=dense_events(v['ev']+v['proposals'],v['ref'],.05,False);vals.append((upper[0]-orig[0],orig[2]-orig[0],len(v['proposals'])))
  pool_diag[player]=list(map(int,np.sum(vals,axis=0)))
 print('POOL_DIAG',pool_diag,flush=True)
 out={'proposal_pool_diagnostic':pool_diag,'protocol':{'source':'Guitar-TECHS isolated chord/scale exercises, pinned mirror; no songs','base':'previous five-source union plus personal calibration (30 anchors)','dev':'P1 separate scales_A calibration; six other P1 clips; repeated research corpus','test':'P2 separate scales_A calibration; six other P2 clips; no threshold selection on P2','event_tolerance_ms':50,'chord_group_ms':100,'duration':'provisional, not evaluated','selection':'P1 max pitch F1, exact F1 non-regression, pitch precision loss <=1pp; fallback no-op'},'dev_baseline':base,'grid':grid,'selection':best,'test_baseline':before,'test_selected':after}
 (P/'residual_recovery_result.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':run()
