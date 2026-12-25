"""Read-only diagnosis of a frozen guitar-exercise transcription.
No audio rendering; per-note data remains local, exports only aggregate counts.
Reference labels used strictly after frozen inference."""
from joint_reselect import *
from scipy.optimize import linear_sum_assignment
from collections import Counter,defaultdict
import hashlib

def unmatched_wider(ev,ref,pairs,tol=.1):
 ii=[i for i in range(len(ev))if i not in pairs];jj=[j for j in range(len(ref))if j not in set(pairs.values())]
 C=np.full((len(ii),len(jj)+len(ii)),10.)
 if len(ii)==0 or len(jj)==0:return {}
 C[:,:len(jj)]=1000
 for a,i in enumerate(ii):
  for b,j in enumerate(jj):
   d=abs(ev[i]['onset_us']/1e6-ref[j][0])
   if ev[i]['midi']==ref[j][2] and d<=tol:C[a,b]=d
 return {ii[a]:jj[b]for a,b in zip(*linear_sum_assignment(C))if b<len(jj) and C[a,b]<=tol}
def near_candidates(groups,r,tol):
 return [v for g in groups for v in g if v['midi']==r[2]and abs(v['onset_us']/1e6-r[0])<=tol]
def peak(x,k):
 return float(x[k].max())if np.any(k)else 0.
def raw_evidence(raw,tc,r):
 t,u,p,s,f=r;bt=raw['times'];ts=np.arange(len(tc))*H
 note=peak(raw['note'][:,p-21],(bt>=t-.025)&(bt<=min(u+.035,t+.18)))
 wide=peak(raw['note'][:,p-21],np.abs(bt-t)<=.15)
 onset=peak(raw['onset'][:,p-21],np.abs(bt-t)<=.065)
 onset_wide=peak(raw['onset'][:,p-21],np.abs(bt-t)<=.15)
 k=(ts>=t-.025)&(ts<=min(u+.035,t+.18))
 strings=[i for i in valid_strings(p)if 0<=p-int(TUN[i])<=19]
 any_tc=max((peak(tc[:,i,p-int(TUN[i])+1],k)for i in strings),default=0.)
 true_tc=peak(tc[:,s-1,f+1],k)if 0<=f<=19 else None
 return note,wide,onset,onset_wide,any_tc,true_tc
def sounding_others(ref,j,t):
 # Reference-conditioned: used only for diagnostics, not inference.
 return [r for i,r in enumerate(ref)if i!=j and r[0]<=t+.04 and r[1]>=t+.025]
def spec_evidence(y,bank,ref,j):
 t,u,p,s,f=ref[j];other=sounding_others(ref,j,t)
 Z=norm(spectrum(y,t+.012));keys=sorted(set((r[3]-1,r[4])for r in other if (r[3]-1,r[4])in bank))
 X=np.stack([bank[k]for k in keys],1)if keys else np.empty((NB,0))
 E0=net_error(Z,X)
 target=bank[s-1,f];E1=net_error(Z,np.column_stack([X,target]));gain=max(0.,E0-E1)
 control=[]
 for q in [f-1,f+1]:
  if not 0<=q<=22 or (s-1,q)not in bank:continue
  # No nearby reference candidate with same pitch as the semitone control.
  m=int(TUN[s-1])+q
  if any(r[2]==m and r[0]<t+.12 and r[1]>t-.03 for r in ref):continue
  control.append(max(0.,E0-net_error(Z,np.column_stack([X,bank[s-1,q]]))))
 # Independent nuclear evidence index relative to hypothetical nearby absent pitch;
 # this is not a perceptual hearing measurement.
 return gain,max(control)if control else None,len(other)+1
def summary_rows(rows):
 out=Counter(n=len(rows))
 for v in rows:
  out['matched']+=v['matched'];out['exact_position_given_pair']+=v['exact'];out['duration_lt_100ms']+=v['duration']<.1
  out['polyphonic_overlap']+=v['poly']>=2;out['single_overlap']+=v['poly']==1
  out['bp_note_ge_30']+=v['bp_note']>=.30;out['bp_note_ge_50']+=v['bp_note']>=.50
  out['bp_onset_ge_35']+=v['bp_onset']>=.35;out['bp_onset_ge_55']+=v['bp_onset']>=.55
  out['bp_note_ge50_onset_lt35']+=v['bp_note']>=.50 and v['bp_onset']<.35
  out['tc_any_ge45']+=v['tc_any']>=.45
  if v['tc_true']is not None:out['tc_true_eligible']+=1;out['tc_true_ge45']+=v['tc_true']>=.45
  out['gain_ge_005']+=v['gain']>=.005;out['gain_ge_01']+=v['gain']>=.01
  if v['control']is not None:out['semitone_control_eligible']+=1;out['gain_better_than_control']+=v['gain']>v['control']+1e-5;out['gain_ge005_and_better']+=v['gain']>=.005 and v['gain']>v['control']+1e-5
  if not v['matched']:
   out['pool_'+v['pool']]+=1;out['partition_'+v['partition']]+=1
   out['same_pitch_sustain_crosses_attack']+=v['same_pitch_sustain']
   out['free_true_position']+=v['true_pos_free'];out['blocked_true_position']+=v['true_pos_blocked'];out['low_validity_near50']+=v['low_validity_near50']
   out['true_position_in_top3']+=v['top3']
   out['final_unmatched_within100']+=v['final_within100'];out['final_same_pitch_any100']+=v['final_any100']
   for s in v['sources50']:out['source50_'+s]+=1
   for s in v['sources100']:out['source100_'+s]+=1
 for k in ['bp_note','bp_note_wide','bp_onset','bp_onset_wide','tc_any','gain','duration','poly']:
  g=[v[k] for v in rows];out[k+'_median']=float(np.median(g))if g else None;out[k+'_p25']=float(np.quantile(g,.25))if g else None;out[k+'_p75']=float(np.quantile(g,.75))if g else None
 return dict(out)
def analyze(c,y,bank,learner,w,qm,rw,B):
 ev,raw,groups,q,z=frozen_base(c,y,bank,learner,w,qm,rw,B);ref=load_labels(c)[0];tc=np.load(D/(c+'_tc.npy'))
 pairs=paired(ev,ref);inv={j:i for i,j in pairs.items()};wider=unmatched_wider(ev,ref,pairs,.1);wider_refs=set(wider.values());rows=[]
 for j,r in enumerate(ref):
  t,u,p,s,f=r
  g50=near_candidates(groups,r,.05);g100=near_candidates(groups,r,.10);sources50=sorted(set(v['source']for v in g50));sources100=sorted(set(v['source']for v in g100))
  matched=j in inv;note,wide,onset,ow,tc_any,tc_true=raw_evidence(raw,tc,r)
  gain,ctrl,poly=spec_evidence(y,bank,ref,j)
  low=bool(g50 and max(float(sigmoid(q[v['_idx']]))for v in g50)<.55)
  free=bool(g50 and any(not blockers(ev,dict(v,position=(s,f)))for v in g50))
  top3=bool(g50 and any(s-1 in sorted(valid_strings(p),key=lambda k:-z[v['_idx'],k])[:3]for v in g50))
  already=[a for a in ev if a['midi']==p and a['onset_us']/1e6<t-.05 and a['offset_us']/1e6>t+.015]
  same_pitch_any100=any(e['midi']==p and abs(e['onset_us']/1e6-t)<=.1 for e in ev)
  pool='within50'if g50 else '50to100'if g100 else'absent100'
  # Primary disjoint categorization uses final timing first, then original pool,
  # then raw observation support. Raw activation is model evidence, not hearing.
  part='matched'if matched else'final_timing_only'if j in wider_refs else'candidate50_not_selected'if g50 else'candidate50to100'if g100 else'no_candidate_but_raw_activity'if note>=.30 or tc_any>=.45 else'no_candidate_weak_raw'
  rows.append(dict(matched=matched,exact=bool(matched and tuple(ev[inv[j]]['position'])==(s,f)),duration=u-t,poly=poly,bp_note=note,bp_note_wide=wide,bp_onset=onset,bp_onset_wide=ow,tc_any=tc_any,tc_true=tc_true,gain=gain,control=ctrl,pool=pool,partition=part,low_validity_near50=low,true_pos_free=free,true_pos_blocked=bool(g50 and not free),top3=top3,same_pitch_sustain=bool(already),final_within100=j in wider_refs,final_any100=same_pitch_any100,sources50=sources50,sources100=sources100,string=s,pitch=p))
 return rows,metrics(ev,ref)
def run():
 B=json.load(open(D/'events.json'));M=json.load(open(P.parent/'reselect_manifest.json'));w=dict(np.load(P/'gs_plus_dense_gt_scaled_weights.npz'));learner=MultiTask(len(w['mu']));learner.w={k:w[k]for k in learner.w};qm=dict(np.load(P/'candidate_union_validity_weights.npz'));rw=dict(np.load(P/'residual_learned_weights.npz'));banks={p:make_bank(calibrate(p),5)[0]for p in ['P1','P2']};allrows=[];met=[];per={}
 for n in M['test']:
  c='gt_'+n;y=read_audio(P.parent/'chords/attack_data'/(n+'.wav'),45);rows,m=analyze(c,y,banks[n[:2]],learner,w,qm,rw,B);allrows.extend(rows);met.append(m);per[n]={'matched':summary_rows([r for r in rows if r['matched']]),'missed':summary_rows([r for r in rows if not r['matched']])};print('CLIP',n,'matched/missed',sum(r['matched']for r in rows),sum(not r['matched']for r in rows),'spectral',per[n]['missed'].get('gain_ge005_and_better',0),flush=True)
 m=combine(met);assert m['pitch50']['tp']==489 and m['pitch50']['ref']==558 and m['pitch50']['pred']==530 and m['exact50']['tp']==359,m
 miss=[r for r in allrows if not r['matched']];hit=[r for r in allrows if r['matched']];groups={k:summary_rows([r for r in miss if r['partition']==k])for k in sorted(set(r['partition']for r in miss))}
 strata={}
 for k,fun in [('overlap_1',lambda r:r['poly']==1),('overlap_2',lambda r:r['poly']==2),('overlap_3plus',lambda r:r['poly']>=3),('duration_lt100ms',lambda r:r['duration']<.1),('duration_ge100ms',lambda r:r['duration']>=.1)]+[(f'string{s}',lambda r,s=s:r['string']==s)for s in range(1,7)]:
  x=[r for r in allrows if fun(r)];strata[k]={'refs':len(x),'missed':sum(not r['matched']for r in x),'miss_rate':sum(not r['matched']for r in x)/max(1,len(x))}
 out={'protocol':'Frozen 12 GT clips, identical numerical baseline. Reference-conditioned diagnosis after inference: raw BP/TC scores, local spectral NNLS contribution with true positions and reference active neighbors, semitone absent controls. This does not prove subjective audibility. Primary disjoint partition prioritizes a remaining real output matched at ±100ms, then candidate-pool availability, then raw model activity. Only aggregate output.','baseline':m,'all':summary_rows(allrows),'matched':summary_rows(hit),'missed':summary_rows(miss),'partition':groups,'strata':strata,'per_clip':per}
 out['short_note_diagnostic']={k:summary_rows([r for r in miss if fun(r)]) for k,fun in [('lt100ms',lambda r:r['duration']<.1),('ge100ms',lambda r:r['duration']>=.1)]};out['polyphonic_diagnostic']={k:summary_rows([r for r in miss if fun(r)]) for k,fun in [('overlap1',lambda r:r['poly']==1),('overlap2plus',lambda r:r['poly']>=2)]};print('RESULT',{k:v for k,v in out.items()if k not in ['per_clip','partition']},flush=True)
 (P/'missed_note_audit_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
