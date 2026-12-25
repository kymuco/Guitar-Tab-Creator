"""Measured synchronized audio/visual comparison on author's basic chromatic drills.
These are fixed 100ms window proxies, not a full note-event transcription.
No individual pitches, audio or tabs in output."""
import numpy as np,json,pathlib,sys
from collections import Counter
from scipy.optimize import linear_sum_assignment
from vibration_transfer_eval import windows,LIST
P=pathlib.Path(__file__).parent
TUN=np.array([40,45,50,55,59,64])
# All coordinates order low to high after mapping; horizontal acoustic camera
# points in opposite direction from the near-vertical views.
KEYS=[k for k in LIST if k!='electric_D']
def remap(key,v):
 return v[::-1] if key in ['acoustic_D','acoustic_G'] else v
def targets(key,tt,active):
 j=json.load(open(P/(key+'_intervals.json')));ref=json.load(open(P/'selected_scale_reference_frequencies_private.json'))[key]
 on=(np.array(j['BBOnsets'])-1);off=(np.array(j['BBOffsets'])-1);mid=np.rint(69+12*np.log2(np.array(ref)/440)).astype(int)
 lane=LIST[key];s=5-lane if key in ['acoustic_D','acoustic_G'] else lane
 out=[]
 for t,a in zip(tt,active):
  z=np.flatnonzero((t>=on+24)&(t<=off-24))
  out.append((s,int(mid[z[0]]))if a and len(z)==1 else None)
 return out
def load(key):
 f,cal,ix,active,gap=windows(key);t=f['ids'][ix]/240
 r=json.load(open(P/'vibration_frozen_selection.json'))['selected'];v=f[r['feature']];c=v[cal];mu=np.median(c,axis=0);rng=np.quantile(c,.9,axis=0)-mu
 z=(v-mu)/np.maximum(rng,max(1e-10,float(np.median(rng))*.15));q=np.quantile(z[cal],.99,axis=0)
 a=np.load(P/(key+'_audio_private.npz'));b=np.load(P/(key+'_tabcnn_private.npz'))
 rr=targets(key,f['ids'][ix],active);rows=[]
 for i in np.flatnonzero(active|gap):
  ka=abs(a['times']-t[i])<=.05;kb=abs(b['times']-t[i])<=.05
  if not ka.any() or not kb.any():continue
  p=a['note'][ka].max(0);pred={m:float(p[m-21])for m in range(40,89)if p[m-21]>=.5}
  # TabCNN frets 0..19, physical strings low-to-high.
  pr=b['probs'][kb].max(0)[::-1,1:]
  score=np.zeros(6);mask=np.zeros(6,bool)
  observed=remap(key,np.clip((z[ix[i]]-q)/8.,0.,1.));score[:len(observed)]=observed
  mk=remap(key,z[ix[i]]-q>r['margin']);mask[:len(mk)]=mk
  rows.append(dict(ref=rr[i],p=pred,pr=pr,vision=score,mask=mask,gap=bool(gap[i])))
 return rows
def assign(p,pr,v,lam):
 ps=sorted(p);C=np.zeros((len(ps),6+len(ps)));C[:,:6]=1e6
 for i,m in enumerate(ps):
  for s in range(6):
   f=m-TUN[s]
   if 0<=f<20:C[i,s]=-(1.+float(pr[s,f])+lam*float(v[s]))
 if not ps:return []
 ii,jj=linear_sum_assignment(C);return [(int(j),ps[i])for i,j in zip(ii,jj)if j<6 and C[i,j]<0]
def mask_assign(p,pr,mask):
 out=[]
 for s in np.flatnonzero(mask):
  pp=[m for m in p if 0<=m-TUN[s]<20]
  if pp:out.append((int(s),max(pp,key=lambda m:p[m]*float(pr[s,m-TUN[s]]))))
 return out
def metrics(rows,mode,lam=0.):
 c=Counter()
 for r in rows:
  p,pr,v,mask=r['p'],r['pr'],r['vision'],r['mask'];ref=r['ref']
  pred=mask_assign(p,pr,mask)if mode=='visual_confirm' else assign(p,pr,np.roll(v,1)if mode=='shuffled'else v,lam)
  c.update(windows=1,ref=int(ref is not None),pred=len(pred),tp=int(ref is not None and ref in pred),pitch_only=int(ref is not None and any(x[1]==ref[1]for x in pred)),gap=int(r['gap']),gap_positive=int(r['gap']and bool(pred)),complete=int(pred==[ref]) if ref is not None else 0)
 return c
def sum_metrics(a):
 c=Counter()
 for q in a:c.update(q)
 return {**c,'precision':c['tp']/max(1,c['pred']),'recall':c['tp']/max(1,c['ref']),'f1':2*c['tp']/max(1,c['pred']+c['ref'])}
def main():
 data={k:load(k)for k in KEYS if all((P/(k+s)).exists()for s in ['_240_private.npz','_audio_private.npz','_tabcnn_private.npz'])}
 # Single dev A only, preset candidate weights. Fixed measured audio evidence for all.
 arms=[{'weight':l,'dev':sum_metrics([metrics(data['acoustic_A'],'fusion',l)])}for l in [0.,.1,.25,.5,1.,2.]]
 chosen=max(arms,key=lambda a:(a['dev']['f1'],-a['weight']))
 out={'protocol':'Measured BP .5 peak window and TabCNN per-string/fret posterior, visual term from frozen A-selected feature; rank weight selected on same A dev only among 6 values. Match all feasible pitch candidates using unique-string Hungarian assignment. Visual-confirm branch permits duplicate pitch only if independent visual mask supports separate lanes; not treated as verified vibration. Each 100ms active or quiet window, expected pitch mapped from author isolated chromatic reference, physical order corrected from camera orientation. Electric D excluded for misaligned GT. Window F1, not note-event timing or full tab. No automatic application.','arms':arms,'chosen':chosen,'clips':{},'missing':[k for k in KEYS if k not in data]}
 for k,rr in data.items():
  out['clips'][k]={'audio':sum_metrics([metrics(rr,'fusion',0)]),'fixed_soft':sum_metrics([metrics(rr,'fusion',.5)]),'selected_soft':sum_metrics([metrics(rr,'fusion',chosen['weight'])]),'shuffled':sum_metrics([metrics(rr,'shuffled',chosen['weight'])]),'visual_confirm':sum_metrics([metrics(rr,'visual_confirm')])}
 for group,keys in [('heldout',[k for k in data if k!='acoustic_A']),('acoustic',[k for k in data if k.startswith('acoustic') and k!='acoustic_A']),('electric',[k for k in data if k.startswith('electric')])]:
  out[group]={m:sum_metrics([metrics(data[k],mode,l)for k in keys])for m,mode,l in [('audio','fusion',0),('fixed_soft','fusion',.5),('selected_soft','fusion',chosen['weight']),('shuffled','shuffled',chosen['weight']),('visual_confirm','visual_confirm',0)]}
 json.dump(out,open(P/'av_window_result.json','w'),indent=2);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
