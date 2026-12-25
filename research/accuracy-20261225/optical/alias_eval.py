"""Prove or falsify candidate-frequency visual matching on synchronized exercises.
Development: seven previously examined clips. Fresh test: unseen exercise files
with reference/audio alignment QC, not three new performers. No individual
pitch predictions, notes, or media in exported result."""
import numpy as np,json,pathlib,sys
from scipy.optimize import linear_sum_assignment
from collections import Counter
from itertools import product
from alias_match_core import *
P=pathlib.Path(__file__).parent
OLD=['acoustic_A','acoustic_E','acoustic_D','acoustic_G','acoustic_A2','electric_E','electric_G']
FRESH=['acoustic_G2','acoustic_D2','electric_A','electric_G2']
TARGET={'acoustic_A':1,'acoustic_E':0,'acoustic_D':2,'acoustic_G':3,'acoustic_A2':1,'electric_E':0,'electric_G':3,'acoustic_G2':3,'acoustic_D2':2,'electric_A':1,'electric_G2':3}
SIGNALS=['center_shift','relative_shift','local_shift','signed_local']
MODES=['snr','joint','reject']
def remap(key,a):
 return a[:,::-1,...]if key in ['acoustic_D','acoustic_G','acoustic_D2','acoustic_G2']else a
def load(key):
 base=np.load(P/(key+'_alias_base_private.npz'));f24=np.load(P/(key+'_alias_24_private.npz'));f48=np.load(P/(key+'_alias_48_private.npz'))
 ids=base['ids'];a=np.load(P/(key+'_audio_private.npz'));b=np.load(P/(key+'_tabcnn_private.npz'))
 j=json.load(open(P/(key+'_intervals.json')));ref=json.load(open(P/'selected_scale_reference_frequencies_private.json'))[key]
 on=np.array(j['BBOnsets'])-1;off=np.array(j['BBOffsets'])-1;mid=np.rint(69+12*np.log2(np.array(ref)/440)).astype(int)
 cal=ids<216;x=base['relative_shift_mean'];q=x[cal];mu=np.median(q,axis=0);rng=np.quantile(q,.9,axis=0)-mu
 z=(x-mu)/np.maximum(rng,max(1e-10,float(np.median(rng))*.15));quiet=np.quantile(z[cal],.99,axis=0);old=remap(key,np.clip((z-quiet)/8.,0.,1.))
 # previous 100-ms evaluation window grid, common availability of 24/48 samples.
 sel=np.arange(0,len(ids),max(1,round(24/(ids[1]-ids[0]))));tt=ids[sel]
 active=np.any((tt[:,None]>=on+24)&(tt[:,None]<=off-24),axis=1)
 gap=np.all((tt[:,None]<on-24)|(tt[:,None]>off+24),axis=1)&(tt>=240)
 mapped={n:{int(t):i for i,t in enumerate(f['ids'])}for n,f in [(24,f24),(48,f48)]}
 rows=[];used=[]
 for i in np.flatnonzero(active|gap):
  frame=int(tt[i]);t=frame/240
  if any(frame not in mapped[n]for n in [24,48]):continue
  ka=abs(a['times']-t)<=.05;kb=abs(b['times']-t)<=.05
  if not ka.any()or not kb.any():continue
  p=a['note'][ka].max(0);pred=[m for m in range(40,89)if p[m-21]>=.5]
  pr=b['probs'][kb].max(0)[::-1,1:]
  refi=np.flatnonzero((frame>=on+24)&(frame<=off-24));truth=(TARGET[key],int(mid[refi[0]]))if active[i]and len(refi)==1 else None
  prior=np.zeros(6);prior[:old.shape[1]]=old[sel[i]]
  rows.append(dict(ref=truth,p=pred,pr=pr,old=prior,gap=bool(gap[i]),segment=int(refi[0]) if truth is not None else None));used.append(frame)
 # These vectors already map each pitch to its own expected alias bands.
 feats={}
 for n,f in [(24,f24),(48,f48)]:
  ix=[mapped[n][t]for t in used];ca=f['ids']<216;hz=f['hz'];mask=alias_masks(PITCHES,hz,n)
  for name in SIGNALS:
   scores=score_spectra(f[name],f['background_shift'],mask,ca,hz)
   for mode in MODES+['unconditioned']:
    val=remap(key,scores[mode][ix]);out=np.zeros((len(ix),6,len(PITCHES)),np.float32);out[:,:val.shape[1]]=val;feats[(n,name,mode)]=out
 return rows,feats

def assign(row,v=None,lam=0.,old_weight=0.,wrong=0,shuffle=False):
 ps=row['p'];pr=row['pr'];prior=row['old']
 if not ps:return []
 C=np.zeros((len(ps),6+len(ps)));C[:,:6]=1e6
 for i,p in enumerate(ps):
  for s in range(6):
   f=p-TUN[s]
   if 0<=f<20:
    extra=0. if v is None else float(v[(s-1)%6 if shuffle else s,p+wrong-40])
    C[i,s]=-(100.+float(pr[s,f])+old_weight*prior[s]+lam*extra)
 ii,jj=linear_sum_assignment(C)
 return [(int(j),ps[i])for i,j in zip(ii,jj)if j<6 and C[i,j]<0]

def tally(data,feature=None,lam=0.,old_weight=0.,wrong=0,shuffle=False):
 rows,features=data;c=Counter()
 scores=features[feature]if feature else None
 for i,r in enumerate(rows):
  pred=assign(r,None if scores is None else scores[i],lam,old_weight,wrong,shuffle);ref=r['ref']
  c.update(windows=1,ref=int(ref is not None),pred=len(pred),tp=int(ref is not None and ref in pred),pitch_only=int(ref is not None and any(x[1]==ref[1]for x in pred)),gap=int(r['gap']),gap_positive=int(r['gap']and bool(pred)),complete=int(pred==[ref])if ref else 0)
 return c
def summary(values):
 c=Counter()
 for v in values:c.update(v)
 return {**c,'precision':c['tp']/max(1,c['pred']),'recall':c['tp']/max(1,c['ref']),'f1':2*c['tp']/max(1,c['pred']+c['ref'])}
def prep(keys):
 qc=json.load(open(P/'alias_audio_qc.json'));data={};ex={}
 for k in keys:
  if not qc[k]['qualified']:ex[k]='reference/audio alignment QC failed';continue
  if not all((P/(k+s)).exists()for s in ['_alias_24_private.npz','_alias_48_private.npz','_alias_base_private.npz','_audio_private.npz','_tabcnn_private.npz']):ex[k]='missing input';continue
  data[k]=load(k);print('LOADED',k,len(data[k][0]),flush=True)
 return data,ex

def select():
 data,ex=prep(OLD);assert len(data)==len(OLD),ex
 baseline={k:tally(v,None,0,2.)for k,v in data.items()}
 base=summary(baseline.values());arms=[]
 # 2 window lengths x 4 measured signals x 3 scores x 3 nonzero weights x 2
 # integration policies: replacing old amplitude vs complementing it.
 for n,name,mode,w,o in product([24,48],SIGNALS,MODES,[.5,1.,2.],[0.,2.]):
  feature=(n,name,mode);a={k:tally(v,feature,w,o)for k,v in data.items()};m=summary(a.values());delta={k:a[k]['tp']-baseline[k]['tp']for k in a}
  arm=dict(feature=list(feature),weight=w,old_weight=o,dev=m,delta=delta,positive=sum(v>0 for v in delta.values()),worst=min(delta.values()))
  arms.append(arm)
 # Require measured gain vs existing visual prior, broad transfer, no major regression.
 good=[r for r in arms if r['dev']['tp']>base['tp']and r['dev']['pred']==base['pred']and r['positive']>=4 and r['worst']>=-5]
 best=max(good,key=lambda q:(q['dev']['tp'],q['worst'],-q['weight']),default=None)
 # Even if gate fails, evaluate strongest exploratory alternative frozen on development.
 fallback=max(arms,key=lambda q:(q['dev']['tp'],q['worst'],-q['weight']))
 out={'protocol':'All seven previously examined recordings are now development, not fresh validation. 144 prespecified settings; gate exact gain with same count, >=4/7 clip improvements and worst regression <=5 windows. True heldout files not read by select. Same audio candidates, one occupied position per string; no attacks/score generation.','base':base,'base_per_clip':baseline,'arms':len(arms),'passing':len(good),'selected':best,'exploratory':fallback,'top10':sorted(arms,key=lambda q:-q['dev']['tp'])[:10]}
 json.dump(out,open(P/'alias_frozen_selection.json','w'),indent=2);print(json.dumps(out,indent=2),flush=True)
def evaluate():
 sel=json.load(open(P/'alias_frozen_selection.json'));arm=sel['selected']or sel['exploratory'];f=tuple(arm['feature']);w=arm['weight'];o=arm['old_weight']
 data,excluded=prep(FRESH);out={'selection':sel,'excluded':excluded,'clips':{},'metrics':{}}
 assert data
 for k,v in data.items():
  out['clips'][k]={'audio':tally(v,None,0,0.),'old_visual':tally(v,None,0,2.),'alias':tally(v,f,w,o),'wrong_frequency':tally(v,f,w,o,wrong=4),'shuffled_string':tally(v,f,w,o,shuffle=True),'unconditioned':tally(v,(f[0],f[1],'unconditioned'),w,o)}
 for m in next(iter(out['clips'].values())):out['metrics'][m]=summary([v[m]for v in out['clips'].values()])
 # Conditional numerical test: actual strongest pitch equals the reference
 # and score only the observed physical lanes. No frequency is taken from GT
 # to construct evidence; reference only filters the score's correctness.
 diag=Counter()
 for k,(rr,ff) in data.items():
  observed=ff[f];lanes=4 if k.startswith('electric')else 6
  for i,row in enumerate(rr):
   if row['ref'] is None or row['ref'][1]not in row['p']:continue
   lane,p=row['ref'];x=observed[i,:lanes,p-40];wrong=observed[i,:lanes,p+4-40]
   if lane>=lanes:continue
   diag.update(eligible=1,correct_visual_rank=int(len(set(x))>1 and np.argmax(x)==lane),wrong_pitch_visual_rank=int(len(set(wrong))>1 and np.argmax(wrong)==lane),true_frequency_score_higher=int(x[lane]>wrong[lane]),tie=int(x[lane]==wrong[lane]))
 out['frequency_specific_diagnostic']=dict(diag)
 # Aggregate repeated windows by the 13 authored reference intervals per clip;
 # score segment coverage/majority, not fabricated event-onset metrics.
 segments=Counter()
 for k,(rr,ff) in data.items():
  by={}
  for i,row in enumerate(rr):
   if row['segment'] is None:continue
   a=by.setdefault(row['segment'],[0,0,0])
   a[0]+=1;a[1]+=row['ref']in assign(row,None,0,2.);a[2]+=row['ref']in assign(row,ff[f][i],w,o)
  for n,b,c in by.values():
   segments.update(intervals=1,baseline_any=int(b>0),alias_any=int(c>0),baseline_majority=int(b/n>=.5),alias_majority=int(c/n>=.5),baseline_all=int(b==n),alias_all=int(c==n),improved=int(c>b),regressed=int(c<b),unchanged=int(c==b))
 out['interval_level_diagnostic']=dict(segments)
 json.dump(out,open(P/'alias_fresh_result.json','w'),indent=2);print(json.dumps({k:v for k,v in out.items()if k!='selection'},indent=2),flush=True)
if __name__=='__main__':{'select':select,'eval':evaluate}[sys.argv[1]]()
