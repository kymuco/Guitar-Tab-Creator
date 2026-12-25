"""Feature-level stress of multi-string evidence. No audio/video mixtures are
created. Two independent real single-string windows are pooled by coordinatewise
max in normalized evidence space, only a decoder stress, NOT real polyphony."""
import numpy as np,json
from collections import defaultdict,Counter
from rate_stress import rows,P,OLD,FRESH
from alias_match_core import TUN
def samples(key,arm):
 rr,v=rows(key);z=v[arm];by=defaultdict(list)
 for i,r in rr:
  ref=r['ref']
  if ref is None or ref[1] not in r['p']:continue
  s,p=ref;x=z[i];out=np.zeros(6);out[:len(x)]=x[:,p-40]
  # only visible & playable strings. Candidate pitch came from audio model.
  allowed=np.arange(6)<len(x);allowed&=(p-TUN>=0)&(p-TUN<20)
  by[(s,p)].append((out,allowed))
 return by
def select(x,allowed,threshold):
 return set(np.flatnonzero(allowed&(x>=threshold)))
def mono(samples,threshold):
 c=Counter()
 for (s,p),windows in samples.items():
  for x,ok in windows:
   pred=select(x,ok,threshold)
   c.update(total=1,true=int(s in pred),exact=int(pred=={s}),false_multi=int(len(pred)>1),extras=len(pred-{s}),no_result=int(not pred))
 return c
def merge_samples(keys,arm):
 z=defaultdict(list)
 for k in keys:
  for i,v in samples(k,arm).items():z[i].extend(v)
 return z
def pairs(a,b,threshold):
 c=Counter()
 for (s,p),w1 in a.items():
  for (t,q),w2 in b.items():
   if s==t or p!=q:continue
   c['pitch_pairs']+=1;exact_count=0
   for j in range(5):
    x,ok=w1[round(j*(len(w1)-1)/4)];y,ok2=w2[round(j*(len(w2)-1)/4)]
    pred=select(np.maximum(x,y),ok&ok2,threshold)
    exact_count+=int(pred=={s,t})
    c.update(windows=1,both=int({s,t}<=pred),exact=int(pred=={s,t}),extra=int(bool(pred-{s,t})),one=int(len(pred&{s,t})==1),none=int(not pred&{s,t}))
   c.update(pairs_any=int(exact_count>0),pairs_majority=int(exact_count>=3))
 return dict(c)
def main():
 out={'protocol':'Numerical max of two isolated same-pitch real visual evidence vectors; no combined or simultaneous recording. Prior dev only threshold choice; previous fresh clips now repeated diagnostics. Candidate pitch must be heard independently in both samples. Five quantile pairings per matching pitch. Gate <=5% false multi and maximize mono exact on dev. No product change.','arms':{}}
 for arm in ['240_sample_200_snr','120_sample_200_snr','60_sample_200_snr','60_box_200_snr']:
  dev=merge_samples(OLD,arm);fresh=merge_samples([k for k in FRESH if k!='electric_A'],arm)
  choices=[];all_thresholds=[]
  for threshold in np.linspace(.05,1.,20):
   x=mono(dev,threshold);all_thresholds.append((x['false_multi'],-x['exact'],threshold,x))
   if x['false_multi']/max(x['total'],1)<=.05:choices.append((x['exact'],-threshold,x))
  if not choices:
   _,_,threshold,x=min(all_thresholds,key=lambda v:v[:3]);out['arms'][arm]={'blocked':'no nontrivial threshold met 5% false multi gate','lowest_false_multi_threshold':threshold,'development_mono':dict(x),'exploratory_not_accepted_fresh_mono':dict(mono(fresh,threshold)),'exploratory_not_accepted_feature_pairs':pairs(samples('acoustic_D2',arm),samples('acoustic_G2',arm),threshold)};continue
  _,nt,d=max(choices,key=lambda x:x[:2]);threshold=-nt
  a=samples('acoustic_D2',arm);b=samples('acoustic_G2',arm)
  out['arms'][arm]={'threshold':threshold,'development_mono':dict(d),'fresh_mono':dict(mono(fresh,threshold)),'feature_pairs':pairs(a,b,threshold)}
 json.dump(out,open(P/'unison_feature_stress_result.json','w'),indent=2);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
