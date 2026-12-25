"""Non-destructive, pair-specific extension of an existing acoustic hypothesis ledger.
No music generation or original score reconstruction; only pre-existing observed candidates.
Experimental; never automatically applied to a repository or user output.
"""
import numpy as np
TUN=[64,59,55,50,45,40]
HARM=(0,12,19,24,28,31,36)
def pair_support(raw,a,b,mode='strict'):
 p=int(a['midi']);q=int(b['midi'])
 if abs(p-q) in HARM or not (40<=p<=84 and 40<=q<=84):return False
 t=b['onset_us']/1e6;ts=np.asarray(raw['times'])
 # Existing observed partner must be sounding in the candidate's local window,
 # or its attack must be close. The pair itself must carry joint evidence.
 if a['onset_us']>b['onset_us']+65000 or a['offset_us']<b['onset_us']+15000:return False
 k=(ts>=t+.005)&(ts<=t+.125)&(ts<=a['offset_us']/1e6+.025)
 if k.sum()<3:return False
 x=raw['note'][k,p-21];y=raw['note'][k,q-21];co=np.minimum(x,y);rel=co/np.maximum(np.maximum(x,y),1e-8)
 strict=bool(np.sum((co>=.5)&(rel>=.75))>=3)
 base=bool(np.sum((co>=.35)&(rel>=.85))>=2)
 relaxed=bool(np.sum((co>=.35)&(rel>=.75))>=2)
 if mode=='strict':return base or strict
 if mode=='new_strict':return strict
 if mode=='base':return base
 if mode=='review':return base or relaxed
 raise ValueError(mode)
def duplicate(a,b):
 if a['midi']!=b['midi']:return False
 return abs(a['onset_us']-b['onset_us'])<100000 or min(a['offset_us'],b['offset_us'])-max(a['onset_us'],b['onset_us'])>25000
def eligible(raw,base,c,mode,minimum_onset=.35):
 if c['offset_us']<=c['onset_us']+35000 or any(duplicate(a,c)for a in base):return False
 m=c['midi'];t=c['onset_us']/1e6;ts=raw['times'];k=abs(ts-t)<=.040
 if not k.any() or np.max(raw['onset'][k,m-21])<minimum_onset:return False
 return any(pair_support(raw,a,c,mode) for a in base)
def conflict(a,b):
 return a['position'][0]==b['position'][0] and (min(a['offset_us'],b['offset_us'])-max(a['onset_us'],b['onset_us'])>30000 or abs(a['onset_us']-b['onset_us'])<25000)
def append_guarded(base,cands):
 out=list(base);adds=[]
 for e,prob,positions in sorted(cands,key=lambda x:(-x[1],x[0]['onset_us'],x[0]['midi'],x[0]['_idx'])):
  if any(duplicate(a,e)for a in out):continue
  for s,f in positions:
   if not (1<=s<=6 and 0<=f<=22 and TUN[s-1]+f==e['midi']):continue
   v=dict(e,position=(int(s),int(f)),pitch_confidence=float(prob),assignment_status='resolved',duration_trimmed=False,guard_candidate=True,auto_apply=False)
   if any(conflict(v,a)for a in out):continue
   out.append(v);adds.append(v);break
 return sorted(out,key=lambda x:(x['onset_us'],x['midi'],x['_idx'])),adds
