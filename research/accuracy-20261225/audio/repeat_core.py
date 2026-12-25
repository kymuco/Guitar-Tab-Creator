"""A new attack requires an actual acoustic peak. Never invent a second note
from duration or from gaps in a score. Numeric analysis only."""
import numpy as np
from scipy.signal import find_peaks

def peak_indices(values,min_height=.20,min_prominence=.035,distance=2):
 if not len(values):return np.empty(0,dtype=int)
 ix,_=find_peaks(values,height=min_height,prominence=min_prominence,distance=distance)
 return ix
def distinct_peak(ts,values,new_index,old_time,min_gap=.035,peak_tolerance=.045,valley_ratio=.65):
 peaks=peak_indices(values,.25,.04,2);c=[i for i in peaks if abs(ts[i]-old_time)<=peak_tolerance and i!=new_index]
 if not c:return False
 j=min(c,key=lambda i:abs(ts[i]-old_time));t=ts[new_index]
 if abs(ts[j]-t)<min_gap:return False
 a,b=sorted([j,new_index]);valley=float(np.min(values[a:b+1]))
 return bool(valley<=valley_ratio*min(values[j],values[new_index]))
def append_attacks(base,proposals,prob,raw,threshold,min_sep=.035,valley=.65):
 # Maintain immutable base pitch/time positions in the pitch ledger. New events
 # may be held at the assignment stage; never suppress an existing attack here.
 out=list(base);added=[]
 ts=raw['times']
 for i in np.argsort(-np.asarray(prob),kind='stable'):
  if prob[i]<threshold:break
  c=proposals[i];t=c['onset_us']/1e6;m=c['midi'];same=[a for a in out if a['midi']==m]
  nearest=min(same,key=lambda a:abs(a['onset_us']/1e6-t),default=None)
  if nearest:
   old=nearest['onset_us']/1e6;gap=abs(old-t)
   if gap<min_sep:continue
   if gap<.1 and not distinct_peak(ts,raw['onset'][:,m-21],c['peak_index'],old,min_sep,.045,valley):continue
  p={k:c[k]for k in ['_idx','midi','onset_us','offset_us','source']};p.update(pitch_confidence=float(prob[i]),anchored=False,repeat_nearby=bool(nearest and abs(nearest['onset_us']/1e6-t)<.1))
  out.append(p);added.append(p)
 return sorted(out,key=lambda e:(e['onset_us'],e['midi'],e['_idx'])),added
