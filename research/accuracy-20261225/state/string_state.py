"""Experimental string-state review sidecar. Not a transcription engine.
Independent physical observations must be supplied by a calibrated sensor;
unknown is not false. Does not change or generate audio/score events."""
from dataclasses import dataclass
from collections import defaultdict
from math import isfinite

@dataclass(frozen=True)
class StringObservation:
 string:int
 fret:int|None
 geometry:float|None
 pressed:bool|None
 contact:bool|None
 mute:str # none / partial / full / unknown
 vibration:float|None # independent per-string vibration witness, not mixed pitch
 attack:bool|None # external attack observation; never inferred from contact

@dataclass(frozen=True)
class Proposal:
 string:int
 fret:int
 pitch:int
 confidence:float
 attack_observed:bool|None
 auto_apply:bool=False

@dataclass(frozen=True)
class Unresolved:
 string:int
 fret:int|None
 reason:str

@dataclass(frozen=True)
class Result:
 proposals:tuple=()
 unresolved:tuple=()

def strong(x,threshold):
 return isinstance(x,(int,float)) and not isinstance(x,bool) and isfinite(x) and threshold<=x<=1.

def review_states(pitches,observations,*,tuning=(64,59,55,50,45,40),geometry_min=.8,vibration_min=.9,pitch_min=.35):
 """Sidecar proposals only. One active position per string; same pitch on two
 different strings is allowed iff each has its own independent vibration
 witness. No attack, duration, new pitch or auto-application inferred."""
 grouped=defaultdict(list);unresolved=[]
 for o in observations:
  def reject(reason):unresolved.append(Unresolved(o.string,o.fret,reason))
  if not isinstance(o.string,int) or not 1<=o.string<=len(tuning) or not isinstance(o.fret,int) or not 0<=o.fret<=24:
   reject('invalid_position');continue
  if not strong(o.geometry,geometry_min):reject('uncertain_geometry');continue
  if o.fret>0 and o.pressed is not True:reject('not_confirmed_pressed');continue
  if o.mute=='full':reject('fully_muted');continue
  if not strong(o.vibration,vibration_min):reject('no_independent_vibration');continue
  p=tuning[o.string-1]+o.fret
  if not strong(pitches.get(p),pitch_min):reject('missing_audio_pitch');continue
  grouped[o.string].append(Proposal(o.string,o.fret,p,min(o.geometry,o.vibration,pitches[p]),o.attack))
 out=[]
 for s,vs in sorted(grouped.items()):
  positions={(v.fret,v.pitch)for v in vs}
  if len(positions)>1:
   unresolved.extend(Unresolved(v.string,v.fret,'inconsistent_same_string')for v in vs);continue
  out.append(max(vs,key=lambda v:v.confidence))
 return Result(tuple(out),tuple(unresolved))
