"""Optional calibration integration for existing candidate groups.
No change to repository/production; callable research adapter, preserves ledger.
"""
from personal_calibration import *

def validate_bank(bank):
 if not isinstance(bank,dict):return False
 for s in range(6):
  for f in range(23):
   v=bank.get((s,f))
   if not isinstance(v,np.ndarray) or v.shape!=(NB,) or not np.isfinite(v).all() or (v<0).any() or np.linalg.norm(v)<1e-9:return False
 return True

def decode_personalized(groups,q,prior,y,bank=None):
 """Use original decoder unless a valid instrument profile & audio exist.
    q,prior are computed from real candidate variants; group ledger retained.
 """
 base,_=choose(*build_options(groups,q,prior,3),.55,1.,'greedy')
 def result(status,selected,info=None):
  return {'status':status,'selected':selected,'groups':groups,'info':info or {}}
 if bank is None:return result('baseline_no_calibration',base)
 if not validate_bank(bank):return result('baseline_invalid_calibration',base)
 if not len(y) or not np.isfinite(y).all():return result('baseline_no_observation',base)
 if not base:return result('calibrated_empty',base)
 try:
  score,stats=scores_for_events(base,y,bank)
  if not np.isfinite(score).all():return result('baseline_invalid_evidence',base)
  px=prior[[e['_idx']for e in base]]
  post,info=solve_graph(base,px+20*score,np.ones(len(base)),margin=.5,allow_drop=False,allow_trim=False)
  if not info['optimal']:return result('baseline_solver_unavailable',base)
  assert event_signature(post)==event_signature(base)
  return result('calibrated',post,dict(info,spectral=stats))
 except (RuntimeError,ValueError,np.linalg.LinAlgError):
  return result('baseline_calibration_unavailable',base)
