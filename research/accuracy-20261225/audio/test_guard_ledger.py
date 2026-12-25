import unittest,numpy as np
from guard_ledger_core import pair_support,eligible,append_guarded
T=np.arange(80)*.01
def event(i,m,t,u,pos=None):
 v={'_idx':i,'midi':m,'onset_us':int(t*1e6),'offset_us':int(u*1e6),'source':'observed','pitch_confidence':.8}
 if pos:v['position']=pos
 return v
class Tests(unittest.TestCase):
 def raw(self):
  return {'times':T,'note':np.zeros((len(T),88)),'onset':np.zeros((len(T),88))}
 def test_pair_itself_must_be_supported(self):
  r=self.raw();r['note'][20:35,29]=.9;r['note'][20:35,33]=.8
  a=event(1,50,.2,.5,(4,0));b=event(2,54,.2,.5);c=event(3,57,.2,.5)
  self.assertTrue(pair_support(r,a,b,'strict'));self.assertFalse(pair_support(r,a,c,'strict'))
 def test_harmonic_exclusion(self):
  r=self.raw();r['note'][20:35,29]=.9;r['note'][20:35,41]=.8
  self.assertFalse(pair_support(r,event(1,50,.2,.5),event(2,62,.2,.5),'strict'))
 def test_onset_required(self):
  r=self.raw();r['note'][20:35,29]=.9;r['note'][20:35,33]=.8
  a=event(1,50,.2,.5,(4,0));b=event(2,54,.2,.5)
  self.assertFalse(eligible(r,[a],b,'strict',.35))
  r['onset'][20,33]=.8;self.assertTrue(eligible(r,[a],b,'strict',.35))
 def test_same_pitch_duplicate(self):
  r=self.raw();a=event(1,54,.2,.5,(4,4));b=event(2,54,.24,.5);r['onset'][24,33]=.9
  self.assertFalse(eligible(r,[a],b,'strict',.35))
 def test_frozen_positions_and_conflicts(self):
  a=event(1,50,.2,.5,(4,0));b=event(2,54,.2,.5);c=event(3,57,.2,.5)
  cand=[(b,.8,[(4,4),(5,9)]),(c,.7,[(5,12),(3,2)])]
  out,adds=append_guarded([a],cand)
  self.assertEqual(out[0],a);self.assertEqual([x['position']for x in adds],[(5,9),(3,2)])
  self.assertEqual(len(out),3)
 def test_hold_if_no_free_position(self):
  a=event(1,50,.2,.5,(4,0));b=event(2,54,.2,.5);out,adds=append_guarded([a],[(b,.8,[(4,4)])]);self.assertEqual(out,[a]);self.assertEqual(adds,[])
if __name__=='__main__':unittest.main()
