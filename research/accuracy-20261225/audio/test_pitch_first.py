import unittest,numpy as np
from pitch_first_core import select_pitch,assign_positions,attack_key

def e(i,m,t,u,**kw):return {'_idx':i,'midi':m,'onset_us':t,'offset_us':u,'source':'short',**kw}
class PitchFirst(unittest.TestCase):
 def test_no_position_needed(self):
  a=e(0,64,100000,300000);b=e(1,59,100000,300000)
  out=select_pitch([[a],[b]],np.array([.9,.9]),.5,40000)
  self.assertEqual(len(out),2);self.assertTrue(all('position'not in r for r in out))
 def test_independence_from_invalid_position_hint(self):
  a=e(0,64,100000,300000,position=(99,99))
  out=select_pitch([[a]],np.array([.9]),.5,40000)
  self.assertEqual(len(out),1);self.assertNotIn('position',out[0])
 def test_group_capacity_and_same_pitch_duplicate(self):
  a=e(0,64,100000,300000);b=e(1,64,120000,300000);c=e(2,64,130000,310000)
  out=select_pitch([[a,b],[c]],np.array([.7,.9,.8]),.5,40000)
  self.assertEqual([x['_idx'] for x in out],[1])
 def test_repeat_survives_sustain(self):
  a=e(0,64,100000,500000);b=e(1,64,230000,400000)
  self.assertEqual(len(select_pitch([[a],[b]],np.array([.8,.9]),.5,40000)),2)
 def test_anchors_not_dropped(self):
  a=e(0,64,100000,300000,position=(1,0));b=e(1,59,100000,300000)
  out=select_pitch([[a],[b]],np.array([.1,.9]),.5,40000,anchors=[a])
  self.assertEqual(len(out),2);self.assertTrue(out[1]['anchored']or out[0]['anchored'])
 def test_assignment_preserves_attacks(self):
  ev=[e(0,64,100000,300000),e(1,59,100000,300000)];z=np.zeros((2,6));out,held,info=assign_positions(ev,z,allow_trim=False)
  self.assertEqual(len(out),2);self.assertFalse(held);self.assertEqual({attack_key(x)for x in out},{attack_key(x)for x in ev});self.assertNotEqual(out[0]['position'][0],out[1]['position'][0])
 def test_unassignable_remains_held_not_lost(self):
  # Two low E attacks at same time can use only one string, no valid assignment for both.
  ev=[e(0,40,100000,300000),e(1,40,110000,300000)];out,held,info=assign_positions(ev,np.zeros((2,6)),allow_trim=False)
  self.assertEqual(len(out),1);self.assertEqual(len(held),1);self.assertEqual({attack_key(x)for x in out+held},{attack_key(x)for x in ev})
 def test_trim_preserves_new_attacks(self):
  ev=[e(0,40,100000,500000),e(1,40,250000,400000)]
  out,held,info=assign_positions(ev,np.zeros((2,6)),allow_trim=True)
  self.assertEqual(len(out),2);self.assertFalse(held);self.assertEqual(out[0]['offset_us'],250000)
if __name__=='__main__':unittest.main()
