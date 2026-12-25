import unittest,numpy as np
from unittest.mock import patch
from personalized_decode import decode_personalized, validate_bank
from personal_calibration import NB
class T(unittest.TestCase):
 def setUp(self):
  self.e=dict(midi=64,onset_us=0,offset_us=200000,position=(1,0),source='fixed',_idx=0)
  self.g=[[self.e]];self.q=np.array([3.]);self.z=np.array([[0.,-.5,-4.,-4.,-4.,-4.]])
 def test_no_profile_matches_original(self):
  r=decode_personalized(self.g,self.q,self.z,np.empty(0),None)
  self.assertEqual(r['status'],'baseline_no_calibration');self.assertEqual(r['selected'][0]['position'],(1,0))
  self.assertEqual(len(r['groups']),1)
 def test_bad_profile_fails_closed(self):
  r=decode_personalized(self.g,self.q,self.z,np.empty(0),{})
  self.assertEqual(r['status'],'baseline_invalid_calibration');self.assertEqual(r['selected'][0]['position'],(1,0))
 def test_calibrated_position_keeps_attack_and_ledger(self):
  bank={(s,f):np.ones(NB)/np.sqrt(NB)for s in range(6)for f in range(23)}
  with patch('personalized_decode.scores_for_events',return_value=(np.array([[-1.,0.,-1.,-1.,-1.,-1.]]),{})):
   r=decode_personalized(self.g,self.q,self.z,np.ones(2048),bank)
  self.assertEqual(r['status'],'calibrated');self.assertEqual(r['selected'][0]['position'],(2,5))
  self.assertEqual(r['selected'][0]['onset_us'],0);self.assertEqual(r['selected'][0]['offset_us'],200000)
  self.assertEqual(r['groups'][0][0]['position'],(1,0))
if __name__=='__main__':unittest.main()
