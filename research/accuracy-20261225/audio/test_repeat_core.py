import unittest,numpy as np
from repeat_core import distinct_peak,append_attacks,peak_indices
class RepeatTest(unittest.TestCase):
 def setUp(self):
  self.ts=np.arange(50)*.01;self.v=np.zeros(50);self.v[10]=.9;self.v[16]=.8
 def test_distinct_observed_peaks(self):self.assertTrue(distinct_peak(self.ts,self.v,16,.1))
 def test_single_peak_cannot_be_two(self):
  self.v[10]=0
  self.assertFalse(distinct_peak(self.ts,self.v,16,.1))
 def test_broad_one_attack_rejected(self):
  self.v[11:16]=.75;self.v[13]=.72
  self.assertFalse(distinct_peak(self.ts,self.v,16,.1))
 def test_preserve_base_and_add_repeat(self):
  base=[{'_idx':0,'midi':64,'onset_us':100000,'offset_us':400000,'source':'old'}];p=[{'_idx':1,'midi':64,'onset_us':160000,'offset_us':250000,'source':'peak','peak_index':16}];raw={'times':self.ts,'onset':np.zeros((len(self.ts),88))};raw['onset'][:,43]=self.v
  a,b=append_attacks(base,p,[.9],raw,.5)
  self.assertEqual(len(a),2);self.assertEqual(len(b),1);self.assertEqual(a[0],base[0])
 def test_too_close_rejected(self):
  base=[{'_idx':0,'midi':64,'onset_us':150000,'offset_us':400000,'source':'old'}];p=[{'_idx':1,'midi':64,'onset_us':160000,'offset_us':250000,'source':'peak','peak_index':16}];raw={'times':self.ts,'onset':np.zeros((len(self.ts),88))}
  a,b=append_attacks(base,p,[.9],raw,.5);self.assertEqual(len(a),1);self.assertEqual(len(b),0)
 def test_no_peak_on_silence(self):self.assertEqual(len(peak_indices(np.zeros(50))),0)
if __name__=='__main__':unittest.main()
