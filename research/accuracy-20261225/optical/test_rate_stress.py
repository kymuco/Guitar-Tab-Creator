import unittest,numpy as np
from rate_stress import frames
from alias_match_core import alias_frequency,alias_masks
from unison_feature_stress import select,pairs,mono
class RateTests(unittest.TestCase):
 def test_subsample(self):
  p=np.arange(24).reshape(8,3);np.testing.assert_equal(frames(p,60,'sample'),p[::4])
 def test_exposure(self):
  p=np.arange(24).reshape(8,3);np.testing.assert_allclose(frames(p,60,'box'),p.reshape(2,4,3).mean(1))
 def test_freq_folding(self):
  np.testing.assert_allclose(alias_frequency([80,140,180],60),[20,20,0])
 def test_masks(self):
  hz=np.fft.rfftfreq(128,1/60);m=alias_masks(np.arange(40,93),hz,12,fs=60);self.assertTrue(np.isfinite(m).all());self.assertTrue((m[:,hz<8]==0).all())
 def test_visibility(self):
  self.assertEqual(select(np.array([.9,.95,1.]),np.array([True,True,False]),.8),{0,1})
 def test_unison_pair(self):
  ok=np.array([True,True,True]);a={(0,50):[(np.array([.9,.1,.2]),ok)]};b={(1,50):[(np.array([.1,.9,.1]),ok)]};r=pairs(a,b,.8);self.assertEqual(r['exact'],5);self.assertEqual(r['pitch_pairs'],1);self.assertEqual(r['pairs_any'],1);self.assertEqual(r['pairs_majority'],1)
 def test_mono_extra(self):
  x=mono({(0,50):[(np.array([.9,.9,.1]),np.ones(3,bool))]},.8);self.assertEqual(x['false_multi'],1);self.assertEqual(x['exact'],0)
if __name__=='__main__':unittest.main()
