import unittest
import numpy as np
from alias_match_core import alias_frequency,alias_masks,score_spectra,PITCHES
from alias_spectra import spectra
from alias_eval import assign

class Tests(unittest.TestCase):
 def test_nyquist_reflection(self):
  np.testing.assert_allclose(alias_frequency([0,50,120,150,240,330,440]),[0,50,120,90,0,90,40])
 def test_harmonic_alias_mask_normalized(self):
  hz=np.fft.rfftfreq(128,1/240);a=alias_masks([69],hz,48)
  self.assertAlmostEqual(float(a.sum()),1.,places=7);self.assertTrue(np.all(a[:,hz<8]==0));self.assertAlmostEqual(hz[a[0].argmax()],40.,delta=3.)
 def test_optical_matching_not_audio_generation(self):
  # Numeric image displacement samples only: candidate frequency 440 Hz
  # is aliased to 40 Hz at 240 fps.
  t=np.arange(240)/240;v=np.zeros((len(t),2,3));v[:,0,:]=np.sin(2*np.pi*440*t)[:,None];v[:,1,:]=np.sin(2*np.pi*80*t)[:,None]
  power,_=spectra(v,np.array([100]),48,nfft=128);hz=np.fft.rfftfreq(128,1/240)
  mask=alias_masks([69,73],hz,48);q=power@mask.T
  self.assertGreater(q[0,0,0],q[0,0,1])
 def test_quiet_no_nan_and_finite(self):
  hz=np.fft.rfftfreq(128,1/240);p=np.zeros((10,4,len(hz)));z=score_spectra(p,p,alias_masks(PITCHES,hz,48),np.arange(10)<3,hz)
  for a in z.values():self.assertTrue(np.isfinite(a).all());self.assertEqual(float(a.max()),0.)
 def test_no_candidate_no_proposal(self):
  r={'p':[],'pr':np.zeros((6,20)),'old':np.ones(6)}
  self.assertEqual(assign(r,np.ones((6,len(PITCHES))),2,2),[])
 def test_preserves_maximum_playable_count(self):
  r={'p':[59,64],'pr':np.zeros((6,20)),'old':np.ones(6)};v=np.ones((6,len(PITCHES)))
  a=assign(r,None,0,0);b=assign(r,v,2,2)
  self.assertEqual({p for s,p in a},{59,64});self.assertEqual({p for s,p in b},{59,64});self.assertEqual(len({s for s,p in b}),2)
 def test_pitch_specific_assignment(self):
  r={'p':[64],'pr':np.zeros((6,20)),'old':np.zeros(6)};r['pr'][5,0]=.8
  v=np.zeros((6,len(PITCHES)));v[4,64-40]=1
  self.assertEqual(assign(r,None),[(5,64)]);self.assertEqual(assign(r,v,2),[(4,64)])
 def test_wrong_frequency_control_keeps_pitch(self):
  r={'p':[64],'pr':np.zeros((6,20)),'old':np.zeros(6)};v=np.zeros((6,len(PITCHES)));v[3,68-40]=1
  self.assertEqual(assign(r,v,2,wrong=4),[(3,64)])
if __name__=='__main__':unittest.main()
