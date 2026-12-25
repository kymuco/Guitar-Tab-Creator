import unittest
import numpy as np
from vibration_features import local_delta,spec_windows
from audiovisual_window_eval import assign,mask_assign,remap

class Tests(unittest.TestCase):
 def test_static_frame_has_no_motion(self):
  im=np.arange(35,dtype=np.uint8)[None,None,None,:]
  p=np.tile(im,(48,4,3,1))
  q=local_delta(p)
  for name in ['center_abs','relative_shift','local_shift','signed_local']:self.assertTrue(np.allclose(q[name],0),name)
 def test_common_shift_does_not_create_relative_evidence(self):
  # Numeric toy image strips, identical linearized displacement of all strips.
  x=np.arange(35,dtype=float)
  a=(100+40*np.cos(x*.45))[None,None,None,:]
  p=np.tile(a,(3,4,4,1));p[1:]=np.roll(p[1:],1,axis=-1);p=p.astype(np.uint8)
  q=local_delta(p);self.assertLess(float(abs(q['relative_shift'][1]).mean()),float(abs(q['center_shift'][1]).mean())+.01)
 def test_optical_periodic_motion_features_finite(self):
  # Numeric toy image-displacement series, not audio.
  x=np.zeros((72,4,5));x[::2,1,:]=1.
  a,b,c,d=spec_windows(x,np.array([24,48]),24,240)
  self.assertEqual(a.shape,(2,4));self.assertTrue(np.isfinite(d).all());self.assertGreater(a[:,1].sum(),0.)
 def test_audio_pitch_preserved_and_no_new_pitch(self):
  p={55:.9,64:.9};pr=np.zeros((6,20));v=np.zeros(6)
  x=assign(p,pr,v,0);y=assign(p,pr,np.array([0,0,0,1,1,0]),2)
  self.assertEqual({k[1]for k in x},{55,64});self.assertEqual({k[1]for k in y},{55,64})
  self.assertEqual(len({k[0]for k in y}),len(y))
  self.assertEqual(assign({},pr,np.ones(6),2),[])
 def test_visual_evidence_changes_only_assignment(self):
  p={64:.9};pr=np.zeros((6,20));pr[5,0]=.9
  v=np.zeros(6);v[4]=1
  self.assertEqual(assign(p,pr,v,0),[(5,64)])
  self.assertEqual(assign(p,pr,v,2),[(4,64)])
 def test_unseen_strings_remain_available(self):
  pr=np.zeros((6,20));pr[5,0]=.9
  self.assertEqual(assign({64:.9},pr,np.zeros(6),2),[(5,64)])
 def test_horizontal_camera_physical_order(self):
  a=np.arange(6);self.assertEqual(remap('acoustic_D',a).tolist(),[5,4,3,2,1,0]);self.assertEqual(remap('electric_G',a).tolist(),[0,1,2,3,4,5])
 def test_no_sound_from_optical_mask_only(self):
  self.assertEqual(mask_assign({},np.ones((6,20)),np.ones(6,bool)),[])
if __name__=='__main__':unittest.main()
