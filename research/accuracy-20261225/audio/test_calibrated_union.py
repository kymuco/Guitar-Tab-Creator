import unittest,numpy as np
from calibrated_union import residual_support, local_context
class T(unittest.TestCase):
 def test_residual_prefers_independent_template(self):
  y=np.array([1.,1.,0.]);n=np.array([[1.],[0.],[0.]])
  d=np.array([[0.,0.],[1.,0.],[0.,1.]])
  g=residual_support(y,n,d);self.assertGreater(g[0],g[1]);self.assertGreater(g[0],.4)
 def test_empty_nuisance(self):
  y=np.array([0.,1.]);d=np.eye(2);g=residual_support(y,np.empty((2,0)),d);self.assertGreater(g[1],.99);self.assertEqual(g[0],0.)
 def test_context_excludes_same_pitch_and_target(self):
  rep=[dict(midi=64,onset_us=0),dict(midi=64,onset_us=30000),dict(midi=60,onset_us=50000),dict(midi=67,onset_us=100000)]
  self.assertEqual(local_context(0,rep,np.array([3,2,2,2.])),[2])
if __name__=='__main__':unittest.main()
