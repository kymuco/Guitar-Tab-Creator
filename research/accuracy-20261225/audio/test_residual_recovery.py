import unittest,numpy as np
from residual_recovery import add,fit_known,chord_completeness,attack_groups

def event(m,s,t=100000,u=300000): return {'midi':m,'position':(s,0),'onset_us':t,'offset_us':u}
def proposal(m,s,**kwargs): return dict(event(m,s),gain=.1,gain2=.08,coeff=.3,coeff2=.2,bp=.7,rise=.2,group=2,anchor_us=100000,source='residual')|kwargs
ARM=(.01,.1,.2,.05,1,1)
class TestResidual(unittest.TestCase):
 def test_fit(self):
  y=np.array([.6,.8,0.]);x=np.array([[1.],[0.],[0.]]);r,a=fit_known(y,x);np.testing.assert_allclose(r,[0,.8,0]);np.testing.assert_allclose(a,[.6])
 def test_add_preserves_base(self):
  e=event(64,1);out,adds=add([e],[proposal(59,2)],ARM);self.assertEqual(len(adds),1);self.assertIn(e,out);self.assertEqual(len(out),2)
 def test_duplicate_conflict(self):
  e=event(64,1);out,adds=add([e],[proposal(64,2),proposal(59,1)],ARM);self.assertEqual(out,[e]);self.assertFalse(adds)
 def test_weak_second_window(self):
  out,adds=add([],[proposal(64,1,gain2=.0001)],ARM);self.assertFalse(adds)
 def test_one_per_group(self):
  out,adds=add([],[proposal(64,1),proposal(59,2)],ARM);self.assertEqual(len(adds),1)
 def test_chord_missing(self):
  r=[(.1,.3,64,1,0),(.11,.3,59,2,0)];self.assertEqual(chord_completeness([event(64,1)],r),(1,0,0));self.assertEqual(chord_completeness([event(64,1),event(59,2)],r),(1,1,1))
if __name__=='__main__':unittest.main()
