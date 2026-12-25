import unittest,numpy as np
from residual_ledger import select,gains
from residual_learned import select_learned,targets,design
from test_residual_recovery import event

def row(m,s,gi=0,**kw):return dict(event(m,s),q=.8,raw_gain=.04,weighted_gain=.03,coeff=.2,bp=.6,bo=.5,rise=.2,sources=2,group_id=gi,prior=0.)|kw
class LedgerTest(unittest.TestCase):
 def test_numeric_gain(self):
  z=np.array([.6,.8,0.]);X=np.array([[1.],[0.],[0.]]);T=np.array([0.,1.,0.]);g,c=gains(z,X,T);self.assertAlmostEqual(g,.64);self.assertAlmostEqual(c,.8)
 def test_conflict_and_group(self):
  e=event(64,1);pp=[row(59,1),row(59,2),row(55,3)];out,n=select([e],pp,(.4,.01,'raw_gain',.2,1,1.));self.assertEqual(n,1);self.assertIn(e,out);self.assertEqual(out[1]['position'][0] if out[1]['midi']!=64 else out[0]['position'][0],2)
 def test_already_matched_not_positive(self):
  v={'ev':[event(64,1)],'ref':[(.1,.3,64,1,0),(.1,.3,59,2,0)],'proposals':[row(64,2),row(59,2,1),row(59,3,1)]};p,e,w=targets(v);np.testing.assert_array_equal(p,[0,1,1]);np.testing.assert_array_equal(e,[0,1,0]);self.assertEqual(design(v['proposals']).shape,(3,12))
 def test_learned_preserves_baseline(self):
  e=event(64,1);v={'ev':[e],'proposals':[row(59,1),row(59,2),row(55,3,1)]};out,n=select_learned(v,(.7,.5),np.array([[.99,.99],[.9,.9],[.1,.1]]));self.assertEqual(n,1);self.assertIn(e,out);self.assertTrue(any(x['position'][0]==2 for x in out))
if __name__=='__main__':unittest.main()
