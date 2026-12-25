import unittest,numpy as np
from learn_reselect import labels,select_learned_mods
from test_joint_reselect import event,mod
class LearnedModsTest(unittest.TestCase):
 def test_counterfactual_gain_vs_harm(self):
  e=event(64,1);correct=event(65,1,f=1,gi=1);wrong=event(66,1,f=2,gi=2);v={'base':[e],'mods':[mod(correct,0),mod(wrong,0)],'ref':[(.1,.3,65,1,1)]};g,h,w=labels(v);np.testing.assert_array_equal(g,[1,0]);np.testing.assert_array_equal(h,[0,0]);self.assertEqual(len(w),2)
 def test_harm_for_wrong_substitution(self):
  e=event(64,1);v={'base':[e],'mods':[mod(event(65,1,f=1,gi=1),0)],'ref':[(.1,.3,64,1,0)]};g,h,_=labels(v);self.assertEqual(g[0],0);self.assertEqual(h[0],1)
 def test_compatible_only(self):
  e=event(64,1);v={'base':[e],'mods':[mod(event(65,1,f=1,gi=1),0),mod(event(66,1,f=2,gi=2),0)]};out,k=select_learned_mods(v,np.array([[.9,.1],[.8,.1]]),(.5,.5,'all'));self.assertEqual(len(out),1);self.assertEqual(out[0]['midi'],65);self.assertEqual(k['replace'],1)
if __name__=='__main__':unittest.main()
