import unittest,numpy as np
from joint_reselect import blockers,apply_mod,feasible,mod_conflict,select_mods,refs_classify

def event(m,s,t=100000,u=300000,f=0,gi=0):return {'midi':m,'position':(s,f),'onset_us':t,'offset_us':u,'group_id':gi,'_idx':gi,'prior':0.,'q':.9}
def mod(p,i,kind='replace',**kw):return {'event':p,'block':i,'kind':kind,'rp':.99,'re':.99,'delta':.2,'oldq':.5,'oldbo':.2,'gap':0.,'same_pitch':False}|kw
class CounterfactualTest(unittest.TestCase):
 def test_swap_releases_string(self):
  e=event(64,1);p=event(65,1,f=1);self.assertEqual(blockers([e],p),[0]);out=apply_mod([e],mod(p,0));self.assertEqual(out,[p]);self.assertTrue(feasible(out))
 def test_trim_preserves_first_attack(self):
  e=event(64,1,0,500000);p=event(65,1,200000,400000,f=1);out=apply_mod([e],mod(p,0,'trim'));self.assertEqual(len(out),2);self.assertEqual(out[0]['onset_us'],0);self.assertEqual(out[0]['offset_us'],195000);self.assertTrue(feasible(out))
 def test_two_mods_touch_same_event(self):
  e=event(64,1);a=mod(event(65,1,gi=1),0);b=mod(event(66,1,gi=2),0);self.assertTrue(mod_conflict([e],a,b))
 def test_greedy_and_milp_guard(self):
  e=event(64,1);a=mod(event(65,1,gi=1),0);b=mod(event(66,1,gi=2),0);g,c=select_mods([e],[a,b],('swap',.85,0,2.,.25));m,d=select_mods([e],[a,b],('swap',.85,0,2.,.25),'milp');self.assertEqual(len(g),1);self.assertEqual(len(m),1);self.assertEqual(c['replace'],1);self.assertEqual(d['replace'],1)
 def test_weak_evidence_never_replaces(self):
  e=event(64,1);a=mod(event(65,1,gi=1),0,rp=.2,re=.2);out,_=select_mods([e],[a],('swap',.85,0,2.,.25));self.assertEqual(out,[e])
 def test_diagnostic_separates_missing_pool(self):
  e=event(64,1);v=event(65,1,f=1);r=[(.1,.3,65,1,1),(.6,.8,67,1,3)];z=np.zeros((1,6));d=refs_classify([e],[[v]],np.array([1.]),z,r);self.assertEqual(d['missing'],2);self.assertEqual(d['candidate50'],1);self.assertEqual(d['no_candidate50'],1);self.assertEqual(d['true_position_blocked'],1)
if __name__=='__main__':unittest.main()
