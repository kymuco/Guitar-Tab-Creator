import unittest, numpy as np
from candidate_union import pool_groups,choose,build_options
def e(m,t,u,s,f,source):
 return dict(midi=m,onset_us=t,offset_us=u,position=(s,f),source=source)
class T(unittest.TestCase):
 def test_time_alternatives_not_transitive(self):
  ev=[e(64,0,100000,1,0,'fixed'),e(64,30000,120000,2,5,'short'),e(64,60000,150000,1,0,'tc')]
  g=pool_groups(ev);self.assertEqual([len(x) for x in g],[2,1])
 def test_choose_alternative_time_and_position(self):
  g=[[e(64,0,200000,1,0,'fixed'),e(64,20000,120000,2,5,'short')]]
  pos=np.array([[0,-5,-9,-9,-9,-9],[-5,0,-9,-9,-9,-9.]])
  o,A,edges=build_options(g,np.array([-.5,3.]),pos,2)
  p,i=choose(o,A,edges,threshold=.5,weight=.7,method='graph')
  self.assertEqual(len(p),1);self.assertEqual(p[0]['onset_us'],20000);self.assertEqual(p[0]['position'],(2,5))
 def test_no_double_same_group(self):
  g=[[e(64,0,300000,1,0,'fixed'),e(64,20000,200000,2,5,'short')]]
  o,A,edges=build_options(g,np.array([3,3]),np.array([[0,0,-9,-9,-9,-9]]*2),2)
  p,i=choose(o,A,edges,.5,.7,'graph');self.assertEqual(len(p),1)
 def test_conflict_no_overlap(self):
  g=[[e(64,0,300000,1,0,'fixed')],[e(65,100000,400000,1,1,'tc')]]
  o,A,edges=build_options(g,np.array([4,3]),np.array([[0,-1,-8,-9,-9,-9]]*2),2)
  p,i=choose(o,A,edges,.5,.7,'graph')
  self.assertEqual(len(p),2);self.assertNotEqual(p[0]['position'][0],p[1]['position'][0])
if __name__=='__main__':unittest.main()
