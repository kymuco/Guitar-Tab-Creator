import unittest,numpy as np
from joint_conflict_graph import solve_graph, conflict
def e(m,t,u,s,f):
 return dict(midi=m,onset_us=t,offset_us=u,position=(s,f),alternatives=[])
class T(unittest.TestCase):
 def test_no_drop_can_swap(self):
  ev=[e(64,0,300000,1,0),e(64,10000,300000,2,5)]
  score=np.array([[0,3,-20,-20,-20,-20],[4,0,-20,-20,-20,-20.]])
  out,info=solve_graph(ev,score,np.array([3,3]),margin=.2,allow_drop=False,allow_trim=False)
  self.assertEqual([x['position'] for x in out],[(2,5),(1,0)])
  self.assertEqual(info['removed'],0)
 def test_drop_releases_string(self):
  ev=[e(64,0,300000,1,0),e(59,0,300000,2,0)]
  score=np.array([[-4,0,-10,-10,-10,-10],[-20,0,-10,-10,-10,-10.]])
  out,info=solve_graph(ev,score,np.array([3,-2]),margin=.1,allow_drop=True,allow_trim=False)
  self.assertEqual(len(out),1);self.assertEqual(out[0]['position'],(2,5));self.assertEqual(out[0]['midi'],64)
  self.assertEqual(info['removed'],1)
 def test_trim_only_when_needed(self):
  ev=[e(64,0,200000,1,0),e(64,100000,300000,2,5)]
  score=np.array([[0,-5,-20,-20,-20,-20],[0,-5,-20,-20,-20,-20]])
  out,info=solve_graph(ev,score,np.array([5,5]),margin=.1,allow_drop=False,allow_trim=True)
  self.assertEqual(len(out),2);self.assertEqual(out[0]['offset_us'],100000);self.assertEqual(info['trimmed'],1)
  self.assertFalse(conflict(out[0]['onset_us'],out[0]['offset_us'],out[1]['onset_us'],out[1]['offset_us']))
 def test_invalid_fret_excluded(self):
  ev=[e(40,0,200000,6,0)]
  out,info=solve_graph(ev,np.array([[100,100,100,100,100,0.]]),np.array([3]),margin=0,allow_drop=False,allow_trim=False)
  self.assertEqual(out[0]['position'],(6,0))
 def test_empty(self):
  a,b=solve_graph([],np.empty((0,6)),np.empty(0));self.assertEqual(a,[])
if __name__=='__main__':unittest.main()
