import unittest
from joint_decode import *
class Tests(unittest.TestCase):
 def test_video_absent_falls_back(self):
  row={'cs':[(1,2),(2,7)],'audio':np.array([.15,.8]),'geo':geometry([(1,2),(2,7)],None,None)}
  np.testing.assert_allclose(calc_cost(row,0,0,.65),calc_cost(row,1.5,1,.65))
 def test_outside_region_not_removed(self):
  row={'cs':[(1,2),(2,7)],'audio':np.array([.015,.99]),'geo':geometry([(1,2),(2,7)],(1,3),None),'e':{'midi':66,'onset_us':100000,'offset_us':200000}}
  p=decode([row],1.5,1,.65,False)[0];self.assertEqual(p['position'],(2,7));self.assertEqual(p['alternatives'],[(1,2),(2,7)])
 def test_chord_distinct_strings_when_feasible(self):
  rows=[]
  for j in (0,1):
   cs=[(1,2+j),(2,7+j)];rows.append({'e':{'midi':66+j,'onset_us':100000+j*12000,'offset_us':300000},'cs':cs,'audio':np.array([.8,.7]),'geo':geometry(cs,None,None)})
  p=decode(rows,1,1,.65,True);self.assertEqual(len({e['position'][0]for e in p}),2);self.assertEqual(len(p),2)
 def test_open_string_not_penalized(self):
  self.assertEqual(geometry([(1,0)],(8,12),np.zeros((4,2))).tolist(),[[0.,0.]])
 def test_no_region_beyond_time_window(self):
  self.assertEqual(video_at([[1.,(1,5),[[0,0]]*4]],3.),(None,None))
if __name__=='__main__':unittest.main()
