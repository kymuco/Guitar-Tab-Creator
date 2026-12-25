import unittest,numpy as np
from missed_note_audit import unmatched_wider,near_candidates,raw_evidence,sounding_others,summary_rows
def e(m,t):return {'midi':m,'onset_us':round(t*1e6),'offset_us':round((t+.3)*1e6),'position':(6,m-40)}
class AuditTest(unittest.TestCase):
 def test_widening_respects_already_matched(self):
  ref=[(.1,.4,40,6,0),(.2,.5,40,6,0)]
  self.assertEqual(unmatched_wider([e(40,.16)],ref,{0:1}),{})
 def test_widening_detects_late_output(self):
  ref=[(.1,.4,40,6,0)]
  self.assertEqual(unmatched_wider([e(40,.18)],ref,{}),{0:0})
 def test_widening_does_not_match_wrong_pitch(self):
  self.assertEqual(unmatched_wider([e(41,.18)],[(.1,.4,40,6,0)],{}),{})
 def test_candidate_pool_tolerance(self):
  g=[[e(40,.18)]]
  self.assertEqual(len(near_candidates(g,(.1,.4,40,6,0),.05)),0);self.assertEqual(len(near_candidates(g,(.1,.4,40,6,0),.1)),1)
 def test_sustain_vs_other_note(self):
  r=[(.1,.4,40,6,0),(.15,.3,45,5,0),(.6,.7,50,4,0)]
  self.assertEqual(len(sounding_others(r,0,.12)),1)
 def test_raw_activity_is_distinct_from_onset(self):
  raw={'times':np.arange(100)*.01,'note':np.zeros((100,88)),'onset':np.zeros((100,88))};raw['note'][10:20,19]=.7;tc=np.zeros((100,6,21))
  a=raw_evidence(raw,tc,(.1,.2,40,6,0));self.assertAlmostEqual(a[0],.7);self.assertEqual(a[2],0)
if __name__=='__main__':unittest.main()
