import unittest
from string_state import StringObservation, review_states

def obs(s,f,*,geometry=.99,press=True,contact=True,mute='none',vibration=.99,attack=True):
 return StringObservation(s,f,geometry,press,contact,mute,vibration,attack)

class StateTests(unittest.TestCase):
 def test_contact_without_vibration_cannot_create(self):
  v=review_states({64:.99},[obs(1,0,vibration=None),obs(2,5,vibration=.05)])
  self.assertEqual(v.proposals,())
 def test_unison_requires_two_independent_physical_witnesses(self):
  v=review_states({64:.9},[obs(1,0),obs(2,5)])
  self.assertEqual({(x.string,x.fret,x.pitch)for x in v.proposals},{(1,0,64),(2,5,64)})
 def test_unison_unknown_second_abstains(self):
  v=review_states({64:.9},[obs(1,0),obs(2,5,vibration=None)])
  self.assertEqual([(x.string,x.fret)for x in v.proposals],[(1,0)])
 def test_full_mute_not_pitched(self):
  self.assertEqual(review_states({64:.96},[obs(1,0,mute='full')]).proposals,())
 def test_partial_mute_can_sound(self):
  self.assertEqual(len(review_states({64:.96},[obs(1,0,mute='partial')]).proposals),1)
 def test_legato_no_pick_contact(self):
  self.assertEqual(len(review_states({64:.96},[obs(2,5,contact=False,attack=False)]).proposals),1)
 def test_fret_contact_not_press(self):
  self.assertEqual(review_states({64:.96},[obs(2,5,press=False)]).proposals,())
 def test_open_without_press(self):
  self.assertEqual(len(review_states({64:.96},[obs(1,0,press=False)]).proposals),1)
 def test_no_pitch_evidence_is_unresolved(self):
  v=review_states({64:.9},[obs(2,7)])
  self.assertEqual(v.proposals,())
  self.assertEqual(v.unresolved[0].reason,'missing_audio_pitch')
 def test_inconsistent_same_string_abstains(self):
  self.assertEqual(review_states({64:.9,66:.9},[obs(2,5),obs(2,7)]).proposals,())
 def test_uncertain_geometry_abstains(self):
  self.assertEqual(review_states({64:.9},[obs(2,5,geometry=.4)]).proposals,())
 def test_no_automatic_edits(self):
  self.assertFalse(review_states({64:.9},[obs(1,0)]).proposals[0].auto_apply)
 def test_invalid_string_or_fret(self):
  for x in [obs(7,0),obs(1,99)]:self.assertEqual(review_states({64:.9},[x]).proposals,())
 def test_supporting_pitch_is_not_replaced(self):
  p={64:.99,67:.95};copy=dict(p);review_states(p,[obs(2,5)]);self.assertEqual(p,copy)

if __name__=='__main__':unittest.main()
