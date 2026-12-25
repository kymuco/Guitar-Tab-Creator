import unittest,numpy as np
from fresh_gt_verify import frozen_predict,combine,metrics
from residual_learned import design
class FrozenTest(unittest.TestCase):
 def test_frozen_logits(self):
  p={'q':.6,'raw_gain':.01,'weighted_gain':.02,'coeff':.3,'bp':.8,'bo':.5,'rise':.1,'sources':2,'prior':-.5,'offset_us':200000,'onset_us':100000,'midi':64,'position':(1,0)}
  w={'mean':np.zeros(12),'scale':np.ones(12),'pitch_coef':np.zeros((1,12)),'pitch_intercept':np.zeros(1),'exact_coef':np.zeros((1,12)),'exact_intercept':np.ones(1)};z=frozen_predict([p],w);np.testing.assert_allclose(z,[[.5,1/(1+np.exp(-1))]])
 def test_timing_and_position_counts(self):
  e=[{'midi':64,'position':(1,0),'onset_us':160000,'offset_us':300000}];r=[(.1,.3,64,1,0)];x=combine([metrics(e,r)]);self.assertEqual(x['pitch50']['tp'],0);self.assertEqual(x['pitch100']['tp'],1);self.assertEqual(x['exact100']['tp'],1)
if __name__=='__main__':unittest.main()
