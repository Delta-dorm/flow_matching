import math
import unittest
import torch
from learning_lab.core import linear_path, integrate, sample_target, sliced_wasserstein

class CoreTests(unittest.TestCase):
    def test_interpolation_endpoints(self):
        a,b=torch.randn(7,2),torch.randn(7,2)
        for t,expected in [(0.,a),(1.,b)]:
            xt,v=linear_path(a,b,torch.full((7,1),t))
            torch.testing.assert_close(xt,expected)
            torch.testing.assert_close(v,b-a)
    def test_ode_against_exponential_and_exact_nfe(self):
        for method in ["euler","heun"]:
            calls=[]
            def exponential(x,t):
                calls.append(1)
                return x
            out,traj=integrate(exponential,torch.ones(4,2),40,method)
            self.assertEqual(len(calls),40)
            self.assertLess(abs(out[0,0].item()-math.e),.035 if method=="euler" else .002)
            self.assertEqual(traj.shape[-2:],(4,2))
    def test_invalid_nfe(self):
        with self.assertRaises(ValueError):
            integrate(lambda x,t:x,torch.ones(2,2),3,"heun")
        with self.assertRaises(ValueError):
            integrate(lambda x,t:x,torch.ones(2,2),0,"euler")
    def test_data_and_metric_reproducible(self):
        a=sample_target(256,torch.Generator().manual_seed(4),"cpu")
        b=sample_target(256,torch.Generator().manual_seed(4),"cpu")
        torch.testing.assert_close(a,b)
        self.assertEqual(sliced_wasserstein(a,a),0.)
        self.assertGreater(sliced_wasserstein(a,a+2),1.)
if __name__=="__main__":
    unittest.main()
