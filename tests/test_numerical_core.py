import unittest
import numpy as np
from fret_reporter_optimization import fret, worst_fret_change, pareto_front
from functional_inverse_design import upper_bounds, fixed_scores, validate_request

class CoreTests(unittest.TestCase):
    def test_fret_radius(self):
        self.assertAlmostEqual(float(fret(6., 6.)), .5)
    def test_robust_contrast(self):
        self.assertGreater(float(worst_fret_change(8., 5., (5.5, 6.5), .15)), 0.)
        self.assertLess(float(worst_fret_change(5., 8., (5.5, 6.5))), 0.)
    def test_pareto(self):
        self.assertEqual(set(pareto_front(np.array([[1,0],[0,1],[0,0],[1,0]]))), {0,1,3})
    def test_upper_bound(self):
        rng = np.random.default_rng(303)
        off = rng.uniform(2., 24., size=(41,30))
        on = rng.uniform(2., 24., size=off.shape)
        nominal = np.arange(len(off)) % 2 == 0
        ceiling = upper_bounds(off,on,nominal,8.5,.2,.15)
        exact = fixed_scores(off,on,nominal,8.5,.2,.15)
        self.assertTrue(np.all(np.asarray(ceiling) >= np.asarray(exact)-1e-14))
    def test_request_gate(self):
        request = dict(version=1,function="fret_motion_reporter",output="increase",
            minimum_delta_e=.15,uncertainty=dict(minimum_delta_e=.16,per_dye_offset_nm=.15,radius_half_width_nm=.2),
            permitted_modification="terminal_dye_conjugates",preserve=["sequence","backbone","mechanical_connections"],
            state_changes=["synthetic"],permitted_chemistries=["synthetic"])
        with self.assertRaises(ValueError):
            validate_request(request)
