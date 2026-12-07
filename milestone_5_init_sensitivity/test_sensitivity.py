"""Synthetic checks only: these tests never call the planner."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE))
os.environ['MPLCONFIGDIR']=str(HERE/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME']=str(HERE/'.cache')

import numpy as np
from common import (Environment,make_guess,replace_positions,geometry_audit,route_side,
                    node_distance,distribution_summary,evaluate_cutoffs)
from run_experiment import array_compare


class SensitivityChecks(unittest.TestCase):
    def test_initialization_identity_and_seed_design(self):
        waypoints,xy,group=make_guess(50)
        original=np.column_stack([np.interp(np.linspace(0,3,50),np.arange(4),waypoints[:,i]) for i in (0,1)])
        self.assertTrue(np.array_equal(xy,original))
        guesses=[]
        for seed in range(10):
            w,p,g=make_guess(50,seed)
            self.assertTrue(np.array_equal(p,make_guess(50,seed)[1]))
            self.assertTrue(np.array_equal(w[[0,-1]],waypoints[[0,-1]]))
            base=waypoints[1:-1] if seed%2==0 else waypoints[1:-1,::-1]
            self.assertTrue((np.abs(w[1:-1]-base)<=.1).all())
            self.assertEqual(g,'lower_right' if seed%2==0 else 'upper_left')
            guesses.append(p.tobytes())
        self.assertEqual(len(set(guesses)),10)

    def test_injection_preserves_other_variables_and_dict(self):
        initial={'x':np.arange(32,dtype=float).reshape(8,4),'u':np.arange(16).reshape(8,2),'tf':np.array(10.)}
        old={k:v.copy() for k,v in initial.items()};identity=id(initial)
        xy=np.ones((8,2))
        replace_positions(initial,xy,np.array)
        self.assertEqual(id(initial),identity)
        np.testing.assert_array_equal(initial['x'][:,:2],xy)
        np.testing.assert_array_equal(initial['x'][:,2:],old['x'][:,2:])
        for k in ('u','tf'):np.testing.assert_array_equal(initial[k],old[k])

    def test_exact_gate_rejects_even_one_ulp(self):
        a=np.array([1.]);b=np.nextafter(a,2.)
        self.assertFalse(array_compare('test',a,b)['equal'])
        self.assertTrue(array_compare('test',a,a.copy())['equal'])

    def test_geometry_records_without_repair(self):
        xy=np.array([[-.1,.5],[1.1,.5]])
        before=xy.copy();audit=geometry_audit(xy,Environment(),np.array([[0.,1.],[0.,1.]]))
        self.assertTrue(audit['out_of_bounds'])
        self.assertTrue(audit['intersects_rectangle'])
        self.assertTrue(audit['intersects_collision_disk'])
        np.testing.assert_array_equal(xy,before)

    def test_route_sides_include_mixed(self):
        env=Environment()
        lr=np.array([[.1,.1],[.8,.2],[.8,.8],[.9,.9]])
        self.assertEqual(route_side(lr,env)['side'],'lower_right')
        self.assertEqual(route_side(lr[:,::-1],env)['side'],'upper_left')
        mixed=np.array([[.1,.1],[.9,.3],[.7,.9],[.1,.7],[.1,.1],[.9,.3],[.9,.9]])
        self.assertEqual(route_side(mixed,env)['side'],'mixed')

    def test_pair_distance_and_population_std(self):
        a=np.zeros((50,2));b=a+np.array([3.,4.])
        self.assertEqual(node_distance(a,a),0.)
        self.assertEqual(node_distance(a,b),5.)
        self.assertEqual(node_distance(a,b),node_distance(b,a))
        self.assertEqual(distribution_summary([1.,3.,None])['std_population_ddof0'],1.)

    def test_cutoff_reuses_exact_endpoint_and_continued_scan(self):
        env=Environment(obstacles=())
        # Stationary camera; target only enters the rotating FoV after tf.
        policy={'states':np.zeros((8,4)),'tf':.123,'diagnostics':{'valid':True}}
        inputs={'points':np.array([[0.,.1]]),'oracle':np.array([1.]),'free_mask':np.array([True])}
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            stats=evaluate_cutoffs(policy,env,inputs,Path(directory))
        self.assertEqual(stats['detection_probability_tf'],0.)
        self.assertIsNone(stats['weighted_mean_t_find_tf'])
        self.assertEqual(stats['detection_probability_15s'],1.)
        self.assertEqual(stats['weighted_mean_t_find_15s'],.5)

    def test_tf_endpoint_is_evaluated_even_off_the_common_grid(self):
        env=Environment(obstacles=())
        policy={'states':np.zeros((8,4)),'tf':.123,'diagnostics':{'valid':True}}
        bearing=env.scan_rate*.12+env.camera.half_fov_radians
        inputs={'points':np.array([[.1*np.cos(bearing),.1*np.sin(bearing)]]),
                'oracle':np.array([1.]),'free_mask':np.array([True])}
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            stats=evaluate_cutoffs(policy,env,inputs,Path(directory))
        self.assertEqual(stats['weighted_mean_t_find_tf'],policy['tf'])
        self.assertEqual(stats['weighted_mean_t_find_15s'],.15000000000000002)


if __name__=='__main__':
    unittest.main()
