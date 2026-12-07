"""关键语义测试：不训练、不采样、不调用 planner。"""
import sys
sys.dont_write_bytecode = True
import unittest
from pathlib import Path
import numpy as np
from pilot import load_data, masks_for_phase, normalization, geometry_metrics


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.data = load_data(Path(__file__).resolve().parents[1] / 'milestone_6_dataset_pilot/smoke/dataset.npz')

    def test_smoke_never_uses_formal_test(self):
        masks = masks_for_phase(self.data, 'smoke')
        used = masks['train'] | masks['val'] | masks['test']
        self.assertFalse(np.any(used & (self.data['split'] == 'test')))
        groups = [set(self.data['phi_seed'][masks[k]]) for k in ('train','val','test')]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

    def test_normalization_does_not_see_holdout(self):
        masks = masks_for_phase(self.data, 'smoke')
        _, before = normalization(self.data, masks['train'])
        altered = {k:v.copy() for k,v in self.data.items()}
        other = ~masks['train']
        altered['phi_k'][other] = 1e6
        altered['positions'][other] = -1e6
        altered['tf'][other] = 1e6
        _, after = normalization(altered, masks['train'])
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_reconstruction_matches_saved_eto(self):
        for i in range(len(self.data['tf'])):
            xy = self.data['positions'][i]
            tf = self.data['tf'][i]
            dt = tf/50
            v = np.vstack((np.diff(xy,axis=0)/dt,[0.,0.]))
            u = np.diff(v,axis=0)/dt
            np.testing.assert_allclose(v,self.data['velocities'][i],atol=1e-6,rtol=0)
            np.testing.assert_allclose(u,self.data['controls'][i,:49],atol=1e-5,rtol=0)
            result = geometry_metrics(xy,tf,np.array([.1,.1,0,0]),np.array([.9,.9,0,0]))
            self.assertFalse(result['dynamics_fail'])
            self.assertFalse(result['endpoint_fail'])

    def test_failure_categories_include_interior_and_initial_velocity(self):
        xy = self.data['positions'][0].copy()
        tf = float(self.data['tf'][0])
        initial = np.array([.1,.1,0,0])
        terminal = np.array([.9,.9,0,0])
        invalid_time = geometry_metrics(xy,-1,initial,terminal)
        self.assertTrue(invalid_time['dynamics_fail'])
        xy[20,0] = 1.1
        result = geometry_metrics(xy,tf,initial,terminal)
        self.assertTrue(result['out_of_bounds'])
        self.assertTrue(result['acceleration_fail'])
        self.assertFalse(result['endpoint_fail'])
        xy = self.data['positions'][0].copy()
        xy[1,0] += .001
        result = geometry_metrics(xy,tf,initial,terminal)
        self.assertTrue(result['initial_velocity_fail'])


if __name__ == '__main__':
    unittest.main()
