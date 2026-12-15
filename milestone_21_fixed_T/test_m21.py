"""M21 单元测试（ai 环境；只读 M17/M19 已存数据）。

  /opt/miniconda3/envs/ai/bin/python -B milestone_21_fixed_T/test_m21.py
"""
from runtime import HERE
import unittest
import numpy as np
import common as c
from common import load_npz
import fixedT as f


class Rescale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_npz(f.DATA)

    def test_positions_kept_and_velocities_scaled(self):
        for row in (0, 500, 1500):
            u, tf = self.data['u'][row], float(self.data['tf'][row])
            for T in (0.8 * tf, 1.3 * tf, 6.971):
                scaled = u * (tf / T)**2
                p0, v0 = c.integrate(u, tf)
                p1, v1 = c.integrate(scaled, T)
                np.testing.assert_allclose(p1, p0, atol=1e-14)
                np.testing.assert_allclose(v1, v0 * tf / T, atol=1e-14)

    def test_factor_one_is_bitwise_identity(self):
        u, tf = self.data['u'][7], float(self.data['tf'][7])
        self.assertTrue(np.array_equal(u * (tf / tf)**2, u))

    def test_projection_at_shortest_teacher_tf_is_feasible(self):
        from projection import Projector
        projector = Projector()
        val = np.flatnonzero(self.data['split'] == 'val')
        T = float(self.data['tf'][val].min())
        for row in (3, 900):
            u, tf = self.data['u'][row], float(self.data['tf'][row])
            result = projector.project(u * (tf / T)**2, T)
            self.assertTrue(result['ok'])
            self.assertEqual(result['factor'], 1.0)


class Retrieval(unittest.TestCase):
    def test_retrieval_energy_matches_torch_E(self):
        from ergodic_torch import TorchErgodic
        data = load_npz(f.DATA)
        basis = load_npz(f.INPUTS['m19_basis'])
        erg = TorchErgodic(basis)
        rng = np.random.default_rng(0)
        train = np.flatnonzero(data['split'] == 'train')
        target = data['phi_k'][np.flatnonzero(data['split'] == 'val')[0]]
        for row in rng.choice(train, 5, replace=False):
            xy, _ = c.integrate(data['u'][row], data['tf'][row])
            fk = np.prod(np.cos(xy[:, None, :] * basis['k_list'][None]), axis=-1)
            ck = fk.sum(axis=0) / basis['hk_list'] / c.N
            e = float(np.sum(basis['lamk'] * (ck - target)**2))
            self.assertAlmostEqual(e, erg.value(data['u'][row], data['tf'][row], target), places=12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
