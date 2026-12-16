"""M23 单元测试（ai 环境；不读 test、不求解）。

  /opt/miniconda3/envs/ai/bin/python -B milestone_23_complexity_comparison/test_m23.py
"""
from runtime import HERE
import unittest
import numpy as np
import comparison as cm


class Bezier(unittest.TestCase):
    def test_generator_reproduces_m13_with_its_seed(self):
        controls, curves = cm.fam.m13.initial_guesses()
        mine = cm.bezier_curves(cm.fam.m13.SEEDS['initial'], 8, 4)
        self.assertTrue(np.array_equal(mine, curves))

    def test_default_set(self):
        curves = cm.default_curves()
        _, eto = cm.fam.m13.initial_guesses()
        self.assertEqual(curves.shape, (16, 50, 2))
        self.assertTrue(np.array_equal(curves[:4], eto[[0, 1, 4, 5]]))
        np.testing.assert_allclose(curves[:, 0], np.tile([0.1, 0.1], (16, 1)))
        np.testing.assert_allclose(curves[:, -1], np.tile([0.9, 0.9], (16, 1)))
        new = curves[4:]
        above = [np.mean(c[:, 1] - c[:, 0]) > 0 for c in new]
        self.assertEqual(sum(above), 6)
        self.assertFalse(any(np.allclose(new[i], eto[j]) for i in range(12) for j in range(8)))


class Networks(unittest.TestCase):
    def test_regression_is_parameter_matched(self):
        import students_u as su
        su.WIDTH = 256
        diffusion = sum(p.numel() for p in su.build_diffusion().parameters())
        regression = sum(p.numel() for p in su.mlp(64, cm.REG_WIDTH, cm.D).parameters())
        self.assertEqual(diffusion, 207203)
        self.assertLess(abs(regression - diffusion) / diffusion, 0.05)


if __name__ == '__main__':
    unittest.main(verbosity=2)
