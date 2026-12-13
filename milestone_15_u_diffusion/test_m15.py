"""M15 单元测试（ai 环境：numpy + cvxpy；只读 M14 的 train/val 老师数据，不读 test）。

  /opt/miniconda3/envs/ai/bin/python -B milestone_15_u_diffusion/test_m15.py
"""
from runtime import HERE
import unittest
import numpy as np
import common as c
from common import K, N, X0, XF


def teacher():
    data = c.load_npz(c.M14_INPUTS['train_val'])
    assert set(np.unique(data['split'])) == {'train', 'val'}
    return data


class Recipe(unittest.TestCase):
    def test_recipe_matches_m14(self):
        m14 = c.m14_recipe()
        self.assertEqual(set(m14), set(c.RECIPE_NAMES))
        for name in c.RECIPE_NAMES:
            self.assertEqual(getattr(c, name), m14[name], name)

    def test_verbatim_functions_match_m14(self):
        import students_u
        original = c.m14_function_sources(c.M14_INPUTS['students'], students_u.VERBATIM)
        copied = c.m14_function_sources(HERE / 'students_u.py', students_u.VERBATIM)
        self.assertEqual(original, copied)

    def test_u_scaling_is_identity_on_controls(self):
        ys = c.u_scaling(np.array([2.0, 6.0]))
        np.testing.assert_array_equal(ys['y_mean'][:-1], 0)
        np.testing.assert_array_equal(ys['y_std'][:-1], 1)
        self.assertEqual(ys['y_mean'][-1], 4.0)
        self.assertEqual(ys['y_std'][-1], 2.0)


class Dynamics(unittest.TestCase):
    def test_terminal_state_is_affine_in_u(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            u, tf = rng.uniform(-1, 1, (K, 2)), rng.uniform(1, 8)
            p, v = c.integrate(u, tf)
            pt, vt = c.terminal_affine(u, tf)
            np.testing.assert_allclose(p[-1], pt, atol=1e-12)
            np.testing.assert_allclose(v[-1], vt, atol=1e-12)
            dt = tf / N
            np.testing.assert_allclose(v, dt * (c.L_MAT @ u), atol=1e-12)
            np.testing.assert_allclose(p, X0 + dt**2 * (c.M_MAT @ u), atol=1e-12)
            # 叠加性：终端映射减去常数项后线性。
            u2 = rng.uniform(-1, 1, (K, 2))
            a, b = c.terminal_affine(u + u2, tf), c.terminal_affine(np.zeros((K, 2)), tf)
            np.testing.assert_allclose(a[0] - b[0], (c.terminal_affine(u, tf)[0] - b[0]) + (c.terminal_affine(u2, tf)[0] - b[0]), atol=1e-12)

    def test_teacher_roundtrip_and_feasibility(self):
        d = teacher()
        errors = []
        for u, p, v, tf in zip(d['controls'][:, :K], d['positions'], d['velocities'], d['tf']):
            pi, vi = c.integrate(u, tf)
            errors.append(max(np.abs(pi - p).max(), np.abs(vi - v).max()))
            self.assertTrue(c.check(u, tf)['dyn_feasible'])
        self.assertLess(max(errors), c.ROUNDTRIP_TOL)

    def test_positions_to_u_roundtrip(self):
        d = teacher()
        for p, tf in zip(d['positions'][:200], d['tf'][:200]):
            pi, vi = c.integrate(c.positions_to_u(p, tf), tf)
            np.testing.assert_allclose(pi, p, atol=1e-12)
            np.testing.assert_allclose(vi[-1], 0, atol=1e-12)

    def test_time_scaling_keeps_positions_and_feasibility(self):
        d = teacher()
        for u, tf in zip(d['controls'][:50, :K], d['tf'][:50]):
            for factor in (1.0, 1.3, 2.0):
                p0, _ = c.integrate(u, tf)
                p1, v1 = c.integrate(u / factor**2, factor * tf)
                np.testing.assert_allclose(p1, p0, atol=1e-12)
                self.assertTrue(c.check(u / factor**2, factor * tf)['dyn_feasible'])

    def test_check_detects_each_violation(self):
        d = teacher()
        u, tf = d['controls'][0, :K].copy(), float(d['tf'][0])
        self.assertTrue(c.check(u, tf)['dyn_feasible'])
        bad = u.copy(); bad[10, 0] = 1.01
        self.assertTrue(c.check(bad, tf)['control_fail'])
        self.assertTrue(c.check(u, tf * 1.01)['terminal_fail'])          # 同一 u、不同 tf：终点偏离
        self.assertTrue(c.check(np.ones((K, 2)) * 0.5, 30.0)['bounds_fail'])
        fast = np.zeros((K, 2)); fast[:20] = 1.0
        self.assertTrue(c.check(fast, 10.0)['speed_fail'])


class Projection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from projection import Projector
        cls.projector = Projector()
        cls.data = teacher()

    def test_feasible_input_is_returned(self):
        for row in range(0, 1120, 280):
            u, tf = self.data['controls'][row, :K], float(self.data['tf'][row])
            result = self.projector.project(u, tf)
            self.assertTrue(result['ok'])
            self.assertEqual(result['factor'], 1.0)
            self.assertLess(np.abs(result['u'] - u).max(), 1e-6)

    def test_random_input_is_repaired_and_beats_a_known_feasible_point(self):
        rng = np.random.default_rng(1)
        tf = 5.0
        # 已知可行点：tf ≤ 5 的老师解按时间缩放到 5 s。
        row = int(np.flatnonzero(self.data['tf'] <= tf)[0])
        factor = tf / self.data['tf'][row]
        known = self.data['controls'][row, :K] / factor**2
        self.assertTrue(c.check(known, tf)['dyn_feasible'])
        for _ in range(5):
            uhat = rng.uniform(-1, 1, (K, 2))
            result = self.projector.project(uhat, tf)
            self.assertTrue(result['ok'])
            self.assertEqual(result['factor'], 1.0)
            self.assertTrue(c.check(result['u'], tf)['dyn_feasible'])
            self.assertLessEqual(np.sum((result['u'] - uhat)**2), np.sum((known - uhat)**2) + 1e-8)

    def test_bisection_finds_smallest_feasible_tf(self):
        from projection import minimum_tf
        tmin, low, _ = minimum_tf(self.projector, 0.5, 2.4758)
        self.assertLess(tmin, 2.4758)
        rng = np.random.default_rng(2)
        uhat = rng.uniform(-1, 1, (K, 2))
        tf = 0.6 * tmin
        result = self.projector.project(uhat, tf)
        self.assertTrue(result['ok'] and result['bisection'])
        self.assertGreater(result['factor'], 1.0)
        self.assertTrue(c.check(result['u'], result['tf'])['dyn_feasible'])
        # 返回的 tf 不超过真实最小值的相对 1e-5 以内，且略小于它就不可行。
        self.assertLess(result['tf'], tmin * (1 + 1e-5))
        self.assertFalse(self.projector.solve(uhat, result['tf'] * (1 - 1e-5))[0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
