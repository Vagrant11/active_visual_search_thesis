"""M19 单元测试（ai 环境：torch + cvxpy；只读 M14/M15/M17 已存结果，不读 test）。

  /opt/miniconda3/envs/ai/bin/python -B milestone_19_ergodic_guidance/test_m19.py
"""
from runtime import HERE, ROOT, M17
import unittest
import numpy as np
import torch
import common as c
from common import K, SEED, SAMPLES, load_npz, read_json, split_output
from ergodic_torch import TorchErgodic
import guidance as g

MODEL = M17 / 'results/n480_r0_u8000'


def basis():
    # 与 planner BasisFunc([8,8]) / ErgodicMetric 相同的常量（M14 数据集保存的 basis_k、basis_hk 与 M15 的 lamk）。
    m14 = load_npz(ROOT / 'milestone_14_imitation/bimodal/dataset.npz')
    return dict(k_list=m14['basis_k'], hk_list=m14['basis_hk'], lamk=load_npz(ROOT / 'milestone_15_u_diffusion/results/train_val_u.npz')['lamk'])


class TorchE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.erg = TorchErgodic(basis())
        cls.data = load_npz(g.DATA)
        cls.samples = load_npz(MODEL / 'samples.npz')
        cls.stored = {(r['phi_id'], r['kind'], r['sample_id']): r['E'] for r in read_json(MODEL / 'results.json') if r['method'] == 'u_proj'}

    def test_positions_match_euler_integration(self):
        for i in range(0, 1280, 160):
            u, tf = self.samples['u_proj'][i], float(self.samples['tf_proj'][i])
            xy = self.erg.positions(torch.tensor(u, dtype=torch.float64), tf).numpy()
            np.testing.assert_allclose(xy, c.integrate(u, tf)[0], atol=1e-14)

    def test_E_matches_planner(self):
        diff = []
        for i in range(0, 1280, 20):
            s = self.samples
            e = self.erg.value(s['u_proj'][i], s['tf_proj'][i], self.data['phi_k'][int(s['source_row'][i])])
            diff.append(abs(e - self.stored[(str(s['phi_id'][i]), str(s['kind'][i]), int(s['sample_id'][i]))]))
        self.assertLessEqual(max(diff), 1e-10)

    def test_gradient_matches_finite_difference(self):
        s = self.samples
        u, tf, phi_k = s['u_proj'][5], float(s['tf_proj'][5]), self.data['phi_k'][int(s['source_row'][5])]
        _, grad = self.erg.value_and_grad(u, tf, phi_k)
        for j in (0, 17, 50, 97):
            up, um = u.copy().ravel(), u.copy().ravel()
            up[j] += 1e-6
            um[j] -= 1e-6
            fd = (self.erg.value(up, tf, phi_k) - self.erg.value(um, tf, phi_k)) / 2e-6
            self.assertLess(abs(fd - grad.ravel()[j]), 1e-6 * max(1.0, abs(fd)))

    def test_gradient_inside_inference_mode(self):
        s = self.samples
        with torch.inference_mode():
            _, grad = self.erg.value_and_grad(s['u_proj'][0], s['tf_proj'][0], self.data['phi_k'][int(s['source_row'][0])])
        self.assertTrue(np.isfinite(grad).all() and np.abs(grad).max() > 0)


class Sampler(unittest.TestCase):
    def test_eta_zero_reproduces_stored_samples(self):
        model, scaling = g.load_model()
        erg = TorchErgodic(basis())
        sample = g.guided_sampler(model, scaling, 0.0, erg)
        data = load_npz(g.DATA)
        stored = load_npz(MODEL / 'samples.npz')
        cond = torch.tensor((data['phi_k'] - scaling['c_mean']) / scaling['c_std'], dtype=torch.float32)
        with torch.inference_mode():
            for i in (0, 333, 700):
                source = int(stored['source_row'][i])
                value = sample(cond[source:source + 1], int(stored['sample_seed'][i]), data['phi_k'][source])
                np.testing.assert_array_equal(value, stored['values'][i])


class PGD(unittest.TestCase):
    def test_best_iterate_never_worse_and_feasible(self):
        from projection import Projector
        erg = TorchErgodic(basis())
        data = load_npz(g.DATA)
        s = load_npz(MODEL / 'samples.npz')
        projector = Projector()
        for i in (1, 400):
            u, tf, phi_k = s['u_proj'][i], float(s['tf_proj'][i]), data['phi_k'][int(s['source_row'][i])]
            e0 = erg.value(u, tf, phi_k)
            for eta in (1e-3, 1.0, 100.0):
                by_k, trace, failed = g.pgd(erg, projector, u, tf, phi_k, eta, (3, 6))
                for k, (e, best_u, step) in by_k.items():
                    self.assertLessEqual(e, e0)
                    self.assertTrue(c.check(best_u, tf)['dyn_feasible'])
                self.assertLessEqual(by_k[6][0], by_k[3][0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
