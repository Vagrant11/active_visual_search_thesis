"""M22 单元测试（erg 环境；不求解）。

  /opt/miniconda3/envs/erg/bin/python -B milestone_22_complex_phi/test_m22.py
"""
from runtime import HERE, ROOT
import ast
import json
import unittest
import numpy as np
import common
import family as fam


def sources(path):
    text = path.read_text()
    tree = ast.parse(text)
    functions = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    assigns = {n.targets[0].id: ast.get_source_segment(text, n) for n in tree.body
               if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    return functions, assigns


class Common(unittest.TestCase):
    def test_common_functions_and_constants_are_verbatim_m14(self):
        original_f, original_a = sources(ROOT / 'milestone_14_imitation/common.py')
        copied_f, copied_a = sources(HERE / 'common.py')
        for name in common.VERBATIM:
            self.assertEqual(copied_f[name], original_f[name], name)
        for name in common.VERBATIM_CONSTANTS:
            self.assertEqual(copied_a[name], original_a[name], name)


class Family(unittest.TestCase):
    def test_weights_floor_and_sum(self):
        for K in fam.KS:
            for s in fam.design(K):
                w = np.array(s['weights'])
                self.assertEqual(len(w), K)
                self.assertGreaterEqual(w.min(), fam.W_MIN - 1e-15)
                self.assertAlmostEqual(w.sum(), 1.0, places=14)
                self.assertTrue(np.all((np.array(s['centers']) >= 0.15) & (np.array(s['centers']) <= 0.85)))
                self.assertTrue(np.all((np.array(s['sigmas']) >= 0.07) & (np.array(s['sigmas']) <= 0.18)))

    def test_prefix_stable_and_index_split(self):
        for K in fam.KS:
            small, large = fam.design(K, 100), fam.design(K, 600)
            self.assertEqual(small, large[:100])
            self.assertEqual([s['split'] for s in large[478:482]], ['train', 'train', 'val', 'val'])
            self.assertEqual([s['split'] for s in large[518:522]], ['val', 'val', 'test', 'test'])
            self.assertEqual([s['split'] for s in large[558:562]], ['test', 'test', 'train', 'train'])
        self.assertNotEqual(fam.design(2, 1)[0]['centers'], fam.design(3, 1)[0]['centers'][:2])

    def test_density_matches_m13_for_an_m14_scene(self):
        scene = next(s for s in json.loads((ROOT / 'milestone_14_imitation/bimodal/manifest.json').read_text()) if s['phi_id'] == 'G_000')
        scene = dict(scene, sigmas=[fam.m13.SIGMA, fam.m13.SIGMA])
        self.assertTrue(np.array_equal(fam.density(scene), fam.m13.density(scene)))


class Resolvable(unittest.TestCase):
    def test_connected_components_of_overlaps(self):
        scene = lambda centers, sigmas: dict(centers=centers, sigmas=sigmas)
        self.assertEqual(fam.resolvable_peaks(scene([[0.5, 0.5]], [0.1])), 1)
        self.assertEqual(fam.resolvable_peaks(scene([[0.2, 0.2], [0.8, 0.8]], [0.1, 0.1])), 2)
        self.assertEqual(fam.resolvable_peaks(scene([[0.2, 0.2], [0.3, 0.2]], [0.07, 0.07])), 1)
        # 链式重叠：1–2、2–3 重叠而 1–3 不重叠，仍合并为一个分量；第 4 个峰独立。
        chain = scene([[0.2, 0.5], [0.35, 0.5], [0.5, 0.5], [0.8, 0.8]], [0.08, 0.08, 0.08, 0.08])
        self.assertEqual(fam.resolvable_peaks(chain), 2)


def straight(nodes=50):
    s = np.linspace(0, 1, nodes)
    return np.column_stack((0.1 + 0.8 * s, 0.1 + 0.8 * s))


class VisitOrder(unittest.TestCase):
    def test_order_unvisited_and_ties(self):
        xy, tf = straight(), 5.0
        self.assertEqual(fam.visit_order(xy, tf, [[0.3, 0.3], [0.7, 0.7]], [0.05, 0.05], 1.0)['label'], '1→2')
        self.assertEqual(fam.visit_order(xy, tf, [[0.7, 0.7], [0.3, 0.3]], [0.05, 0.05], 1.0)['label'], '2→1')
        r = fam.visit_order(xy, tf, [[0.3, 0.3], [0.1, 0.9], [0.7, 0.7]], [0.05, 0.05, 0.05], 1.0)
        self.assertEqual(r['label'], '1→3 | 未访问 2')
        self.assertEqual(r['unvisited'], 1)
        tie = fam.visit_order(xy, tf, [[0.5, 0.5], [0.5, 0.5], [0.8, 0.8]], [0.06, 0.06, 0.05], 1.0)
        self.assertEqual(tie['label'], '1=2→3')
        self.assertEqual(tie['ties'], 1)

    def test_single_peak_and_radius(self):
        xy, tf = straight(), 5.0
        self.assertEqual(fam.visit_order(xy, tf, [[0.5, 0.6]], [0.08], 1.0)['label'], '1')
        # 离直线 0.0707 的峰：r = 0.5σ (0.04) 时未进入，r = σ (0.08) 时进入。
        self.assertEqual(fam.visit_order(xy, tf, [[0.5, 0.6]], [0.08], 0.5)['label'], '无 | 未访问 1')


if __name__ == '__main__':
    unittest.main(verbosity=2)
