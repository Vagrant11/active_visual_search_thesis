"""M16 单元测试（erg 环境；不求解）。

  /opt/miniconda3/envs/erg/bin/python -B milestone_16_scaling_data/test_m16.py
"""
from runtime import HERE, ROOT
import ast
import json
import unittest
import numpy as np
import common
import generate as g


def sources(path):
    text = path.read_text()
    tree = ast.parse(text)
    functions = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    assigns = {n.targets[0].id: ast.get_source_segment(text, n) for n in tree.body
               if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    return functions, assigns


class Copies(unittest.TestCase):
    def test_generate_functions_and_constants_are_verbatim(self):
        original_f, original_a = sources(g.M14_SOURCE)
        copied_f, copied_a = sources(HERE / 'generate.py')
        for name in g.COPIED:
            self.assertEqual(copied_f[name], original_f[name], name)
        for name in g.COPIED_CONSTANTS:
            self.assertEqual(copied_a[name], original_a[name], name)

    def test_common_functions_and_constants_are_verbatim(self):
        original_f, original_a = sources(common.M14 / 'common.py')
        copied_f, copied_a = sources(HERE / 'common.py')
        for name in common.VERBATIM:
            self.assertEqual(copied_f[name], original_f[name], name)
        for name in common.VERBATIM_CONSTANTS:
            self.assertEqual(copied_a[name], original_a[name], name)


class Design(unittest.TestCase):
    def test_design_300_reproduces_m14_manifest(self):
        manifest = json.loads((g.M14_DATA / 'manifest.json').read_text())
        self.assertEqual(json.loads(json.dumps(g.design(300))), manifest)

    def test_new_scenes(self):
        scenes = g.new_scenes()
        self.assertEqual(len(scenes), 240)
        self.assertEqual([s['phi_id'] for s in scenes], [f'G_{i:03d}' for i in range(300, 540)])
        self.assertTrue(all(s['split'] == 'train' and s['group'] == 'general' for s in scenes))
        centers = np.array([s['centers'] for s in scenes])
        self.assertTrue(np.all((centers >= 0.2) & (centers <= 0.8)))
        self.assertGreaterEqual(np.linalg.norm(centers[:, 0] - centers[:, 1], axis=1).min(), g.MIN_DISTANCE)
        # 前缀稳定：design(540) 的前 300 个一般 φ 与 design(300) 相同。
        small = [s['centers'] for s in g.design(300) if s['group'] == 'general']
        large = [s['centers'] for s in g.design(540) if s['group'] == 'general'][:300]
        self.assertEqual(small, large)


if __name__ == '__main__':
    unittest.main(verbosity=2)
