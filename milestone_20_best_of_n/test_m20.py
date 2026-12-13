"""M20 单元测试（erg 或 ai 环境均可；只读 M17/M19 已存数据）。

  /opt/miniconda3/envs/ai/bin/python -B milestone_20_best_of_n/test_m20.py
"""
from runtime import HERE
import unittest
import numpy as np
from common import load_npz
import bestofn as b


class Neighbours(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_npz(b.DATA)
        cls.val = sorted(set(cls.data['phi_id'][cls.data['split'] == 'val']))
        cls.m19 = load_npz(b.INPUTS['m19_samples'])

    def test_first_neighbour_is_m17_nearest_and_m19_n0(self):
        train = np.flatnonzero(self.data['split'] == 'train')
        n0 = {str(p): int(r) for p, r, cell in zip(self.m19['phi_id'], self.m19['nn_row'], self.m19['cell']) if cell == 'N0'}
        for phi in self.val:
            source = b.m17.first_row(self.data, phi, 'val')
            ranked = b.neighbours(self.data, self.data['phi_k'][source], 16)
            expected = b.m17.nearest_lambda(self.data['lamk'], self.data['phi_k'], self.data['tf'], train, self.data['phi_k'][source])
            self.assertEqual(ranked[0][1], expected)
            self.assertEqual(ranked[0][1], n0[phi])

    def test_sixteen_distinct_phi_in_distance_order_with_shortest_tf(self):
        for phi in self.val[::7]:
            source = b.m17.first_row(self.data, phi, 'val')
            ranked = b.neighbours(self.data, self.data['phi_k'][source], 16)
            self.assertEqual(len({p for p, _, _ in ranked}), 16)
            self.assertTrue(all(ranked[i][2] <= ranked[i + 1][2] for i in range(15)))
            for p, row, _ in ranked:
                rows = np.flatnonzero((self.data['phi_id'] == p) & (self.data['split'] == 'train'))
                self.assertEqual(self.data['tf'][row], self.data['tf'][rows].min())


if __name__ == '__main__':
    unittest.main(verbosity=2)
