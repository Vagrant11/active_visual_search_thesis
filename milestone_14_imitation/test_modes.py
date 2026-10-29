"""模态分类单元测试：构造已知访问顺序的轨迹，检查 r=σ 下的分类和首次进入时刻。不求解、不训练。"""
from runtime import HERE
import ast
import hashlib
import json
import unittest
import numpy as np
import m13_functions as m

C1 = np.array([0.3, 0.7])   # 峰 1：左上
C2 = np.array([0.7, 0.3])   # 峰 2：右下
TF = 5.0


def path(*waypoints, nodes=m.N):
    # 按弧长等速经过各路标，节点 k 在 k·tf/N；首节点为第一个路标，末节点为最后一个。
    points = np.asarray(waypoints, dtype=float)
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    s = np.linspace(0, lengths[-1], nodes)
    return np.column_stack([np.interp(s, lengths, points[:, i]) for i in (0, 1)])


class CopiedSource(unittest.TestCase):
    def test_functions_match_recorded_m13_source(self):
        record = json.loads((HERE / 'm13_provenance.json').read_text())
        text = (HERE / 'm13_functions.py').read_text()
        tree = ast.parse(text)
        found = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name, digest in record['functions'].items():
            self.assertEqual(hashlib.sha256(found[name].encode()).hexdigest(), digest, name)
        self.assertEqual(m.RADII, (1.0,))
        self.assertEqual(m.SIGMA, 0.13)


class TwoPeaks(unittest.TestCase):
    def mode(self, xy):
        return m.mode_at_sigma(xy, TF, [C1, C2])

    def test_one_then_two(self):
        r = self.mode(path(m.START, C1, C2, m.END))
        self.assertEqual(r['mode'], '1→2')
        self.assertLess(r['tau_1'], r['tau_2'])

    def test_two_then_one(self):
        r = self.mode(path(m.START, C2, C1, m.END))
        self.assertEqual(r['mode'], '2→1')
        self.assertLess(r['tau_2'], r['tau_1'])

    def test_only_one(self):
        r = self.mode(path(m.START, C1, m.END))
        self.assertEqual(r['mode'], '只到 1')
        self.assertIsNone(r['tau_2'])

    def test_only_two(self):
        r = self.mode(path(m.START, C2, m.END))
        self.assertEqual(r['mode'], '只到 2')
        self.assertIsNone(r['tau_1'])

    def test_neither(self):
        # 对角线到两峰中心的距离均为 0.4/√2≈0.283 > 0.13。
        r = self.mode(path(m.START, m.END))
        self.assertEqual(r['mode'], '都没到')
        self.assertIsNone(r['tau_1'])
        self.assertIsNone(r['tau_2'])

    def test_label_follows_peak_order_not_geometry(self):
        # 交换峰编号后，同一条轨迹的标签随之交换。
        xy = path(m.START, C1, C2, m.END)
        self.assertEqual(m.mode_at_sigma(xy, TF, [C2, C1])['mode'], '2→1')

    def test_near_miss_outside_radius(self):
        # 先沿 x=0.1 上行，再水平经过峰 1 上方：最近距离 0.14（>σ）不算到达，0.12 算到达。
        miss = path(m.START, [0.1, 0.84], [0.9, 0.84], m.END)
        hit = path(m.START, [0.1, 0.82], [0.9, 0.82], m.END)
        self.assertEqual(self.mode(miss)['mode'], '都没到')
        self.assertEqual(self.mode(hit)['mode'], '只到 1')

    def test_simultaneous_entry_rejected(self):
        with self.assertRaises(ValueError):
            m.mode_from_times([1.0, 1.0])


class EntryTime(unittest.TestCase):
    def test_entry_between_nodes(self):
        # 两段静止节点跨越峰 1：节点均在圆外（距中心 0.2），连线穿过圆心，必须检测到。
        xy = np.vstack([np.tile([0.1, 0.7], (25, 1)), np.tile([0.5, 0.7], (25, 1))])
        dt = TF / m.N
        self.assertTrue(np.all(np.linalg.norm(xy - C1, axis=1) > m.SIGMA))
        r = m.mode_at_sigma(xy, TF, [C1, C2])
        self.assertEqual(r['mode'], '只到 1')
        # 第 24→25 节点间线性运动，x=0.17 时进入：比例 (0.17-0.10)/0.40。
        self.assertAlmostEqual(r['tau_1'], 24 * dt + (0.07 / 0.40) * dt, places=10)

    def test_entry_time_on_constant_speed_line(self):
        # 单峰 (0.5,0.5)；x 从 0.1 匀速到 0.9（节点 49），x=0.37 时进入。
        xy = np.column_stack((np.linspace(0.1, 0.9, m.N), np.full(m.N, 0.5)))
        r = m.mode_at_sigma(xy, TF, [[0.5, 0.5]])
        self.assertEqual(r['mode'], '到达')
        self.assertAlmostEqual(r['tau_1'], (0.27 / 0.8 * (m.N - 1)) * TF / m.N, places=10)

    def test_start_inside_disk(self):
        xy = path(C1, m.END)
        self.assertEqual(m.mode_at_sigma(xy, TF, [C1, C2])['tau_1'], 0.0)

    def test_last_node_entry_before_terminal_hold(self):
        # 只在最后一个节点进入峰 2：τ 不超过末节点时刻 (N-1)·tf/N。
        xy = path(m.START, m.START + [0.1, 0], C2)
        r = m.mode_at_sigma(xy, TF, [C1, C2])
        self.assertEqual(r['mode'], '只到 2')
        self.assertLessEqual(r['tau_2'], (m.N - 1) * TF / m.N + 1e-12)


class SinglePeak(unittest.TestCase):
    def test_reached_and_missed(self):
        self.assertEqual(m.mode_at_sigma(path(m.START, [0.5, 0.5], m.END), TF, [[0.5, 0.5]])['mode'], '到达')
        self.assertEqual(m.mode_at_sigma(path(m.START, [0.1, 0.9], m.END), TF, [[0.7, 0.3]])['mode'], '未到达')


if __name__ == '__main__':
    unittest.main(verbosity=2)
