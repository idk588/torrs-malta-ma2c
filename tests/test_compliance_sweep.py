"""RQ3 compliance draw and job list (no SUMO, no TensorFlow).

    python -m unittest tests.test_compliance_sweep -v
"""
import os
import tempfile
import unittest

import compliance_sweep as cs

IDS = ['flow_%d_%d.%d' % (c, j, k) for c in range(1, 5) for j in range(1, 11) for k in range(25)]


class TestDraw(unittest.TestCase):
    def test_fixed_per_driver_and_different_between_seeds(self):
        self.assertEqual(cs.driver_draw(10000, 'flow_1_1.0'), cs.driver_draw(10000, 'flow_1_1.0'))
        self.assertNotEqual(cs.driver_draw(10000, 'flow_1_1.0'), cs.driver_draw(20000, 'flow_1_1.0'))

    def test_zero_and_full_compliance_are_exact(self):
        self.assertFalse(any(cs.complies(10000, v, 0.0) for v in IDS))
        self.assertTrue(all(cs.complies(10000, v, 1.0) for v in IDS))

    def test_levels_are_nested(self):
        for lo, hi in zip(cs.LEVELS, cs.LEVELS[1:]):
            a = {v for v in IDS if cs.complies(10000, v, lo)}
            b = {v for v in IDS if cs.complies(10000, v, hi)}
            self.assertLess(a, b)

    def test_share_matches_level(self):
        for seed in cs.SEEDS[:5]:
            for p in cs.LEVELS:
                share = sum(cs.complies(seed, v, p) for v in IDS) / len(IDS)
                self.assertAlmostEqual(share, p, delta=0.06)


class TestJobs(unittest.TestCase):
    def test_full_sweep(self):
        jobs = cs.make_jobs(cs.ARMS, cs.LEVELS, cs.SEEDS)
        self.assertEqual(len(jobs), 30 * (3 * 11 + 2))
        self.assertEqual(len(set(jobs)), len(jobs))
        self.assertEqual({p for arm, p, _ in jobs if arm in cs.ONE_LEVEL}, {1.0})
        self.assertEqual(cs.SEEDS[:10], list(range(10000, 100001, 10000)))

    def test_run_folders_are_distinct(self):
        jobs = cs.make_jobs(cs.ARMS, cs.LEVELS, cs.SEEDS)
        self.assertEqual(len({cs.out_dir(*j) for j in jobs}), len(jobs))


class TestFasterRoute(unittest.TestCase):
    def test_faster_on_b_matches_the_network(self):
        import xml.etree.ElementTree as ET
        from Malta.build_file import get_routes
        sec = {}
        for _, e in ET.iterparse('Malta/data/malta.net.xml'):
            if e.tag == 'edge':
                if e.get('function') != 'internal':
                    lane = e.find('lane')
                    sec[e.get('id')] = float(lane.get('length')) / min(float(lane.get('speed')), 50)
                e.clear()
        faster = tuple(i for i, (a, b) in enumerate(get_routes()[0], 1)
                       if sum(sec[x] for x in b) < sum(sec[x] for x in a))
        self.assertEqual(faster, cs.FASTER_ON_B)


class TestVehicleIds(unittest.TestCase):
    def test_flows_and_vehicles(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'x.rou.xml')
            with open(path, 'w') as f:
                f.write('<routes><flow id="flow_1_1" begin="0" end="360" vehsPerHour="180.0"/>'
                        '<vehicle id="bg_x0" depart="0"><route edges="a b"/></vehicle></routes>')
            ids = cs.route_vehicle_ids(path)
        self.assertIn('bg_x0', ids)
        self.assertLessEqual({'flow_1_1.%d' % k for k in range(18)}, set(ids))


if __name__ == '__main__':
    unittest.main()
