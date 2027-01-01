"""Peak-season runs: the traffic and the commands (no SUMO, no TensorFlow).

    python -m unittest tests.test_peak_runs -v
"""
import glob
import unittest
import xml.etree.ElementTree as ET

import pandas as pd

import peak_runs as pr
from Malta.build_file import expected_corridor_total, get_flows


def total(text):
    return sum(float(e.get('vehsPerHour')) for e in ET.fromstring(text).iter('flow'))


class TestTraffic(unittest.TestCase):
    def test_base_demand_is_the_rq1_corridor_file(self):
        with open('Malta/signal_route/baseline_data/corridors.rou.xml') as f:
            self.assertEqual(pr.corridor_flows('fixed_static', 1.0), f.read())

    def test_peak_corridor_total(self):
        t = total(pr.corridor_flows('fixed_static', 1.1))
        self.assertAlmostEqual(t, expected_corridor_total(get_flows(), 1.1), places=3)
        self.assertAlmostEqual(t / total(pr.corridor_flows('fixed_static', 1.0)), 1.1, delta=0.01)

    def test_faster_route_changes_only_corridors_2_and_3(self):
        a, b = (ET.fromstring(pr.corridor_flows(x, 1.1)) for x in ('fixed_static', 'static_shortest'))
        moved = {f.get('id').split('_')[1] for f, g in zip(a.iter('flow'), b.iter('flow'))
                 if f.get('route') != g.get('route')}
        self.assertEqual(moved, {'2', '3'})

    def test_same_vehicles_as_the_rq2_test_at_1_10(self):
        """Background IDs of the cached file are the ones the RQ2 designs met at 1.10."""
        t = pd.read_csv('Malta/runs/cloud_base/eva_data/f1.10/Malta_signal_route_trip.csv',
                        usecols=['episode', 'id'])
        ids = set(t[t.episode == 1].id)
        text = pr.corridor_flows('fixed_static', 1.1)
        known = {e.get('id') for _, e in ET.iterparse(pr.background(1.1, 10000)) if e.tag == 'vehicle'}
        self.assertTrue(pr.background(1.1, 10000).endswith('bg_10000_p1.091.rou.xml'))
        self.assertEqual({i for i in ids if i.startswith('bg_')} - known, set())
        self.assertGreater(len(ids & known), 0.99 * len(known))
        self.assertEqual({i.split('.')[0] for i in ids if i.startswith('flow')},
                         {f.get('id') for f in ET.fromstring(text).iter('flow')})


class TestJobs(unittest.TestCase):
    def test_jobs_and_folders(self):
        jobs = pr.make_jobs(pr.ARMS, [1.0, 1.1], pr.SEEDS)
        self.assertEqual(len(jobs), 160)
        self.assertEqual(len({pr.out_dir(*j) for j in jobs}), 160)

    def test_commands_match_baselines(self):
        from baselines import REROUTING
        for arm in pr.ARMS[3:]:
            cmd = pr.sumo_command(arm, 1.1, 10000, 'c.rou.xml', 'out/')
            self.assertEqual(cmd[-len(REROUTING):] == REROUTING, arm.endswith('rerouting'))
            self.assertEqual('malta_actuated' in cmd[2], arm.startswith('actuated'))
            self.assertEqual(len(glob.glob(cmd[2])), 1)


if __name__ == '__main__':
    unittest.main()
