# -*- coding: utf-8 -*-
"""RQ1 controllers at peak-season demand (1.10 times base demand).

RQ1 compared TORRS with six baselines at base demand only. This script runs the same eight
controllers on the ten test seeds at demand 1.10, on exactly the traffic the RQ2 designs were
tested on: corridor flows scaled by 1.10 and the cached background files bg_<seed>_p1.091.

  ma2c, routing_off   the RQ1 policy (checkpoint-72000) with and without route advice
  greedy              the greedy signal rule, as in main.py --option greedy
  fixed_static, actuated_static, fixed_rerouting, actuated_rerouting   as in baselines.py
  static_shortest     fixed-time signals, corridor drivers start on the faster route

Check: the same script at --demand 1.0 must repeat the RQ1 runs trip for trip (--check).

Analysis, fixed before the runs (1 January 2027) and the same as in RQ1: paired t-test and Wilcoxon
test on mean travel time, TORRS against the six baselines, Holm-corrected over those six; the
routing-off comparison is a family of its own. The other measures are secondary. Vehicles that a
queue keeps from entering are counted in travel_entry_s. See thesis_stats.py peak.

Each run writes results/peak/raw/f<demand>/<arm>/<seed>/: trip.csv (written last, so a finished run
is skipped on restart), summary_<seed>.xml and edgedata_<seed>.xml.

Usage (from the project root):
    python peak_runs.py --arms fixed_rerouting,actuated_rerouting --workers 2
    python peak_runs.py --demand 1.0 --seeds 10000        # then: python peak_runs.py --check
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

import compliance_sweep as cs

RAW = 'results/peak/raw/'
LOGS = 'results/peak/logs/'
SEEDS = list(range(10000, 100001, 10000))
LEARNED = ('ma2c', 'routing_off', 'greedy')             # need the TORRS environment (TraCI)
ARMS = LEARNED + ('fixed_static', 'actuated_static', 'static_shortest', 'fixed_rerouting',
                  'actuated_rerouting')
ACTUATED_NET = 'Malta/signal_route/baseline_data/malta_actuated.net.xml'    # built by baselines.py
FIRST_PORT = 60                                         # 0-20 and 40-50 are used elsewhere
RQ1_TRIPS = {'ma2c': 'eva_data/', 'routing_off': 'ablation_data/routing_off/', 'greedy': 'greedy_data/',
             'fixed_static': 'baseline_data/fixed_static/', 'actuated_static': 'baseline_data/actuated_static/',
             'fixed_rerouting': 'baseline_data/fixed_rerouting/',
             'actuated_rerouting': 'baseline_data/actuated_rerouting/'}


def out_dir(arm, demand, seed):
    return '%sf%.2f/%s/%d/' % (RAW, demand, arm, seed)


def is_done(job):
    return os.path.exists(out_dir(*job) + 'trip.csv')


def corridor_flows(arm, demand):
    """Corridor route file, scaled as MaltaEnv._init_sim_config scales it."""
    from Malta.build_file import get_flows, output_flows
    flows = output_flows(get_flows(), load=(False if demand == 1.0 else demand))
    if arm == 'static_shortest':
        for c in cs.FASTER_ON_B:
            flows = flows.replace('route="route_%d_1"' % c, 'route="route_%d_2"' % c)
    return flows


def background(demand, seed):
    """The cached background file; a missing file is an error, never generated here."""
    from Malta.build_file import bg_period, gen_background_file
    return cs.DATA + gen_background_file(cs.DATA, seed, bg_period(demand), generate=False)


def sumo_command(arm, demand, seed, corridors, out):
    """The command of baselines.run(), with the demand level's route files."""
    from baselines import CONFIGS
    signals, extra = ('static', []) if arm == 'static_shortest' else CONFIGS[arm]
    return ['sumo', '-n', ACTUATED_NET if signals == 'actuated' else cs.DATA + 'malta.net.xml',
            '-r', corridors + ',' + background(demand, seed),
            '--seed', str(seed), '--begin', '0', '--end', str(cs.END),
            '--time-to-teleport', '-1', '--ignore-route-errors', 'false',
            '--no-step-log', 'true', '--duration-log.disable', 'true', '--no-warnings', 'true',
            '--tripinfo-output', out + 'tripinfo.xml', '--tripinfo-output.write-unfinished', 'true',
            '--edgedata-output', out + 'edgedata_%d.xml' % seed,
            '--summary-output', out + 'summary_%d.xml' % seed,
            '--summary-output.period', str(cs.STEP)] + extra


def run_sumo(arm, demand, seed):
    from Malta.build_file import write_file
    out = out_dir(arm, demand, seed)
    os.makedirs(out, exist_ok=True)
    corridors = out + 'corridors.rou.xml'
    write_file(corridors, corridor_flows(arm, demand))
    res = subprocess.run(sumo_command(arm, demand, seed, corridors, out), capture_output=True, text=True,
                         creationflags=cs._low_priority())
    if res.returncode:
        raise RuntimeError('sumo exit %d: %s' % (res.returncode, res.stderr[-2000:]))
    rows = cs.trip_rows(out + 'tripinfo.xml')
    os.remove(out + 'tripinfo.xml')
    os.remove(corridors)
    cs.write_trips(rows, out)


class Greedy:
    """The greedy controller behind the policy interface that compliance_sweep.run_torrs uses."""

    def __init__(self, env):
        from envs.Malta_env import MaltaController
        self.rule = MaltaController(env.node_names, env.rc_names)
        self.n_a = env.n_a_ls
        self.n_signal = len(env.node_names)

    def reset(self):
        pass

    def forward(self, ob, done, out_type):
        # As main.run_greedy: clip to the signal's phases; route agents always advise route A.
        acts = [min(int(a), n - 1) for a, n in zip(self.rule.forward(ob), self.n_a[:self.n_signal])]
        acts += [0] * (len(self.n_a) - self.n_signal)
        return [np.eye(n)[a] for a, n in zip(acts, self.n_a)]


def run_learned(env, model, arm, demand, seed):
    """One episode through the RQ3 runner, which repeats the RQ1 evaluation exactly."""
    env.demand_factor = demand
    cs.out_dir = lambda *_: out_dir(arm, demand, seed)
    if arm == 'greedy':
        update, env.update_fingerprint = env.update_fingerprint, lambda policy: None    # as run_greedy
        try:
            cs.run_torrs(env, Greedy(env), arm, 1.0, seed)
        finally:
            env.update_fingerprint = update
    else:
        cs.run_torrs(env, model, arm, 1.0 if arm == 'ma2c' else 0.0, seed)


def worker(index, jobs, results, threads):
    cs._lower_own_priority()
    os.environ.update(TF_CPP_MIN_LOG_LEVEL='3', CUDA_VISIBLE_DEVICES='-1', TF_ENABLE_ONEDNN_OPTS='0')
    os.makedirs(LOGS, exist_ok=True)
    sys.stdout = sys.stderr = open(LOGS + 'worker_%d_%d.log' % (index, os.getpid()), 'w', buffering=1,
                                   encoding='utf-8')
    env = model = None
    while True:
        job = jobs.get()
        if job is None:
            return
        t0 = time.time()
        try:
            if job[0] in LEARNED:
                if model is None:
                    os.cpu_count = lambda: threads      # MA2C sizes its thread pools from this
                    env, model = cs.build_torrs(FIRST_PORT + index)
                run_learned(env, model, *job)
            else:
                run_sumo(*job)
            results.put((job, time.time() - t0, None))
        except Exception:
            results.put((job, time.time() - t0, traceback.format_exc()))


def make_jobs(arms, demands, seeds):
    return [(arm, d, seed) for d in demands for seed in seeds for arm in arms]


def check(demand=1.0):
    """Compare every finished run at base demand with the RQ1 run, trip for trip."""
    bad = 0
    for arm, d, seed in make_jobs(ARMS, [demand], SEEDS):
        if not is_done((arm, d, seed)):
            continue
        new = pd.read_csv(out_dir(arm, d, seed) + 'trip.csv')
        if arm == 'static_shortest':
            old = pd.read_csv('results/rq3/raw/static_shortest/c1.00/%d/trip.csv' % seed)
        else:
            old = pd.read_csv('Malta/signal_route/' + RQ1_TRIPS[arm] + 'Malta_signal_route_trip.csv')
            old = old[old.episode == SEEDS.index(seed) + 1]
        a, b = (t[cs.TRIP_COLUMNS].sort_values('id').reset_index(drop=True).astype({'id': str}) for t in (new, old))
        same = len(a) == len(b) and (a.id == b.id).all() and np.allclose(a.iloc[:, 1:].astype(float),
                                                                         b.iloc[:, 1:].astype(float), atol=0.006)
        bad += not same
        print('%-20s seed %d: %s (%d and %d trips, mean %.2f and %.2f s)' % (
            arm, seed, 'IDENTICAL' if same else 'DIFFERENT', len(a), len(b), a.duration_sec.mean(),
            b.duration_sec.mean()), flush=True)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--demand', default='1.10', help='comma-separated; run in this order')
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=2, help='TensorFlow threads per worker')
    ap.add_argument('--check', action='store_true', help='compare the base-demand runs with RQ1')
    a = ap.parse_args(argv)
    if a.check:
        return 1 if check() else 0
    arms = a.arms.split(',')
    if set(arms) - set(ARMS):
        ap.error('unknown arm in %s' % a.arms)
    todo = []
    for d in map(float, a.demand.split(',')):           # the base-demand check needs one seed only
        todo += make_jobs(arms, [d], [int(s) for s in a.seeds.split(',')][:1 if d == 1.0 else None])
    left = [j for j in todo if not is_done(j)]
    print('%d runs, %d already done' % (len(todo), len(todo) - len(left)), flush=True)
    if not left:
        return 0

    ctx = mp.get_context('spawn')
    jobs, results = ctx.Queue(), ctx.Queue()
    n = min(a.workers, len(left))
    for j in left + [None] * n:
        jobs.put(j)
    procs = [ctx.Process(target=worker, args=(i, jobs, results, a.threads)) for i in range(n)]
    for p in procs:
        p.start()
    failed, got, t0 = [], 0, time.time()
    while got < len(left):
        try:
            job, sec, err = results.get(timeout=60)
        except Exception:
            if not any(p.is_alive() for p in procs):
                print('workers stopped early after %d of %d runs' % (got, len(left)), flush=True)
                return 1
            continue
        got += 1
        if err:
            failed.append(job)
        print('%s %d/%d %s f%.2f seed %d: %s in %.0f s (elapsed %.0f min)' % (
            time.strftime('%H:%M:%S'), got, len(left), *job, 'FAILED\n' + err if err else 'ok', sec,
            (time.time() - t0) / 60), flush=True)
    for p in procs:
        p.join()
    print('PEAK RUNS DONE: %d ok, %d failed %s' % (got - len(failed), len(failed), failed), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
