# -*- coding: utf-8 -*-
"""RQ3 compliance sweep (design: docs/superpowers/specs/2026-12-30-rq3-compliance-sweep-design.md).

Runs one simulation per (arm, compliance level, seed). A driver's compliance is one fixed
draw, so the drivers who comply at 30% also comply at 40%, and the same drivers comply in
every arm.

  torrs          RQ1 MA2C signals; route agents advise corridor drivers
  torrs_coin     RQ1 MA2C signals; a coin flip advises corridor drivers (100% only)
  sumo_corridor  fixed-time signals; SUMO rerouting for compliant corridor drivers
  sumo_all       fixed-time signals; SUMO rerouting for compliant drivers of all kinds
  static_shortest fixed-time signals; corridor drivers start on the faster route and never
                 change (100% only). The other arms' default is route A, which is the slower
                 one in corridors 2 and 3

Each run writes results/rq3/raw/<arm>/c<level>/<seed>/: trip.csv, summary_<seed>.xml and
edgedata_<seed>.xml, plus routing.csv for the TORRS arms. trip.csv is written last, so a run
that has it is complete and is skipped when the sweep is started again.

Usage (from the project root):
    python compliance_sweep.py --arms torrs,torrs_coin --workers 4
    python compliance_sweep.py --arms sumo_corridor,sumo_all --workers 6
    python compliance_sweep.py --arms torrs --levels 1.0 --seeds 10000 --workers 1
"""
import argparse
import hashlib
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

CONFIG = './config/config_ma2c_Malta.ini'
MODEL_DIR = 'Malta/signal_route/model/'
CHECKPOINT = 72000
DATA = 'Malta/data/'
RAW = 'results/rq3/raw/'
PROBLEM = 'signal_route'
SEEDS = list(range(10000, 300001, 10000))   # the first 10 are the RQ1/RQ2 test seeds
LEVELS = [round(0.1 * i, 1) for i in range(11)]
ARMS = ('torrs', 'torrs_coin', 'sumo_corridor', 'sumo_all', 'static_shortest')
ONE_LEVEL = ('torrs_coin', 'static_shortest')   # arms without a compliance level; stored at 100%
FASTER_ON_B = (2, 3)                            # corridors whose route B is faster at free flow
END, STEP = 3600, 5
FIRST_PORT = 40                             # TraCI 27540 on; exp_40.* on (0-20 are used elsewhere)
TRIP_COLUMNS = ['id', 'depart_sec', 'arrival_sec', 'duration_sec', 'wait_step', 'wait_sec']


# ── compliance ───────────────────────────────────────────────────────────────

def driver_draw(seed, vehicle_id):
    """The driver's fixed number in [0, 1); the driver complies at level p if it is below p."""
    digest = hashlib.sha256(('%d:%s' % (seed, vehicle_id)).encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') / 2.0 ** 64


def complies(seed, vehicle_id, level):
    return driver_draw(seed, vehicle_id) < level


# ── runs ─────────────────────────────────────────────────────────────────────

def out_dir(arm, level, seed):
    return '%s%s/c%.2f/%d/' % (RAW, arm, level, seed)


def is_done(job):
    return os.path.exists(out_dir(*job) + 'trip.csv')


def trip_rows(trip_xml):
    return [(t.get('id'), t.get('depart'), t.get('arrival'), t.get('duration'),
             t.get('waitingCount'), t.get('waitingTime')) for t in ET.parse(trip_xml).getroot()]


def write_trips(rows, out):
    """Write trip.csv in one step; it marks the run as complete."""
    if not rows:
        raise RuntimeError('no trips recorded in %s' % out)
    pd.DataFrame(rows, columns=TRIP_COLUMNS).to_csv(out + 'trip.csv.tmp', index=False)
    os.replace(out + 'trip.csv.tmp', out + 'trip.csv')


def route_vehicle_ids(path):
    """IDs of every vehicle in a route file; <flow> vehicles are named <flow id>.<n>."""
    ids = []
    for _, e in ET.iterparse(path):
        if e.tag in ('vehicle', 'trip'):
            ids.append(e.get('id'))
        elif e.tag == 'flow':
            hours = (float(e.get('end')) - float(e.get('begin'))) / 3600.0
            n = int(np.ceil(float(e.get('vehsPerHour')) * hours)) + 2   # spare IDs are ignored
            ids += ['%s.%d' % (e.get('id'), k) for k in range(n)]
        if e.tag in ('vehicle', 'trip', 'flow'):
            e.clear()
    return ids


def run_sumo(arm, level, seed):
    """Plain SUMO with the RQ1 baseline settings; only compliant drivers get the rerouting device."""
    from baselines import REROUTING
    from Malta.build_file import bg_period, gen_background_file, get_flows, output_flows, write_file

    out = out_dir(arm, level, seed)
    os.makedirs(out, exist_ok=True)
    corridors = out + 'corridors.rou.xml'
    flows = output_flows(get_flows())
    if arm == 'static_shortest':
        for c in FASTER_ON_B:
            flows = flows.replace('route="route_%d_1"' % c, 'route="route_%d_2"' % c)
    write_file(corridors, flows)
    background = DATA + gen_background_file(DATA, seed, bg_period(1.0), generate=False)

    ids = [] if arm == 'static_shortest' else route_vehicle_ids(corridors)
    if arm == 'sumo_all':
        ids += route_vehicle_ids(background)
    chosen = [v for v in ids if complies(seed, v, level)]

    trip_xml = out + 'tripinfo.xml'
    cmd = ['sumo', '-n', DATA + 'malta.net.xml', '-r', corridors + ',' + background,
           '--seed', str(seed), '--begin', '0', '--end', str(END),
           '--time-to-teleport', '-1', '--ignore-route-errors', 'false',
           '--no-step-log', 'true', '--duration-log.disable', 'true', '--no-warnings', 'true',
           '--tripinfo-output', trip_xml, '--tripinfo-output.write-unfinished', 'true',
           '--edgedata-output', out + 'edgedata_%d.xml' % seed,
           '--summary-output', out + 'summary_%d.xml' % seed,
           '--summary-output.period', str(STEP)]
    if chosen:
        # The ID list is too long for a Windows command line, so it goes in a config file.
        cfg = out + 'rerouting.sumocfg'
        write_file(cfg, '<configuration>\n  <device.rerouting.explicit value="%s"/>\n'
                        '</configuration>\n' % ','.join(chosen))
        i = REROUTING.index('--device.rerouting.probability')
        cmd += ['-c', cfg] + REROUTING[:i] + REROUTING[i + 2:]
    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=_low_priority())
    if res.returncode:
        raise RuntimeError('sumo exit %d: %s' % (res.returncode, res.stderr[-2000:]))
    rows = trip_rows(trip_xml)
    os.remove(trip_xml)
    os.remove(corridors)
    write_trips(rows, out)


def build_torrs(port):
    """The RQ1 environment and trained policy, with fixed per-driver compliance."""
    import configparser

    from agents.models import MA2C
    from envs.Malta_env import MaltaEnv
    from traci.exceptions import TraCIException

    class ComplianceEnv(MaltaEnv):
        level = 1.0
        advice = None      # vehicle id -> (corridor, complies, last advice)

        def _set_route(self, action):
            for i, rc_name in enumerate(self.rc_names):
                rc = self.rcs[rc_name]
                a = int(action[i])
                target = rc.forward_route[0] if a == 0 else rc.forward_route[1]
                for vid in self.sim.edge.getLastStepVehicleIDs(rc.up_edge):
                    if vid.split('_')[1] != rc.f_id:
                        continue
                    # The original code draws once per vehicle here. Drawing too keeps the random
                    # stream, and so the sampled actions, identical to the RQ1 evaluation at 100%.
                    np.random.choice(np.arange(2), p=[1.0, 0.0])
                    ok = complies(self.episode_seed, vid, self.level)
                    self.advice[vid] = (rc_name, int(ok), a)
                    if ok:
                        try:
                            self.sim.vehicle.setRoute(vid, target)
                        except TraCIException:
                            continue

    config = configparser.ConfigParser()
    config.read(CONFIG)
    env = ComplianceEnv(config['ENV_CONFIG'], PROBLEM, port=port, generate_traffic=False)
    env.train_mode = False
    model = MA2C(env.n_s_ls, env.n_a_ls, env.n_w_ls, env.n_f_ls, 0, config['MODEL_CONFIG'],
                 PROBLEM, agent_type=env.agent_type, n_o_ls=env.n_o_ls)
    if not model.load(MODEL_DIR, checkpoint=CHECKPOINT):
        raise RuntimeError('checkpoint-%d not found in %s' % (CHECKPOINT, MODEL_DIR))
    return env, model


def run_torrs(env, model, arm, level, seed):
    """One evaluation episode, sampling actions exactly as utils.Evaluator does."""
    out = out_dir(arm, level, seed)
    os.makedirs(out, exist_ok=True)
    n_signal = len(env.node_names)
    env.level, env.advice, env.cur_episode = level, {}, 0
    env.init_test_seeds([seed])
    env.init_data(True, out)
    coin = np.random.default_rng(seed)
    ob = env.reset(gui=False, test_ind=0)
    try:
        model.reset()
        done = True
        while True:
            policy = model.forward(ob, done, 'p')
            env.update_fingerprint(policy)
            action = [np.random.choice(np.arange(len(pi)), p=pi) for pi in policy]
            if arm == 'torrs_coin':
                action[n_signal:] = list(coin.integers(0, 2, size=len(action) - n_signal))
            ob, _, done, _, _, _, _, _, _ = env.step(action)
            if done:
                break
    finally:
        env.terminate()
    trip_xml = out + 'Malta_%s_trip.xml' % PROBLEM
    rows = None
    for _ in range(40):                     # SUMO may still be closing the file
        try:
            rows = trip_rows(trip_xml)
            break
        except (ET.ParseError, OSError):
            time.sleep(0.5)
    if rows is None:
        raise RuntimeError('unreadable %s' % trip_xml)
    pd.DataFrame([(v,) + r for v, r in env.advice.items()],
                 columns=['id', 'corridor', 'complies', 'last_advice']
                 ).to_csv(out + 'routing.csv', index=False)
    os.remove(trip_xml)
    write_trips(rows, out)


# ── workers ──────────────────────────────────────────────────────────────────

def _low_priority():
    return getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)


def _lower_own_priority():
    if os.name == 'nt':
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), _low_priority())


def worker(index, jobs, results, threads):
    _lower_own_priority()
    os.environ.update(TF_CPP_MIN_LOG_LEVEL='3', CUDA_VISIBLE_DEVICES='-1', TF_ENABLE_ONEDNN_OPTS='0')
    os.makedirs('results/rq3/logs', exist_ok=True)
    sys.stdout = sys.stderr = open('results/rq3/logs/worker_%d_%d.log' % (index, os.getpid()), 'w',
                                   buffering=1, encoding='utf-8')
    env = model = None
    while True:
        job = jobs.get()
        if job is None:
            return
        t0 = time.time()
        try:
            if job[0].startswith('torrs'):
                if model is None:
                    os.cpu_count = lambda: threads   # MA2C sizes its thread pools from this
                    env, model = build_torrs(FIRST_PORT + index)
                run_torrs(env, model, *job)
            else:
                run_sumo(*job)
            results.put((job, time.time() - t0, None))
        except Exception:
            results.put((job, time.time() - t0, traceback.format_exc()))


def make_jobs(arms, levels, seeds):
    """Seed by seed, so an interrupted sweep still has whole seeds."""
    return [(arm, level, seed) for seed in seeds for arm in arms for level in levels
            if arm not in ONE_LEVEL or level == 1.0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--levels', default=','.join('%.1f' % p for p in LEVELS))
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=2, help='TensorFlow threads per worker')
    a = ap.parse_args(argv)
    arms = a.arms.split(',')
    if set(arms) - set(ARMS):
        ap.error('unknown arm in %s' % a.arms)
    levels = [round(float(x), 2) for x in a.levels.split(',')]
    if any(not 0 <= p <= 1 for p in levels):
        ap.error('levels must be between 0 and 1')

    todo = make_jobs(arms, levels, [int(s) for s in a.seeds.split(',')])
    jobs_left = [j for j in todo if not is_done(j)]
    print('%d runs, %d already done' % (len(todo), len(todo) - len(jobs_left)), flush=True)
    if not jobs_left:
        return 0

    ctx = mp.get_context('spawn')
    jobs, results = ctx.Queue(), ctx.Queue()
    n = min(a.workers, len(jobs_left))
    for j in jobs_left:
        jobs.put(j)
    for _ in range(n):
        jobs.put(None)
    procs = [ctx.Process(target=worker, args=(i, jobs, results, a.threads)) for i in range(n)]
    for p in procs:
        p.start()
    failed, got, t0 = [], 0, time.time()
    while got < len(jobs_left):
        try:
            job, sec, err = results.get(timeout=60)
        except Exception:
            if not any(p.is_alive() for p in procs):
                print('workers stopped early after %d of %d runs' % (got, len(jobs_left)), flush=True)
                return 1
            continue
        got += 1
        if err:
            failed.append(job)
        print('%s %d/%d %s c%.2f seed %d: %s in %.0f s (elapsed %.0f min)' % (
            time.strftime('%H:%M:%S'), got, len(jobs_left), job[0], job[1], job[2],
            'FAILED\n' + err if err else 'ok', sec, (time.time() - t0) / 60), flush=True)
    for p in procs:
        p.join()
    print('SWEEP DONE: %d ok, %d failed %s' % (got - len(failed), len(failed), failed), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
