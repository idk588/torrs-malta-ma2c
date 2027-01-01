# -*- coding: utf-8 -*-
"""Statistics tables for the results chapter (RQ1, RQ2, RQ3), from raw SUMO output.

    python thesis_stats.py rq1        python thesis_stats.py rq2        python thesis_stats.py rq3
    python thesis_stats.py peak       python thesis_stats.py signals

Reads only. Writes results/<rq>/per_run.csv (one row per simulation), summary.csv (mean, SD and
median over seeds) and tests.csv (paired tests). stats_compare.py defines travel, waiting,
completion, congested minutes, halted vehicle-hours and congested vehicle-time in the same way.

Measures, per run:
  travel_s, wait_s        mean over all inserted vehicles; unfinished trips count up to 3600 s
  wait_cap300_s           the same, with each vehicle's waiting capped at 300 s (exploratory)
  completion_pct          vehicles that arrived / vehicles inserted
  congested_min           minutes with more than 10% of the running vehicles halted
  halted_veh_h            vehicle-hours spent halted
  delay_veh_h             vehicle-hours lost against free-flow speed
  speed_kmh               mean network speed, weighted by running vehicles
  congested_vt_share      share of vehicle-time on roads averaging under half their speed limit
  congested_km            length of those roads (roads with at least 60 vehicle-seconds)
  delay_top20_share       share of all delay on the 20 worst roads
  vkt, vkt_minor_share    vehicle-km; share on residential, living-street and service roads
  imbalance               mean over the four corridors of |share of flow on route B - 0.5|
  travel_entry_s          RQ3 and peak only: mean time from planned departure to arrival (or 3600 s) over all
                          vehicles, so that queues outside the network count too
"""
import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = list(range(10000, 100001, 10000))
LEVELS = ['1.00', '1.06', '1.10', '1.13', '1.20', '2.00']
B = 'Malta/signal_route/'
TRIP = 'Malta_signal_route_trip.csv'
MINOR = {'highway.residential', 'highway.living_street', 'highway.service'}
METRICS = ['travel_s', 'wait_s', 'wait_cap300_s', 'completion_pct', 'congested_min', 'halted_veh_h',
           'delay_veh_h', 'speed_kmh', 'congested_vt_share', 'congested_km', 'delay_top20_share',
           'vkt', 'vkt_minor_share', 'imbalance']
RQ1 = {'ma2c': 'eva_data/', 'routing_off': 'ablation_data/routing_off/', 'greedy': 'greedy_data/',
       'fixed_static': 'baseline_data/fixed_static/',
       'actuated_static': 'baseline_data/actuated_static/',
       'fixed_rerouting': 'baseline_data/fixed_rerouting/',
       'actuated_rerouting': 'baseline_data/actuated_rerouting/'}
# RQ3 single comparisons at one level, each its own family: (arm, level) against (arm, level).
CONTROLS = [(('torrs', 1.0), ('torrs_coin', 1.0)), (('torrs', 1.0), ('static_shortest', 1.0)),
            (('torrs', 1.0), ('sumo_corridor', 1.0)), (('torrs', 1.0), ('sumo_all', 1.0)),
            (('torrs', 0.0), ('sumo_corridor', 0.0)),
            (('static_shortest', 1.0), ('sumo_corridor', 0.0)),
            # Added on 1 Jan 2027, after the results were known:
            (('torrs', 1.0), ('sumo_corridor', 0.0)), (('torrs_coin', 1.0), ('torrs', 0.0))]

_NET = {}


def net():
    """{edge: (length_m, is_minor)} and each corridor's edges that only one route uses."""
    if not _NET:
        from Malta.build_file import get_routes
        edges = {}
        for _, e in ET.iterparse('Malta/data/malta.net.xml'):
            if e.tag == 'edge':
                if e.get('function') != 'internal':
                    edges[e.get('id')] = (float(e.find('lane').get('length')), e.get('type') in MINOR)
                e.clear()
        _NET['edges'] = edges
        _NET['branches'] = [(set(a) - set(b), set(b) - set(a)) for a, b in get_routes()[0]]
    return _NET['edges'], _NET['branches']


def trip_metrics(t):
    wait, arrived = t['wait_sec'].astype(float), t['arrival_sec'].astype(float) >= 0
    return {'trips': len(t), 'arrived': int(arrived.sum()), 'completion_pct': arrived.mean() * 100,
            'travel_s': t['duration_sec'].astype(float).mean(), 'wait_s': wait.mean(),
            'wait_cap300_s': wait.clip(upper=300).mean()}


def summary_metrics(path):
    s = pd.DataFrame([e.attrib for e in ET.parse(path).getroot()]).astype(float)
    step = s['time'].diff().median()
    on = s[s['running'] > 0]
    return {'congested_min': (on['halting'] / on['running'] > 0.10).sum() * step / 60,
            'halted_veh_h': s['halting'].sum() * step / 3600,
            'speed_kmh': (on['running'] * on['meanSpeed']).sum() / on['running'].sum() * 3.6}


def edge_metrics(path):
    edges, branches = net()
    vkm, rows = {}, []
    for _, e in ET.iterparse(path):
        if e.tag == 'edge':
            t = float(e.get('sampledSeconds', 0))
            if t > 0 and e.get('speed') is not None:
                eid = e.get('id')
                length, minor = edges[eid]
                vkm[eid] = t * float(e.get('speed')) / 1000
                rows.append((t, float(e.get('speedRelative')), float(e.get('timeLoss')), length, minor,
                             vkm[eid]))
            e.clear()
    t, rel, loss, length, minor, km = (np.array(c) for c in zip(*rows))
    slow = rel < 0.5
    out = {'delay_veh_h': loss.sum() / 3600,
           'congested_vt_share': t[slow].sum() / t.sum(),
           'congested_km': length[slow & (t >= 60)].sum() / 1000,
           'delay_top20_share': np.sort(loss)[-20:].sum() / loss.sum(),
           'vkt': km.sum(), 'vkt_minor_share': km[minor.astype(bool)].sum() / km.sum()}
    shares = []
    for k, (a, b) in enumerate(branches, 1):
        flow = [sum(vkm.get(x, 0) for x in br) / (sum(edges[x][0] for x in br) / 1000) for br in (a, b)]
        shares.append(flow[1] / sum(flow))
        out['share_b_%d' % k] = shares[-1]
    out['imbalance'] = np.mean(np.abs(np.array(shares) - 0.5))
    return out


def one_run(job):
    """job = (labels, folder, seed, episode or None). episode None: one run per folder (RQ3)."""
    labels, folder, seed, episode = job
    t = pd.read_csv(folder + (TRIP if episode else 'trip.csv'))
    if episode:
        t = t[t['episode'] == episode]
    if t.empty:
        raise RuntimeError('no trips for seed %d in %s' % (seed, folder))
    return {**labels, 'seed': seed, **trip_metrics(t),
            **summary_metrics(folder + 'summary_%d.xml' % seed),
            **edge_metrics(folder + 'edgedata_%d.xml' % seed)}


def collect(jobs, out, workers=4):
    with ProcessPoolExecutor(workers) as ex:
        df = pd.DataFrame(list(ex.map(one_run, jobs, chunksize=2)))
    os.makedirs(out, exist_ok=True)
    df.to_csv(out + 'per_run.csv', index=False)
    return df


def holm(p):
    p = np.asarray(p, dtype=float)
    adj, run = np.empty(len(p)), 0.0
    for i, k in enumerate(np.argsort(p)):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def paired(x, y):
    """Paired tests of x - y (Series indexed by seed)."""
    d = (x - y).dropna()
    n, sd = len(d), d.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    same = sd == 0
    return {'n': n, 'mean': x.mean(), 'ref_mean': y.mean(), 'diff': d.mean(),
            'diff_pct': d.mean() / y.mean() * 100, 'ci_low': d.mean() - half, 'ci_high': d.mean() + half,
            't_p': 1.0 if same else stats.ttest_rel(x[d.index], y[d.index]).pvalue,
            'wilcoxon_p': 1.0 if same else stats.wilcoxon(d).pvalue,
            'dz': 0.0 if same else d.mean() / sd, 'seeds_lower': int((d < 0).sum())}


def add_holm(df, family):
    """Holm-adjusted p-values within each family (a list of columns)."""
    for p in ('t_p', 'wilcoxon_p'):
        df[p + '_holm'] = df.groupby(family)[p].transform(holm)
    return df


def save(df, tests, by, out, metrics=METRICS):
    s = df.groupby(by, sort=False)[metrics].agg(['mean', 'std', 'median'])
    s.columns = ['_'.join(c) for c in s.columns]
    s.reset_index().to_csv(out + 'summary.csv', index=False)
    tests.to_csv(out + 'tests.csv', index=False)


def series(df, metric, **where):
    for k, v in where.items():
        df = df[df[k] == v]
    return df.set_index('seed')[metric]


def rq1():
    out = 'results/rq1/'
    # static_shortest was run with the RQ3 sweep: same network, vehicles and seeds.
    df = collect([({'arm': a}, B + d, s, i) for a, d in RQ1.items() for i, s in enumerate(SEEDS, 1)]
                 + [({'arm': 'static_shortest'}, 'results/rq3/raw/static_shortest/c1.00/%d/' % s, s, None)
                    for s in SEEDS], out)
    rows = []
    for m in METRICS:
        ma2c = series(df, m, arm='ma2c')
        for a in list(RQ1) + ['static_shortest']:
            if a != 'ma2c':
                # The routing ablation is one planned comparison, so it is its own family.
                rows.append({'family': 'ablation' if a == 'routing_off' else 'baselines', 'metric': m,
                             'arm': 'ma2c', 'ref': a, **paired(ma2c, series(df, m, arm=a))})
    tests = add_holm(pd.DataFrame(rows), ['family', 'metric'])
    save(df, tests, ['arm'], out)
    return df, tests


def rq2():
    out = 'results/rq2/'
    arms = ['cloud', 'fog', 'hybrid']
    df = collect([({'arm': a, 'level': l}, 'Malta/runs/%s_base/eva_data/f%s/' % (a, l), s, i)
                  for a in arms for l in LEVELS for i, s in enumerate(SEEDS, 1)], out)
    rows = []
    for m in METRICS:
        for l in LEVELS:
            for x, y in (('fog', 'cloud'), ('hybrid', 'cloud'), ('hybrid', 'fog')):
                rows.append({'level': l, 'metric': m, 'arm': x, 'ref': y,
                             **paired(series(df, m, arm=x, level=l), series(df, m, arm=y, level=l))})
    tests = pd.DataFrame(rows)
    for p in ('t_p', 'wilcoxon_p'):
        tests[p + '_holm_level'] = tests.groupby(['metric', 'level'])[p].transform(holm)   # 3 pairs
    tests = add_holm(tests, ['metric'])                                                    # 18 tests
    save(df, tests, ['level', 'arm'], out)
    return df, tests


def entry_times(jobs, path):
    """travel_entry_s and blocked vehicles per run. travel_s leaves out vehicles that a queue kept
    from entering, and the delay of those that entered late. The planned departure is taken as the
    earliest departure of the same vehicle in any run with the same seed."""
    rows = []
    for seed in sorted({j[2] for j in jobs}):
        runs = {j: pd.read_csv(path(*j), usecols=['id', 'depart_sec', 'arrival_sec']).set_index('id')
                for j in jobs if j[2] == seed}
        plan = pd.concat([t.depart_sec for t in runs.values()]).groupby(level=0).min()
        for (arm, level, _), t in runs.items():
            end = t.arrival_sec.where(t.arrival_sec >= 0, 3600.0).reindex(plan.index, fill_value=3600.0)
            rows.append({'arm': arm, 'compliance': level, 'seed': seed, 'blocked': len(plan) - len(t),
                         'travel_entry_s': (end - plan).mean()})
    return pd.DataFrame(rows)


def rq3():
    from compliance_sweep import ARMS, make_jobs, out_dir, is_done, LEVELS as P, SEEDS as S
    out = 'results/rq3/'
    jobs = make_jobs(ARMS, P, S)
    done = [j for j in jobs if is_done(j)]
    print('%d of %d runs finished' % (len(done), len(jobs)))
    df = collect([({'arm': a, 'compliance': p}, out_dir(a, p, s), s, None) for a, p, s in done], out)
    df = df.merge(entry_times(done, lambda a, p, s: out_dir(a, p, s) + 'trip.csv'), on=['arm', 'compliance', 'seed'])
    df.to_csv(out + 'per_run.csv', index=False)
    metrics = METRICS + ['travel_entry_s']
    rows = []
    for name, seeds in (('30 seeds', S), ('first 10 seeds', S[:10])):
        d = df[df['seed'].isin(seeds)]
        for a in ('torrs', 'sumo_corridor', 'sumo_all'):
            for m in metrics:
                ref = series(d, m, arm=a, compliance=0.0)
                for p in P[1:]:
                    rows.append({'seeds': name, 'metric': m, 'arm': a, 'compliance': p, 'ref': a + ' at 0%',
                                 **paired(series(d, m, arm=a, compliance=p), ref)})
        for x, y in CONTROLS:
            for m in metrics:
                rows.append({'seeds': name, 'metric': m, 'arm': x[0], 'compliance': x[1],
                             'ref': '%s at %d%%' % (y[0], y[1] * 100),
                             **paired(series(d, m, arm=x[0], compliance=x[1]),
                                      series(d, m, arm=y[0], compliance=y[1]))})
    tests = add_holm(pd.DataFrame(rows), ['seeds', 'metric', 'arm', 'ref'])
    save(df, tests, ['arm', 'compliance'], out, metrics)
    return df, tests


def peak():
    """The RQ1 comparison at 1.10 demand. Same tests and families as rq1(), fixed before the runs."""
    from peak_runs import ARMS, SEEDS as S, is_done, make_jobs, out_dir
    out = 'results/peak/'
    jobs = [j for j in make_jobs(ARMS, [1.1], S) if is_done(j)]
    print('%d of %d runs finished' % (len(jobs), len(ARMS) * len(S)))
    df = collect([({'arm': a}, out_dir(a, d, s), s, None) for a, d, s in jobs], out)
    entry = entry_times(jobs, lambda a, d, s: out_dir(a, d, s) + 'trip.csv').drop(columns='compliance')
    df = df.merge(entry, on=['arm', 'seed'])
    df.to_csv(out + 'per_run.csv', index=False)
    metrics = METRICS + ['travel_entry_s']
    rows = []
    for m in metrics:
        ma2c = series(df, m, arm='ma2c')
        for a in ARMS:
            if a != 'ma2c':
                rows.append({'family': 'ablation' if a == 'routing_off' else 'baselines', 'metric': m,
                             'arm': 'ma2c', 'ref': a, **paired(ma2c, series(df, m, arm=a))})
    tests = add_holm(pd.DataFrame(rows), ['family', 'metric'])
    save(df, tests, ['arm'], out, metrics)
    return df, tests


def signals():
    """RQ1: how often each trained signal showed green, against the traffic it served.

    Only signals whose plan is one green, one yellow and one red phase. veh_h is the mean number of
    vehicles per run leaving the roads the signal controls."""
    from Malta.build_file import get_nodes, get_phases
    nodes, phases = get_nodes()[0], get_phases()[0]
    single = [n for n in nodes if len(phases[n]) == 3 and set(phases[n][0]) <= set('Gg')
              and set(phases[n][1]) <= set('Yy') and set(phases[n][2]) <= set('r')]
    plan, inc = {}, {}
    for _, e in ET.iterparse('Malta/data/malta.net.xml'):
        if e.tag == 'tlLogic' and e.get('id') in single:
            d = [float(p.get('duration')) for p in e.findall('phase')]
            plan[e.get('id')] = d[0] / sum(d)
        elif e.tag == 'connection' and e.get('tl') in single:
            inc.setdefault(e.get('from'), set()).add(e.get('tl'))
        if e.tag != 'phase':
            e.clear()
    flow = dict.fromkeys(single, 0.0)
    for sd in SEEDS:
        for _, e in ET.iterparse(B + 'eva_data/edgedata_%d.xml' % sd):
            if e.tag == 'edge' and e.get('id') in inc:
                for n in inc[e.get('id')]:
                    flow[n] += float(e.get('left', 0)) / len(SEEDS)
            e.clear()
    a = pd.read_csv(B + 'eva_data/Malta_signal_route_control.csv', usecols=['action']).action
    a = np.array([[int(x) for x in row.split(',')] for row in a])
    df = pd.DataFrame([{'signal': n, 'veh_h': flow[n], 'plan_green': plan[n],
                        **{c: (a[:, nodes.index(n)] == k).mean() for k, c in enumerate(('green', 'yellow', 'red'))}}
                       for n in single])
    df.to_csv('results/rq1/signals.csv', index=False)
    r = stats.spearmanr(df.veh_h, df.green)
    w = np.average(df.green, weights=df.veh_h)
    print('%d signals; green %.3f (plan %.3f), weighted by traffic %.3f; Spearman %.3f p=%.1e'
          % (len(df), df.green.mean(), df.plan_green.mean(), w, r.statistic, r.pvalue))
    print(df.groupby(pd.cut(df.veh_h, [-1, 1, 50, 150, 1e6]))[['green', 'yellow', 'red']].agg(['mean', 'size']).round(3))


if __name__ == '__main__':
    if sys.argv[1] == 'signals':
        signals()
        sys.exit()
    pd.set_option('display.width', 250, 'display.max_columns', 60, 'display.max_rows', 500)
    df, tests = {'rq1': rq1, 'rq2': rq2, 'rq3': rq3, 'peak': peak}[sys.argv[1]]()
    by = [c for c in ('level', 'arm', 'compliance') if c in df]
    print(df.groupby(by, sort=False)[METRICS].mean().round(3).to_string())
