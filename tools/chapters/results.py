# -*- coding: utf-8 -*-
"""Builds RESULTS.docx from results/rq1, rq2, rq3 and peak. Run from the project root:

    python tools/chapters/results.py results/figures RESULTS.docx

This overwrites the file, so do not run it on a chapter that has been edited by hand in Word.
"""
import sys
import numpy as np
import pandas as pd
from chapterlib import Doc
from scipy import stats

sys.path.insert(0, '.')
from compliance_sweep import SEEDS as SEEDS3, complies, out_dir
from thesis_stats import holm, paired

FIG, OUT = sys.argv[1], sys.argv[2]
T1, S1, P1 = (pd.read_csv('results/rq1/%s.csv' % f) for f in ('tests', 'summary', 'per_run'))
T2, S2, P2 = (pd.read_csv('results/rq2/%s.csv' % f) for f in ('tests', 'summary', 'per_run'))
T3, P3 = (pd.read_csv('results/rq3/%s.csv' % f) for f in ('tests', 'per_run'))
TP, SP, PP = (pd.read_csv('results/peak/%s.csv' % f) for f in ('tests', 'summary', 'per_run'))
SG = pd.read_csv('results/rq1/signals.csv')
PB = np.mean([[int(x) for x in a.split(',')[186:]] for a in
              pd.read_csv('Malta/signal_route/eva_data/Malta_signal_route_control.csv', usecols=['action']).action])


def num(x, d=1, sign=False):
    s = '%.*f' % (d, abs(x))
    neg = x < 0 and float(s) != 0
    return ('−' if neg else '+' if sign and float(s) != 0 else '') + s


def pv(p):
    return '<0.001' if p < 0.001 else '%.3f' % p


def peq(p, rel='='):
    return 'p < 0.001' if p < 0.001 else 'p %s %.3f' % (rel, p)


def m1(arm, metric):
    return S1.set_index('arm').loc[arm, metric + '_mean']


def t1(ref, metric='travel_s'):
    return T1[(T1.ref == ref) & (T1.metric == metric)].iloc[0]


def mp(arm, metric):
    return SP.set_index('arm').loc[arm, metric + '_mean']


def tp(ref, metric='travel_s'):
    return TP[(TP.ref == ref) & (TP.metric == metric)].iloc[0]


def m2(arm, level, metric='travel_s'):
    return S2[(S2.arm == arm) & (S2.level == level)].iloc[0][metric + '_mean']


def t2(arm, ref, level, metric='travel_s'):
    return T2[(T2.arm == arm) & (T2.ref == ref) & (T2.level == level) & (T2.metric == metric)].iloc[0]


def ci(r, d=1):
    return '%s to %s' % (num(r.ci_low, d), num(r.ci_high, d))


def ci95(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def ttest(x):
    return stats.ttest_1samp(x, 0).pvalue


NAMES = {'ma2c': 'TORRS (MA2C)', 'routing_off': 'TORRS, routing off', 'fixed_static': 'Fixed-time',
         'static_shortest': 'Fixed-time, faster route', 'actuated_static': 'Actuated',
         'fixed_rerouting': 'Fixed-time + rerouting', 'actuated_rerouting': 'Actuated + rerouting', 'greedy': 'Greedy'}
d = Doc()
d.h1('Results')
d.p('This chapter reports the results for each research question in turn. All means are taken over the seeds and '
    'include every vehicle that entered the network, also those still driving when the hour ends. A negative difference in travel time '
    'means that the first controller named is faster. Unless stated otherwise, p-values are corrected with Holm’s '
    'method, and “significant” means a corrected p-value below 0.05 (Methodology, Section I). Each section ends with a '
    'short answer to its question.')

# ============================================================================================ RQ1
d.h2('A. RQ1: Learned Route Redistribution Compared with Rule-Based Routing')
d.p('*Travel time.* Table 1 gives the main measures at base demand, and Fig. 1 shows the travel times of the '
    'individual runs. The peak-season results follow at the end of this section. TORRS had a mean travel time of %s s. That is %s s (%s%%) less than fixed-time control without '
    'rerouting, and TORRS was faster on %d of the 10 seeds. The difference is not significant after correction, '
    'however (Table 2). Against actuated signals there was no clear difference: TORRS was %s s slower on average, '
    'with a confidence interval from %s s.'
    % (num(m1('ma2c', 'travel_s')), num(-t1('fixed_static')['diff']), num(-t1('fixed_static').diff_pct),
       t1('fixed_static').seeds_lower, num(t1('actuated_static')['diff']), ci(t1('actuated_static'))))
rows = [['Controller', 'Travel time (s)', 'Waiting time (s)', 'Completed trips (%)', 'Total delay (veh-h)',
         'Network speed (km/h)', 'Congestion duration (min)']]
for a, n in NAMES.items():
    rows.append([n] + [num(m1(a, k), dd) for k, dd in (('travel_s', 1), ('wait_s', 1), ('completion_pct', 1),
                                                       ('delay_veh_h', 1), ('speed_kmh', 1), ('congested_min', 1))])
d.table('**Table 1.** RQ1: means over 10 seeds at base demand.', [27, 11, 11, 13, 12, 13, 13], rows, align='lrrrrrr')
fr, ar = t1('fixed_rerouting'), t1('actuated_rerouting')
W4 = P1[P1.seed == 40000].set_index('arm').wait_s
W43 = P3[P3.seed == 40000]
assert (W43[W43.arm == 'sumo_all'].wait_s > 60).sum() >= 2 and (W43[W43.arm == 'torrs'].wait_s < 20).sum() >= 2
F30 = T3[(T3.seeds == '30 seeds') & (T3.metric == 'travel_s') & (T3.arm == 'torrs') & (T3.compliance == 1.0)
         & (T3.ref == 'sumo_corridor at 0%')].iloc[0]
w9 = P1[(P1.arm == 'ma2c') & (P1.seed != 40000)].wait_s
BASE6 = ['fixed_static', 'static_shortest', 'actuated_static', 'fixed_rerouting', 'actuated_rerouting', 'greedy']
nine = P1[P1.seed != 40000].pivot(index='seed', columns='arm', values='travel_s')
n9 = {a: paired(nine['ma2c'], nine[a]) for a in BASE6}
ht, hw = (dict(zip(BASE6, holm([n9[a][k] for a in BASE6]))) for k in ('t_p', 'wilcoxon_p'))
for a in ('fixed_static', 'static_shortest', 'fixed_rerouting', 'actuated_rerouting'):
    assert ht[a] < 0.05 and hw[a] < 0.05 and (n9[a]['diff'] > 0) == ('rerouting' in a), (a, ht[a], hw[a])
print('without seed 40000, Holm t / W:', {a: (round(ht[a], 4), round(hw[a], 4)) for a in BASE6})
d.p('SUMO rerouting was faster than TORRS on almost every seed. Its travel times were %s s shorter under fixed-time '
    'signals and %s s shorter under actuated signals, and TORRS was the faster controller on only %d and %d of the 10 '
    'seeds. The Wilcoxon test finds both differences significant (p = %s and %s) and the t-test does not (p = %s and '
    '%s), so the evidence is strong but not conclusive.'
    % (num(fr['diff']), num(ar['diff']), fr.seeds_lower, ar.seeds_lower, pv(fr.wilcoxon_p_holm),
       pv(ar.wilcoxon_p_holm), pv(fr.t_p_holm), pv(ar.t_p_holm)))
d.p('The two tests disagree because of one run. With seed 40,000 the network became congested under TORRS and the mean '
    'wait rose to %s s, against %s s to %s s on the other nine seeds. The same happened with routing off (%s s) but not '
    'under fixed-time control (%s s), so the learned routing alone did not cause it. In the runs of Section C, however, '
    'this seed also became congested in some runs with fixed-time signals and stayed free in some runs with the learned '
    'signals, so one seed cannot show the cause. In a check made after the results were known, leaving out this seed '
    'makes TORRS significantly slower than both rerouting baselines and significantly faster than both versions of '
    'fixed-time control. The 30 seeds of Section C do not confirm the second point: over them, TORRS was only %s s '
    'faster than fixed-time control (uncorrected p = %s and %s). The seed was kept, because such a breakdown is part of '
    'how TORRS performs.'
    % (num(W4['ma2c']), num(w9.min()), num(w9.max()), num(W4['routing_off']), num(W4['fixed_static']),
       num(-F30['diff']), pv(F30.t_p), pv(F30.wilcoxon_p)))
d.figure(FIG + '/fig_rq1.png', '**Fig. 1.** RQ1 at base demand: mean travel time by controller. Grey dots are single runs, large dots '
         'the mean over 10 seeds, and lines the 95%% confidence interval. Greedy (%s s) is left out.'
         % num(m1('greedy', 'travel_s'), 0),
         'Dot plot of mean travel time for seven controllers with confidence intervals')
rows = [['TORRS compared with', 'Difference (s)', '95% CI', 'Seeds with TORRS faster', 't-test p', 'Wilcoxon p']]
for a in ('fixed_static', 'static_shortest', 'actuated_static', 'fixed_rerouting', 'actuated_rerouting', 'greedy',
          'routing_off'):
    r = t1(a)
    rows.append([NAMES[a] + (' †' if a == 'routing_off' else ''), num(r['diff'], 1, True), ci(r),
                 '%d of 10' % r.seeds_lower, pv(r.t_p_holm), pv(r.wilcoxon_p_holm)])
d.table('**Table 2.** RQ1 at base demand: paired differences in mean travel time (TORRS minus the other controller).',
        [29, 14, 19, 15, 11, 12], rows, align='lrrrrr',
        note='p-values are Holm-corrected over the six baselines. † Planned separately and not corrected.')
d.p('The rerouting baselines had two advantages. They could move every vehicle, while TORRS could only advise corridor '
    'vehicles. They also updated each route every minute, while TORRS advises a driver only at the start of the '
    'corridor. Section C repeats the comparison with rerouting limited to the corridor vehicles.')
g1 = lambda a: P1[P1.arm == a].set_index('seed').travel_s
sf, sr, st = paired(g1('static_shortest'), g1('fixed_static')), paired(g1('static_shortest'), g1('fixed_rerouting')), t1('static_shortest')
assert sf['t_p'] > 0.05 and sf['wilcoxon_p'] > 0.05 and sr['t_p'] < 0.001
d.p('Starting every corridor driver on the faster route is not enough to explain this advantage. That baseline averaged '
    '%s s, only %s s less than fixed-time control (95%% confidence interval %s s to %s s, not significant) and %s s more '
    'than fixed-time control with rerouting. TORRS was faster than it on %d of 10 seeds, by %s s on average, but again '
    'not significantly. The strength of SUMO rerouting therefore appears to lie mainly in reacting to current traffic, '
    'and not in avoiding a poor default route.'
    % (num(m1('static_shortest', 'travel_s')), num(-sf['diff']), num(-sf['ci_high']), num(-sf['ci_low']),
       num(sr['diff']), st.seeds_lower, num(-st['diff'])))
kept = (1 - P1[P1.arm == 'greedy'].trips.mean() / P1[P1.arm == 'fixed_static'].trips.mean()) * 100
assert P1[P1.arm != 'greedy'].trips.min() >= 3983
d.p('The greedy controller was by far the slowest, at %s s, and completed only %s%% of the trips. Its queues also kept '
    'about %s%% of the vehicles from entering the network, and these are not counted. As explained in the '
    'Methodology, its rule does not suit Malta’s junctions, so this result says little about TORRS.'
    % (num(m1('greedy', 'travel_s')), num(m1('greedy', 'completion_pct')), num(kept, 0)))
calm = P1[(P1.arm == 'ma2c')].congested_min
d.p('*Congestion duration.* The network was congested for %s minutes per hour on average under TORRS, %s under '
    'fixed-time control and %s under actuated control. With rerouting it was %s minutes, only the first moments of each '
    'run. None of the differences between TORRS and these controllers is significant, because congestion was concentrated in a few runs: under TORRS, '
    '%d of the 10 runs had less than one congested minute, and seed 40,000 alone had %s.'
    % (num(m1('ma2c', 'congested_min')), num(m1('fixed_static', 'congested_min')),
       num(m1('actuated_static', 'congested_min')), num(m1('fixed_rerouting', 'congested_min')),
       (calm < 1).sum(), num(calm.max())))
im = t1('fixed_rerouting', 'imbalance')
sh = P1.groupby('arm')[['share_b_1', 'share_b_2', 'share_b_3', 'share_b_4']].mean() * 100
d.p('*Spatial flow distribution.* This is where TORRS differs most from the baselines (Fig. 2). It sent between %s%% and '
    '%s%% of each corridor’s traffic along route B, so both routes of every corridor were used. The route imbalance, '
    'where 0 is an even split and 0.5 means that one route carries everything, was %s for TORRS, %s without rerouting '
    'and %s with SUMO rerouting under fixed-time signals. TORRS was more even than every baseline on all 10 seeds '
    '(corrected p < 0.001 for the t-test, p ≤ %s for the Wilcoxon test).'
    % (num(sh.loc['ma2c'].min(), 0), num(sh.loc['ma2c'].max(), 0), num(m1('ma2c', 'imbalance'), 2),
       num(m1('fixed_static', 'imbalance'), 2), num(m1('fixed_rerouting', 'imbalance'), 2),
       pv(T1[(T1.metric == 'imbalance') & (T1.family == 'baselines')].wilcoxon_p_holm.max())))
assert (T1[(T1.metric == 'imbalance') & (T1.family == 'baselines')].t_p_holm < 0.001).all()
assert (T1[(T1.metric == 'imbalance')].seeds_lower == 10).all()
d.figure(FIG + '/fig_routes.png', '**Fig. 2.** RQ1 at base demand: share of each corridor’s traffic on route B, mean over '
         '10 seeds.',
         'Dot plot of the share of vehicles on route B in four corridors under three controllers')
ck, mn = t1('fixed_static', 'congested_km'), t1('fixed_rerouting', 'vkt_minor_share')
d.p('An even split is not the same as a good split. In corridors 2 and 3 route B is much faster, and SUMO rerouting '
    'moved about %s%% of the vehicles there, while TORRS moved only %s%% and %s%%. In corridor 4, where route A is '
    'slightly faster, SUMO rerouting left nearly everyone on it, while TORRS still sent %s%% along route B. TORRS '
    'spreads traffic, but it does not favour the faster route. Its route agents chose route B in %s%% of their '
    'decisions, close to a coin flip.'
    % (num(sh.loc['fixed_rerouting', ['share_b_2', 'share_b_3']].mean(), 0), num(sh.loc['ma2c', 'share_b_2'], 0),
       num(sh.loc['ma2c', 'share_b_3'], 0), num(sh.loc['ma2c', 'share_b_4'], 0), num(100 * PB)))
d.p('Spreading corridor traffic did not reduce the amount of slow road. The length of road with an average speed below '
    'half the limit was %s km under TORRS, against %s km to %s km for the SUMO baselines without the learned signals '
    '(p < 0.001). With routing off it was %s km, so the learned signals, and not the routing, account for most of this. '
    'Traffic on minor roads hardly changed: %s%% of vehicle-kilometres under TORRS, %s%% under fixed-time control and '
    '%s%% with rerouting. There is no sign that TORRS pushes traffic into residential streets.'
    % (num(m1('ma2c', 'congested_km')),
       num(min(m1(a, 'congested_km') for a in ('fixed_static', 'static_shortest', 'actuated_static', 'fixed_rerouting', 'actuated_rerouting'))),
       num(max(m1(a, 'congested_km') for a in ('fixed_static', 'static_shortest', 'actuated_static', 'fixed_rerouting', 'actuated_rerouting'))),
       num(m1('routing_off', 'congested_km')), num(100 * m1('ma2c', 'vkt_minor_share'), 2),
       num(100 * m1('fixed_static', 'vkt_minor_share'), 2), num(100 * m1('fixed_rerouting', 'vkt_minor_share'), 2)))
assert all(t1(a, 'congested_km').t_p_holm < 0.001 for a in ('fixed_static', 'static_shortest', 'actuated_static', 'fixed_rerouting', 'actuated_rerouting'))
ab, aw, ac = t1('routing_off'), t1('routing_off', 'wait_s'), t1('routing_off', 'delay_top20_share')
d.p('*What the route agents add.* Turning the route agents off, with the same trained signals and seeds, shows their '
    'own contribution. Route redistribution shortened the mean travel time by %s s (%s%%; 95%% confidence interval %s '
    's; t-test p = %s, Wilcoxon p = %s) and helped on %d of 10 seeds. The mean waiting time fell by %s s, but this '
    'difference is not significant (p = %s). Redistribution also made delay less concentrated: the 20 worst road '
    'sections carried %s%% of all delay with routing on and %s%% with routing off (p = %s).'
    % (num(-ab['diff']), num(-ab.diff_pct), '%s to %s' % (num(-ab.ci_high), num(-ab.ci_low)), pv(ab.t_p),
       pv(ab.wilcoxon_p), ab.seeds_lower, num(-aw['diff']), pv(aw.t_p), num(100 * ac['mean'], 0),
       num(100 * ac.ref_mean, 0), pv(ac.t_p)))
hi, lo = SG[SG.veh_h > 150], SG[SG.veh_h <= 1]
d.p('*What the signal agents learned.* At the 171 signals with a single green phase, the fixed plans show green %s%% of '
    'the time. The trained agents showed green only %s%% of the time. The share rises with the traffic a signal serves '
    '(Spearman correlation %s, p < 0.001), from %s%% at signals with almost no traffic to %s%% at the %d busiest '
    'signals. The agents therefore learned to favour green where there is traffic. At quiet signals they receive almost '
    'no reward signal to learn from, and choose among green, yellow and red nearly at random. Even at busy signals '
    'they interrupt the traffic far more often than the fixed plans do. This probably explains the longer slow road '
    'under TORRS, and it leaves clear room for improvement.'
    % (num(100 * SG.plan_green.mean(), 0), num(100 * SG.green.mean(), 0),
       num(SG.veh_h.corr(SG.green, method='spearman'), 2), num(100 * lo.green.mean(), 0), num(100 * hi.green.mean(), 0),
       len(hi)))
PK = {a: tp(a) for a in BASE6 + ['routing_off']}
LOSS, GAIN = ('actuated_static', 'fixed_rerouting', 'actuated_rerouting'), ('fixed_static', 'static_shortest')
wp, w0 = (x.pivot(index='seed', columns='arm', values='travel_s') for x in (PP, P1))


def family(*tables):
    """Holm-corrected (t-test, Wilcoxon) p-values of TORRS against the six baselines, over all tables together."""
    r = [paired(w['ma2c'], w[a]) for w in tables for a in BASE6]
    return list(zip(holm([x['t_p'] for x in r]), holm([x['wilcoxon_p'] for x in r])))


drop = [dict(zip(BASE6, family(wp.drop(s)))) for s in wp.index]
both = dict(zip(BASE6, family(w0, wp)[6:]))
lost_t = sum(x['fixed_static'][0] > 0.05 for x in drop)
lost = sum(max(x['static_shortest']) > 0.05 for x in drop)
assert all(x['fixed_static'][1] < 0.05 for x in drop) and both['fixed_static'][1] < 0.05 < both['static_shortest'][1]
EN = {a: tp(a, 'travel_entry_s') for a in PK}
assert all(max(EN[a].t_p_holm, EN[a].wilcoxon_p_holm) < 0.05 and EN[a]['diff'] * PK[a]['diff'] > 0 for a in PK)
OTHER = ('wait_s', 'completion_pct', 'delay_veh_h', 'speed_kmh', 'congested_min')
for k in OTHER:
    assert all(max(tp(a, k).t_p_holm, tp(a, k).wilcoxon_p_holm) > 0.05 for a in GAIN), k
for k, sign in (('delay_veh_h', 1), ('speed_kmh', -1)):
    assert all(max(tp(a, k).t_p_holm, tp(a, k).wilcoxon_p_holm) < 0.05 and tp(a, k)['diff'] * sign > 0 for a in LOSS[1:]), k
shift = [paired(wp['ma2c'] - wp[a], w0['ma2c'] - w0[a]) for a in PK]
shift_p = min(min(x['t_p'], x['wilcoxon_p']) for x in shift)
assert shift_p > 0.05 and PP[PP.arm == 'ma2c'].wait_s.max() < W4['ma2c']
assert all(max(PK[a].t_p_holm, PK[a].wilcoxon_p_holm) < 0.05 for a in BASE6)
assert all(max(x[a]) < 0.05 for x in drop + [both] for a in LOSS) and all(both[a][0] > 0.05 for a in GAIN)
assert all(PK[a]['diff'] < 0 for a in GAIN) and all(PK[a]['diff'] > 0 for a in LOSS)
assert PK['fixed_rerouting'].seeds_lower == PK['actuated_rerouting'].seeds_lower == 0
assert PK['actuated_static'].seeds_lower == 1 and '%.3f' % PK['fixed_static'].t_p_holm == '%.3f' % PK['static_shortest'].t_p_holm
chg = (wp - w0).mean()
print('peak: lost when one seed is dropped', lost_t, lost, 'shift p', round(shift_p, 3), 'joint', {a: tuple(np.round(v, 3)) for a, v in both.items()})
d.p('*Peak-season demand.* All eight controllers were also run at 1.10 times base demand, on the same ten seeds (Table '
    '3). The extra traffic changed their mean travel times by only %s s to %s s. TORRS averaged %s s. It was %s s faster '
    'than fixed-time control and %s s faster than fixed-time control with the faster route. It was %s s slower than '
    'actuated signals, and %s s and %s s slower than the two rerouting baselines, which were faster than TORRS on every '
    'seed. Both tests find all of these differences significant. They stay significant when the time is measured from '
    'each vehicle’s planned departure (Methodology, Section I).'
    % (num(chg.min(), 1, True), num(chg.max(), 1, True), num(mp('ma2c', 'travel_s')), num(-PK['fixed_static']['diff']),
       num(-PK['static_shortest']['diff']), num(PK['actuated_static']['diff']), num(PK['fixed_rerouting']['diff']),
       num(PK['actuated_rerouting']['diff'])))
rows = [['Controller', 'Travel time (s)', 'Difference (s)', '95% CI', 'Seeds with TORRS faster', 't-test p', 'Wilcoxon p'],
        [NAMES['ma2c'], num(mp('ma2c', 'travel_s')), '', '', '', '', '']]
for a in ('fixed_static', 'static_shortest', 'actuated_static', 'fixed_rerouting', 'actuated_rerouting', 'greedy',
          'routing_off'):
    r = PK[a]
    rows.append([NAMES[a] + (' †' if a == 'routing_off' else ''), num(r.ref_mean), num(r['diff'], 1, True), ci(r),
                 '%d of 10' % r.seeds_lower, pv(r.t_p_holm), pv(r.wilcoxon_p_holm)])
d.table('**Table 3.** RQ1 at peak-season demand: mean travel time over 10 seeds and paired differences (TORRS minus the '
        'other controller).', [26, 12, 12, 18, 12, 9, 11], rows, align='lrrrrrr',
        note='p-values are Holm-corrected over the six baselines. † Planned separately and not corrected.')
d.p('The gains and the losses are not equally certain. For both fixed-time baselines the t-test gives p = %s, just below '
    'the limit. In checks made after the results were known, leaving out one seed made the t-test non-significant in %d '
    'of 10 cases for fixed-time control, while the Wilcoxon test stayed significant in all 10. For the faster route, at '
    'least one of the two tests became non-significant in %d of 10 cases. When the two demand levels were corrected '
    'together, the gain over fixed-time control was significant only in the Wilcoxon test (p = %s and %s), and the gain '
    'over the faster route in neither test (p = %s and %s). The losses to actuated signals and to rerouting stayed '
    'significant in every one of these checks.'
    % ((pv(PK['fixed_static'].t_p_holm), lost_t, lost) + tuple(pv(p) for a in GAIN for p in both[a])))
d.p('The other measures point the same way. For waiting time, completed trips, total delay, network speed and congestion '
    'duration, no difference from either fixed-time baseline was significant in both tests. Against both rerouting '
    'baselines, TORRS also had significantly more total delay and a lower network speed.')
d.p('More differences are significant here than at base demand, but this does not show that the extra traffic caused the '
    'change. In another check made afterwards, no difference between TORRS and another controller changed significantly '
    'from one demand level to the other (uncorrected p ≥ %s). At base demand, the congested run with seed 40,000 hides '
    'most of the differences, and no peak-season run of TORRS became as congested.' % pv(shift_p))
ap, imp = PK['routing_off'], TP[TP.metric == 'imbalance']
assert (imp.seeds_lower == 10).all() and (TP[(TP.metric == 'congested_min') & (TP.ref != 'greedy')].t_p_holm > 0.05).all()
assert (TP[(TP.metric == 'congested_min') & (TP.ref != 'greedy')].wilcoxon_p_holm > 0.05).all()
d.p('Route redistribution helped again. With routing off, the mean travel time was %s s longer (95%% confidence '
    'interval %s s to %s s; t-test p = %s, Wilcoxon p = %s), and TORRS was faster on %d of 10 seeds. TORRS also split '
    'the corridor traffic more evenly than every other controller on all 10 seeds, with an imbalance of %s. Congestion duration '
    'did not differ significantly from any controller except greedy.'
    % (num(-ap['diff']), num(-ap.ci_high), num(-ap.ci_low), pv(ap.t_p), pv(ap.wilcoxon_p), ap.seeds_lower,
       num(mp('ma2c', 'imbalance'), 2)))
d.p('**Answer to RQ1.** Route redistribution had a benefit of its own: compared with the same signals without it, it cut '
    'travel time by %s%% at base demand and %s%% at peak-season demand, and it spread corridor traffic more evenly than '
    'any baseline. In Section C, however, no clear difference was found between the route agents and a coin flip at base '
    'demand, so there is no evidence that the benefit comes from what the agents learned. TORRS as a whole was not shown '
    'to be faster than fixed-time control at base demand. At peak-season demand it was significantly faster, but the '
    't-test only just reached significance and often lost it when one seed was left out. Actuated signals showed no clear difference from TORRS at base demand and were '
    'significantly faster at peak-season demand. Rule-based shortest-path rerouting of all vehicles was faster than '
    'TORRS on at least nine of the ten seeds at both levels. At base demand the two tests disagree on whether this is '
    'significant, but at peak-season demand and over the 30 seeds of Section C both find it significant. The Literature '
    'Review suggested that a network-aware router has room to outperform shortest-path rerouting. These results do not '
    'show that TORRS achieves this.' % (num(-ab.diff_pct), num(-ap.diff_pct)))

# ============================================================================================ RQ2
d.h2('B. RQ2: Cloud, Fog and Hybrid Architectures')
d.p('*Scalability.* The architectures differ most in size (Methodology, Table 5). The cloud design needs %s input '
    'values, 4.9 times as many as the fog design (30,008) and 4.6 times as many as the hybrid (32,288). It also has '
    'about 55%% more trainable parameters. This gap would grow with the network, because in the cloud design every new '
    'signal adds inputs to every existing agent, while in the fog design it adds them only within its district. The '
    'district summary makes the hybrid only slightly larger than the fog design.' % '146,913')
TR = {a: pd.read_csv('Malta/runs/%s_base/train_reward.csv' % a)['average waiting time'] for a in ('cloud', 'fog', 'hybrid')}
f25, l25 = {a: w[:25] for a, w in TR.items()}, {a: w[75:] for a, w in TR.items()}
d.p('*Training stability.* Fig. 3 shows the mean waiting time in each training episode. All three designs improved: '
    'between the first and the last 25 episodes, the average wait fell from %s s to %s s for cloud, from %s s to %s s '
    'for fog and from %s s to %s s for hybrid. The fog design improved fastest at the start, and the hybrid design '
    'most slowly. None of the curves is smooth. Even in the last 25 episodes, single episodes with a mean wait above '
    '50 s occurred %d times for cloud, %d for fog and %d for hybrid. The standard deviations in that period were %s s, '
    '%s s and %s s, so no design was clearly more stable than the others.'
    % (num(f25['cloud'].mean()), num(l25['cloud'].mean()), num(f25['fog'].mean()), num(l25['fog'].mean()),
       num(f25['hybrid'].mean()), num(l25['hybrid'].mean()), (l25['cloud'] > 50).sum(), (l25['fog'] > 50).sum(),
       (l25['hybrid'] > 50).sum(), num(l25['cloud'].std()), num(l25['fog'].std()), num(l25['hybrid'].std())))
d.figure(FIG + '/fig_training.png', '**Fig. 3.** RQ2: mean waiting time per training episode (grey) and its running '
         'median over 15 episodes (colour).', 'Three line charts of waiting time over 100 training episodes')
QK = [mp(a, 'travel_s') for a in LOSS]
assert min(m2(a, 1.1) for a in TR) > max(QK)
d.p('*Performance at base and peak-season demand.* Table 4 and Fig. 4 compare the trained designs on traffic they had '
    'not seen. At base demand the mean travel times lie between %s s and %s s, and at peak-season demand between %s s '
    'and %s s. None of the differences in travel time, waiting time, completed trips, total delay, network speed or '
    'congestion duration is significant at either level, even before correction. Peak-season demand itself had a '
    'small effect: compared with base demand, travel times rose by %s s to %s s. On the same peak-season traffic, all '
    'three designs were slower on average than actuated signals and the two rerouting baselines of RQ1 (%s s to %s s, '
    'Table 3). This comparison was not tested.'
    % (num(min(m2(a, 1.0) for a in TR)), num(max(m2(a, 1.0) for a in TR)), num(min(m2(a, 1.1) for a in TR)),
       num(max(m2(a, 1.1) for a in TR)), num(min(m2(a, 1.1) - m2(a, 1.0) for a in TR)),
       num(max(m2(a, 1.1) - m2(a, 1.0) for a in TR)), num(min(QK)), num(max(QK))))
q = T2[T2.metric.isin(['travel_s', 'wait_s', 'completion_pct', 'delay_veh_h', 'speed_kmh', 'congested_min']) & T2.level.isin([1.0, 1.1])]
assert (q.t_p > 0.05).all() and (q.wilcoxon_p > 0.05).all()
fc, hc, hf = t2('fog', 'cloud', 1.06), t2('hybrid', 'cloud', 2.0), t2('hybrid', 'fog', 2.0)
d.p('*Other demand levels.* Three differences stand out before correction. At 1.06, fog was %s s faster than cloud '
    '(uncorrected t-test p = %s). At twice the base demand, hybrid was the slowest design, by %s s against cloud and %s '
    's against fog (uncorrected p = %s and %s). When all 18 comparisons are taken into account, none remains '
    'significant (corrected p = %s, %s and %s). The confidence intervals show how much could have been missed: with 10 '
    'seeds, their half-width was between %s s and %s s, so smaller differences may exist that this experiment could '
    'not detect.'
    % (num(-fc['diff']), pv(fc.t_p), num(hc['diff']), num(hf['diff']), pv(hc.t_p), pv(hf.t_p), pv(fc.t_p_holm),
       pv(hc.t_p_holm), pv(hf.t_p_holm), num(((T2.ci_high - T2.ci_low) / 2)[T2.metric == 'travel_s'].min(), 0),
       num(((T2.ci_high - T2.ci_low) / 2)[T2.metric == 'travel_s'].max(), 0)))
x = T2[(T2.metric == 'travel_s') & (T2.t_p < 0.05)]
assert len(x) == 3, x
rows = [['Demand', 'Design', 'Travel time (s)', 'Waiting time (s)', 'Completed trips (%)', 'Total delay (veh-h)',
         'Congestion duration (min)', 'Route imbalance']]
for lv, ln in ((1.0, '1.00 (base)'), (1.1, '1.10 (peak season)'), (2.0, '2.00 (stress test)')):
    for i, a in enumerate(TR):
        rows.append([ln if i == 0 else '', a.capitalize()] +
                    [num(m2(a, lv, k), dd) for k, dd in (('travel_s', 1), ('wait_s', 1), ('completion_pct', 1),
                                                         ('delay_veh_h', 1), ('congested_min', 1), ('imbalance', 3))])
d.table('**Table 4.** RQ2: means over 10 seeds at three of the six demand levels.', [19, 10, 11, 11, 13, 12, 13, 12],
        rows, align='llrrrrrr')
d.figure(FIG + '/fig_levels.png', '**Fig. 4.** RQ2: mean travel time at six demand levels, with 95% confidence '
         'intervals over 10 seeds.', 'Dot plot of travel time for cloud, fog and hybrid at six demand levels')
d.p('The designs did differ in how they split the corridor traffic. At base demand the hybrid design had a route '
    'imbalance of %s, against %s for cloud and %s for fog (corrected t-test %s). Fog had the most even split at '
    'every level up to 1.20. This did not lead to a measurable difference in travel time. It may also reflect chance '
    'differences between the training runs, because each design was trained only once.'
    % (num(m2('hybrid', 1.0, 'imbalance'), 3), num(m2('cloud', 1.0, 'imbalance'), 3), num(m2('fog', 1.0, 'imbalance'), 3),
       peq(max(t2('hybrid', 'cloud', 1.0, 'imbalance').t_p_holm, t2('hybrid', 'fog', 1.0, 'imbalance').t_p_holm), '≤')))
assert all(min(TR, key=lambda a: m2(a, lv, 'imbalance')) == 'fog' for lv in (1.0, 1.06, 1.1, 1.13, 1.2)), \
    [min(TR, key=lambda a: m2(a, lv, 'imbalance')) for lv in (1.0, 1.06, 1.1, 1.13, 1.2)]
d.p('All three designs performed much like the RQ1 version of TORRS, whose agents share almost no information (%s s at '
    'base demand and %s s at peak-season demand). The training settings differ slightly, so this is not a controlled comparison, but it gives no sign '
    'that sharing information over a wider area shortened travel times on this network.'
    % (num(m1('ma2c', 'travel_s')), num(mp('ma2c', 'travel_s'))))
d.p('**Answer to RQ2.** No design was shown to perform better at base or peak-season demand, and none was clearly more '
    'stable in training. The clear difference is in scalability: the fog and hybrid designs gave similar results to the '
    'cloud design with about a fifth of the inputs and two-thirds of the parameters. These conclusions apply to the '
    'three trained policies. Repeating the training with other seeds would be needed to generalise them to the '
    'architectures.')

# ============================================================================================ RQ3
d.h2('C. RQ3: Minimum Driver Compliance')
ARM3 = ('torrs', 'sumo_corridor', 'sumo_all')
LV3 = [round(0.1 * k, 1) for k in range(1, 11)]


def t3(arm, level, metric='travel_s', seeds='30 seeds', ref=None):
    return T3[(T3.arm == arm) & (T3.compliance == level) & (T3.metric == metric) & (T3.seeds == seeds)
              & (T3.ref == (ref or arm + ' at 0%'))].iloc[0]


def levels3(arm, col, metric='travel_s', seeds='30 seeds'):
    """Levels (%) with a significant improvement against the same arm at 0%."""
    up = metric in ('completion_pct', 'speed_kmh')
    r = [t3(arm, c, metric, seeds) for c in LV3]
    return [round(100 * x.compliance) for x in r if x[col] < 0.05 and (x['diff'] > 0) == up]


def minimum(ok):
    """The rule of Methodology, Section H: lowest level from which every level is significant."""
    low = None
    for c in range(100, 0, -10):
        if c not in ok:
            break
        low = c
    return low


W, T = 'wilcoxon_p_holm', 't_p_holm'
Z0 = t3('torrs', 0.0, ref='sumo_corridor at 0%')
ids = {k: pd.read_csv(out_dir('sumo_corridor', 0.0, k) + 'trip.csv', usecols=['id']).id for k in SEEDS3}
N30 = round(np.mean([sum(complies(k, v, 0.3) for v in x if v.startswith('flow')) for k, x in ids.items()]), -1)
N20 = round(np.mean([sum(complies(k, v, 0.2) for v in x) for k, x in ids.items()]), -1)
assert levels3('torrs', T) == [80] and levels3('torrs', W) == [70, 80, 100]
assert all(minimum(levels3(a, k)) == m for k in (T, W) for a, m in (('sumo_corridor', 30), ('sumo_all', 20)))
tr = {round(100 * c): t3('torrs', c) for c in LV3}
late = [-tr[k]['diff'] for k in (60, 70, 80, 90, 100)]
d.p('*TORRS advice.* Fig. 5 and Table 5 show how the mean travel time changes with the share of guided drivers who '
    'follow the advice, compared with the same controller at 0%% compliance. Under TORRS, travel times tended to fall '
    'as compliance rose, but not steadily. At 10%% and 20%% there was no clear change (%s s and %s s). From 60%% '
    'upwards the reduction lay between %s s and %s s. After correction, the t-test finds it significant only at 80%% '
    '(p = %s), and the Wilcoxon test at 70%%, 80%% and 100%%. Neither finds it significant at 90%%. The step from 0%% to '
    '100%% repeats the base-demand comparison of routing off and routing on in Section A. With 30 seeds the reduction is again %s s. '
    'It is significant as a single test (t-test p = %s, Wilcoxon %s), but not in the t-test after correction over the '
    'ten levels.'
    % (num(tr[10]['diff'], 1, True), num(tr[20]['diff'], 1, True), num(min(late)), num(max(late)), pv(tr[80][T]),
       num(-tr[100]['diff']), pv(tr[100].t_p), peq(tr[100].wilcoxon_p)))
g3 = lambda a, c, drop=(): P3[(P3.arm == a) & (P3.compliance == c) & ~P3.seed.isin(drop)].set_index('seed').travel_s
JAM = (130000, 250000)
cut = [paired(g3('torrs', c, JAM), g3('torrs', 0.0, JAM)) for c in LV3]
ct, cw = holm([r['t_p'] for r in cut]), holm([r['wilcoxon_p'] for r in cut])
okt, okw = ([round(100 * c) for c, p in zip(LV3, q) if p < 0.05] for q in (ct, cw))
print('TORRS without the two jammed seeds, significant levels: t', okt, 'W', okw)
assert minimum(okt) == minimum(okw) == 100
assert tr[100].t_p < 0.05 and tr[100].wilcoxon_p < 0.05 and tr[90].t_p > 0.05 and tr[90].wilcoxon_p > 0.05
d.p('The minimum is the lowest level from which every level upwards is significant (Methodology, Section H). By the '
    't-test, which was chosen for this rule, no level meets it, so no minimum was found for TORRS. By the Wilcoxon test, '
    'only full compliance does, because 90%% is not significant. The second reading starts at 100%% and goes down '
    'without correction until a level is not significant. It also gives full compliance, because 90%% is not '
    'significant there either (p = %s and %s).' % (pv(tr[90].t_p), pv(tr[90].wilcoxon_p)))
d.figure(FIG + '/fig_rq3.png', '**Fig. 5.** RQ3: change in mean travel time compared with 0% compliance, mean over 30 '
         'seeds with 95% confidence intervals. Filled dots are significant in the corrected t-test, which also gives '
         'the minimum shown.',
         'Three line charts of the change in travel time against driver compliance, for TORRS and two rerouting arms')
sl = np.array([np.polyfit(np.arange(11), r, 1)[0]
               for r in P3[P3.arm == 'torrs'].pivot(index='seed', columns='compliance', values='travel_s').values])
half = ci95(sl)
assert ttest(sl) < 0.001
d.p('The results vary from level to level because a few runs with severe congestion weigh heavily on each mean. A check '
    'made after the results were known therefore looked at all levels together. When a straight line is fitted to the '
    'eleven levels of each seed, travel time under TORRS fell by %s s for every 10 percentage points of compliance (95%% '
    'confidence interval %s s to %s s), and the line went down on %d of 30 seeds. Higher compliance thus appears to help TORRS, but each step is too small for '
    'this experiment to place a minimum.'
    % (num(-sl.mean()), num(-sl.mean() - half), num(-sl.mean() + half), (sl < 0).sum()))
rows = [['Drivers who comply', 'TORRS advice (s)', 'p-values', 'Rerouting, corridor drivers (s)', 'p-values',
         'Rerouting, all drivers (s)', 'p-values']]
for c in LV3:
    rows.append(['%d%%' % round(100 * c)] + [v for a in ARM3 for r in (t3(a, c),)
                                           for v in (num(r['diff'], 1, True), '%s / %s' % (pv(r[T]), pv(r[W])))])
d.table('**Table 5.** RQ3: change in mean travel time compared with 0% compliance in the same arm, 30 seeds.',
        [13, 11, 18, 15, 16, 12, 15], rows, align='lrrrrrr',
        note='p-values: t-test / Wilcoxon test, Holm-corrected over the ten levels of each arm.')
c3, a2, a1 = t3('sumo_corridor', 0.3), t3('sumo_all', 0.2), t3('sumo_all', 1.0)
d.p('*Rule-based rerouting.* SUMO rerouting of the same corridor drivers gave a clear minimum of 30%%. From this level '
    'upwards, travel time was significantly lower at every level in both tests. At 30%%, about %d vehicles comply, '
    'or %s%% of all traffic. The reduction at this level (%s s) was about the same as at 100%% (%s s), so higher '
    'compliance brought no further gain that could be measured. When all drivers could be rerouted, the minimum was '
    '20%%, or about %d vehicles. Here the gain continued to grow, from %s s at 20%% to %s s (%s%%) at full compliance.'
    % (N30, num(100 * N30 / 3984, 0), num(-c3['diff']), num(-t3('sumo_corridor', 1.0)['diff']), N20, num(-a2['diff']),
       num(-a1['diff']), num(-a1.diff_pct)))
for m in ('wait_s', 'completion_pct', 'congested_min'):
    assert not levels3('torrs', T, m) and not levels3('torrs', W, m), m
for k in (T, W):
    for m in ('delay_veh_h', 'speed_kmh'):
        assert minimum(levels3('sumo_corridor', k, m)) == 30 and minimum(levels3('sumo_all', k, m)) == 20
    assert minimum(levels3('sumo_all', k, 'congested_min')) == 80 and not levels3('sumo_corridor', k, 'congested_min')
d.p('*Other measures.* Total delay and network speed give the same minimums for the two rerouting arms, 30%% and 20%%. '
    'Waiting time and completed trips also give 20%% for all drivers. For corridor drivers they improved significantly '
    'at 30%%, but not at every higher level, so the t-test gives no minimum for them. Congestion duration is less '
    'sensitive. It fell significantly only when all drivers could be rerouted, with a minimum of 80%%. Under TORRS, the reductions in waiting time and congestion duration and the rise in completed '
    'trips were not significant at any level. With only the ten seeds of RQ1, the minimums for travel time would have '
    'been %d%% for corridor drivers and %d%% for all drivers, and no level would have been significant for TORRS, which '
    'shows why more seeds were needed.'
    % (minimum(levels3('sumo_corridor', T, seeds='first 10 seeds')), minimum(levels3('sumo_all', T, seeds='first 10 seeds'))))
for m in ('wait_s', 'completion_pct'):
    assert minimum(levels3('sumo_corridor', T, m)) is None and 30 in levels3('sumo_corridor', T, m)
    assert 30 in levels3('sumo_corridor', W, m) and minimum(levels3('sumo_all', T, m)) == minimum(levels3('sumo_all', W, m)) == 20
assert not levels3('torrs', T, seeds='first 10 seeds') and not levels3('torrs', W, seeds='first 10 seeds')
for a in ('sumo_corridor', 'sumo_all'):
    assert minimum(levels3(a, T, seeds='first 10 seeds')) == minimum(levels3(a, W, seeds='first 10 seeds'))
co = t3('torrs', 1.0, ref='torrs_coin at 100%')
ss = t3('torrs', 1.0, ref='static_shortest at 100%')
assert co.t_p > 0.5 and co.wilcoxon_p > 0.5 and ss.t_p > 0.05 > ss.wilcoxon_p
cz = t3('torrs_coin', 1.0, ref='torrs at 0%')
assert cz.t_p < 0.05 and cz.wilcoxon_p < 0.05
d.p('*Learned advice compared with a coin flip.* The p-values in this and the next paragraph are not corrected, because '
    'each comparison answers a question of its own (Methodology, Section I). At full compliance, the mean travel time was %s s with the route agents and %s s when a coin flip replaced them, a '
    'difference of %s s (95%% confidence interval %s s; p = %s and %s). There is no evidence that the agents learned '
    'when one route is better, which fits their nearly even choices in Section A. The coin flip itself was %s s faster '
    'than 0%% compliance (p = %s and %s, a comparison added after the results were known). The gain of TORRS therefore '
    'seems to come from moving part of the traffic off route A, which is the slower route in corridors 2 and 3. Against the faster-route baseline, TORRS was faster on %d of 30 seeds, '
    'but only by %s s on average, and the two tests disagree (p = %s and %s).'
    % (num(co['mean']), num(co.ref_mean), num(co['diff']), ci(co), pv(co.t_p), pv(co.wilcoxon_p), num(-cz['diff']),
       pv(cz.t_p), pv(cz.wilcoxon_p), ss.seeds_lower,
       num(-ss['diff']), pv(ss.t_p), pv(ss.wilcoxon_p)))
sc, sa = t3('torrs', 1.0, ref='sumo_corridor at 100%'), t3('torrs', 1.0, ref='sumo_all at 100%')
gain = paired(g3('torrs', 1.0) - g3('torrs', 0.0), g3('sumo_corridor', 1.0) - g3('sumo_corridor', 0.0))
assert sc.t_p < 0.05 and sc.wilcoxon_p < 0.05 and sa.t_p < 0.001 and sa.wilcoxon_p < 0.001
assert gain['t_p'] > 0.05 and gain['wilcoxon_p'] > 0.05
six = [co, ss, sc, sa, Z0, t3('static_shortest', 1.0, ref='sumo_corridor at 0%')]     # fixed before the runs
f6t, f6w = holm([r.t_p for r in six])[2], holm([r.wilcoxon_p for r in six])[2]
assert f6t > 0.05 > f6w and 6 * sa.t_p < 0.001 and 6 * sa.wilcoxon_p < 0.001
d.p('*TORRS compared with rerouting.* Limiting SUMO rerouting to the corridor drivers removes one advantage it had in RQ1, '
    'its wider reach. Two others remain: it updates the routes every minute, and it can guide every corridor driver, '
    'while TORRS reaches only about two-thirds of them. At full compliance it was still faster than TORRS, by %s s (95%% '
    'confidence interval %s s; p = %s and %s). If the six comparisons between arms that were fixed before the runs '
    'were corrected together, only the Wilcoxon test would stay significant (p = %s and %s). Rerouting of all drivers was faster by %s s. Here both '
    'p-values stay below 0.001 even with the correction used in RQ1, where the two tests did not agree at base demand. Part of the difference may come from the learned signals, because TORRS was '
    'already %s s slower at 0%% compliance, although this is not significant (p = %s and %s). The reduction that each '
    'method achieved against its own 0%% level, %s s for TORRS and %s s for corridor rerouting, does not differ '
    'significantly (p = %s and %s).'
    % (num(sc['diff']), ci(sc), pv(sc.t_p), pv(sc.wilcoxon_p), pv(f6t), pv(f6w), num(sa['diff']), num(Z0['diff']), pv(Z0.t_p),
       pv(Z0.wilcoxon_p), num(-tr[100]['diff']), num(-t3('sumo_corridor', 1.0)['diff']), pv(gain['t_p']),
       pv(gain['wilcoxon_p'])))
jam = P3[P3.blocked > 5]
assert set(jam.seed) == set(JAM) and set(jam.arm) == {'torrs', 'torrs_coin', 'sumo_corridor', 'sumo_all'}
for a in ARM3:
    for k in (T, W):
        assert levels3(a, k) == levels3(a, k, 'travel_entry_s'), (a, k)
d.p('*Jams on corridor 3.* In %d of the 1,050 runs, a jam on corridor 3 kept between %d and %d vehicles from entering the '
    'network. All of them belong to two of the 30 seeds. Jams occurred both with the learned signals and with '
    'fixed-time signals, so TORRS is not their only cause. Vehicles that never enter are missing from the averages. '
    'Travel time was therefore also measured from each vehicle’s planned departure, so that the queue outside the '
    'network counts. This changed the mean of these runs by %s s to %s s, and it changed none of the significant '
    'levels. Without the two seeds, both tests would give TORRS a minimum of 100%%.'
    % (len(jam), jam.blocked.min(), jam.blocked.max(), num((jam.travel_entry_s - jam.travel_s).min(), 1, True),
       num((jam.travel_entry_s - jam.travel_s).max(), 1, True)))
assert 80 in levels3('torrs', T) and 80 in levels3('torrs', W)
d.p('**Answer to RQ3.** No minimum compliance was found for TORRS. Travel times tended to fall as more drivers complied. '
    'At 80%% the reduction was significant in both tests, but at 90%% it was not. The reductions from 60%% to 100%% were '
    'similar in size, so this does not show that TORRS needs every driver to comply. Measured by mean travel time, the '
    'minimum with rule-based rerouting was 30%% of the corridor drivers, or about %s%% of all traffic, and 20%% when '
    'every driver could be guided. For congestion duration the minimum was 80%% when every driver could be guided, and '
    'none was found for corridor drivers. In this simulation, a small share of drivers was therefore enough to shorten '
    'travel times significantly with rule-based rerouting, but this was not shown for TORRS. These figures apply to the light, synthetic '
    'demand of this study and to drivers who comply at random.' % num(100 * N30 / 3984, 0))

d.save(OUT, 'Results')
print(OUT, 'body words', d.words)
