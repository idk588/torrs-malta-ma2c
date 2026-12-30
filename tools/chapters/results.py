# -*- coding: utf-8 -*-
"""Builds RESULTS.docx from results/rq1, rq2 (and later rq3). Run from the project root:

    python tools/chapters/results.py results/figures RESULTS.docx

This overwrites the file, so do not run it on a chapter that has been edited by hand in Word.
"""
import sys
import numpy as np
import pandas as pd
from chapterlib import Doc

sys.path.insert(0, '.')
from thesis_stats import holm, paired

FIG, OUT = sys.argv[1], sys.argv[2]
T1, S1, P1 = (pd.read_csv('results/rq1/%s.csv' % f) for f in ('tests', 'summary', 'per_run'))
T2, S2, P2 = (pd.read_csv('results/rq2/%s.csv' % f) for f in ('tests', 'summary', 'per_run'))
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


def m2(arm, level, metric='travel_s'):
    return S2[(S2.arm == arm) & (S2.level == level)].iloc[0][metric + '_mean']


def t2(arm, ref, level, metric='travel_s'):
    return T2[(T2.arm == arm) & (T2.ref == ref) & (T2.level == level) & (T2.metric == metric)].iloc[0]


def ci(r, d=1):
    return '%s to %s' % (num(r.ci_low, d), num(r.ci_high, d))


NAMES = {'ma2c': 'TORRS (MA2C)', 'routing_off': 'TORRS, routing off', 'fixed_static': 'Fixed-time',
         'static_shortest': 'Fixed-time, faster route', 'actuated_static': 'Actuated',
         'fixed_rerouting': 'Fixed-time + rerouting', 'actuated_rerouting': 'Actuated + rerouting', 'greedy': 'Greedy'}
d = Doc()
d.h1('Results')
d.p('This chapter reports the results for each research question in turn. All means are taken over the seeds, and all '
    'vehicles are counted, including those still driving when the hour ends. A negative difference in travel time '
    'means that the first controller named is faster. Unless stated otherwise, p-values are corrected with Holm’s '
    'method, and “significant” means a corrected p-value below 0.05 (Methodology, Section I). Each section ends with a '
    'short answer to its question.')

# ============================================================================================ RQ1
d.h2('A. RQ1: Learned Route Redistribution Compared with Rule-Based Routing')
d.p('*Travel time.* Table 1 gives the main measures at base demand, and Fig. 1 shows the travel times of the '
    'individual runs. TORRS had a mean travel time of %s s. That is %s s (%s%%) less than fixed-time control without '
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
    'under fixed-time control (%s s), so the cause lies in the learned signals and not in the routing. Without this '
    'seed, both tests would find TORRS significantly slower than both rerouting baselines, and significantly faster '
    'than both versions of fixed-time control. The seed was kept, because such a breakdown is part of how TORRS '
    'performs.' % (num(W4['ma2c']), num(w9.min()), num(w9.max()), num(W4['routing_off']), num(W4['fixed_static'])))
d.figure(FIG + '/fig_rq1.png', '**Fig. 1.** RQ1: mean travel time by controller. Grey dots are single runs, large dots '
         'the mean over 10 seeds, and lines the 95%% confidence interval. Greedy (%s s) is left out.'
         % num(m1('greedy', 'travel_s'), 0),
         'Dot plot of mean travel time for seven controllers with confidence intervals')
rows = [['TORRS compared with', 'Difference (s)', '95% CI', 'Seeds with TORRS faster', 't-test p', 'Wilcoxon p']]
for a in ('fixed_static', 'static_shortest', 'actuated_static', 'fixed_rerouting', 'actuated_rerouting', 'greedy',
          'routing_off'):
    r = t1(a)
    rows.append([NAMES[a] + (' †' if a == 'routing_off' else ''), num(r['diff'], 1, True), ci(r),
                 '%d of 10' % r.seeds_lower, pv(r.t_p_holm), pv(r.wilcoxon_p_holm)])
d.table('**Table 2.** RQ1: paired differences in mean travel time (TORRS minus the other controller).',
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
    'not significantly. The strength of SUMO rerouting therefore appears to lie mainly in reacting to current traffic and '
    'in moving all vehicles, and not in avoiding a poor default route.'
    % (num(m1('static_shortest', 'travel_s')), num(-sf['diff']), num(-sf['ci_high']), num(-sf['ci_low']),
       num(sr['diff']), st.seeds_lower, num(-st['diff'])))
d.p('The greedy controller was by far the slowest, at %s s, and completed only %s%% of the trips. As explained in the '
    'Methodology, its rule does not suit Malta’s junctions, so this result says little about TORRS.'
    % (num(m1('greedy', 'travel_s')), num(m1('greedy', 'completion_pct'))))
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
d.figure(FIG + '/fig_routes.png', '**Fig. 2.** RQ1: share of each corridor’s traffic on route B, mean over 10 seeds.',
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
d.p('**Answer to RQ1.** Learned route redistribution had a benefit of its own: it cut travel time by %s%% compared '
    'with the same signals without it, and it spread corridor traffic more evenly than any baseline. TORRS as a whole, '
    'however, was not shown to be faster than fixed-time or actuated control. Rule-based shortest-path rerouting of all '
    'vehicles was faster than TORRS on at least nine of the ten seeds, although the two tests do not agree that the '
    'difference is significant. The Literature Review suggested that a network-aware router has room to '
    'outperform shortest-path rerouting. These results do not show that TORRS achieves this.' % num(-ab.diff_pct))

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
d.p('*Performance at base and peak-season demand.* Table 3 and Fig. 4 compare the trained designs on traffic they had '
    'not seen. At base demand the mean travel times lie between %s s and %s s, and at peak-season demand between %s s '
    'and %s s. None of the differences in travel time, waiting time, completed trips, total delay, network speed or '
    'congestion duration is significant at either level, even before correction. Peak-season demand itself had a '
    'small effect: compared with base demand, travel times rose by %s s to %s s.'
    % (num(min(m2(a, 1.0) for a in TR)), num(max(m2(a, 1.0) for a in TR)), num(min(m2(a, 1.1) for a in TR)),
       num(max(m2(a, 1.1) for a in TR)), num(min(m2(a, 1.1) - m2(a, 1.0) for a in TR)),
       num(max(m2(a, 1.1) - m2(a, 1.0) for a in TR))))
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
d.table('**Table 3.** RQ2: means over 10 seeds at three of the six demand levels.', [19, 10, 11, 11, 13, 12, 13, 12],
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
    'base demand). The training settings differ slightly, so this is not a controlled comparison, but it gives no sign '
    'that sharing information over a wider area shortened travel times on this network.' % num(m1('ma2c', 'travel_s')))
d.p('**Answer to RQ2.** No design was shown to perform better at base or peak-season demand, and none was clearly more '
    'stable in training. The clear difference is in scalability: the fog and hybrid designs gave similar results to the '
    'cloud design with about a fifth of the inputs and two-thirds of the parameters. These conclusions apply to the '
    'three trained policies. Repeating the training with other seeds would be needed to generalise them to the '
    'architectures.')

# ============================================================================================ RQ3
d.h2('C. RQ3: Minimum Driver Compliance')
d.p('[[(To be added when the 1,050 compliance runs have finished: change in travel time by compliance level for the '
    'three arms, the minimum compliance under the rule in Methodology Section H, and the two controls.)]]')

d.save(OUT, 'Results')
print(OUT, 'body words', d.words)
