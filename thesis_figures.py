# -*- coding: utf-8 -*-
"""Figures for the methodology and results chapters, drawn from the committed CSVs and the network.

    python thesis_figures.py map rq1 routes training levels rq3      (or no argument for all)

Writes results/figures/fig_<name>.png. Run thesis_stats.py first; rq3 needs the finished sweep.
"""
import csv
import os
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

OUT = 'results/figures/'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'      # colour-blind safe as a set of three
INK, MUTED, GRID = '#191919', '#666666', '#e3e3e3'
ARMS = [('cloud', 'Cloud', BLUE), ('fog', 'Fog', ORANGE), ('hybrid', 'Hybrid', AQUA)]
CORRIDORS = ['1. Birżebbuġa', '2. Marsaskala', '3. Birkirkara', '4. Victoria']
RQ1_NAMES = [('ma2c', 'TORRS (MA2C)'), ('routing_off', 'TORRS, routing off'), ('fixed_static', 'Fixed-time'),
             ('static_shortest', 'Fixed-time, faster route'), ('actuated_static', 'Actuated'),
             ('fixed_rerouting', 'Fixed-time + rerouting'), ('actuated_rerouting', 'Actuated + rerouting')]

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Calibri', 'Arial', 'DejaVu Sans'],
                     'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.8, 'savefig.dpi': 300})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(OUT + 'fig_%s.png' % name, facecolor='white', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(OUT + 'fig_%s.png' % name)


def ci95(x):
    x = np.asarray(x, float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def fig_map():
    from Malta.build_file import get_nodes, get_routes
    from matplotlib.collections import LineCollection
    nodes, routes = set(get_nodes()[0]), get_routes()[0]
    in_corridor = {e: i for i, pair in enumerate(routes) for r in pair for e in r}
    major, minor, cor = [], [], [[] for _ in routes]
    for _, e in ET.iterparse('Malta/data/malta.net.xml'):
        if e.tag == 'edge':
            if e.get('function') != 'internal':
                lane = e.find('lane')
                pts = np.array([[float(v) for v in p.split(',')[:2]] for p in lane.get('shape').split()]) / 1000
                kind = (e.get('type') or '').replace('highway.', '').split('_')[0]
                if e.get('id') in in_corridor:
                    cor[in_corridor[e.get('id')]].append(pts)
                elif kind in ('motorway', 'trunk', 'primary', 'secondary', 'tertiary'):
                    major.append(pts)
                elif kind in ('residential', 'unclassified'):
                    minor.append(pts)
            e.clear()
        elif e.tag in ('connection', 'junction', 'tlLogic'):
            e.clear()
    with open('Malta/data/zones_nso.csv', encoding='utf-8-sig') as f:
        zones = [r for r in csv.DictReader(f)]
    sig = [(float(r['x']) / 1000, float(r['y']) / 1000, r['district']) for r in zones if r['agent_id'] in nodes]
    fig, ax = plt.subplots(figsize=(6.3, 5.6))
    ax.add_collection(LineCollection(minor, colors='#ececec', linewidths=0.35, zorder=1))
    ax.add_collection(LineCollection(major, colors='#b9b9b9', linewidths=0.6, zorder=2))
    ax.scatter([s[0] for s in sig], [s[1] for s in sig], s=9, c=BLUE, edgecolors='white', linewidths=0.35, zorder=4)
    halo = dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8)
    shift = {0: (1.5, -0.4), 1: (1.3, 0.5), 2: (-2.3, -1.9), 3: (-1.7, -1.2)}
    for i, segs in enumerate(cor):
        ax.add_collection(LineCollection(segs, colors=ORANGE, linewidths=2.4, zorder=5))
        c = np.mean(np.vstack(segs), axis=0)
        ax.annotate(str(i + 1), c, c + np.array(shift[i]), fontsize=11, fontweight='bold', ha='center', va='center',
                    zorder=7, bbox=dict(boxstyle='circle,pad=0.2', fc='white', ec=ORANGE, lw=1.2),
                    arrowprops=dict(arrowstyle='-', color=ORANGE, lw=1.0))
    # District names sit in open space beside each district, joined by nothing: names only.
    places = {'Gozo & Comino': (9.6, 30.2), 'Northern': (13.6, 15.9), 'Western': (15.4, 7.2),
              'Northern Harbour': (28.8, 14.7), 'Southern Harbour': (32.8, 10.6), 'South Eastern': (24.6, 0.4)}
    for name, (x, y) in places.items():
        ax.text(x, y, name, fontsize=9.5, style='italic', color=INK, ha='center', va='center', zorder=6, bbox=halo)
    ax.set_xlim(0, 36.5)
    ax.set_ylim(-0.5, 31.2)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.plot([1, 6], [1, 1], color=INK, lw=1.5)
    ax.text(3.5, 1.4, '5 km', ha='center', va='bottom', fontsize=9)
    handles = [plt.Line2D([], [], marker='o', ls='', color=BLUE, ms=4.5, label='Controlled signal (186)'),
               plt.Line2D([], [], color=ORANGE, lw=2.4, label='Corridor with two routes (4)'),
               plt.Line2D([], [], color='#b9b9b9', lw=1.2, label='Main and secondary roads')]
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 0.10), frameon=False, fontsize=9)
    save(fig, 'map')


def fig_rq1():
    d = pd.read_csv('results/rq1/per_run.csv')
    names = [(a, n) for a, n in RQ1_NAMES if a in set(d.arm)]
    fig, ax = plt.subplots(figsize=(6.3, 0.42 * len(names) + 0.9))
    for i, (arm, _) in enumerate(names):
        x = d[d.arm == arm].travel_s.values
        y = len(names) - 1 - i
        ax.scatter(x, np.full(len(x), y), s=14, c='#c4c4c4', edgecolors='white', linewidths=0.4, zorder=2)
        ax.errorbar(x.mean(), y, xerr=ci95(x), fmt='o', ms=7, color=BLUE if arm == 'ma2c' else INK,
                    elinewidth=1.6, capsize=0, zorder=3)
        ax.text(1.02, y, '%.0f s' % x.mean(), transform=ax.get_yaxis_transform(), va='center', color=INK)
    ax.set_yticks(range(len(names) - 1, -1, -1), [n for _, n in names], color=INK)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Mean travel time (s)')
    ax.grid(axis='x', color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    save(fig, 'rq1')


def fig_routes():
    d = pd.read_csv('results/rq1/per_run.csv')
    arms = [('ma2c', 'TORRS (MA2C)', BLUE, 'o'), ('fixed_rerouting', 'Fixed-time + rerouting', ORANGE, 's'),
            ('fixed_static', 'Fixed-time (route A only)', '#8a8a8a', 'D')]
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    ax.axvline(50, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(50, 3.62, 'even split', ha='center', va='bottom', fontsize=9, color=MUTED)
    for a, name, col, mk in arms:
        s = d[d.arm == a]
        ax.scatter([100 * s['share_b_%d' % c].mean() for c in (1, 2, 3, 4)], [3, 2, 1, 0], s=62, c=col, marker=mk,
                   edgecolors='white', linewidths=1, label=name, zorder=3)
    ax.set_yticks([3, 2, 1, 0], CORRIDORS, color=INK)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.5, 3.55)
    ax.set_xlabel('Corridor vehicles on route B (%)')
    ax.grid(axis='y', color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.42, -0.26), ncol=3, frameon=False, fontsize=9, handletextpad=0.3)
    save(fig, 'routes')


def fig_training():
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True)
    for ax, (arm, name, col) in zip(axes, ARMS):
        w = pd.read_csv('Malta/runs/%s_base/train_reward.csv' % arm)['average waiting time']
        ep = np.arange(1, len(w) + 1)
        ax.plot(ep, w, color='#c4c4c4', lw=0.8)
        ax.plot(ep, w.rolling(15, center=True, min_periods=8).median(), color=col, lw=2)
        ax.set_title(name, fontsize=10, color=INK, loc='left')
        ax.set_xticks([1, 25, 50, 75, 100])
        ax.grid(axis='y', color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Mean waiting time (s)')
    axes[0].set_ylim(0, None)
    axes[1].set_xlabel('Training episode')
    fig.tight_layout(w_pad=0.8)
    save(fig, 'training')


def fig_levels():
    d = pd.read_csv('results/rq2/per_run.csv')
    levels = sorted(d.level.unique())
    x = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    for k, (arm, name, col) in enumerate(ARMS):
        g = [d[(d.arm == arm) & (d.level == lv)].travel_s.values for lv in levels]
        ax.errorbar(x + (k - 1) * 0.16, [v.mean() for v in g], yerr=[ci95(v) for v in g], fmt='o', ms=7, color=col,
                    elinewidth=1.6, mec='white', mew=0.8, label=name)
    ax.set_xticks(x, ['1.00\nbase', '1.06', '1.10\npeak season', '1.13', '1.20', '2.00\nstress test'], color=INK)
    ax.set_xlabel('Demand level')
    ax.set_ylabel('Mean travel time (s)')
    ax.grid(axis='y', color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, ncol=3, fontsize=9, handletextpad=0.2)
    save(fig, 'levels')


def fig_rq3():
    t = pd.read_csv('results/rq3/tests.csv')
    t = t[(t.metric == 'travel_s') & (t.seeds == '30 seeds') & (t.ref == t.arm + ' at 0%')]
    arms = [('torrs', 'TORRS advice', BLUE), ('sumo_corridor', 'SUMO rerouting,\ncorridor drivers', ORANGE),
            ('sumo_all', 'SUMO rerouting,\nall drivers', AQUA)]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.9), sharey=True)
    for ax, (arm, name, col) in zip(axes, arms):
        s = t[t.arm == arm].sort_values('compliance')
        x, sig = 100 * s.compliance, s.t_p_holm < 0.05
        ax.axhline(0, color=MUTED, lw=1)
        ax.fill_between(x, s.ci_low, s.ci_high, color=col, alpha=0.18, lw=0)
        ax.plot(x, s['diff'], color=col, lw=1.8, zorder=2)
        ax.scatter(x[sig], s['diff'][sig], s=34, c=col, edgecolors='white', linewidths=0.8, zorder=3)
        ax.scatter(x[~sig], s['diff'][~sig], s=28, facecolors='white', edgecolors=col, linewidths=1.4, zorder=3)
        low = next((c for c in x if sig[x >= c].all()), None)     # the rule in Methodology, Section H
        ax.text(0.97, 0.03, 'no minimum found' if low is None else 'minimum: %d%%' % round(low),
                transform=ax.transAxes, ha='right', va='bottom', fontsize=9, color=INK)
        ax.set_title(name, fontsize=10, color=INK, loc='left')
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlim(0, 106)
        ax.grid(axis='y', color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Change in mean travel time (s)')
    axes[0].set_ylim(-50, 15)
    axes[1].set_xlabel('Drivers who comply (%)')
    fig.tight_layout(w_pad=0.8)
    save(fig, 'rq3')


if __name__ == '__main__':
    every = ['map', 'rq1', 'routes', 'training', 'levels', 'rq3']
    for n in sys.argv[1:] or every:
        globals()['fig_' + n]()
