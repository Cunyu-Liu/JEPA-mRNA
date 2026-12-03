#!/usr/bin/env python3
"""Plot absolute and paired F1 on the same 346 development families."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def point(axis, x, bounds, y, color, marker):
    axis.errorbar(x, y, xerr=[[x-bounds[0]], [bounds[1]-x]], fmt=marker,
                  color=color, capsize=3, elinewidth=1.55, markersize=5.5, zorder=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records', type=Path)
    parser.add_argument('output_stem', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    heads = read(args.records / f'supervised_seed{args.seed}' / 'development_gate.json')
    classic = read(args.records / 'development_contrafold' / 'summary.json')
    fixed = read(args.records / f'conditional_seed{args.seed}' / 'development_gate.json')
    names = sorted(classic['group_f1'])
    colors = ['#586C76', '#17667D', '#124D46', '#A54A22']
    methods = [('CONTRAfold MEA', classic['group_f1']),
               ('No energy', heads['arms']['no_energy']['family_f1']),
               ('Aligned energy', heads['arms']['aligned']['family_f1']),
               ('Shuffled energy', heads['arms']['shuffled']['family_f1'])]
    rng = np.random.default_rng(20261206)
    samples = rng.integers(len(names), size=(10000, len(names)))
    plt.rcParams.update({'font.family': 'DejaVu Sans','font.size': 9,'pdf.fonttype': 42,
                         'axes.spines.top': False,'axes.spines.right': False,'axes.spines.left': False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.3), gridspec_kw={'width_ratios': [1, 1.05]})
    fig.subplots_adjust(left=.165, right=.97, bottom=.23, top=.82, wspace=.88)
    left.set_title('A   Absolute performance', loc='left', fontsize=11, weight='bold', pad=14)
    for i, (_, group) in enumerate(methods):
        if set(group) != set(names):
            raise ValueError('absolute estimates have different family coverage')
        values = np.asarray([group[k] for k in names]); bounds = np.quantile(values[samples].mean(1), [.025,.975])
        point(left, values.mean(), bounds, 3-i, colors[i], ['D','o','o','s'][i])
    left.set(yticks=[3,2,1,0], yticklabels=[m[0] for m in methods], xlabel='Family-mean pair F1', xlim=(0,1), ylim=(-.55,3.55))
    right.set_title('B   Effect of aligned energy', loc='left', fontsize=11, weight='bold', pad=14)
    contrasts = [result['paired'][control] for result in (heads, fixed) for control in ('no_energy', 'shuffled')]
    right.set_title('B   Effect of aligned energy', loc='left', fontsize=11, weight='bold', pad=14)
    right.axvline(0, color='#344B52', lw=.9)
    right.axvline(.02, color='#697777', lw=1.25, ls=':')
    for i, comparison in enumerate(contrasts):
        point(right, comparison['delta_macro'], comparison['ci95'], 3-i, colors[[1,3,1,3][i]], ['o','s','o','s'][i])
    extent = [x for c in contrasts for x in c['ci95']] + [0,.02]
    pad = max(.004,(max(extent)-min(extent))*.10)
    right.set(yticks=[3,2,1,0], yticklabels=['Joint / no energy','Joint / shuffled','Fixed / no energy','Fixed / shuffled'],
              xlabel='Difference in family-mean pair F1', xlim=(min(extent)-pad,max(extent)+pad), ylim=(-.55,3.55))
    for axis in (left,right):
        axis.set_axisbelow(True); axis.grid(axis='x', color='#E0E7E9', lw=.6); axis.tick_params(axis='y',length=0)
    fig.text(.50,.035, f'{len(names)} families. Bars show 95% family-bootstrap intervals. Dotted line marks the registered +0.02 gain.',
             ha='center', va='bottom', fontsize=8.1, color='#455862')
    fig.savefig(args.output_stem.with_suffix('.pdf'))
    fig.savefig(args.output_stem.with_suffix('.png'), dpi=250)
    plt.close(fig)


if __name__ == '__main__':
    main()
