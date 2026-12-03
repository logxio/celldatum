"""Rebuild Fig. 3 from bundled measured inputs."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from matplotlib.patches import Wedge, Rectangle

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editorial_style as V
from editorial_style import (MIDNIGHT, PORCELAIN, IRIS, PLUM, TERRA, CHAMP, CHAMP_INK, PEWTER, CHAR, PAPERW, FS, FS_TICK,
                      FS_T, tint)

CSV = V.S13 / 'tableA_operator_benchmark_5datasets.csv'
NULL = V.PAPER / 'data' / 's4b_null.json'
# packages/celldatum/evidence/ no longer carries the file; this is the byte-identical copy v4 read (sha pinned)
CERT = V.PAPER / 'operator_certificates' / 'operator_certificates.json'
assert V.sha(CERT) == 'e2d3ffb4b8c5ae47b68d349e7d481a1fb0dc10ea80f0e0f69e8b61af5cb6a9a4'
STEM = 'fig3'
OPS = ['nb_dcdot_v2', 'dcdot_copula', 'sinkhorn_integer', 'dcdot_rank', 'nb', 'dirichlet_multinomial',
       'multinomial', 'poisson']
NAME = {'nb_dcdot_v2': 'NB-DCDOT', 'dcdot_copula': 'DCDOT copula', 'sinkhorn_integer': 'Sinkhorn integer',
        'dcdot_rank': 'rank-matching','nb': 'NB', 'dirichlet_multinomial': 'Dirichlet-mult.',
        'multinomial': 'Multinomial', 'poisson': 'Poisson'}
COL = {'nb_dcdot_v2': MIDNIGHT, 'dcdot_copula': PORCELAIN, 'sinkhorn_integer': IRIS, 'dcdot_rank': tint(IRIS, .5),
       'nb': PLUM, 'dirichlet_multinomial': tint(PLUM, .55), 'multinomial': TERRA, 'poisson': CHAMP}
INK = {**COL, 'poisson': CHAMP_INK, 'dcdot_rank': '#8C80B5', 'dirichlet_multinomial': '#B87993', 'dcdot_copula': '#3F7896'}

df = pd.read_csv(CSV, usecols=['dataset', 'target', 'operator', 'row_l1', 'col_l1', 'null_independent_fpr',
                               'null_identity', 'energy_distance'])
agg = df.groupby('operator').agg(rows=('target', 'size'), ed=('energy_distance', 'mean'),
                                 fpr=('null_independent_fpr', 'max'), row_l1=('row_l1', 'max'),
                                 col_l1=('col_l1', 'max'), null_id=('null_identity', 'sum'))
pairs = df[['dataset', 'target']].drop_duplicates().shape[0]
cert = json.loads(CERT.read_text())
assert set(OPS) <= set(cert)
for op, c in cert.items():
    m, a = c['metrics'], agg.loc[op]
    assert m['rows'] == a.rows and m['row_l1_max'] == a.row_l1 and m['col_l1_max'] == a.col_l1, op
    assert m['null_identity_rows'] == a.null_id and abs(m['null_independent_fpr_max'] - a.fpr) < 1e-12, op
    assert abs(m['mean_energy_distance'] - a.ed) < 1e-9, op
assert pairs == 6037 and agg.loc['nb_dcdot_v2', 'null_id'] == 6037 and agg.loc['multinomial', 'rows'] == 18111
assert round(agg.loc['nb_dcdot_v2', 'ed'], 3) == .546 and agg.loc['nb_dcdot_v2', 'fpr'] == 0
assert agg.loc[OPS, 'ed'].idxmin() == 'nb_dcdot_v2'

DS = [('adamson_2016_upr_perturb_seq', 'Adamson'), ('norman_2019_raw', 'Norman'),
      ('replogle_2022_k562_essential', 'K562'), ('replogle_2022_rpe1', 'RPE1'), ('nadig_2025_jurkat', 'Jurkat')]
C_OPS = ['nb_dcdot_v2', 'sinkhorn_integer', 'nb', 'multinomial', 'poisson']
pt = df[df.operator.isin(C_OPS)].groupby(['dataset', 'operator', 'target']).energy_distance.mean().reset_index()
ds = pt.groupby(['dataset', 'operator']).energy_distance.agg(['mean', 'std', 'count'])
ds['ci'] = 1.96 * ds['std'] / np.sqrt(ds['count'])
assert all(ds.loc[k]['mean'].idxmin() == 'nb_dcdot_v2' for k, _ in DS)
assert sum(int(ds.loc[(k, 'nb_dcdot_v2'), 'count']) for k, _ in DS) == 6037
del df, pt

null = json.loads(NULL.read_text())
NSUM = {s['operator']: s for s in null['summary']}
draws = {}
for d in null['draws']:
    draws.setdefault(d['operator'], []).append(d['log_mean_bias_vs_template'])
assert len(draws['multinomial']) == len(draws['poisson']) == 32 and draws['dcdot_copula'] == [0.0]
assert round(NSUM['multinomial']['log_mean_bias_vs_template_mean'], 4) == .0446
assert round(NSUM['poisson']['log_mean_bias_vs_template_mean'], 4) == .0443

# ---------------------------------------------------------------- canvas (166 mm, printed 1:1)
H = 118.0
cv = V.Canvas(h=H)
T = cv.text

# a: iso-loss phase portrait
ax = cv.ax(13.0, 6.0, 54.0, 50.0)
XM, YM = 12.8, .37
gx, gy = np.meshgrid(np.linspace(0, XM, 300), np.linspace(-.02, YM, 300))
loss = np.hypot(gx / XM, gy / YM)
ax.axhspan(.05, YM, color=tint(TERRA, .1), lw=0, zorder=0)
ax.axhspan(-.02, .05, color=tint(PORCELAIN, .22), lw=0, zorder=0)
ax.contourf(gx, gy, loss, levels=[0, .1, .2, .3], colors=[tint(MIDNIGHT, f) for f in (.34, .22, .12)],
            alpha=.75, zorder=.6)
ax.contour(gx, gy, loss, levels=np.arange(.1, 1.45, .1), colors=['white'], linewidths=.7, zorder=1)
ax.axhline(.05, color=TERRA, lw=.5, ls=(0, (2.4, 1.6)), zorder=2)
ax.axhline(0, color=MIDNIGHT, lw=1.6, zorder=2, alpha=.85)
for op in OPS:
    x, y = agg.loc[op, 'ed'], agg.loc[op, 'fpr']
    if op == 'nb_dcdot_v2':
        ax.scatter([x], [y], s=64, facecolor='white', edgecolor=MIDNIGHT, lw=.9, zorder=5, clip_on=False)
        ax.scatter([x], [y], s=16, marker='D', color=MIDNIGHT, lw=0, zorder=6, clip_on=False)
    else:
        ax.scatter([x], [y], s=20, color=COL[op], edgecolor='white', lw=.5, zorder=4, clip_on=False)
# the three near-origin operators are named in the zoom inset below, not with leader lines here
LAB = {'dcdot_rank': (12.3, .034, 'right'), 'nb': (.9, .25, 'right'),
       'dirichlet_multinomial': (2.9, .205, 'left'), 'multinomial': (4.6, .318, 'left'), 'poisson': (4.6, .255, 'left')}
for op, (tx, ty, ha) in LAB.items():
    x, y = agg.loc[op, 'ed'], agg.loc[op, 'fpr']
    ax.annotate(NAME[op], (x, y), xytext=(tx, ty), ha=ha, va='center', color=INK[op], fontsize=FS_TICK,
                fontweight='bold' if op == 'nb_dcdot_v2' else 'normal',
                arrowprops=dict(arrowstyle='-', lw=.35, color=INK[op], shrinkA=1.0, shrinkB=3.5,
                                relpos=(0, .5) if ha == 'left' else (1, .5)))
ax.set(xlim=(0, XM), ylim=(-.02, YM))
ax.set_xticks([0, 4, 8, 12])
ax.set_yticks([0, .1, .2, .3], ['0', '0.1', '0.2', '0.3'])
V.clean(ax)
ax.set_xlabel('mean energy distance')
ax.set_ylabel('max null-DE FPR', labelpad=1.0)
ax.text(XM * .98, .35, 'stochastic drift', ha='right', va='center', color=TERRA, fontsize=FS_TICK, fontweight='bold')
ax.text(6.2, .025, 'conservation', ha='center', va='center', color=MIDNIGHT, fontsize=FS_TICK, fontweight='bold')
# zoom inset: [0, 1.8] x [-0.008, 0.045], placed in the open band above the conservation zone
ZX, ZY = (0, 1.8), (-.008, .045)
IX0, IX1, IY0, IY1 = 3.2, 12.4, .08, .19       # inset box in main-axis data units
d2x = lambda v: 13.0 + 54.0 * v / XM
d2y = lambda v: 6.0 + 50.0 * (YM - v) / (YM + .02)
ax_z = cv.ax(d2x(IX0), d2y(IY1), d2x(IX1) - d2x(IX0), d2y(IY0) - d2y(IY1))
ax_z.set_facecolor(tint(PORCELAIN, .22))
ax_z.axhline(0, color=MIDNIGHT, lw=1.2, zorder=2, alpha=.85)
for op in ('dcdot_copula', 'sinkhorn_integer', 'nb_dcdot_v2'):
    x, y = agg.loc[op, 'ed'], agg.loc[op, 'fpr']
    if op == 'nb_dcdot_v2':
        ax_z.scatter([x], [y], s=64, facecolor='none', edgecolor=MIDNIGHT, lw=.9, zorder=5)
        ax_z.scatter([x], [y], s=16, marker='D', color=MIDNIGHT, lw=0, zorder=6)
    else:
        ax_z.scatter([x], [y], s=20, color=COL[op], edgecolor='white', lw=.5, zorder=4)
# one label row each; leaders leave the label edge nearest the point
ZLAB = {'sinkhorn_integer': (1.72, .039, 'right', 'Sinkhorn integer', (.73, 0)),
        'nb_dcdot_v2': (.04, .026, 'left', f"NB-DCDOT {agg.loc['nb_dcdot_v2', 'ed']:.3f}", (.55, 0)),
        'dcdot_copula': (.62, .0125, 'left', f"DCDOT copula {agg.loc['dcdot_copula', 'ed']:.3f}", (0, .5))}
for op, (tx, ty, ha, s_, rp) in ZLAB.items():
    ax_z.annotate(s_, (agg.loc[op, 'ed'], agg.loc[op, 'fpr']), xytext=(tx, ty), ha=ha, va='center', color=INK[op],
                  fontsize=FS_TICK, fontweight='bold' if op == 'nb_dcdot_v2' else 'normal',
                  arrowprops=dict(arrowstyle='-', lw=.35, color=INK[op], shrinkA=.6, shrinkB=3.0, relpos=rp))
ax_z.set(xlim=ZX, ylim=ZY)
ax_z.set_xticks([0, 1], ['0', '1'])
ax_z.yaxis.tick_right()
ax_z.set_yticks([0, .02], ['0', '0.02'])
ax_z.tick_params(length=1.5, pad=1.0, labelsize=FS_TICK, colors=PEWTER, labelcolor=CHAR)
for sp in ax_z.spines.values():
    sp.set(color=PEWTER, lw=.45)
# zoom frame on the main plot and two connectors that stay clear of every label
ax.add_patch(Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, edgecolor=PEWTER, lw=.45, zorder=7,
                       clip_on=False))
for (x0_, y0_), (x1_, y1_) in (((ZX[0], ZY[1]), (IX0, IY1)), ((ZX[1], ZY[1]), (IX0, IY0))):
    ax.plot([x0_, x1_], [y0_, y1_], color=PEWTER, lw=.45, zorder=7, clip_on=False)

# b: scorecard, geometry only (log L1 bars and null identity rings)
LMAX = np.log10(1 + agg.loc[OPS, ['row_l1', 'col_l1']].values.max()) * 1.04
NX, B1, B2, BW, RX_ = 80.0, 106.0, 130.0, 21.0, 158.0
TY, RH = 13.0, 5.6
T(B1, TY - 3.2, 'row L1, UMI', ha='left', va='bottom', color=PEWTER, fontsize=FS)
T(B2, TY - 3.2, 'col L1, UMI', ha='left', va='bottom', color=PEWTER, fontsize=FS)
T(RX_ + 5.0, TY - 3.2, 'null identity', ha='right', va='bottom', color=PEWTER, fontsize=FS)
cv.c.plot([NX, 164.0], [TY - 1.6, TY - 1.6], color=PEWTER, lw=.45)
for i, o in enumerate(OPS):
    yc = TY + (i + .5) * RH
    if i % 2 == 0:
        cv.c.add_patch(Rectangle((NX, yc - RH / 2), 164.0 - NX, RH, facecolor=PAPERW, edgecolor='none', zorder=0))
    T(NX + 1.2, yc, NAME[o], ha='left', va='center', color=INK[o], fontsize=FS,
      fontweight='bold' if o == 'nb_dcdot_v2' else 'normal')
    for bx, key in ((B1, 'row_l1'), (B2, 'col_l1')):
        v = float(agg.loc[o, key])
        if v == 0:
            cv.c.plot([bx, bx], [yc - 1.3, yc + 1.3], color=MIDNIGHT, lw=1.4, solid_capstyle='butt')
        else:
            cv.c.add_patch(Rectangle((bx, yc - 1.25), BW * np.log10(1 + v) / LMAX, 2.5, facecolor=COL[o],
                                     edgecolor='none'))
    k, n = int(agg.loc[o, 'null_id']), int(agg.loc[o, 'rows'])
    assert k in (0, n)                           # every operator is all-or-none on the null identity
    if k:
        cv.c.add_patch(Wedge((RX_, yc), 2.0, 0, 360, width=.65, fc=COL[o], ec='none'))
    else:
        cv.c.scatter([RX_], [yc], s=22, marker='x', color=V.SLATE, lw=1.1, zorder=22)
# log ruler under both L1 columns: bar length = log10(1 + max L1 in UMI)
YR = TY + len(OPS) * RH + .9
for bx in (B1, B2):
    cv.c.plot([bx, bx + BW], [YR, YR], color=PEWTER, lw=V.LW_AX, solid_capstyle='butt')
    for e in (1, 3, 5):
        xt = bx + BW * np.log10(1 + 10 ** e) / LMAX
        cv.c.plot([xt, xt], [YR, YR + 1.0], color=PEWTER, lw=V.LW_AX)
        T(xt, YR + 1.3, {1: '10', 3: '1k', 5: '100k'}[e], ha='center', va='top', color=PEWTER, fontsize=FS)
KB = YR + 7.0
cv.c.plot([B1, B1], [KB - 1.2, KB + 1.2], color=MIDNIGHT, lw=1.4, solid_capstyle='butt')
T(B1 + 1.4, KB, 'exact zero', ha='left', va='center', color=MIDNIGHT, fontsize=FS)
# null identity key: a closed ring = every row identical under the null; a slate cross = fails
for xk, lab, closed in ((141.0, 'exact', True), (153.6, 'fails', False)):
    if closed:
        cv.c.add_patch(Wedge((xk, KB), 1.5, 0, 360, width=.5, fc=MIDNIGHT, ec='none'))
    else:
        cv.c.scatter([xk], [KB], s=16, marker='x', color=V.SLATE, lw=1.0, zorder=22)
    T(xk + 2.2, KB, lab, ha='left', va='center', color=MIDNIGHT if closed else V.SLATE, fontsize=FS,
      fontweight='bold' if closed else 'normal')

# c: per-dataset energy distance
CY, CH = 76.0, 32.0
ax_c = cv.ax(19.0, CY, 80.0, CH)
for i, (key, name) in enumerate(DS):
    ms = [ds.loc[(key, op), 'mean'] for op in C_OPS]
    ax_c.plot([min(ms), max(ms)], [i, i], color=tint(PEWTER, .22), lw=3.0, zorder=1, solid_capstyle='round')
    for op in C_OPS:
        m, ci = ds.loc[(key, op), 'mean'], ds.loc[(key, op), 'ci']
        ax_c.plot([m - ci, m + ci], [i, i], color=COL[op], lw=.9, zorder=3)
        if op == 'nb_dcdot_v2':
            ax_c.scatter([m], [i], s=30, marker='D', color=MIDNIGHT, edgecolor='white', lw=.5, zorder=5)
        else:
            ax_c.scatter([m], [i], s=20, color=COL[op], edgecolor='white', lw=.4, zorder=4)
ax_c.set(xscale='log', xlim=(.18, 9), ylim=(len(DS) - .5, -.6))
ax_c.set_xticks([.2, .5, 1, 2, 5], ['0.2', '0.5', '1', '2', '5'])
ax_c.minorticks_off()
ax_c.set_yticks(range(len(DS)), [n for _, n in DS])
V.clean(ax_c)
ax_c.tick_params(axis='y', length=0)
ax_c.set_xlabel('energy distance per target')
LY = CY - 4.2
for op, lx in zip(C_OPS, (19.0, 37.0, 59.5, 68.6, 87.9)):
    cv.c.scatter([lx + .8], [LY], s=14, marker='D' if op == 'nb_dcdot_v2' else 'o', color=COL[op], lw=0)
    T(lx + 2.2, LY, NAME[op], ha='left', va='center', fontsize=FS_TICK, color=INK[op])

# c: H1 true-null log1p mean drift
ax_r = cv.ax(124.0, CY, 40.0, CH)
rows = [('multinomial', 'Multinomial', TERRA), ('poisson', 'Poisson', CHAMP), ('dcdot_copula', 'DCDOT copula', PORCELAIN)]
xg = np.linspace(0, .06, 300)
rng = np.random.default_rng(5)
for k, (op, lab, c) in enumerate(rows):
    v = np.asarray(draws[op])
    y0 = 2 - k
    if v.std() > 0:
        dd = gaussian_kde(v, bw_method=.5)(xg)
        dd = dd / dd.max() * .55
        ax_r.fill_between(xg, y0, y0 + dd, color=tint(c, .45), lw=0, zorder=2)
        ax_r.plot(xg, y0 + dd, color=c, lw=.7, zorder=3)
        ax_r.scatter(v, y0 - .16 + rng.uniform(-.07, .07, len(v)), s=3.0, color=c, lw=0, zorder=4)
    else:
        ax_r.scatter(v, [y0] * len(v), s=34, marker='D', color=PORCELAIN, edgecolor=MIDNIGHT, lw=.8, zorder=4,
                     clip_on=False)
ax_r.axvline(0, color=MIDNIGHT, lw=1.2, zorder=1)
ax_r.set(xlim=(-.002, .061), ylim=(-.45, 2.75))
ax_r.set_yticks(range(3), [r[1] for r in rows][::-1])
for t_, (op, _, c) in zip(ax_r.get_yticklabels(), rows[::-1]):
    t_.set_color(INK[op])
ax_r.set_xticks([0, .02, .04, .06], ['0', '0.02', '0.04', '0.06'])
V.clean(ax_r)
ax_r.tick_params(axis='y', length=0, pad=4.5)
ax_r.set_xlabel('true-null log1p mean drift')

cv.letter(1.0, 2.0, 'a')
cv.letter(75.0, 2.0, 'b')
cv.letter(1.0, 64.0, 'c')
n_text = V.check_layout(cv.fig)
out = V.save(cv.fig, STEM)

PROV = dict(
    figure=STEM, width_mm=V.W, height_mm=H, type_floor_pt=V.FLOOR, text_items=n_text, **out,
    inherits='v4_editorial_figures/build_fig4_v4.py (data path and assertions unchanged)',
    inputs={str(p): V.sha(p) for p in (CSV, NULL, CERT)},
    panel_a={NAME[o]: dict(mean_energy=float(agg.loc[o, 'ed']), max_null_fpr=float(agg.loc[o, 'fpr'])) for o in OPS},
    panel_b={NAME[o]: dict(row_l1_max=int(agg.loc[o, 'row_l1']), col_l1_max=int(agg.loc[o, 'col_l1']),
                           null_identity=int(agg.loc[o, 'null_id']), rows=int(agg.loc[o, 'rows'])) for o in OPS},
    panel_c=dict(per_dataset={n: {NAME[o]: float(ds.loc[(k, o), 'mean']) for o in C_OPS} for k, n in DS},
                 log1p_drift_mean={op: float(np.mean(draws[op])) for op, _, _ in rows}),
    pairs=pairs,
)
V.write_provenance(V.HERE / f'{STEM}_provenance.json', PROV)
print(json.dumps(PROV['panel_b']))
