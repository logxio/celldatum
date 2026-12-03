"""Rebuild Fig. 2 from bundled measured inputs."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from matplotlib.patches import Rectangle
import pycirclize
from pycirclize import Circos

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editorial_style as V
from editorial_style import (MIDNIGHT, PORCELAIN, IRIS, PLUM, TERRA, CHAMP, CHAMP_INK, PEWTER, CHAR, PAPERW, FS, FS_TICK,
                      FS_T, FS_BIG, tint)

CSV_B = V.PREDICTORS / 'tableB_all_sota_orthog_gain_5datasets.csv'
CSV_D = V.PREDICTORS / 'tableD_2x2_and_component_ablations_5datasets.csv'
STEM = 'fig2'
FAMILIES = [('STATE', CHAMP, CHAMP_INK, ['STATE']),
            ('Neural', IRIS, IRIS, ['scGPT', 'GEARS', 'GEARS_coexpr', 'CPA_style', 'fMLP_SE600M']),
            ('Linear, LPM, mean', PORCELAIN, V.PORC_INK,
             ['LPM_SE600M', 'LPM_CrossContext', 'LPM_SelfTrained', 'Mean', 'Additive']),
            ('Reference models', MIDNIGHT, MIDNIGHT, ['AnchorBoost_Linear', 'AnchorBoost_TabPFN2', 'Best_Single_Anchor'])]
FAM_OF = {m: n for n, _, _, ms in FAMILIES for m in ms}
METRICS = [('energy_distance', 'Energy', MIDNIGHT), ('energy_hvg', 'Energy HVG', PORCELAIN),
           ('wasserstein', 'Wasserstein', IRIS), ('mmd', 'MMD', PLUM), ('mmd_rbf_v', 'MMD RBF', CHAMP)]

TB = pd.read_csv(CSV_B)
TD = pd.read_csv(CSV_D)
E2 = TB[TB.metric == 'energy_distance']
assert len(E2) == 268 and set(E2.baseline) == {'naive+best_stochastic', 'naive+nb'} and (E2.net_gain > 0).all()
B = TB[TB.baseline == 'naive+best_stochastic'].copy()
B['rel'] = (B.comparator - B.ours) / B.comparator
assert not B[['metric', 'dataset', 'track', 'model']].duplicated().any()
assert set(B.model) == set(FAM_OF) and len(FAM_OF) == 14
E = B[B.metric == 'energy_distance']
assert len(E) == 134 and (E.net_gain > 0).all()
assert round(E[E.model == 'STATE'].net_gain.mean(), 3) == .626
M5 = B[B.metric.isin([m for m, _, _ in METRICS])]
assert len(M5) == 670 and int((M5.net_gain > 0).sum()) == 669
edge = M5[M5.net_gain <= 0].iloc[0]
assert (edge.dataset, edge.track, edge.model, edge.metric) == ('Norman', 'official', 'CPA_style', 'energy_hvg')
target_rate = float(M5.wins.sum() / M5.targets.sum())
assert round(100 * target_rate, 2) == 94.28

# pair order: family -> model -> dataset -> track
KEY = ['dataset', 'track', 'model']
fam_rank = {m: (k, ms.index(m)) for k, (_, _, _, ms) in enumerate(FAMILIES) for m in ms}
E = E.assign(o=E.model.map(fam_rank)).sort_values(['o', 'dataset', 'track']).reset_index(drop=True)
PAIRS = {n: E[E.model.isin(ms)].reset_index(drop=True) for n, _, _, ms in FAMILIES}
REL = {m: M5[M5.metric == m].set_index(KEY).rel for m, _, _ in METRICS}

# 2x2 factorial
D = TD[TD.metric == 'energy_distance']
fac = D[D.part == 'D1_bridge_decoder_factorial']
def cell(bridge, decoder):
    s = fac[(fac.bridge == bridge) & (fac.decoder == decoder)].set_index(KEY).net_gain.sort_index()
    assert len(s) == 134 and s.index.is_unique
    return s
base = cell('naive', 'nb')
assert (base == 0).all()
inter = D[D.part == 'D1_bridge_decoder_interaction'].set_index(KEY).net_gain.sort_index()
bridge, decoder = cell('inverse_control_calibrated', 'nb'), cell('naive', 'nb_dcdot_v2')
coupled = cell('inverse_control_calibrated', 'nb_dcdot_v2')
assert np.allclose(inter, coupled - bridge - decoder + base, atol=1e-9)
F = dict(bridge=float(bridge.mean()), decoder=float(decoder.mean()), coupled=float(coupled.mean()),
         interaction=float(inter.mean()))
assert [round(F[k], 3) for k in ('bridge', 'decoder', 'coupled', 'interaction')] == [-.376, -.065, .454, .895]
assert int((coupled > 0).sum()) == int((inter > 0).sum()) == 134

# ---------------------------------------------------------------- canvas (166 mm, printed 1:1)
H = 114.0
cv = V.Canvas(h=H)
T = cv.text

# a: circular atlas
circos = Circos({n: len(PAIRS[n]) for n, _, _, _ in FAMILIES}, start=8, end=352, space=4.5)
lo = np.log10(min(E.ours.min(), E.comparator.min()) * .9)
hi = np.log10(max(E.ours.max(), E.comparator.max()) * 1.1)
vmax_rel = {m: float(np.quantile(REL[m].clip(lower=0), .95)) for m, _, _ in METRICS}
n_edge_cells = 0
for sector in circos.sectors:
    name, fc, ink, models = next(f for f in FAMILIES if f[0] == sector.name)
    P = PAIRS[sector.name]
    xs = np.arange(len(P)) + .5
    t_o = sector.add_track((72, 97))
    t_o.axis(fc=PAPERW, ec='none')
    yb, ya = np.log10(P.comparator.values), np.log10(P.ours.values)
    state = sector.name == 'STATE'
    for x, b_, a_ in zip(xs, yb, ya):
        t_o.line([x, x], [a_, b_], vmin=lo, vmax=hi, arc=False, color=CHAMP if state else tint(PEWTER, .55),
                 lw=1.1 if state else .5)
    t_o.scatter(xs, yb, vmin=lo, vmax=hi, s=3.6, color=TERRA, lw=0, zorder=3)
    t_o.scatter(xs, ya, vmin=lo, vmax=hi, s=3.6, color=MIDNIGHT, lw=0, zorder=3)
    for k in np.flatnonzero(P.model.values[1:] != P.model.values[:-1]) + 1:
        t_o.line([k, k], [lo, hi], vmin=lo, vmax=hi, arc=False, color='white', lw=.8)
    r0 = 66.5
    for j, (m, _, c) in enumerate(METRICS):
        t = sector.add_track((r0 - j * 5.1 - 4.4, r0 - j * 5.1))
        rel = REL[m].reindex(pd.MultiIndex.from_frame(P[KEY])).values
        t.heatmap(rel[None, :].clip(0, vmax_rel[m]), vmin=0, vmax=vmax_rel[m], cmap=V.ramp(f'r{j}', tint(c, .08), c),
                  rect_kws=dict(ec='white', lw=.15))
        bad = np.flatnonzero(rel <= 0)
        for b in bad:
            t.rect(b, b + 1, ec=TERRA, fc='none', lw=1.0, zorder=5)
        n_edge_cells += len(bad)
    t_i = sector.add_track((27, 39))
    t_i.axis(fc=tint(PORCELAIN, .14), ec='none')
    t_i.bar(xs, (P.wins / P.targets).values, width=.78, vmin=0, vmax=1, color=PLUM, lw=0)
    label = V.minus(f'{name} {-P.net_gain.mean():.3f}') if state else name
    sector.text(label, r=105, color=ink, fontsize=FS_T, fontweight='bold')
assert n_edge_cells == 1
for j, (_, _, c) in enumerate(METRICS):         # ring numbers in the white 12 o'clock gap, outer (1) to inner (5)
    circos.text(str(j + 1), r=r0 - j * 5.1 - 2.2, deg=0, adjust_rotation=False, color=V.ink(c), fontsize=FS_TICK,
                fontweight='bold', ha='center', va='center')
AX0, AY0, AS = 3.0, 4.5, 92.0
ax_a = cv.ax(AX0, AY0, AS, AS, projection='polar')
circos.plotfig(ax=ax_a)
CXc, CYc = AX0 + AS / 2, AY0 + AS / 2
T(CXc, CYc - 6.4, '14 predictors', ha='center', va='center', color=PEWTER, fontsize=FS)
T(CXc, CYc - 2.6, '268/268', ha='center', va='center', color=MIDNIGHT, fontsize=FS_BIG, fontweight='bold')
T(CXc, CYc + .6, 'energy', ha='center', va='center', color=MIDNIGHT, fontsize=FS, fontweight='bold')
T(CXc, CYc + 4.0, '669/670', ha='center', va='center', color=PLUM, fontsize=FS_T, fontweight='bold')
T(CXc, CYc + 7.0, 'all 5', ha='center', va='center', color=PLUM, fontsize=FS, fontweight='bold')
# atlas key, two lines under the atlas: glyphs, then the numbered rings
KY = H - 8.2
cv.c.scatter([3.0], [KY], s=7, color=TERRA, lw=0)
T(4.4, KY, 'before', ha='left', va='center', color=TERRA, fontsize=FS)
cv.c.scatter([15.0], [KY], s=7, color=MIDNIGHT, lw=0)
T(16.4, KY, 'after', ha='left', va='center', color=MIDNIGHT, fontsize=FS)
cv.c.add_patch(Rectangle((25.0, KY - 1.1), 1.2, 2.2, facecolor=PLUM, edgecolor='none'))
T(27.4, KY, 'target win rate (inner bars)', ha='left', va='center', color=PLUM, fontsize=FS)
KY2, kx = H - 3.8, 2.0
cv.fig.canvas.draw()
_rk = cv.fig.canvas.get_renderer()
T(kx, KY2, 'rings', ha='left', va='center', color=PEWTER, fontsize=FS)
kx += 9.0
for j, (_, lab, c) in enumerate(METRICS):
    t_ = T(kx, KY2, f'{j + 1} {lab}', ha='left', va='center', color=V.ink(c), fontsize=FS)
    kx += t_.get_window_extent(_rk).width / cv.fig.dpi * 25.4 + 3.2
st = PAIRS['STATE']

# b: half-eye rainclouds
ax_b = cv.ax(116.0, 6.0, 48.0, 42.0)
xg = np.linspace(-.1, 1.0, 400)
rng = np.random.default_rng(3)
for k, (m, lab, c) in enumerate(METRICS):
    v = REL[m].values
    y0 = 4 - k
    d = gaussian_kde(v, bw_method=.25)(xg)
    d = d / d.max() * .58
    ax_b.fill_between(xg, y0, y0 + d, color=tint(c, .5), lw=0, zorder=2)
    ax_b.plot(xg, y0 + d, color=c, lw=.7, zorder=3)
    ax_b.scatter(v, y0 - .18 + rng.uniform(-.08, .08, len(v)), s=1.4, color=c, lw=0, alpha=.85, zorder=3)
    q1, med, q3 = np.quantile(v, [.25, .5, .75])
    ax_b.plot([q1, q3], [y0, y0], color=CHAR, lw=1.3, zorder=4, solid_capstyle='butt')
    ax_b.scatter([med], [y0], s=9, color='white', edgecolor=CHAR, lw=.6, zorder=5)
    pos = int((M5[M5.metric == m].net_gain > 0).sum())
    sweep = pos == 134                            # only the single non-sweep metric gets the bold ratio
    ax_b.text(1.0, y0 + .32, '134' if sweep else f'{pos}/134', ha='right', va='center',
              color=PEWTER if sweep else V.ink(c), fontsize=FS_TICK, fontweight='normal' if sweep else 'bold')
ax_b.text(1.0, 4.95, 'wins / 134', ha='right', va='bottom', color=PEWTER, fontsize=FS_TICK)
ax_b.axvline(0, color=PEWTER, lw=.45, zorder=1)
ax_b.set(xlim=(-.12, 1.0), ylim=(-.45, 4.8))
ax_b.set_yticks(range(5), [lab for _, lab, _ in METRICS][::-1])
for t_, (_, _, c) in zip(ax_b.get_yticklabels(), METRICS[::-1]):
    t_.set_color(V.ink(c))
    t_.set_fontsize(FS)
ax_b.set_xticks([0, .25, .5, .75], ['0', '25', '50', '75'])
V.clean(ax_b)
ax_b.tick_params(axis='y', length=0)
ax_b.set_xlabel('distance reduction, %')

# c: waterfall bridge (2 x 2 tiles inset in its empty upper-left quadrant)
CAX, CAY, CAW, CAH = 116.0, 64.0, 48.0, 38.0
CYL = (-.62, .82)
ax_c = cv.ax(CAX, CAY, CAW, CAH)
steps = [('bridge', F['bridge'], CHAMP), ('decoder', F['decoder'], IRIS), ('2×2', F['interaction'], PLUM)]
run = 0.0
for i, (lab, v, c) in enumerate(steps):
    ax_c.bar(i, v, bottom=run, width=.56, color=c, lw=0, zorder=2)
    ax_c.plot([i + .28, i + .72], [run + v, run + v], color=PEWTER, lw=.4, zorder=1)
    run += v
ax_c.text(2, run + .035, f"+{F['interaction']:.3f}", ha='center', va='bottom', color=PLUM, fontsize=FS_T,
          fontweight='bold')
ax_c.text(2, run + .17, '134/134 > 0', ha='center', va='bottom', color=PLUM, fontsize=FS_TICK)
ax_c.bar(3, F['coupled'], width=.56, color=MIDNIGHT, lw=0, zorder=2)
ax_c.axhline(0, color=CHAR, lw=.45, zorder=3)
ax_c.set(xlim=(-.6, 3.5), ylim=CYL)
ax_c.set_xticks(range(4), ['inverse', 'DCDOT', '2×2', 'both'])
ax_c.set_yticks([-.4, 0, .4], [V.minus('-0.4'), '0', '0.4'])
V.clean(ax_c)
ax_c.tick_params(axis='x', length=0)
ax_c.set_ylabel('energy gain', labelpad=1.0)

# c: tiled 2x2 matrix, the four cell means
MXX, MYY, CS = 124.5, 67.5, 7.6
assert MYY + 2 * CS < CAY + CAH * CYL[1] / (CYL[1] - CYL[0])        # tiles stay above the zero line
tiles = {('naive', 'nb'): 0.0, ('naive', 'nb_dcdot_v2'): F['decoder'],
         ('inverse_control_calibrated', 'nb'): F['bridge'], ('inverse_control_calibrated', 'nb_dcdot_v2'): F['coupled']}
div = V.ramp('div', TERRA, tint(TERRA, .12), '#FFFFFF', tint(MIDNIGHT, .12), MIDNIGHT)
for i, b_ in enumerate(('naive', 'inverse_control_calibrated')):
    for j, d_ in enumerate(('nb', 'nb_dcdot_v2')):
        v = tiles[b_, d_]
        cv.c.add_patch(Rectangle((MXX + j * CS, MYY + i * CS), CS - .5, CS - .5, facecolor=div(.5 + v / 1.0),
                                edgecolor=tint(PEWTER, .35), lw=.3))
        T(MXX + j * CS + CS / 2 - .25, MYY + i * CS + CS / 2 - .25, V.minus(f'{v:+.2f}') if v else '0',
          ha='center', va='center', color='white' if abs(v) > .3 else CHAR, fontsize=FS_TICK)
T(MXX + CS / 2 - .25, MYY - .8, 'NB', ha='center', va='bottom', fontsize=FS_TICK, color=PEWTER)
T(MXX + 1.5 * CS - .25, MYY - .8, 'DCDOT', ha='center', va='bottom', fontsize=FS_TICK, color=PEWTER)
T(MXX - 1.0, MYY + CS / 2 - .25, 'naive', ha='right', va='center', fontsize=FS_TICK, color=PEWTER)
T(MXX - 1.0, MYY + 1.5 * CS - .25, 'calib.', ha='right', va='center', fontsize=FS_TICK, color=PEWTER)

cv.letter(1.0, 2.0, 'a')
cv.letter(101.0, 2.0, 'b')
cv.letter(101.0, 59.0, 'c')
n_text = V.check_layout(cv.fig, skip=(ax_a,))
# the atlas is skipped for pairwise overlap (its ring labels follow arcs), but its labels must stay on the
# canvas and clear of panel b's metric names
_r = cv.fig.canvas.get_renderer()
_fw, _fh = cv.fig.bbox.width, cv.fig.bbox.height
_b_left = min(t.get_window_extent(_r).x0 for t in ax_b.get_yticklabels())
for _t in ax_a.texts:
    _bb = _t.get_window_extent(_r)
    assert _bb.x0 >= 0 and _bb.y0 >= 0 and _bb.x1 <= _fw and _bb.y1 <= _fh, ('clipped', _t.get_text())
    assert _bb.x1 < _b_left - 2, ('touches panel b', _t.get_text())
out = V.save(cv.fig, STEM)

PROV = dict(
    figure=STEM, width_mm=V.W, height_mm=H, type_floor_pt=V.FLOOR, text_items=n_text, **out,
    inherits='v4_editorial_figures/build_fig3_v4.py (data path and assertions unchanged)',
    inputs={str(p): V.sha(p) for p in (CSV_B, CSV_D)},
    library_runtime=dict(pycirclize=pycirclize.__version__, circos_sectors=[s.name for s in circos.sectors],
                         tracks_per_sector=7, pairs=int(len(E))),
    panel_a=dict(pairs_per_family={n: int(len(PAIRS[n])) for n in PAIRS}, energy_positive_both_baselines='268/268',
                 five_metric_positive='669/670', non_positive_cell=dict(edge[['dataset', 'track', 'model', 'metric',
                                                                            'net_gain', 'ci_low', 'ci_high']]),
                 state_mean_energy_drop=float(st.net_gain.mean()), target_win_rate_all5=target_rate),
    panel_b={m: dict(median=float(REL[m].median()), positive=int((M5[M5.metric == m].net_gain > 0).sum()))
             for m, _, _ in METRICS},
    panel_c=F,
)
V.write_provenance(V.HERE / f'{STEM}_provenance.json', PROV)
print(json.dumps(PROV['panel_a'], default=str))
