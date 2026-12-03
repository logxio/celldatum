"""Extended Data Fig. 1: the zero-GPU linear cis-trans basis (NumPy/SciPy only), from bundled measured inputs.

Every panel reads the AnchorBoost_Linear arm of the same tables that fed v8 Fig. 6; no TabPFN-2 value is drawn.
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import marsilea as ma
import marsilea.plotter as mp
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editorial_style as V
from editorial_style import (MIDNIGHT, PORCELAIN, IRIS, PLUM, TERRA, CHAMP, CHAMP_INK, PEWTER, CHAR, FS, FS_TICK, FS_T,
                      tint)

CSV_C = V.PREDICTORS / 'tableC_pseudobulk_all5_scoreboard.csv'
CSV_D = V.PREDICTORS / 'tableD_2x2_and_component_ablations_5datasets.csv'
UNSEEN = V.PAPER / 'additional_benchmarks' / 'unseen_vs_seen_transfer_audit.json'
STEM = 'ext_fig1_basis'
OURS = 'AnchorBoost_Linear'
INTERNAL = {'AnchorBoost_TabPFN2', 'Best_Single_Anchor', OURS}
NEURAL = {'scGPT', 'GEARS', 'GEARS_coexpr', 'CPA_style', 'fMLP_SE600M'}
NICE = {OURS: 'cis-trans basis', 'CPA_style': 'CPA-style', 'GEARS_coexpr': 'GEARS coexpr', 'LPM_CrossContext': 'LPM cross',
        'LPM_SE600M': 'LPM SE600M', 'LPM_SelfTrained': 'LPM-SelfTrained', 'fMLP_SE600M': 'fMLP SE600M'}
nice = lambda m: NICE.get(m, m)


def role(m):
    return 'ours' if m == OURS else 'state' if m == 'STATE' else 'neural' if m in NEURAL else 'linear'


ROLE_C = dict(ours=MIDNIGHT, state=CHAMP, neural=IRIS, linear=PORCELAIN)
ROLE_INK = dict(ours=MIDNIGHT, state=CHAMP_INK, neural=IRIS, linear=V.PORC_INK)

TC = pd.read_csv(CSV_C)
TD = pd.read_csv(CSV_D)
assert (TC.predictor == 'AnchorBoost_TabPFN2').all()       # the linear arm is stored as a competitor row
assert np.allclose(TC.net_gain, np.where(TC.higher_is_better, TC.ours - TC.comparator, TC.comparator - TC.ours), atol=1e-9)
scope = lambda t, d: TC[(TC.track == t) & (TC.dataset == d)]

# ---------------------------------------------------------------- a: rank board
FAM5 = '5-fold family'
TRACKS = [('state_zeroshot', 'control-anchored', ['K562', 'Jurkat', 'RPE1']),
          ('family5_STATE_shared', 'STATE-shared', ['K562', 'Jurkat', 'RPE1']),
          ('official', 'official', ['Adamson', 'Norman']),
          ('family5', FAM5, ['Adamson', 'Norman', 'K562', 'Jurkat', 'RPE1'])]
PROTO_C = {'control-anchored': PORCELAIN, 'STATE-shared': IRIS, 'official': PLUM, FAM5: CHAMP}
PROTO_INK = {**PROTO_C, 'control-anchored': V.PORC_INK, FAM5: CHAMP_INK}
METS = [('mse', False), ('pearson_delta', True), ('pearson_top20', True)]
COLS = [(t, d, m) for t, _, ds in TRACKS for d in ds for m, _ in METS]
assert len(COLS) == 39
X = TC[~TC.competitor.isin(INTERNAL)]
values = {}
for t, d, m in COLS:
    g = X[(X.track == t) & (X.dataset == d) & (X.metric == m)]
    v = dict(zip(g.competitor, g.comparator))
    lin = TC[(TC.track == t) & (TC.dataset == d) & (TC.metric == m) & (TC.competitor == OURS)]
    assert len(lin) == 1
    v[OURS] = float(lin.comparator.iloc[0])
    values[t, d, m] = v
methods = sorted({c for v in values.values() for c in v})
assert len(methods) == 12
rank = {}
for (t, d, m), v in values.items():
    hib = dict(METS)[m]
    order = sorted(v, key=lambda c: -v[c] if hib else v[c])
    for k, c in enumerate(order):
        rank[t, d, m, c] = (k + 1, len(order))
mean_rank = {c: float(np.mean([rank[k + (c,)][0] for k in COLS if k + (c,) in rank])) for c in methods}
mean_norm = {c: np.mean([(rank[k + (c,)][0] - 1) / (rank[k + (c,)][1] - 1) for k in COLS if k + (c,) in rank])
             for c in methods}
ROWS = [OURS] + sorted((c for c in methods if c != OURS), key=lambda c: mean_norm[c])   # subject row on top
ours_rank = {k: rank[k + (OURS,)][0] for k in COLS}
n_rank1 = sum(r == 1 for r in ours_rank.values())
best_mean_rank = min(mean_rank, key=mean_rank.get)
PROTO_OF = {t: p for t, p, _ in TRACKS}
# equal cells, rank read from lightness: 0 not run, 1 rank 1, 2 rank 2, 3 ranks 3 to 4, 4 rank 5 or lower
RANK_BINS = [('1', MIDNIGHT), ('2', tint(MIDNIGHT, .55)), ('3-4', tint(MIDNIGHT, .38)), ('5+', tint(MIDNIGHT, .24))]
GREY2 = '#4F555E'                               # keys and secondary labels, one step deeper than pewter for print
code = np.zeros((12, 39))
for i, c in enumerate(ROWS):
    for j, k in enumerate(COLS):
        if k + (c,) in rank:
            r = rank[k + (c,)][0]
            code[i, j] = 1 if r == 1 else 2 if r == 2 else 3 if r <= 4 else 4
assert int((code[0] == 1).sum()) == 36

# ---------------------------------------------------------------- b: seen vs strictly unseen targets (S43)
U = json.loads(UNSEEN.read_text())
assert U['status'] == 'complete' and U['bootstrap'] == 4000
ZS = ['K562', 'Jurkat', 'RPE1']
SUBS = [('Seen-in-source', 'seen'), ('Strictly-unseen-target', 'unseen')]
cov = {c['dataset']: c for c in U['coverage']}
assert [cov[d]['unseen'] for d in ZS] == [108, 126, 151]
assert all(cov[d]['seen'] + cov[d]['unseen'] == cov[d]['all_targets'] for d in ZS)
assert all(len(cov[d]['strictly_unseen_targets']) == cov[d]['unseen'] for d in ZS)
RES = {(r['dataset'], r['subset'], r['model'], r['metric']): r for r in U['results'] if 'mean' in r}
GAIN = {(r['dataset'], r['subset'], r['metric']): (float(r['paired_gain']), [float(x) for x in r['ci95']])
        for r in U['results'] if 'paired_gain' in r and r['model'] == OURS and r['comparator'] == 'STATE'}
TPF_UNSEEN = {d: RES[d, 'Strictly-unseen-target', 'AnchorBoost_TabPFN2', 'pearson_delta']['mean'] for d in ZS}
tr = {}
for d in ZS:
    for s, _ in SUBS:
        for mdl in (OURS, 'STATE'):
            for met in ('pearson_delta', 'mse'):
                r = RES[d, s, mdl, met]
                n_expect = cov[d]['seen'] if s == 'Seen-in-source' else cov[d]['unseen']
                assert r['targets'] == n_expect
                tr[d, s, mdl, met] = (float(r['mean']), [float(x) for x in r['ci95']])
# strictly unseen: does the linear basis Pearson delta CI sit above the STATE CI in each context? (recorded, drawn as is)
UNSEEN_CI_ABOVE_STATE = {d: tr[d, 'Strictly-unseen-target', OURS, 'pearson_delta'][1][0] >
                         tr[d, 'Strictly-unseen-target', 'STATE', 'pearson_delta'][1][1] for d in ZS}
LINEAR_MINUS_TABPFN_UNSEEN = {d: tr[d, 'Strictly-unseen-target', OURS, 'pearson_delta'][0] - TPF_UNSEEN[d] for d in ZS}
assert [round(tr[d, 'Strictly-unseen-target', 'STATE', 'pearson_delta'][0], 3) for d in ZS] == [.155, .101, .270]

# ---------------------------------------------------------------- c: 5-fold family step-up
D2 = TD[(TD.part == 'D2_predictor_components_pseudobulk') & (TD.track == 'family5') & (TD.metric == 'pearson_delta')]
C_DS = ['Adamson', 'Norman', 'K562', 'Jurkat', 'RPE1']
comp = {}
for ds in C_DS:
    g = D2[D2.dataset == ds].set_index('competitor')
    tot, res = g.loc['Best_Single_Anchor'], g.loc['AnchorBoost_Linear']
    basis = float(res.comparator - tot.comparator)
    assert np.isclose(basis + res.net_gain, tot.net_gain, atol=1e-9)
    comp[ds] = dict(best_single=float(tot.comparator), linear=float(res.comparator), step_up=basis,
                    n=int(tot.targets))

# ---------------------------------------------------------------- d: Norman unseen doubles
nb = scope('official', 'Norman')
D_MODELS = [OURS, 'Additive', 'LPM_SE600M', 'scGPT', 'GEARS', 'CPA_style']
d_tab = {}
for mdl in D_MODELS:
    d_tab[mdl] = {m: float(nb[nb.metric == m].set_index('competitor').loc[mdl].comparator)
                  for m in ('pearson_delta', 'pearson_top20')}
assert int(nb.targets.iloc[0]) == 64
D_MODELS = sorted(D_MODELS, key=lambda m: -d_tab[m]['pearson_delta'])

# ---------------------------------------------------------------- canvas and marsilea board
H = 179.0
cv = V.Canvas(h=H)
T = cv.text
before = set(cv.fig.axes)

group = [f'{PROTO_OF[t]}|{d}' for t, d, _ in COLS]
gorder = list(dict.fromkeys(group))
h = ma.Heatmap(code, cmap=ListedColormap(['#FFFFFF'] + [c for _, c in RANK_BINS]), vmin=-.5, vmax=4.5,
               linewidth=.5, linecolor='white', legend=False, width=6.4, height=2.3)
h.group_cols(group, order=gorder)
h.add_top(mp.Colors([PROTO_OF[t] for t, _, _ in COLS], palette=PROTO_C), size=.11, pad=.03)
h.add_top(mp.Chunk([g.split('|')[1] for g in gorder], props=dict(fontsize=FS_TICK, color=CHAR, rotation=60), padding=2), size=.44, pad=.02)
h.add_bottom(mp.Colors([m for _, _, m in COLS],
                       palette={'mse': '#E4E1DA', 'pearson_delta': '#B9B5AD', 'pearson_top20': '#8A8780'}),
             size=.06, pad=.04)
h.add_left(mp.Colors([role(c) for c in ROWS], palette=ROLE_C), size=.06, pad=.03)
h.add_right(mp.Numbers([mean_rank[c] for c in ROWS], color=[ROLE_C[role(c)] for c in ROWS][::-1], show_value=False,
                       width=.62), size=.42, pad=.06)
h.render(figure=cv.fig)
cv.fig.set_size_inches(V.W * V.MM, H * V.MM)
board = [a for a in cv.fig.axes if a not in before]
AX, AY, AW, AH = 36.0, 9.0, 120.0, 58.0
cv.relocate(board, AX, AY, AW, AH)
mains = h.get_main_ax()
right_ax = [a for a in board if a.get_position().x0 > max(m.get_position().x1 for m in mains) + 1e-4]

fig_to_mm = lambda bx: (bx.x0 * V.W, (1 - bx.y1) * H, bx.width * V.W, bx.height * H)
m0, m1 = fig_to_mm(mains[0].get_position()), fig_to_mm(mains[-1].get_position())
row_h = m0[3] / 12
# soft divider under the subject row, and the rank of each of its non-first cells written in place
cv.c.plot([m0[0], m1[0] + m1[2]], [m0[1] + row_h + .25] * 2, color=PEWTER, lw=.4, zorder=25)
for ax_g, gname in zip(mains, gorder):
    gx, _, gw, _ = fig_to_mm(ax_g.get_position())
    js = [j for j, g in enumerate(group) if g == gname]
    for k, j in enumerate(js):
        r = ours_rank[COLS[j]]
        if r != 1:
            T(gx + (k + .5) * gw / len(js), m0[1] + row_h / 2, str(r), ha='center', va='center', fontsize=FS,
              fontweight='bold', color='white' if r == 2 else MIDNIGHT, zorder=26)
left_ax = min(board, key=lambda a: a.get_position().x0)
lx0 = fig_to_mm(left_ax.get_position())[0]
for i, c in enumerate(ROWS):
    T(lx0 - 1.2, m0[1] + (i + .5) * row_h, nice(c), ha='right', va='center', color=ROLE_INK[role(c)],
      fontweight='bold' if c == OURS else 'normal', fontsize=FS_TICK)
proto_span = {}
for gname, ax in zip(gorder, mains):
    p = gname.split('|')[0]
    x, y, w, hh = fig_to_mm(ax.get_position())
    lo, hi = proto_span.get(p, (x, x + w))
    proto_span[p] = (min(lo, x), max(hi, x + w))
for p, (lo, hi) in proto_span.items():
    T((lo + hi) / 2, AY - 3.0, p, ha='center', va='baseline', color=PROTO_INK[p], fontweight='bold')
ra = fig_to_mm(right_ax[0].get_position())
rmax = max(mean_rank.values())
assert rmax < 10
right_ax[0].set_xlim(0, 10)                     # shared 0 / 5 / 10 scale drawn under the bars
right_ax[0].set_xticks([])
T(ra[0] + ra[2] + 6.0, AY - 3.0, 'mean rank', ha='right', va='baseline', color=GREY2, fontsize=FS_TICK)
ry_ = ra[1] + ra[3] + .6
cv.c.plot([ra[0], ra[0] + ra[2]], [ry_] * 2, color=PEWTER, lw=V.LW_AX, zorder=25)
for v_ in (0, 5, 10):
    xv_ = ra[0] + ra[2] * v_ / 10
    cv.c.plot([xv_, xv_], [ry_, ry_ + .8], color=PEWTER, lw=V.LW_AX, zorder=25)
    T(xv_, ry_ + 1.1, str(v_), ha='center', va='top', color=GREY2, fontsize=FS_TICK)
for i, c in enumerate(ROWS):                     # the plotted value, right-aligned at the column edge
    T(ra[0] + ra[2] + 6.0, m0[1] + (i + .5) * row_h, f'{mean_rank[c]:.1f}', ha='right', va='center',
      color=ROLE_INK[role(c)], fontsize=FS_TICK, fontweight='bold' if c == OURS else 'normal')
LY = m0[1] + m0[3] + 7.4
_rr = cv.fig.canvas.get_renderer()
_mm = lambda t: t.get_window_extent(_rr).width / cv.fig.dpi * 25.4
lx = m0[0]
for lab, c in [('MSE', '#E4E1DA'), ('Pearson Δ', '#B9B5AD'), ('top20', '#8A8780')]:
    cv.c.add_patch(Rectangle((lx, LY - 1.0), 3.0, 2.0, color=c, lw=0))
    lx += 4.0 + _mm(T(lx + 4.0, LY, lab, ha='left', va='center', fontsize=FS_TICK, color=GREY2)) + 3.6
lx += 1.6
t_ = T(lx, LY, 'rank', ha='left', va='center', fontsize=FS, color=GREY2)
lx += _mm(t_) + 2.0
for lab, c in RANK_BINS:
    cv.c.add_patch(Rectangle((lx, LY - 1.2), 3.6, 2.4, color=c, lw=0))
    lx += 4.6 + _mm(T(lx + 4.6, LY, lab, ha='left', va='center', fontsize=FS, color=GREY2)) + 3.0
cv.c.add_patch(Rectangle((lx, LY - 1.2), 3.6, 2.4, facecolor='white', edgecolor=PEWTER, lw=.45))
T(lx + 4.6, LY, 'n/a', ha='left', va='center', fontsize=FS, color=GREY2)

# ---------------------------------------------------------------- b: seen vs strictly unseen
BY, BH = 84.0, 38.0
YP = {}
for g, d in enumerate(ZS):
    YP[d, 'Seen-in-source'] = g * 2.7
    YP[d, 'Strictly-unseen-target'] = g * 2.7 + 1.0
ax_p = cv.ax(40.0, BY, 58.0, BH)
ax_m = cv.ax(108.0, BY, 54.0, BH)
for ax, met, scale in ((ax_p, 'pearson_delta', 1.0), (ax_m, 'mse', 1e3)):
    for (d, s), y in YP.items():
        for mdl, col, dy in ((OURS, MIDNIGHT, -.17), ('STATE', CHAMP, .17)):
            mu, (lo, hi) = tr[d, s, mdl, met]
            ax.plot([lo * scale, hi * scale], [y + dy] * 2, color=col, lw=1.0, zorder=2, solid_capstyle='butt')
            ax.scatter([mu * scale], [y + dy], s=16, color=col, edgecolor='white', lw=.4, zorder=3)
    ax.set_ylim(6.8, -1.3)
    V.clean(ax)
    ax.tick_params(axis='y', length=0)
ax_p.set(xlim=(0, .45))
ax_p.set_xticks([0, .2, .4], ['', '0.2', '0.4'])
ax_p.set_xlabel('Pearson Δ')
ax_m.set(xlim=(0, 40))
ax_m.set_xticks([0, 20, 40], ['', '20', '40'])
ax_m.set_xlabel('MSE ×10³')
ax_m.set_yticks([])
ax_m.spines['left'].set_visible(False)
ticks = sorted(YP.items(), key=lambda kv: kv[1])
ax_p.set_yticks([y for _, y in ticks],
                [f'{d}, seen' if s == 'Seen-in-source' else 'unseen' for (d, s), _ in ticks])
for t_, ((d, s), _) in zip(ax_p.get_yticklabels(), ticks):
    if s != 'Seen-in-source':
        t_.set_fontweight('bold')
# The first row names each context for both metric axes; the second row is
# grouped with it by the inter-context gutter. Avoid a third label column.
ax_p.scatter([.012], [-.95], s=16, color=MIDNIGHT, edgecolor='white', lw=.4)
ax_p.text(.024, -.95, 'cis-trans basis', ha='left', va='center', fontsize=FS_TICK, color=MIDNIGHT, fontweight='bold')
ax_m.scatter([2.0], [-.95], s=16, color=CHAMP, edgecolor='white', lw=.4)
ax_m.text(3.5, -.95, 'STATE', ha='left', va='center', fontsize=FS_TICK, color=CHAMP_INK, fontweight='bold')

# ---------------------------------------------------------------- c
CY, CH = 139.0, 32.0
ax_c = cv.ax(22.0, CY, 52.0, CH)
for i, ds in enumerate(C_DS):
    r = comp[ds]
    ax_c.plot([r['best_single'], r['linear']], [i, i], color=tint(PORCELAIN, .6), lw=2.2, zorder=1,
              solid_capstyle='round')
    ax_c.scatter([r['best_single']], [i], s=16, facecolor='white', edgecolor=V.PORC_INK, lw=.9, zorder=3)
    ax_c.scatter([r['linear']], [i], s=18, color=MIDNIGHT, edgecolor='white', lw=.4, zorder=4)
allc = [v for r in comp.values() for v in (r['best_single'], r['linear'])]
c_lo, c_hi = np.floor(min(allc) * 10) / 10, np.ceil(max(allc) * 10) / 10
ax_c.set(ylim=(4.6, -1.1), xlim=(c_lo - .02, c_hi + .02))
ax_c.set_yticks(range(5), C_DS)
ctk = np.round(np.arange(c_lo, c_hi + 1e-9, .1), 1)
ax_c.set_xticks(ctk, [f'{t:g}' if len(ctk) <= 4 or round(t * 10) % 2 == 0 else '' for t in ctk])
V.clean(ax_c)
ax_c.tick_params(axis='y', length=0)
ax_c.set_xlabel('Pearson Δ, 5-fold')
ax_c.scatter([c_lo], [-.9], s=14, facecolor='white', edgecolor=V.PORC_INK, lw=.9, clip_on=False)
ax_c.text(c_lo + .012, -.9, 'best single', ha='left', va='center', color=V.PORC_INK, fontsize=FS_TICK)
ax_c.scatter([c_lo + .12], [-.9], s=16, color=MIDNIGHT, edgecolor='white', lw=.4, clip_on=False)
ax_c.text(c_lo + .132, -.9, 'cis-trans basis', ha='left', va='center', color=MIDNIGHT, fontsize=FS_TICK, fontweight='bold')

# ---------------------------------------------------------------- d
ax_d = cv.ax(124.0, CY, 38.0, CH)
for i, mdl in enumerate(D_MODELS):                # dot plot: no truncated bar baseline
    c = ROLE_C[role(mdl)]
    a_, b_ = d_tab[mdl]['pearson_delta'], d_tab[mdl]['pearson_top20']
    ax_d.plot([a_, b_], [i, i], color=tint(c, .45), lw=.8, zorder=1)
    ax_d.scatter([a_], [i], s=18, color=c, edgecolor='white', lw=.4, zorder=3)
    ax_d.scatter([b_], [i], s=14, facecolor='white', edgecolor=c, lw=1.0, zorder=3)
alld = [v for m in D_MODELS for v in d_tab[m].values()]
d_lo = np.floor(min(alld) * 10) / 10
ax_d.set(xlim=(d_lo - .02, 1.0), ylim=(5.6, -1.1))
ax_d.set_yticks(range(6), [nice(m) for m in D_MODELS])
for t_, mdl in zip(ax_d.get_yticklabels(), D_MODELS):
    t_.set_color(ROLE_INK[role(mdl)])
    if mdl == OURS:
        t_.set_fontweight('bold')
dtk = np.round(np.arange(d_lo, 1.0 + 1e-9, .1), 1)
ax_d.set_xticks(dtk, [f'{t:g}' if round(t * 10) % 2 == 0 else '' for t in dtk])
V.clean(ax_d)
ax_d.tick_params(axis='y', length=0)
ax_d.set_xlabel('Norman unseen doubles')
ax_d.scatter([d_lo], [-.9], s=14, color=GREY2, edgecolor='white', lw=.4, clip_on=False)
_t1 = ax_d.text(d_lo + .015, -.9, 'Pearson Δ', ha='left', va='center', color=GREY2, fontsize=FS_TICK)
ax_d.scatter([d_lo + .25], [-.9], s=12, facecolor='white', edgecolor=GREY2, lw=1.0, clip_on=False)
ax_d.text(d_lo + .265, -.9, 'top20', ha='left', va='center', color=GREY2, fontsize=FS_TICK)

cv.letter(1.5, 3.2, 'a')                        # baseline level with the protocol headers
cv.letter(1.5, 77.0, 'b')
cv.letter(1.5, 132.0, 'c')
cv.letter(84.0, 132.0, 'd')
n_text = V.check_layout(cv.fig)
out = V.save(cv.fig, STEM)

PROV = dict(
    figure=STEM, inherits='editorial_figures/build_fig6_v8.py, TabPFN-2 arm removed', text_items=n_text, **out,
    inputs={str(p): V.sha(p) for p in (CSV_C, CSV_D, UNSEEN)},
    library_runtime=dict(marsilea=ma.__version__, board=type(h).__name__, board_axes=len(board),
                         plotters=['Heatmap', 'Chunk', 'Colors', 'Numbers'], rank_bins=[b for b, _ in RANK_BINS]),
    panel_a=dict(rows=[nice(c) for c in ROWS], columns=39, cis_trans_rank1=n_rank1, best_mean_rank=nice(best_mean_rank), arm='AnchorBoost_Linear (NumPy/SciPy only)',
                 cis_trans_misses={'|'.join(k): r for k, r in ours_rank.items() if r != 1},
                 mean_rank={nice(c): round(mean_rank[c], 3) for c in ROWS}),
    panel_b=dict(protocol=U['protocol'], intervals=U['confidence_intervals'],
                 coverage={d: dict(seen=cov[d]['seen'], unseen=cov[d]['unseen'], all=cov[d]['all_targets'])
                           for d in ZS},
                 values={'|'.join(k[:2]) + '|' + ('cis-trans basis' if k[2] == OURS else nice(k[2])) + '|' + k[3]: dict(mean=v[0], ci95=v[1])
                         for k, v in tr.items()},
                 unseen_ci_above_state=UNSEEN_CI_ABOVE_STATE, linear_minus_tabpfn_unseen_pearson=LINEAR_MINUS_TABPFN_UNSEEN),
    panel_c=comp, panel_d={nice(m): d_tab[m] for m in D_MODELS},
)
V.write_provenance(V.HERE / f'{STEM}_provenance.json', PROV)
print('ok', n_text, json.dumps(PROV['panel_a']['cis_trans_misses']))
