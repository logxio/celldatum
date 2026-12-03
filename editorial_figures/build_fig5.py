"""Rebuild Fig. 5 from bundled measured inputs."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import marsilea as ma
import marsilea.plotter as mp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editorial_style as V
from editorial_style import (MIDNIGHT, PORCELAIN, IRIS, PLUM, TERRA, CHAMP, CHAMP_INK, PEWTER, CHAR, PAPERW, FS, FS_TICK,
                      FS_T, tint)

P2 = V.PHASE2
SRC = dict(null=P2 / 'sciplex2A_null_summary.csv', by_drug=P2 / 'sciplex2B_by_drug.csv',
           means=P2 / 'sciplex2B_method_means.csv', named=P2 / 'sciplex2B_named_pathway_high_dose.csv',
           dose_rows=P2 / 'sciplex2B_dose_rows.csv', bench=P2 / 'generative_3models_benchmark.csv',
           win=P2 / 'generative_3models_winrates.csv', card=P2 / 'public_models_certification_scorecard.csv',
           card_md=P2 / 'public_models_certification_scorecard.md',
           diag=P2 / 'adamson_control_bias_diagnosis.json')
STEM = 'fig5'
NAIVE = ['naive+poisson', 'naive+nb', 'naive+multinomial']
COL = {'expm1+round': tint(CHAMP, .5), 'naive+poisson': CHAMP, 'naive+nb': PLUM, 'naive+multinomial': TERRA,
       'celldatum': MIDNIGHT, 'celldatum_mean': MIDNIGHT, 'celldatum_rank': PORCELAIN, 'real_fit_half': IRIS}
INK = {**COL, 'expm1+round': CHAMP_INK, 'naive+poisson': CHAMP_INK}
NAME = {'expm1+round': 'expm1', 'naive+poisson': 'Poisson', 'naive+nb': 'NB', 'naive+multinomial': 'Multinomial',
        'celldatum': 'CellDatum'}
GEN = ['scgen', 'pca_cfm', 'latent_ddpm']
GNAME = {'scgen': 'scGen', 'pca_cfm': 'PCA-CFM', 'latent_ddpm': 'Latent-DDPM'}
r3 = lambda v: round(float(v), 3)
r1 = lambda v: round(float(v), 1)
FS_GEN = 7.2                                   # generator column labels, kept on one line

# ================================================================ a: sci-Plex2 chemical screen
nul = pd.read_csv(SRC['null']).set_index('method')
assert (nul.seeds == 16).all()
NULL_ORDER = ['expm1+round', 'naive+nb', 'naive+poisson', 'naive+multinomial', 'celldatum']
FD = {m: (float(nul.loc[m, 'false_deg_mean']), float(nul.loc[m, 'false_deg_sd'])) for m in NULL_ORDER}
assert [r1(FD[m][0]) for m in NULL_ORDER] == [1812.2, 1861.2, 1834.6, 768.2, 0.2]
assert FD['celldatum'] == (float(nul.loc['real_template_vs_reference', 'false_deg_mean']),
                           float(nul.loc['real_template_vs_reference', 'false_deg_sd']))
assert FD['celldatum'][0] == .1875 and round(FD['celldatum'][1], 4) == .4031
assert all(nul.loc['celldatum', k] == 0 for k in ('hallmark_fp_mean', 'reactome_fp_mean', 'gobp_fp_mean'))

bd = pd.read_csv(SRC['by_drug'])
DRUGS = ['Dexamethasone', 'SAHA', 'Nutlin-3a', 'BMS-345541']
ED = bd.pivot(index='compound', columns='method', values='energy').loc[DRUGS]
assert [r3(ED.loc[d, 'celldatum']) for d in DRUGS] == [.399, .674, 1.064, 2.817]
mm = pd.read_csv(SRC['means']).set_index('method')
EDM = mm.energy_mean
assert [r3(EDM[m]) for m in ('celldatum', 'naive+multinomial', 'naive+poisson', 'naive+nb')] == [1.239, 2.290, 4.050, 5.065]
F1 = mm.deg_f1_mean
assert [r3(F1[m]) for m in ('celldatum', 'naive+multinomial', 'naive+poisson', 'naive+nb', 'real_fit_half')] == \
    [.661, .581, .455, .440, .735]
CEIL = round(100 * F1['celldatum'] / F1['real_fit_half'], 1)
assert CEIL == 89.9
dr = pd.read_csv(SRC['dose_rows'])
assert len(dr[dr.method == 'celldatum']) == 84 and dr.compound.nunique() == 4
assert dr[dr.method == 'celldatum'].groupby(['compound', 'dose']).ngroups == 28
nut = dr[(dr.compound == 'Nutlin') & (dr.dose >= 10) & (dr.method == 'celldatum')]
P53_HIT, P53_TRUTH = int((nut.named_in_truth & nut.named_in_pred).sum()), int(nut.named_in_truth.sum())
assert (P53_HIT, P53_TRUTH) == (9, 9) and set(nut.named_pathway) == {'p53 Pathway'}
nm = pd.read_csv(SRC['named']).set_index(['compound', 'method'])
assert nm.loc[('Nutlin', 'celldatum'), 'named_in_truth'] == 9

# ================================================================ b: generators
bm = pd.read_csv(SRC['bench'])
def B(ds, model, scen, path, col):
    r = bm[(bm.dataset == ds) & (bm.model == model) & (bm.scenario == scen) & (bm.path == path)]
    assert len(r) == 1, (ds, model, scen, path)
    return float(r[col].iloc[0])
VIA = 'heldout_viable_depth1500'
BENCH = [('sciplex', g) for g in GEN] + [('adamson', g) for g in GEN]
assert {B('sciplex', g, VIA, 'celldatum_mean', 'conditions') for g in GEN} == {23}
assert {B('sciplex', g, 'heldout', 'celldatum_mean', 'conditions') for g in GEN} == {28}
assert {B('adamson', g, VIA, 'celldatum_mean', 'conditions') for g in GEN} == {30}
EDG = {(d, g): {p: B(d, g, VIA, p, 'energy_mean') for p in NAIVE + ['celldatum_mean']} for d, g in BENCH}
ED28 = {g: B('sciplex', g, 'heldout', 'celldatum_mean', 'energy_mean') for g in GEN}
assert [(r3(EDG[k]['celldatum_mean']), r3(EDG[k]['naive+multinomial'])) for k in BENCH] == \
    [(1.332, 2.345), (1.211, 1.779), (1.947, 3.085), (1.247, 1.266), (1.093, 1.179), (1.197, 1.398)]
W1 = {k: {p: B(*k, VIA, p, 'wasserstein_mean') for p in NAIVE + ['celldatum_mean']} for k in BENCH}
W1_WON = sum(W1[k]['celldatum_mean'] < min(W1[k][p] for p in NAIVE) for k in BENCH)
ED_WON = sum(EDG[k]['celldatum_mean'] < min(EDG[k][p] for p in NAIVE) for k in BENCH)
assert W1_WON == 6 and ED_WON == 6
wr = pd.read_csv(SRC['win'])
def WIN(d, g, metric='energy'):
    r = wr[(wr.dataset == d) & (wr.model == g) & (wr.scenario == VIA) & (wr.path == 'celldatum_mean')
           & wr.baseline.isin(NAIVE) & (wr.metric == metric)]
    assert len(r) == 3
    return float(r.win_rate.min())
WINS = {k: WIN(*k) for k in BENCH}
sp_w = [WINS[('sciplex', g)] for g in GEN]
assert round(100 * min(sp_w), 1) == 78.3 and max(sp_w) == 1.0

PC = {d: (B(d, 'latent_ddpm', 'heldout', 'celldatum_mean', 'cell_pc_corr_mean'),
          B(d, 'latent_ddpm', 'heldout', 'celldatum_rank', 'cell_pc_corr_mean')) for d in ('sciplex', 'adamson')}
assert [r3(v) for v in PC['sciplex'] + PC['adamson']] == [.259, .772, .249, .902]
assert all(B(d, 'latent_ddpm', 'heldout', 'celldatum_rank', c) == 0
           for d in ('sciplex', 'adamson') for c in ('row_l1_mean', 'col_l1_mean'))
DPATH = ['naive+nb', 'naive+multinomial', 'celldatum_mean', 'celldatum_rank']
DIR = {g: {p: B('sciplex', g, VIA, p, 'dir_deg_f1_mean') for p in DPATH} for g in ('pca_cfm', 'latent_ddpm')}
assert [r3(DIR['pca_cfm'][p]) for p in ('celldatum_mean', 'naive+multinomial', 'naive+nb')] == [.511, .438, .330]
assert r3(DIR['pca_cfm']['celldatum_rank']) == .502
assert [r3(DIR['latent_ddpm'][p]) for p in ('celldatum_rank', 'celldatum_mean', 'naive+multinomial', 'naive+nb')] == \
    [.470, .476, .403, .308]

NUL = {g: {p: B('sciplex', g, '__null_model__', p, 'false_deg_mean') for p in NAIVE + ['celldatum_mean']} for g in GEN}
nv = [NUL[g][p] for g in GEN for p in NAIVE]
assert round(min(nv)) == 1236 and round(max(nv)) == 1889
assert [r1(NUL[g]['celldatum_mean']) for g in ('scgen', 'pca_cfm', 'latent_ddpm')] == [1.0, 1.8, 8.2]

# ================================================================ c: certify scorecard
card = pd.read_csv(SRC['card'])
assert 'celldatum certify' in SRC['card_md'].read_text()
PUB = [('scGPT', 'scGPT'), ('GEARS', 'GEARS'), ('additive baseline', 'Additive'), ('LPM (self, lambda 1)', 'LPM'),
       ('multi-anchor additive', 'Multi-\npred.'), ('four-anchor predictor', 'Four-\npred.')]
GFULL = {'scgen': 'scGen (VAE latent arithmetic)', 'pca_cfm': 'PCA-CFM (CellFlow architecture)',
         'latent_ddpm': 'Latent-DDPM (Squidiff architecture)'}
GSHORT = {'scgen': 'scGen', 'pca_cfm': 'PCA-CFM', 'latent_ddpm': 'L-DDPM'}
COLS = [('Norman2019_K562_double', m, s) for m, s in PUB] + \
       [(d, GFULL[g], GSHORT[g]) for d in ('sciPlex2_A549_chemical', 'Adamson2016_UPR_genetic') for g in GEN]
ROWS = ['raw_continuous', 'naive_poisson', 'naive_nb', 'celldatum_mean', 'celldatum_rank']
RNAME = ['Raw', 'Poisson', 'NB', 'CellDatum', 'CellDatum +rank']
card = card.set_index(['dataset', 'model', 'path'])
# Archived summary badges used medians. Re-evaluate real certificate blocks, never that badge.
THRESHOLDS = dict(max_jensen=.05, min_dispersion=.5, max_bridge_drift=.05, max_null_rate=.05)
from celldatum.certify import _distribution_gate
import celldatum
assert celldatum.__version__ == '0.2.0'
cert_files = sorted((P2 / 'scorecard_certs').glob('*.cert.json'))
assert len(cert_files) == len(card) == 54
STATE = np.full((5, 12), 2)  # 0 FAIL, 1 PASS, 2 n/a
CERT_REPLAY = {}
NULLR = {p: [np.nan] * 12 for p in ('celldatum_mean', 'celldatum_rank')}
DOSE_CELLS = []
for j, (d, m, _) in enumerate(COLS):
    for i, p in enumerate(ROWS):
        if (d, m, p) not in card.index:
            continue
        row = card.loc[(d, m, p)]
        stem = '__'.join((row['family'], d, m, p)).replace(' ', '_')
        cert_path = P2 / 'scorecard_certs' / (stem + '.cert.json')
        cert = json.loads(cert_path.read_text())
        assert V.sha(cert_path) == row['cert_sha256'], cert_path
        gates = cert['gates']
        blocks = cert['blocks']
        integer_ok = gates['non_integer']['passed'] is True
        distribution = (_distribution_gate(blocks, THRESHOLDS['max_jensen'],
                        THRESHOLDS['min_dispersion'], THRESHOLDS['max_bridge_drift'])
                        if integer_ok else dict(passed=None, failing_blocks=[]))
        null_blocks = [r for r in blocks if r.get('null') and r.get('null_rate') is not None]
        null_rate = float(np.mean([r['null_rate'] for r in null_blocks])) if null_blocks else None
        null_ok = null_rate is None or null_rate <= THRESHOLDS['max_null_rate']
        other_ok = all(v['passed'] is not False for k, v in gates.items()
                       if k not in ('jensen_and_dispersion', 'null_fdr', 'null_fp_burden'))
        passed = integer_ok and other_ok and distribution['passed'] and null_ok
        STATE[i, j] = int(passed)
        failed_blocks = [r for r in blocks if r['label'] in distribution['failing_blocks']]
        if p in NULLR:
            assert null_rate is not None
            NULLR[p][j] = null_rate
        if p.startswith('celldatum') and failed_blocks:
            DOSE_CELLS.append((i, j))
        CERT_REPLAY[f'{d}/{m}/{p}'] = dict(file=str(cert_path), sha256=V.sha(cert_path),
            archived_badge=cert['badge'], passed=bool(passed), distribution=distribution,
            null_rate=null_rate, null_passed=null_ok, failing_block_diagnostics=failed_blocks,
            reference_supplied=bool(cert['protocol'].get('ref_path')))
COUNT = [f'{(s == 1).sum()}/{(s != 2).sum()}' for s in STATE]
assert COUNT == ['0/12', '0/12', '0/12', '10/12', '1/6']
assert list(STATE[4, :6]) == [2] * 6
assert list(STATE[3]) == [1] * 7 + [0, 0] + [1] * 3
assert list(STATE[4, 6:]) == [0, 0, 0, 0, 1, 0]
assert DOSE_CELLS == [(4, 6), (3, 7), (4, 7), (3, 8), (4, 8)]
for j, expected in ((7, .0595), (8, .0514)):
    result = CERT_REPLAY[f'{COLS[j][0]}/{COLS[j][1]}/celldatum_mean']
    assert result['distribution']['failing_blocks'] == ['SAHA_50']
    assert round(abs(result['failing_block_diagnostics'][0]['jensen_delta']), 4) == expected
diag = json.loads(SRC['diag'].read_text())
DG = {r['model']: r for r in diag['records']}
ad = lambda g, p: DG[g]['paths'][p]
DIAG = {g: tuple((ad(g, p)['empty_de_rate'], ad(g, p)['badge']) for p in ('celldatum_mean', 'celldatum_rank'))
        for g in ('scgen', 'latent_ddpm', 'pca_cfm')}
assert DIAG['scgen'][0] == (.041, 'PASS') and DIAG['scgen'][1][0] == .072 and DIAG['scgen'][1][1] != 'PASS'
assert DIAG['latent_ddpm'][0] == (.0475, 'PASS') and DIAG['latent_ddpm'][1][0] == .0825 and DIAG['latent_ddpm'][1][1] != 'PASS'
assert DIAG['pca_cfm'] == ((.0015, 'PASS'), (.006, 'PASS'))
DRIFT_R = [ad(g, 'celldatum_rank')['input_output_mean_delta_correlation'] for g in ('scgen', 'latent_ddpm')]
assert [round(r, 4) for r in DRIFT_R] == [.9517, .9589] and f'{min(DRIFT_R):.2f}' == '0.95'
assert all(v <= .05 for v in NULLR['celldatum_mean'])
assert NULLR['celldatum_mean'][9] == .041 and NULLR['celldatum_mean'][11] == .0475
DRIFT_CELLS = [(4, 9), (4, 11)]
assert STATE[3, 9] == 1 and STATE[3, 11] == 1 and all(STATE[i, j] == 0 for i, j in DRIFT_CELLS)


# ================================================================ canvas (166 mm, printed 1:1)
H = 146.0
cv = V.Canvas(h=H)
T = cv.text
MK = dict(edgecolor='white', lw=.4)
GREY2 = '#4F555E'                              # secondary labels, one step deeper than pewter for print


def mark(ax, x, y, p, s=16, z=3):
    """Emitter glyph: CellDatum is a diamond, naive emitters are circles."""
    m = 'D' if p in ('celldatum', 'celldatum_mean') else 'o'
    ax.scatter([x], [y], s=s + (6 if m == 'D' else 0), marker=m, color=COL[p], zorder=z, **MK)


def dumbbell(ax, y, v, cd):
    best = min(v[p] for p in NAIVE)
    ax.plot([v[cd], best], [y, y], color=tint(PORCELAIN, .8), lw=2.4, zorder=1, solid_capstyle='round')
    for p in NAIVE:
        mark(ax, v[p], y, p)
    mark(ax, v[cd], y, cd, z=4)


def rows(ax):
    V.clean(ax)
    ax.tick_params(axis="y", length=0)


# ---------------------------------------------------------------- a left: DMSO null
AY, AH = 7.0, 27.0
ax = cv.ax(21.0, AY, 30.0, AH)
for i, m in enumerate(NULL_ORDER):
    mu, sd = FD[m]
    ax.barh(i, mu, height=.62, color=COL[m], lw=0, zorder=2)
    if m == 'expm1+round':
        ax.barh(i, mu, height=.62, fill=False, edgecolor=CHAMP, lw=.6, zorder=3)
    if m != 'celldatum' and sd > 0:
        ax.plot([mu - sd, mu + sd], [i, i], color=CHAR, lw=.75, zorder=4)
ax.text(60, 4, f"{FD['celldatum'][0]:.2f}", ha='left', va='center', fontsize=FS_T, color=MIDNIGHT, fontweight='bold')
ax.set(xlim=(0, 2400), ylim=(4.55, -.55))
ax.set_yticks(range(5), [NAME[m] for m in NULL_ORDER])
for t, m in zip(ax.get_yticklabels(), NULL_ORDER):
    t.set_color(INK[m])
    t.set_fontweight('bold' if m == 'celldatum' else 'normal')
ax.set_xticks([0, 2000], ['0', '2000'])
rows(ax)
ax.set_xlabel('DMSO-null DEGs')

# ---------------------------------------------------------------- a middle: per-drug energy
ax = cv.ax(76.0, AY, 32.0, AH)
ys = [0, 1, 2, 3, 4.3]
for y, d in zip(ys, DRUGS + ['mean']):
    v = {p: (ED.loc[d, p] if d != 'mean' else EDM[p]) for p in NAIVE + ['celldatum', 'real_fit_half']}
    dumbbell(ax, y, v, 'celldatum')
    ax.scatter([v['real_fit_half']], [y], s=13, marker='^', color=IRIS, edgecolor='white', lw=.3, zorder=3)
ax.set(xlim=(0, 6.0), ylim=(4.85, -.6))
ax.set_yticks(ys, ['Dexamethasone', 'SAHA', 'Nutlin-3a', 'BMS-345541', 'Mean'])
ax.get_yticklabels()[-1].set_fontweight('bold')
ax.set_xticks([0, 3, 6], ['0', '3', '6'])
rows(ax)
ax.set_xlabel('Energy')

# ---------------------------------------------------------------- a right: DEG F1
ax = cv.ax(128.0, AY, 34.0, AH)
F1_ORDER = ['naive+nb', 'naive+poisson', 'naive+multinomial', 'celldatum']
for i, p in enumerate(F1_ORDER):
    ax.barh(i, F1[p], height=.62, color=COL[p], lw=0, zorder=2)
ax.axvline(F1['real_fit_half'], color=IRIS, lw=.8, ls=(0, (2.4, 1.4)), zorder=3)
ax.text(F1['real_fit_half'] - .015, -.95, 'ceiling', ha='right', va='center', fontsize=FS_TICK, color=IRIS)
ax.text(F1['real_fit_half'] + .015, 3, f'{CEIL:.1f}%', ha='left', va='center', fontsize=FS_T, color=MIDNIGHT,
        fontweight='bold')
ax.text(.02, -1.8, f'Nutlin-3a p53 {P53_HIT}/{P53_TRUTH}', ha='left', va='center', fontsize=FS, color=MIDNIGHT,
        fontweight='bold')
ax.set(xlim=(0, .9), ylim=(3.55, -2.3))
ax.set_yticks([3], [NAME['celldatum']])
ax.get_yticklabels()[0].set_color(MIDNIGHT)
ax.get_yticklabels()[0].set_fontweight('bold')
ax.set_xticks([0, .4, .8], ['0', '', '0.8'])
rows(ax)
ax.set_xlabel('DEG F1')

# ---------------------------------------------------------------- b: generators share one row axis
BY, BH = 59.0, 22.0
GY = range(3)
ax1 = cv.ax(24.0, BY, 28.0, BH)
ax2 = cv.ax(57.0, BY, 26.0, BH)
for axg, dset, title in ((ax1, 'sciplex', 'sci-Plex2'), (ax2, 'adamson', 'Adamson')):
    allv = []
    for y, g in zip(GY, GEN):
        v = EDG[(dset, g)]
        dumbbell(axg, y, v, 'celldatum_mean')
        allv += list(v.values())
    lo_, hi_ = min(allv), max(allv)
    pad = (hi_ - lo_) * .08
    axg.set(xlim=(lo_ - pad, hi_ + pad), ylim=(2.5, -.6))
    tk = [t for t in MaxNLocator(nbins=3).tick_values(lo_, hi_) if lo_ - pad <= t <= hi_ + pad]
    axg.set_xticks(tk, [f'{t:g}' for t in tk])
    axg.set_title(title, fontsize=FS, color=GREY2, pad=2.0)
    rows(axg)
ax1.set_yticks(list(GY), [GNAME[g] for g in GEN])
ax2.set_yticks([])
ax1.set(xlim=(0, ax1.get_xlim()[1]))
ax1.set_xticks([0, 3, 6], ['0', '3', '6'])
T((24.0 + 83.0) / 2, BY + BH + 6.2, 'Energy', ha='center', va='center')

ax3 = cv.ax(91.0, BY, 30.0, BH)
for y, g in zip(GY, GEN):
    dumbbell(ax3, y, NUL[g], 'celldatum_mean')
ax3.set(xscale='log', xlim=(.45, 4000), ylim=(2.5, -.6))
ax3.set_xticks([1, 100], ['1', '100'])
ax3.minorticks_off()
ax3.set_yticks([])
rows(ax3)
ax3.set_title('null', fontsize=FS, color=GREY2, pad=2.0)
ax3.set_xlabel('false DEGs')

ax4 = cv.ax(141.0, BY + 3.0, 21.0, BH - 6.0)
for y, d in enumerate(('sciplex', 'adamson')):
    lo, hi = PC[d]
    ax4.annotate('', xy=(hi - .03, y), xytext=(lo + .03, y),
                 arrowprops=dict(arrowstyle='-|>', color=tint(PORCELAIN, .7), lw=1.1, mutation_scale=6), zorder=1)
    ax4.scatter([lo], [y], s=20, marker='D', color=MIDNIGHT, edgecolor='white', lw=.4, zorder=3)
    ax4.scatter([hi], [y], s=20, marker='s', color=PORCELAIN, edgecolor='white', lw=.4, zorder=3)
ax4.set(xlim=(0, 1.05), ylim=(1.6, -.6))
ax4.set_yticks([0, 1], ['sci-Plex2', 'Adamson'])
ax4.set_xticks([0, 1], ['0', '1'])
rows(ax4)
ax4.set_title('coupling', fontsize=FS, color=GREY2, pad=2.0)
ax4.set_xlabel('cell-PC r')

# ---------------------------------------------------------------- c: certify scorecard (marsilea)
before = set(cv.fig.axes)
FILL = ListedColormap([tint(TERRA, .35), tint(PORCELAIN, .5), PAPERW])
h = ma.Heatmap(STATE.astype(float), cmap=FILL, vmin=-.5, vmax=2.5, linewidth=1.0, linecolor='white', legend=False,
               width=5.0, height=1.5)
TRK = [0.0 if np.isnan(v) else v for v in NULLR['celldatum_mean']]
h.add_top(mp.Numbers(TRK, color=[MIDNIGHT] * 12, show_value=False, width=.55), size=.82, pad=.08)
GROUPS = [('Norman', 0, 6), ('sci-Plex2', 6, 9), ('Adamson', 9, 12)]
h.cut_cols([6, 9], spacing=.02)               # real gutters between the three datasets
h.render(figure=cv.fig)
cv.fig.set_size_inches(V.W * V.MM, H * V.MM)
board = [a for a in cv.fig.axes if a not in before]
CX, CY, CW, CH = 23.5, 101.0, 132.0, 31.0
cv.relocate(board, CX, CY, CW, CH)
mains = sorted(h.get_main_ax(), key=lambda a: a.get_position().x0)
assert len(mains) == 3
# generator columns get more width than Norman so every abbreviation prints on one line with a clear gap
COLW, GUT = [10.0, 11.4, 11.4], 2.4               # mm per column in Norman, sci-Plex2, Adamson; gutter
_tops = sorted([a for a in board if a.get_position().y0 > mains[0].get_position().y1 + 1e-4],
               key=lambda a: a.get_position().x0)
gx_ = CX
for a, t_, (_, j0, j1), cw_ in zip(mains, _tops, GROUPS, COLW):
    for ax_ in (a, t_):
        b_ = ax_.get_position()
        ax_.set_position([gx_ / V.W, b_.y0, cw_ * (j1 - j0) / V.W, b_.height])
    gx_ += cw_ * (j1 - j0) + GUT
fig_to_mm = lambda bx: (bx.x0 * V.W, (1 - bx.y1) * H, bx.width * V.W, bx.height * H)
XL, CWJ = [], []                               # left edge and width of every column, mm
for a, (_, j0, j1) in zip(mains, GROUPS):
    gx, _, gw, _ = fig_to_mm(a.get_position())
    XL += [gx + k * gw / (j1 - j0) for k in range(j1 - j0)]
    CWJ += [gw / (j1 - j0)] * (j1 - j0)
XC = [x + w / 2 for x, w in zip(XL, CWJ)]
mx, my, _, mh_ = fig_to_mm(mains[0].get_position())
mw = XL[-1] + CWJ[-1] - mx
rh_ = mh_ / 5
top_y1 = mains[0].get_position().y1
tracks = [a for a in board if a.get_position().y0 > top_y1 + 1e-4]
assert len(tracks) == 3
VMAX = .095
for a in tracks:
    a.set_ylim(0, VMAX)
    a.axis('off')
track = tracks
tx, ty, tw, th = fig_to_mm(tracks[0].get_position())
yv = lambda v: ty + th * (1 - v / VMAX)
SX0, SX1 = XL[6] - 1.2, mx + mw              # mini axis spans the sci-Plex2 and Adamson generator columns
cv.c.plot([SX0, SX1], [yv(0)] * 2, color=PEWTER, lw=.45, zorder=24)
cv.c.plot([SX0, SX1], [yv(.05)] * 2, color=PEWTER, lw=.5, ls=(0, (2.0, 1.4)), zorder=26)
cv.c.plot([SX1, SX1], [yv(0), yv(.05)], color=PEWTER, lw=.45, zorder=24)
for v, s_ in ((0, '0%'), (.05, '5%')):
    cv.c.plot([SX1, SX1 + .8], [yv(v)] * 2, color=PEWTER, lw=.45, zorder=24)
    T(SX1 + 1.2, yv(v), s_, ha='left', va='center', fontsize=FS_TICK, color=GREY2)
for j, v in enumerate(NULLR['celldatum_rank']):
    if np.isfinite(v):
        cv.c.scatter([XC[j]], [yv(v)], s=10, marker='s', color=PORCELAIN, edgecolor='white', lw=.3,
                     zorder=27)
T(mx - 1.4, ty + th / 2, 'Null FP', ha='right', va='center', fontsize=FS_TICK, color=GREY2)
# series key for the strip, in the empty Norman span directly left of the axis
KX = XL[6] - 4.6
T(KX, yv(.05), '+rank', ha='right', va='center', fontsize=FS_TICK, color=V.PORC_INK)
cv.c.scatter([KX + 1.2], [yv(.05)], s=10, marker='s', color=PORCELAIN, edgecolor='white', lw=.3, zorder=27)
T(KX, yv(.012), 'CellDatum', ha='right', va='center', fontsize=FS_TICK, color=MIDNIGHT)
cv.c.add_patch(Rectangle((KX + .55, yv(.012) - .6), 1.3, 1.2, facecolor=MIDNIGHT, lw=0, zorder=27))
for i in range(5):
    T(mx - 1.4, my + (i + .5) * rh_, RNAME[i], ha='right', va='center', fontsize=FS,
      color=MIDNIGHT if i >= 3 else CHAR, fontweight='bold' if i >= 3 else 'normal')
    T(mx + mw + 1.2, my + (i + .5) * rh_, COUNT[i], ha='left', va='center', fontsize=FS,
      color=MIDNIGHT if i >= 3 else TERRA, fontweight='bold' if i >= 3 else 'normal')
for i in range(5):
    for j in range(12):
        x, y = XC[j], my + (i + .5) * rh_
        if STATE[i, j] == 1:
            cv.c.scatter([x], [y], s=9, marker='o', color=MIDNIGHT, lw=0, zorder=26)
        elif STATE[i, j] == 0:
            cv.c.scatter([x], [y], s=9, marker='x', color=PLUM if (i, j) in DRIFT_CELLS else CHAMP_INK if (i, j) in DOSE_CELLS else TERRA, lw=.8, zorder=26)
for i, j in DOSE_CELLS:
    cv.c.add_patch(Rectangle((XL[j] + .25, my + i * rh_ + .25), CWJ[j] - .5, rh_ - .5,
                             facecolor=tint(CHAMP, .2), edgecolor=CHAMP_INK, lw=.8, zorder=25.5))
for i, j in DRIFT_CELLS:
    cv.c.add_patch(Rectangle((XL[j] + .25, my + i * rh_ + .25), CWJ[j] - .5, rh_ - .5, fill=False,
                             edgecolor=PLUM, lw=1.0, zorder=27))
for j, (_, _, s_) in enumerate(COLS):            # column names; every generator abbreviation stays on one line
    T(XC[j], my + mh_ + 1.0, s_, ha='center', va='top', fontsize=FS_GEN, linespacing=1.05)
for lab, j0, j1 in GROUPS:
    T((XL[j0] + XL[j1 - 1] + CWJ[j1 - 1]) / 2, ty - 1.4, lab, ha='center', va='bottom', fontsize=FS, color=GREY2)
# badge key, one line under the board
KY = H - 3.2
cv.c.scatter([mx + .8], [KY], s=9, marker='o', color=MIDNIGHT, lw=0)
T(mx + 2.0, KY, 'PASS', ha='left', va='center', fontsize=FS_TICK, color=MIDNIGHT)
cv.c.scatter([mx + 13.0], [KY], s=9, marker='x', color=TERRA, lw=.8)
T(mx + 14.2, KY, 'FAIL', ha='left', va='center', fontsize=FS_TICK, color=TERRA)
cv.c.add_patch(Rectangle((mx + 24.6, KY - .9), 1.8, 1.8, fill=False, edgecolor=PLUM, lw=1.0))
T(mx + 27.2, KY, 'drift', ha='left', va='center', fontsize=FS_TICK, color=PLUM)

cv.c.add_patch(Rectangle((mx + 36.0, KY - .9), 1.8, 1.8, facecolor=tint(CHAMP, .2), edgecolor=CHAMP_INK, lw=.8))
T(mx + 38.5, KY, 'dose Jensen', ha='left', va='center', fontsize=FS_TICK, color=CHAMP_INK)

# ---------------------------------------------------------------- shared operator key for a and b
LY = 48.6
cv.fig.canvas.draw()
_rend = cv.fig.canvas.get_renderer()
def key_item(x, glyph, label, color):
    """Draw one glyph + label at x (mm), return the x where the next item starts."""
    if glyph == 'seg':
        cv.c.plot([x, x + 4.0], [LY, LY], color=tint(PORCELAIN, .8), lw=2.4, solid_capstyle='round', zorder=26)
        gx = x + 5.2
    elif glyph == 'bar':
        cv.c.add_patch(Rectangle((x, LY - .9), 3.0, 1.8, facecolor=tint(CHAMP, .5), edgecolor=CHAMP, lw=.6, zorder=26))
        gx = x + 4.2
    else:
        m, c, sz = glyph
        cv.c.scatter([x + 1.0], [LY], s=sz, marker=m, color=c, edgecolor='white', lw=.4, zorder=26)
        gx = x + 2.6
    t = T(gx, LY, label, ha='left', va='center', fontsize=FS_TICK, color=color,
          fontweight='bold' if label == 'CellDatum' else 'normal')
    bb = t.get_window_extent(_rend)
    return gx + bb.width / cv.fig.dpi * 25.4 + 3.4
kx = 9.0
_n0 = {k: len(getattr(cv.c, k)) for k in ('texts', 'lines', 'patches', 'collections')}
for glyph, label, color in ((('D', MIDNIGHT, 22), 'CellDatum', MIDNIGHT), (('o', TERRA, 16), 'Multinomial', TERRA),
                            (('o', CHAMP, 16), 'Poisson', CHAMP_INK), (('o', PLUM, 16), 'NB', PLUM),
                            ('bar', 'expm1', CHAMP_INK), ('seg', 'gap', V.PORC_INK),
                            (('^', IRIS, 13), 'ceiling', IRIS), (('s', PORCELAIN, 16), '+rank', V.PORC_INK)):
    kx = key_item(kx, glyph, label, color)
assert kx < V.W, kx
dx_ = (V.W - (kx - 3.4) - 9.0) / 2               # centre the key row on the figure
for t in cv.c.texts[_n0['texts']:]:
    t.set_x(t.get_position()[0] + dx_)
for ln in cv.c.lines[_n0['lines']:]:
    ln.set_xdata(np.asarray(ln.get_xdata()) + dx_)
for pt in cv.c.patches[_n0['patches']:]:
    pt.set_x(pt.get_x() + dx_)
for co in cv.c.collections[_n0['collections']:]:
    co.set_offsets(co.get_offsets() + [dx_, 0])

cv.letter(1.0, 1.5, 'a')
cv.letter(1.0, 52.0, 'b')
cv.letter(1.0, 94.0, 'c')
n_text = V.check_layout(cv.fig, skip=tuple(tracks))
out = V.save(cv.fig, STEM)
PROV = dict(
    figure=STEM, width_mm=V.W, height_mm=H, type_floor_pt=V.FLOOR, text_items=n_text, **out,
    inherits='v5_editorial_figures/build_edfig2_v5.py (data path and assertions unchanged)',
    inputs={k: str(p) for k, p in SRC.items()}, input_sha256={p.name: V.sha(p) for p in SRC.values()},
    library_runtime=dict(marsilea=ma.__version__, board=type(h).__name__, board_axes=len(board),
                         plotters=['Heatmap', 'Numbers'], col_groups=[g for g, _, _ in GROUPS]),
    panel_a=dict(null_false_deg_mean_sd={m: list(v) for m, v in FD.items()},
                 energy_by_drug=ED[NAIVE + ['celldatum', 'real_fit_half']].to_dict(orient='index'),
                 energy_mean={p: float(EDM[p]) for p in NAIVE + ['celldatum', 'real_fit_half']},
                 deg_f1={p: float(F1[p]) for p in NAIVE + ['celldatum', 'real_fit_half']},
                 pct_of_split_half=CEIL, nutlin_p53_high_dose=[P53_HIT, P53_TRUTH]),
    panel_b=dict(energy_viable={f'{d}/{g}': v for (d, g), v in EDG.items()},
                 energy_sciplex_all28_celldatum=ED28, min_energy_win_rate={f'{d}/{g}': v for (d, g), v in WINS.items()},
                 w1_won=W1_WON, latent_ddpm_cell_pc_corr_mean_rank=PC, dir_deg_f1_viable_sciplex=DIR,
                 generator_null_false_deg=NUL),
    panel_c=dict(columns=[f'{d}/{m}' for d, m, _ in COLS], rows=ROWS, state_0fail_1pass_2na=STATE.tolist(),
                 counts=dict(zip(ROWS, COUNT)), control_null_fp={p: [None if np.isnan(v) else v for v in vals] for p, vals in NULLR.items()}, drift_r=DRIFT_R, cert_files=len(cert_files),
                 adamson_control_null_fp={g: dict(mean=dict(zip(('rate', 'badge'), DIAG[g][0])),
                                                  rank=dict(zip(('rate', 'badge'), DIAG[g][1]))) for g in DIAG},
                 thresholds=THRESHOLDS, certificate_replay=CERT_REPLAY, dose_jensen_cells=DOSE_CELLS,
                 decoder_drift_cells=DRIFT_CELLS, label_note='Strict v0.2.0 every-block replay; archived median badges are not acceptance'))
V.write_provenance(V.HERE / f'{STEM}_provenance.json', PROV)
print('ok', n_text)
