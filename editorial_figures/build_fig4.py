"""Rebuild Fig. 4 from bundled measured inputs."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, gaussian_kde
from matplotlib.patches import Rectangle

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editorial_style as V
from editorial_style import (MIDNIGHT, PORCELAIN, IRIS, PLUM, TERRA, CHAMP, CHAMP_INK, PEWTER, CHAR, FS, FS_TICK, FS_T,
                      tint)

BIODEC = V.BIODEC
S43 = V.PAPER / 'additional_benchmarks'
SUMMARY = BIODEC / 'bio_decision_summary.json'
FREQ = BIODEC / 'null_pathway_seed_frequencies.csv'
MATCHED = BIODEC / 'adamson_matched_size_decisions.csv'
RANKPT = BIODEC / 'adamson_pathway_ranking.csv'
RANKM = BIODEC / 'adamson_hit_ranking_metrics.csv'
DENOM = V.PAPER / 'pathway_denominators' / 'adamson_pathway_f1_denominators.csv'
PYDE = S43 / 'pydeseq2_benchmark_receipt.json'
STEM = 'fig4'
OPS = ['multinomial', 'poisson', 'nb', 'nb_dcdot_v2']
B_OF = {'multinomial': 'naive+multinomial', 'poisson': 'naive+poisson', 'nb': 'naive+nb',
        'nb_dcdot_v2': 'inverse_control_calibrated+nb_dcdot_v2'}
NAME = {'multinomial': 'Multinomial', 'poisson': 'Poisson', 'nb': 'NB', 'nb_dcdot_v2': 'CellDatum'}
COL = {'multinomial': TERRA, 'poisson': CHAMP, 'nb': PLUM, 'nb_dcdot_v2': MIDNIGHT}
INK = {**COL, 'poisson': CHAMP_INK}
LIBS = [('MSigDB_Hallmark_2020', 'Hallmark'), ('Reactome_2022', 'Reactome'), ('GO_Biological_Process_2023', 'GO-BP')]
SHORT = {'G2-M Checkpoint': 'G2-M', 'mTORC1 Signaling': 'mTORC1', 'Hypoxia': 'Hypoxia', 'Glycolysis': 'Glycolysis',
         'Cholesterol Homeostasis': 'Cholesterol', 'E2F Targets': 'E2F', 'Mitotic Spindle': 'Spindle',
         'Epithelial Mesenchymal Transition': 'EMT', 'Estrogen Response Early': 'Estrogen'}

# ---------------------------------------------------------------- a
fq = pd.read_csv(FREQ)
hm = fq[fq.library == 'MSigDB_Hallmark_2020']
assert (hm.seeds == 32).all()
rec = hm.pivot(index='pathway', columns='method', values='significant_seeds').reindex(columns=OPS).fillna(0).astype(int)
assert (rec['nb_dcdot_v2'] == 0).all()
rec = rec[rec[OPS[:3]].max(axis=1) >= 8].sort_values(['multinomial', 'poisson'], ascending=False)
assert list(rec.index[:3]) == ['G2-M Checkpoint', 'mTORC1 Signaling', 'Hypoxia']
assert list(rec.loc[rec.index[:3], 'multinomial']) == [32, 30, 27]
assert set(rec.index) == set(SHORT)
S = json.loads(SUMMARY.read_text())
A = S['experiment_A']
per_seed = pd.DataFrame(A['per_seed'])
for r in A['multiseed']:
    v = per_seed[(per_seed.method == r['method']) & (per_seed.library == r['library'])].false_pathways
    assert len(v) == 32 and abs(v.mean() - r['mean']) < 1e-12
pooled = pd.DataFrame(S['figure_arrays']['A_pooled_BH']['per_seed'])
pooled = pooled[pooled.scope == 's4b_exact_protocol'].groupby(['method', 'seed']).false_pathways.sum().reset_index()
lib_mean = {}
for k, n in LIBS:
    d = per_seed[per_seed.library == k]
    lib_mean[n] = {op: float(d[d.method == op].false_pathways.mean()) for op in OPS}
lib_mean['Pooled'] = {op: float(pooled[pooled.method == op].false_pathways.mean()) for op in OPS}
assert all(v['nb_dcdot_v2'] == 0 for v in lib_mean.values())

# ---------------------------------------------------------------- b: three denominators from the per-target table
mt = pd.read_csv(MATCHED)
mh = mt[mt.predictor == 'heldout_mean']
assert mh.target.nunique() == 84 and set(mh.true_cells) == {64} and set(mh.predicted_cells) == {64}


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def denominators(d, kind):
    """union: TP+FP+FN>0 (finite F1); all84: empty-set agreement scored 1; fixed: TP+FN>0 in the reference."""
    tp, fp, fn = d[f'{kind}_tp'], d[f'{kind}_fp'], d[f'{kind}_fn']
    f1 = d[f'{kind}_F1']
    assert (f1.isna() == ((tp + fp + fn) == 0)).all()
    return dict(union=float(f1.mean()), all84=float(f1.fillna(1.0).mean()),
                fixed=float(f1[(tp + fn) > 0].mean()), n_union=int(f1.notna().sum()),
                n_fixed=int(((tp + fn) > 0).sum()))


F1, DEN = {}, {}
hall = mh[mh.library == 'MSigDB_Hallmark_2020']
F1['DEG'] = {op: ci(hall[hall.method == B_OF[op]].DEG_F1) for op in OPS}
DEN['DEG'] = {op: denominators(hall[hall.method == B_OF[op]], 'DEG') for op in OPS}
for k, n in [LIBS[1], LIBS[2], LIBS[0]]:
    d = mh[mh.library == k]
    F1[n] = {op: ci(d[d.method == B_OF[op]].pathway_F1) for op in OPS}
    DEN[n] = {op: denominators(d[d.method == B_OF[op]], 'pathway') for op in OPS}
# always-silent predictor: F1 = 1 exactly where the measured reference set is empty (TP+FN == 0), else 0
SILENT = {}
for k, n in LIBS:
    d = mh[(mh.library == k) & (mh.method == B_OF['nb_dcdot_v2'])]
    assert len(d) == 84
    SILENT[n] = float(((d.pathway_tp + d.pathway_fn) == 0).mean())
assert [round(SILENT[n], 3) for n in ('Reactome', 'GO-BP', 'Hallmark')] == [.417, .429, .440]
fold = {m: F1[m]['nb_dcdot_v2'][0] / max(F1[m][op][0] for op in OPS[:3]) for m in F1}
assert [round(fold[m], 1) for m in ('DEG', 'Reactome', 'GO-BP', 'Hallmark')] == [2.0, 1.9, 2.0, 1.0]
# cross-check against the archived v5 denominator table (same three definitions)
dn = pd.read_csv(DENOM).set_index(['library', 'method', 'denominator']).macro_F1
LIBKEY = {'DEG': 'DEG', 'Reactome': 'Reactome_2022', 'GO-BP': 'GO_Biological_Process_2023',
          'Hallmark': 'MSigDB_Hallmark_2020'}
for m, dd in DEN.items():
    for op, r in dd.items():
        for mine, theirs in (('union', 'active_union'), ('all84', 'all_84_empty_exact'), ('fixed', 'positive_reference')):
            assert abs(r[mine] - dn[LIBKEY[m], B_OF[op], theirs]) < 1e-9, (m, op, mine)
FP = {n: {op: float(mh[(mh.library == k) & (mh.method == B_OF[op])].false_pathways.mean()) for op in OPS}
      for k, n in LIBS}
assert round(FP['Reactome']['multinomial'], 1) == 110.8 and round(FP['Reactome']['nb_dcdot_v2'], 1) == 15.3
assert round(FP['GO-BP']['poisson'], 1) == 30.6 and round(FP['GO-BP']['nb_dcdot_v2'], 1) == 10.8

# ---------------------------------------------------------------- c
rp = pd.read_csv(RANKPT)
rh = rp[rp.predictor == 'heldout_mean']
rm = pd.read_csv(RANKM)
rm = rm[rm.score == 'UPR_activation'].set_index(['predictor', 'method'])
RHO = {op: float(rm.loc[('heldout_mean', B_OF[op]), 'spearman_rho']) for op in OPS}
RHO_OR = float(rm.loc[('oracle_mean', B_OF['nb_dcdot_v2']), 'spearman_rho'])
for op in OPS:
    d = rh[rh.method == B_OF[op]]
    assert len(d) == 90 and abs(spearmanr(d.UPR_activation, d.true_UPR_activation)[0] - RHO[op]) < 1e-9, op
assert round(RHO['nb_dcdot_v2'], 3) == .884 and round(RHO_OR, 3) == .934 and round(RHO['nb'], 3) == .878

# ---------------------------------------------------------------- d: PyDESeq2 receipt
P = json.loads(PYDE.read_text())
assert P['status'] == 'complete'
assert P['null_execution']['versions']['pydeseq2'] == '0.7.0'
NULL_ORDER = [('multinomial', TERRA), ('poisson', CHAMP), ('nb', PLUM), ('calibrated_multinomial', tint(TERRA, .45)),
              ('calibrated_poisson', tint(CHAMP, .5)), ('calibrated_nb', tint(PLUM, .45)), ('celldatum', MIDNIGHT)]
NS = {r['method']: r for r in P['null_summary']}
assert set(NS) == {m for m, _ in NULL_ORDER} and all(r['seeds'] == 8 for r in NS.values())
for r in NS.values():
    per = [x['false_or_called_deg'] for x in P['null_results'] if x['method'] == r['method']]
    assert len(per) == 8 and abs(np.mean(per) - r['false_deg_mean']) < 1e-9 and [min(per), max(per)] == r['false_deg_range']
null_deg = {m: (NS[m]['false_deg_mean'], NS[m]['false_deg_range']) for m, _ in NULL_ORDER}
assert [round(null_deg[m][0], 2) for m in ('multinomial', 'poisson', 'nb')] == [458.12, 365.88, 376.12]
assert round(null_deg['celldatum'][0], 2) == .25
assert 0.8 < min(null_deg[m][0] for m in NS if m.startswith('calibrated')) and \
    max(null_deg[m][0] for m in NS if m.startswith('calibrated')) <= 1.5
DRUGS = ['Nutlin', 'SAHA', 'Dex']
PR = {(r['condition'], r['method']): r for r in P['perturbed_results']}
f1 = {(c, m): float(PR[c, m]['recovery']['f1']) for c in DRUGS
      for m in ('real_fit', 'celldatum_single_split', 'nb', 'celldatum_independent_templates')}
assert [round(f1[c, 'celldatum_single_split'], 3) for c in DRUGS] == [.643, .869, .691]
assert [round(f1[c, 'nb'], 3) for c in DRUGS] == [.578, .827, .574]
assert [round(f1[c, 'real_fit'], 3) for c in DRUGS] == [.700, .879, .717]
TV = {(r['condition'], r['method']): r for r in P['treated_only_empirical_variance']}
cv2 = {(c, m): float(TV[c, m]['paired_CV2_ratios']['median']) for c in DRUGS
       for m in ('real_fit', 'celldatum_single_split', 'celldatum_independent_templates')}
ss = [cv2[c, 'celldatum_single_split'] for c in DRUGS]
it = [cv2[c, 'celldatum_independent_templates'] for c in DRUGS]
assert .93 <= min(ss) and max(ss) <= 1.11 and .50 <= min(it) and max(it) <= .63

# ---------------------------------------------------------------- d: 16-split non-identity null and 5-seed recovery
S6 = V.DATA_ROOT / 'Supplementary_Table_6.csv'
S49 = V.PAPER / 'operator_ablation_exact'
P2A, P2B = S49 / 'pillar2_nonidentity_pydeseq2_null.csv', S49 / 'pillar2_perturbed_multiseed_pydeseq2.csv'
t6 = pd.read_csv(S6)
t6['section']=t6['section'].replace({'S6a_seven_operator_2000genes':'Pillar1_7Operator_Full2000','S6b_nonidentity_pydeseq2_null':'Pillar2a_NonIdentity_PyDESeq2_Null','S6c_perturbed_multiseed_pydeseq2':'Pillar2b_Perturbed_MultiSeed_PyDESeq2'})
t6['method_or_setting']=t6['method_or_setting'].replace({'celldatum_control_template':'celldatum_mean'})
num = lambda s: float(str(s).split()[0])
pair = lambda s: [float(x) for x in str(s).strip('[]').split(',')]
N2A = t6[t6.section == 'Pillar2a_NonIdentity_PyDESeq2_Null'].set_index('method_or_setting')
assert set(N2A.benchmark) == {'sciPlex2_DMSO_16splits_3way_disjoint_600cells'} and (N2A.n_units == 16).all()
split = pd.read_csv(P2A)
NULL16 = {}
for m, r in N2A.iterrows():
    v = split[split.method == m].n_deg
    assert len(v) == 16 and abs(v.mean() - num(r.primary_metric_1_value)) <= .005 + 1e-9, m   # table rounds to 2 dp
    assert v.median() == num(r.primary_metric_2_value) and v.max() == float(r.primary_metric_2_value.split('max ')[1][:-1]), m
    NULL16[m] = dict(mean=float(v.mean()), median=float(v.median()), max=int(v.max()), ci=pair(r.primary_metric_3_value),
                     table_mean=r.primary_metric_1_value, wilcoxon_vs_real=r.secondary_metric_2_value)
assert NULL16['celldatum_nb_dcdot']['median'] == 0 and NULL16['seqgendiff_thinning']['median'] == 1
assert 274 < NULL16['uncalibrated_nb']['mean'] < 275 and 354 < NULL16['uncalibrated_multinomial']['mean'] < 355
assert all(12.6 <= NULL16[m]['mean'] < 14.6 for m in ('calibrated_nb', 'calibrated_poisson', 'calibrated_multinomial'))
# rows top to bottom: (key, label, colour, uncalibrated/calibrated group)
NROWS = [('real_B_vs_C', 'real cells', CHAR, None), ('celldatum_nb_dcdot', 'CellDatum', MIDNIGHT, None),
         ('seqgendiff_thinning', 'seqgendiff', IRIS, None), ('col_exact_nb', 'col.-exact NB', V.SLATE, None),
         ('template_copula_nb', 'copula NB', PORCELAIN, None),
         ('calibrated_nb', 'NB', PLUM, 'calibrated'), ('calibrated_poisson', 'Poisson', CHAMP_INK, 'calibrated'),
         ('calibrated_multinomial', 'Multinomial', TERRA, 'calibrated'),
         ('uncalibrated_nb', 'NB', PLUM, 'uncalibrated'), ('uncalibrated_poisson', 'Poisson', CHAMP, 'uncalibrated'),
         ('uncalibrated_multinomial', 'Multinomial', TERRA, 'uncalibrated')]
assert {k for k, *_ in NROWS} == set(NULL16)
N2B = t6[t6.section == 'Pillar2b_Perturbed_MultiSeed_PyDESeq2']
seeds = pd.read_csv(P2B)
D5 = {'Nutlin': 'sciPlex2_10uM_Nutlin', 'SAHA': 'sciPlex2_10uM_SAHA', 'Dex': 'sciPlex2_10uM_Dex'}
F5_ARMS = [('real_fit_ceiling', 'real cells', CHAR), ('celldatum_single_split', 'CellDatum', MIDNIGHT),
           ('seqgendiff_thinning', 'seqgendiff', IRIS), ('template_copula_nb', 'copula NB', PORCELAIN),
           ('calibrated_nb', 'calibrated NB', PLUM), ('uncalibrated_nb', 'uncalibrated NB', PLUM)]
F5 = {}
for d_, bench in D5.items():
    rows_ = N2B[N2B.benchmark == bench].set_index('method_or_setting')
    for m, *_ in F5_ARMS:
        r = rows_.loc[m]
        v = seeds[(seeds.drug == d_) & (seeds.method == m)].f1
        mu, sd = [float(x) for x in r.primary_metric_1_value.split('+/-')]
        assert len(v) == 5 and abs(v.mean() - mu) < 5e-5 and abs(v.std(ddof=1) - sd) < 5e-4, (d_, m)
        F5[d_, m] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), seeds=[float(x) for x in v],
                         ci=pair(r.primary_metric_2_value))
assert all(F5[d_, 'celldatum_single_split']['mean'] > F5[d_, 'seqgendiff_thinning']['mean'] for d_ in D5)

# ---------------------------------------------------------------- canvas
H = 157.0
cv = V.Canvas(h=H)
T = cv.text

# ---------------------------------------------------------------- a: recurrence matrix and library tracks
HEAT = V.ramp('heat', '#FFFFFF', tint(CHAMP, .55), TERRA, PLUM)
MX, MY, CW, RH = 16.5, 9.0, 10.6, 4.4
n_p = len(rec)
for i, op in enumerate(OPS):
    for j, p in enumerate(rec.index):
        v = int(rec.loc[p, op])
        cv.c.add_patch(Rectangle((MX + j * CW + .3, MY + i * RH + .3), CW - .6, RH - .6, facecolor=HEAT(v / 32),
                                 edgecolor='none', zorder=21))
    T(MX - 1.4, MY + (i + .5) * RH, NAME[op], ha='right', va='center', color=INK[op],
      fontweight='bold' if op == 'nb_dcdot_v2' else 'normal')
mw = n_p * CW
cv.c.add_patch(Rectangle((MX + .3, MY + 3 * RH + .3), mw - .6, RH - .6, facecolor=tint(PORCELAIN, .22),
                         edgecolor=MIDNIGHT, lw=.8, zorder=22))
T(MX + mw / 2, MY + 3.5 * RH, '0/32', ha='center', va='center', color=MIDNIGHT,
  fontsize=FS_TICK, fontweight='bold', zorder=27)
for j, p in enumerate(rec.index):              # one baseline, names slanted 30 degrees
    T(MX + (j + .5) * CW + 1.2, MY + 4 * RH + .8, SHORT[p], ha='right', va='top', rotation=30,
      rotation_mode='anchor', fontsize=FS)
# library tracks: one bar per emitter, all four on one common scale with a 5-pathway scale bar
LIBN = ['Hallmark', 'Reactome', 'GO-BP', 'Pooled']
TX0, TW, TG = MX + mw + 2.0, 5.4, 9.0
# seed key, under the library tracks
KX, KY = TX0, MY + 4 * RH + 5.6
for k in range(33):
    cv.c.add_patch(Rectangle((KX + k * .5, KY), .5, 1.8, color=HEAT(k / 32), lw=0, zorder=21))
T(KX + 17.5, KY + .9, 'hits (0-32)', ha='left', va='center', fontsize=FS, color=PEWTER)
top =max(max(v.values()) for v in lib_mean.values())
SCALE5 = TW * 5 / top
for k, lib in enumerate(LIBN):
    x = TX0 + k * (TW + TG)
    for i, op in enumerate(OPS):
        v = lib_mean[lib][op]
        if v > 0:
            cv.c.add_patch(Rectangle((x, MY + i * RH + .9), TW * v / top, RH - 1.8, color=COL[op], lw=0, zorder=21))
    cv.c.plot([x, x], [MY, MY + 4 * RH], color=PEWTER, lw=V.LW_THIN, zorder=21)
    by_ = MY + 4 * RH + .4                       # shared tick baseline, the same 0-5 scale under every track
    cv.c.plot([x, x + SCALE5], [by_] * 2, color=PEWTER, lw=V.LW_AX, zorder=21)
    for tx_, tl_ in ((x, '0'), (x + SCALE5, '5')):
        cv.c.plot([tx_, tx_], [by_, by_ + .8], color=PEWTER, lw=V.LW_AX, zorder=21)
        if k == 0:                               # numerals once, on the left-most track
            T(tx_, by_ + 1.1, tl_, ha='center', va='top', fontsize=FS_TICK, color=PEWTER)
    T(x + TW / 2, MY - 1.0, lib, ha='center', va='bottom', fontsize=FS)
T(TX0 + (4 * TW + 3 * TG) / 2, MY - 4.6, 'false pathways/seed', ha='center', va='bottom',
  fontsize=FS, color=PEWTER)

# ---------------------------------------------------------------- b
BY, BH = 45.0, 38.0
ax_b = cv.ax(15.0, BY, 76.0, BH)
cats = ['DEG', 'Reactome', 'GO-BP', 'Hallmark']
wd = .19
for i, m in enumerate(cats):
    for j, op in enumerate(OPS):
        mu, e = F1[m][op]
        x = i + (j - 1.5) * wd
        ax_b.bar(x, mu, width=wd * .9, color=COL[op], lw=0, zorder=2)
        ax_b.plot([x, x], [mu - e, mu + e], color=CHAR, lw=.5, zorder=3)
        r = DEN[m][op]
        ax_b.scatter([x], [r['all84']], s=9, marker='D', facecolor='white', edgecolor=CHAR, lw=.55, zorder=4)
        ax_b.plot([x - wd * .4, x + wd * .4], [r['fixed']] * 2, color=CHAR, lw=1.0, zorder=4)
    mu, e = F1[m]['nb_dcdot_v2']
    top = max(mu + e, DEN[m]['nb_dcdot_v2']['all84'], DEN[m]['nb_dcdot_v2']['fixed'])
    ax_b.text(i + 1.5 * wd, top + .025, f'{fold[m]:.1f}×', ha='center', va='bottom', color=MIDNIGHT,
              fontweight='bold', fontsize=FS_TICK)
for i, m in enumerate(cats):
    if m in SILENT:
        ax_b.plot([i - .47, i + .47], [SILENT[m]] * 2, color=CHAR, lw=.8, ls=(0, (1.2, 1.2)), zorder=5)
ax_b.set(xlim=(-.55, 3.55), ylim=(0, 1.0))
ax_b.set_xticks(range(4), cats)
ax_b.set_yticks([0, .5], ['', '0.5'])
V.clean(ax_b)
ax_b.tick_params(axis='x', length=0)
ax_b.set_ylabel('macro F1')
lx = -.45
ax_b.scatter([lx + .04], [.962], s=9, marker='D', facecolor='white', edgecolor=CHAR, lw=.55)
ax_b.text(lx + .13, .962, 'all-84', ha='left', va='center', fontsize=FS_TICK)
ax_b.plot([lx + .66, lx + .78], [.962] * 2, color=CHAR, lw=1.0)
ax_b.text(lx + .84, .962, 'pos.-ref.', ha='left', va='center', fontsize=FS_TICK)
ax_b.plot([lx + 1.50, lx + 1.68], [.962] * 2, color=CHAR, lw=.8, ls=(0, (1.2, 1.2)))
ax_b.text(lx + 1.74, .962, 'silent', ha='left', va='center', fontsize=FS_TICK)
# bar colours are the row labels of a, directly above
_r = cv.fig.canvas.get_renderer()

# ---------------------------------------------------------------- c: dumbbell
ax_c = cv.ax(108.0, BY, 22.0, BH)
for i, (_, n) in enumerate(LIBS[::-1]):
    v = FP[n]
    sto = max(v[op] for op in OPS[:3])
    ax_c.plot([v['nb_dcdot_v2'], sto], [i, i], color=tint(PORCELAIN, .55), lw=2.6, zorder=1, solid_capstyle='round')
    for op in OPS[:3]:
        ax_c.scatter([v[op]], [i], s=18, color=COL[op], edgecolor='white', lw=.4, zorder=3)
    ax_c.scatter([v['nb_dcdot_v2']], [i], s=26, marker='D', color=MIDNIGHT, edgecolor='white', lw=.4, zorder=4)
    ax_c.text(v['nb_dcdot_v2'] * .9, i + .22, f"{sto / v['nb_dcdot_v2']:.1f}×", ha='left', va='bottom',
              color=MIDNIGHT, fontweight='bold', fontsize=FS_TICK)
ax_c.set(xscale='log', xlim=(1.8, 200), ylim=(-.6, 2.9))
ax_c.set_xticks([10, 100], ['10', '100'])
ax_c.minorticks_off()
ax_c.set_yticks(range(3), [n for _, n in LIBS[::-1]])
V.clean(ax_c)
ax_c.tick_params(axis='y', length=0)
ax_c.set_xlabel('false pathways')

# ---------------------------------------------------------------- d: UPR calibration
UX, UW = 140.0, 21.0
ax_u = cv.ax(UX, BY + 5.0, UW, BH - 5.0)
d = rh[rh.method == B_OF['nb_dcdot_v2']]
xt, yp = d.true_UPR_activation.values, d.UPR_activation.values
lo_, hi_ = min(xt.min(), yp.min()), max(xt.max(), yp.max())
pad = .06 * (hi_ - lo_)
L0, L1 = lo_ - pad, hi_ + pad
ax_u.plot([L0, L1], [L0, L1], color=PEWTER, lw=V.LW_THIN, ls=(0, (2.4, 1.6)), zorder=1)
ax_u.scatter(xt, yp, s=6, color=MIDNIGHT, alpha=.85, lw=0, zorder=3)
ax_u.set(xlim=(L0, L1), ylim=(L0, L1))
tk = [round(t, 1) for t in np.arange(-1, 2.01, .2) if L0 <= t <= L1]
tk = tk[::2] if len(tk) > 4 else tk
ax_u.set_xticks(tk, ['' if abs(t) < 1e-9 else V.minus(f'{t:g}') for t in tk])
ax_u.set_yticks(tk, [''] * len(tk))
V.clean(ax_u)
ax_u.set_xlabel('measured UPR')
ax_u.set_ylabel('predicted UPR')
ax_u.text(.04, .97, f"ρ = {RHO['nb_dcdot_v2']:.3f}", transform=ax_u.transAxes, ha='left', va='top', color=MIDNIGHT,
          fontweight='bold')
ax_u.text(.97, .04, f"NB {RHO['nb']:.3f}", transform=ax_u.transAxes, ha='right', va='bottom', color=PLUM,
          fontsize=FS_TICK)
gg = np.linspace(L0, L1, 200)
ax_top = cv.ax(UX, BY, UW, 4.2)
dx = gaussian_kde(xt)(gg)
ax_top.fill_between(gg, 0, dx, color=tint(IRIS, .8), lw=0)
ax_top.vlines(xt, 0, dx.max() * .3, color='white', lw=.3)
ax_top.set(xlim=(L0, L1), ylim=(0, dx.max() * 1.05))
ax_top.axis('off')
ax_rt = cv.ax(UX + UW + .4, BY + 5.0, 3.4, BH - 5.0)
dy = gaussian_kde(yp)(gg)
ax_rt.fill_betweenx(gg, 0, dy, color=PORCELAIN, lw=0)
ax_rt.hlines(yp, 0, dy.max() * .3, color='white', lw=.3)
ax_rt.set(ylim=(L0, L1), xlim=(0, dy.max() * 1.05))
ax_rt.axis('off')

# ---------------------------------------------------------------- e: 16-split non-identity DMSO null, broken axis
DY, DH = 101.0, 38.0
SEP = tint(MIDNIGHT, .6)                       # CellDatum with independent templates
ax_l = cv.ax(34.0, DY, 38.0, DH)
ax_r = cv.ax(74.0, DY, 10.0, DH)
for i, (m, lab, c, grp) in enumerate(NROWS):
    r = NULL16[m]
    ax = ax_r if r['mean'] > 100 else ax_l
    ax.plot(r['ci'], [i, i], color=c, lw=1.1, zorder=2, solid_capstyle='butt')
    mk = 'D' if m == 'celldatum_nb_dcdot' else 'o'
    hollow = m == 'real_B_vs_C' or grp == 'calibrated'   # calibrated emitters: full-ink rings, uncalibrated: solid
    ax.scatter([r['mean']], [i], s=20 if mk == 'D' else 17, marker=mk, facecolor='white' if hollow else c,
               edgecolor=c if hollow else 'white', lw=1.0 if hollow else .4, zorder=3)
T6S = lambda m: NULL16[m]['table_mean'].split()[0]                # print exactly what Table 6 prints
for m, x, s in (('real_B_vs_C', .45, T6S('real_B_vs_C')),
                ('celldatum_nb_dcdot', 6.3, f"{T6S('celldatum_nb_dcdot')} (med. {NULL16['celldatum_nb_dcdot']['median']:g})"),
                ('seqgendiff_thinning', 7.4, f"{T6S('seqgendiff_thinning')} (med. {NULL16['seqgendiff_thinning']['median']:g})")):
    i = [k for k, *_ in NROWS].index(m)
    ax_l.text(x, i, s, ha='left', va='center', fontsize=FS_TICK, color=dict((k, c) for k, _, c, _ in NROWS)[m],
              fontweight='bold' if m == 'celldatum_nb_dcdot' else 'normal')
ax_l.set_xscale('function', functions=(np.log1p, np.expm1))
ax_l.set(xlim=(0, 30), ylim=(len(NROWS) - .4, -.6))
ax_l.set_xticks([0, 1, 10], ['0', '1', '10'])
ax_l.minorticks_off()
ax_l.set_yticks(range(len(NROWS)), [lab for _, lab, _, _ in NROWS])
for t_, (m, _, c, _) in zip(ax_l.get_yticklabels(), NROWS):
    t_.set_color(V.ink(c))
    if m == 'celldatum_nb_dcdot':
        t_.set_fontweight('bold')
V.clean(ax_l)
ax_l.tick_params(axis='y', length=0)
ax_r.set(xlim=(250, 400), ylim=ax_l.get_ylim())
ax_r.set_xticks([300, 400], ['300', '400'])
ax_r.set_yticks([])
V.clean(ax_r, left=False)
for grp in ('calibrated', 'uncalibrated'):
    ii = [i for i, (*_, g) in enumerate(NROWS) if g == grp]
    y = DY + DH * (np.mean(ii) + .6) / (len(NROWS) - .4 + .6)
    T(16.6, y, grp, ha='right', va='center', fontsize=FS_TICK, color=PEWTER)
for x0 in (72.0, 74.0):                          # axis break
    cv.c.plot([x0 - .5, x0 + .5], [DY + DH + .8, DY + DH - .8], color=PEWTER, lw=V.LW_AX, zorder=22)
T(59.0, DY + DH + 6.2, 'false DEGs (16 splits)', ha='center', va='center')

# ---------------------------------------------------------------- f: treated-only CV2
ax_v = cv.ax(96.0, DY, 24.0, DH)
ax_v.axhline(1.0, color=PEWTER, lw=V.LW_THIN, ls=(0, (2.4, 1.6)), zorder=1)
for i, c in enumerate(DRUGS):
    a_, b_ = cv2[c, 'celldatum_single_split'], cv2[c, 'celldatum_independent_templates']
    ax_v.plot([i, i], [b_, a_], color=tint(SEP, .5), lw=2.2, zorder=1, solid_capstyle='round')
    ax_v.scatter([i], [a_], s=22, marker='D', color=MIDNIGHT, edgecolor='white', lw=.4, zorder=3)
    ax_v.scatter([i], [b_], s=18, color=SEP, edgecolor='white', lw=.4, zorder=3)
    ax_v.scatter([i], [cv2[c, 'real_fit']], s=18, facecolor='white', edgecolor=CHAR, lw=.8, zorder=4)
ax_v.set(xlim=(-.5, 2.5), ylim=(.3, 1.3))
ax_v.set_xticks(range(3), DRUGS)
ax_v.set_yticks([.5, 1.0], ['0.5', '1'])
V.clean(ax_v)
ax_v.tick_params(axis='x', length=0)
ax_v.set_ylabel('CV² / real')

# ---------------------------------------------------------------- g: 5-seed PyDESeq2 recovery, three drugs
ax_f = cv.ax(135.0, DY, 29.0, DH)
OFF = np.linspace(-.3, .3, len(F5_ARMS))
MK5 = {'real_fit_ceiling': 'o', 'celldatum_single_split': 'D', 'seqgendiff_thinning': 's'}
for i, d_ in enumerate(D5):
    for (m, _, col), dx in zip(F5_ARMS, OFF):
        r = F5[d_, m]
        ax_f.plot([i + dx] * 2, [r['mean'] - r['sd'], r['mean'] + r['sd']], color=col, lw=1.0, zorder=2)
        hollow = m in ('real_fit_ceiling', 'calibrated_nb')
        ax_f.scatter([i + dx], [r['mean']], s=18 if m == 'celldatum_single_split' else 16, marker=MK5.get(m, 'o'),
                     facecolor='white' if hollow else col, edgecolor=col if hollow else 'white',
                     lw=.9 if hollow else .3, zorder=3)
ax_f.set(xlim=(-.5, 2.5), ylim=(.55, .92))
ax_f.set_xticks(range(3), list(D5))
ax_f.set_yticks([.6, .7, .8, .9], ['0.6', '', '0.8', ''])
V.clean(ax_f)
ax_f.tick_params(axis='x', length=0)
ax_f.set_ylabel('DEG F1')

# ---------------------------------------------------------------- key for e to g: two rows, shared columns, centred on the figure
KEY = [[('real cells', 'o', CHAR, True), ('CellDatum', 'D', MIDNIGHT, False), ('separate templates', 'o', SEP, False),
        ('calibrated NB', 'o', PLUM, True)],
       [('seqgendiff', 's', IRIS, False), ('copula NB', 'o', PORCELAIN, False),
        ('uncalibrated NB', 'o', PLUM, False)]]
KINK = {PORCELAIN: V.PORC_INK}
mm_w = lambda t_: t_.get_window_extent(_r).width / cv.fig.dpi * 25.4
ktxt = [[T(0, DY + DH + 10.6 + 3.8 * r_i, lab, ha='left', va='center', fontsize=FS_TICK, color=KINK.get(col, col),
           fontweight='bold' if lab == 'separate templates' else 'normal') for lab, _, col, _ in row]
        for r_i, row in enumerate(KEY)]
colw = [max(2.8 + mm_w(r[j]) for r in ktxt if j < len(r)) for j in range(max(map(len, KEY)))]
KGAP = 3.4
kx0 = V.W / 2 - (sum(colw) + KGAP * (len(colw) - 1)) / 2
assert kx0 > 0, kx0
for row, trow in zip(KEY, ktxt):
    kx = kx0
    for (lab, mk, col, hollow), t_, w_ in zip(row, trow, colw):   # same glyph size, fill and colour as in the panels
        KYd = t_.get_position()[1]
        cv.c.scatter([kx + 1.1], [KYd], s=22 if mk == 'D' else 18, marker=mk, facecolor='white' if hollow else col,
                     edgecolor=col if hollow else 'white', lw=.9 if hollow else .4, zorder=23)
        t_.set_x(kx + 2.8)
        kx += w_ + KGAP

cv.letter(1.5, 2.0, 'a')
cv.letter(1.5, 39.0, 'b')
cv.letter(97.0, 39.0, 'c')
cv.letter(129.0, 39.0, 'd')
cv.letter(1.5, 94.5, 'e')
cv.letter(86.0, 94.5, 'f')
cv.letter(123.5, 94.5, 'g')
# slanted pathway names: axis-aligned boxes of neighbours overlap, the glyphs do not (parallel baselines
# CW * sin 30 = 5.3 mm apart against a 2.6 mm cap height)
_names = [SHORT[p] for p in rec.index]
n_text = V.check_layout(cv.fig, allow=tuple(zip(_names[:-1], _names[1:])))
out = V.save(cv.fig, STEM)
PROV = dict(
    figure=STEM, inherits='v4_editorial_figures/build_edfig1_v4.py', text_items=n_text, **out,
    inputs={str(p): V.sha(p) for p in (SUMMARY, FREQ, MATCHED, RANKPT, RANKM, DENOM, PYDE, S6, P2A, P2B)},
    panel_a=dict(hallmark_seed_recurrence=rec.to_dict(orient='index'), mean_false_pathways=lib_mean),
    panel_b=dict(f1_union_mean_ci95={m: {op: list(v) for op, v in dd.items()} for m, dd in F1.items()},
                 denominators=DEN, fold_vs_best_stochastic_union=fold, targets=84, cells='64 vs 64',
                 definitions=dict(union='TP+FP+FN>0', all84='empty-set agreement scored 1, n=84',
                                  fixed='positive reference TP+FN>0')),
    panel_c=dict(false_pathways_per_target=FP, upr_spearman_heldout=RHO, upr_spearman_oracle_celldatum=RHO_OR,
                 targets=90),
    panel_d=dict(pydeseq2=P['null_execution']['versions']['pydeseq2'], null_design=P['null_design'],
                 retired_identity_null_8split_not_drawn={m: dict(mean=v[0], range=v[1]) for m, v in null_deg.items()},
                 perturbed_design=P['perturbed_design'],
                 single_run_f1_not_drawn={f'{c}|{m}': v for (c, m), v in f1.items()},
                 treated_cv2_median_ratio={f'{c}|{m}': v for (c, m), v in cv2.items()},
                 treated_cv2_note='middle panel: single-run receipt, CellDatum one split vs independent templates',
                 nonidentity_null_16split=NULL16, nonidentity_whiskers='bootstrap 95% CI from Supplementary Table 6',
                 recovery_5seed_f1={f'{d_}|{m}': v for (d_, m), v in F5.items()}, recovery_whiskers='mean +- SD over 5 seeds'))
V.write_provenance(V.HERE / f'{STEM}_provenance.json', PROV)
print('ok', n_text, {k: round(v, 2) for k, v in fold.items()})
