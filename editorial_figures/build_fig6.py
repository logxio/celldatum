"""Fig. 6: seven count operators on the same frozen generator outputs, all 2,000 genes (Adamson, sci-Plex2)."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editorial_style as V
from editorial_style import (MIDNIGHT, PORCELAIN, IRIS, PLUM, CHAR, PEWTER, FS, FS_TICK, tint)

S6 = V.DATA_ROOT / 'Supplementary_Table_6.csv'
ROWS_CSV = V.PAPER / 'operator_ablation_exact' / 'pillar1_full2000_ablation.csv'
STEM = 'fig6'
RANKC = tint(MIDNIGHT, .6)
OPS = [('celldatum_mean', 'CellDatum', MIDNIGHT, 'D'), ('celldatum_rank', 'CellDatum rank', RANKC, 'D'),
       ('seqgendiff_thinning', 'seqgendiff thinning', IRIS, 's'),
       ('template_copula_nb', 'template copula NB', PORCELAIN, 'o'), ('col_exact_nb', 'column-exact NB', V.SLATE, 'o'),
       ('calibrated_nb', 'calibrated NB', tint(PLUM, .5), 'o'), ('uncalibrated_nb', 'uncalibrated NB', PLUM, 'o')]
COL = {k: c for k, _, c, _ in OPS}
LAB = {k: n for k, n, _, _ in OPS}
MKR = {k: m for k, _, _, m in OPS}
TXT = {k: (V.PORC_INK if c == PORCELAIN else PLUM if c == tint(PLUM, .5) else tint(MIDNIGHT, .8) if c == RANKC else c)
       for k, c in COL.items()}
DS = [('adamson', 'Adamson', 'Adamson_all30_3models'), ('sciplex', 'sci-Plex2', 'sciPlex2_all28_3models')]
GEN = ['scgen', 'pca_cfm', 'latent_ddpm']

# ---------------------------------------------------------------- data, every value reconciled with Table 6
d = pd.read_csv(ROWS_CSV)
null = d[d.condition.str.startswith('__null__')]
real = d[~d.condition.str.startswith('__null__')]
assert set(real.kind) == {'heldout'} and set(real.model) == set(GEN) and set(real.operator) == set(COL)
t6 = pd.read_csv(S6)
t6['section']=t6['section'].replace({'S6a_seven_operator_2000genes':'Pillar1_7Operator_Full2000','S6b_nonidentity_pydeseq2_null':'Pillar2a_NonIdentity_PyDESeq2_Null','S6c_perturbed_multiseed_pydeseq2':'Pillar2b_Perturbed_MultiSeed_PyDESeq2'})
t6['method_or_setting']=t6['method_or_setting'].replace({'celldatum_control_template':'celldatum_mean'})
T1 = t6[t6.section == 'Pillar1_7Operator_Full2000'].set_index(['benchmark', 'method_or_setting'])
num = lambda s: float(str(s).split()[0])
diag = lambda s, k: float(dict(x.strip().split('=') for x in s.split(';'))[k])
M = {}
for ds, _, bench in DS:
    assert real[real.dataset == ds].condition.nunique() == (30 if ds == 'adamson' else 28)
    for op in COL:
        r, n, t = real[(real.dataset == ds) & (real.operator == op)], null[(null.dataset == ds) & (null.operator == op)], \
            T1.loc[(bench, op)]
        m = dict(row_err_mean=float(r.row_err_mean.mean()), row_err_max=float(r.row_err_max.mean()),
                 col_l1=float(r.col_l1.mean()), coexp=float(r.coexp_spearman.mean()), ed_pc20=float(r.ed_pc20.mean()),
                 null_deg=float(n.false_deg.mean()), null_runs=int(len(n)), rows=int(len(r)),
                 gen=dict(coexp={g: float(r[r.model == g].coexp_spearman.mean()) for g in GEN},
                          ed_pc20={g: float(r[r.model == g].ed_pc20.mean()) for g in GEN},
                          null_deg={g: float(n[n.model == g].false_deg.mean()) for g in GEN}))
        assert int(t.n_units) == r.groupby(['model', 'fold', 'condition']).ngroups
        assert abs(m['ed_pc20'] - num(t.primary_metric_2_value)) < 5e-5, (ds, op)
        assert abs(m['coexp'] - float(t.secondary_metric_1_value)) < 5e-5, (ds, op)
        assert abs(m['null_deg'] - num(t.secondary_metric_2_value)) < 5e-3, (ds, op)
        assert abs(m['row_err_max'] - diag(t.margin_or_diagnostic, 'row_max_err')) < .05, (ds, op)
        assert abs(m['col_l1'] - diag(t.margin_or_diagnostic, 'col_L1')) < .05, (ds, op)
        M[ds, op] = m
# claims drawn on the figure
for ds in ('adamson', 'sciplex'):
    for op in ('celldatum_mean', 'celldatum_rank'):
        assert M[ds, op]['row_err_max'] == 0 and M[ds, op]['col_l1'] == 0
    assert M[ds, 'col_exact_nb']['col_l1'] == 0 and M[ds, 'col_exact_nb']['row_err_mean'] > 100
    assert all(M[ds, op]['row_err_mean'] > 0 and M[ds, op]['col_l1'] > 0
               for op in ('seqgendiff_thinning', 'template_copula_nb', 'calibrated_nb', 'uncalibrated_nb'))
    assert M[ds, 'celldatum_mean']['ed_pc20'] == min(M[ds, op]['ed_pc20'] for op in COL)
    assert M[ds, 'celldatum_mean']['null_deg'] == min(M[ds, op]['null_deg'] for op in COL)
assert [round(M[ds, 'template_copula_nb']['row_err_max']) for ds in ('adamson', 'sciplex')] == [2328, 1787]
assert [round(M[ds, 'col_exact_nb']['coexp'], 4) for ds in ('adamson', 'sciplex')] == [.0025, -.0079]
assert [round(M[ds, 'celldatum_mean']['coexp'], 3) for ds in ('adamson', 'sciplex')] == [.751, .612]
FOLD = {ds: M[ds, 'seqgendiff_thinning']['null_deg'] / M[ds, 'celldatum_mean']['null_deg'] for ds, _, _ in DS}
assert [round(FOLD[ds], 1) for ds in ('adamson', 'sciplex')] == [1.7, 3.4]
assert [round(M[ds, op]['null_deg'], 2) for ds in ('adamson', 'sciplex')
        for op in ('seqgendiff_thinning', 'celldatum_mean')] == [87.38, 50.93, 12.33, 3.67]
assert [round(M[ds, op]['ed_pc20'], 3) for ds in ('adamson', 'sciplex')
        for op in ('celldatum_mean', 'seqgendiff_thinning')] == [1.072, 1.115, 2.969, 3.070]

# ---------------------------------------------------------------- canvas
H = 115.0
cv = V.Canvas(h=H)
T = cv.text


def mark(ax, x, y, op, ds, s=24, z=4):
    hollow = ds == 'sciplex'
    c = COL[op]
    ax.scatter([x], [y], s=s + (4 if MKR[op] == 'D' else 0), marker=MKR[op], facecolor='white' if hollow else c,
               edgecolor=c if hollow else 'white', lw=1.0 if hollow else .4, zorder=z, clip_on=False)


# ---------------------------------------------------------------- a: both margins at once
ax_a = cv.ax(20.0, 9.0, 142.0, 29.0)
L1P = dict(functions=(np.log1p, np.expm1))
for ds, _, _ in DS:
    for op in list(COL)[::-1]:
        m = M[ds, op]
        if m['row_err_mean'] == 0 and m['col_l1'] == 0:      # both datasets coincide: concentric ring + solid
            mark(ax_a, 0, 0, op, ds, s=60 if ds == 'sciplex' else 14, z=5 if ds == 'adamson' else 4)
        else:
            mark(ax_a, m['row_err_mean'], m['col_l1'], op, ds)
ax_a.set_xscale('function', **L1P)
ax_a.set_yscale('function', **L1P)
ax_a.set(xlim=(-.4, 12000), ylim=(-.4, 3.5e6))
ax_a.set_xticks([0, 10, 100, 1000, 10000], ['0', '10', '100', '1,000', '10,000'])
ax_a.set_yticks([0, 100, 1e4, 1e6], ['0', '100', '10,000', '1,000,000'])
ax_a.minorticks_off()
V.clean(ax_a)
ax_a.set_xlabel('row depth error, mean UMI per cell')
ax_a.set_ylabel('gene column L1, UMI')
ad, sp = (lambda op: M['adamson', op]), (lambda op: M['sciplex', op])
ax_a.text(.9, .15, 'CellDatum & rank: exact (0, 0)', ha='left', va='bottom', color=MIDNIGHT,
          fontweight='bold', fontsize=FS)
ax_a.text(230, .8, 'column-exact NB', ha='left', va='center', color=TXT['col_exact_nb'], fontsize=FS)
ax_a.text(50, 7000, 'seqgendiff thinning', ha='center', va='top', color=TXT['seqgendiff_thinning'], fontsize=FS)
ax_a.text(92, 9.5e4, 'calibrated NB', ha='right', va='center', color=TXT['calibrated_nb'], fontsize=FS)
ax_a.text(240, 1.0e5, 'template copula NB', ha='left', va='center', color=TXT['template_copula_nb'], fontsize=FS)
ax_a.text(1200, 1.27e6, 'uncalibrated NB', ha='right', va='center', color=TXT['uncalibrated_nb'], fontsize=FS)
# dataset key, top right
kx = 96.0
ABBR = {'adamson': 'Ad', 'sciplex': 'sP2'}       # short dataset tags used in the b, c, d callouts
cv.fig.canvas.draw()
_rk = cv.fig.canvas.get_renderer()
for ds, name, _ in DS:
    cv.c.scatter([kx], [4.0], s=16, facecolor='white' if ds == 'sciplex' else CHAR, edgecolor=CHAR,
                 lw=1.0 if ds == 'sciplex' else .4, zorder=23)
    t_ = T(kx + 1.6, 4.0, f'{name} ({ABBR[ds]})', ha='left', va='center', fontsize=FS_TICK)
    kx += 1.6 + t_.get_window_extent(_rk).width / cv.fig.dpi * 25.4 + 4.0
cv.c.scatter([kx], [4.0], s=5, color=tint(PEWTER, .6), lw=0, zorder=23)
T(kx + 1.4, 4.0, 'per generator', ha='left', va='center', fontsize=FS_TICK, color=PEWTER)

# ---------------------------------------------------------------- b, c, d share the operator rows
RY, RH = 52.0, 50.0
DY = {'adamson': -.17, 'sciplex': .17}
ax_b = cv.ax(35.0, RY, 34.0, RH)
ax_c = cv.ax(77.0, RY, 42.0, RH)
ax_d = cv.ax(127.0, RY, 36.0, RH)
for ax, key in ((ax_b, 'coexp'), (ax_c, 'null_deg'), (ax_d, 'ed_pc20')):
    for i, op in enumerate(COL):
        for ds, _, _ in DS:
            y = i + DY[ds]
            ax.scatter([M[ds, op]['gen'][key][g] for g in GEN], [y] * 3, s=8, color=tint(COL[op], .8), lw=0, zorder=2)
            mark(ax, M[ds, op][key], y, op, ds, s=20)
    ax.set_ylim(len(COL) - .4, -1.5)
    ax.set_yticks([])
    V.clean(ax, left=ax is ax_b)
for i, op in enumerate(COL):
    T(33.4, RY + RH * (i + 1.5) / (len(COL) + 1.1), LAB[op], ha='right', va='center', color=TXT[op],
      fontweight='bold' if op == 'celldatum_mean' else 'normal')
ax_b.axvline(0, color=PEWTER, lw=V.LW_THIN, zorder=1)
ax_b.set(xlim=(-.06, .9))
ax_b.set_xticks([0, .4, .8], ['0', '0.4', '0.8'])
ax_b.set_xlabel('co-expression Spearman')
iC, iX = list(COL).index('celldatum_mean'), list(COL).index('col_exact_nb')
ax_b.text(.9, -1.05, f"Ad {ad('celldatum_mean')['coexp']:.3f} · sP2 {sp('celldatum_mean')['coexp']:.3f}", ha='right',
          va='center', color=MIDNIGHT, fontweight='bold', fontsize=FS_TICK)
ax_b.text(.06, iX, V.minus(f"Ad {ad('col_exact_nb')['coexp']:.4f} · sP2 {sp('col_exact_nb')['coexp']:.4f}"), ha='left',
          va='center', color=TXT['col_exact_nb'], fontsize=FS_TICK)
ax_c.set_xscale('log')
ax_c.set(xlim=(.8, 4000))
ax_c.set_xticks([1, 10, 100, 1000], ['1', '10', '100', '1000'])
ax_c.minorticks_off()
ax_c.set_xlabel('model-null false DEGs')
ax_c.text(1.0, -1.05, f"{FOLD['adamson']:.1f}× (Ad) · {FOLD['sciplex']:.1f}× (sP2) fewer than thinning", ha='left', va='center',
          color=MIDNIGHT, fontweight='bold', fontsize=FS_TICK, linespacing=1.1)
ax_d.set(xlim=(0, 8.5))
ax_d.set_xticks([0, 2, 4, 6, 8], ['0', '2', '4', '6', '8'])
ax_d.set_xlabel('energy distance, top 20 PCs')
ax_d.text(8.5, -1.05, f"Ad {ad('celldatum_mean')['ed_pc20']:.2f} · sP2 {sp('celldatum_mean')['ed_pc20']:.2f}", ha='right',
          va='center', color=MIDNIGHT, fontweight='bold', fontsize=FS_TICK)

cv.letter(1.5, 2.0, 'a')
cv.letter(1.5, 46.0, 'b')
cv.letter(71.0, 46.0, 'c')
cv.letter(121.0, 46.0, 'd')
n_text = V.check_layout(cv.fig)
out = V.save(cv.fig, STEM)
PROV = dict(
    figure=STEM, width_mm=V.W, height_mm=H, type_floor_pt=V.FLOOR, text_items=n_text, **out,
    inputs={str(p): V.sha(p) for p in (S6, ROWS_CSV)},
    operators={k: LAB[k] for k in COL}, datasets={ds: n for ds, n, _ in DS}, generators=GEN,
    definitions=dict(a='x: mean |row depth - target| per cell over held-out units; y: mean gene-column L1; '
                       'template copula worst-cell error per unit (Table 6 row_max_err) is reported in the caption, not drawn', b='mean co-expression Spearman',
                     c='mean false DEGs on model-null runs', d='energy distance on top 20 PCs',
                     markers='filled Adamson, hollow sci-Plex2, small dots per-generator means'),
    values={f'{ds}|{op}': v for (ds, op), v in M.items()},
    fold_null_seqgendiff_over_celldatum=FOLD,
)
V.write_provenance(V.HERE / f'{STEM}_provenance.json', PROV)
print('ok', n_text, {k: round(v, 2) for k, v in FOLD.items()})
