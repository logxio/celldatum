"""Rebuild Fig. 1 from bundled measured inputs."""
import sys
import json
import math
import heapq
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.patches import FancyArrowPatch, Rectangle, PathPatch
from matplotlib.path import Path as MPath

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editorial_style as V
from editorial_style import (MIDNIGHT, PORCELAIN, IRIS, PLUM, TERRA, CHAMP, CHAMP_INK, PEWTER, CHAR, PAPERW, FS, FS_TICK,
                      FS_T, FS_BIG, tint)
V.FS_TICK = FS_TICK = 7.5                      # this figure has the room: ticks and keys print at 7.5 pt

from celldatum.realize import nb_dcdot_v2
from celldatum._core.margins import apportion
from celldatum._core import nb as NB

MICRO = V.OLD_FIGS / 'fig1_real_microdata.json'
S4B = V.PAPER / 'data' / 's4b_null.json'
GSTATS = V.BIODEC / 'null_gene_stats'
STEM = 'fig1'
COUNT = V.ramp('v8_counts', '#E6EDF5', PORCELAIN, '#3E5A9C', MIDNIGHT)

D = json.loads(MICRO.read_text())
tex = D['measured_texture']

# ---------------------------------------------------------------- a: measured block and logged operator replay
emp = np.array(tex['null_60x80']['emp']['counts'], dtype=float)
E = emp.astype(np.int64)
R = int(E.sum())
target = apportion(np.array(tex['null_60x80']['mult']['counts'], dtype=float).sum(0), R)
Y = nb_dcdot_v2(E, target)
cdep = E.sum(1)
assert np.array_equal(Y.sum(1), cdep) and np.array_equal(Y.sum(0), target)

model = NB.NBDCDOT(E)
mu = model.rows[:, None] * target[None, :] / model.rows.sum()
y = NB.column_project(NB.quantiles(model.u, mu, model.alpha), target, mu)
alpha = np.broadcast_to(model.alpha, y.shape)
need = cdep - y.sum(1)
order = np.argsort(cdep, kind='stable')
donors, receivers = order[need[order] < 0], order[need[order] > 0]
units = []
i = j = 0
while i < len(donors) and j < len(receivers):
    a_, b_ = donors[i], receivers[j]
    amount = int(min(-need[a_], need[b_]))
    gs = np.flatnonzero(y[a_] > 0)
    cost = NB.nll_increment(y[b_, gs], mu[b_, gs], alpha[b_, gs]) - NB.nll_increment(y[a_, gs] - 1, mu[a_, gs], alpha[a_, gs])
    heap = [(float(cv), int(g)) for cv, g in zip(cost, gs)]
    heapq.heapify(heap)
    for _ in range(amount):
        _, g = heapq.heappop(heap)
        y[a_, g] -= 1; y[b_, g] += 1
        units.append((int(a_), int(b_), g))
        if y[a_, g]:
            ka, kb = int(y[a_, g] - 1), int(y[b_, g])
            ma, mb = float(mu[a_, g]), float(mu[b_, g])
            aa, ab = float(alpha[a_, g]), float(alpha[b_, g])
            heapq.heappush(heap, (math.log(kb + 1) - math.log(mb) + math.log1p(ab * mb) - math.log1p(ab * kb)
                                  - math.log(ka + 1) + math.log(ma) - math.log1p(aa * ma) + math.log1p(aa * ka), g))
    need[a_] += amount; need[b_] -= amount
    i += need[a_] == 0; j += need[b_] == 0
assert np.array_equal(y, Y), 'logged replay must equal the packaged operator'
assert len(units) == 298
pois = np.random.default_rng(0).poisson(mu)

K = 16
def touching(c0, g0):
    return [(a_, b_, g) for a_, b_, g in units if g0 <= g < g0 + K and (c0 <= a_ < c0 + K or c0 <= b_ < c0 + K)]
def score(cg):
    t = touching(*cg)
    full = sum(cg[0] <= a_ < cg[0] + K and cg[0] <= b_ < cg[0] + K for a_, b_, _ in t)
    return (len(set(t)) <= 26, full, len(set(t)), -cg[0], -cg[1])
c0, g0 = max(((c, g) for c in range(60 - K + 1) for g in range(80 - K + 1)), key=score)
roi = Y[c0:c0 + K, g0:g0 + K]
moves = {}
for a_, b_, g in touching(c0, g0):
    key = (min(max(a_ - c0, -1), K), min(max(b_ - c0, -1), K), g - g0)
    moves[key] = moves.get(key, 0) + 1
roi_units = int(sum(moves.values()))
assert roi_units == 29
all_moves = {}
for a_, b_, g in units:
    all_moves[a_, b_, g] = all_moves.get((a_, b_, g), 0) + 1
row_res_p, col_res_p = pois.sum(1) - cdep, pois.sum(0) - target
row_res_c, col_res_c = Y.sum(1) - cdep, Y.sum(0) - target
assert not row_res_c.any() and not col_res_c.any()
L1_ROW, L1_COL = int(np.abs(row_res_p).sum()), int(np.abs(col_res_p).sum())
assert (L1_ROW, L1_COL) == (650, 658)

# ---------------------------------------------------------------- b: H1 true null
null = json.loads(S4B.read_text())
NSUM = {s['operator']: s for s in null['summary']}
B_OPS = [('multinomial', 'Multinomial', TERRA), ('poisson', 'Poisson', CHAMP), ('nb', 'NB', PLUM),
         ('nb_dcdot_v2', 'CellDatum', MIDNIGHT)]
vol = {}
for op, _, _ in B_OPS:
    z, q, n_sig = [], [], []
    for s in range(32):
        g = np.load(GSTATS / f'{op}_{s:02d}.npz')
        z.append(g['z']); q.append(g['q']); n_sig.append(int((g['q'] < .05).sum()))
    vol[op] = dict(z=np.concatenate(z), q=np.concatenate(q), n=np.array(n_sig))
    assert len(vol[op]['z']) == 32 * 10777
for op in ('multinomial', 'poisson'):
    assert abs(vol[op]['n'].mean() - NSUM[op]['false_positive_genes_mean']) < 1e-9, op
    draws = sorted(d['false_positive_genes'] for d in null['draws'] if d['operator'] == op)
    assert draws == sorted(vol[op]['n'].tolist()), op
assert vol['nb_dcdot_v2']['n'].max() == 0 and NSUM['dcdot_copula']['false_positive_genes_mean'] == 0
MEANS = {op: float(vol[op]['n'].mean()) for op, _, _ in B_OPS}
assert [round(MEANS[o]) for o in ('multinomial', 'poisson', 'nb', 'nb_dcdot_v2')] == [367, 363, 278, 0]

gp = np.array(tex['gene_phase']['values'], dtype=float)
cols = tex['gene_phase']['columns']
col = {k: gp[:, cols.index(k)] for k in cols}
assert np.allclose(col['dcdot_fano'], col['emp_fano'])
ok = (col['emp_fano'] > 0) & (col['mult_fano'] > 0)

# ---------------------------------------------------------------- canvas (166 mm, printed 1:1)
H = 128.0
cv = V.Canvas(h=H)
T = cv.text

def arc(x0, x1, yy, lift):
    return MPath([(x0, yy), (x0 + (x1 - x0) * .3, yy - lift), (x1 - (x1 - x0) * .3, yy - lift), (x1, yy)],
                 [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])

# a1 specimen with all 298 transfers
SX, SY, SW, SH = 9.0, 13.0, 28.0, 40.0
ax_s = cv.ax(SX, SY, SW, SH)
vmax = np.log1p(emp.max())
ax_s.imshow(np.ma.masked_where(emp.T == 0, np.log1p(emp.T)), cmap=COUNT, aspect='auto', interpolation='nearest',
            vmin=0, vmax=vmax, extent=(0, 60, 80, 0))
ax_s.set_facecolor(PAPERW)
for (a_, b_, g), n in all_moves.items():
    x0, x1 = a_ + .5, b_ + .5
    ax_s.add_patch(PathPatch(arc(x0, x1, g + .5, min(.35 + .05 * abs(x1 - x0), 2.2)), fill=False,
                             edgecolor=TERRA, lw=.18 + .05 * min(n - 1, 4), alpha=.55, zorder=4))
ax_s.set(xlim=(0, 60), ylim=(80, 0), xticks=[], yticks=[])
for s in ax_s.spines.values():
    s.set_visible(False)
ax_d = cv.ax(SX, SY - 4.4, SW, 3.6)
ax_d.bar(np.arange(60) + .5, cdep, width=.74, color=tint(MIDNIGHT, .55), lw=0)
ax_d.set(xlim=(0, 60), ylim=(0, cdep.max()))
ax_d.axis('off')
T(SX, SY - 5.4, 'depth', ha='left', va='bottom', color=PEWTER, fontsize=FS_TICK)
T(SX + SW / 2, SY + SH + 1.4, '60 H1 cells', ha='center', va='top')
T(SX - 1.4, SY + SH / 2, '80 genes', ha='right', va='center', rotation=90)
T(SX + SW / 2, SY + SH + 5.0, f'{len(units)} UMI moved', ha='center', va='top', color=TERRA, fontweight='bold',
  fontsize=FS_T)

rx, ry = SX + SW * c0 / 60, SY + SH * g0 / 80
rw, rh = SW * K / 60, SH * K / 80
cv.c.add_patch(Rectangle((rx, ry), rw, rh, fill=False, edgecolor=CHAR, lw=.6, zorder=12))

# a2 16 x 16 magnified block
MX, MY, MS = 45.0, 13.0, 40.0
cv.c.plot([rx + rw, MX], [ry, MY], color=PEWTER, lw=V.LW_THIN, zorder=3)
cv.c.plot([rx + rw, MX], [ry + rh, MY + MS], color=PEWTER, lw=V.LW_THIN, zorder=3)
ax_m = cv.ax(MX, MY, MS, MS)
ax_m.imshow(np.ma.masked_where(roi.T == 0, np.log1p(roi.T)), cmap=COUNT, interpolation='nearest',
            aspect='auto', vmin=0, vmax=vmax, extent=(0, K, K, 0))
for k in range(1, K):
    ax_m.axvline(k, color='white', lw=.4, zorder=2)
    ax_m.axhline(k, color='white', lw=.4, zorder=2)
ax_m.set_facecolor(PAPERW)
ax_m.set(xlim=(0, K), ylim=(K, 0), xticks=[], yticks=[])
for s in ax_m.spines.values():
    s.set_visible(False)
n_cross = 0
for (a_, b_, g), nunit in sorted(moves.items()):
    inside = 0 <= a_ < K and 0 <= b_ < K
    c = TERRA if inside else CHAMP
    n_cross += 0 if inside else nunit
    x0 = 0.0 if a_ < 0 else (float(K) if a_ >= K else a_ + .5)
    x1 = 0.0 if b_ < 0 else (float(K) if b_ >= K else b_ + .5)
    pth = arc(x0, x1, g + .5, min(.25 + .13 * abs(x1 - x0), 1.6))
    ax_m.add_patch(PathPatch(pth, fill=False, edgecolor='white', lw=1.9, alpha=.9, zorder=4, capstyle='round'))
    ax_m.add_patch(FancyArrowPatch(path=pth, arrowstyle='-|>,head_length=2.6,head_width=1.2', color=c,
                                   lw=.7 + .15 * min(nunit - 1, 4), zorder=5,
                                   shrinkA=.8 if 0 <= a_ < K else 0, shrinkB=1.0))
    if 0 <= a_ < K:
        ax_m.plot(x0, g + .5, 'o', ms=2.0, mfc='white', mec=c, mew=.6, zorder=6)
T(MX, MY + MS + 1.4, f'16 × 16 zoom, {roi_units} UMI', ha='left', va='top')
# move key: a sample arrow per class, drawn the way the zoom draws it
KYm = MY + MS + 6.6
def key_arrow(x0, x1, c):
    pth = arc(x0, x1, KYm + .8, 1.5)
    cv.c.add_patch(FancyArrowPatch(path=pth, arrowstyle='-|>,head_length=2.6,head_width=1.2', color=c, lw=.85,
                                   zorder=22, shrinkA=0, shrinkB=0))
cv.c.add_patch(Rectangle((45.0, KYm - 1.7), 5.4, 3.4, fill=False, edgecolor=PEWTER, lw=.45, zorder=21))
key_arrow(45.9, 49.5, TERRA)
cv.c.plot(45.9, KYm + .8, 'o', ms=2.0, mfc='white', mec=TERRA, mew=.6, zorder=23)
T(51.6, KYm, 'within', ha='left', va='center', color=TERRA, fontweight='bold')
cv.c.plot([65.6, 65.6], [KYm - 1.7, KYm + 1.7], color=PEWTER, lw=.45, zorder=21)
key_arrow(62.6, 68.6, CHAMP)
T(70.0, KYm, 'boundary', ha='left', va='center', color=CHAMP_INK, fontweight='bold')

# a3 margin residual tracks
RX, RW = 104.0, 60.0
def track(y0, h, res, name, l1):
    ax = cv.ax(RX, y0, RW, h)
    n = len(res)
    xs = np.arange(n) + .5
    lim = np.abs(res).max() * 1.1
    ax.axhspan(-lim, lim, color=PAPERW, lw=0, zorder=0)
    ax.vlines(xs, 0, res, color=CHAMP, lw=1.1, zorder=2)
    ax.plot([0, n], [0, 0], color=MIDNIGHT, lw=1.5, zorder=3)
    ax.set(xlim=(0, n), ylim=(-lim, lim), xticks=[])
    t = int(np.floor(lim / 10) * 10)
    ax.set_yticks([-t, 0, t], [V.minus(-t), '0', str(t)])
    V.clean(ax, bottom=False)
    ax.set_ylabel(name, labelpad=1.0)
    ax.text(0.0, 1.06, 'CellDatum 0', transform=ax.transAxes, ha='left', va='bottom', color=MIDNIGHT,
            fontweight='bold')
    ax.text(1.0, 1.06, f'Poisson {l1}', transform=ax.transAxes, ha='right', va='bottom', color=CHAMP_INK,
            fontweight='bold')
track(13.0, 14.5, row_res_p, 'cell depth error', L1_ROW)
track(38.5, 14.5, col_res_p, 'gene total error', L1_COL)
T(RX + RW, 59.0, 'absolute error summed, UMI', ha='right', va='center', color=PEWTER, fontsize=FS_TICK)

# b(i) 32-seed false-DEG ridgeline
BY, BH = 74.0, 42.0
ax_r = cv.ax(19.0, BY, 35.0, BH)
xg = np.linspace(-10, 440, 600)
rng = np.random.default_rng(7)
for k, (op, name, c) in enumerate(B_OPS):
    base = 3 - k
    n = vol[op]['n'].astype(float)
    if n.std() > 0:
        dens = gaussian_kde(n, bw_method=.45)(xg)
        dens = dens / dens.max() * .62
        ax_r.fill_between(xg, base, base + dens, color=tint(c, .45), lw=0, zorder=2)
        ax_r.plot(xg, base + dens, color=c, lw=.8, zorder=3)
    else:
        ax_r.add_patch(Rectangle((-3, base), 6, .62, color=c, lw=0, zorder=3))
    ax_r.scatter(n, base - .2 + rng.uniform(-.09, .09, len(n)), s=3.0, color=c, lw=0, alpha=.9, zorder=4)
    m = MEANS[op]
    ax_r.plot([m, m], [base - .32, base + .7], color=CHAR, lw=.5, zorder=5)
    T(18.0, BY + BH * (k + .62) / 4.25, name, ha='right', va='center', color=V.ink(c), fontweight='bold')
    ax_r.text(175, base + .3, f'{m:.0f}', ha='right', va='center', color=V.ink(c), fontsize=FS_BIG,
              fontweight='bold', zorder=6)
ax_r.set(xlim=(-12, 445), ylim=(-.45, 3.8), yticks=[])
ax_r.set_xticks([0, 200, 400])
V.clean(ax_r, left=False)
ax_r.set_xlabel('false DEGs per seed')

# b(ii) mirrored null volcano
VX, VW = 67.0, 38.0
ax_v = cv.ax(VX, BY, VW, BH)
zm, qm = vol['multinomial']['z'], vol['multinomial']['q']
lm = -np.log10(qm)
sig = qm < .05
ax_v.scatter(zm[~sig], lm[~sig], s=.5, color=tint(TERRA, .3), lw=0, rasterized=True, zorder=2)
ax_v.scatter(zm[sig], lm[sig], c=lm[sig], cmap=V.ramp('erupt', TERRA, PLUM), s=1.1, lw=0,
             rasterized=True, zorder=3)
zn, qn = vol['nb']['z'], vol['nb']['q']
ln = -np.log10(qn)
sn = qn < .05
ax_v.scatter(zn[~sn], -ln[~sn], s=.5, color=tint(PLUM, .3), lw=0, rasterized=True, zorder=2)
ax_v.scatter(zn[sn], -ln[sn], s=1.1, color=PLUM, lw=0, rasterized=True, zorder=3)
zc, qc = vol['nb_dcdot_v2']['z'], vol['nb_dcdot_v2']['q']
lc = -np.log10(qc)
assert lc.max() < -np.log10(.05)
ax_v.axhline(0, color=MIDNIGHT, lw=1.4, zorder=4)
ax_v.scatter(zc, lc * 0, s=2.0, color=PORCELAIN, lw=0, rasterized=True, zorder=5)
thr = -np.log10(.05)
for s_ in (1, -1):
    ax_v.axhline(s_ * thr, color=PEWTER, lw=V.LW_THIN, ls=(0, (2.4, 1.6)), zorder=1)
YM = float(max(lm.max(), ln.max())) * 1.05
ax_v.set(xlim=(-7, 14.5), ylim=(-YM, YM))
ax_v.set_xticks([-5, 0, 5, 10], [V.minus(-5), '0', '5', '10'])
ax_v.set_yticks([-30, 0, 30], ['−30', '0', '30'])
V.clean(ax_v)
ax_v.set_xlabel('Wilcoxon z')
ax_v.set_ylabel('−log10 BH q (mirrored)', labelpad=1.0)
ax_v.text(-6.6, YM * .95, 'up: Multinomial', ha='left', va='top', color=TERRA, fontweight='bold')
ax_v.text(-6.6, -YM * .95, 'down: NB', ha='left', va='bottom', color=PLUM, fontweight='bold')
ax_v.text(14.3, 2.2, 'CellDatum', ha='right', va='bottom', color=MIDNIGHT, fontweight='bold')

# b(iii) Fano dispersion phase plane
FX, FW = 122.0, 42.0
ax_f = cv.ax(FX, BY, FW, BH)
lx, ly = np.log10(col['emp_fano'][ok]), np.log10(col['mult_fano'][ok])
gx, gy = np.meshgrid(np.linspace(-.25, 1.8, 140), np.linspace(-.25, 1.8, 140))
dz = gaussian_kde(np.vstack([lx, ly]), bw_method=.18)(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
lev = np.quantile(dz[dz > dz.max() * .002], [.55, .75, .88, .95, .985])
ax_f.contourf(10 ** gx, 10 ** gy, dz, levels=list(lev) + [dz.max()],
              colors=[tint(IRIS, f) for f in (.18, .32, .48, .66, .85)], zorder=2)
ax_f.contour(10 ** gx, 10 ** gy, dz, levels=lev, colors=[IRIS], linewidths=.35, zorder=3)
ax_f.scatter(10 ** lx, 10 ** ly, s=1.0, color=IRIS, alpha=.6, lw=0, rasterized=True, zorder=1)
ax_f.scatter(col['emp_fano'][ok], col['dcdot_fano'][ok], s=1.1, color=PORCELAIN, alpha=.7, lw=0,
             rasterized=True, zorder=4)
lo, hi = .56, 63
ax_f.plot([lo, hi], [lo, hi], color=MIDNIGHT, lw=1.2, zorder=5)
ax_f.axhline(1, color=PEWTER, lw=.6, ls=(0, (2.4, 1.6)), zorder=4)
ax_f.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi))
ax_f.set_xticks([1, 10], ['1', '10'])
ax_f.set_yticks([1, 10], ['1', '10'])
V.clean(ax_f)
ax_f.set_xlabel('measured Fano')
ax_f.set_ylabel('emitted Fano', labelpad=1.0)
ax_f.text(.68, 40, 'CellDatum', ha='left', va='center', color=MIDNIGHT, fontweight='bold')
ax_f.text(58, 1.12, 'Poisson', ha='right', va='bottom', color=PEWTER, fontsize=FS_TICK)
ax_f.text(58, .72, 'Multinomial', ha='right', va='center', color=IRIS, fontweight='bold')

cv.letter(1.5, 2.0, 'a')
cv.letter(1.5, 66.0, 'b')
n_text = V.check_layout(cv.fig)
out = V.save(cv.fig, STEM)

PROV = dict(
    figure=STEM, width_mm=V.W, height_mm=H, type_floor_pt=V.FLOOR, text_items=n_text, **out,
    inherits='v4_editorial_figures/build_fig1_v4.py (data path and assertions unchanged)',
    inputs={str(p): V.sha(p) for p in (MICRO, S4B)}, null_gene_stats_files=4 * 32,
    panel_a=dict(units_moved=len(units), distinct_arcs=len(all_moves), roi_cells=[int(c0), int(c0 + K)],
                 roi_genes=[int(g0), int(g0 + K)], roi_units=roi_units, roi_boundary_units=n_cross,
                 celldatum_row_l1=0, celldatum_col_l1=0, poisson_row_l1=L1_ROW, poisson_col_l1=L1_COL),
    panel_b=dict(false_degs_per_seed_mean={op: MEANS[op] for op, _, _ in B_OPS},
                 per_seed={op: vol[op]['n'].tolist() for op, _, _ in B_OPS},
                 bh_q_threshold=.05,
                 volcano='multinomial up, NB mirrored down, CellDatum (nb_dcdot_v2) on the zero axis (max -log10 q below 1.30), 32 seeds x 10,777 genes',
                 fano_genes=int(ok.sum())),
)
PROV['null_gene_stats_sha256'] = {V.relative_path(p): V.sha(p) for p in sorted(GSTATS.glob('*.npz'))}
V.write_provenance(V.HERE / f'{STEM}_provenance.json', PROV)
print(json.dumps({k: PROV[k] for k in ('text_items', 'panel_a')}, default=str))
