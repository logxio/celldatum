"""release editorial figure system: v4 Porcelain Mineral & Kiln Clay palette on a 1:1 text-column canvas.

The canvas is 166 mm wide, the A4 text block at 22 mm margins, so the PDF is placed at scale 1.0 in the
manuscript and every point size set here is the printed size. Placed at the Nature Methods double column
(180 mm) the same file only scales up (x1.084). Floor: 7.0 pt for any text, 9 pt bold panel letters.

Roles are fixed across all figures:
  midnight   CellDatum / NB-DCDOT          porcelain  calibration, cool track, zero-shot
  iris       neural models, decoder         fig_plum   pathway, combinatorial, NB emitter
  terracotta stochastic distortion          champagne  STATE, bridge, Poisson emitter
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
sys.dont_write_bytecode = True
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_hex

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def discover_inputs():
    explicit = os.environ.get('CELLDATUM_FIGURE_INPUTS')
    candidates = ([Path(explicit).expanduser()] if explicit else [
        REPO.parent / 'Supplementary_Data_CellDatum_0.2.0' / 'figure_inputs',
        REPO / 'build_workspace' / 'inputs' / 'Supplementary_Data_CellDatum_0.2.0' / 'figure_inputs',
        REPO / 'Supplementary_Data_CellDatum_0.2.0' / 'figure_inputs',
        REPO / 'figure_inputs', HERE / 'figure_inputs', Path.cwd() / 'figure_inputs'])
    for root in candidates:
        if (root / 'FIGURE_INPUTS.json').is_file():
            return root.resolve()
    raise FileNotFoundError('Unzip Supplementary_Data_CellDatum_0.2.0 beside CellDatum_0.2.0, or set CELLDATUM_FIGURE_INPUTS to its figure_inputs directory')


PAPER = discover_inputs()
DATA_ROOT = PAPER.parent
import json as _json
CSV_FALLBACKS = _json.loads((PAPER / 'CSV_FALLBACKS.json').read_text())


def resolve_input(path):
    """Use the original figure input when present, otherwise its identical table."""
    path = Path(path)
    if path.exists():
        return path
    try:
        key = path.relative_to(DATA_ROOT).as_posix()
    except ValueError:
        return path
    target = CSV_FALLBACKS.get(key)
    return DATA_ROOT / target if target else path


class InputPath(type(Path())):
    def __truediv__(self, key):
        return InputPath(resolve_input(Path(self).joinpath(key)))


PAPER = InputPath(PAPER)
PREDICTORS = PAPER / 'predictor_benchmarks'
S13 = PAPER / 'operator_benchmarks'
BIODEC = PAPER / 'biological_decisions'
OLD_FIGS = PAPER / 'measured_microstructure'
PHASE2 = PAPER / 'generator_benchmarks'


def relative_path(p):
    p = Path(p).resolve()
    if p.is_relative_to(DATA_ROOT):
        return p.relative_to(DATA_ROOT).as_posix()
    if p.is_relative_to(REPO):
        return p.relative_to(REPO).as_posix()
    raise ValueError('Provenance path is outside bundled inputs and software')


def write_provenance(p, obj):
    import json
    def portable(v):
        if isinstance(v, dict):
            return {relative_path(k) if isinstance(k, str) and Path(k).is_absolute() else k: portable(x)
                    for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [portable(x) for x in v]
        if isinstance(v, Path) or isinstance(v, str) and Path(v).is_absolute():
            return relative_path(v)
        return v
    Path(p).write_text(json.dumps(portable(obj), indent=1, default=str) + '\n')

# ---------------------------------------------------------------- palette (unchanged from v4)
MIDNIGHT = '#1B365D'
PORCELAIN = '#6EA8C4'
IRIS = '#6A5B9A'
PLUM = '#9C4B6D'
TERRA = '#C86646'
CHAMP = '#DDB866'
PAPERW = '#F7F5F0'
PEWTER = '#6E747E'
CHAR = '#1F242B'
CHAMP_INK = '#A8873A'   # champagne hue deepened for type on white
PORC_INK = '#3F7896'
SLATE = '#3E434A'       # column-exact NB; pewter deepened so it separates from plum under deutan simulation


def tint(c, f):
    """Blend colour c toward white; f = share of the original colour kept."""
    r, g, b = to_rgb(c)
    return to_hex((1 - f + f * r, 1 - f + f * g, 1 - f + f * b))


def ink(c):
    return {CHAMP: CHAMP_INK, PORCELAIN: PORC_INK}.get(c, c)


def ramp(name, *cs):
    return LinearSegmentedColormap.from_list(name, list(cs))


# ---------------------------------------------------------------- 1:1 type scale
W = 166.0                            # A4 text block at 22 mm margins
MM = 1 / 25.4
FS_TICK = 7.0                        # ticks, keys, small annotations
FS = 7.5                             # labels, category names
FS_T = 8.0                           # emphasised annotations
FS_L = 9.0                           # panel letters, Arial Bold
FS_BIG = 10.0                        # one headline number per panel at most
FLOOR = 7.0
PRINT_W = 180.0                      # Nature Methods double column; 166 mm canvas only scales up there
LW_AX, LW_THIN, LW_FOCUS = .45, .35, 1.0


def style():
    plt.rcParams.update({
        'font.family': 'Arial', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial',
        'font.size': FS, 'text.color': CHAR, 'axes.labelcolor': CHAR, 'axes.edgecolor': PEWTER,
        'xtick.color': CHAR, 'ytick.color': CHAR, 'axes.linewidth': LW_AX,
        'xtick.major.width': LW_AX, 'ytick.major.width': LW_AX, 'xtick.labelsize': FS_TICK,
        'ytick.labelsize': FS_TICK, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 1.6,
        'ytick.major.pad': 1.6, 'axes.labelpad': 2.0, 'axes.labelsize': FS, 'axes.facecolor': 'white',
        'figure.facecolor': 'white', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'lines.solid_capstyle': 'butt', 'axes.unicode_minus': True,
        'legend.frameon': False, 'savefig.bbox': None, 'savefig.pad_inches': 0.0,
    })


class Canvas:
    """A figure addressed in millimetres from the top-left corner."""

    def __init__(self, h, w=W):
        style()
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM), facecolor='white')
        self.c = self.fig.add_axes([0, 0, 1, 1])
        self.c.set(xlim=(0, w), ylim=(h, 0))
        self.c.axis('off')
        self.c.set_zorder(20)
        self.c.patch.set_alpha(0)

    def rect(self, x, y, w, h):
        return [x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h]

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes(self.rect(x, y, w, h), **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault('fontsize', FS)
        kw.setdefault('color', CHAR)
        return self.c.text(x, y, s, **kw)

    def letter(self, x, y, s):
        return self.text(x, y, s, fontsize=FS_L, fontweight='bold', va='top', ha='left')

    def relocate(self, axes, x, y, w, h):
        """Map a group of axes (rendered full-figure, e.g. by marsilea) into an mm box."""
        bx = [a.get_position() for a in axes]
        x0, y0 = min(b.x0 for b in bx), min(b.y0 for b in bx)
        x1, y1 = max(b.x1 for b in bx), max(b.y1 for b in bx)
        tx, ty, tw, th = self.rect(x, y, w, h)
        for a, b in zip(axes, bx):
            a.set_position([tx + (b.x0 - x0) / (x1 - x0) * tw, ty + (b.y0 - y0) / (y1 - y0) * th,
                            b.width / (x1 - x0) * tw, b.height / (y1 - y0) * th])


def clean(ax, left=True, bottom=True):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['left'].set_visible(left)
    ax.spines['bottom'].set_visible(bottom)
    ax.minorticks_off()
    return ax


def minus(s):
    return str(s).replace('-', '−')


def _texts(fig, skip=()):
    out = []
    for a in fig.axes:
        if not a.get_visible() or a in skip:
            continue
        items = list(a.texts)
        if a.axison:
            items += [a.xaxis.label, a.yaxis.label] + a.get_xticklabels() + a.get_yticklabels()
        out += [t for t in items if t.get_visible() and t.get_text().strip()]
    out += [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    return out


def check_layout(fig, allow=(), skip=(), size_only=()):
    """Every text >= FLOOR pt, no two text boxes overlap, nothing leaves the canvas, no dash glyphs."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    every = _texts(fig)
    errs = [f'small {t.get_fontsize():.2f}pt: {t.get_text()!r}' for t in every if t.get_fontsize() < FLOOR - 1e-6]
    errs += [f'dash glyph: {t.get_text()!r}' for t in every if any(ch in t.get_text() for ch in '–—')]
    texts = [t for t in _texts(fig, skip=tuple(skip) + tuple(size_only))]
    from matplotlib.text import Text
    boxes = [(Text.get_window_extent(t, rend), t.get_text()) for t in texts]
    for i, (b, s) in enumerate(boxes):
        if b.x0 < -.5 or b.y0 < -.5 or b.x1 > fw + .5 or b.y1 > fh + .5:
            errs.append(f'clipped: {s!r}')
        for b2, s2 in boxes[i + 1:]:
            if b.overlaps(b2) and (s, s2) not in allow and (s2, s) not in allow:
                errs.append(f'overlap: {s!r} x {s2!r}')
    assert not errs, '\n'.join(errs)
    sizes = [round(t.get_fontsize(), 2) for t in every]
    import collections
    FONT_TABLE.clear()
    FONT_TABLE.update(n=len(every), min_pt=min(sizes), max_pt=max(sizes),
                      min_pt_at_180mm=round(min(sizes) * PRINT_W / W, 2),
                      histogram={str(k): v for k, v in sorted(collections.Counter(sizes).items())})
    return len(every)


FONT_TABLE = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(fig, stem):
    """Vector PDF (TrueType) plus a 300 dpi PNG of the identical 166 mm canvas; font table beside them."""
    import json
    (HERE / f'{stem}_fonts.json').write_text(json.dumps(FONT_TABLE, indent=1) + '\n')
    pdf, png = HERE / f'{stem}.pdf', HERE / f'{stem}.png'
    fig.savefig(pdf, dpi=600, bbox_inches=None)
    fig.savefig(png, dpi=300, bbox_inches=None)
    plt.close(fig)
    return dict(pdf=pdf.name, png=png.name)
