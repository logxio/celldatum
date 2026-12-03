"""Self-audit of the release figures: PDF fonts (Type3, family, smallest printed span), green pixels, CVD colour separation.

Printed size is read from the PDF itself (canvas = page, placed 1:1 at 166 mm; x1.084 at 180 mm).
"""
import colorsys
import json
import sys
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editorial_style as V
from editorial_style import MIDNIGHT, PORCELAIN, IRIS, PLUM, TERRA, CHAMP, PEWTER, CHAR, tint

HERE = Path(__file__).resolve().parent
STEMS = ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'ext_fig1_basis']
MACHADO = {  # Machado, Oliveira & Fernandes 2009, severity 1.0, linear RGB
    'protan': [[.152286, 1.052583, -.204868], [.114503, .786281, .099216], [-.003882, -.048116, 1.051998]],
    'deutan': [[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.011820, .042940, .968881]],
    'tritan': [[1.255528, -.076749, -.178779], [-.078411, .930809, .147602], [.004733, .691367, .303900]]}
# categorical series colours that share a panel somewhere in the set
SERIES = {'midnight': MIDNIGHT, 'midnight 60%': tint(MIDNIGHT, .6), 'slate': V.SLATE, 'iris': IRIS, 'porcelain': PORCELAIN,
          'pewter': PEWTER, 'plum': PLUM, 'plum 50%': tint(PLUM, .5), 'terracotta': TERRA, 'champagne': CHAMP,
          'terracotta 35%': tint(TERRA, .35), 'champagne 45%': tint(CHAMP, .45), 'charcoal': CHAR}


def lin(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def lab(rgb_lin):
    M = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]])
    xyz = M @ rgb_lin / np.array([.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def hexrgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


SETS = {  # colour sets that share one panel
    'fig6 operators': ['midnight', 'midnight 60%', 'iris', 'porcelain', 'slate', 'plum 50%', 'plum'],
    'fig4d methods': ['charcoal', 'midnight', 'midnight 60%', 'iris', 'slate', 'porcelain', 'plum 50%', 'champagne 45%',
                      'terracotta 35%', 'plum', 'champagne', 'terracotta'],
    'fig4d middle+right key': ['charcoal', 'midnight', 'midnight 60%', 'iris', 'porcelain', 'plum 50%', 'plum'],
    'fig4 a-c and fig5 emitters': ['midnight', 'terracotta', 'champagne', 'plum', 'porcelain', 'iris']}


def cvd_table(names):
    out = {}
    for kind, m in [('normal', np.eye(3))] + [(k, np.array(v)) for k, v in MACHADO.items()]:
        L = {n: lab(np.clip(m @ lin(hexrgb(SERIES[n])), 0, 1)) for n in names}
        pairs = [(float(np.linalg.norm(L[a] - L[b])), a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        pairs.sort()
        out[kind] = dict(min_dE=round(pairs[0][0], 1), closest=f'{pairs[0][1]} / {pairs[0][2]}',
                         next=[f'{p[1]} / {p[2]} {p[0]:.1f}' for p in pairs[1:4]])
    return out


def green_pixels(png):
    a = np.asarray(Image.open(png).convert('RGB'), float) / 255
    mx, mn = a.max(-1), a.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    d = np.maximum(mx - mn, 1e-9)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    green = (h >= 70) & (h <= 180) & (s >= .2) & (mx >= .2)
    return int(green.sum()), a.shape[1], a.shape[0]


def pdf_fonts(pdf):
    doc = fitz.open(pdf)
    page = doc[0]
    fonts = page.get_fonts(full=True)
    sizes, words = [], []
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            for s in l['spans']:
                if s['text'].strip():
                    sizes.append(round(s['size'], 2))
                    words.append(s['text'])
    w_mm = page.rect.width / 72 * 25.4
    return dict(page_mm=[round(w_mm, 1), round(page.rect.height / 72 * 25.4, 1)],
                fonts=sorted({f[3] for f in fonts}), font_types=sorted({f[2] for f in fonts}),
                type3=sum(f[2].lower() == 'type3' for f in fonts), spans=len(sizes),
                min_pt_166mm=min(sizes), min_pt_180mm=round(min(sizes) * V.PRINT_W / w_mm, 2),
                jargon=[w for w in words if any(k in w for k in ('AnchorBoost', 'legacy', 'anchor', 'TabPFN',
                                                                 'celldatum.basis', 'identity'))])


report = dict(cvd={k: cvd_table(v) for k, v in SETS.items()}, figures={})
for st in STEMS:
    pdf, png = HERE / f'{st}.pdf', HERE / f'{st}.png'
    if not pdf.exists():
        report['figures'][st] = 'missing'
        continue
    g, w, h = green_pixels(png)
    report['figures'][st] = dict(pdf=pdf_fonts(pdf), png_px=[w, h], green_pixels_70_180deg=g)
(HERE / 'audit_figures.json').write_text(json.dumps(report, indent=1) + '\n')
print(json.dumps(report, indent=1))
