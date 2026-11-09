"""Render the 5-step algorithm table of EMAIL_DRAFT.md (section 2) as an image for the advisor email.

The table text is read from ALGORITHM_TABLE.md (verified against code and papers, 2026-11-09), so the image and the
draft cannot drift apart. Only typography changes here (e.g. 'Phi^-1' -> 'Φ⁻¹', 'abs(u)' -> '|u|').
  python render_table.py  -> 00_algorithm_table.png
"""
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
md = (HERE / 'ALGORITHM_TABLE.md').read_text()
notation = re.search(r'^Notation: .*$', md, re.M).group(0)
rows = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in md.splitlines()
        if ln.startswith('|') and not ln.startswith('|---')]
head, body = rows[0], rows[1:]
assert len(head) == 5 and len(body) == 5 and all(len(r) == 5 for r in body), (head, len(body))

SUBS = [('Φ^-1', 'Φ⁻¹'), ('x~', 'x̃'), ('^2', '²'), ('abs(u_j)', '|u_j|'), ('abs(u)', '|u|'), (' - ', ' − '),
        ('-1 (a tie', '−1 (a tie'), ('+1 / -1', '+1 / −1'), ('= -2b', '= −2b'), ('2π - 1', '2π − 1'),
        ('n - 1', 'n − 1'), ('else -1', 'else −1'), ('= -1]', '= −1]')]


def tidy(s):
    for a, b in SUBS:
        s = s.replace(a, b)
    return s


WIDTH = [16, 34, 34, 58, 34]           # wrap width per column, characters
COLW = [1.35, 2.75, 2.75, 4.6, 2.75]   # column width, inches
FS, LH, PAD = 8.6, 0.158, 0.07        # font size, line height (in), cell padding (in)
INK, INK2, GRID, HEAD, ZEBRA, ACC = '#0b0b0b', '#52514e', '#cfcec9', '#efeee9', '#f8f8f5', '#eb6834'

wrap = lambda s, w: sum((textwrap.wrap(p, w) or [''] for p in tidy(s).split('\n')), [])
cells = [[wrap(c, w) for c, w in zip(r, WIDTH)] for r in [head] + body]
heights = [max(len(c) for c in r) * LH + 2 * PAD for r in cells]
note = textwrap.wrap(tidy(notation), 190)
W = sum(COLW); top = 0.55 + len(note) * LH; H = top + sum(heights) + 0.25

fig = plt.figure(figsize=(W + 0.3, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.15, W + 0.15); ax.set_ylim(H, 0); ax.axis('off')
ax.text(0, 0.12, 'The fusion step by step: Oct 22 vs now (GSP)', fontsize=12.5, color=INK, va='top',
        fontfamily='DejaVu Sans')
for i, ln in enumerate(note):
    ax.text(0, 0.42 + i * LH, ln, fontsize=FS - 0.6, color=INK2, va='top', fontfamily='DejaVu Sans')
y = top
for r, (row, h) in enumerate(zip(cells, heights)):
    x = 0
    for c, (lines, cw) in enumerate(zip(row, COLW)):
        fill = HEAD if r == 0 else (ZEBRA if r % 2 == 0 else 'white')
        ax.add_patch(Rectangle((x, y), cw, h, facecolor=fill, edgecolor=GRID, linewidth=0.7))
        bold = r == 0 or c == 0
        col = ACC if (r == 0 and c == 3) else INK
        for k, ln in enumerate(lines):
            ax.text(x + PAD, y + PAD + k * LH, ln, fontsize=FS, va='top', color=col, fontfamily='DejaVu Sans',
                    fontweight='bold' if bold else 'normal')
        x += cw
    y += h
ax.text(0, y + 0.08, 'References as in the email: [2] Parisi et al. 2014, [3] Jaffe, Nadler, Kluger 2015, '
        '[4] Jaffe et al. 2016 (L-SML).', fontsize=FS - 0.8, color=INK2, va='top')
fig.savefig(HERE / '00_algorithm_table.png', dpi=200, facecolor='white')
print('wrote 00_algorithm_table.png', f'{W + 0.3:.1f} x {H:.1f} in')
