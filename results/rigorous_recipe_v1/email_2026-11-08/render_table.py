"""Table 1 of the 2026-11-09 advisor email: the fusion step by step, Oct 22 vs now (GSP), with typeset equations.

Content = the version a subagent verified against the code and the papers on 2026-11-09 (see ALGORITHM_TABLE.md
history); here it is only re-expressed with LaTeX (matplotlib mathtext). Writes 00_algorithm_table.png and
ALGORITHM_TABLE.md (the same content, LaTeX in $...$) from ONE structure, so the two cannot drift apart.
  python render_table.py
"""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'mathtext.fontset': 'cm', 'font.family': 'DejaVu Sans'})

# A cell is a list of lines. A line starting with '$' is typeset math (may end with a plain-text note after '  #');
# any other line is wrapped prose.
NOTATION = [
    r'$t$ = step of answer $a$ ($n_a$ steps); dataset = all $N$ steps of one PRM $\times$ one benchmark; $x_{tj}$ = value of signal $j$;',
    r'$p_t = 1-\mathrm{reward}_t$ = PRM error probability, $\ell_t = \log\,(p_t/(1-p_t))$ its log-odds; $y_t=+1$ if step $t$ is an error, $\pi = P(y_t=+1)$ the error rate;',
    r'$z_a(\cdot)$ = z-score within answer $a$ (population SD).',
]
HEAD = ['Step', 'Previous (simple L-SML)', 'Now (GSP)', 'Why / source']
ROWS = [
    ['1. Preprocessing',
     ['PRM log-odds and the 16 telemetry channels, each z-scored within its answer:',
      r'$z_a(x_{tj}) = \frac{x_{tj} - \bar{x}_{a,j}}{\mathrm{sd}_{a,j}}$',
      r'columns: $z_a(\ell_t),\ z_a(x_{tj})$'],
     ['PRM enters twice; each telemetry channel gets one fixed rank-to-normal map over the dataset, then the '
      'within-answer z:',
      r'$\tilde{x}_{tj} = \Phi^{-1}\left(\frac{r_{tj} - 1/2}{N}\right)$  # r = rank of x among the N steps of the dataset',
      r'columns: $z_a(\ell_t),\ \ \frac{p_t-\bar{p}}{\mathrm{sd}(p)},\ \ z_a(\tilde{x}_{tj})$'],
     ['z-scoring within the answer hides how many errors the answer has; the raw PRM column keeps that level for '
      'the error-rate estimate.']],
    ['2. Grouping',
     ['L-SML [4] on the 16 telemetry channels; the PRM added by hand as a view of its own.'],
     ['L-SML [4] on all 18 columns, PRM included. The two PRM columns came out as a group of their own in 12 of 12 '
      'cells. Model for the covariance C (off the diagonal):',
      r'$C_{ij} = v^{\mathrm{on}}_i v^{\mathrm{on}}_j$  if  $c(i)=c(j)$',
      r'$C_{ij} = v^{\mathrm{off}}_i v^{\mathrm{off}}_j$  if  $c(i)\neq c(j)$',
      'c: spectral clustering of the Eq. 15 score matrix; K in {2..8} by the smallest Eq. 14 residual.'],
     ['[4] Lemma 1 (Eq. 10), Section 3, Algorithm 1. L-SML is the paper\'s model for signals that are not '
      'independent, like ours ([4] Section 2).']],
    ['3. Within-group fusion',
     [r'$s_{gt} = \sum_{j\in g} v_j\, z_a(x_{tj})$',
      r'$v$ = leading eigenvector of',
      r'$C_g - \mathrm{diag}(C_g)$  # i.e. with the diagonal set to 0'],
     ['Columns oriented by the sign of their correlation with the L-SML score, standardized over the dataset '
      '(x below). For groups of 3 or more:',
      r'$u = \mathrm{arg\,min}_u \sum_{i\neq j\in g} (C_{ij} - u_i u_j)^2$  # diagonal left free',
      r'$w_j = |u_j| \,/\, \sum_{k\in g} |u_k|$  # pairs and singletons: equal w',
      r'$s_{gt} = \sum_{j\in g} w_j\, x_{tj}$  # then standardized over the dataset',
      r'$\alpha_{gt} = +1$ if $\sum_{j\in g} w_j\, a_{tj} > 0$, else $-1$  # a = the own vote of each member (GAP, or p > 0.5); a tie counts as no error'],
     ['Parisi et al. [2]; [4] Lemma 1: within a group only the off-diagonal part is rank one, so the diagonal is '
      'fitted, not zeroed. A tie in the vote counts as "no error".']],
    ['4. Between-group fusion',
     [r'$S_t = \sum_g \lambda_g\, s_{gt}$',
      r'$\lambda$ = leading eigenvector of the covariance',
      r'of the group scores and $z_a(\ell_t)$,',
      r'with the diagonal set to 0'],
     ['From the group votes, [3] estimates without labels each group\'s sensitivity psi, specificity eta and the error rate pi:',
      r'$b = 2\pi-1,\quad \delta_g = \psi_g+\eta_g-1$',
      r'$\mathrm{Cov}(\alpha_g,\alpha_h) = (1-b^2)\,\delta_g\delta_h$',
      r'$\mathrm{E}[\bar{\alpha}_g\bar{\alpha}_h\bar{\alpha}_k] = -2b\,(1-b^2)\,\delta_g\delta_h\delta_k$  # centered votes',
      'Ranking:',
      r'$S_t = \sum_g \lambda_g\, s_{gt},\quad \lambda_g = \frac{1}{2}\left(\mathrm{logit}\,\psi_g + \mathrm{logit}\,\eta_g\right)$',
      'Posterior probability that step t is an error:',
      r'$q_t = \sigma\left(\mathrm{logit}\,\pi + \sum_g \log\frac{P(\alpha_{gt}\mid y=+1)}{P(\alpha_{gt}\mid y=-1)}\right)$'],
     ['[3] Section 4.1 (Eq. 13, 17) gives b and delta; Section 3 (Eq. 5) gives psi, eta. Sign fixed by the PRM group. '
      'lambda = half the log-odds weight of [3] Eq. 8-9, on continuous scores. [4] Section 4, Algorithm 2.']],
    ['5. How many steps to flag in an answer',
     ['GAP (always at least one flag):',
      r'$k_a = \mathrm{arg\,max}_{1\leq i\leq \min(\lceil n/2\rceil,\,n-1)}\ \left(S_{(i)} - S_{(i+1)}\right)$',
      'Q80: flag step t if',
      r'$z_a(S_t) > Q_{0.8}\left(z_a(S)\ \mathrm{over\ the\ dataset}\right)$'],
     ['The count comes from the estimated error probabilities of step 4, and can be 0:',
      r'$k_a = \mathrm{round}\left(\sum_{t\in a} q_t\right)$',
      r'flag the $k_a$ steps with the highest $S_t$'],
     ['Uses the estimated error rate and group accuracies instead of a fixed rule.']],
]

COLW = [1.45, 3.55, 5.55, 2.9]          # inches
WRAP = [14, 46, 74, 36]                 # characters, for prose
FS, MFS = 9.2, 10.0                     # prose / math font size
LH_T, LH_M, LH_M2, LH_N, PAD = 0.165, 0.24, 0.42, 0.16, 0.08  # line heights (in), padding
INK, INK2, GRID, HEADC, ZEBRA, ACC = '#0b0b0b', '#52514e', '#cfcec9', '#efeee9', '#f8f8f5', '#eb6834'


def lines_of(cell, width):
    out = []
    for ln in cell:
        if '$' in ln:                      # math or mixed text+math: one unwrapped line, note on its own line below
            m, _, note = ln.partition('  # ')
            tall = any(k in m for k in (r'\sum', r'\frac', r'\lceil'))
            out.append(('math', m, LH_M2 if tall else LH_M))
            if note:
                out.append(('note', note, LH_N))
        else:
            out += [('text', w, LH_T) for w in (textwrap.wrap(ln, width) or [''])]
    return out


def height(ls):
    return sum(h for _, _, h in ls) + 2 * PAD


cells = [[lines_of([h], w) for h, w in zip(HEAD, WRAP)]] + \
        [[lines_of([r[0]], WRAP[0])] + [lines_of(c, w) for c, w in zip(r[1:], WRAP[1:])] for r in ROWS]
heights = [max(height(c) for c in row) for row in cells]
W = sum(COLW); top = 0.55 + 0.24 * len(NOTATION) + 0.15; H = top + sum(heights) + 0.35

fig = plt.figure(figsize=(W + 0.3, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.15, W + 0.15); ax.set_ylim(H, 0); ax.axis('off')
ax.text(0, 0.12, 'Table 1. The fusion step by step: previous version (simple L-SML) vs now (GSP)', fontsize=13, color=INK, va='top')
for i, ln in enumerate(NOTATION):
    ax.text(0, 0.5 + 0.24 * i, ('Notation: ' if i == 0 else '') + ln, fontsize=FS, color=INK2, va='top')
y = top
for r, (row, h) in enumerate(zip(cells, heights)):
    x = 0
    for c, (ls, cw) in enumerate(zip(row, COLW)):
        fill = HEADC if r == 0 else (ZEBRA if r % 2 == 0 else 'white')
        ax.add_patch(Rectangle((x, y), cw, h, facecolor=fill, edgecolor=GRID, linewidth=0.7))
        yy = y + PAD
        for kind, txt, lh in ls:
            if kind == 'math':
                ax.text(x + PAD + 0.05, yy + lh / 2, txt, fontsize=MFS, va='center', color=INK)
            elif kind == 'note':
                ax.text(x + PAD + 0.25, yy + 0.01, txt, fontsize=FS - 1.3, va='top', color=INK2, style='italic')
            else:
                bold = r == 0 or c == 0
                ax.text(x + PAD, yy, txt, fontsize=FS, va='top', color=INK2 if c == 3 and r else INK,
                        fontweight='bold' if bold else 'normal')
            yy += lh
        x += cw
    y += h
ax.text(0, y + 0.1, '[2] Parisi, Strino, Nadler, Kluger, PNAS 2014.  [3] Jaffe, Nadler, Kluger, AISTATS 2015.  '
        '[4] Jaffe, Fetaya, Nadler, Jiang, Kluger, AISTATS 2016 (L-SML).', fontsize=FS - 1, color=INK2, va='top')
fig.savefig(HERE / '00_algorithm_table.png', dpi=200, facecolor='white')

# Markdown copy (LaTeX in $...$), same content.
md = ['# Table 1. The fusion step by step: previous version (simple L-SML) vs now (GSP)', '',
      'Verified against the code and the papers 2026-11-09; rendered by render_table.py.', '',
      'Notation: ' + ' '.join(NOTATION), '', '| ' + ' | '.join(HEAD) + ' |', '|' + '---|' * len(HEAD)]
cellmd = lambda cell: '<br>'.join(l.replace('  # ', ' (') + (')' if '  # ' in l else '') for l in cell)
for r in ROWS:
    md.append('| ' + ' | '.join([r[0]] + [cellmd(c) for c in r[1:]]) + ' |')
(HERE / 'ALGORITHM_TABLE.md').write_text('\n'.join(md) + '\n')
print('wrote 00_algorithm_table.png and ALGORITHM_TABLE.md', f'{W + 0.3:.1f} x {H:.1f} in')
