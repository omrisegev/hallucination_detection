# Omri's decision on the Stage 2 result, 2026-12-02

Recorded by Claude from Omri's message in the session that ran Stage 2 (tag `corrected-global-stage2`).

## What the pre-declared rule gave

- ProcessBench test, 1,705 answers in 1,419 question groups: F1 43.34 -> 44.83, +1.49, 95% CI [-0.13, +3.18].
  The success bar in `PROTOCOL.md` was a lower bound above 0, so the rule's verdict is "promising, unconfirmed".
- PRMBench test, 3,470 answers: -0.10 [-0.28, +0.07]. This passes the -0.50 non-inferiority margin.
- Source: `RESULT_TEST.json` (`primary`).

## Omri's decision

Omri treats the result as confirmed: "מבחינתי זה מאושר. רווח סמך כזה הוא חיובי מבחינתי" (for me this is confirmed; a
confidence interval like this is positive for me).

The corrected global score therefore becomes the candidate recipe that the protocol names for a pass,
`SynCal-corrected-global-v1`. It comes from Omri's decision, not from the pre-declared rule.

## What does not change

- `RESULT_TEST.json` keeps the rule's verdict, and `PROTOCOL.md` is unchanged (both are hash-checked).
- The evidence is retrospective, because both test sides were used before. The protocol's next step for a candidate,
  untouched confirmation data, still applies.
- When the number is reported, the interval is stated as it is: it includes 0, with the lower bound at -0.13.
- The change point stays a secondary, descriptive arm. The protocol decides on it only on untouched data.

## The recipe, as frozen in Stage 0

| part | what is used |
| --- | --- |
| GAP candidates and within-answer score | SynCal's, unchanged |
| corrected columns | chosen_surprisal, realized_z and realized_drv (2, 11, 12) |
| correction | answer-z minus the dev median for the step position, positions capped at 9 |
| global score | RankGauss reference and L-SML weights fitted on the corrected dev matrix |
| threshold | SynCal's operating point on the same pool: the count of flagged answers (ProcessBench) or flagged steps (PRMBench) |
| code and hashes | `run.py` (`predict`) and `FREEZE.json` |

The threshold borrows SynCal's count on the original representation, so the recipe still needs the original global
score and is not standalone. The standalone calibration tested on dev (`corrected_global_recalibrated`, 43.77 F1)
did not keep the gain.
