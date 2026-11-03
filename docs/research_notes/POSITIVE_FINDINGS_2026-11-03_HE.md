# ממצאים חיוביים מאז החומר האחרון למנחים (נכון ל-2026-11-03)

כל המספרים הועתקו מהקבצים שמצוינים ליד כל ממצא, ובדקתי אותם מדגמית מול המקור. ריפו: ענף
`claude/raw-null-gate-2026-10-30`. ה-commits האלה עדיין לא ב-GitHub, כי ה-push חסום בגלל ה-DLP. המחשב של
עומרי רואה אותם רק אחרי push, או אם מעתיקים את התיקיות ידנית.

## 1. מול מה משווים

- **המייל למנחים מ-2026-10-21:** `docs/meetings/advisor_status_2026-10-21/PRM_BOOSTING_STATUS.html`. השיטה בו
  היא CHAIN_N16 עם GAP, ו-CHAIN כבר מחוץ לתחום.
- **החומר האחרון: מצגת המתחרים מ-2026-10-29.** `docs/meetings/advisor_deck_2026-10-29/README.md`, ו-artifact
  `competitor_deck_v2`. היא מציגה AUTO ו-TELE16 עם GAP. לא מצאתי תיעוד שהמצגת עצמה נשלחה במייל.
- **מספרי הייחוס: AUTO עם GAP, PRMScore רשמי.** מקור:
  `results/prm_boost_math_rigor_v1/stage8/AUTO_FORCEDK_RESULTS.json` (commit `42d71daa`). כל הניסויים שבאו אחריו
  בודקים שהם משחזרים את המספרים האלה, דרך `S1.gate`.

| | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| PRMBench, AUTO+GAP | 69.865 | 70.176 | 69.063 | 65.925 |
| Socratic, AUTO+GAP | 65.476 | 60.411 | 63.454 | 57.658 |
| PRMBench, PRM לבד+GAP | 66.37 | 64.47 | 64.67 | 59.39 |
| Socratic, PRM לבד+GAP | 69.49 | 68.16 | 69.99 | 50.38 |

השורות של ה-PRM לבד לקוחות מ-`results/supervised_anchor_v1/SUMMARY.md`.

**הסתייגות חשובה לממצאים 1–2.** הם רצים על אנסמבל של 4 PRMs ו-4 backbones, כלומר 8 מצביעים, ולא על תא בודד של PRM
אחד מול backbone אחד. האנסמבל עצמו כבר עוקף את ה-AUTO הטוב ביותר: L-SML על 8 הצבעות בינאריות נותן 70.95, כלומר
‎+0.77 [+0.30, +1.23] מעל AUTO Qwen-72B (`results/binary_voters_ensemble_v1/SUMMARY.md`). ההשוואה לא שוות-עלות,
כי האנסמבל דורש 4 הרצות מודל לכל תשובה ו-AUTO דורש אחת. ה-"GAP" בממצאים האלה הוא GAP על דירוג האנסמבל.

## 2. ממצא 1: ה-PRM הגולמי כאומדן ספירה נפרד, לצד הדירוג המנורמל

**הטענה:**
- מספר הצעדים לסמן בכל תשובה נקבע מה-posterior הספקטרלי על 8 מצביעים: 4 הצבעות PRM גולמיות ו-4 הצבעות GAP של
  TELE16. הצבעה גולמית היא סף 0.5 אחד לכל הבנצ'מרק, בלי z-score בתוך התשובה. ב-PRMBench הכלל הוא reward < 0.5,
  וב-Socratic הוא PRMPROB > 0.5.
- הדירוג בתוך התשובה לא משתנה: L-SML על 8 הצבעות ה-GAP.
- לשם הקיצור אקרא לשיטה הזו REPLACE8.

| | GAP | REPLACE8 | הפרש (CI) | פרוטוקול |
|---|---|---|---|---|
| PRMBench | 70.97 | **72.15** | ‎+1.18 [+0.84, +1.54] | ביקורות קפואות, בסיס post-hoc |
| Socratic | 67.41 | **68.69** | ‎+1.29 [+0.77, +1.81] | קפוא לפני כל ציון Socratic |

- **הרווח לא בא מספירה כפולה.** ספירה כפולה בלי המידע הגולמי נותנת ‎+0.58, ושכפול הצבעות ה-PRM פוגע (‎−0.82).
  הרווח בא מהמידע ברמת התשובה שיש בציון הגולמי.
- **רק כאומדן ספירה נפרד.** הכנסת ה-PRM הגולמי לתוך הציון של AUTO לא עוזרת:
  - PRMBench: ‎−0.10 / ‎−0.11 / ‎−0.08 / ‎+0.33;
  - Socratic: ‎+0.74 / ‎−1.55 / ‎+0.26 / ‎−0.02.
  - מקור: `results/auto_raw_prm_v1/SUMMARY.md`.
- **הרחבה: לחלק את התקציב בין התשובות לפי סכום ההסתברויות הגולמיות** (`results/answer_allocation_v1`):
  - **Socratic: ‎+2.08 [+1.64, +2.57] מעל REPLACE8**, כלומר 70.78, ו-‎+3.37 מעל GAP. זה מעל ה-PRMs החזקים לבד
    (69.49, 69.99), אבל רק כנקודה בלי CI מזווג מולם.
  - PRMBench: ‎−1.48. שיעור לצעד במקום סכום (`results/rate_allocation_v1`) נותן אותה תמונה.
  - ב-PRMBench חלוקה שווה, אותו k לכל תשובה, עוקפת את כל האותות הגולמיים.
  - הזרוע המנצחת ב-Socratic היא הממוצע, ולא L-SML שהוגדר כזרוע הראשית.
- **מול הייחוס של המנחים:**
  - PRMBench: ‏72.15 מעל כל תא AUTO+GAP. כ-0.8 נקודה מזה באה מהאנסמבל עצמו, ואין CI מזווג ישיר מול AUTO.
  - Socratic: ‏68.69 מתחת ל-PRMs החזקים לבד. רק החלוקה ברמת התשובה (70.78) מעליהם.

**שחזור:** להריץ מתוך תיקיית התוצאה עם `.venv/bin/python`. כל הסקריפטים רצים על CPU.

| סקריפט | פלט | זמן |
|---|---|---|
| `results/raw_prm_count_v1/raw_count.py`, ואחריו `controls.py` | `RESULTS.json`, `CONTROLS.json` | 35 ש' |
| `results/raw_prm_count_socratic_v1/confirm.py` (מריץ גם את PRMBench ל-parity) | | 6 ש' |
| `results/answer_allocation_v1/alloc.py` | | 6 ש' |
| `results/rate_allocation_v1/rate.py` | | 8 ש' |
| `results/count_decomposition_v1/decompose.py` | | 7 ש' |
| `results/auto_raw_prm_v1/auto_raw.py` | | 106 ש' |

**Commits:** `573d4d57`, `4aa66997`, `20982b8b`, `be64325f`, `2b06d7e8`.

## 3. ממצא 2: האומד הספקטרלי (Parisi 2014 / Jaffe 2015) לספירת השגיאות

**הטענה:** מספר הצעדים לסמן נקבע מסכום ה-posterior הספקטרלי על 8 הצבעות ה-GAP, מעוגל. זה עדיף על GAP. האומד
הזה הוא גם המנוע של ממצא 1.

- **PRMBench: ‏71.72, ‏‎+0.74 [+0.40, +1.11] מעל GAP.** מקור: `results/binary_voters_ensemble_v1/prm_count.log`.
  - DS-EM על אותם 8: ‎+0.11, לא מובהק.
  - אותו אומד על 4 ה-PRMs בלבד: ‎−0.80.
- **Socratic: ‏‎+1.04 [+0.55, +1.53]**, כזרוע בתוך האישור הקפוא.
- **שיטת ההמרה לא משנה.** median, mode, expected-F1 וסף גלובלי נותנים כולם ±0.02. PACC לא מוסיף, וקצבים מ-200
  תוויות מוסיפים כ-‎+0.05 (`results/spectral_count_v1/SUMMARY.md`).

**הגבולות:**
- **האומד טועה באיכות המצביעים עצמם.** אף אחד מ-8 המצביעים לא נאמד בטווח 0.05. ההצבעות של TELE מתואמות בתוך כל
  מחלקה אמיתית (0.42–0.65), ולכן הרגישות שלהן מנופחת.
- **על backbone יחיד הוא מפסיד.** ב-SUB5 הוא מפסיד ב-8 מתוך 8 תאים (‎−0.5 עד ‎−1.2). מקור:
  `results/sub5_spectral_count_v1`, בדיקה post-hoc שעוד לא נכנסה ל-commit.
- **על 4 מצביעי AUTO:** ‎+0.17 [−0.12, +0.48] מעל ה-AUTO הטוב ביותר, לא מובהק. מקור:
  `results/auto_voters_ensemble_v1`, שלא נכנס ל-commit ואין לו פרוטוקול.
- **נקודת הפתיחה נבחרה בדיעבד.** הבחירה בספקטרלי עם סכום מעוגל נעשתה post-hoc, ו-`spectral_count_v1` לא מאשר
  אותה.

**השורה התחתונה:** האומד עובד כמנוע ספירה באנסמבל של כמה PRMs, ובעיקר כשההצבעות הגולמיות בפנים. על סט של
backbone יחיד הוא לא עובד.

**שחזור:**

| סקריפט | זמן |
|---|---|
| `results/binary_voters_ensemble_v1/prm_count.py` | 2 ש' |
| `results/spectral_count_v1/spec_count.py` | 912 ש' |

האומד עצמו נמצא ב-`spectral_utils/binary_view_estimation.py` (`spectral_binary`, `dawid_skene_binary`).
**Commit:** `573d4d57`.

## 4. ממצא 3: שגיאות באות ברצף, אבל שגיאה יכולה להופיע גם בלי שגיאה לפניה

**התיאור** (PRMBench, ‏6,211 תשובות שאינן תשובות ביקורת):
- **שגיאות באות ברצף.** P(שגיאה | הצעד הקודם שגוי) = **0.417**, לעומת **0.123** אחרי צעד נכון.
- **אבל רוב הרצפים קצרים.** אורכי הרצפים 1 / 2 / 3 צעדים מהווים 0.596 / 0.254 / 0.110 מהרצפים. כלומר ברוב המקרים
  השגיאה מופיעה לבד, בלי שגיאה לפניה.
- **GAP מחמיץ את השכנים.** צעד שלא סומן ונמצא ליד סימון של GAP שגוי ב-0.190 מהמקרים (N=16,197), לעומת 0.075
  בשאר הצעדים (N=53,845).
- **אבל שכן מסומן הוא לא סימן לשגיאה.** צעד מסומן מבודד לא גרוע יותר מצעד מסומן בתוך בלוק (0.468 מול 0.430).
- **מקור:** `docs/experiments/NEIGHBOR_READOUT_PREREG_2026-11-01.md`, שורות 22–28 (commit `9673486c`). המסמך אומר
  שהמספרים חושבו ב-session ולא שמר להם סקריפט.
  - הקלטים: `results/advisor_completion_2026-10-11/inputs/population.npz`,
    `results/thinkfix_rescore_v1/prmscore_inputs/bank_N16.npz`.
  - אין להם CI, והם לא חושבו על Socratic.

**המנגנון** (`results/neighbor_readout_v1/NEGATIVE_RESULT.md`, Step 485):
- **השכנים משפרים את הדירוג בתוך התשובה.** ה-within-AUC במקסימום של LIFT הוא 0.850 / 0.859 / 0.833 / 0.785, לעומת
  0.838 / 0.843 / 0.816 / 0.775 בלי שכנים (CHAIN).
- **עם מספר סימונים קבוע הם כמעט לא מוסיפים:** לכל היותר ‎+0.08 PRMScore. כששינוי מספר הסימונים משתמש בתוויות,
  הרווח מגיע עד ‎+0.57.
- **הגרסאות בלי תוויות נכשלו.** ה-HMM סופר פי 2–3 יותר מדי.

**Markov DS count** (`results/markov_ds_count_v1`, Step 486, ‏hashes קפואים, commit `d53394f5`):
- היעד הראשי, שגיאת הספירה, נכשל: 0 מתוך 4.
- PRMScore רשמי עלה ב-3 תאים, שהודגשו אחרי קריאת התוצאות (`CONTRASTS.csv`). ההפרשים הם MDS מינוס GAP:

| תא | MDS − GAP (CI) |
|---|---|
| PRMBench, ‏AUTO, ‏PURE | ‎+0.638 [+0.430, +0.856] |
| PRMBench, ‏TELE16, ‏PURE | ‎+0.668 [+0.437, +0.894] |
| Socratic, ‏TELE16, ‏Qwen-7B | ‎+0.61 [+0.07, +1.15] |

ב-CSV הערך של Socratic שמור כשבר, ‏0.0061.

**השורה התחתונה:** כתיאור, זו עובדה מוצקה ב-PRMBench, ויש לה השפעה אמיתית על הדירוג. שום שיטה בלי תוויות עוד לא
הפכה אותה לרווח עקבי ב-PRMScore.

**שחזור:**
- `results/neighbor_readout_v1/run.py fit 8`, ואחריו `run.py evaluate`. הקובץ `arms_extension.py` מוסיף את AUTO
  ו-SUB5. המודול: `spectral_utils/neighbor_readout.py`.
- `results/markov_ds_count_v1/run.py fit 9`, ואחריו `run.py evaluate`. המודולים:
  `spectral_utils/markov_ds_count.py`, `spectral_utils/prm_anchored_lsml.py`.

## 5. ממצא 4, משתמש בתוויות: fusion מפוקח עם כ-50 תוויות מאותו בנצ'מרק (Step 487)

- **PRMBench.** LR מלא על [PRM, 16 ערוצים] עוקף את AUTO מ-50 / 50 / 100 / 50 תשובות מתויגות (`results/supervised_budget_v1/SUMMARY.md`).
  - הרווח עם 50 תוויות: ‎+0.40 / ‎+1.06 / ‎+0.08 / ‎+0.93.
  - הרווח עם כל התוויות: ‎+1.58 / ‎+2.11 / ‎+1.32 / ‎+2.56.
- **ב-Socratic הרווח הוא בעיקר מיקום הצעד** (`results/supervised_position_v1`).
- **תוויות מבנצ'מרק אחר לא עוברות.**

**שחזור:**

| סקריפט | זמן |
|---|---|
| `results/supervised_anchor_v1/anchor.py` | 98 ש' |
| `results/supervised_budget_v1/budget.py` | 726 ש' |
| `results/supervised_position_v1/position.py` | 665 ש' |

**Commit:** `40ef9b78`.

## 6. ממצאי מנגנון קטנים

- **פירוק הפער** (`results/count_decomposition_v1`, משתמש בתוויות). הפער עד הספירה האמיתית הוא בחלוקה בין
  התשובות, ולא בתקציב הכולל. תיקון החלוקה סוגר 97% ב-PRMBench ו-50% ב-Socratic. תיקון התקציב סוגר 0% ו-13%.
- **מיזוג 8 מצביעים בינאריים עוקף כל מצביע בודד:** ‎+1.26 [+0.78, +1.73]. אבל L-SML לא עוקף הצבעת רוב (‎−0.43).

## 7. נתונים ושרשרת imports, לשחזור במחשב אחר

**נתונים:**
- `E.load(bench, prm)` קורא מ-`COLLECTION_DATA`. ברירת המחדל: `/Users/osegev/Desktop/hd_collection_data`.
- PRMBench:
  - `prmbench/ABL5_SCORES_<prm>.npz`: זרועות `score__*`, ‏`reward`, ‏`native_error_flag`, ‏`offsets`.
  - `prmbench/ABL5_CHANNELS_<prm>.npz`.
  - תוויות: `results/advisor_completion_2026-10-11/inputs/prmbench_meta.json`.
- Socratic:
  - `socratic/SCORES_<prm>.npz`. ל-7B הקובץ נקרא `qwen_prm`. הזרועות כוללות `PRM`, ‏`PRMPROB`, ‏`TELE_N16`.
  - `socratic/SCORES_<prm>_CHANNELS.npz`.
  - תוויות: `results/remote_claims_replay_2026-10-15/inputs/socratic_gold.json`.
- `raw_count.py` מקודד קשיח את `DATA = /Users/osegev/Desktop/hd_collection_data/prmbench`. במחשב אחר צריך לשנות
  את הנתיב.

**שרשרת ה-imports של ממצאים 1–2**, כל שלב מייבא את הבא:
1. `rate.py`
2. `alloc.py`
3. `decompose.py`
4. `confirm.py`
5. `raw_count.py`
6. `spectral_count_v1/spec_count.py`
7. `count_calibration_v1/calib.py`
8. `binary_voters_ensemble_v1/ensemble.py`
9. `supervised_anchor_v1/anchor.py`
10. `prm_boost_math_rigor_v1/common.py` ו-`stage8_auto_forced_k.py`
11. `tests/lever_imports.py` ו-`results/prm_boost_collection_v1/evaluate_collection.py`
12. `spectral_utils`: ‏`prmbench`, ‏`fusion_utils`, ‏`binary_view_estimation`, ‏`external_generalization`

לכן לשחזור צריך את כל תיקיות ה-results האלה, ולא רק את התיקייה של הניסוי.

## 8. התוצאות השליליות של אותה תקופה, בשורה לכל אחת

- **Raw-null gate:** כל 20 הבדיקות נכשלו (`raw_null_gate_v1`, `raw_null_gate_v1b`).
- **DS gate:** השכיחות המשוערת יצאה 0.85–1.0 בכל התאים.
- **כיול:** אף מקור בלי תוויות לא נותן הסתברויות. גם המרות אחרי Platt מפסידות ל-GAP ב-20 מתוך 20 (`count_calibration_v1`).
- **4 הצבעות PRM גולמיות לבד:** ‎−0.24 מול GAP.
- **AUTO עם PRM לא מנורמל:** אין שיפור עקבי.
- **חלוקה לפי אות גולמי ב-PRMBench:** סכום ‎−1.48, שיעור לצעד ‎−1.46.
- **ספירה ספקטרלית על SUB5:** מפסידה ב-8 מתוך 8.
- **העברת תוויות בין בנצ'מרקים:** לא עובדת.
- **L-SML מול ממוצע פשוט או הצבעת רוב:** L-SML לא מוסיף.
