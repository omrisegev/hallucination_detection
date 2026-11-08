# Answer-level gate for GSP on ProcessBench (2026-11-09)

Development evidence. ProcessBench, 4 PRMs, one PRM per cell. Script `run.py` (design in its docstring, fixed before
the run); numbers `RESULTS.json`. Oracle rows use the labels and are upper bounds, not methods. Cells are written
Qwen-7B / Qwen-72B / PURE / RLHFlow.

## Reading

### 1. A perfect gate does not make GSP beat the PRM on ProcessBench

| | F1 |
|---|---|
| Oracle gate, GSP location (its count) | 72.2 / 76.4 / 50.9 / 28.7 |
| PRM alone | 72.9 / 78.2 / 52.6 / 29.2 |
| Oracle gate, PRM location | 81.8 / 84.9 / 64.0 / 41.6 |

With the oracle gate GSP stays below the PRM alone on 3 PRMs. The same oracle gate with the PRM's own location gives
81.8 / 84.9 / 64.0 / 41.6. The second weak link on ProcessBench is therefore the location rule, not only the gate.

### 2. Why the location is weaker

GSP's rank orders the steps by how erroneous they look; it does not ask which error is first. With the oracle gate,
on the erroneous answers:

| PRM | GSP count: early / exact / late | GSP top-1: early / exact / late | PRM first-crossing: early / exact / late |
|---|---|---|---|
| Qwen-7B | 21 / 54 / 24% | 7 / 45 / 48% | 14 / 67 / 19% |
| Qwen-72B | 16 / 60 / 23% | 5 / 48 / 47% | 20 / 72 / 8% |

- **GSP top-1** misses late in about half the answers. Later steps of a wrong solution often look more erroneous than
  the first error.
- **The PRM's rule** is "the first step whose reward falls below .5": a first crossing of an absolute threshold. That
  is the shape of ProcessBench's target.

The within-answer AUC of Step 521 (.936 vs .939) compares the first error only with the steps before it, so it does
not see this.

### 3. The label-free mixture gate failed

The 2-component full-covariance Gaussian mixture on the un-normalized answer features did not separate erroneous from
correct answers:
- It split off a small cluster of 2-7% of answers. These are short answers (median 4-5 steps, against 7).
- Its error share is not low: 31% / 10% / 31% / 38%.
- The gate opens on 93-98% of answers, so F1 is 9.8 / 13.1 / 6.9 / 17.2 even with the PRM's location.

For comparison, the PRM's own gate is right on 86 / 95 / 71 / 78% of erroneous answers and on 89 / 86 / 84 / 62% of
correct ones.

### 4. What this means

On ProcessBench, GSP needs two things the PRM has by construction:
- a "no error" decision;
- a first-crossing location on an absolute, calibrated scale.

Both require a per-step score on an absolute scale. GSP's scores are relative to the answer.

## F1 per rule

| rule | access | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|---|
| PRM native | label-free | 72.9 | 78.2 | 52.6 | 29.2 |
| GSP, PRM gate + count (Step 521) | label-free | 69.7 | 75.6 | 42.6 | 29.8 |
| oracle gate, GSP count | oracle | 72.2 | 76.4 | 50.9 | 28.7 |
| oracle gate, GSP top-1 | oracle | 65.1 | 67.4 | 57.5 | 45.1 |
| oracle gate, PRM first crossing | oracle | 81.8 | 84.9 | 64.0 | 41.6 |
| PRM gate, GSP count | label-free | 64.7 | 70.4 | 37.9 | 21.1 |
| PRM gate, GSP top-1 | label-free | 57.2 | 61.8 | 43.3 | 31.8 |
| mixture gate, GSP count | label-free | 9.6 | 12.8 | 6.7 | 13.0 |
| mixture gate, PRM first crossing | label-free | 9.8 | 13.1 | 6.9 | 17.2 |
