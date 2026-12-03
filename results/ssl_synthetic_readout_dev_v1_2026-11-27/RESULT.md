# Synthetic readout calibration: completed, joint success criterion not met

Original dev-only standalone 16-feature recipe preserved. No inference, test
evaluation, package installation, commit or push. Phase1 selected readouts and
tau without opening real correctness fields; independent audits passed.

## Scope

Local top48 and stored all-token mean/median/p90 support nine readouts for the
eleven token channels. Five step channels, including realized_z and realized_drv,
stay fixed. Expected Drive V3 run folders lacked ordered trace files; this is
not a completed joint recalibration of the three surprise-derived channels.
See TELEMETRY_AUDIT.json for inspected paths, sizes and available schemas.

Question groups were partitioned40/20/20/20 for readout fit, validation,
threshold calibration and primary evaluation. Fusion/reference transforms
retain original transductive access to all unlabeled real-dev features.
V3/V4 pairs were screened to token-length ratio[.8,1.25]. Mean and L-SML arms
use identical banks and matched calibration access. Frozen-current flags are
context only because their original calibration used more/different pairs.

## Results

Primary evaluation ProcessBench:343 answers/287 question groups. Selected
L-SML40.4187 F1 versus matched top10 L-SML41.4552, delta−1.0365,
paired95%CI[−7.8295,+5.7904]. Selected mean38.8390 versus top10 mean36.5330.
Frozen-current context41.2571. No demonstrated improvement.

Primary evaluation PRMBench:638 officially scored answers/8271 steps, from
716 exported answers/71 groups. Selected L-SML70.6493 PRMScore versus matched
top10 L-SML68.7259, delta+1.9234,[+.5125,+3.2595]. Selected mean69.5747 versus
top10 mean69.1053. Frozen-current context71.0049, which selected L-SML does NOT
beat. No claim of improvement over the original frozen method.

Secondary full dev: ProcessBench current43.6362, matched top1043.6618,
selected43.2537; top10/selected means42.1171/40.6958. PRMBench current68.9099,
matched top1067.2930, selected68.8106; means67.0685/67.7590. Full-dev includes
readout-selection/validation/calibration parents and remains descriptive.

Selected L-SML vs selected mean on primary groups: PB+1.5796,
[−3.5493,+6.7039]; PRMB+1.0746,[−.3813,+2.4638]. Neither primary interval
establishes a fusion advantage. All intervals use2000 paired question-group
draws, fixed fitted parameters; all draws met official estimability rules.

## What worked and what did not

Mean nuisance association on reserved REAL evaluation groups fell from.2552
to.1186 on PB and.2099 to.1210 on PRMB (rank-response weighted OLS R2 averaged
over11channels/two heads). This association reduction is not proof of harmful
nuisance removal or conditional independence.

Seven token readouts changed on PB, five on PRMB. Per-channel and combined-bank
validation preservation guards passed. On subsequently opened SYNTHETIC
evaluation groups the same per-feature guard did not hold for chosen_surprisal,
logprob_margin,bocpd_p0 on PB and energy_innovation on PRMB. These held-out
outcomes did not trigger any reselection or parameter changes.

Primary positive PRMB matched-baseline result coexists with no gain over the
frozen reference and no joint PB/PRMB success. The experiment does not justify
replacing the frozen recipe. It tests one bounded selection protocol rather
than closing all readout adaptation approaches.

## Reproducibility

PROTOCOL.md defines all choices. PHASE1_FREEZE.json preserves the label-free
selection boundary. PHASE1_MANIFEST.json, DEPENDENCY_PROVENANCE.json and
TELEMETRY_AUDIT.json record sources and scope. RESULT.json has every metric,
contrast, nuisance and reserved synthetic response; phase1 includes all
candidate guard records. audit/REVIEW_PROTOCOL.md, REVIEW_PHASE1.md and
REVIEW_FINAL.md document independent review. FINAL_NUMERICAL_AUDIT.json
reproduces all20method/panel metric points/intervals and20contrasts to7.11e−15.

Non-affecting frozen edge-policy discrepancy: response SD denominator uses
max(SD,1e−12) whereas prose says tiny SD uses1. Actual inspected SDs exceed.7;
auditor found no affected current selection. Preserve this run and align the
edge policy before any future version. No source labels were repaired.
