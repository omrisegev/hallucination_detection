#!/bin/bash
# Submit ReTraceQA jobs on AIRCC (login node). Needs a /preflight PASS in the same session (CLAUDE.md).
#   bash submit_rtq.sh gates                       cpu_gates.py for all 8 readers in the job container
#   bash submit_rtq.sh donors GEN [LIMIT]          one donor job (LIMIT = smoke)
#   bash submit_rtq.sh reader READER [VS] [DEP]    one telemetry job (VS default "CR+V3+V4"; DEP = afterany job id)
# Refuses a duplicate job name. Prints "<name> <job id>".
set -euo pipefail
RTQ_PKG=$(cd "$(dirname "$0")/.." && pwd)
source $RTQ_PKG/aircc/common_rtq.sh
[ "$Q" = "$RTQ_PKG" ] || { echo "common_rtq.sh Q=$Q but this package is at $RTQ_PKG" >&2; exit 2; }
need() { for f in "$@"; do test -e "$f" || { echo "MISSING $f" >&2; exit 2; }; done; }
need $HD_ROOT/cluster/run_prmbench_prm_telemetry.py $W/inputs/answers.json $S/wheelhouse/tf_thinkfix_20261010
mkdir -p $S/logs
sub() {   # name sbatch-file export-list dep
  if [ -n "$(squeue -h -u $USER -n $1 2>/dev/null)" ]; then echo "REFUSING: $1 is queued or running" >&2; exit 1; fi
  sbatch --parsable -A $ACCT -p $PART --qos=$QOS --job-name=$1 --output=$S/logs/%x_%j.out ${4:+--dependency=afterany:$4} \
    "--export=ALL,RTQ_PKG=$RTQ_PKG,$3" $2
}
case "${1:?gates|donors|reader}" in
  donors) G=${2:?GEN}; snapshot $(hub_of $G) >/dev/null
          j=$(sub rtqd_${G}${3:+_smoke} $Q/aircc/job_donors.sbatch "GEN=$G${3:+,LIMIT=$3}"); echo "rtqd_$G $j" ;;
  gates)  j=$(sub rtq_gates $Q/aircc/job_gates.sbatch "GATES=1"); echo "rtq_gates $j" ;;
  reader) Rd=${2:?READER}; snapshot $(hub_of $Rd) >/dev/null
          need $PB_BUILD $PB_MASK $PB_NAMES $DIGIT_PY $X/extract_steps.py $X/aircc/pb_graft.py
          j=$(sub rtq_$Rd $Q/aircc/job_rtq.sbatch "READER=$Rd,VS=${3:-CR+V3+V4}${PREFIX_TOL:+,PREFIX_TOL=$PREFIX_TOL}${GATE_REL:+,GATE_REL=$GATE_REL}" ${4:-}); echo "rtq_$Rd $j" ;;
  *) echo "bad mode $1" >&2; exit 2 ;;
esac
