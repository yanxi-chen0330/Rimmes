#!/usr/bin/env bash
# Submit stage 2 to Slurm.
#
#   slurm/stage2_submit.sh               probabilities -> postprocessing, and the five method tasks
#   slurm/stage2_submit.sh combination   the combination task of every subject
#
# Settings: see slurm/common.sh. Every task runs on the GPU: the audit of the postprocessing
# task re-predicts the XGBoost model of the probabilities task and must reproduce its stored
# outputs bit for bit, so on a cluster with several GPU models set RIMMES_GPU_GRES to one model.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
mode="${1:-single}"
case "$mode" in single|combination) ;; *) echo "unknown mode $mode" >&2; exit 2 ;; esac

task() {  # task KIND DEPENDENCY TASK SUBJECT
  submit "$1" "$2" "$3-$4" stage2 task "${paths[@]}" --task "$3" --holdout "$4"
}

list="$(subjects stage2)"  # stops here if the subjects cannot be listed
while IFS= read -r subject; do
  if [[ "$mode" == combination ]]; then
    echo "$subject combination: job $(task gpu "" combination "$subject")"
    continue
  fi
  job="$(task gpu "" probabilities "$subject")"
  echo "$subject probabilities: job $job"
  echo "$subject postprocessing: job $(task gpu "$job" postprocessing "$subject")"
  for name in multiscale gait_periodicity inclination class_weighting hierarchical; do
    echo "$subject $name: job $(task gpu "" "$name" "$subject")"
  done
done <<< "$list"
