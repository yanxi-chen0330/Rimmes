#!/usr/bin/env bash
# Submit stage 1 to Slurm: two schemes for each of the eight held-out subjects,
# then the aggregation once all of them have finished.
#
#   slurm/stage1_submit.sh
#
# Settings: see slurm/common.sh (GPU resources for the folds).
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

list="$(subjects stage1)"  # stops here if the subjects cannot be listed
jobs=()
while IFS= read -r subject; do
  for scheme in xgboost multiscale; do
    job="$(submit gpu "" "stage1-$scheme-$subject" stage1 fold "${paths[@]}" \
      --scheme "$scheme" --holdout "$subject")"
    echo "$subject $scheme: job $job"
    jobs+=("$job")
  done
done <<< "$list"
echo "aggregate: job $(submit cpu "$(IFS=:; echo "${jobs[*]}")" stage1-aggregate \
  stage1 aggregate "${paths[@]}")"
