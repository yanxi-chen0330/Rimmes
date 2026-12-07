#!/usr/bin/env bash
# Submit stages 3 and 4 as a chain of Slurm jobs:
#   stage3 train -> stage3 predict -> stage3 report -> stage4 predict -> stage4 report
#
#   slurm/stage3_4_submit.sh
#
# Settings: see slurm/common.sh (GPU resources for every step).
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

previous=""
for step in "stage3 train" "stage3 predict" "stage3 report" "stage4 predict" "stage4 report"; do
  read -r command action <<< "$step"
  previous="$(submit gpu "$previous" "$command-$action" "$command" "$action" "${paths[@]}")"
  echo "$command $action: job $previous"
done
