#!/usr/bin/env bash
# Submit the base classifier selection or the sensitivity analysis to Slurm: every
# classifier for every held-out subject, then the aggregation once all have finished.
#
#   slurm/compare_submit.sh configs/classifier_selection.yaml
#   slurm/compare_submit.sh configs/sensitivity_analysis.yaml
#
# Settings: see slurm/common.sh. Logistic regression, the RBF-kernel SVM and the random
# forest run with the CPU resources; XGBoost and the deep classifiers with the GPU ones.
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
config="$(realpath -- "${1:?usage: compare_submit.sh CONFIG_YAML}")"
name="$(basename -- "$config" .yaml)"

list="$(subjects compare-classifiers --config "$config")"  # stops here if the subjects cannot be listed
jobs=()
while IFS= read -r subject; do
  for classifier in logistic_regression rbf_svm random_forest xgboost cnn lstm gru; do
    case "$classifier" in logistic_regression|rbf_svm|random_forest) kind=cpu ;; *) kind=gpu ;; esac
    job="$(submit "$kind" "" "$name-$classifier-$subject" compare-classifiers --config "$config" \
      fold "${paths[@]}" --classifier "$classifier" --holdout "$subject")"
    echo "$subject $classifier: job $job"
    jobs+=("$job")
  done
done <<< "$list"
echo "aggregate: job $(submit cpu "$(IFS=:; echo "${jobs[*]}")" "$name-aggregate" \
  compare-classifiers --config "$config" aggregate "${paths[@]}")"
