# Shared settings of the submit scripts (sourced, not run).
#
# Resources come from environment variables, for example
#   RIMMES_ACCOUNT, RIMMES_PARTITION, RIMMES_LOG_DIR,
#   RIMMES_GPU_GRES=gpu:1, RIMMES_GPU_CPUS=8, RIMMES_GPU_MEM=32G, RIMMES_GPU_TIME=24:00:00,
#   RIMMES_CPU_CPUS=8, RIMMES_CPU_MEM=32G, RIMMES_CPU_TIME=24:00:00.
# RIMMES_PATHS names a paths file (see configs/paths.example.yaml); without it the
# defaults data/ and results/ of the repository are used.
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

common=(--parsable --export=ALL)
[[ -z "${RIMMES_ACCOUNT:-}" ]] || common+=(--account="$RIMMES_ACCOUNT")
[[ -z "${RIMMES_PARTITION:-}" ]] || common+=(--partition="$RIMMES_PARTITION")
[[ -z "${RIMMES_LOG_DIR:-}" ]] || common+=(--output="$RIMMES_LOG_DIR/%x-%j.out")

paths=()
[[ -z "${RIMMES_PATHS:-}" ]] || paths=(--paths "$(realpath -- "$RIMMES_PATHS")")

resources() {  # resources gpu|cpu: print the sbatch options of one kind, one per line
  local kind="${1^^}" opts=()
  local gres="RIMMES_${kind}_GRES" cpus="RIMMES_${kind}_CPUS" mem="RIMMES_${kind}_MEM"
  local time="RIMMES_${kind}_TIME"
  [[ -z "${!gres:-}" ]] || opts+=(--gres="${!gres}")
  [[ -z "${!cpus:-}" ]] || opts+=(--cpus-per-task="${!cpus}")
  [[ -z "${!mem:-}" ]] || opts+=(--mem="${!mem}")
  [[ -z "${!time:-}" ]] || opts+=(--time="${!time}")
  if (( ${#opts[@]} )); then printf '%s\n' "${opts[@]}"; fi
}

submit() {  # submit KIND DEPENDENCIES NAME RIMMES_ARGUMENTS...: print the job id
  local kind="$1" dependencies="$2" name="$3" opts
  shift 3
  mapfile -t opts < <(resources "$kind")
  [[ -z "$dependencies" ]] || opts+=(--dependency="afterok:$dependencies")
  local job
  job="$(sbatch "${common[@]}" "${opts[@]}" --job-name="rimmes-$name" "$here/run.sh" "$@")"
  echo "${job%%;*}"
}

subjects() {  # subjects COMMAND...: print the subjects of a part, one per line
  "$here/run.sh" --log-level WARNING "$@" subjects "${paths[@]}"
}
