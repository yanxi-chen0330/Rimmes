#!/usr/bin/env bash
# Run one rimmes command inside a Slurm job: run.sh <rimmes arguments...>
# Set RIMMES_PYTHON to the interpreter of your environment if `rimmes` is not on PATH.
set -euo pipefail
if [[ -n "${RIMMES_PYTHON:-}" ]]; then
  exec "$RIMMES_PYTHON" -m rimmes "$@"
fi
exec rimmes "$@"
