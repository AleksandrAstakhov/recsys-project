#!/usr/bin/env bash
# MLC entry point. Forward overrides to the same GPU runner used locally.
set -euo pipefail
exec bash "$(dirname "$0")/../run.sh" "$@"
