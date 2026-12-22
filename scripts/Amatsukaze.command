#!/bin/bash
# Finder entry point. Never opts in to another machine or model downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --resident-api ]]; then
    exec ./scripts/amatsukaze "$@"
fi
exec ./scripts/amatsukaze --open "$@"
