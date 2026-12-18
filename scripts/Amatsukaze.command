#!/bin/bash
# Finder entry point. Never opts in to another machine or model downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
exec ./scripts/amatsukaze --open "$@"
