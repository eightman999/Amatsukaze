#!/usr/bin/env bash
# Local CI gate for Amatsukaze (Service layer on top of Kamimusuhi Core).
set -euo pipefail

cd "$(dirname "$0")/.."

bound() {
  if command -v timeout >/dev/null 2>&1; then
    timeout -k 30 "$@"
  else
    local _seconds="$1"
    shift
    "$@"
  fi
}

echo "==> cargo fmt --check"
bound 120 cargo fmt --all -- --check

echo "==> cargo clippy"
bound 600 cargo clippy --locked --workspace --all-targets --all-features -- -D warnings

echo "==> cargo test (terminal, resident-api, mio-recall)"
bound 600 cargo test --locked --workspace --all-features

echo "==> Python protocol and deployment checks"
bound 120 python3 -B -m unittest discover -s scripts/fusion/portable
bound 120 python3 -B -m unittest discover -s deploy/amatsukaze
if python3 -c "import numpy" >/dev/null 2>&1; then
  bound 120 python3 -B -m unittest discover -s deploy/mio
else
  echo "note: skipping deploy/mio numpy-dependent tests (install numpy to run full deploy/mio suite)"
fi

echo "==> local CI passed"
