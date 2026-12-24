#!/usr/bin/env bash
# Install bitsandbytes-mars runtime/build dependencies on the real machine.
# Offline-aware: on an air-gapped card machine install from a local wheelhouse
# with --no-index; fall back to PyPI only when a wheelhouse is not provided
# and the network is available.
#
# Usage:
#   bash mars/scripts/install_deps.sh [wheelhouse_dir] [venv_python]
#
# Examples:
#   bash mars/scripts/install_deps.sh /home/test/wheels /home/test/venv-bnb/bin/python
set -eu

WHEELHOUSE="${1:-}"
PY="${2:-python3}"

# Mars runtime gate (see AGENTS.md §5.5): mars torch requires HPCC_PATH.
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"

if [ ! -x "$PY" ] && ! command -v "$PY" >/dev/null 2>&1; then
    echo "ERROR: python interpreter not found: $PY" >&2
    exit 1
fi

if [ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ]; then
    echo "== offline install from wheelhouse: $WHEELHOUSE"
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" \
        numpy packaging wheel setuptools
    # torch (Mars build) is installed from its wheel explicitly when present
    for whl in "$WHEELHOUSE"/torch-*.whl; do
        [ -e "$whl" ] && "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" "$whl"
    done
else
    echo "== no wheelhouse provided; attempting online install"
    "$PY" -m pip install numpy packaging wheel setuptools
fi

# The native library + wheel are built from the repo itself:
#   bash build_mars.sh          # at repo root (needs SDK + cu-bridge wrappers)
#   $PY -m pip install dist/bitsandbytes-*.whl
echo "== done; build the wheel with build_mars.sh and install it from dist/"