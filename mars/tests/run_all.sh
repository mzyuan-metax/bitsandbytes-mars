#!/usr/bin/env bash
# One-click functional test runner for bitsandbytes-mars on Mars HTHPCC.
#
# Conditions:
# - Mars GPU; shared machine: queue on the GPU lock before running, e.g.
#     flock -w 7200 /path/to/.gpu-test.lock bash mars/tests/run_all.sh
# - Env (defaults shown; override via environment):
#     HPCC_PATH=/opt/hpcc          (required: mars torch USE_HPCC gate)
#     CUDA_VISIBLE_DEVICES=1       (test card)
#     LD_LIBRARY_PATH=<sdk libs>   (SDK runtime libs)
#     PYTHON=<venv python with bitsandbytes wheel installed>
# - bitsandbytes must be installed in $PYTHON's environment (wheel from
#   build_mars.sh). Do NOT run from a source tree whose bitsandbytes/
#   directory lacks the compiled .so — the runner copies verify_mars.py
#   to a temp dir to avoid shadowing the installed package.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib}:${LD_LIBRARY_PATH:-}"
PY="${PYTHON:-python3}"

rc=0
# 1) dual-track verification probe (vs torch reference + quantization oracle)
TMP="$(mktemp -d)"
cp "$ROOT/verify_mars.py" "$TMP/"
echo "== [1/4] verify_mars.py (dual-track probe)"
"$PY" "$TMP/verify_mars.py" || rc=1
rm -rf "$TMP"

# 2) operator/kernel-level tests
echo "== [2/4] test_ops.py (operator coverage)"
"$PY" "$HERE/test_ops.py" || rc=1

# 3) function-API tests
echo "== [3/4] test_api.py (function API coverage)"
"$PY" "$HERE/test_api.py" || rc=1

# 4) optimizer tests
echo "== [4/4] test_optim.py (optimizer coverage)"
"$PY" "$HERE/test_optim.py" || rc=1

if [ $rc -eq 0 ]; then
    echo "== ALL SUITES PASS"
else
    echo "== SOME SUITES FAILED (rc=$rc)"
fi
exit $rc