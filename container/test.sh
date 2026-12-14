#!/usr/bin/env bash
# Run repository checks and installed consumers inside the image.
#
#   container/test.sh [--quick]
#
# Requires an NVIDIA GPU: the readiness check runs real CUDA inference in the
# app Python environment and in C++. --quick skips the CLI and evaluation-runner
# help checks. These are the repository's existing checks, not a new framework.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

QUICK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick) QUICK=1; shift ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) die "unknown test option: $1" ;;
  esac
done

check_docker
check_gpu 1
SCRIPT=$(cat <<'SH'
set -euo pipefail
repo=$1 quick=$2
cd "$repo"
python=/opt/face-app/bin/python
convert=/opt/face-convert/bin/python
"$convert" -c 'import tensorflow, tf2onnx, onnx, onnxruntime; print("conversion environment imports OK")'
"$python" -m eval.selftest
"$python" tools/check_config_parity.py
"$python" container/smoke_test.py --repo "$repo"
if [[ "$quick" == 0 ]]; then
  for backend in ort ds; do
    for binary in "build/install/bin/face_${backend}_cli" "build/install/bin/eval_runner_${backend}"; do
      if [[ -x "$binary" ]]; then "$binary" --help >/dev/null; fi
    done
  done
fi
ort=OFF
ds=OFF
if [[ -f build/install/lib/cmake/face_ort/face_ortConfig.cmake ]]; then ort=ON; fi
if [[ -f build/install/lib/cmake/face_ds/face_dsConfig.cmake ]]; then ds=ON; fi
cmake -S tests/consumer -B tests/consumer/build-container \
  -DCMAKE_PREFIX_PATH="$repo/build/install" -DFACE_CONSUMER_ORT=$ort -DFACE_CONSUMER_DS=$ds
cmake --build tests/consumer/build-container -j
SH
)
exec_image "$ALL_IMAGE" bash -euo pipefail -c "$SCRIPT" face-test "$REPO_ROOT" "$QUICK"
