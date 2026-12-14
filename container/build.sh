#!/usr/bin/env bash
# Build ALL project artifacts inside Docker (Python tools included).
#
#   container/build.sh [--backend ort|ds|all] [--gtk] [--clean] [--force]
#   container/build.sh --models [--test-image]
#   container/build.sh --convert
#   container/build.sh --help
#
# Host prerequisites: Docker, a compatible NVIDIA driver and NVIDIA Container
# Toolkit for GPU runs. No host Python/CUDA/OpenCV/ORT installation.
# A new image or dependency-file change triggers a rebuild; --force opts in.
# Build and run use the SAME project image, with separate install prefixes.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

BACKEND=all
GTK=0
CLEAN=0
FORCE=0
MODE=build
TEST_IMAGE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) [[ $# -ge 2 ]] || die '--backend requires ort, ds or all'; BACKEND=$2; shift 2 ;;
    --gtk) GTK=1; shift ;;
    --clean) CLEAN=1; shift ;;
    --force) FORCE=1; shift ;;
    --models) MODE=models; shift ;;
    --convert) MODE=convert; shift ;;
    --test-image) MODE=models; TEST_IMAGE=1; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) die 'unknown build option (pass application arguments through run.sh)' ;;
  esac
done
case "$BACKEND" in ort|ds|all) ;; *) die '--backend must be ort, ds or all' ;; esac

check_docker
build_image

if [[ "$MODE" == models ]]; then
  args=(/opt/face-convert/bin/python -m tools.download_models)
  if [[ "$TEST_IMAGE" == 1 ]]; then args+=(--test-image); fi
  exec_image "$ALL_IMAGE" "${args[@]}"
fi
if [[ "$MODE" == convert ]]; then
  run_image "$ALL_IMAGE" /opt/face-convert/bin/python -m tools.convert_to_onnx
  printf 'Models converted to ONNX. Verify parity with: container/run.sh --tools -m tools.verify_parity\n'
  exit 0
fi

# Each backend builds in its own tree and installs to its own prefix. The
# combined build/install keeps the consumer contract. Runs as the caller UID,
# so the artifacts stay host-owned.
BUILD_SCRIPT=$(cat <<'SH'
set -euo pipefail
clean=$1 backend=$2 gtk=$3
build_tree() {  # $1: build tree, $2: ort|ds, $3: FACE_BUILD_GTK value, $4: install prefix
  local tree=$1 be=$2 gtk_flag=$3 prefix=$4 on_ort=OFF on_ds=OFF
  if [[ "$be" == ort ]]; then on_ort=ON; else on_ds=ON; fi
  cmake -S . -B "$tree" -DFACE_BUILD_ORT=$on_ort -DFACE_BUILD_DS=$on_ds \
    -DFACE_BUILD_EVAL=ON -DFACE_BUILD_GTK=$gtk_flag -DCMAKE_BUILD_TYPE=Release \
    -DORT_ROOT=/opt/ort -DOpenCV_DIR="$OpenCV_DIR"
  cmake --build "$tree" -j
  cmake --install "$tree" --prefix "$prefix"
}
if [[ "$clean" == 1 ]]; then
  rm -rf build build-*
fi
for be in ort ds; do
  if [[ "$backend" == all || "$backend" == "$be" ]]; then
    build_tree "build-$be" "$be" OFF "build/install-$be"
  fi
done
rm -rf build/install
mkdir -p build/install
for be in ort ds; do
  if [[ "$backend" == all || "$backend" == "$be" ]]; then
    cp -a "build/install-$be/." build/install/
  fi
done
if [[ "$gtk" == 1 ]]; then
  rm -rf build/install-gtk
  for be in ort ds; do
    if [[ "$backend" == all || "$backend" == "$be" ]]; then
      build_tree "build-gtk-$be" "$be" ON "build/install-gtk"
    fi
  done
fi
SH
)
run_image "$ALL_IMAGE" bash -euo pipefail -c "$BUILD_SCRIPT" face-build "$CLEAN" "$BACKEND" "$GTK"

# Validate the installed Python and C++ ORT paths against the host GPU. This
# needs prepared models; without them the check is skipped, and container/test.sh
# runs it later.
if [[ -f "$REPO_ROOT/pretrained/blaze_face_short_range.onnx" && -f "$REPO_ROOT/pretrained/face_landmarks_detector.onnx" ]]; then
  check_gpu 1
  exec_image "$ALL_IMAGE" /opt/face-app/bin/python container/smoke_test.py --repo "$REPO_ROOT"
fi
printf 'Build finished. GPU smoke test skipped: models are not prepared yet (run --models, --convert, then container/test.sh).\n'
