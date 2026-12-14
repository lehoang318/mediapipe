#!/usr/bin/env bash
# Build the C++ backends inside Docker; --models and --convert run on the host
# in .venv (requirements.txt).
#
#   container/build.sh [--backend ort|ds|all] [--gtk] [--clean] [--force]
#   (--clean removes only the selected backends' build trees first)
#   container/build.sh --models
#   container/build.sh --convert
#   container/build.sh --help
#
# Host prerequisites: Docker, NVIDIA driver 590.48.01 and NVIDIA Container
# Toolkit (see docs/setup.md) for the C++ builds. --models/--convert need only
# .venv (python3 -m venv .venv && .venv/bin/pip install -r requirements.txt).
# An existing project image is reused without contacting the registry. After
# changing container/Dockerfile.all or the requirements files, pass --force.
# Build and run use the SAME project image, with separate install prefixes.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

BACKEND=all
GTK=0
CLEAN=0
FORCE=0
MODE=build
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) [[ $# -ge 2 ]] || die '--backend requires ort, ds or all'; BACKEND=$2; shift 2 ;;
    --gtk) GTK=1; shift ;;
    --clean) CLEAN=1; shift ;;
    --force) FORCE=1; shift ;;
    --models) MODE=models; shift ;;
    --convert) MODE=convert; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    *) die 'unknown build option (pass application arguments through run.sh)' ;;
  esac
done
case "$BACKEND" in ort|ds|all) ;; *) die '--backend must be ort, ds or all' ;; esac

if [[ "$MODE" == models || "$MODE" == convert ]]; then
  VENV_PY="$REPO_ROOT/.venv/bin/python"
  [[ -x "$VENV_PY" ]] || die 'no host virtualenv at .venv. Create it: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt'
  cd "$REPO_ROOT"
  if [[ "$MODE" == models ]]; then
    exec "$VENV_PY" -m tools.download_models
  fi
  "$VENV_PY" -m tools.convert_to_onnx
  printf 'Models converted to ONNX. Verify parity with: .venv/bin/python -m tools.verify_parity\n'
  exit 0
fi

check_docker
build_image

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
for be in ort ds; do
  if [[ "$backend" == all || "$backend" == "$be" ]]; then
    if [[ "$clean" == 1 ]]; then rm -rf "build-$be"; fi
    rm -rf "build/install-$be"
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
      if [[ "$clean" == 1 ]]; then rm -rf "build-gtk-$be"; fi
      build_tree "build-gtk-$be" "$be" ON "build/install-gtk"
    fi
  done
fi
SH
)
run_image "$ALL_IMAGE" bash -euo pipefail -c "$BUILD_SCRIPT" face-build "$CLEAN" "$BACKEND" "$GTK"

printf 'Build finished. Next: container/build.sh --models, then --convert.\n'
