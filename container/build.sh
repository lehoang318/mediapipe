#!/usr/bin/env bash
# Build the face framework libraries and CLIs.
#
#   container/build.sh [--backend ort|ds|all] [--clean]
#
#   ort  host build:    face::common + face::ort + face_ort_cli + the
#                       evaluation runners (OpenCV and ONNX Runtime from
#                       ~/.local; -DFACE_BUILD_EVAL=ON)
#   ds   container:     face::common + face::ds + face_ds_cli + the
#                       evaluation runners inside faceframework-ds:latest with
#                       --gpus all. The image must exist locally; this repo
#                       has no Dockerfile for the base image.
#
# Install staging is project-local: build/install (shared by both backends).
# DeepStream artifacts build into build-ds/ (gitignored).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${FACE_DS_IMAGE:-faceframework-ds:latest}"
BACKEND="all"
CLEAN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --clean)   CLEAN=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "error: unknown option $1" >&2; exit 2 ;;
  esac
done
case "$BACKEND" in ort|ds|all) ;; *) echo "error: --backend must be ort, ds or all" >&2; exit 2 ;; esac

# Remove a build/staging directory. Container installs leave root-owned
# files the host user cannot delete; fall back to removing them through the
# DeepStream image (or fail with a clear message when it is unavailable).
clean_dir() {
  local dir="$1"
  [[ -e "$dir" ]] || return 0
  if rm -rf "$dir" 2>/dev/null; then
    return 0
  fi
  echo "note: $dir holds root-owned container artifacts; removing via docker" >&2
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker run --rm -v "$REPO_ROOT:$REPO_ROOT" "$IMAGE" rm -rf "$dir"
  else
    echo "error: cannot clean $dir (root-owned files, no container image)" >&2
    exit 1
  fi
}

build_ort() {
  echo "== building ONNX Runtime backend (host) =="
  if [[ $CLEAN -eq 1 ]]; then clean_dir "$REPO_ROOT/build"; fi
  cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build" \
        -DFACE_BUILD_DS=OFF -DFACE_BUILD_EVAL=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build "$REPO_ROOT/build" -j
  cmake --install "$REPO_ROOT/build" --prefix "$REPO_ROOT/build/install"
  echo "== ORT backend installed to build/install =="
}

build_ds() {
  echo "== building DeepStream backend (container) =="
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "error: image $IMAGE not found locally." >&2
    echo "       The DeepStream base image is provided by the environment;" >&2
    echo "       there is no Dockerfile for it in this repo." >&2
    exit 1
  fi
  # build-ds/ files are root-owned (the container runs as root), so the
  # cleanup must happen inside the container too.
  local clean_flag=""
  if [[ $CLEAN -eq 1 ]]; then clean_flag="rm -rf build-ds"; fi
  docker run --rm --gpus all \
    -v "$REPO_ROOT:$REPO_ROOT" -w "$REPO_ROOT" \
    "$IMAGE" bash -lc "
      set -euo pipefail
      $clean_flag
      cmake -S . -B build-ds -DFACE_BUILD_ORT=OFF -DFACE_BUILD_DS=ON \\
            -DFACE_BUILD_EVAL=ON -DCMAKE_BUILD_TYPE=Release
      cmake --build build-ds -j
      cmake --install build-ds --prefix \"\$PWD/build/install\"
    "
  echo "== DeepStream backend installed to build/install =="
}

case "$BACKEND" in
  ort) build_ort ;;
  ds)  build_ds ;;
  all) build_ort; build_ds ;;
esac
