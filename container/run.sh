#!/usr/bin/env bash
# Run a video through one backend (headless).
#
#   container/run.sh --backend ort|ds --video PATH [extra face_*_cli args...]
#
# Extra arguments are forwarded to the backend CLI (e.g. --timing,
# --deliver-frames, --json PATH, --max-frames N). ORT runs the installed
# host binary; DS runs the installed binary inside faceframework-ds:latest
# with --gpus all.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${FACE_DS_IMAGE:-faceframework-ds:latest}"
BACKEND=""
VIDEO=""
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --video)   VIDEO="$2"; shift 2 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *)         EXTRA+=("$1"); shift ;;
  esac
done

if [[ -z "$BACKEND" || -z "$VIDEO" ]]; then
  echo "error: --backend and --video are required" >&2
  exit 2
fi
case "$BACKEND" in ort|ds) ;; *) echo "error: --backend must be ort or ds" >&2; exit 2 ;; esac

if [[ ! -f "$VIDEO" ]]; then
  echo "error: video not found: $VIDEO" >&2
  exit 1
fi
# Resolve before the container run: the DS run changes the working directory
# to the repo root, so a relative path valid from the caller's CWD would not
# resolve there.
VIDEO="$(cd "$(dirname "$VIDEO")" && pwd)/$(basename "$VIDEO")"

if [[ "$BACKEND" == "ort" ]]; then
  CLI="$REPO_ROOT/build/install/bin/face_ort_cli"
  if [[ ! -x "$CLI" ]]; then
    echo "error: $CLI not found; run container/build.sh --backend ort first" >&2
    exit 1
  fi
  exec "$CLI" --video "$VIDEO" "${EXTRA[@]}"
fi

# DeepStream: inside the image, against the project-local install prefix.
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "error: image $IMAGE not found locally" >&2
  exit 1
fi
CLI="$REPO_ROOT/build/install/bin/face_ds_cli"
if [[ ! -f "$CLI" ]]; then
  echo "error: $CLI not found; run container/build.sh --backend ds first" >&2
  exit 1
fi
exec docker run --rm --gpus all \
  -v "$REPO_ROOT:$REPO_ROOT" -w "$REPO_ROOT" \
  "$IMAGE" "$CLI" --video "$VIDEO" "${EXTRA[@]}"
