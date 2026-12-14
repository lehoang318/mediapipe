#!/usr/bin/env bash
# Host-side Docker plumbing. Sourced by build.sh / run.sh / test.sh; no CLI here.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# DeepStream bases you can choose with FACE_DS_VERSION. Nothing is matched to
# the driver automatically: check the NVIDIA link for your GPU and driver.
# Row: DS version | base image | pinned image ID | docs minimum driver |
# CUDA dev package series (Dockerfile.all) | NVIDIA install docs.
DS_RECIPES=(
  "9.2|ghcr.io/nvidia/deepstream:9.2-samples-multiarch|sha256:aa0c43d9b19230ad2009a5548fce25597b45ffd875116d1d7a7f8c4e51962016|595.58.03|13-2|https://docs.nvidia.com/deepstream/text/DS_Installation.html"
  "9.0|nvcr.io/nvidia/deepstream:9.0-samples-multiarch|sha256:f28592681ec863f9bd90c39a1759b93ec34eb00e2348d70e659fd98aaa1eb87b|590.48.01|13-1|https://archive.docs.nvidia.com/metropolis/deepstream/9.0/text/DS_Installation.html"
)
DS_VERSION= ALL_BASE_IMAGE= ALL_BASE_IMAGE_ID= DS_CUDA_SERIES= ALL_IMAGE=
# The repository is mounted at its host path. External files are mounted one at
# a time below this directory; a parent directory is never mounted.
MOUNT_ROOT=/run/face-mounts
WORKDIR="$REPO_ROOT"
DOCKER_HOST_ARGS=()
DISPLAY_ARGS=()
DOCKER_MOUNTS=()
MAP_SRC=()
MAP_DST=()
MAP_MODE=()
MAPPED=
REWRITTEN=()
DOCKER_RUN=()

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# Stop and list the DeepStream choices. Called when no base was selected.
need_ds_version() {
  local candidate ver min link
  printf 'error: choose a DeepStream base with FACE_DS_VERSION. Check your GPU and driver in the NVIDIA link first:\n' >&2
  for candidate in "${DS_RECIPES[@]}"; do
    IFS='|' read -r ver _ _ min _ link <<<"$candidate"
    printf '  FACE_DS_VERSION=%s  docs minimum driver %s  %s\n' "$ver" "$min" "$link" >&2
  done
  printf 'Example: FACE_DS_VERSION=9.0 container/build.sh\n' >&2
  exit 1
}

# Select the base named by FACE_DS_VERSION and show the host driver beside the
# documented minimum. Nothing is compared or blocked automatically.
select_ds_recipe() {
  local candidate ver image id min series link driver=""
  [[ -n "${FACE_DS_VERSION:-}" ]] || return 0
  for candidate in "${DS_RECIPES[@]}"; do
    IFS='|' read -r ver image id min series link <<<"$candidate"
    if [[ "$ver" == "$FACE_DS_VERSION" ]]; then
      DS_VERSION=$ver ALL_BASE_IMAGE=$image ALL_BASE_IMAGE_ID=$id DS_CUDA_SERIES=$series
      ALL_IMAGE="${FACE_ALL_IMAGE:-faceframework-all:ds$ver}"
      if command -v nvidia-smi >/dev/null 2>&1; then
        driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d '[:space:]' || true)
      fi
      printf 'DeepStream %s selected. Host driver: %s. Docs minimum: %s (%s)\n' "$ver" "${driver:-unknown}" "$min" "$link" >&2
      return 0
    fi
  done
  printf 'error: unknown FACE_DS_VERSION=%s\n' "$FACE_DS_VERSION" >&2
  need_ds_version
}
select_ds_recipe

check_docker() {
  command -v docker >/dev/null 2>&1 || die 'Docker is not installed or not on PATH.'
  docker info >/dev/null 2>&1 || die 'Cannot connect to Docker. Check the daemon, Docker installation and user permissions.'
}

build_image() {
  local actual expected
  [[ -n "$ALL_BASE_IMAGE" ]] || need_ds_version
  if [[ "${FACE_SKIP_BASE_PULL:-0}" != 1 ]]; then docker pull "$ALL_BASE_IMAGE"; fi
  actual=$(docker image inspect "$ALL_BASE_IMAGE" --format '{{.Id}}' 2>/dev/null) || true
  expected="$ALL_BASE_IMAGE_ID"
  [[ -n "$actual" ]] || die "base image $ALL_BASE_IMAGE is unavailable; install Docker and enable network access to GHCR, or provide the image manually"
  [[ "$actual" == "$expected" ]] || die "DeepStream base content changed ($actual). The CUDA/ORT combination below is tested with the pinned base; update the compatibility recipe deliberately rather than using an untested tag."
  if [[ "${FORCE:-0}" != 1 ]] && docker image inspect "$ALL_IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  # Build without a repository mount. Host networking is used only because
  # the pinned upstream base configures its package repositories that way.
  docker build --network host --pull=false \
    --build-arg "BASE_IMAGE=$ALL_BASE_IMAGE" --build-arg "DS_CUDA_SERIES=$DS_CUDA_SERIES" \
    -f "$REPO_ROOT/container/Dockerfile.all" -t "$ALL_IMAGE" "$REPO_ROOT"
}

# Sets DOCKER_HOST_ARGS. Mode: auto (use GPU when present), 0 (none), 1 (required).
check_gpu() {
  local mode=${1:-auto} gpus
  case "$mode" in auto|0|1) ;; *) die '--gpu must be auto, 0 or 1' ;; esac
  if [[ "$mode" == 0 ]]; then return 0; fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    [[ "$mode" == 1 ]] && die 'GPU requested (--gpu=1), but nvidia-smi is unavailable.'
    printf 'warning: nvidia-smi unavailable. CPU-only fallback is not a GPU benchmark; DeepStream still needs a GPU.\n' >&2
    return 0
  fi
  gpus=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null) || true
  if [[ -z "$gpus" ]]; then
    [[ "$mode" == 1 ]] && die 'GPU requested (--gpu=1), but the host GPU is unavailable.'
    printf 'warning: no host GPU visible. DeepStream needs a GPU; ORT can run with --gpu=0.\n' >&2
    return 0
  fi
  printf 'GPU: %s\n' "$gpus" >&2
  DOCKER_HOST_ARGS+=(--gpus all)
}

# Register one host file for a read-only (ro) or writable (rw) mount and set
# MAPPED to its container path. Repository files need no mount because the
# repository is mounted at its host path. Directories are never mounted.
map_file() {
  local mode=$1 input=$2 host dir name i
  host=$(realpath -m -- "$input")
  if [[ "$host" == "$REPO_ROOT" || "$host" == "$REPO_ROOT"/* ]]; then
    MAPPED=$host
    return 0
  fi
  [[ "$host" != *,* ]] || die "paths containing commas cannot be mapped: $host"
  for i in "${!MAP_SRC[@]}"; do
    if [[ "${MAP_SRC[i]}" == "$host" ]]; then
      [[ "$mode" == ro || "${MAP_MODE[i]}" == rw ]] || die "$host is already mapped read-only"
      MAPPED=${MAP_DST[i]}
      return 0
    fi
  done
  if [[ "$mode" == ro ]]; then
    [[ -f "$host" ]] || die "input file not found: $input"
    [[ -r "$host" ]] || die "input file is not readable: $host"
  else
    [[ ! -d "$host" ]] || die "output path is a directory: $host"
    dir=$(dirname -- "$host")
    [[ -d "$dir" && -w "$dir" ]] || die "output directory is missing or not writable: $dir"
    if [[ -e "$host" ]]; then
      [[ -f "$host" && -w "$host" ]] || die "output file is not a writable regular file: $host"
    else
      : > "$host"
    fi
  fi
  name=$(basename -- "$host")
  i=${#MAP_SRC[@]}
  MAPPED="$MOUNT_ROOT/$i/$name"
  MAP_SRC+=("$host")
  MAP_DST+=("$MAPPED")
  MAP_MODE+=("$mode")
  if [[ "$mode" == ro ]]; then
    DOCKER_MOUNTS+=(--mount "type=bind,src=$host,dst=$MAPPED,readonly")
  else
    DOCKER_MOUNTS+=(--mount "type=bind,src=$host,dst=$MAPPED")
  fi
}

# Map the file named by each --video or --config value (read-only).
map_flag_values() {
  local prev= arg
  for arg in "$@"; do
    if [[ "$prev" == --video || "$prev" == --config ]]; then map_file ro "$arg"; fi
    prev=$arg
  done
}

# Set REWRITTEN to the arguments, with each mapped external path replaced by
# its container path. Only exact path matches change; other arguments pass.
rewrite_args() {
  local arg resolved i
  REWRITTEN=()
  for arg in "$@"; do
    resolved=$(realpath -m -- "$arg")
    for i in "${!MAP_SRC[@]}"; do
      if [[ "$resolved" == "${MAP_SRC[i]}" ]]; then
        arg=${MAP_DST[i]}
        break
      fi
    done
    REWRITTEN+=("$arg")
  done
}

# Run inside the caller's directory when it is inside the repository.
set_workdir() {
  if [[ "$PWD" == "$REPO_ROOT" || "$PWD" == "$REPO_ROOT"/* ]]; then
    WORKDIR=$PWD
  else
    WORKDIR=$REPO_ROOT
  fi
}

camera_args() {
  local index=$1 gid
  [[ "$index" =~ ^[0-9]+$ ]] || die 'camera index must be a nonnegative integer'
  [[ -e "/dev/video$index" ]] || die "camera device /dev/video$index not found on the host"
  DOCKER_HOST_ARGS+=(--device "/dev/video$index")
  gid=$(getent group video | cut -d: -f3 || true)
  [[ -z "$gid" ]] || DOCKER_HOST_ARGS+=(--group-add "$gid")
}

need_display() {
  [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]] || die 'no display found: set DISPLAY or WAYLAND_DISPLAY (preview and GTK modes need one)'
}

# X11 and Wayland can both be forwarded; the application chooses the backend.
display_args() {
  DISPLAY_ARGS=()
  if [[ -n "${DISPLAY:-}" ]]; then
    DISPLAY_ARGS+=(-e "DISPLAY=$DISPLAY" --hostname "$(hostname)")
    if [[ -d /tmp/.X11-unix ]]; then
      DISPLAY_ARGS+=(--mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly)
    else
      printf 'warning: X11 socket directory is unavailable; the display connection may fail.\n' >&2
    fi
    local auth=${XAUTHORITY:-$HOME/.Xauthority}
    if [[ -f "$auth" ]]; then
      DISPLAY_ARGS+=(--mount "type=bind,src=$auth,dst=/tmp/.face_xauth,readonly" -e XAUTHORITY=/tmp/.face_xauth)
    fi
  fi
  if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
    [[ -n "${XDG_RUNTIME_DIR:-}" && -d "$XDG_RUNTIME_DIR" ]] || die 'Wayland requires XDG_RUNTIME_DIR pointing to the host runtime directory'
    local socket="$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY"
    [[ -S "$socket" ]] || die "Wayland socket not found: $socket"
    DISPLAY_ARGS+=(-e "WAYLAND_DISPLAY=$WAYLAND_DISPLAY" \
                   --mount "type=bind,src=$socket,dst=/tmp/$WAYLAND_DISPLAY")
  fi
}

# Build DOCKER_RUN for one command in IMAGE. Container user = caller UID:GID.
docker_command() {
  local image=$1 tty=()
  [[ -n "$image" ]] || need_ds_version
  shift
  if [[ -t 0 && -t 1 ]]; then tty=(-t); fi
  DOCKER_RUN=(docker run --rm -i ${tty[@]+"${tty[@]}"} --user "$(id -u):$(id -g)"
    -e HOME=/tmp -e XDG_RUNTIME_DIR=/tmp -e PYTHONDONTWRITEBYTECODE=1
    -e "PYTHONPATH=$REPO_ROOT" -e "FACE_REPO_ROOT=$REPO_ROOT"
    -e NVIDIA_DRIVER_CAPABILITIES=compute,video,utility,graphics
    --mount "type=bind,src=$REPO_ROOT,dst=$REPO_ROOT" -w "$WORKDIR"
    ${DOCKER_HOST_ARGS[@]+"${DOCKER_HOST_ARGS[@]}"}
    ${DISPLAY_ARGS[@]+"${DISPLAY_ARGS[@]}"}
    ${DOCKER_MOUNTS[@]+"${DOCKER_MOUNTS[@]}"}
    "$image" "$@")
}

# Final step: replace this process with the container (signals propagate).
exec_image() {
  docker_command "$@"
  exec "${DOCKER_RUN[@]}"
}

# Intermediate step: run the container and return to the caller.
run_image() {
  docker_command "$@"
  "${DOCKER_RUN[@]}"
}
