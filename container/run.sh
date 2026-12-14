#!/usr/bin/env bash
# Run demos, checks and evaluation in Docker. Nothing runs on the host.
#
#   container/run.sh --gtk --backend ort|ds (--video PATH | --camera INDEX)
#   container/run.sh --app (--video PATH | --camera INDEX) [--far] [--config PATH]
#   container/run.sh --python (SCRIPT | -m MODULE) [args...]   app environment
#   container/run.sh --eval [eval.run options...]
#   container/run.sh --bash
#
# Options before the mode: --gpu=auto|0|1, --input PATH (read-only host file),
# --output PATH (writable host file).
# Model preparation lives in build.sh (--models, --convert).
# Options after --python or --eval are passed through unchanged.
# Any argument equal to a mapped --input/--output path becomes its container
# path. Videos and --config files outside the repository are mapped
# automatically. Relative paths resolve against the caller's directory when it
# is inside the repository; otherwise use absolute paths.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

MODE=
BACKEND=
GPU_MODE=auto
VIDEO=
CAMERA=
EXTRA=()
PASSTHROUGH=()
INPUTS=()
OUTPUTS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) [[ $# -ge 2 ]] || die '--backend requires ort or ds'; BACKEND=$2; shift 2 ;;
    --video) [[ $# -ge 2 ]] || die '--video requires PATH'; VIDEO=$2; shift 2 ;;
    --camera) [[ $# -ge 2 ]] || die '--camera requires INDEX'; CAMERA=$2; shift 2 ;;
    --gpu) [[ $# -ge 2 ]] || die '--gpu requires auto, 0 or 1'; GPU_MODE=$2; shift 2 ;;
    --gpu=*) GPU_MODE=${1#--gpu=}; shift ;;
    --input) [[ $# -ge 2 ]] || die '--input requires PATH'; INPUTS+=("$2"); shift 2 ;;
    --output) [[ $# -ge 2 ]] || die '--output requires PATH'; OUTPUTS+=("$2"); shift 2 ;;
    --app|--gtk|--bash) MODE=${1#--}; shift ;;
    --python|--eval)
      MODE=${1#--}
      shift
      PASSTHROUGH=("$@")
      break ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

[[ -n "$MODE" ]] || die 'choose a mode: --gtk, --app, --python, --eval or --bash (see --help)'
check_docker
set_workdir
check_gpu "$GPU_MODE"
for path in ${INPUTS[@]+"${INPUTS[@]}"}; do map_file ro "$path"; done
for path in ${OUTPUTS[@]+"${OUTPUTS[@]}"}; do map_file rw "$path"; done

case "$MODE" in
  bash)
    display_args
    exec_image "$ALL_IMAGE" bash --noprofile --norc -i ;;

  python)
    [[ -z "$BACKEND$VIDEO$CAMERA" && ${#EXTRA[@]} == 0 ]] \
      || die "--$MODE takes no backend or source option; put options after it"
    [[ ${#PASSTHROUGH[@]} -gt 0 ]] || die "--$MODE requires a script path or -m MODULE"
    rewrite_args ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
    display_args
    exec_image "$ALL_IMAGE" /opt/face-app/bin/python ${REWRITTEN[@]+"${REWRITTEN[@]}"} ;;

  eval)
    [[ -z "$BACKEND$VIDEO$CAMERA" && ${#EXTRA[@]} == 0 ]] \
      || die '--eval takes only eval.run options after it'
    map_flag_values ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
    runs_dir=
    prev=
    for arg in ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}; do
      if [[ "$prev" == --runs-dir ]]; then runs_dir=$arg; fi
      prev=$arg
    done
    if [[ -n "$runs_dir" ]]; then
      resolved=$(realpath -m -- "$runs_dir")
      [[ "$resolved" == "$REPO_ROOT"/* ]] \
        || die '--runs-dir must be inside the repository (the container writes there)'
    fi
    rewrite_args ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
    exec_image "$ALL_IMAGE" /opt/face-app/bin/python -m eval.run ${REWRITTEN[@]+"${REWRITTEN[@]}"} ;;

  app)
    [[ -z "$BACKEND" ]] || die '--app takes no --backend'
    if [[ -n "$VIDEO" && -n "$CAMERA" ]] || [[ -z "$VIDEO" && -z "$CAMERA" ]]; then
      die 'specify exactly one of --video and --camera'
    fi
    i=0
    while (( i < ${#EXTRA[@]} )); do
      case "${EXTRA[i]}" in
        --far) ;;
        --config) i=$((i + 1)); [[ $i -lt ${#EXTRA[@]} ]] || die '--config requires PATH' ;;
        *) die 'unknown --app option (use --python for other scripts)' ;;
      esac
      i=$((i + 1))
    done
    need_display
    map_flag_values ${EXTRA[@]+"${EXTRA[@]}"}
    if [[ -n "$VIDEO" ]]; then
      map_file ro "$VIDEO"
      source_args=(--video "$MAPPED")
    else
      camera_args "$CAMERA"
      source_args=(--camera "$CAMERA")
    fi
    rewrite_args ${EXTRA[@]+"${EXTRA[@]}"}
    display_args
    exec_image "$ALL_IMAGE" /opt/face-app/bin/python "$REPO_ROOT/main.py" "${source_args[@]}" ${REWRITTEN[@]+"${REWRITTEN[@]}"} ;;

  gtk)
    case "$BACKEND" in ort|ds) ;; *) die '--gtk requires --backend ort or ds' ;; esac
    if [[ -n "$VIDEO" && -n "$CAMERA" ]] || [[ -z "$VIDEO" && -z "$CAMERA" ]]; then
      die 'specify exactly one of --video and --camera'
    fi
    binary="$REPO_ROOT/build/install-gtk/bin/face_gtk_$BACKEND"
    [[ -x "$binary" ]] || die "$binary not found; run container/build.sh --gtk first"
    need_display
    map_flag_values ${EXTRA[@]+"${EXTRA[@]}"}
    gtk_args=(--config "$REPO_ROOT/config/config.gtk-$BACKEND.ini")
    if [[ -n "$VIDEO" ]]; then
      map_file ro "$VIDEO"
      gtk_args+=(--video "$MAPPED")
    else
      camera_args "$CAMERA"
      gtk_args+=(--camera "$CAMERA")
    fi
    rewrite_args ${EXTRA[@]+"${EXTRA[@]}"}
    display_args
    launcher=()
    [[ "$BACKEND" != ds ]] || launcher=(bash "$REPO_ROOT/container/gtk_ds_launch.sh")
    exec_image "$ALL_IMAGE" ${launcher[@]+"${launcher[@]}"} "$binary" "${gtk_args[@]}" ${REWRITTEN[@]+"${REWRITTEN[@]}"} ;;

  *) die "internal: unknown mode $MODE" ;;
esac
