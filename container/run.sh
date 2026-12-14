#!/usr/bin/env bash
# Run demos, CLIs, tools and evaluation in Docker. Nothing runs on the host.
#
#   container/run.sh --backend ort|ds --video PATH [CLI options...]
#   container/run.sh --gtk --backend ort|ds (--video PATH | --camera INDEX)
#   container/run.sh --app (--video PATH | --camera INDEX) [--far] [--config PATH]
#   container/run.sh --models [--test-image]
#   container/run.sh --python (SCRIPT | -m MODULE) [args...]   app environment
#   container/run.sh --tools (SCRIPT | -m MODULE) [args...]    conversion environment
#   container/run.sh --eval [eval.run options...]
#   container/run.sh --bash
#
# Options before the mode: --gpu=auto|0|1, --cli PATH (headless CLI only),
# --input PATH (read-only host file), --output PATH (writable host file).
# Options after --python, --tools or --eval are passed through unchanged.
# Any argument equal to a mapped --input/--output path becomes its container
# path. Videos and --config files outside the repository are mapped
# automatically. Relative paths resolve against the caller's directory when it
# is inside the repository; otherwise use absolute paths.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

MODE=cli
BACKEND=
GPU_MODE=auto
VIDEO=
CAMERA=
CLI=
TEST_IMAGE=0
EXTRA=()
PASSTHROUGH=()
INPUTS=()
OUTPUTS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) [[ $# -ge 2 ]] || die '--backend requires ort or ds'; BACKEND=$2; shift 2 ;;
    --video) [[ $# -ge 2 ]] || die '--video requires PATH'; VIDEO=$2; shift 2 ;;
    --camera) [[ $# -ge 2 ]] || die '--camera requires INDEX'; CAMERA=$2; shift 2 ;;
    --cli) [[ $# -ge 2 ]] || die '--cli requires PATH'; CLI=$2; shift 2 ;;
    --gpu) [[ $# -ge 2 ]] || die '--gpu requires auto, 0 or 1'; GPU_MODE=$2; shift 2 ;;
    --gpu=*) GPU_MODE=${1#--gpu=}; shift ;;
    --input) [[ $# -ge 2 ]] || die '--input requires PATH'; INPUTS+=("$2"); shift 2 ;;
    --output) [[ $# -ge 2 ]] || die '--output requires PATH'; OUTPUTS+=("$2"); shift 2 ;;
    --test-image) TEST_IMAGE=1; shift ;;
    --app|--gtk|--models|--bash) MODE=${1#--}; shift ;;
    --python|--tools|--eval)
      MODE=${1#--}
      shift
      PASSTHROUGH=("$@")
      break ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

check_docker
set_workdir
check_gpu "$GPU_MODE"
if [[ "$TEST_IMAGE" == 1 && "$MODE" != models ]]; then
  die '--test-image applies only to --models'
fi
for path in ${INPUTS[@]+"${INPUTS[@]}"}; do map_file ro "$path"; done
for path in ${OUTPUTS[@]+"${OUTPUTS[@]}"}; do map_file rw "$path"; done

case "$MODE" in
  models)
    [[ -z "$BACKEND$VIDEO$CAMERA$CLI" && ${#EXTRA[@]} == 0 && ${#PASSTHROUGH[@]} == 0 ]] \
      || die '--models takes only --test-image'
    args=(/opt/face-convert/bin/python -m tools.download_models)
    if [[ "$TEST_IMAGE" == 1 ]]; then args+=(--test-image); fi
    exec_image "$ALL_IMAGE" "${args[@]}" ;;

  bash)
    display_args
    exec_image "$ALL_IMAGE" bash --noprofile --norc -i ;;

  python|tools)
    [[ -z "$BACKEND$VIDEO$CAMERA$CLI" && ${#EXTRA[@]} == 0 ]] \
      || die "--$MODE takes no backend, source or CLI option; put options after it"
    [[ ${#PASSTHROUGH[@]} -gt 0 ]] || die "--$MODE requires a script path or -m MODULE"
    interpreter=/opt/face-app/bin/python
    if [[ "$MODE" == tools ]]; then interpreter=/opt/face-convert/bin/python; fi
    rewrite_args ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
    display_args
    exec_image "$ALL_IMAGE" "$interpreter" ${REWRITTEN[@]+"${REWRITTEN[@]}"} ;;

  eval)
    [[ -z "$BACKEND$VIDEO$CAMERA$CLI" && ${#EXTRA[@]} == 0 ]] \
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
    [[ -z "$BACKEND$CLI" ]] || die '--app takes no --backend or --cli'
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
    exec_image "$ALL_IMAGE" /opt/face-app/bin/python main.py "${source_args[@]}" ${REWRITTEN[@]+"${REWRITTEN[@]}"} ;;

  gtk)
    case "$BACKEND" in ort|ds) ;; *) die '--gtk requires --backend ort or ds' ;; esac
    [[ -z "$CLI" ]] || die '--gtk selects its binary from --backend; --cli does not apply'
    if [[ -n "$VIDEO" && -n "$CAMERA" ]] || [[ -z "$VIDEO" && -z "$CAMERA" ]]; then
      die 'specify exactly one of --video and --camera'
    fi
    binary="$REPO_ROOT/build/install-gtk/bin/face_gtk_$BACKEND"
    [[ -x "$binary" ]] || die "$binary not found; run container/build.sh --gtk first"
    need_display
    map_flag_values ${EXTRA[@]+"${EXTRA[@]}"}
    gtk_args=(--config "$REPO_ROOT/config.gtk-$BACKEND.json")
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

  cli)
    case "$BACKEND" in ort|ds) ;; *) die 'headless runs require --backend ort or ds' ;; esac
    [[ -z "$CAMERA" ]] || die 'headless CLI runs take --video; use --gtk for cameras'
    [[ -n "$VIDEO" ]] || die '--video PATH is required for headless runs'
    if [[ -n "$CLI" ]]; then
      binary=$(realpath -m -- "$CLI")
      [[ "$binary" == "$REPO_ROOT"/* ]] || die '--cli must be inside the repository'
    else
      binary="$REPO_ROOT/build/install/bin/face_${BACKEND}_cli"
    fi
    [[ -x "$binary" ]] || die "$binary not found; run container/build.sh --backend $BACKEND first"
    map_flag_values ${EXTRA[@]+"${EXTRA[@]}"}
    map_file ro "$VIDEO"
    rewrite_args ${EXTRA[@]+"${EXTRA[@]}"}
    exec_image "$ALL_IMAGE" "$binary" --video "$MAPPED" ${REWRITTEN[@]+"${REWRITTEN[@]}"} ;;

  *) die "internal: unknown mode $MODE" ;;
esac
