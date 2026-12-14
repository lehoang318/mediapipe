#!/usr/bin/env bash
# Entry command inside the DeepStream image for face_gtk_ds. GTK loads the
# system libjpeg into the process; DeepStream's nvjpegdec (used for MJPEG
# sources such as raw.avi) then binds to it instead of libnvds_lljpeg.so and
# crashes. The preload goes on the app only: the GStreamer plugin scanner runs
# without it through GST_PLUGIN_SCANNER.
set -euo pipefail

readonly LLJPEG=/opt/nvidia/deepstream/deepstream/lib/libnvds_lljpeg.so
[[ -f "$LLJPEG" ]] || { printf 'error: %s not found\n' "$LLJPEG" >&2; exit 1; }

scanner_dir=$(mktemp -d)
printf '#!/bin/sh\nunset LD_PRELOAD\nexec %s/gst-plugin-scanner "$@"\n' \
  "$(pkg-config --variable=pluginscannerdir gstreamer-1.0)" > "$scanner_dir/scanner"
chmod +x "$scanner_dir/scanner"
export GST_PLUGIN_SCANNER="$scanner_dir/scanner"

LD_PRELOAD=$LLJPEG exec "$@"
