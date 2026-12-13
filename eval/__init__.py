"""Evaluation harness: four-way comparison against the MediaPipe reference.

Modules:
  collector.py   bounded FIFO timing collector (mirror of face_eval/fifo.hpp)
  framehash.py   frame fingerprints (mirror of face_eval/frame_hash.hpp)
  alignment.py   PTS/index/content pairing with explicit quality states
  metrics.py     face matching + landmark/box agreement metrics
  report.py      summary.json / summary.md rendering
  run.py         orchestrator CLI (python -m eval.run)
  runners/       one process per approach (no runner imports another)
"""