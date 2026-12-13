"""Runners live here; see eval/runners/{ort,mediapipe}.py and the C++
eval/runners/{ort_main,ds_main}.cpp. The JSONL/JSON schemas are the contract
between the runners and the orchestrator — no runner imports another runner's
code."""