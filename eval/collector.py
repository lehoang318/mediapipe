"""Bounded FIFO timing collector — Python mirror of eval/include/face_eval/fifo.hpp.

Same contract, used by the Python runners (py_ort, py_mp) so all four
approaches report timing through one protocol:

    collector = Collector(fields=("capture", "detect", ...))
    collector.begin_phase(Phase.WARMUP)
    collector.add({"capture": ("measured", 1.2), ...}, frame_index)
    collector.begin_phase(Phase.STEADY)   # clears/resets steady storage
    collector.add({...}, frame_index)
    summary = collector.summary()

One FIFO of at most `capacity` records (default 1024) per phase; insertion
evicts the oldest. Warm-up has its own FIFO (same cap), is summarized
separately, then cleared before steady state. If more than `capacity` records
were added to a phase, `truncated` is true and the summary covers the last
`capacity` records — it never claims to cover more.

Per-field values are (state, ms) pairs with state in
{"measured", "unavailable", "not_applicable"} — the face::TimeState tri-state.
Unmeasured fields report their availability, never a fabricated zero.
Percentiles are nearest-rank (ceil), identical to the C++ collector.

`to_dict()` produces exactly the schema face_eval::write_summary_json writes,
so the orchestrator reads one shape from every approach.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

CORE_FIELDS = ("capture", "detect", "landmark", "consumer_wait", "active", "total")

VALID_STATES = ("measured", "unavailable", "not_applicable")


class Phase(enum.Enum):
    WARMUP = "warmup"
    STEADY = "steady"


@dataclass
class FieldSummary:
    measured: int = 0
    unavailable: int = 0
    not_applicable: int = 0
    min: float = 0.0
    mean: float = 0.0
    p50: float = 0.0
    p95: float = 0.0
    max: float = 0.0

    @property
    def state(self) -> str:
        if self.measured > 0:
            return "measured"
        if self.unavailable > 0:
            return "unavailable"
        if self.not_applicable > 0:
            return "not_applicable"
        return "no_data"

    def to_dict(self) -> dict:
        out = {
            "state": self.state,
            "count": self.measured,
            "unavailable": self.unavailable,
            "not_applicable": self.not_applicable,
        }
        if self.measured > 0:
            out.update({
                "min": self.min, "mean": self.mean, "p50": self.p50,
                "p95": self.p95, "max": self.max,
            })
        return out


@dataclass
class PhaseSummary:
    retained: int = 0
    total_added: int = 0
    truncated: bool = False
    first_frame: int = 0
    last_frame: int = 0
    has_frames: bool = False

    def to_dict(self, fields: Dict[str, FieldSummary]) -> dict:
        return {
            "retained": self.retained,
            "total_added": self.total_added,
            "truncated": self.truncated,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "has_frames": self.has_frames,
            "fields": {name: fs.to_dict() for name, fs in fields.items()},
        }


@dataclass
class Summary:
    capacity: int = 0
    warmup: PhaseSummary = field(default_factory=PhaseSummary)
    steady: PhaseSummary = field(default_factory=PhaseSummary)
    warmup_fields: Dict[str, FieldSummary] = field(default_factory=dict)
    steady_fields: Dict[str, FieldSummary] = field(default_factory=dict)
    steady_wall_ms: float = -1.0
    steady_wall_valid: bool = False

    @property
    def steady_throughput_fps(self) -> float:
        if not self.steady_wall_valid or self.steady_wall_ms <= 0.0:
            return 0.0
        return self.steady.total_added * 1000.0 / self.steady_wall_ms

    def to_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "warmup": self.warmup.to_dict(self.warmup_fields),
            "steady": self.steady.to_dict(self.steady_fields),
            "steady_wall_ms": self.steady_wall_ms,
            "steady_wall_valid": self.steady_wall_valid,
            "steady_throughput_fps": self.steady_throughput_fps,
        }


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile: rank = ceil(fraction * n), clamped."""
    if not sorted_values:
        return 0.0
    rank = math.ceil(fraction * len(sorted_values))
    index = 0 if rank == 0 else min(rank - 1, len(sorted_values) - 1)
    return sorted_values[index]


def _summarize(samples: List[float], unavailable: int,
               not_applicable: int) -> FieldSummary:
    summary = FieldSummary(unavailable=unavailable,
                           not_applicable=not_applicable)
    if not samples:
        return summary
    summary.measured = len(samples)
    summary.mean = math.fsum(samples) / len(samples)
    ordered = sorted(samples)
    summary.min = ordered[0]
    summary.p50 = _percentile(ordered, 0.50)
    summary.p95 = _percentile(ordered, 0.95)
    summary.max = ordered[-1]
    return summary


class Collector:
    def __init__(self, capacity: int = 1024,
                 fields: Sequence[str] = CORE_FIELDS):
        self.capacity = int(capacity)
        self.fields = tuple(fields)
        self._current = Phase.WARMUP
        self._warmup: List[Tuple[dict, int]] = []
        self._steady: List[Tuple[dict, int]] = []
        self._added = {Phase.WARMUP: 0, Phase.STEADY: 0}
        self._truncated = {Phase.WARMUP: False, Phase.STEADY: False}
        self._steady_wall_ms = 0.0
        self._steady_wall_valid = False
        self.begin_phase(Phase.WARMUP)

    def begin_phase(self, phase: Phase) -> None:
        """Reset one phase's storage (FIFO, counters, window labels)."""
        self._current = phase
        if phase is Phase.WARMUP:
            self._warmup.clear()
        else:
            self._steady.clear()
            self._steady_wall_ms = 0.0
            self._steady_wall_valid = False
        self._added[phase] = 0
        self._truncated[phase] = False

    def add(self, timings: Dict[str, Tuple[str, float]], frame_index: int) -> None:
        """Record one frame's per-field (state, ms) values into the current
        phase. Evicts the oldest record at capacity (truncated = true)."""
        for state, _ms in timings.values():
            if state not in VALID_STATES:
                raise ValueError(f"invalid timing state {state!r}")
        fifo = self._warmup if self._current is Phase.WARMUP else self._steady
        fifo.append((dict(timings), int(frame_index)))
        self._added[self._current] += 1
        if len(fifo) > self.capacity:
            fifo.pop(0)
            self._truncated[self._current] = True

    def set_steady_wall_ms(self, ms: float) -> None:
        self._steady_wall_ms = float(ms)
        self._steady_wall_valid = ms > 0.0 and math.isfinite(ms)

    @property
    def current_phase(self) -> Phase:
        return self._current

    def _phase_summary(self, phase: Phase) -> Tuple[PhaseSummary, Dict[str, FieldSummary]]:
        fifo = self._warmup if phase is Phase.WARMUP else self._steady
        ps = PhaseSummary(
            retained=len(fifo),
            total_added=self._added[phase],
            truncated=self._truncated[phase],
            has_frames=bool(fifo),
        )
        if fifo:
            ps.first_frame = fifo[0][1]
            ps.last_frame = fifo[-1][1]
        fields: Dict[str, FieldSummary] = {}
        for name in self.fields:
            samples: List[float] = []
            unavailable = 0
            not_applicable = 0
            for timings, _idx in fifo:
                state, ms = timings.get(name, ("unavailable", 0.0))
                if state == "measured":
                    samples.append(float(ms))
                elif state == "unavailable":
                    unavailable += 1
                else:
                    not_applicable += 1
            fields[name] = _summarize(samples, unavailable, not_applicable)
        return ps, fields

    def summary(self) -> Summary:
        warmup_ps, warmup_fields = self._phase_summary(Phase.WARMUP)
        steady_ps, steady_fields = self._phase_summary(Phase.STEADY)
        return Summary(
            capacity=self.capacity,
            warmup=warmup_ps,
            steady=steady_ps,
            warmup_fields=warmup_fields,
            steady_fields=steady_fields,
            steady_wall_ms=self._steady_wall_ms if self._steady_wall_valid else -1.0,
            steady_wall_valid=self._steady_wall_valid,
        )


def tri_state(state: str, ms: float = 0.0) -> Tuple[str, float]:
    """Convenience for building the add() payload."""
    return (state, float(ms))