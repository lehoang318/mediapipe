"""Frame content fingerprints — exact Python mirror of
eval/include/face_eval/frame_hash.hpp.

The algorithm is deliberately simple so both sides compute identical bits
(a Hamming comparison is only meaningful when the hashes are bit-identical):

    gray      = (77*R + 150*G + 29*B) >> 8        (integer, Rec.601 weights)
    cells     = 9 columns x 8 rows of block-mean gray (integer floor)
    dHash     = 64 bits; comparison index i = row*8 + col (0..63) set when
                cell[row][col] > cell[row][col+1]; bit i sits at 63 - i
    mean_rgb  = arithmetic mean per channel (R, G, B order)
    hist      = 8 bins per channel, bin = value >> 5 (R, G, B order)

Frames smaller than the 9x8 cell grid produce zero cells (evaluation clips
are far larger). A gross dHash mismatch means the frames differ; a match does
not prove identity for near-identical adjacent frames, so this corroborates
PTS alignment, it never replaces it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

HASH_COLS = 9   # gray cell grid: 9 columns
HASH_ROWS = 8   # 8 rows -> 8x8 = 64 horizontal comparisons


@dataclass
class Fingerprint:
    dhash: int = 0
    mean_rgb: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    hist: List[int] = field(default_factory=lambda: [0] * 24)

    @property
    def dhash_hex(self) -> str:
        return format(self.dhash & 0xFFFFFFFFFFFFFFFF, "016x")


def _channel_indices(order: str):
    if order in ("rgb", "rgba"):
        return 0, 1, 2          # r, g, b
    if order in ("bgr", "bgra"):
        return 2, 1, 0
    raise ValueError(f"unknown channel order {order!r}")


def frame_fingerprint(arr: np.ndarray, order: str = "bgr") -> Fingerprint:
    """`arr` is an HxWx3 uint8 array (alpha channels are ignored)."""
    arr = np.asarray(arr)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("expected an HxWx(3|4) image array")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    fp = Fingerprint()
    if width <= 0 or height <= 0:
        return fp

    ri, gi, bi = _channel_indices(order)
    view = arr[:, :, :3]
    r = view[:, :, ri].astype(np.int64)
    g = view[:, :, gi].astype(np.int64)
    b = view[:, :, bi].astype(np.int64)

    n = width * height
    fp.mean_rgb = [float(r.sum()) / n, float(g.sum()) / n, float(b.sum()) / n]
    fp.hist = [
        int(x) for x in np.concatenate([
            np.bincount((ch >> 5).ravel(), minlength=8) for ch in (r, g, b)
        ])
    ]

    gray = ((77 * r + 150 * g + 29 * b) >> 8).astype(np.uint8)

    # Block-mean gray cells (integer floor, same order as the C++ divide).
    cells = np.zeros((HASH_ROWS, HASH_COLS), dtype=np.int64)
    for row in range(HASH_ROWS):
        y0 = (row * height) // HASH_ROWS
        y1 = ((row + 1) * height) // HASH_ROWS
        if y1 <= y0:
            continue
        for col in range(HASH_COLS):
            x0 = (col * width) // HASH_COLS
            x1 = ((col + 1) * width) // HASH_COLS
            if x1 <= x0:
                continue
            block = gray[y0:y1, x0:x1]
            cells[row, col] = int(block.sum()) // (x1 - x0) // (y1 - y0)

    dhash = 0
    for row in range(HASH_ROWS):
        for col in range(HASH_COLS - 1):
            i = row * (HASH_COLS - 1) + col  # 0..63 comparison index
            if cells[row, col] > cells[row, col + 1]:
                dhash |= 1 << (63 - i)
    fp.dhash = dhash
    return fp


def hamming_distance(a: int, b: int) -> int:
    return bin((a ^ b) & 0xFFFFFFFFFFFFFFFF).count("1")


def color_distance(fp_a: Fingerprint, fp_b: Fingerprint) -> tuple[float, float]:
    """Max abs mean-RGB difference and normalized histogram L1 (0..2).

    Both are reported; the orchestrator compares them against its configured
    thresholds. Grayscale alone cannot catch color differences, hence both.
    """
    mean_l = max(abs(x - y) for x, y in zip(fp_a.mean_rgb, fp_b.mean_rgb))
    total_a = sum(fp_a.hist) or 1
    total_b = sum(fp_b.hist) or 1
    hist_l1 = sum(abs(a / total_a - b / total_b)
                  for a, b in zip(fp_a.hist, fp_b.hist)) / 2.0
    return mean_l, hist_l1