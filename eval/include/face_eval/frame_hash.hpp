#pragma once

// Frame content fingerprints for --verify-frames alignment corroboration.
//
// The algorithm is deliberately simple and EXACTLY mirrored by
// eval/framehash.py (the Python runners), because a Hamming-distance
// comparison is only meaningful when both sides compute identical bits:
//
//   gray      = (77*R + 150*G + 29*B) >> 8        (integer, Rec.601 weights)
//   cells     = 9 columns x 8 rows of block-mean gray (integer floor)
//   dHash     = 64 bits, bit i (i = row*8 + col) set when cell[row][col] >
//               cell[row][col+1]; bit i is stored at position 63 - i
//   mean_rgb  = arithmetic mean per channel (R, G, B order)
//   hist      = 8 bins per channel, bin = value >> 5 (R, G, B order)
//
// Both 3-byte (RGB/BGR) and 4-byte (RGBA/BGRA) pixels are supported; the
// alpha byte is skipped but still advances the pixel pointer.
//
// A gross dHash mismatch means the frames differ; a match does not prove
// identity for near-identical adjacent frames, so this corroborates PTS
// alignment, it never replaces it.

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace face_eval {

enum class ChannelOrder {
  kRgb,
  kBgr,
  kRgba,
  kBgra,  // alpha ignored
};

struct Fingerprint {
  std::uint64_t dhash = 0;
  double mean_rgb[3] = {0.0, 0.0, 0.0};  // R, G, B
  std::uint32_t hist[24] = {};           // 8 bins x {R, G, B}
};

namespace detail {

inline constexpr int kHashCols = 9;  // 9x8 gray cells -> 8x8 comparisons
inline constexpr int kHashRows = 8;

inline void channel_indices(ChannelOrder order, int offset[3]) {
  switch (order) {
    case ChannelOrder::kRgb:
    case ChannelOrder::kRgba:
      offset[0] = 0; offset[1] = 1; offset[2] = 2;  // r, g, b
      break;
    case ChannelOrder::kBgr:
    case ChannelOrder::kBgra:
      offset[0] = 2; offset[1] = 1; offset[2] = 0;
      break;
  }
}

// Bytes per pixel: RGBA/BGRA have a fourth (alpha) byte that is skipped but
// still advances the pixel pointer. Getting this wrong reads overlapping
// triples and produces a plausible-looking but wrong fingerprint.
inline int pixel_bytes(ChannelOrder order) {
  switch (order) {
    case ChannelOrder::kRgba:
    case ChannelOrder::kBgra:
      return 4;
    case ChannelOrder::kRgb:
    case ChannelOrder::kBgr:
      return 3;
  }
  return 3;
}

}  // namespace detail

// `data` holds `height` rows of `stride` bytes; only the first width pixels
// of each row are read. Frames smaller than the 9x8 cell grid produce zero
// cells (evaluation clips are far larger).
inline Fingerprint fingerprint_pixels(const std::uint8_t* data, int stride,
                                      int width, int height,
                                      ChannelOrder order) {
  Fingerprint fp;
  if (width <= 0 || height <= 0 || !data) return fp;

  int off[3];
  detail::channel_indices(order, off);
  const int pixel_bytes = detail::pixel_bytes(order);

  // One pass: gray plane + channel sums + histograms.
  std::vector<std::uint8_t> gray(static_cast<size_t>(width) * height);
  std::uint64_t sums[3] = {0, 0, 0};
  const size_t n = static_cast<size_t>(width) * height;
  for (int y = 0; y < height; ++y) {
    const std::uint8_t* row = data + static_cast<size_t>(y) * stride;
    for (int x = 0; x < width; ++x) {
      const std::uint8_t* px = row + static_cast<size_t>(x) * pixel_bytes;
      const std::uint8_t r = px[off[0]];
      const std::uint8_t g = px[off[1]];
      const std::uint8_t b = px[off[2]];
      sums[0] += r;
      sums[1] += g;
      sums[2] += b;
      fp.hist[0 + (r >> 5)]++;
      fp.hist[8 + (g >> 5)]++;
      fp.hist[16 + (b >> 5)]++;
      gray[static_cast<size_t>(y) * width + x] =
          static_cast<std::uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
    }
  }
  for (int c = 0; c < 3; ++c) {
    fp.mean_rgb[c] = n ? static_cast<double>(sums[c]) / n : 0.0;
  }

  // Block-mean gray cells (integer floor), then horizontal comparisons.
  std::array<std::array<int, detail::kHashCols>, detail::kHashRows> cells{};
  for (int r = 0; r < detail::kHashRows; ++r) {
    const int y0 = (r * height) / detail::kHashRows;
    const int y1 = ((r + 1) * height) / detail::kHashRows;
    for (int c = 0; c < detail::kHashCols; ++c) {
      const int x0 = (c * width) / detail::kHashCols;
      const int x1 = ((c + 1) * width) / detail::kHashCols;
      if (x1 <= x0 || y1 <= y0) {
        cells[r][c] = 0;
        continue;
      }
      std::uint64_t sum = 0;
      for (int y = y0; y < y1; ++y) {
        const std::uint8_t* row = gray.data() + static_cast<size_t>(y) * width;
        for (int x = x0; x < x1; ++x) sum += row[x];
      }
      cells[r][c] = static_cast<int>(sum / static_cast<std::uint64_t>(x1 - x0) /
                                     static_cast<std::uint64_t>(y1 - y0));
    }
  }
  for (int r = 0; r < detail::kHashRows; ++r) {
    for (int c = 0; c < detail::kHashCols - 1; ++c) {
      // Comparison index i = r*8 + c (0..63); the 9th column only provides
      // the right-hand neighbor. Bit i is stored at position 63 - i.
      const int i = r * (detail::kHashCols - 1) + c;
      if (cells[r][c] > cells[r][c + 1]) {
        fp.dhash |= std::uint64_t(1) << (63 - i);
      }
    }
  }
  return fp;
}

// Convenience for a fully contiguous buffer (stride = width * bytes/pixel).
inline Fingerprint fingerprint_pixels(const std::vector<std::uint8_t>& pixels,
                                      int width, int height,
                                      ChannelOrder order) {
  return fingerprint_pixels(pixels.data(), width * detail::pixel_bytes(order),
                            width, height, order);
}

inline int hamming_distance(std::uint64_t a, std::uint64_t b) {
  return __builtin_popcountll(a ^ b);
}

}  // namespace face_eval