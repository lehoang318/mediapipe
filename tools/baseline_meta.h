#pragma once
// Shared helpers for the parity-baseline JSON format used by the legacy and
// the restructured CLIs (face_ort_cli / face_ds_cli and their predecessors).
// Baselines captured before and after the restructure must be directly
// comparable, so both sides write the same schema from this header:
//
//   {"meta": {...}, "frames": [
//     {"frame": 0, "has_face": true, "score": ..., "presence": ...,
//      "box": [x, y, w, h], "keypoints": [[x, y] x6],
//      "landmarks": [[x, y, z] x478] | null},
//     ...]}
//
// Coordinates are pixels in the processed frame. "landmarks" is null on
// no-face frames and on frames outside the --sample-every sampling grid;
// box/score/keypoints/has_face are written for every frame.

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace baseline_meta {

// Minimal SHA-256 (FIPS 180-4), hex encoded. Used only to fingerprint the
// model files recorded alongside a baseline.
class Sha256 {
 public:
  void update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    bit_len_ += static_cast<uint64_t>(n) * 8;
    while (n > 0) {
      const size_t take = (n < kBlockSize - buf_len_) ? n : kBlockSize - buf_len_;
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      n -= take;
      if (buf_len_ == kBlockSize) {
        transform(buf_);
        buf_len_ = 0;
      }
    }
  }

  std::string hex() {
    uint8_t buf[kBlockSize] = {};
    const uint64_t bit_len = bit_len_;
    buf[0] = 0x80;
    const size_t pad = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
    update(buf, pad);
    // update() above folded the pad byte into bit_len_; restore it.
    bit_len_ = bit_len;
    uint8_t len[8];
    for (int i = 0; i < 8; ++i) {
      len[i] = static_cast<uint8_t>(bit_len >> (56 - 8 * i));
    }
    update(len, 8);
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) {
      os << std::setw(8) << h_[i];
    }
    return os.str();
  }

 private:
  static constexpr size_t kBlockSize = 64;

  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void transform(const uint8_t* p) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
             (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
             (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
             static_cast<uint32_t>(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
      const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = s0 + mj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
  }

  uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf_[kBlockSize] = {};
  size_t buf_len_ = 0;
  uint64_t bit_len_ = 0;
};

inline std::string sha256_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  Sha256 ctx;
  std::vector<char> chunk(64 * 1024);
  while (in) {
    in.read(chunk.data(), std::streamsize(chunk.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) ctx.update(chunk.data(), static_cast<size_t>(got));
  }
  if (in.bad()) return {};
  return ctx.hex();
}

inline std::string json_escape(const std::string& value) {
  std::ostringstream out;
  for (unsigned char c : value) {
    switch (c) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (c < 0x20) {
          out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<int>(c) << std::dec << std::setfill(' ');
        } else {
          out << static_cast<char>(c);
        }
    }
  }
  return out.str();
}

// Writes  "models":{"detector":{"path":...,"sha256":...},"landmarker":{...}}
inline void write_models_meta(std::ostream& out,
                              const std::vector<std::pair<std::string, std::string>>& entries) {
  out << "\"models\":{";
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i) out << ",";
    out << "\"" << json_escape(entries[i].first) << "\":{\"path\":\""
        << json_escape(entries[i].second) << "\",\"sha256\":\""
        << sha256_file(entries[i].second) << "\"}";
  }
  out << "}";
}

}  // namespace baseline_meta
