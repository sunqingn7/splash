#pragma once

#include <metal_stdlib>

using namespace metal;

// Pair `pair` of the target's RoPE row at the (t, h, w) position `position`:
// its cosine and sine, Qwen3.5's interleaved M-RoPE taking frequency `pair` on
// axis pair % 3, both scaled by `scale`, YaRN's attention factor (1 without
// YaRN). Every kernel that rotates by the target's RoPE computes its rows
// with it, so they all rotate alike (ops::RoPE).
inline float2 target_rope_pair(uint3 position, device const float *inverse_frequencies, uint pair,
                               float scale) {
  const float angle = float(position[pair % 3]) * inverse_frequencies[pair];
  // precise: the default trig reduces its argument in single precision, and
  // the error grows with the angle (family 8: 1.3e-4 at 4097, 0.04 at the
  // 1M-token ceiling), past the 1e-6 the tables need. A row's pairs are few
  // next to the pass they feed.
  return float2(precise::cos(angle), precise::sin(angle)) * scale;
}
