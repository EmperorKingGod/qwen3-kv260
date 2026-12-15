#pragma once

#include <cstdint>

#ifndef DECODE_HEAD_DIM
#define DECODE_HEAD_DIM 32
#endif

namespace decode {
constexpr int kHeadDim = DECODE_HEAD_DIM;
static_assert(kHeadDim == 32 || kHeadDim == 128 || kHeadDim == 256, "Supported head dimensions are 32, 128 and 256");
constexpr int kMaxContext = 512;
constexpr int kCacheElements = kHeadDim * kMaxContext;
}

// Cache buffers use [token][channel] order. Scales use [token] order.
// mode = 0 reads BF16 bit patterns, mode = 1 reads signed INT8 and scales.
void decode_attention(
    const float query[decode::kHeadDim],
    const std::uint16_t key_bf16[decode::kCacheElements],
    const std::uint16_t value_bf16[decode::kCacheElements],
    const std::int8_t key_int8[decode::kCacheElements],
    const std::int8_t value_int8[decode::kCacheElements],
    const float key_scale[decode::kMaxContext],
    const float value_scale[decode::kMaxContext],
    int context_length, int mode, float output[decode::kHeadDim]);
