#pragma once

#include "decode_attention.h"

namespace decode {
using CacheWord = std::uint64_t;
static_assert(kHeadDim % 8 == 0, "Packed cache requires complete 64-bit words");
constexpr int kPackedBf16Words = kHeadDim / 4;
constexpr int kPackedInt8Words = kHeadDim / 8;
constexpr int kPackedCacheWords = kMaxContext * kPackedBf16Words;
}

// Each 64-bit word holds consecutive channels, starting with the low bits.
// In INT8 mode each scale word holds FP32 K scale (low) and V scale (high).
void decode_attention_packed(
    const float query[decode::kHeadDim],
    const decode::CacheWord keys[decode::kPackedCacheWords],
    const decode::CacheWord values[decode::kPackedCacheWords],
    const decode::CacheWord scales[decode::kMaxContext],
    int context_length, int mode, float output[decode::kHeadDim]);

// Two distinct queries from one GQA group, same cache, separate softmax states.
// Query and output have shape [2][kHeadDim] flattened in head-major order.
// With DECODE_ASYM_KV, mode 2 reads BF16 K and INT8 V, with two V-only FP32
// scales in each word (earlier token in the low half, odd tail padded).
void decode_attention_packed_gqa2(
    const float query[2 * decode::kHeadDim],
    const decode::CacheWord keys[decode::kPackedCacheWords],
    const decode::CacheWord values[decode::kPackedCacheWords],
    const decode::CacheWord scales[decode::kMaxContext],
    int context_length, int mode, float output[2 * decode::kHeadDim]);
