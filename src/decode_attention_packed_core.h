#pragma once

#include "decode_attention_packed.h"

#include <cmath>
#include <cstring>

#if defined(DECODE_HOIST_INT8_SCALE) && DECODE_HEAD_DIM == 32
#error DECODE_HOIST_INT8_SCALE requires a wide head (128 or 256)
#endif

#ifndef DECODE_TILE_TOKENS
#define DECODE_TILE_TOKENS 16
#endif

namespace {
using namespace decode;

constexpr int kTileTokens = DECODE_TILE_TOKENS;
static_assert(kTileTokens == 4 || kTileTokens == 8 || kTileTokens == 16,
              "Use 4, 8, or 16 tokens per tile");
constexpr int kTileWords = kTileTokens * kPackedBf16Words;
#ifdef DECODE_ROW_INTERLEAVED_DOT
static_assert(kHeadDim == 128 && kTileTokens == 4, "Row scheduling needs a 4x128 tile");
#ifndef DECODE_HOIST_INT8_SCALE
#error Row scheduling keeps K scale in the baseline post-reduction position
#endif
#ifdef DECODE_INTERLEAVED_DOT
#error Select only one interleaved dot architecture
#endif
#endif

float fp32_from_bits(std::uint32_t bits) {
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

void read_tile(const CacheWord* input, int offset, int count,
               CacheWord tile[kTileWords]) {
#pragma HLS INLINE
    for (int i = 0; i < count; ++i) {
#if DECODE_HEAD_DIM != 32
#pragma HLS LOOP_TRIPCOUNT min=32 max=1024
#else
#pragma HLS LOOP_TRIPCOUNT min=4 max=128
#endif
#pragma HLS PIPELINE II=1
        tile[i] = input[offset + i];
    }
}

#ifdef DECODE_PARALLEL_KV_READ
// Separate HLS processes issue each read on its own existing AXI master.
// Arithmetic still starts only after both buffers are ready.
template <int Port>
void read_tile_port(const CacheWord* input, int offset, int count,
                    CacheWord tile[kTileWords]) {
#pragma HLS INLINE off
    read_tile(input, offset, count, tile);
}

void read_kv_tile(const CacheWord* keys, const CacheWord* values,
                  int key_offset, int value_offset, int key_count, int value_count,
                  CacheWord key_tile[kTileWords], CacheWord value_tile[kTileWords]) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    read_tile_port<0>(keys, key_offset, key_count, key_tile);
    read_tile_port<1>(values, value_offset, value_count, value_tile);
}
#endif

float decode_channel(const CacheWord tile[kTileWords], int row_offset, int channel,
                     bool quantized, float scale) {
#pragma HLS INLINE
    if (quantized) {
        const CacheWord word = tile[row_offset + channel / 8];
        const int unsigned_byte = static_cast<int>((word >> (8 * (channel % 8))) & 0xff);
        const int signed_byte = (unsigned_byte ^ 128) - 128;
        return static_cast<float>(signed_byte) * scale;
    }
    const CacheWord word = tile[row_offset + channel / 4];
    const std::uint32_t bf16 = static_cast<std::uint32_t>((word >> (16 * (channel % 4))) & 0xffff);
    return fp32_from_bits(bf16 << 16);
}

#ifdef DECODE_GQA_PAIR
static_assert(kHeadDim == 128, "GQA pair currently targets 128-wide heads");
constexpr int kQueryHeads = 2;
#else
#ifdef DECODE_ASYM_KV
#error DECODE_ASYM_KV requires DECODE_GQA_PAIR
#endif
constexpr int kQueryHeads = 1;
#endif

void compute_packed_attention(
    const float query[kQueryHeads * kHeadDim], const CacheWord keys[kPackedCacheWords],
    const CacheWord values[kPackedCacheWords], const CacheWord scales[kMaxContext],
    int context_length, int mode, float output[kQueryHeads * kHeadDim]) {
#pragma HLS INLINE
#ifdef DECODE_ASYM_KV
    const bool value_only_int8 = mode == 2;
#else
    constexpr bool value_only_int8 = false;
#endif
    if (context_length <= 0 || context_length > kMaxContext ||
        (mode != 0 && mode != 1 && !value_only_int8)) {
        for (int channel = 0; channel < kQueryHeads * kHeadDim; ++channel) {
            output[channel] = 0.0f;
        }
        return;
    }

    const bool k_int8 = mode == 1;
    const bool v_int8 = k_int8 || value_only_int8;
    const int key_words = k_int8 ? kPackedInt8Words : kPackedBf16Words;
    const int value_words = v_int8 ? kPackedInt8Words : kPackedBf16Words;
    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    float local_query[kQueryHeads * kHeadDim];
    float weighted_value[kQueryHeads * kHeadDim];
#if DECODE_HEAD_DIM != 32
#pragma HLS ARRAY_PARTITION variable=local_query cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=weighted_value cyclic factor=8
#else
#pragma HLS ARRAY_PARTITION variable=local_query complete
#pragma HLS ARRAY_PARTITION variable=weighted_value complete
#endif
    for (int channel = 0; channel < kQueryHeads * kHeadDim; ++channel) {
        local_query[channel] = query[channel];
        weighted_value[channel] = 0.0f;
    }

    float max_score[kQueryHeads] = {};
    float denominator[kQueryHeads] = {};
#pragma HLS ARRAY_PARTITION variable=max_score complete
#pragma HLS ARRAY_PARTITION variable=denominator complete
    for (int start = 0; start < context_length; start += kTileTokens) {
#if DECODE_TILE_TOKENS == 16
#pragma HLS LOOP_TRIPCOUNT min=1 max=32
#elif DECODE_TILE_TOKENS == 8
#pragma HLS LOOP_TRIPCOUNT min=1 max=64
#else
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
#endif
#pragma HLS PIPELINE off
        const int remaining = context_length - start;
        const int tokens = remaining < kTileTokens ? remaining : kTileTokens;
        CacheWord key_tile[kTileWords], value_tile[kTileWords], scale_tile[kTileTokens];
#pragma HLS ARRAY_PARTITION variable=key_tile cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=value_tile cyclic factor=8
#ifdef DECODE_TILE_LUTRAM
#pragma HLS BIND_STORAGE variable=key_tile type=ram_s2p impl=lutram
#pragma HLS BIND_STORAGE variable=value_tile type=ram_s2p impl=lutram
#pragma HLS BIND_STORAGE variable=scale_tile type=ram_s2p impl=lutram
#endif
#ifdef DECODE_PARALLEL_KV_READ
        read_kv_tile(keys, values, start * key_words, start * value_words,
                     tokens * key_words, tokens * value_words, key_tile, value_tile);
#else
        read_tile(keys, start * key_words, tokens * key_words, key_tile);
        read_tile(values, start * value_words, tokens * value_words, value_tile);
#endif
        if (v_int8) {
            const int scale_count = value_only_int8 ? (tokens + 1) / 2 : tokens;
            const int first_scale = value_only_int8 ? start / 2 : start;
            for (int row = 0; row < scale_count; ++row) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
#pragma HLS PIPELINE II=1
                scale_tile[row] = scales[first_scale + row];
            }
        }

        // Reuse this tile for both queries before moving the AXI window.
        for (int head = 0; head < kQueryHeads; ++head) {
#pragma HLS PIPELINE off
            const int head_base = head * kHeadDim;
            float head_max = max_score[head];
            float head_den = denominator[head];
#ifdef DECODE_ROW_INTERLEAVED_DOT
            // C-slow across independent token rows, not across terms of one
            // sum. Each row-lane retains its original FP addition order.
            float row_partials[4][8] = {};
#pragma HLS ARRAY_PARTITION variable=row_partials complete dim=0
            for (int step = 0; step < 4 * (kHeadDim / 8); ++step) {
#pragma HLS PIPELINE II=1
                const int row = step % 4;
                const int first_channel = (step / 4) * 8;
                // On the last partial tile use a valid loaded row for spare
                // slots; these slots are discarded before score reduction.
                const int key_offset = (row < tokens ? row : 0) * key_words;
                for (int lane = 0; lane < 8; ++lane) {
#pragma HLS UNROLL
                    const int channel = first_channel + lane;
                    const float key = decode_channel(key_tile, key_offset, channel, k_int8, 1.0f);
                    row_partials[row][lane] += local_query[head_base + channel] * key;
                }
            }
#endif
            for (int row = 0; row < tokens; ++row) {
#ifdef DECODE_ROW_INTERLEAVED_DOT
// Keep the stateful Softmax token loop separate from the V-vector pipeline.
#pragma HLS LOOP_FLATTEN off
#endif
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
#if DECODE_HEAD_DIM != 32
#pragma HLS PIPELINE off
#else
#pragma HLS PIPELINE II=16
#endif
                const int key_offset = row * key_words;
                const int value_offset = row * value_words;
                const CacheWord scale_word = v_int8 ? scale_tile[value_only_int8 ? row / 2 : row] : 0;
                const float k_scale = fp32_from_bits(static_cast<std::uint32_t>(scale_word));
                const int v_scale_shift = value_only_int8 ? 32 * (row % 2) : 32;
                const float v_scale = fp32_from_bits(static_cast<std::uint32_t>(scale_word >> v_scale_shift));
                float dot = 0.0f;
#if DECODE_HEAD_DIM != 32
                // Reuse eight FP lanes across the channels.
#if defined(DECODE_ROW_INTERLEAVED_DOT)
                for (int lane = 0; lane < 8; ++lane) {
#pragma HLS UNROLL
                    dot += row_partials[row][lane];
                }
#elif defined(DECODE_INTERLEAVED_DOT)
                // Four independent sums per lane let each FP recurrence
                // wait four iterations while issuing one group per cycle.
                float dot_banks[4][8] = {};
#pragma HLS ARRAY_PARTITION variable=dot_banks complete dim=0
                for (int group = 0; group < kHeadDim / 8; ++group) {
#pragma HLS PIPELINE II=1
                    const int bank = group % 4;
                    for (int lane = 0; lane < 8; ++lane) {
#pragma HLS UNROLL
                        const int channel = group * 8 + lane;
#ifdef DECODE_HOIST_INT8_SCALE
                        const float key = decode_channel(key_tile, key_offset, channel, k_int8, 1.0f);
#else
                        const float key = decode_channel(key_tile, key_offset, channel, k_int8, k_scale);
#endif
                        dot_banks[bank][lane] += local_query[head_base + channel] * key;
                    }
                }
                for (int lane = 0; lane < 8; ++lane) {
#pragma HLS UNROLL
                    dot += (dot_banks[0][lane] + dot_banks[1][lane]) +
                           (dot_banks[2][lane] + dot_banks[3][lane]);
                }
#else
                float partial[8] = {};
#pragma HLS ARRAY_PARTITION variable=partial complete
                for (int first_channel = 0; first_channel < kHeadDim; first_channel += 8) {
#pragma HLS PIPELINE II=4
                    for (int lane = 0; lane < 8; ++lane) {
#pragma HLS UNROLL
                        const int channel = first_channel + lane;
#ifdef DECODE_HOIST_INT8_SCALE
                        const float key = decode_channel(key_tile, key_offset, channel, k_int8, 1.0f);
#else
                        const float key = decode_channel(key_tile, key_offset, channel, k_int8, k_scale);
#endif
                        partial[lane] += local_query[head_base + channel] * key;
                    }
                }
                for (int lane = 0; lane < 8; ++lane) {
#pragma HLS UNROLL
                    dot += partial[lane];
                }
#endif
#else
                for (int channel = 0; channel < kHeadDim; ++channel) {
                    dot += local_query[head_base + channel] *
                           decode_channel(key_tile, key_offset, channel, k_int8, k_scale);
                }
#endif
#ifdef DECODE_HOIST_INT8_SCALE
                // All channels of one token share k_scale; apply it after reduction.
                if (k_int8) {
                    dot *= k_scale;
                }
#endif
                const float score = dot * score_scale;
                const bool first = start == 0 && row == 0;
                const float next_max = first || score > head_max ? score : head_max;
#ifdef DECODE_SINGLE_SOFTMAX_EXP
                // For finite scores at least one exponent is exp(0) = 1.
                // Keep one arithmetic path for the other factor, and bypass
                // exp on the first token and ties (including across tiles).
                const bool new_max = score > head_max;
                const float low = new_max ? head_max : score;
                const float high = new_max ? score : head_max;
                const float decay = first || low == high ? 1.0f : std::exp(low - high);
                const float previous_weight = first ? 0.0f : (new_max ? decay : 1.0f);
                const float current_weight = first || new_max ? 1.0f : decay;
#else
                const float previous_weight = first ? 0.0f : std::exp(head_max - next_max);
                const float current_weight = std::exp(score - next_max);
#endif
                head_den = head_den * previous_weight + current_weight;
#ifdef DECODE_HOIST_INT8_SCALE
                // Scale V's contribution once per token; the softmax sum stays unscaled.
                const float value_weight = v_int8 ? current_weight * v_scale : current_weight;
#endif
#if DECODE_HEAD_DIM != 32
                for (int first_channel = 0; first_channel < kHeadDim; first_channel += 8) {
#pragma HLS PIPELINE II=1
                    for (int lane = 0; lane < 8; ++lane) {
#pragma HLS UNROLL
                        const int channel = first_channel + lane;
#ifdef DECODE_HOIST_INT8_SCALE
                        const float value = decode_channel(value_tile, value_offset, channel, v_int8, 1.0f);
                        const float weight = value_weight;
#else
                        const float value = decode_channel(value_tile, value_offset, channel, v_int8, v_scale);
                        const float weight = current_weight;
#endif
                        weighted_value[head_base + channel] = weighted_value[head_base + channel] * previous_weight +
                                                  value * weight;
                    }
                }
#else
                for (int channel = 0; channel < kHeadDim; ++channel) {
                    const float value =
                        decode_channel(value_tile, value_offset, channel, v_int8, v_scale);
                    weighted_value[head_base + channel] = weighted_value[head_base + channel] * previous_weight +
                                              value * current_weight;
                }
#endif
                head_max = next_max;
            }
            max_score[head] = head_max;
            denominator[head] = head_den;
        }
    }
    for (int head = 0; head < kQueryHeads; ++head) {
        const float inverse_denominator = 1.0f / denominator[head];
        for (int channel = 0; channel < kHeadDim; ++channel) {
            const int index = head * kHeadDim + channel;
            output[index] = weighted_value[index] * inverse_denominator;
        }
    }
}
}
