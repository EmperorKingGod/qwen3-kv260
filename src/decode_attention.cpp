#include "decode_attention.h"

#include <cmath>
#include <cstring>

using namespace decode;

static float from_bf16(std::uint16_t bits) {
    const std::uint32_t expanded = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &expanded, sizeof(value));
    return value;
}

void decode_attention(
    const float query[kHeadDim],
    const std::uint16_t key_bf16[kCacheElements],
    const std::uint16_t value_bf16[kCacheElements],
    const std::int8_t key_int8[kCacheElements],
    const std::int8_t value_int8[kCacheElements],
    const float key_scale[kMaxContext],
    const float value_scale[kMaxContext],
    int context_length, int mode, float output[kHeadDim]) {
#pragma HLS INTERFACE m_axi port=query bundle=control_data depth=32
#pragma HLS INTERFACE m_axi port=output bundle=control_data depth=32
#pragma HLS INTERFACE m_axi port=key_bf16 bundle=keys depth=16384
#pragma HLS INTERFACE m_axi port=key_int8 bundle=keys depth=16384
#pragma HLS INTERFACE m_axi port=value_bf16 bundle=values depth=16384
#pragma HLS INTERFACE m_axi port=value_int8 bundle=values depth=16384
#pragma HLS INTERFACE m_axi port=key_scale bundle=scales depth=512
#pragma HLS INTERFACE m_axi port=value_scale bundle=scales depth=512
#pragma HLS INTERFACE s_axilite port=context_length bundle=control
#pragma HLS INTERFACE s_axilite port=mode bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    if (context_length <= 0 || context_length > kMaxContext ||
        (mode != 0 && mode != 1)) {
        for (int channel = 0; channel < kHeadDim; ++channel) {
            output[channel] = 0.0f;
        }
        return;
    }

    const bool quantized = mode == 1;
    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    float local_query[kHeadDim];
    float weighted_value[kHeadDim];
    for (int channel = 0; channel < kHeadDim; ++channel) {
        local_query[channel] = query[channel];
        weighted_value[channel] = 0.0f;
    }

    float max_score = 0.0f;
    float denominator = 0.0f;
    for (int token = 0; token < context_length; ++token) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=512
        const int offset = token * kHeadDim;
        const float k_step = quantized ? key_scale[token] : 1.0f;
        const float v_step = quantized ? value_scale[token] : 1.0f;
        float dot = 0.0f;
        for (int channel = 0; channel < kHeadDim; ++channel) {
            const int index = offset + channel;
            const float key = quantized ? key_int8[index] * k_step
                                        : from_bf16(key_bf16[index]);
            dot += local_query[channel] * key;
        }

        const float score = dot * score_scale;
        // Rescale the accumulated sum whenever the running maximum increases.
        const float next_max = token == 0 || score > max_score ? score : max_score;
        const float previous_weight = token == 0 ? 0.0f : std::exp(max_score - next_max);
        const float current_weight = std::exp(score - next_max);
        denominator = denominator * previous_weight + current_weight;
        for (int channel = 0; channel < kHeadDim; ++channel) {
            const int index = offset + channel;
            const float value = quantized ? value_int8[index] * v_step
                                          : from_bf16(value_bf16[index]);
            weighted_value[channel] = weighted_value[channel] * previous_weight +
                                      value * current_weight;
        }
        max_score = next_max;
    }
    const float inverse_denominator = 1.0f / denominator;
    for (int channel = 0; channel < kHeadDim; ++channel) {
        output[channel] = weighted_value[channel] * inverse_denominator;
    }
}
