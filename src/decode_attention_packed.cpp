#include "decode_attention_packed_core.h"

using namespace decode;

#ifdef DECODE_GQA_PAIR
#define DECODE_ENTRY decode_attention_packed_gqa2
#else
#define DECODE_ENTRY decode_attention_packed
#endif

void DECODE_ENTRY(
    const float query[kQueryHeads * kHeadDim], const CacheWord keys[kPackedCacheWords],
    const CacheWord values[kPackedCacheWords], const CacheWord scales[kMaxContext],
    int context_length, int mode, float output[kQueryHeads * kHeadDim]) {
#if defined(DECODE_GQA_PAIR)
#pragma HLS INTERFACE m_axi port=query bundle=control_data depth=256
#pragma HLS INTERFACE m_axi port=output bundle=control_data depth=256
#pragma HLS INTERFACE m_axi port=keys bundle=key_data depth=16384 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=values bundle=value_data depth=16384 max_read_burst_length=64
#elif DECODE_HEAD_DIM == 128
#pragma HLS INTERFACE m_axi port=query bundle=control_data depth=128
#pragma HLS INTERFACE m_axi port=output bundle=control_data depth=128
#pragma HLS INTERFACE m_axi port=keys bundle=key_data depth=16384 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=values bundle=value_data depth=16384 max_read_burst_length=64
#elif DECODE_HEAD_DIM == 256
#pragma HLS INTERFACE m_axi port=query bundle=control_data depth=256
#pragma HLS INTERFACE m_axi port=output bundle=control_data depth=256
#pragma HLS INTERFACE m_axi port=keys bundle=key_data depth=32768 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=values bundle=value_data depth=32768 max_read_burst_length=64
#else
#pragma HLS INTERFACE m_axi port=query bundle=control_data depth=32
#pragma HLS INTERFACE m_axi port=output bundle=control_data depth=32
#pragma HLS INTERFACE m_axi port=keys bundle=key_data depth=4096 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=values bundle=value_data depth=4096 max_read_burst_length=64
#endif
#pragma HLS INTERFACE m_axi port=scales bundle=scale_data depth=512 max_read_burst_length=16
#pragma HLS INTERFACE s_axilite port=context_length bundle=control
#pragma HLS INTERFACE s_axilite port=mode bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    compute_packed_attention(query, keys, values, scales, context_length, mode, output);
}
