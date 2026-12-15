#define DECODE_HEAD_DIM 128
#define DECODE_TILE_TOKENS 4
#define DECODE_GQA_PAIR
#define DECODE_ASYM_KV
#define DECODE_HOIST_INT8_SCALE

#include "decode_attention_packed_core.h"

// The argument and bundle names are part of the existing KV260 overlay ABI.
extern "C" void qwen3_gqa2(const float q[kQueryHeads * decode::kHeadDim],
    const decode::CacheWord k[decode::kPackedCacheWords],
    const decode::CacheWord v[decode::kPackedCacheWords],
    const decode::CacheWord s[decode::kMaxContext],
    int context_length, int mode, float out[kQueryHeads * decode::kHeadDim]) {
#pragma HLS INTERFACE m_axi port=q bundle=host_data depth=256
#pragma HLS INTERFACE m_axi port=out bundle=host_data depth=256
#pragma HLS INTERFACE m_axi port=k bundle=key_data depth=16384 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=v bundle=value_data depth=16384 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=s bundle=scale_data depth=512 max_read_burst_length=16
#pragma HLS INTERFACE s_axilite port=context_length bundle=control
#pragma HLS INTERFACE s_axilite port=mode bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    compute_packed_attention(q, k, v, s, context_length, mode, out);
}
