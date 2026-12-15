#include <cstdint>
#include <cmath>

// One streamed row-major weight tile. A 256-row tile keeps the AXI work set bounded.
extern "C" void qwen3_w8_gemv(const float x[4096], const std::int8_t w[256*4096],
    const float scales[256], int rows, int cols, float y[256]) {
#pragma HLS INTERFACE m_axi port=x bundle=host_data depth=4096
#pragma HLS INTERFACE m_axi port=y bundle=host_data depth=256
#pragma HLS INTERFACE m_axi port=w bundle=weight_data depth=1048576 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=scales bundle=host_data depth=256
#pragma HLS INTERFACE s_axilite port=rows bundle=control
#pragma HLS INTERFACE s_axilite port=cols bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if (rows < 1 || rows > 256 || cols < 8 || cols > 4096 || cols % 8) return;
    float lx[4096];
#pragma HLS ARRAY_PARTITION variable=lx cyclic factor=8
    for (int c=0;c<cols;++c) {
#pragma HLS LOOP_TRIPCOUNT min=8 max=4096
#pragma HLS PIPELINE II=1
        lx[c]=x[c];
    }
    std::int8_t row_weights[4096];
#pragma HLS ARRAY_PARTITION variable=row_weights cyclic factor=8
    for(int r=0;r<rows;++r) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
        for (int c=0;c<cols;++c) {
#pragma HLS LOOP_TRIPCOUNT min=8 max=4096
#pragma HLS PIPELINE II=1
            row_weights[c]=w[r*cols+c];
        }
        float acc[8]={};
#pragma HLS ARRAY_PARTITION variable=acc complete
        for(int c=0;c<cols;c+=8) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=512
#pragma HLS PIPELINE II=4
            for(int j=0;j<8;++j) {
#pragma HLS UNROLL
                acc[j] += lx[c+j]*float(row_weights[c+j]);
            }
        }
        float sum=0.0f;
        for(int j=0;j<8;++j) {
#pragma HLS UNROLL
            sum+=acc[j];
        }
        y[r] = sum * scales[r];
    }
}
