#include "../src/decode_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

#ifdef DECODE_PACKED_TEST
#include "../src/decode_attention_packed.h"
#endif

using namespace decode;

#ifdef DECODE_PACKED_TEST
static void pack_caches(
    const std::uint16_t* kb, const std::uint16_t* vb,
    const std::int8_t* ki, const std::int8_t* vi, const float* ks, const float* vs,
    int length, int mode, CacheWord* keys, CacheWord* values, CacheWord* scales) {
#ifdef DECODE_ASYM_KV
    if (mode == 2 && length > 0 && length <= kMaxContext) {
        for (int i = 0; i < length * kHeadDim; i += 4) {
            CacheWord word = 0;
            for (int d = 0; d < 4; ++d) word |= CacheWord(kb[i+d]) << (16*d);
            keys[i/4] = word;
        }
        for (int i = 0; i < length * kHeadDim; i += 8) {
            CacheWord word = 0;
            for (int d = 0; d < 8; ++d) word |= CacheWord(std::uint8_t(vi[i+d])) << (8*d);
            values[i/8] = word;
        }
        for (int i = 0; i < length; i += 2) {
            std::uint32_t lo, hi = 0;
            std::memcpy(&lo, &vs[i], sizeof(lo));
            if (i + 1 < length) std::memcpy(&hi, &vs[i+1], sizeof(hi));
            scales[i/2] = CacheWord(lo) | (CacheWord(hi) << 32);
        }
        return;
    }
#endif
    if (length > 0 && length <= kMaxContext && (mode == 0 || mode == 1)) {
        const int channels_per_word = mode == 1 ? 8 : 4;
        const int bits_per_channel = mode == 1 ? 8 : 16;
        const int word_count = length * kHeadDim / channels_per_word;
        for (int word = 0; word < word_count; ++word) {
            CacheWord key_word = 0;
            CacheWord value_word = 0;
            for (int lane = 0; lane < channels_per_word; ++lane) {
                const int index = word * channels_per_word + lane;
                const CacheWord key = mode == 1 ? static_cast<std::uint8_t>(ki[index]) : kb[index];
                const CacheWord value = mode == 1 ? static_cast<std::uint8_t>(vi[index]) : vb[index];
                key_word |= key << (lane * bits_per_channel);
                value_word |= value << (lane * bits_per_channel);
            }
            keys[word] = key_word;
            values[word] = value_word;
        }
        if (mode == 1) {
            for (int token = 0; token < length; ++token) {
                std::uint32_t key_bits, value_bits;
                std::memcpy(&key_bits, &ks[token], sizeof(key_bits));
                std::memcpy(&value_bits, &vs[token], sizeof(value_bits));
                scales[token] = static_cast<CacheWord>(key_bits) |
                                (static_cast<CacheWord>(value_bits) << 32);
            }
        }
    }
}
#endif

#ifndef DECODE_GQA_CASES
static void run_decode(
    const float* query, const std::uint16_t* kb, const std::uint16_t* vb,
    const std::int8_t* ki, const std::int8_t* vi, const float* ks, const float* vs,
    int length, int mode, float* output) {
#ifdef DECODE_PACKED_TEST
    static CacheWord keys[kPackedCacheWords], values[kPackedCacheWords], scales[kMaxContext];
    pack_caches(kb, vb, ki, vi, ks, vs, length, mode, keys, values, scales);
    decode_attention_packed(query, keys, values, scales, length, mode, output);
#ifdef DECODE_COMPARE_BASELINE
    float expected[kHeadDim];
    decode_attention(query, kb, vb, ki, vi, ks, vs, length, mode, expected);
    if (std::memcmp(expected, output, sizeof(expected)) != 0) {
        std::cerr << "Packed output differs bitwise from the baseline: mode=" << mode
                  << ", length=" << length << '\n';
        std::exit(EXIT_FAILURE);
    }
#endif
#else
    decode_attention(query, kb, vb, ki, vi, ks, vs, length, mode, output);
#endif
}

#ifndef DECODE_SWEEP_ONLY
static bool check_exact_values() {
    float query[kHeadDim] = {4.0f};
    static std::uint16_t kb[kCacheElements], vb[kCacheElements];
    static std::int8_t ki[kCacheElements], vi[kCacheElements];
    static float ks[kMaxContext], vs[kMaxContext];
    float output[kHeadDim];
    double scores[kMaxContext];
    for (int token = 0; token < kMaxContext; ++token) {
        const bool odd = token % 2 != 0;
        const int offset = token * kHeadDim;
        kb[offset] = odd ? 0x4000 : 0xbf80;  // 2, -1
        ki[offset] = odd ? 8 : -2;
        ks[token] = odd ? 0.25f : 0.5f;
        vs[token] = odd ? 0.25f : 0.5f;
        scores[token] = (odd ? 8.0 : -4.0) / std::sqrt(double(kHeadDim));
        for (int channel = 0; channel < kHeadDim; ++channel) {
            if (channel % 2 == 0) {
                vb[offset + channel] = odd ? 0x4040 : 0xc000;  // 3, -2
                vi[offset + channel] = odd ? 12 : -4;
            }
        }
    }

    const int lengths[] = {0, 1, 2, 15, 17, 31, 33, kMaxContext - 1,
                           kMaxContext, kMaxContext + 1};
    for (int mode = 0; mode <= 2; ++mode) {
        for (int length : lengths) {
            double expected = 0.0;
            if (mode < 2 && length > 0 && length <= kMaxContext) {
                const double maximum = *std::max_element(scores, scores + length);
                double mass = 0.0;
                for (int token = 0; token < length; ++token) {
                    const double weight = std::exp(scores[token] - maximum);
                    mass += weight;
                    expected += weight * (token % 2 ? 3.0 : -2.0);
                }
                expected /= mass;
            }
            run_decode(query, kb, vb, ki, vi, ks, vs, length, mode, output);
            for (int channel = 0; channel < kHeadDim; ++channel) {
                const double target = channel % 2 == 0 ? expected : 0.0;
                if (!(std::abs(output[channel] - target) < 1e-4)) {
                    std::cerr << "Mismatch: mode=" << mode << ", length=" << length
                              << ", channel=" << channel << ", actual=" << output[channel]
                              << ", expected=" << target << '\n';
                    return false;
                }
            }
        }
    }
    return true;
}
#endif

#endif  // !DECODE_GQA_CASES

struct TestCache {
    float original[kCacheElements];
    std::uint16_t bf16[kCacheElements];
    std::int8_t int8[kCacheElements];
    float scale[kMaxContext];
    float decoded_bf16[kCacheElements];
    float decoded_int8[kCacheElements];
};

static std::uint16_t encode_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    // Round finite test data to nearest, breaking ties toward an even mantissa.
    const std::uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

static float decode_bf16(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static void generate_cache(TestCache& cache, float phase) {
    for (int token = 0; token < kMaxContext; ++token) {
        const int offset = token * kHeadDim;
        const float amplitude = token == 0 ? 0.0f : 0.2f + 0.18f * (token % 13);
        for (int channel = 0; channel < kHeadDim; ++channel) {
            const int index = offset + channel;
            const float angle = 0.31f * token + 0.79f * channel + phase;
            float value = amplitude * (std::sin(angle) + 0.27f * std::cos(2.7f * angle));
            if (token % 37 == 3 && channel == 6) {
                value *= 8.0f;
            }
            cache.original[index] = value;
        }
    }
}

static void encode_cache(TestCache& cache, int length) {
    for (int token = 0; token < length; ++token) {
        const int offset = token * kHeadDim;
        float max_abs = 0.0f;
        for (int channel = 0; channel < kHeadDim; ++channel) {
            max_abs = std::max(max_abs, std::abs(cache.original[offset + channel]));
        }
        float scale = max_abs == 0.0f ? 1.0f : max_abs / 127.0f;
        if (scale == 0.0f) {
            scale = max_abs;
        }
        cache.scale[token] = scale;
        for (int channel = 0; channel < kHeadDim; ++channel) {
            const int index = offset + channel;
            const float value = cache.original[index];
            cache.bf16[index] = encode_bf16(value);
            const int rounded = static_cast<int>(std::round(value / scale));
            cache.int8[index] = static_cast<std::int8_t>(std::min(127, std::max(-127, rounded)));
            cache.decoded_bf16[index] = decode_bf16(cache.bf16[index]);
            cache.decoded_int8[index] = cache.int8[index] * scale;
        }
    }
}

static bool read_finite_values(std::istream& input, float* values, int count) {
    for (int index = 0; index < count; ++index) {
        if (!(input >> values[index]) || !std::isfinite(values[index])) {
            return false;
        }
    }
    return true;
}

static int read_fixture(const char* path, float* query, TestCache& keys, TestCache& values) {
    std::ifstream input(path);
    int dimension = 0;
    int length = 0;
    if (!(input >> dimension >> length) || dimension != kHeadDim ||
        length <= 0 || length > kMaxContext) {
        std::cerr << "Invalid Q/K/V header: expected dimension " << kHeadDim
                  << " and context length in [1, " << kMaxContext << "]\n";
        return 0;
    }
    const int elements = length * kHeadDim;
    if (!read_finite_values(input, query, kHeadDim) ||
        !read_finite_values(input, keys.original, elements) ||
        !read_finite_values(input, values.original, elements) ||
        !(input >> std::ws).eof()) {
        std::cerr << "Invalid Q/K/V body: expected exactly one Q vector and two finite cache matrices\n";
        return 0;
    }
    return length;
}

static void reference_attention(const float* query, const float* keys, const float* values,
                                int length, double* output) {
    double scores[kMaxContext] = {};
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    for (int token = 0; token < length; ++token) {
        double dot = 0.0;
        for (int channel = 0; channel < kHeadDim; ++channel) {
            dot += static_cast<double>(query[channel]) * keys[token * kHeadDim + channel];
        }
        scores[token] = dot * scale;
    }

    const double max_score = *std::max_element(scores, scores + length);
    std::fill(output, output + kHeadDim, 0.0);
    double denominator = 0.0;
    for (int token = 0; token < length; ++token) {
        const double weight = std::exp(scores[token] - max_score);
        denominator += weight;
        for (int channel = 0; channel < kHeadDim; ++channel) {
            output[channel] += weight * values[token * kHeadDim + channel];
        }
    }
    for (int channel = 0; channel < kHeadDim; ++channel) {
        output[channel] /= denominator;
    }
}

struct ErrorStats {
    double squared_sum = 0.0;
    double max_abs = 0.0;
    int samples = 0;

    void add(double reference, double actual) {
        const double error = std::abs(actual - reference);
        squared_sum += error * error;
        max_abs = std::max(max_abs, error);
        ++samples;
    }

    double rmse() const {
        return std::sqrt(squared_sum / samples);
    }
};

#ifdef DECODE_GQA_CASES
static bool run_gqa_cases(const char* fixture) {
    static TestCache keys, values;
    static CacheWord pk[kPackedCacheWords], pv[kPackedCacheWords], ps[kMaxContext];
    float query[2 * kHeadDim];
    int fixture_length = 0;
    if (fixture) {
        std::ifstream input(fixture);
        int dimension = 0;
        if (!(input >> dimension >> fixture_length) || dimension != kHeadDim ||
            fixture_length <= 0 || fixture_length > kMaxContext ||
            !read_finite_values(input, query, 2 * kHeadDim) ||
            !read_finite_values(input, keys.original, fixture_length * kHeadDim) ||
            !read_finite_values(input, values.original, fixture_length * kHeadDim) ||
            !(input >> std::ws).eof()) {
            std::cerr << "Invalid group fixture: expected exact Q[2,D], K[L,D], V[L,D]\n";
            return false;
        }
    } else {
        generate_cache(keys, 0.19f);
        generate_cache(values, 1.73f);
        for (int d = 0; d < kHeadDim; ++d) {
            query[d] = 0.8f * std::cos(0.61f * d + 0.43f);
            query[kHeadDim + d] = 2.0f * std::sin(0.53f * d + 0.32f);
        }
    }
    encode_cache(keys, fixture ? fixture_length : kMaxContext);
    encode_cache(values, fixture ? fixture_length : kMaxContext);
#ifdef DECODE_SHORT_SWEEP
    const int lengths[] = {17, 64, 512};
#else
    const int lengths[] = {1, 3, 4, 5, 15, 16, 17, 31, 33, 64, 128, 256, 511, 512, 0, -1, 513, 17};
#endif
    const int count = fixture ? 1 : static_cast<int>(sizeof(lengths) / sizeof(lengths[0]));
    int txn = 0;
    std::cout << "context,format,txn_first,txn_count,logical_kv_bytes,head0_kernel_max_abs,head1_kernel_max_abs,head0_storage_max_abs,head1_storage_max_abs\n";
    for (int i = 0; i < count; ++i) {
        const int len = fixture ? fixture_length : lengths[i];
#ifdef DECODE_ASYM_KV
        constexpr int num_modes = 3;
#else
        constexpr int num_modes = 2;
#endif
        for (int mode = 0; mode < num_modes; ++mode) {
#ifndef DECODE_SHORT_SWEEP
            const bool invalid_mode = !fixture && i == count - 1;
            if (invalid_mode && mode == 1) break;
            const int call_mode = invalid_mode ? num_modes : mode;
#else
            const int call_mode = mode;
#endif
            const bool valid = len > 0 && len <= kMaxContext && call_mode < num_modes;
            pack_caches(keys.bf16, values.bf16, keys.int8, values.int8, keys.scale,
                        values.scale, len, call_mode, pk, pv, ps);
            float actual[2 * kHeadDim];
            std::fill(actual, actual + 2 * kHeadDim, 1234.0f);
#ifdef DECODE_GQA_PAIR
            decode_attention_packed_gqa2(query, pk, pv, ps, len, call_mode, actual);
            const int calls = 1;
#else
            decode_attention_packed(query, pk, pv, ps, len, call_mode, actual);
            decode_attention_packed(query + kHeadDim, pk, pv, ps, len, call_mode, actual + kHeadDim);
            const int calls = 2;
#endif
            double max_error[2] = {};
            double format_error[2] = {};
            double head_delta = 0.0;
            for (int h = 0; h < 2; ++h) {
                double expected[kHeadDim] = {};
                double original[kHeadDim] = {};
                const int base = h * kHeadDim;
                if (valid) {
                    reference_attention(query + base,
                        mode == 1 ? keys.decoded_int8 : keys.decoded_bf16,
                        mode == 0 ? values.decoded_bf16 : values.decoded_int8, len, expected);
                    reference_attention(query + base, keys.original, values.original, len, original);
                }
#ifdef DECODE_GQA_COMPARE_SINGLE
                if (call_mode < 2) {
                    float single[kHeadDim];
                    decode_attention_packed(query + base, pk, pv, ps, len, call_mode, single);
                    if (std::memcmp(single, actual + base, sizeof(single)) != 0) {
                        std::cerr << "Group differs bitwise from independent head " << h << '\n';
                        return false;
                    }
                }
#endif
                for (int d = 0; d < kHeadDim; ++d) {
                    const double error = std::abs(actual[base + d] - expected[d]);
                    if (!(error <= (valid ? 1e-4 : 0.0))) {
                        std::cerr << "Group mismatch: length=" << len << " mode=" << call_mode
                                  << " head=" << h << " channel=" << d << " error=" << error << '\n';
                        return false;
                    }
                    max_error[h] = std::max(max_error[h], error);
                    format_error[h] = std::max(format_error[h], std::abs(expected[d] - original[d]));
                    if (h == 1) head_delta = std::max(head_delta, std::abs(
                        expected[d] - static_cast<double>(actual[d])));
                }
            }
            if (!fixture && valid && len >= 17 && head_delta < 1e-3) {
                std::cerr << "Test does not distinguish the two heads\n";
                return false;
            }
            const int row_bytes = mode == 0 ? 4 * kHeadDim : mode == 1 ? 2 * kHeadDim + 8 : 3 * kHeadDim + 4;
            const int bytes = valid ? calls * len * row_bytes : 0;
            const char* name = call_mode == num_modes ? "INVALID" :
                mode == 0 ? "BF16" : mode == 1 ? "INT8" : "BF16K_INT8V";
            std::cout << len << ',' << name
                      << ',' << txn << ',' << calls << ',' << bytes << ',' << std::scientific
                      << std::setprecision(6) << max_error[0] << ',' << max_error[1]
                      << ',' << format_error[0] << ',' << format_error[1] << '\n';
            txn += calls;
        }
    }
    return true;
}
#else
static bool compare_formats(const char* fixture) {
    static TestCache keys, values;
    float query[kHeadDim];
    int fixture_length = 0;
    if (fixture) {
        fixture_length = read_fixture(fixture, query, keys, values);
        if (fixture_length == 0) {
            return false;
        }
    } else {
        generate_cache(keys, 0.19f);
        generate_cache(values, 1.73f);
        for (int channel = 0; channel < kHeadDim; ++channel) {
            query[channel] = std::cos(0.61f * channel + 0.43f);
        }
    }
    encode_cache(keys, fixture ? fixture_length : kMaxContext);
    encode_cache(values, fixture ? fixture_length : kMaxContext);

    std::cout << "context,cache_format,logical_kv_bytes,k_rmse,v_rmse,"
                 "output_rmse,output_max_abs,kernel_max_abs\n";
#ifdef DECODE_COMPARE_512_ONLY
    const int sweep_lengths[] = {kMaxContext};
#elif defined(DECODE_SHORT_SWEEP)
    const int sweep_lengths[] = {17, 64};
#else
    const int sweep_lengths[] = {1, 16, 64, 128, 256, kMaxContext};
#endif
    const int* lengths = fixture ? &fixture_length : sweep_lengths;
    const int cases = fixture ? 1 : static_cast<int>(sizeof(sweep_lengths) / sizeof(sweep_lengths[0]));
    for (int index = 0; index < cases; ++index) {
        const int length = lengths[index];
        double uncompressed[kHeadDim];
        reference_attention(query, keys.original, values.original, length, uncompressed);
        for (int mode = 0; mode <= 1; ++mode) {
            const bool quantized = mode == 1;
            const float* decoded_keys = quantized ? keys.decoded_int8 : keys.decoded_bf16;
            const float* decoded_values = quantized ? values.decoded_int8 : values.decoded_bf16;
            double storage_reference[kHeadDim];
            reference_attention(query, decoded_keys, decoded_values, length, storage_reference);

            float actual[kHeadDim];
            run_decode(query, keys.bf16, values.bf16, keys.int8, values.int8,
                       keys.scale, values.scale, length, mode, actual);
            ErrorStats k_error, v_error, storage_error, kernel_error;
            for (int index = 0; index < length * kHeadDim; ++index) {
                k_error.add(keys.original[index], decoded_keys[index]);
                v_error.add(values.original[index], decoded_values[index]);
            }
            for (int channel = 0; channel < kHeadDim; ++channel) {
                if (!(std::abs(static_cast<double>(actual[channel]) -
                               storage_reference[channel]) <= 1e-4)) {
                    std::cerr << "Reference mismatch: mode=" << mode << ", length=" << length
                              << ", channel=" << channel << ", actual=" << actual[channel]
                              << ", expected=" << storage_reference[channel] << '\n';
                    return false;
                }
                kernel_error.add(storage_reference[channel], actual[channel]);
                storage_error.add(uncompressed[channel], storage_reference[channel]);
            }

            const std::size_t bf16_bytes = 2 * kHeadDim * sizeof(std::uint16_t);
            const std::size_t int8_bytes = 2 * kHeadDim * sizeof(std::int8_t) + 2 * sizeof(float);
            std::cout << length << ',' << (quantized ? "INT8" : "BF16") << ','
                      << length * (quantized ? int8_bytes : bf16_bytes) << ','
                      << std::scientific << std::setprecision(6)
                      << k_error.rmse() << ',' << v_error.rmse() << ','
                      << storage_error.rmse() << ',' << storage_error.max_abs << ','
                      << kernel_error.max_abs << '\n';
        }
    }
    return true;
}

#endif  // DECODE_GQA_CASES

int main(int argc, char** argv) {
    if (argc != 1 && (argc != 3 || std::strcmp(argv[1], "--fixture") != 0)) {
        std::cerr << "Usage: " << argv[0] << " [--fixture <qkv.txt>]\n";
        return 1;
    }
    const char* fixture = argc == 3 ? argv[2] : nullptr;
#ifdef DECODE_GQA_CASES
    if (!run_gqa_cases(fixture)) {
        return 1;
    }
#else
#ifndef DECODE_SWEEP_ONLY
    if (!fixture && !check_exact_values()) {
        return 1;
    }
#endif
    if (!compare_formats(fixture)) {
        return 1;
    }
#endif  // DECODE_GQA_CASES
    std::cout << "PASS: decode attention tests\n";
    return 0;
}
