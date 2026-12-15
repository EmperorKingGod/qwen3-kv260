#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

extern "C" void qwen3_gqa2(const float*, const std::uint64_t*, const std::uint64_t*,
                           const std::uint64_t*, int, int, float*);
extern "C" void qwen3_gqa2_single_exp(const float*, const std::uint64_t*, const std::uint64_t*,
                                      const std::uint64_t*, int, int, float*);

static std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static void put(std::vector<std::uint64_t>& words, int i, int v, bool int8) {
    if (int8)
        words[i / 8] |= std::uint64_t(std::uint8_t(v)) << (8 * (i % 8));
    else
        words[i / 4] |= std::uint64_t(bits(float(v)) >> 16) << (16 * (i % 4));
}

int main() {
    int tests = 0;
    const int lengths[] = {1, 3, 4, 5, 17, 64, 512};
    // Rising/falling score sequences, all ties, and alternating large gaps.
    for (int n : lengths) for (int mode = 0; mode < 3; ++mode)
        for (int pattern = 0; pattern < 3; ++pattern) {
            std::vector<std::uint64_t> k(16384), v(16384), s(512);
            float q[256] = {}, base[256], candidate[256];
            q[0] = 128.0f;
            q[128] = -128.0f;
            for (int r = 0; r < n; ++r) {
                const int score = pattern == 0 ? (r * 200 / n) - 100 :
                    pattern == 1 ? -7 : (r % 2 ? 120 : -120);
                put(k, r * 128, score, mode == 1);
                const float vs = float(1 + r % 7) / 16;
                if (mode == 1) s[r] = bits(1.0f) | (std::uint64_t(bits(vs)) << 32);
                if (mode == 2) s[r/2] |= std::uint64_t(bits(vs)) << (32 * (r%2));
                for (int d = 0; d < 128; ++d)
                    put(v, r * 128 + d, (r * 7 + d) % 255 - 127, mode != 0);
            }
            qwen3_gqa2(q, k.data(), v.data(), s.data(), n, mode, base);
            qwen3_gqa2_single_exp(q, k.data(), v.data(), s.data(), n, mode, candidate);
            for (int d = 0; d < 256; ++d)
                if (!std::isfinite(candidate[d]) || bits(base[d]) != bits(candidate[d])) {
                    std::cerr << "Mismatch: length " << n << ", mode " << mode
                              << ", pattern " << pattern << ", channel " << d << "\n";
                    return 1;
                }
            ++tests;
        }
    std::cout << "PASS: " << tests << " finite-input GQA A/B cases, bitwise equal\n";
}
