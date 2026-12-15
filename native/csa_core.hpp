// csa_core.hpp - speed-critical parts of the CSA compressor in plain C++17.
//
// No Python here: csa_native.cpp wraps these functions for Python (pybind11).
//
//   ssim_sums     SSIM map summed over the image interior and over a text mask,
//                 computed in one pass, multi-threaded, without storing the map.
//   levenshtein   edit distance between two integer sequences (characters or words).
//   fill_rects    255-filled rectangles (the letter boxes) in a zeroed mask.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace csa {

// ------------------------------------------------------------------ SSIM
//
// Matches cscompress.metrics.ssim_map exactly:
//   7x7 uniform window (cv2.blur), OpenCV BORDER_REFLECT ("cba|abcd|dcb"),
//   sample (co)variance factor n = 49/48, C1 = (0.01*255)^2, C2 = (0.03*255)^2.
// Window sums of a, b, a^2, b^2 and a*b are integers, so they are kept in
// int64 and are exact; only the final SSIM formula uses doubles.

struct SsimSums {
    double global_sum = 0.0;    // SSIM summed over rows/cols [3, H-3) x [3, W-3)
    long long global_count = 0;
    double text_sum = 0.0;      // SSIM summed over pixels where mask != 0
    long long text_count = 0;
};

inline std::ptrdiff_t reflect(std::ptrdiff_t i, std::ptrdiff_t n) {
    // OpenCV BORDER_REFLECT: -1 -> 0, -2 -> 1, n -> n-1, n+1 -> n-2
    if (n == 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - i - 1;
    }
    return i;
}

namespace detail {

constexpr int R = 3;          // window radius (7x7)
constexpr int WIN = 2 * R + 1;

inline void ssim_rows(const std::uint8_t* a, const std::uint8_t* b, const std::uint8_t* mask,
                      std::ptrdiff_t H, std::ptrdiff_t W, std::ptrdiff_t y0, std::ptrdiff_t y1,
                      SsimSums& out) {
    const double N = double(WIN) * WIN;
    const double cov_norm = N / (N - 1.0);
    const double C1 = (0.01 * 255) * (0.01 * 255);
    const double C2 = (0.03 * 255) * (0.03 * 255);
    const std::ptrdiff_t PW = W + 2 * R;           // padded row width

    // reflected column index for each padded position
    std::vector<std::ptrdiff_t> xs(PW);
    for (std::ptrdiff_t px = 0; px < PW; ++px) xs[px] = reflect(px - R, W);

    // vertical window sums per padded column
    std::vector<long long> sa(PW, 0), sb(PW, 0), saa(PW, 0), sbb(PW, 0), sab(PW, 0);
    auto add_row = [&](std::ptrdiff_t y, int sign) {
        const std::uint8_t* ra = a + reflect(y, H) * W;
        const std::uint8_t* rb = b + reflect(y, H) * W;
        for (std::ptrdiff_t px = 0; px < PW; ++px) {
            const long long va = ra[xs[px]], vb = rb[xs[px]];
            sa[px] += sign * va;
            sb[px] += sign * vb;
            saa[px] += sign * va * va;
            sbb[px] += sign * vb * vb;
            sab[px] += sign * va * vb;
        }
    };
    for (std::ptrdiff_t y = y0 - R; y <= y0 + R; ++y) add_row(y, +1);

    for (std::ptrdiff_t y = y0; y < y1; ++y) {
        if (y > y0) {                               // slide the window down one row
            add_row(y - R - 1, -1);
            add_row(y + R, +1);
        }
        const bool row_inner = (y >= R) && (y < H - R);
        const std::uint8_t* mrow = mask ? mask + y * W : nullptr;
        long long ha = 0, hb = 0, haa = 0, hbb = 0, hab = 0;
        for (int k = 0; k < WIN; ++k) {
            ha += sa[k]; hb += sb[k]; haa += saa[k]; hbb += sbb[k]; hab += sab[k];
        }
        for (std::ptrdiff_t x = 0; x < W; ++x) {
            if (x > 0) {                            // slide the window right one column
                const std::ptrdiff_t out_c = x - 1, in_c = x + 2 * R;
                ha += sa[in_c] - sa[out_c];
                hb += sb[in_c] - sb[out_c];
                haa += saa[in_c] - saa[out_c];
                hbb += sbb[in_c] - sbb[out_c];
                hab += sab[in_c] - sab[out_c];
            }
            const bool inner = row_inner && x >= R && x < W - R;
            const bool in_mask = mrow && mrow[x];
            if (!inner && !in_mask) continue;
            const double ux = ha / N, uy = hb / N;
            const double vx = cov_norm * (haa / N - ux * ux);
            const double vy = cov_norm * (hbb / N - uy * uy);
            const double vxy = cov_norm * (hab / N - ux * uy);
            const double s = ((2 * ux * uy + C1) * (2 * vxy + C2)) /
                             ((ux * ux + uy * uy + C1) * (vx + vy + C2));
            if (inner) { out.global_sum += s; ++out.global_count; }
            if (in_mask) { out.text_sum += s; ++out.text_count; }
        }
    }
}

}  // namespace detail

// a, b, mask: row-major H x W uint8 (mask may be nullptr). threads <= 0: all cores.
inline SsimSums ssim_sums(const std::uint8_t* a, const std::uint8_t* b, const std::uint8_t* mask,
                          std::ptrdiff_t H, std::ptrdiff_t W, int threads = 0) {
    SsimSums total;
    if (H <= 0 || W <= 0) return total;
    unsigned hw = std::thread::hardware_concurrency();
    int n = threads > 0 ? threads : int(hw ? hw : 1);
    // at least ~64 rows per thread, otherwise the start-up sums cost more than they save
    n = std::max(1, std::min<int>(n, int((H + 63) / 64)));
    std::vector<SsimSums> part(n);
    std::vector<std::thread> pool;
    const std::ptrdiff_t step = (H + n - 1) / n;
    for (int t = 0; t < n; ++t) {
        const std::ptrdiff_t y0 = t * step, y1 = std::min(H, y0 + step);
        if (y0 >= y1) break;
        if (t == n - 1 || n == 1) {
            detail::ssim_rows(a, b, mask, H, W, y0, y1, part[t]);   // last band on this thread
        } else {
            pool.emplace_back([=, &part] { detail::ssim_rows(a, b, mask, H, W, y0, y1, part[t]); });
        }
    }
    for (auto& th : pool) th.join();
    for (const auto& p : part) {
        total.global_sum += p.global_sum;
        total.global_count += p.global_count;
        total.text_sum += p.text_sum;
        total.text_count += p.text_count;
    }
    return total;
}

// ------------------------------------------------------------------ Levenshtein

// Edit distance (insert / delete / substitute, cost 1 each), O(n*m) time, O(min) memory.
inline long long levenshtein(const std::int32_t* a, std::ptrdiff_t n, const std::int32_t* b, std::ptrdiff_t m) {
    if (n < m) { std::swap(a, b); std::swap(n, m); }   // b is the shorter one
    if (m == 0) return n;
    std::vector<long long> prev(m + 1), cur(m + 1);
    for (std::ptrdiff_t j = 0; j <= m; ++j) prev[j] = j;
    for (std::ptrdiff_t i = 1; i <= n; ++i) {
        cur[0] = i;
        const std::int32_t ca = a[i - 1];
        for (std::ptrdiff_t j = 1; j <= m; ++j) {
            const long long sub = prev[j - 1] + (ca != b[j - 1]);
            const long long del = prev[j] + 1;
            const long long ins = cur[j - 1] + 1;
            cur[j] = std::min(sub, std::min(del, ins));
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

// ------------------------------------------------------------------ letter-box mask

// boxes: n rows of (x, y, w, h). out: H x W, zeroed by the caller; boxes are clipped.
inline void fill_rects(const std::int32_t* boxes, std::ptrdiff_t n, std::uint8_t* out,
                       std::ptrdiff_t H, std::ptrdiff_t W) {
    for (std::ptrdiff_t k = 0; k < n; ++k) {
        const std::int32_t* r = boxes + 4 * k;
        const std::ptrdiff_t x0 = std::max<std::ptrdiff_t>(0, r[0]);
        const std::ptrdiff_t y0 = std::max<std::ptrdiff_t>(0, r[1]);
        const std::ptrdiff_t x1 = std::min<std::ptrdiff_t>(W, std::ptrdiff_t(r[0]) + r[2]);
        const std::ptrdiff_t y1 = std::min<std::ptrdiff_t>(H, std::ptrdiff_t(r[1]) + r[3]);
        for (std::ptrdiff_t y = y0; y < y1; ++y)
            std::fill(out + y * W + x0, out + y * W + std::max(x0, x1), std::uint8_t(255));
    }
}

}  // namespace csa
