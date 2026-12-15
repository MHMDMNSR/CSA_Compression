// csa_native.cpp - pybind11 bindings for csa_core.hpp.
//
// Built as the Python module cscompress._csa_native (a .pyd on Windows, a .so elsewhere)
// by setup_native.py. The GIL is released while C++ runs, so several Python threads
// can score candidates at the same time.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>

#include "csa_core.hpp"

namespace py = pybind11;

using U8 = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using I32 = py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>;

static void check_2d(const py::buffer_info& b, const char* name) {
    if (b.ndim != 2) throw std::invalid_argument(std::string(name) + " must be a 2-D (grayscale) uint8 image");
}

// (global_sum, global_count, text_sum, text_count); see csa::ssim_sums
static py::tuple ssim_sums(U8 a, U8 b, std::optional<U8> mask, int threads) {
    py::buffer_info ba = a.request(), bb = b.request();
    check_2d(ba, "a");
    check_2d(bb, "b");
    if (ba.shape[0] != bb.shape[0] || ba.shape[1] != bb.shape[1])
        throw std::invalid_argument("a and b must have the same size");
    const std::uint8_t* m = nullptr;
    py::buffer_info bm;
    if (mask) {
        bm = mask->request();
        check_2d(bm, "mask");
        if (bm.shape[0] != ba.shape[0] || bm.shape[1] != ba.shape[1])
            throw std::invalid_argument("mask must have the same size as the images");
        m = static_cast<const std::uint8_t*>(bm.ptr);
    }
    const auto* pa = static_cast<const std::uint8_t*>(ba.ptr);
    const auto* pb = static_cast<const std::uint8_t*>(bb.ptr);
    const std::ptrdiff_t H = ba.shape[0], W = ba.shape[1];
    csa::SsimSums s;
    {
        py::gil_scoped_release release;
        s = csa::ssim_sums(pa, pb, m, H, W, threads);
    }
    return py::make_tuple(s.global_sum, s.global_count, s.text_sum, s.text_count);
}

static long long levenshtein(I32 a, I32 b) {
    py::buffer_info ba = a.request(), bb = b.request();
    const auto* pa = static_cast<const std::int32_t*>(ba.ptr);
    const auto* pb = static_cast<const std::int32_t*>(bb.ptr);
    const std::ptrdiff_t n = ba.size, m = bb.size;
    py::gil_scoped_release release;
    return csa::levenshtein(pa, n, pb, m);
}

static U8 fill_rects(I32 boxes, std::ptrdiff_t H, std::ptrdiff_t W) {
    if (H <= 0 || W <= 0) throw std::invalid_argument("H and W must be positive");
    py::buffer_info bx = boxes.request();
    if (bx.size % 4 != 0) throw std::invalid_argument("boxes must have 4 columns: x, y, w, h");
    U8 out({H, W});
    auto* po = out.mutable_data();
    const auto* pbx = static_cast<const std::int32_t*>(bx.ptr);
    const std::ptrdiff_t n = bx.size / 4;
    {
        py::gil_scoped_release release;
        std::fill(po, po + H * W, std::uint8_t(0));
        csa::fill_rects(pbx, n, po, H, W);
    }
    return out;
}

PYBIND11_MODULE(_csa_native, m) {
    m.doc() = "C++ speed-ups for the CSA compressor (SSIM, Levenshtein, letter-box mask)";
    m.def("ssim_sums", &ssim_sums, py::arg("a"), py::arg("b"), py::arg("mask") = py::none(),
          py::arg("threads") = 0,
          "SSIM (7x7, as cscompress.metrics) summed over the interior and over the mask: "
          "(global_sum, global_count, text_sum, text_count)");
    m.def("levenshtein", &levenshtein, py::arg("a"), py::arg("b"),
          "Edit distance between two int32 sequences");
    m.def("fill_rects", &fill_rects, py::arg("boxes"), py::arg("height"), py::arg("width"),
          "H x W uint8 mask with 255 inside each (x, y, w, h) box");
}
