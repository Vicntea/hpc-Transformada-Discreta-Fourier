// cpu_fft.cpp
// Minimal DFT (O(N^2)) implementations: sequential and OpenMP-parallelized
// Exposed to Python using pybind11 as the `cpu_fft` module.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <complex>
#include <vector>
#include <cmath>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

// MSVC with C++14 may not treat std::acos as constexpr; use a non-constexpr const instead.
const double PI = std::acos(-1.0);

// Sequential DFT: input is a 1-D array of real samples (double).
// Returns a 1-D numpy array of std::complex<double> of length N.
py::array_t<std::complex<double>> dft_sequential(py::array_t<double> input) {
    auto buf = input.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("dft_sequential: input must be 1-D array");
    }
    size_t N = static_cast<size_t>(buf.shape[0]);
    // Allocate output array
    py::array_t<std::complex<double>> result(N);
    auto out = result.mutable_data();

    const double* data = static_cast<const double*>(buf.ptr);

    for (size_t k = 0; k < N; ++k) {
        std::complex<double> sum(0.0, 0.0);
        for (size_t n = 0; n < N; ++n) {
            double angle = -2.0 * PI * static_cast<double>(k) * static_cast<double>(n) / static_cast<double>(N);
            // e^{-i * angle} = cos(angle) - i sin(angle)
            std::complex<double> twiddle = std::polar(1.0, angle);
            sum += twiddle * data[n];
        }
        out[k] = sum;
    }

    return result;
}

// OpenMP-parallelized DFT: parallelize the outer loop over k.
// Uses #pragma omp parallel for for parallel execution across k values.
py::array_t<std::complex<double>> dft_openmp(py::array_t<double> input) {
    auto buf = input.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("dft_openmp: input must be 1-D array");
    }
    size_t N = static_cast<size_t>(buf.shape[0]);
    py::array_t<std::complex<double>> result(N);
    auto out = result.mutable_data();
    const double* data = static_cast<const double*>(buf.ptr);

#if defined(_OPENMP)
    // Parallelize over output bins k.
#pragma omp parallel for schedule(static)
    for (int64_t kk = 0; kk < static_cast<int64_t>(N); ++kk) {
        size_t k = static_cast<size_t>(kk);
        std::complex<double> sum(0.0, 0.0);
        for (size_t n = 0; n < N; ++n) {
            double angle = -2.0 * PI * static_cast<double>(k) * static_cast<double>(n) / static_cast<double>(N);
            std::complex<double> twiddle = std::polar(1.0, angle);
            sum += twiddle * data[n];
        }
        out[k] = sum;
    }
#else
    // Fallback: no OpenMP available, run sequentially
    for (size_t k = 0; k < N; ++k) {
        std::complex<double> sum(0.0, 0.0);
        for (size_t n = 0; n < N; ++n) {
            double angle = -2.0 * PI * static_cast<double>(k) * static_cast<double>(n) / static_cast<double>(N);
            std::complex<double> twiddle = std::polar(1.0, angle);
            sum += twiddle * data[n];
        }
        out[k] = sum;
    }
#endif

    return result;
}

PYBIND11_MODULE(cpu_fft, m) {
    m.doc() = "Simple naive DFT (O(N^2)) — sequential and OpenMP versions for benchmarking";
    m.def("dft_sequential", &dft_sequential, "Compute DFT (sequential) on real samples (1-D numpy array)");
    m.def("dft_openmp", &dft_openmp, "Compute DFT (OpenMP parallelized) on real samples (1-D numpy array)");
}
