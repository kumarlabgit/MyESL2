#pragma once

// ---------------------------------------------------------------------------
// feature_normalize — the column-wise transform behind --feature-normalize.
//
// Every column becomes (x - mean) / scale, where the mode decides the scale:
//
//   center   1
//   zscore   the column's standard deviation
//   slep     sqrt(sum(x^2) / N), on the column before centering; what SLEP calls
//            opts.nFlag=1 (mcLeastR.m)
//
// Fitting is separate from applying because the rows that define the transform
// are not always all the rows it is applied to. fm::fit_normalization
// (feature_matrix.hpp) fits it; a sample missing from a column's file (NaN) is
// left out of the fit and transforms to 0.
// ---------------------------------------------------------------------------

#include <armadillo>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace feature_normalize {

struct Params {
    std::vector<double> mean;
    std::vector<double> scale;
};

inline void validate_mode(const std::string& mode)
{
    if (mode != "center" && mode != "zscore" && mode != "slep")
        throw std::runtime_error("--feature-normalize: unknown mode '"
            + mode + "' (expected: none, center, zscore, slep)");
}

/// One value of column j, transformed. NaN marks a sample missing from the
/// column's input file: it becomes 0, the column mean, so it adds nothing to a
/// prediction, as evaluate scores a species missing from a file.
inline float value(float x, const Params& p, uint64_t j)
{
    if (std::isnan(x)) return 0.0f;
    return (x - static_cast<float>(p.mean[j])) / static_cast<float>(p.scale[j]);
}

} // namespace feature_normalize
