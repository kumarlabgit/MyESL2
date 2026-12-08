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
// are not always all the rows it is applied to.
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

/// Fit the transform on `rows` of X, or on all of X when `rows` is empty. A row
/// listed twice counts twice, as an up-sampled one does to the solver.
inline Params fit(const arma::fmat& X, const std::string& mode,
                  const std::vector<uint32_t>& rows = {})
{
    validate_mode(mode);
    const uint32_t n = rows.empty() ? static_cast<uint32_t>(X.n_rows)
                                    : static_cast<uint32_t>(rows.size());
    auto row = [&](uint32_t i) { return rows.empty() ? i : rows[i]; };
    // A constant column (or, for slep, an all-zero one) is left unscaled.
    auto safe = [](double s) { return std::abs(s) <= 1e-10 ? 1.0 : s; };

    Params p;
    p.mean.assign(X.n_cols, 0.0);
    p.scale.assign(X.n_cols, 1.0);
    for (arma::uword j = 0; j < X.n_cols; ++j) {
        double s = 0.0;
        for (uint32_t i = 0; i < n; ++i) s += X(row(i), j);
        p.mean[j] = s / static_cast<double>(n);

        if (mode == "center") continue;
        const double origin = (mode == "zscore") ? p.mean[j] : 0.0;
        double s2 = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            double d = static_cast<double>(X(row(i), j)) - origin;
            s2 += d * d;
        }
        p.scale[j] = safe(std::sqrt(s2 / static_cast<double>(n)));
    }
    return p;
}

/// One value of column j, transformed.
inline float value(float x, const Params& p, uint64_t j)
{
    return (x - static_cast<float>(p.mean[j])) / static_cast<float>(p.scale[j]);
}

/// Transform every row of X in place.
inline void apply(arma::fmat& X, const Params& p)
{
    for (arma::uword j = 0; j < X.n_cols; ++j)
        for (arma::uword i = 0; i < X.n_rows; ++i)
            X(i, j) = value(X(i, j), p, j);
}

} // namespace feature_normalize
