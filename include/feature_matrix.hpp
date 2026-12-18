#pragma once

// ---------------------------------------------------------------------------
// feature_matrix — the encoded sample × feature matrix behind one interface.
//
// Every solver reads the matrix only through two products, A·x and Aᵀ·r. Putting
// those (plus the few element reads the pipeline needs) behind this interface
// lets a run hold the matrix in whichever layout fits in memory: the dense
// column-major matrix below, or a 2-bit packed one (packed_matrix.hpp) for data
// whose cells take at most three values.
//
// A matrix is built, optionally subset and normalized, then shared read-only by
// every solver thread; the const members are safe to call concurrently.
// ---------------------------------------------------------------------------

#include "cblas_decl.hpp"
#include "feature_normalize.hpp"

#include <armadillo>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace fm {

class FeatureMatrix {
public:
    virtual ~FeatureMatrix() = default;

    virtual uint64_t rows() const = 0;
    virtual uint64_t cols() const = 0;

    /// trans=false: out = A·in, `in` has cols() entries and `out` rows().
    /// trans=true:  out = Aᵀ·in, `in` has rows() entries and `out` cols().
    /// `out` is overwritten. A matrix supports the precision it was built in;
    /// asking for the other one is a programming error and throws.
    virtual void multiply(bool trans, const float*  in, float*  out) const = 0;
    virtual void multiply(bool trans, const double* in, double* out) const = 0;

    /// One cell, as the solver sees it.
    virtual float value(uint64_t i, uint64_t j) const = 0;

    /// Column j for the rows listed (every row when `rows` is empty), in order.
    /// Feeds fit_normalization, so it must give exactly the cell values.
    virtual void column(uint64_t j, const std::vector<uint32_t>& rows,
                        std::vector<float>& out) const = 0;

    /// A new matrix holding the listed rows in order; a row may repeat.
    virtual std::unique_ptr<FeatureMatrix> subset_rows(const std::vector<uint32_t>& rows) const = 0;

    /// Transform every cell with feature_normalize::value. Called once, before the
    /// matrix is shared.
    virtual void normalize(const feature_normalize::Params& p) = 0;

    /// Bytes this matrix holds, for memory reporting.
    virtual uint64_t bytes() const = 0;

    /// "dense" or "packed".
    virtual std::string storage() const = 0;
};

/// Fit the transform (feature_normalize.hpp) on `rows` of X, or on all of X
/// when `rows` is empty. A row listed twice counts twice, as an up-sampled one
/// does to the solver. Read through the interface, the same values in the same
/// order, so dense and packed matrices give identical parameters. A NaN cell (a
/// sample missing from the column's file) is left out of its column's fit.
inline feature_normalize::Params fit_normalization(const FeatureMatrix& X, const std::string& mode,
                                                   const std::vector<uint32_t>& rows = {})
{
    feature_normalize::validate_mode(mode);
    // A constant column (or, for slep, an all-zero one) is left unscaled.
    auto safe = [](double s) { return std::abs(s) <= 1e-10 ? 1.0 : s; };

    feature_normalize::Params p;
    p.mean.assign(X.cols(), 0.0);
    p.scale.assign(X.cols(), 1.0);
    std::vector<float> col;
    for (uint64_t j = 0; j < X.cols(); ++j) {
        X.column(j, rows, col);
        double s = 0.0;
        uint64_t n = 0;
        for (float v : col)
            if (!std::isnan(v)) { s += v; ++n; }
        if (n == 0) continue;  // no sample has the column's file
        p.mean[j] = s / static_cast<double>(n);

        if (mode == "center") continue;
        const double origin = (mode == "zscore") ? p.mean[j] : 0.0;
        double s2 = 0.0;
        for (float v : col) {
            if (std::isnan(v)) continue;
            double d = static_cast<double>(v) - origin;
            s2 += d * d;
        }
        p.scale[j] = safe(std::sqrt(s2 / static_cast<double>(n)));
    }
    return p;
}

// ---------------------------------------------------------------------------
// Dense column-major matrix in the solver's precision.
//
// T = float for fp32 runs, double for fp64. An fp64 run converts the encoded
// float matrix once, when the matrix is built, instead of once per solver call
// in every thread; the values are the same, so the products are too.
// ---------------------------------------------------------------------------
template <typename T>
class DenseMatrix final : public FeatureMatrix {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
public:
    explicit DenseMatrix(arma::Mat<T>&& m) : m_(std::move(m)) {}

    uint64_t rows() const override { return m_.n_rows; }
    uint64_t cols() const override { return m_.n_cols; }

    void multiply(bool trans, const float* in, float* out) const override
    {
        if constexpr (std::is_same_v<T, float>) gemv(trans, in, out);
        else throw std::logic_error("feature matrix holds fp64 values; fp32 product requested");
    }
    void multiply(bool trans, const double* in, double* out) const override
    {
        if constexpr (std::is_same_v<T, double>) gemv(trans, in, out);
        else throw std::logic_error("feature matrix holds fp32 values; fp64 product requested");
    }

    float value(uint64_t i, uint64_t j) const override { return static_cast<float>(m_(i, j)); }

    void column(uint64_t j, const std::vector<uint32_t>& rows, std::vector<float>& out) const override
    {
        const T* c = m_.colptr(j);
        if (rows.empty()) {
            out.resize(m_.n_rows);
            for (arma::uword i = 0; i < m_.n_rows; ++i) out[i] = static_cast<float>(c[i]);
        } else {
            out.resize(rows.size());
            for (size_t i = 0; i < rows.size(); ++i) out[i] = static_cast<float>(c[rows[i]]);
        }
    }

    std::unique_ptr<FeatureMatrix> subset_rows(const std::vector<uint32_t>& rows) const override
    {
        arma::uvec idx(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) idx[i] = rows[i];
        return std::make_unique<DenseMatrix<T>>(arma::Mat<T>(m_.rows(idx)));
    }

    void normalize(const feature_normalize::Params& p) override
    {
        // Computed in float, as feature_normalize::value is, so an fp64 matrix
        // holds exactly the values the fp32 path would have converted.
        for (arma::uword j = 0; j < m_.n_cols; ++j)
            for (arma::uword i = 0; i < m_.n_rows; ++i)
                m_(i, j) = static_cast<T>(
                    feature_normalize::value(static_cast<float>(m_(i, j)), p, j));
    }

    uint64_t bytes() const override { return uint64_t(m_.n_elem) * sizeof(T); }
    std::string storage() const override { return "dense"; }

    const arma::Mat<T>& mat() const { return m_; }
    /// Give up the values, leaving this matrix empty.
    arma::Mat<T> take() { return std::move(m_); }

private:
    // The exact call each solver made on its own matrix before this interface
    // existed, so results are unchanged byte for byte.
    void gemv(bool trans, const T* in, T* out) const
    {
        const int M = static_cast<int>(m_.n_rows);
        const int N = static_cast<int>(m_.n_cols);
        const int op = trans ? MYESL_CBLAS_TRANS : MYESL_CBLAS_NO_TRANS;
        if constexpr (std::is_same_v<T, float>)
            cblas_sgemv(MYESL_CBLAS_COL_MAJOR, op, M, N, 1.0f, m_.memptr(), M, in, 1, 0.0f, out, 1);
        else
            cblas_dgemv(MYESL_CBLAS_COL_MAJOR, op, M, N, 1.0, m_.memptr(), M, in, 1, 0.0, out, 1);
    }

    arma::Mat<T> m_;
};

/// Wrap an encoded float matrix in the run's precision. The float matrix is
/// consumed; for fp64 it is converted and then freed.
inline std::unique_ptr<FeatureMatrix> make_dense(arma::fmat&& m, bool fp64)
{
    if (!fp64) return std::make_unique<DenseMatrix<float>>(std::move(m));
    arma::mat d = arma::conv_to<arma::mat>::from(m);
    m.reset();
    return std::make_unique<DenseMatrix<double>>(std::move(d));
}

/// The matrix a run multiplies, in its precision. Encode builds, normalizes and
/// balances a dense matrix in float; an fp64 run converts it here, once. A
/// packed matrix decodes to either precision and is returned as is.
inline std::unique_ptr<FeatureMatrix> in_precision(std::unique_ptr<FeatureMatrix> m, bool fp64)
{
    if (!fp64) return m;
    if (auto* dense = dynamic_cast<DenseMatrix<float>*>(m.get())) {
        arma::fmat f = dense->take();
        m.reset();
        return make_dense(std::move(f), true);
    }
    return m;
}

} // namespace fm
