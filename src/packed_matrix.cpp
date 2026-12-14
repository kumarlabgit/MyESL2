// packed_matrix.cpp — the 2-bit packed FeatureMatrix (see packed_matrix.hpp).
//
// Adapted from PackedColumns in the RepTrait memory-optimization prototype:
// the same byte layout and the same decode-a-tile-then-gemv product, with the
// lookup table built per column from the matrix's value table and normalization
// parameters so every decoded cell equals the dense cell.

#include "packed_matrix.hpp"

#include "cblas_decl.hpp"
#include "feature_normalize.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>

namespace fm {

namespace {

inline uint8_t read_code(const uint8_t* col, uint64_t i)
{
    return static_cast<uint8_t>((col[i >> 2] >> (2 * (i & 3))) & 3u);
}

template <typename T>
std::array<T, 4> widen(const std::array<float, 4>& v)
{
    return {static_cast<T>(v[0]), static_cast<T>(v[1]), static_cast<T>(v[2]), static_cast<T>(v[3])};
}

/// Decode one column of `rows` cells into `dest`, four cells per byte.
template <typename T>
void decode_column(const uint8_t* src, uint64_t rows, const std::array<T, 4>& lut, T* dest)
{
    uint64_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const unsigned b = src[r >> 2];
        dest[r]     = lut[b & 3u];
        dest[r + 1] = lut[(b >> 2) & 3u];
        dest[r + 2] = lut[(b >> 4) & 3u];
        dest[r + 3] = lut[b >> 6];
    }
    if (r < rows) {
        const unsigned b = src[r >> 2];
        for (unsigned shift = 0; r < rows; ++r, shift += 2) dest[r] = lut[(b >> shift) & 3u];
    }
}

inline void gemv(int op, int M, int N, const float* A, const float* x, float beta, float* y)
{
    cblas_sgemv(MYESL_CBLAS_COL_MAJOR, op, M, N, 1.0f, A, M, x, 1, beta, y, 1);
}

inline void gemv(int op, int M, int N, const double* A, const double* x, double beta, double* y)
{
    cblas_dgemv(MYESL_CBLAS_COL_MAJOR, op, M, N, 1.0, A, M, x, 1, beta, y, 1);
}

} // namespace

PackedMatrix::PackedMatrix(uint64_t rows, uint64_t cols, const std::array<float, 4>& values)
    : rows_(rows), cols_(cols), stride_((rows + 3) / 4), values_(values)
{
    if (values[0] != 0.0f)
        throw std::invalid_argument("PackedMatrix: values[0] must be 0.0f");
    values_[0] = 0.0f;  // -0.0f compares equal; store +0.0f, as a zeroed dense matrix holds
    codes_.assign(cols_ * stride_, 0);
}

void PackedMatrix::set(uint64_t i, uint64_t j, uint8_t code)
{
    // Checked in every build, as the dense sink's Armadillo accessor is: an
    // encoder whose two passes disagree on a column count must fail, not write
    // past the codes.
    if (i >= rows_ || j >= cols_ || code > 3)
        throw std::out_of_range("PackedMatrix::set: cell (" + std::to_string(i) + ", "
                                + std::to_string(j) + ") code " + std::to_string(code)
                                + " outside " + std::to_string(rows_) + " x "
                                + std::to_string(cols_));
    uint8_t& b = codes_[j * stride_ + (i >> 2)];
    const unsigned shift = 2 * static_cast<unsigned>(i & 3);
    b = static_cast<uint8_t>((b & ~(3u << shift)) | (static_cast<unsigned>(code) << shift));
}

uint8_t PackedMatrix::code(uint64_t i, uint64_t j) const
{
    assert(i < rows_ && j < cols_);
    return read_code(column_codes(j), i);
}

std::array<float, 4> PackedMatrix::lut(uint64_t j) const
{
    if (!norm_) return values_;
    std::array<float, 4> l;
    for (int c = 0; c < 4; ++c) l[c] = feature_normalize::value(values_[c], *norm_, j);
    return l;
}

float PackedMatrix::value(uint64_t i, uint64_t j) const
{
    const float v = values_[code(i, j)];
    return norm_ ? feature_normalize::value(v, *norm_, j) : v;
}

void PackedMatrix::column(uint64_t j, const std::vector<uint32_t>& rows,
                          std::vector<float>& out) const
{
    assert(j < cols_);
    const std::array<float, 4> l = lut(j);
    const uint8_t* src = column_codes(j);
    if (rows.empty()) {
        out.resize(rows_);
        decode_column(src, rows_, l, out.data());
    } else {
        out.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            assert(rows[i] < rows_);
            out[i] = l[read_code(src, rows[i])];
        }
    }
}

std::unique_ptr<FeatureMatrix> PackedMatrix::subset_rows(const std::vector<uint32_t>& rows) const
{
    for (uint32_t r : rows)
        if (r >= rows_)
            throw std::out_of_range("PackedMatrix::subset_rows: row " + std::to_string(r)
                                    + " out of range (" + std::to_string(rows_) + " rows)");

    auto sub = std::make_unique<PackedMatrix>(rows.size(), cols_, values_);
    const uint64_t n = rows.size();
    for (uint64_t j = 0; j < cols_; ++j) {
        const uint8_t* src = column_codes(j);
        uint8_t* dst = sub->column_codes(j);   // freshly zeroed, so OR-ing in is enough
        for (uint64_t i = 0; i < n; ++i)
            dst[i >> 2] = static_cast<uint8_t>(dst[i >> 2] | (read_code(src, rows[i]) << (2 * (i & 3))));
    }
    sub->norm_ = norm_;
    return sub;
}

void PackedMatrix::normalize(const feature_normalize::Params& p)
{
    if (norm_) throw std::logic_error("PackedMatrix::normalize: matrix is already normalized");
    if (p.mean.size() != cols_ || p.scale.size() != cols_)
        throw std::invalid_argument("PackedMatrix::normalize: parameters for "
            + std::to_string(p.mean.size()) + "/" + std::to_string(p.scale.size())
            + " columns, matrix has " + std::to_string(cols_));
    norm_ = p;
}

uint64_t PackedMatrix::bytes() const
{
    uint64_t b = codes_.size();
    if (norm_) b += (norm_->mean.size() + norm_->scale.size()) * sizeof(double);
    return b;
}

template <typename T>
void PackedMatrix::multiply_impl(bool trans, const T* in, T* out) const
{
    if (rows_ == 0 || cols_ == 0) {
        // Empty product: every entry of `out` (if any) is a sum over nothing.
        std::fill_n(out, trans ? cols_ : rows_, T(0));
        return;
    }

    // One scratch tile per thread and precision, grown to the largest size
    // needed and reused, so concurrent calls never share it.
    thread_local std::vector<T> tile;
    const uint64_t width = std::min(cols_, kTileCols);
    if (tile.size() < rows_ * width) tile.resize(rows_ * width);

    const int M = static_cast<int>(rows_);
    const int op = trans ? MYESL_CBLAS_TRANS : MYESL_CBLAS_NO_TRANS;
    std::array<T, 4> l = widen<T>(values_);

    for (uint64_t first = 0; first < cols_; first += kTileCols) {
        const uint64_t count = std::min(kTileCols, cols_ - first);
        for (uint64_t k = 0; k < count; ++k) {
            if (norm_) l = widen<T>(lut(first + k));
            decode_column(column_codes(first + k), rows_, l, tile.data() + k * rows_);
        }
        if (trans)
            gemv(op, M, static_cast<int>(count), tile.data(), in, T(0), out + first);
        else
            gemv(op, M, static_cast<int>(count), tile.data(), in + first,
                 first == 0 ? T(0) : T(1), out);
    }
}

void PackedMatrix::multiply(bool trans, const float* in, float* out) const
{
    multiply_impl(trans, in, out);
}

void PackedMatrix::multiply(bool trans, const double* in, double* out) const
{
    multiply_impl(trans, in, out);
}

std::optional<std::array<float, 4>> packed_value_table(const std::vector<float>& distinct)
{
    std::vector<float> nonzero;
    for (float v : distinct) {
        if (std::isnan(v)) return std::nullopt;   // NaN never matches a table entry
        if (v != 0.0f) nonzero.push_back(v);      // 0 (or -0) always takes code 0
    }
    std::sort(nonzero.begin(), nonzero.end());
    nonzero.erase(std::unique(nonzero.begin(), nonzero.end()), nonzero.end());
    if (nonzero.size() > 3) return std::nullopt;

    std::array<float, 4> table{0.0f, 0.0f, 0.0f, 0.0f};
    std::copy(nonzero.begin(), nonzero.end(), table.begin() + 1);
    return table;
}

} // namespace fm
