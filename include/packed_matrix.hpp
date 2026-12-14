#pragma once

// ---------------------------------------------------------------------------
// packed_matrix — the feature matrix at two bits per cell.
//
// Encoded FASTA cells are 0 or 1, and VCF genotype cells 0, ½ or 1, so a cell
// needs only a 2-bit code into a table of at most four values. For 97 samples
// that is 25 bytes per column instead of 388 (fp32) or 776 (fp64), which lets a
// run that would not fit as a dense matrix keep every column instead of falling
// back to adaptive sparsification.
//
// Layout: column-major, ceil(rows/4) bytes per column, row r of a column in bits
// 2*(r%4)..2*(r%4)+1 of byte r/4 (first row in the low bits); padding bits are 0.
// Code c means values[c], and values[0] is always 0.0f, so a freshly allocated
// (all-zero) matrix holds zeros, as a dense one does. Missing data and a called
// absence are both 0 today, exactly as in the dense matrix.
//
// Normalization is not applied to the codes: the matrix keeps the parameters,
// and each column's lookup is feature_normalize::value(values[c], params, j),
// the same float arithmetic the dense matrix applies cell by cell. Every decoded
// cell therefore equals the dense cell bit for bit (converted to double for fp64
// products, as a dense fp64 matrix holds it).
//
// Products decode up to kTileCols columns at a time into a per-thread scratch
// tile and multiply it with BLAS gemv. Aᵀ·r writes each tile's own slice of the
// output; A·x accumulates tile by tile, which can change the last bits of the
// result relative to one gemv over a dense matrix.
//
// Building: allocate with the dimensions and value table, then set codes. Cells
// in different columns never share a byte, so threads filling disjoint columns
// need no locking. Once built, a matrix is shared read-only like any other
// FeatureMatrix.
// ---------------------------------------------------------------------------

#include "feature_matrix.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace fm {

class PackedMatrix final : public FeatureMatrix {
public:
    static constexpr uint64_t kTileCols = 256;

    /// rows × cols, every code 0. values[0] must be 0.0f (else std::invalid_argument;
    /// -0.0f is accepted and stored as +0.0f); unused entries are never decoded.
    PackedMatrix(uint64_t rows, uint64_t cols, const std::array<float, 4>& values);

    // ---- building -------------------------------------------------------
    /// Bytes per column: ceil(rows/4).
    uint64_t stride() const { return stride_; }
    /// The codes of column j, stride() bytes (for bulk writes by the encoder).
    uint8_t*       column_codes(uint64_t j)       { return codes_.data() + j * stride_; }
    const uint8_t* column_codes(uint64_t j) const { return codes_.data() + j * stride_; }
    /// Set one cell's code (0..3). Not atomic within a byte: only one thread may
    /// write a given column.
    void set(uint64_t i, uint64_t j, uint8_t code);
    uint8_t code(uint64_t i, uint64_t j) const;
    const std::array<float, 4>& values() const { return values_; }

    // ---- FeatureMatrix ----------------------------------------------------
    uint64_t rows() const override { return rows_; }
    uint64_t cols() const override { return cols_; }
    void multiply(bool trans, const float*  in, float*  out) const override;
    void multiply(bool trans, const double* in, double* out) const override;
    float value(uint64_t i, uint64_t j) const override;
    void column(uint64_t j, const std::vector<uint32_t>& rows,
                std::vector<float>& out) const override;
    /// Copies the listed rows' codes; normalization parameters carry over. A row
    /// index >= rows() throws std::out_of_range.
    std::unique_ptr<FeatureMatrix> subset_rows(const std::vector<uint32_t>& rows) const override;
    /// Records the parameters; throws std::logic_error if the matrix is already
    /// normalized, std::invalid_argument if they are not sized cols().
    void normalize(const feature_normalize::Params& p) override;
    uint64_t bytes() const override;
    std::string storage() const override { return "packed"; }

    /// Bytes a rows × cols packed matrix occupies (for memory planning).
    static uint64_t bytes_for(uint64_t rows, uint64_t cols)
    {
        return cols * ((rows + 3) / 4);
    }

private:
    template <typename T> void multiply_impl(bool trans, const T* in, T* out) const;
    /// Column j's four decoded values, normalized if parameters are set.
    std::array<float, 4> lut(uint64_t j) const;

    uint64_t rows_, cols_, stride_;
    std::array<float, 4> values_;
    std::vector<uint8_t> codes_;
    std::optional<feature_normalize::Params> norm_;
};

/// The value table that represents every value in `distinct`, or nothing if it
/// holds more than three nonzero values or a NaN. values[0] is 0.0f whether or
/// not `distinct` contains 0 (if it does not, code 0 simply goes unused); the
/// nonzero values follow in ascending order and unused entries are 0.0f.
/// Duplicates are allowed, and -0.0f counts as 0.
std::optional<std::array<float, 4>> packed_value_table(const std::vector<float>& distinct);

/// The code of `v` in `values`, or -1 if it is not one of them.
inline int packed_code(const std::array<float, 4>& values, float v)
{
    for (int c = 0; c < 4; ++c)
        if (values[c] == v && (c == 0 || values[c] != 0.0f)) return c;
    return -1;
}

} // namespace fm
