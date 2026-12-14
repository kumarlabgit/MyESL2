#pragma once

// ---------------------------------------------------------------------------
// memory_model — the peak memory a train run needs, for --max-mem.
//
// Encode uses it to choose how the feature matrix is stored (--matrix-storage
// auto: dense if it fits, else packed) and to refuse a run that will not fit
// at all; adaptive sparsification uses it to size its chunks. One model, so
// the two agree.
//
// A run peaks either while encode builds the matrix or while train solves:
//
//   encode   the matrix being built, plus anything built alongside it:
//              - numeric/VCF input holds every column as its own float vector,
//                with its label, until the matrix is assembled;
//              - class balancing up/down builds the balanced matrix while the
//                original still exists;
//              - an fp64 dense run converts the float matrix to double, both
//                held at once.
//   train    the matrix the solver reads, the feature-label map, and per
//            concurrent solver call its coefficient-length vectors (see
//            coef_vectors), sample-length vectors and, for packed storage,
//            the decode tile. Cross-validation adds one fold's training rows
//            as their own matrix.
//
// Checked against measured peak RSS (modelled / measured):
//   DrPhylo 2,000 genes, 97 samples x 2,473,175 columns, fp32, 8 threads,
//   sg_lasso:  dense 1.59 / 1.51 GiB, packed 0.75 / 0.68 GiB
//   VCF, 120 samples x 300,000 allele columns:
//              dense 362 / 308 MB,   packed 233 / 233 MB
// Label and solver figures are rounded up, so the model errs toward
// overestimating.
// ---------------------------------------------------------------------------

#include "packed_matrix.hpp"
#include "regression.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace memory_model {

enum class Storage { Dense, Packed };

inline const char* name(Storage s) { return s == Storage::Packed ? "packed" : "dense"; }

/// Bytes per column outside the matrix that every run holds while training:
/// the label -> column map (measured ~105 B) and the label list (~22 B).
constexpr uint64_t kLabelBytesPerCol = 160;
/// Executable, libraries, stacks and allocator slack.
constexpr uint64_t kBaselineBytes = uint64_t(30) << 20;
/// Sample-length vectors per solver call.
constexpr uint64_t kSampleVectors = 10;
/// Per-column bookkeeping of a std::vector<float> column (numeric/VCF input):
/// the vector itself and its allocation's malloc header.
constexpr uint64_t kColumnVectorOverhead = 40;

/// Coefficient-length vectors one solver call holds at once, per matrix
/// column. `expansion` is field entries per column for the overlap methods
/// (1 when no column is in more than one group).
inline double coef_vectors(const std::string& method, double expansion)
{
    const std::string m = regression::resolve_method_alias(
        method.empty() ? std::string("sg_lasso_logisticr") : method, nullptr);
    const double r = std::max(1.0, expansion);
    if (m == "sg_lasso_leastr")        return 5;           // + A'y
    if (m == "ol_sg_lasso_logisticr")  return 2 + 3 * r;   // x, g physical; params, xxp, s expanded
    if (m == "ol_sg_lasso_leastr")     return 3 + 3 * r;   // + A'y physical
    if (m == "olsg_lasso_logisticr" || m == "olsg_lasso_leastr")
        return 8 + 2 * r;                                  // + overlapping() scratch and its dual
    return 4;                                              // sg_lasso_logisticr, gl_logisticr: params, xxp, s, g
}

/// What the model needs to know about a run besides its column count.
struct Run {
    uint32_t samples      = 0;     ///< rows encode builds
    uint32_t solver_rows  = 0;     ///< rows after class balancing (== samples without)
    bool     balanced     = false; ///< class balancing up/down builds a second matrix
    bool     fp64         = false;
    bool     tabular      = false; ///< numeric/VCF: columns are read whole first
    unsigned solver_threads = 1;   ///< concurrent solver calls
    double   coef_vectors = 4;     ///< from coef_vectors()
    uint32_t nfolds       = 0;     ///< cross-validation folds (0 = none)
};

inline uint64_t matrix_bytes(Storage s, uint64_t rows, uint64_t cols, bool fp64)
{
    return s == Storage::Packed ? fm::PackedMatrix::bytes_for(rows, cols)
                                : rows * cols * (fp64 ? 8 : 4);
}

struct Estimate {
    uint64_t matrix = 0;  ///< the matrix the solver reads
    uint64_t encode = 0;  ///< peak while encode builds it
    uint64_t train  = 0;  ///< peak while train solves
    uint64_t peak() const { return std::max(encode, train); }
};

inline Estimate estimate(Storage s, uint64_t cols, const Run& r)
{
    const uint64_t elem = r.fp64 ? 8 : 4;
    Estimate e;
    e.matrix = matrix_bytes(s, r.solver_rows, cols, r.fp64);

    // Encode builds in float (dense) or codes (packed), then balances, then
    // (dense fp64) converts.
    const uint64_t built = matrix_bytes(s, r.samples, cols, false);
    uint64_t enc = built;
    if (r.tabular)  // the columns as read, and their labels
        enc += cols * (uint64_t(r.samples) * 4 + kColumnVectorOverhead + kLabelBytesPerCol);
    if (r.balanced) enc = std::max(enc, built + matrix_bytes(s, r.solver_rows, cols, false));
    if (s == Storage::Dense && r.fp64)
        enc = std::max(enc, matrix_bytes(s, r.solver_rows, cols, false) + e.matrix);
    e.encode = kBaselineBytes + enc;

    // Cross-validation solves one fold at a time on its own copy of the fold's
    // training rows.
    const unsigned threads = r.nfolds > 0 ? 1u : std::max(1u, r.solver_threads);
    uint64_t fold = 0;
    if (r.nfolds > 1)
        fold = matrix_bytes(s, uint64_t(r.solver_rows) * (r.nfolds - 1) / r.nfolds + 1, cols, r.fp64);
    const uint64_t per_call =
        static_cast<uint64_t>(r.coef_vectors * static_cast<double>(cols * elem))
        + kSampleVectors * r.solver_rows * elem
        + (s == Storage::Packed ? fm::PackedMatrix::kTileCols * r.solver_rows * elem : 0);
    e.train = kBaselineBytes + e.matrix + fold + cols * kLabelBytesPerCol + threads * per_call;
    return e;
}

/// The storage to use under a --max-mem budget (0 = unlimited): the requested
/// one, or for "auto" dense if it fits and else packed when the data can be
/// packed. `fits` reports whether the chosen storage fits.
struct Choice { Storage storage; Estimate est; bool fits; };

inline Choice choose(const std::string& requested, bool packable, uint64_t cols,
                     const Run& r, uint64_t max_mem)
{
    auto fits = [&](const Estimate& e) { return max_mem == 0 || e.peak() <= max_mem; };
    if (requested == "dense" || (requested != "packed" && !packable)) {
        Estimate e = estimate(Storage::Dense, cols, r);
        return {Storage::Dense, e, fits(e)};
    }
    if (requested == "packed") {
        Estimate e = estimate(Storage::Packed, cols, r);
        return {Storage::Packed, e, fits(e)};
    }
    Estimate d = estimate(Storage::Dense, cols, r);
    if (fits(d)) return {Storage::Dense, d, true};
    Estimate p = estimate(Storage::Packed, cols, r);
    return {Storage::Packed, p, fits(p)};
}

} // namespace memory_model
