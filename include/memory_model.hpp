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
//              - each FASTA encode worker reads a whole alignment at a time
//                (encode_scratch);
//              - numeric/VCF input holds every column as its own float vector,
//                with its label, until the matrix is assembled;
//              - class balancing up/down builds the balanced matrix while the
//                original still exists;
//              - an fp64 dense run converts the float matrix to double, both
//                held at once.
//   train    the matrix the solver reads, the feature-label map, the overlap
//            field and (ol_sg_lasso) one label per field entry, and per
//            concurrent solver call its coefficient-length vectors (see
//            coef_vectors), sample-length vectors and, for packed storage,
//            the decode tile. Cross-validation adds one fold's training rows
//            as their own matrix.
//
// Checked against measured peak RSS (modelled / measured, MiB unless noted):
//   DrPhylo 2,000 genes, 97 x 2,473,175, fp32, 8 threads, sg_lasso:
//     dense 1.55 / 1.51 GiB, packed 0.71 / 0.68 GiB
//   Fungi 200 genes, 84 x 486,853, 4 threads unless noted:
//     sg_lasso dense 283 / 259; ol_sg_lasso overlapping 411 / 394 (1 thread
//     367 / 351), plain list 8 threads 377 / 362; olsg fp32 390 / 376, fp64
//     leastr 679 / 670, packed 244 / 230
//   VCF, 120 samples x 300,000 allele columns, 4 threads:
//     ~17-character labels dense 348 / 303, packed 226 / 193;
//     ~135-character labels dense 385 / 344, packed 263 / 260;
//     the same with 16 threads and 40% nonzero weights, packed 263 / 260
//   FASTA, 4 alignments of 84 x 1,000,000 positions, 22,910 columns:
//     1 thread 117 / 94, 4 threads 358 / 335
// Label and solver figures are rounded up, so the model errs toward
// overestimating; the fixed baseline makes it ~20 MB high on tiny runs.
// ---------------------------------------------------------------------------

#include "packed_matrix.hpp"
#include "regression.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace memory_model {

enum class Storage { Dense, Packed };

inline const char* name(Storage s) { return s == Storage::Packed ? "packed" : "dense"; }

/// Heap bytes of a std::string of `length` characters: none when it fits the
/// small-string buffer, else its allocation in glibc's 16-byte chunks.
inline uint64_t string_heap(double length)
{
    const uint64_t n = static_cast<uint64_t>(length + 0.999);
    return n <= 15 ? 0 : ((n + 1 + 8 + 15) / 16) * 16;
}

/// Bytes per column for its label in the label -> column map train builds:
/// the node, its bucket and the string's characters. Measured within 4 B of
/// this for labels of 10 to 140 characters. Numeric/VCF encode holds its
/// labels in a vector (32 B + characters), counted at the same rate.
inline uint64_t label_bytes(double label_length)
{
    return 80 + string_heap(label_length);
}
/// Executable, libraries, stacks and allocator slack.
constexpr uint64_t kBaselineBytes = uint64_t(30) << 20;
/// Sample-length vectors per solver call.
constexpr uint64_t kSampleVectors = 10;
/// Per-column bookkeeping of a std::vector<float> column (numeric/VCF input):
/// the vector itself, its allocation's malloc header, and VCF's allele filter
/// (carrier counts and the site table, about 24 B per column).
constexpr uint64_t kColumnVectorOverhead = 64;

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
        return 10 + 4 * r;                                 // + overlapping() scratch and its dual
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
    double   label_length = 40;    ///< mean feature-label length, in characters
    /// Overlap field entries per column, held once for the run as int32
    /// (0 for methods without a field).
    double   field_entries = 0;
    /// ol_sg_lasso writes its weights against one label per field entry,
    /// also held once for the run.
    bool     expanded_labels = false;
    /// Bytes encode workers hold beside the matrix: for FASTA one raw
    /// alignment (sequences x positions) per worker, see largest_sum().
    uint64_t encode_scratch = 0;
};

/// The sum of the `n` largest of `sizes`: what `n` workers hold at once when
/// each holds one item.
inline uint64_t largest_sum(std::vector<uint64_t> sizes, size_t n)
{
    n = std::min(n, sizes.size());
    std::partial_sort(sizes.begin(), sizes.begin() + n, sizes.end(), std::greater<>());
    return std::accumulate(sizes.begin(), sizes.begin() + n, uint64_t(0));
}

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
    uint64_t enc = built + r.encode_scratch;
    const uint64_t label = label_bytes(r.label_length);
    if (r.tabular)  // the columns as read, and their labels
        enc += cols * (uint64_t(r.samples) * 4 + kColumnVectorOverhead + label);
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
    const uint64_t per_entry = 4 + (r.expanded_labels ? 40 + string_heap(r.label_length) : 0);
    const uint64_t field = static_cast<uint64_t>(
        r.field_entries * static_cast<double>(cols) * static_cast<double>(per_entry));
    e.train = kBaselineBytes + e.matrix + fold + cols * label + field + threads * per_call;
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
