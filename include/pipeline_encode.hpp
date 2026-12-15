#pragma once
#include <armadillo>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>
#include "regression.hpp"

namespace fs = std::filesystem;

namespace pipeline {

struct EncodeResult {
    // N × C, in the run's precision; shared read-only by every solver call.
    std::shared_ptr<const fm::FeatureMatrix> matrix;
    // Normalization still to be applied to `matrix`, fitted separately on each
    // cross-validation fold's training rows. "none" when features are final.
    std::string  fold_normalize = "none";
    arma::frowvec responses;                    // 1 × N, fp32
    arma::mat    alg_table;                     // 3 × n_groups
    std::vector<std::string> seq_names;         // sample names (post-balancing)
    std::vector<float>       hyp_values;        // raw labels (post-balancing)
    std::vector<std::string> all_stems_ordered; // gene order for GSS/PSS
    bool         is_overlapping  = false;
    uint32_t     N               = 0;
    uint64_t     total_cols      = 0;
    regression::Precision precision = regression::Precision::FP32;
    fs::path     combined_map_path;
    fs::path     alignment_table_path;
    fs::path     field_path;          // empty if not overlapping
    std::map<std::string, std::string> extra_params;  // e.g. sWeight path
    std::string  datatype;            // passed through for train/evaluate
    std::vector<size_t> group_var_site_counts;  // per-group polymorphic position count
    std::vector<size_t> group_feature_lengths;  // per-group feature column count
    // Set when the memory model cut the solver calls that run at once to fit
    // max_mem: train() runs no more grid workers than this. 0 = no limit.
    unsigned     solver_threads  = 0;
};

struct EncodeOptions {
    fs::path     output_dir;
    fs::path     hyp_path;
    int          min_minor        = -1;    // -1 → use value from preprocess_config
    double       auto_bit_ct      = -1.0;
    bool         drop_major       = false;
    bool         minor_column     = false;
    bool         tiered_minor_col = false;
    std::string  class_bal;       // "", "up", "down", "weighted"
    std::string  write_features_path;
    std::string  write_features_transposed_path;
    std::unordered_set<std::string> dropout_labels;
    regression::Precision precision = regression::Precision::FP32;
    uint64_t max_mem    = uint64_t(8) * 1024 * 1024 * 1024;  // abort if estimated matrix exceeds this (bytes); default 8 GB
    bool     disable_mc = false; // if true, warn instead of throwing on max_mem exceeded
    // With disable_mc, when no FASTA worker count fits max_mem: false (--param
    // disable_mc=1) runs every worker, true (adaptive's own encodes, sized to
    // fit) runs as few as keep the overshoot smallest.
    bool     shrink_workers_over_budget = false;
    // The solver calls train() runs at once, for the memory model: the fewer
    // of its --threads (0 = all cores) and its lambda pairs, or one with folds.
    // Encode runs fewer when that many would not fit max_mem; see
    // EncodeResult::solver_threads.
    unsigned solver_threads = 0;
    uint32_t lambda_count = 1;   // lambda pairs per penalty term (lambda_pair_count)
    // Column-wise feature transform for numeric and VCF input, fitted on the rows
    // left after class balancing. Modes: none|center|zscore|slep.
    // The "auto" sentinel is resolved by main.cpp after datatype is known:
    // numeric -> "slep", anything else -> "none". See SLEP mcLeastR.m opts.nFlag
    // for the "slep" mode reference.
    std::string feature_normalize = "auto";
    // Set when cross-validating: leave the matrix unnormalized, for train() to
    // normalize fold by fold. Fitting on the whole dataset here would let every
    // fold's model be shaped by the samples it is about to be tested on.
    bool        normalize_per_fold = false;
    // How the matrix is held: "dense" (4 or 8 bytes per cell), "packed" (2 bits
    // per cell; FASTA, and VCF with at most three nonzero genotype values), or
    // "auto": dense if the run fits in max_mem that way, else packed if the
    // data can be packed. See memory_model.hpp.
    std::string matrix_storage = "auto";
    // The train settings the memory model needs: the solver method (its
    // coefficient-length vectors) and cross-validation folds (one fold matrix,
    // no grid parallelism).
    std::string method;
    uint32_t    nfolds = 0;
};

EncodeResult encode(const EncodeOptions& opts);

// Returns a map of stem -> encoded feature column count.
// Runs the per-file encoder but discards column data; writes nothing to disk.
std::map<std::string, uint64_t> encode_sizes(const EncodeOptions& opts);

} // namespace pipeline
