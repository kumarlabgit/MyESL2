#include "pipeline_encode.hpp"
#include "pipeline_preprocess.hpp"
#include "pipeline_utils.hpp"
#include "process_log.hpp"
#include "encoder.hpp"
#include "feature_normalize.hpp"
#include "packed_matrix.hpp"
#include "memory_model.hpp"
#include "input_detection.hpp"
#include "numeric_parser.hpp"
#include "fasta_parser.hpp"
#include "pff_format.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <thread>
#include <mutex>
#include <queue>
#include <cmath>
#include <chrono>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <string_view>
#include <algorithm>
#include <random>
#include <atomic>
#include <limits>

namespace pipeline {

// The rows --class-bal up/down trains on, in order, as indices into the hypothesis
// file's samples: `down` leaves some out, `up` repeats some. Empty for every other
// mode, which trains on the samples as they are.
static std::vector<uint32_t> select_balanced_rows(const std::string&        class_bal,
                                                  const std::vector<float>& hyp_values)
{
    if (class_bal != "up" && class_bal != "down") return {};

    std::vector<uint32_t> pos_idx, neg_idx;
    for (uint32_t i = 0; i < hyp_values.size(); ++i) {
        if (hyp_values[i] > 0.0f) pos_idx.push_back(i);
        else if (hyp_values[i] < 0.0f) neg_idx.push_back(i);
    }
    if (pos_idx.empty() || neg_idx.empty())
        throw std::runtime_error("--class-bal " + class_bal
            + " needs samples of both classes, but the hypothesis has only one");

    auto& majority = (pos_idx.size() > neg_idx.size()) ? pos_idx : neg_idx;
    auto& minority = (pos_idx.size() > neg_idx.size()) ? neg_idx : pos_idx;
    std::mt19937 rng(0);

    if (class_bal == "down") {
        std::shuffle(majority.begin(), majority.end(), rng);
        majority.resize(minority.size());
    } else {
        std::uniform_int_distribution<size_t> dist(0, minority.size() - 1);
        std::vector<uint32_t> extra;
        while (minority.size() + extra.size() < majority.size())
            extra.push_back(minority[dist(rng)]);
        minority.insert(minority.end(), extra.begin(), extra.end());
    }

    std::vector<uint32_t> rows;
    rows.insert(rows.end(), pos_idx.begin(), pos_idx.end());
    rows.insert(rows.end(), neg_idx.begin(), neg_idx.end());
    if (class_bal == "down") std::sort(rows.begin(), rows.end());
    return rows;
}

EncodeResult encode(const EncodeOptions& opts)
{
    // ----------------------------------------------------------------
    // 1. Read preprocess_config
    // ----------------------------------------------------------------
    PreprocessOptions pre = pipeline::read_preprocess_config(opts.output_dir);

    // ----------------------------------------------------------------
    // 2. Effective min_minor
    // ----------------------------------------------------------------
    int min_minor = (opts.min_minor >= 0) ? opts.min_minor : pre.min_minor;

    // ----------------------------------------------------------------
    // 3. num_threads
    // ----------------------------------------------------------------
    unsigned int num_threads = pre.num_threads;
    if (num_threads == 0) num_threads = pipeline_utils::available_cores();

    process_log::Section plog(opts.output_dir / "process_log.txt", "encode");
    plog.param("hyp_path",      opts.hyp_path)
        .param("max_mem_bytes", opts.max_mem)
        .param("precision",     std::string(opts.precision == regression::Precision::FP64 ? "fp64" : "fp32"));
    if (!opts.class_bal.empty()) plog.param("class_bal",  opts.class_bal);
    if (opts.drop_major)         plog.param("drop_major", true);
    if (opts.auto_bit_ct > 0)    plog.param("auto_bit_ct", opts.auto_bit_ct);

    try {

    // An earlier run into this directory may have left a transform that evaluate
    // would apply to this run's models; this run writes its own if it normalizes.
    {
        std::error_code ec;
        fs::remove(opts.output_dir / "feature_normalization.txt", ec);
    }

    // ----------------------------------------------------------------
    // 4. Read hypothesis file
    // ----------------------------------------------------------------
    std::vector<std::string> hyp_seq_names;
    std::vector<float> hyp_values;
    {
        for (auto& e : pipeline_utils::read_hypothesis_file(opts.hyp_path)) {
            hyp_seq_names.push_back(e.name);
            hyp_values.push_back(static_cast<float>(e.value));
        }
    }
    std::cout << "Hypothesis sequences (non-zero): " << hyp_seq_names.size() << "\n";

    if (hyp_seq_names.size() < 2)
        throw std::runtime_error("Hypothesis file " + opts.hyp_path.string()
            + " contains only " + std::to_string(hyp_seq_names.size())
            + " non-zero sample(s); need at least 2");

    // --auto-bit-ct: override min_minor as percentage of minority class size
    if (opts.auto_bit_ct > 0.0) {
        int pos_count = 0, neg_count = 0;
        for (float v : hyp_values) {
            if (v > 0.0f) ++pos_count;
            else if (v < 0.0f) ++neg_count;
        }
        int min_class = std::min(pos_count, neg_count);
        min_minor = std::max(1, static_cast<int>(std::ceil(opts.auto_bit_ct / 100.0 * min_class)));
        std::cout << "auto-bit-ct: min-minor set to " << min_minor
                  << " (" << opts.auto_bit_ct << "% of " << min_class << ")\n";
    }

    // ----------------------------------------------------------------
    // 5. Read list file
    // ----------------------------------------------------------------
    fs::path list_path = pre.list_path;
    fs::path cache_dir = pre.cache_dir;

    std::vector<fs::path> all_fasta_paths;
    std::vector<std::vector<fs::path>> groups;
    std::unordered_map<std::string, size_t> stem_to_unique_idx;
    {
        std::string detected = input_detection::maybe_warn_single_file(list_path, pre.datatype);
        if (!detected.empty()) {
            fs::path p = list_path;
            stem_to_unique_idx[pipeline_utils::input_stem(p)] = 0;
            all_fasta_paths.push_back(p);
            groups.push_back({ p });
        } else {
            std::istringstream list_file(
                pipeline_utils::read_text_file_utf8(list_path));
            fs::path list_dir = list_path.parent_path();
            std::string line;
            while (std::getline(list_file, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                std::vector<fs::path> group;
                std::stringstream ss(line);
                std::string token;
                while (std::getline(ss, token, ',')) {
                    while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.erase(token.begin());
                    while (!token.empty() && (token.back() == ' ' || token.back() == '\t' || token.back() == '\r')) token.pop_back();
                    if (token.empty()) continue;
                    for (char& c : token) if (c == '\\') c = '/';
                    fs::path p = list_dir / token;
                    group.push_back(p);
                    std::string stem = pipeline_utils::input_stem(p);
                    if (stem_to_unique_idx.find(stem) == stem_to_unique_idx.end()) {
                        stem_to_unique_idx[stem] = all_fasta_paths.size();
                        all_fasta_paths.push_back(p);
                    }
                }
                if (!group.empty()) groups.push_back(std::move(group));
            }
        }
    }

    bool is_overlapping = false;
    {
        std::unordered_map<std::string, int> stem_group_count;
        for (auto& g : groups) {
            if (g.size() > 1) is_overlapping = true;
            for (auto& p : g) stem_group_count[pipeline_utils::input_stem(p)]++;
        }
        for (auto& [s, c] : stem_group_count) if (c > 1) { is_overlapping = true; break; }
    }
    // Only the overlap methods map a group's entries to columns through the
    // field; the others read the group table as column ranges, which an
    // overlapping list's table is not, and would index past the matrix.
    if (is_overlapping && !opts.method.empty() && opts.method != "none"
        && !regression::method_uses_field(opts.method))
        throw std::runtime_error(
            "--method " + opts.method + " cannot use this alignment list: it puts several "
            "files on one line or one file on several lines, which only the overlap methods "
            "support (ol_sg_lasso_logisticr, ol_sg_lasso_leastr, olsg_lasso_logisticr, "
            "olsg_lasso_leastr)");
    // Written below by this run when it is overlapping; one an earlier run into
    // this directory left would describe other inputs.
    if (!is_overlapping) {
        std::error_code ec;
        fs::remove(opts.output_dir / "field.txt", ec);
        fs::remove(opts.output_dir / "group_indices.txt", ec);
    }

    plog.param("genes", (int)all_fasta_paths.size());

    // ----------------------------------------------------------------
    // 6. Phase 2 encoding
    // ----------------------------------------------------------------
    uint32_t N = static_cast<uint32_t>(hyp_seq_names.size());

    // Chosen now so feature normalization can be fitted on these rows; the matrix
    // itself is cut down (or extended) to them in step 8.
    const std::vector<uint32_t> balanced_rows = select_balanced_rows(opts.class_bal, hyp_values);

    uint64_t total_cols = 0;
    int n_aligned = 0, failed_count = 0;
    // The encoded matrix, dense or packed, in float until step 10. The storage
    // is settled once the column count is known.
    std::unique_ptr<fm::FeatureMatrix> matrix;
    bool want_packed = false;
    arma::mat alg_table;
    std::vector<std::string> all_missing;
    std::vector<std::string> all_stems_ordered;
    std::vector<size_t> group_var_site_counts;
    std::vector<size_t> group_feature_lengths;
    // Set when normalization is left to train(): what --write-features applies.
    std::optional<feature_normalize::Params> deferred_norm;

    auto fmt_bytes = [](uint64_t b) -> std::string {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2);
        if      (b >= uint64_t(1) << 30) oss << b / double(uint64_t(1) << 30) << " GB";
        else if (b >= uint64_t(1) << 20) oss << b / double(uint64_t(1) << 20) << " MB";
        else if (b >= uint64_t(1) << 10) oss << b / double(uint64_t(1) << 10) << " KB";
        else                              oss << b << " B";
        return oss.str();
    };

    // Peak memory, from the shared model (memory_model.hpp).
    memory_model::Run mem_run;
    mem_run.samples     = N;
    mem_run.solver_rows = balanced_rows.empty() ? N : static_cast<uint32_t>(balanced_rows.size());
    mem_run.balanced    = !balanced_rows.empty();
    mem_run.fp64        = (opts.precision == regression::Precision::FP64);
    mem_run.tabular     = (pre.datatype == "numeric" || pre.datatype == "vcf");
    mem_run.solver_threads = opts.nfolds > 0 ? 1u
        : std::max(1u, std::min(pipeline_utils::resolve_threads(opts.solver_threads),
                                static_cast<unsigned int>(opts.lambda_count)));
    mem_run.nfolds      = opts.nfolds;
    {
        // The overlap methods hold each column once per group containing it;
        // estimated from the list as file references per file.
        size_t refs = 0;
        for (auto& g : groups) refs += g.size();
        const double expansion = all_fasta_paths.empty() ? 1.0
            : static_cast<double>(refs) / static_cast<double>(all_fasta_paths.size());
        mem_run.coef_vectors = memory_model::coef_vectors(opts.method, expansion);
        const std::string method = opts.method.empty() ? std::string("sg_lasso_logisticr") : opts.method;
        if (method != "none" && regression::method_uses_field(method)) {
            mem_run.field_entries = std::max(1.0, expansion);
            const std::string m = regression::resolve_method_alias(method);
            mem_run.expanded_labels = (m == "ol_sg_lasso_logisticr" || m == "ol_sg_lasso_leastr");
        }
        // Mean label length until the labels are known: the gene name, then a
        // position and allele ("_123_A", or "_chr1:12345_A" for VCF).
        double stem_chars = 0;
        for (auto& p : all_fasta_paths) stem_chars += pipeline_utils::input_stem(p).size();
        mem_run.label_length = (all_fasta_paths.empty() ? 30.0
                                : stem_chars / static_cast<double>(all_fasta_paths.size()))
                             + (pre.datatype == "vcf" ? 16.0 : 8.0);
    }
    // FASTA can always be packed and numeric never; VCF can if its genotype
    // values fit a table, assumed until they are read.
    bool packable = (pre.datatype != "numeric");
    // FASTA encode workers each hold a whole alignment; the model runs as many
    // as fit (memory_model::choose). Set in the FASTA branch.
    std::vector<uint64_t> worker_scratch;
    unsigned int encode_workers = num_threads;
    auto plan = [&](uint64_t cols, uint64_t budget) {
        return memory_model::choose(opts.matrix_storage, packable, cols, mem_run, budget,
                                    worker_scratch, encode_workers,
                                    !opts.disable_mc || opts.shrink_workers_over_budget);
    };
    auto describe = [&](const memory_model::Choice& c, uint64_t cols) {
        std::string d = fmt_bytes(c.est.peak()) + " (" + memory_model::name(c.storage) + " matrix "
             + fmt_bytes(c.est.matrix) + ", M=" + std::to_string(mem_run.solver_rows)
             + ", N=" + std::to_string(cols);
        if (c.solver_threads < mem_run.solver_threads)
            d += ", " + std::to_string(c.solver_threads) + " of "
               + std::to_string(mem_run.solver_threads) + " solver threads";
        return d + ")";
    };
    // The solver threads the final choice fits, when fewer than train asks for.
    unsigned solver_cap = 0;
    auto settle_threads = [&](const memory_model::Choice& c) {
        solver_cap = c.solver_threads < mem_run.solver_threads ? c.solver_threads : 0;
    };
    // Raised before the matrix is built when the run cannot fit max_mem in any
    // storage it may use; with disable_mc it is only reported.
    auto check_fit = [&](const memory_model::Choice& c, uint64_t cols) {
        if (c.fits) return;
        const std::string msg = "max_mem_exceeded: estimated peak memory " + describe(c, cols)
                              + " exceeds max_mem (" + fmt_bytes(opts.max_mem) + ")";
        if (!opts.disable_mc) throw std::runtime_error(msg);
        std::cout << "[max_mem] warning: " << msg << " (ignored)\n";
    };
    // The in-progress check while columns are counted: projected from the
    // files done so far, and only once the columns seen already use 80%.
    auto projected_overflow = [&](uint64_t running, uint64_t projected) -> std::string {
        if (opts.max_mem == 0) return "";
        if (plan(running, static_cast<uint64_t>(static_cast<double>(opts.max_mem) * 0.8)).fits) return "";
        auto c = plan(projected, opts.max_mem);
        if (c.fits) return "";
        return "max_mem_exceeded: estimated peak memory " + describe(c, projected)
             + " exceeds max_mem (" + fmt_bytes(opts.max_mem) + ")";
    };

    if (pre.datatype == "numeric" || pre.datatype == "vcf") {
        // ---- Float-matrix branch: tabular numeric (.pnf) and VCF (.vnf) ----
        // Both cache formats share the PNF on-disk layout, so assembly is
        // identical; VCF additionally runs the allele-column filter below.
        const bool is_vcf = (pre.datatype == "vcf");
        if (opts.matrix_storage == "packed" && !is_vcf)
            throw std::runtime_error(
                "--matrix-storage packed needs FASTA or VCF input; numeric input is always dense");
        const char* cache_ext = is_vcf ? ".vnf" : ".pnf";
        std::vector<fs::path> pnf_paths;
        for (auto& tab_path : all_fasta_paths) {
            fs::path pnf_path = cache_dir / (pipeline_utils::input_stem(tab_path) + cache_ext);
            if (!fs::exists(pnf_path)) {
                std::cerr << "Warning: no " << cache_ext << " for " << tab_path.filename()
                          << ", skipping\n";
                continue;
            }
            pnf_paths.push_back(pnf_path);
        }
        int total_files = static_cast<int>(pnf_paths.size());

        std::cout << "\n--- Phase 2: " << (is_vcf ? "VCF" : "Numeric")
                  << " matrix assembly ---\n";
        std::cout << "  Files to process: " << total_files << "\n";
        std::cout << "  Worker threads:   " << num_threads << "\n\n";

        struct NumericResult {
            std::string stem;
            std::vector<std::string> feature_labels;
            std::vector<std::vector<float>> columns; // columns[j][i]: feat j, hyp-seq i
            std::vector<std::string> missing_sequences;
            std::vector<uint32_t>    missing_rows;   // their rows, for normalization
            bool failed = false;
            std::string error_msg;
        };

        auto encode_start = std::chrono::steady_clock::now();
        std::vector<NumericResult> num_results(total_files);
        uint64_t running_cols = 0;
        uint64_t first_estimate = 0;
        int next_pct = 1;
        std::atomic<bool> mem_exceeded{false};
        std::string mem_err_msg;
        {
            std::mutex queue_mutex, print_mutex;
            std::queue<int> work_queue;
            for (int i = 0; i < total_files; ++i) work_queue.push(i);
            int done_count = 0;

            auto enc_worker = [&]() {
                auto check_milestone = [&]() {
                    while (next_pct <= 10 && running_cols > 0 &&
                           done_count * 10 >= next_pct * total_files) {
                        uint64_t est_cols = running_cols * static_cast<uint64_t>(total_files)
                                            / static_cast<uint64_t>(done_count);
                        auto est = plan(est_cols, opts.max_mem);
                        if (next_pct == 1) first_estimate = est.est.peak();
                        std::cout << "  [" << (next_pct * 10) << "%] Estimated peak memory: "
                                  << describe(est, est_cols) << "\n";
                        ++next_pct;
                    }
                };
                while (true) {
                    int idx;
                    {
                        std::lock_guard<std::mutex> lock(queue_mutex);
                        if (work_queue.empty() || mem_exceeded.load()) break;
                        idx = work_queue.front();
                        work_queue.pop();
                    }
                    NumericResult& nr = num_results[idx];
                    nr.stem = pnf_paths[idx].stem().string();
                    try {
                        auto meta = numeric::read_pnf_metadata(pnf_paths[idx]);
                        // Moved, not copied: reading the data needs only the
                        // counts and offsets, and long labels (VCF contigs,
                        // indel alleles) would otherwise be held twice.
                        nr.feature_labels = std::move(meta.feature_labels);

                        std::unordered_map<std::string, uint32_t> id_to_row;
                        for (uint32_t s = 0; s < meta.num_sequences; ++s)
                            id_to_row[meta.seq_ids[s]] = s;

                        std::vector<int> seq_mapping(N, -1);
                        for (uint32_t i = 0; i < N; ++i) {
                            auto it = id_to_row.find(hyp_seq_names[i]);
                            if (it != id_to_row.end())
                                seq_mapping[i] = static_cast<int>(it->second);
                            else {
                                nr.missing_sequences.push_back(hyp_seq_names[i]);
                                nr.missing_rows.push_back(i);
                            }
                        }

                        uint32_t F = meta.num_features;
                        nr.columns = numeric::read_pnf_columns(pnf_paths[idx], meta, seq_mapping);

                        {
                            std::lock_guard<std::mutex> lock(print_mutex);
                            ++done_count;
                            running_cols += F;
                            std::cout << "[" << done_count << "/" << total_files << "] "
                                      << pnf_paths[idx].filename().string()
                                      << " -> " << F << " features\n";
                            check_milestone();
                            // The early abort; with disable_mc only the final
                            // check, once the columns are counted, reports.
                            if (opts.max_mem > 0 && !opts.disable_mc && !mem_exceeded.load()) {
                                uint64_t est_cols = running_cols * static_cast<uint64_t>(total_files)
                                                    / static_cast<uint64_t>(done_count);
                                std::string msg = projected_overflow(running_cols, est_cols);
                                if (!msg.empty()) {
                                    mem_err_msg = std::move(msg);
                                    mem_exceeded = true;
                                }
                            }
                        }
                    } catch (const std::exception& e) {
                        nr.failed = true;
                        nr.error_msg = e.what();
                        std::lock_guard<std::mutex> lock(print_mutex);
                        ++done_count;
                        std::cerr << "[" << done_count << "/" << total_files << "] FAIL: "
                                  << pnf_paths[idx].filename().string()
                                  << " -> " << e.what() << "\n";
                        check_milestone();
                    }
                }
            };

            unsigned int tc = std::min(num_threads, static_cast<unsigned int>(total_files));
            if (tc == 0) tc = 1;
            std::vector<std::thread> threads;
            threads.reserve(tc);
            for (unsigned int i = 0; i < tc; ++i) threads.emplace_back(enc_worker);
            for (auto& t : threads) t.join();
        }
        if (mem_exceeded.load() && !opts.disable_mc) throw std::runtime_error(mem_err_msg);
        (void)std::chrono::steady_clock::now(); // encode_start used implicitly above

        // ---- VCF allele-column filtering ----
        // Deliberately runs here rather than in the converter: carrier counts must
        // be taken over the hypothesis-selected samples (matching how the FASTA
        // encoder filters after sample mapping), and --auto-bit-ct rewrites
        // min_minor from class sizes that preprocess never sees. Mirrors the
        // FASTA filter order in encoder.cpp:364-387.
        std::unordered_map<std::string, size_t> stem_var_sites;
        if (is_vcf) {
            uint64_t kept_cols = 0, dropped_cols = 0;
            for (auto& nr : num_results) {
                if (nr.failed) continue;

                const size_t ncols = nr.columns.size();
                std::vector<bool> keep(ncols, false);
                size_t var_sites = 0;
                {
                    // Group this file's columns by site, preserving first-seen order.
                    // Labels are "{chrom}:{pos}_{allele}" — split at the LAST '_' so
                    // chromosome names containing underscores stay intact. Sites are
                    // views into the labels, which stay put until this block ends.
                    std::vector<std::string_view> site_order;
                    std::unordered_map<std::string_view, std::vector<size_t>> site_cols;
                    std::vector<size_t> carriers(ncols, 0);
                    for (size_t j = 0; j < ncols; ++j) {
                        for (uint32_t i = 0; i < N; ++i)
                            if (nr.columns[j][i] != 0.0f) ++carriers[j];
                        const std::string_view lab = nr.feature_labels[j];
                        size_t us = lab.rfind('_');
                        std::string_view site = (us == std::string_view::npos) ? lab : lab.substr(0, us);
                        auto it = site_cols.find(site);
                        if (it == site_cols.end()) {
                            site_order.push_back(site);
                            site_cols.emplace(site, std::vector<size_t>{j});
                        } else {
                            it->second.push_back(j);
                        }
                    }

                    for (const auto& site : site_order) {
                        const auto& cols = site_cols[site];

                        // Alleles carried by at least one selected sample.
                        size_t observed = 0, total_carriers = 0, major = cols.front();
                        for (size_t j : cols) {
                            if (carriers[j] > 0) ++observed;
                            total_carriers += carriers[j];
                            // Ties resolve to the lexicographically smaller allele label,
                            // generalising the FASTA encoder's lowest-ASCII tie-break.
                            if (carriers[j] > carriers[major] ||
                                (carriers[j] == carriers[major] &&
                                 nr.feature_labels[j] < nr.feature_labels[major]))
                                major = j;
                        }
                        if (observed < 2) continue;                                  // monomorphic
                        if (total_carriers - carriers[major] <
                            static_cast<size_t>(min_minor)) continue;                // site-level

                        bool site_kept = false;
                        for (size_t j : cols) {
                            if (opts.drop_major && j == major) continue;
                            if (carriers[j] < static_cast<size_t>(min_minor)) continue;
                            keep[j] = true;
                            site_kept = true;
                        }
                        if (site_kept) ++var_sites;
                    }
                }

                std::vector<std::string>        kept_labels;
                std::vector<std::vector<float>> kept_columns;
                const size_t n_keep = static_cast<size_t>(std::count(keep.begin(), keep.end(), true));
                kept_labels.reserve(n_keep);
                kept_columns.reserve(n_keep);
                for (size_t j = 0; j < ncols; ++j) {
                    if (!keep[j]) { ++dropped_cols; continue; }
                    kept_labels.push_back(std::move(nr.feature_labels[j]));
                    kept_columns.push_back(std::move(nr.columns[j]));
                }
                kept_cols += kept_columns.size();
                nr.feature_labels = std::move(kept_labels);
                nr.columns        = std::move(kept_columns);
                stem_var_sites[nr.stem] = var_sites;

                if (nr.columns.empty()) {
                    nr.failed = true;
                    nr.error_msg = "no variant columns survived filtering";
                    std::cerr << "Warning: " << nr.stem
                              << " has no variant columns after filtering (min_minor="
                              << min_minor << "), skipping\n";
                }
            }
            std::cout << "  Allele columns: " << kept_cols << " kept, "
                      << dropped_cols << " filtered (min_minor=" << min_minor
                      << (opts.drop_major ? ", drop-major-allele" : "") << ")\n";
        }

        // AIM's dropout: features earlier iterations selected, left out by label
        // after the allele filter, as the FASTA encoder leaves them out.
        if (!opts.dropout_labels.empty()) {
            uint64_t dropped = 0;
            for (auto& nr : num_results) {
                if (nr.failed) continue;
                size_t out = 0;
                for (size_t j = 0; j < nr.columns.size(); ++j) {
                    if (opts.dropout_labels.count(nr.stem + "_" + nr.feature_labels[j])) {
                        ++dropped;
                        continue;
                    }
                    if (out != j) {
                        nr.columns[out]        = std::move(nr.columns[j]);
                        nr.feature_labels[out] = std::move(nr.feature_labels[j]);
                    }
                    ++out;
                }
                nr.columns.resize(out);
                nr.feature_labels.resize(out);
                if (nr.columns.empty()) {
                    nr.failed    = true;
                    nr.error_msg = "every column was dropped (AIM dropout)";
                }
            }
            std::cout << "  Dropout: " << dropped << " column(s) left out\n";
        }

        uint64_t label_chars = 0;  // of the "{stem}_{feature}" labels train maps
        for (auto& nr : num_results) {
            for (auto& m : nr.missing_sequences) all_missing.push_back(m);
            if (nr.failed) { ++failed_count; continue; }
            total_cols += nr.columns.size();
            for (auto& l : nr.feature_labels) label_chars += nr.stem.size() + 1 + l.size();
            ++n_aligned;
        }
        if (total_cols > 0)
            mem_run.label_length = static_cast<double>(label_chars) / static_cast<double>(total_cols);
        // Normalized, a sample missing from a file must stay apart from a raw 0
        // until the transform is fitted: it is left out of the fit and becomes the
        // column mean (0 after the transform), adding nothing to a prediction, as
        // in evaluate. Its cells hold NaN until then (feature_normalize::value).
        const bool mark_missing = opts.feature_normalize != "none"
            && std::any_of(num_results.begin(), num_results.end(), [](const NumericResult& nr) {
                   return !nr.failed && !nr.missing_rows.empty();
               });
        if (mark_missing && is_vcf && opts.matrix_storage == "packed")
            throw std::runtime_error(
                "--matrix-storage packed: some samples are missing from some VCF files, and "
                "with --feature-normalize they must stay apart from genotype 0, which packed "
                "storage cannot hold. Use --matrix-storage dense.");
        // Packing needs every genotype value in one table of at most four, 0
        // included: 0, 0.5 and 1 for diploid dosage, 0 and 1 for the other het
        // modes, thirds for triploid dosage.
        std::optional<std::array<float, 4>> vcf_table;
        if (is_vcf && opts.matrix_storage != "dense" && !mark_missing) {
            auto collect_values = [&]() {
                std::vector<float> distinct{0.0f};
                for (auto& nr : num_results) {
                    if (nr.failed) continue;
                    for (auto& col : nr.columns)
                        for (float v : col)
                            if (std::find(distinct.begin(), distinct.end(), v) == distinct.end()) {
                                distinct.push_back(v);
                                if (distinct.size() > 4) return distinct;
                            }
                }
                return distinct;
            };
            vcf_table = fm::packed_value_table(collect_values());
            if (!vcf_table && opts.matrix_storage == "packed")
                throw std::runtime_error(
                    "--matrix-storage packed: the VCF genotypes take more than three nonzero "
                    "values (diploid dosage takes two, 0.5 and 1), and two bits hold at most "
                    "three plus 0. Use --matrix-storage dense.");
        }
        packable = vcf_table.has_value();
        {
            auto choice = plan(total_cols, opts.max_mem);
            want_packed = (choice.storage == memory_model::Storage::Packed);
            settle_threads(choice);
            std::cout << "  Peak memory: " << describe(choice, total_cols);
            if (first_estimate > 0)
                std::cout << " [estimated " << fmt_bytes(first_estimate) << " at 10%]";
            std::cout << "\n";
            check_fit(choice, total_cols);
        }

        // Save column counts before freeing intermediate storage
        std::vector<size_t> num_col_counts(num_results.size(), 0);
        for (size_t ri = 0; ri < num_results.size(); ++ri)
            if (!num_results[ri].failed) num_col_counts[ri] = num_results[ri].columns.size();

        // Return pages freed while reading and filtering, so the matrix does not
        // land on top of memory glibc is still holding (as in the FASTA branch).
        pipeline_utils::release_freed_heap();
        pipeline_utils::log_rss("before matrix assembly");

        if (want_packed) {
            const std::array<float, 4>& table = *vcf_table;
            auto packed = std::make_unique<fm::PackedMatrix>(N, total_cols, table);
            uint64_t col_offset = 0;
            for (size_t ri = 0; ri < num_results.size(); ++ri) {
                auto& nr = num_results[ri];
                if (nr.failed) continue;
                size_t ncols = num_col_counts[ri];
                for (size_t j = 0; j < ncols; ++j)
                    for (uint32_t si = 0; si < N; ++si) {
                        const int code = fm::packed_code(table, nr.columns[j][si]);
                        if (code > 0) packed->set(si, col_offset + j, static_cast<uint8_t>(code));
                    }
                { decltype(nr.columns) tmp; tmp.swap(nr.columns); } // free after copy
                col_offset += ncols;
            }
            matrix = std::move(packed);
        } else {
            arma::fmat features(N, total_cols, arma::fill::zeros);
            uint64_t col_offset = 0;
            for (size_t ri = 0; ri < num_results.size(); ++ri) {
                auto& nr = num_results[ri];
                if (nr.failed) continue;
                size_t ncols = num_col_counts[ri];
                for (size_t j = 0; j < ncols; ++j)
                    for (uint32_t si = 0; si < N; ++si)
                        features(si, col_offset + j) = nr.columns[j][si];
                if (mark_missing)
                    for (uint32_t si : nr.missing_rows)
                        for (size_t j = 0; j < ncols; ++j)
                            features(si, col_offset + j) = std::numeric_limits<float>::quiet_NaN();
                { decltype(nr.columns) tmp; tmp.swap(nr.columns); } // free after copy
                col_offset += ncols;
            }
            matrix = std::make_unique<fm::DenseMatrix<float>>(std::move(features));
        }
        pipeline_utils::log_rss("after matrix assembly");

        // Optional column-wise feature normalization. Fitted on the rows class
        // balancing will keep, so it describes the matrix the solver sees, but
        // applied to every row: the ones balancing drops are still wanted by
        // --write-features.
        if (opts.feature_normalize != "none") {
            const std::string& mode = opts.feature_normalize;
            feature_normalize::validate_mode(mode);
            std::cout << "\nFeature normalization: mode=" << mode
                      << ", " << total_cols << " column(s)\n";

            auto norm = fm::fit_normalization(*matrix, mode, balanced_rows);
            if (!opts.normalize_per_fold) matrix->normalize(norm);

            {
                std::ofstream nf(opts.output_dir / "feature_normalization.txt");
                nf << "# mode=" << mode << "\n";
                nf << "Label\tMean\tScale\n";
                nf << std::setprecision(17);
                uint64_t pos = 0;
                for (auto& nr : num_results) {
                    if (nr.failed) continue;
                    for (auto& feat_name : nr.feature_labels) {
                        nf << nr.stem << '_' << feat_name << '\t'
                           << norm.mean[pos] << '\t' << norm.scale[pos] << '\n';
                        ++pos;
                    }
                }
            }
            std::cout << "  -> " << (opts.output_dir / "feature_normalization.txt").string() << "\n";
            if (opts.normalize_per_fold) deferred_norm = std::move(norm);
        }

        // Write alignment table (per-file, before group_table)
        std::cout << "\nWriting alignment table...\n";
        alg_table.zeros(3, n_aligned);
        {
            uint64_t offset = 0;
            int col = 0;
            for (size_t ri = 0; ri < num_results.size(); ++ri) {
                auto& nr = num_results[ri];
                if (nr.failed) continue;
                uint64_t ncols = num_col_counts[ri];
                alg_table(0, col) = static_cast<double>(offset + 1);
                alg_table(1, col) = static_cast<double>(offset + ncols);
                {
                    std::ostringstream ss;
                    ss << std::fixed << std::setprecision(6) << std::sqrt(static_cast<double>(ncols));
                    alg_table(2, col) = std::stod(ss.str());
                }
                offset += ncols;
                ++col;
            }
        }

        // Build group_table and write output files
        {
            std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> stem_to_cols;
            int col = 0;
            for (auto& nr : num_results) {
                if (nr.failed) continue;
                stem_to_cols[nr.stem] = {
                    static_cast<uint64_t>(alg_table(0, col)),
                    static_cast<uint64_t>(alg_table(1, col))
                };
                ++col;
            }
            arma::mat group_table(3, groups.size());
            std::vector<uint64_t> field_indices;
            std::vector<size_t> grp_feature_lengths(groups.size(), 0);
            {
                uint64_t field_pos = 1;
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    uint64_t grp_start = field_pos;
                    for (auto& p : groups[gi]) {
                        auto it = stem_to_cols.find(pipeline_utils::input_stem(p));
                        if (it == stem_to_cols.end()) continue;
                        for (uint64_t fi = it->second.first; fi <= it->second.second; ++fi) {
                            field_indices.push_back(fi);
                            ++field_pos;
                        }
                    }
                    uint64_t grp_end = field_pos - 1;
                    group_table(0, gi) = static_cast<double>(grp_start);
                    group_table(1, gi) = static_cast<double>(grp_end);
                    grp_feature_lengths[gi] = (grp_end >= grp_start) ? static_cast<size_t>(grp_end - grp_start + 1) : 0;
                    {
                        std::ostringstream ss;
                        ss << std::fixed << std::setprecision(6)
                           << std::sqrt(static_cast<double>(grp_end - grp_start + 1));
                        group_table(2, gi) = std::stod(ss.str());
                    }
                }
            }
            {
                std::ofstream table(opts.output_dir / "alignment_table.txt");
                for (int row = 0; row < 3; ++row) {
                    for (size_t c = 0; c < groups.size(); ++c) {
                        if (c > 0) table << '\t';
                        if (row < 2) table << static_cast<uint64_t>(group_table(row, c));
                        else         table << std::fixed << std::setprecision(6) << group_table(row, c);
                    }
                    table << '\n';
                }
            }
            if (is_overlapping) {
                {
                    std::ofstream ff(opts.output_dir / "field.txt");
                    for (size_t i = 0; i < field_indices.size(); ++i) {
                        if (i > 0) ff << ',';
                        ff << field_indices[i];
                    }
                    ff << '\n';
                }
                {
                    std::ofstream gi(opts.output_dir / "group_indices.txt");
                    for (int row = 0; row < 3; ++row) {
                        for (size_t c = 0; c < groups.size(); ++c) {
                            if (c > 0) gi << ',';
                            if (row < 2) gi << static_cast<uint64_t>(group_table(row, c));
                            else         gi << std::fixed << std::setprecision(6) << group_table(row, c);
                        }
                        gi << '\n';
                    }
                }
            }
            alg_table = group_table;
            if (is_vcf) {
                // VCF has genuine variant positions, so report the real count of
                // retained sites per group rather than the feature-count proxy.
                std::vector<size_t> grp_var_sites(groups.size(), 0);
                for (size_t gi = 0; gi < groups.size(); ++gi)
                    for (auto& p : groups[gi]) {
                        auto it = stem_var_sites.find(pipeline_utils::input_stem(p));
                        if (it != stem_var_sites.end()) grp_var_sites[gi] += it->second;
                    }
                group_var_site_counts = std::move(grp_var_sites);
            } else {
                // For numeric data, use feature_length as var_site_count equivalent.
                // Numeric input has no alignment positions, so there is no natural
                // polymorphism count; feature_count is the closest proxy.
                group_var_site_counts = grp_feature_lengths;
            }
            group_feature_lengths = std::move(grp_feature_lengths);
        }

        if (!all_missing.empty()) {
            std::ofstream missing_file(opts.output_dir / "missing_sequences.txt");
            for (auto& m : all_missing) missing_file << m << '\n';
            std::cout << "Missing sequences: " << all_missing.size()
                      << " -> " << (opts.output_dir / "missing_sequences.txt").string() << "\n";
        }

        // Write combined.map
        {
            std::ofstream combined_map(opts.output_dir / "combined.map");
            combined_map << "Position\tLabel\n";
            uint64_t pos = 0;
            for (auto& nr : num_results) {
                if (nr.failed) continue;
                all_stems_ordered.push_back(nr.stem);
                for (auto& feat_name : nr.feature_labels)
                    combined_map << pos++ << '\t' << nr.stem << '_' << feat_name << '\n';
            }
        }

        // Record the genotype encoding beside the model so evaluate can re-encode
        // new VCFs the same way without the user having to restate --het-mode.
        // Same discovery pattern as feature_normalization.txt.
        if (is_vcf) {
            std::ofstream vf(opts.output_dir / "vcf_encoding.txt");
            vf << "het_mode=" << pre.het_mode << "\n";
        }

        // Sanity check: at least 1 feature position
        if (total_cols < 1)
            throw std::runtime_error("Feature set covers only "
                + std::to_string(total_cols)
                + " feature position(s); need at least 1");

    } else {
        // ---- FASTA branch (two-pass encoding) ----
        std::vector<fs::path> pff_paths;
        for (auto& fasta_path : all_fasta_paths) {
            fs::path pff_path = cache_dir / (pipeline_utils::input_stem(fasta_path) + ".pff");
            if (!fs::exists(pff_path)) {
                std::cerr << "Warning: no .pff for " << fasta_path.filename() << ", skipping\n";
                continue;
            }
            pff_paths.push_back(pff_path);
        }
        int total_encode = static_cast<int>(pff_paths.size());
        {
            // Each worker reads a whole alignment at a time; long alignments
            // make that rival the matrix, so encode runs fewer workers when
            // their buffers would not fit max_mem.
            std::vector<uint64_t> pff_bytes;
            for (auto& p : pff_paths) {
                std::error_code ec;
                const auto sz = fs::file_size(p, ec);
                if (!ec) pff_bytes.push_back(sz);
            }
            worker_scratch = memory_model::worker_scratch(std::move(pff_bytes), num_threads);
            encode_workers = std::max(1u, std::min(num_threads, static_cast<unsigned int>(total_encode)));
            // Pass 1 holds the buffers before a column is counted: settle its
            // workers now, and refuse now if even one alignment does not fit.
            auto c = plan(0, opts.max_mem);
            encode_workers = c.workers;
            if (!c.fits) {
                const std::string msg = "max_mem_exceeded: reading the largest alignment ("
                    + fmt_bytes(worker_scratch.empty() ? 0 : worker_scratch[0])
                    + ") needs an estimated " + fmt_bytes(c.est.peak())
                    + " before any column is encoded, beyond max_mem (" + fmt_bytes(opts.max_mem) + ")";
                if (!opts.disable_mc) throw std::runtime_error(msg);
                std::cout << "[max_mem] warning: " << msg << " (ignored)\n";
            }
        }

        std::cout << "\n--- Phase 2: Encoding (two-pass) ---\n";
        std::cout << "  Alignments to encode: " << total_encode << "\n";
        std::cout << "  Min-minor threshold:  " << min_minor << "\n";
        std::cout << "  Worker threads:       " << encode_workers;
        if (encode_workers < std::min(num_threads, static_cast<unsigned int>(total_encode)))
            std::cout << " (of " << num_threads << ": each holds a whole alignment, and more would exceed max_mem)";
        std::cout << "\n\n";

        bool skip_x = (pre.datatype == "protein" || pre.datatype == "nucleotide");

        // ======== Pass 1: Count columns and collect metadata ========
        std::cout << "  Pass 1: counting columns...\n";
        std::vector<encoder::AlignmentMeta> metas(total_encode);
        uint64_t running_cols = 0;
        uint64_t first_estimate = 0;
        int next_pct = 1;
        std::atomic<bool> mem_exceeded{false};
        std::string mem_err_msg;
        {
            std::mutex queue_mutex, print_mutex;
            std::queue<int> work_queue;
            for (int i = 0; i < total_encode; ++i) work_queue.push(i);
            int done_count = 0;

            auto count_worker = [&]() {
                auto check_milestone = [&]() {
                    while (next_pct <= 10 && running_cols > 0 &&
                           done_count * 10 >= next_pct * total_encode) {
                        uint64_t est_cols = running_cols * static_cast<uint64_t>(total_encode)
                                            / static_cast<uint64_t>(done_count);
                        auto est = plan(est_cols, opts.max_mem);
                        if (next_pct == 1) first_estimate = est.est.peak();
                        std::cout << "  [" << (next_pct * 10) << "%] Estimated peak memory: "
                                  << describe(est, est_cols) << "\n";
                        ++next_pct;
                    }
                };
                while (true) {
                    int idx;
                    {
                        std::lock_guard<std::mutex> lock(queue_mutex);
                        if (work_queue.empty() || mem_exceeded.load()) break;
                        idx = work_queue.front();
                        work_queue.pop();
                    }
                    try {
                        metas[idx] = encoder::count_pff_columns(
                            pff_paths[idx], hyp_seq_names, min_minor,
                            opts.drop_major, opts.dropout_labels, skip_x,
                            opts.minor_column, opts.tiered_minor_col);
                        {
                            std::lock_guard<std::mutex> lock(print_mutex);
                            ++done_count;
                            size_t ncols = metas[idx].num_cols
                                         + (metas[idx].has_minor_col ? 1 : 0)
                                         + metas[idx].num_tiered_minor_cols;
                            running_cols += ncols;
                            std::cout << "[" << done_count << "/" << total_encode << "] "
                                      << pff_paths[idx].filename().string()
                                      << " -> " << metas[idx].num_cols << " columns\n";
                            check_milestone();
                            // The early abort; with disable_mc only the final
                            // check, once the columns are counted, reports.
                            if (opts.max_mem > 0 && !opts.disable_mc && !mem_exceeded.load()) {
                                uint64_t est_cols = running_cols * static_cast<uint64_t>(total_encode)
                                                    / static_cast<uint64_t>(done_count);
                                std::string msg = projected_overflow(running_cols, est_cols);
                                if (!msg.empty()) {
                                    mem_err_msg = std::move(msg);
                                    mem_exceeded = true;
                                }
                            }
                        }
                    } catch (const std::exception& e) {
                        metas[idx].failed    = true;
                        metas[idx].error_msg = e.what();
                        metas[idx].stem      = pff_paths[idx].stem().string();
                        std::lock_guard<std::mutex> lock(print_mutex);
                        ++done_count;
                        std::cerr << "[" << done_count << "/" << total_encode << "] FAIL: "
                                  << pff_paths[idx].filename().string()
                                  << " -> " << e.what() << "\n";
                        check_milestone();
                    }
                }
            };

            unsigned int tc = std::min(encode_workers, static_cast<unsigned int>(total_encode));
            if (tc == 0) tc = 1;
            std::vector<std::thread> threads;
            threads.reserve(tc);
            for (unsigned int i = 0; i < tc; ++i) threads.emplace_back(count_worker);
            for (auto& t : threads) t.join();
        }
        if (mem_exceeded.load() && !opts.disable_mc) throw std::runtime_error(mem_err_msg);
        pipeline_utils::log_rss("after pass 1");

        // Collect missing sequences
        for (int i = 0; i < total_encode; ++i)
            for (auto& m : metas[i].missing_sequences)
                all_missing.push_back(m);

        // Compute total columns and per-gene column counts
        std::vector<size_t> result_col_counts(total_encode, 0);
        uint64_t label_chars = 0;  // of the "{stem}_{pos}_{allele}" labels train maps
        for (int ri = 0; ri < total_encode; ++ri) {
            if (metas[ri].failed) { ++failed_count; continue; }
            size_t ncols = metas[ri].num_cols
                         + (metas[ri].has_minor_col ? 1 : 0)
                         + metas[ri].num_tiered_minor_cols;
            result_col_counts[ri] = ncols;
            total_cols += ncols;
            // the stem, two '_', the allele and the position's first digit
            label_chars += ncols * (metas[ri].stem.size() + 4);
            for (auto& pa : metas[ri].map)
                for (uint32_t p = pa.first; p >= 10; p /= 10) ++label_chars;
            ++n_aligned;
        }
        if (total_cols > 0)
            mem_run.label_length = static_cast<double>(label_chars) / static_cast<double>(total_cols);

        {
            auto choice = plan(total_cols, opts.max_mem);
            want_packed = (choice.storage == memory_model::Storage::Packed);
            settle_threads(choice);
            const unsigned int pass1_workers = encode_workers;
            encode_workers = choice.workers;  // pass 2 holds the matrix as well
            // Pass 1 held its workers' alignments without the matrix; when pass 2
            // runs fewer, pass 1 can be the higher peak.
            uint64_t pass1_peak = 0;
            if (!worker_scratch.empty()) {
                auto r1 = mem_run;
                r1.encode_scratch = worker_scratch[std::min<size_t>(pass1_workers, worker_scratch.size()) - 1];
                r1.solver_threads = choice.solver_threads;
                pass1_peak = memory_model::estimate(choice.storage, 0, r1).peak();
            }
            std::cout << "  Peak memory: ";
            if (pass1_peak > choice.est.peak())
                std::cout << fmt_bytes(pass1_peak) << " in pass 1, reading " << pass1_workers
                          << " alignments at once; pass 2 ";
            std::cout << describe(choice, total_cols);
            if (first_estimate > 0)
                std::cout << " [estimated " << fmt_bytes(first_estimate) << " at 10%]";
            std::cout << "\n";
            if (encode_workers < pass1_workers)
                std::cout << "  Pass 2 worker threads: " << encode_workers
                          << " (fewer, so the alignment buffers fit beside the matrix)\n";
            check_fit(choice, total_cols);
        }

        // Write combined.map and minor_alleles.txt BEFORE allocating features
        // (this lets us free map data before the big matrix allocation)
        {
            std::ofstream combined_map(opts.output_dir / "combined.map");
            combined_map << "Position\tLabel\n";
            uint64_t map_pos = 0;
            for (int ri = 0; ri < total_encode; ++ri) {
                auto& meta = metas[ri];
                if (meta.failed) continue;
                all_stems_ordered.push_back(meta.stem);
                for (auto& [pos, allele] : meta.map)
                    combined_map << map_pos++ << '\t' << meta.stem << '_' << pos << '_' << allele << '\n';
                if (meta.has_minor_col)
                    combined_map << map_pos++ << '\t' << meta.stem << "_minor\n";
                for (size_t tier = 0; tier < encoder::NUM_TIERED_MINOR_TIERS; ++tier) {
                    if (meta.tiered_minor_active[tier])
                        combined_map << map_pos++ << '\t' << meta.stem
                                     << encoder::TIERED_MINOR_SUFFIXES[tier] << '\n';
                }
            }
        }

        if (opts.minor_column) {
            std::ofstream ma_file(opts.output_dir / "minor_alleles.txt");
            for (auto& meta : metas) {
                if (meta.failed) continue;
                for (size_t j = 0; j < meta.map.size(); ++j) {
                    if (meta.col_is_minor[j]) {
                        auto& [pos, allele] = meta.map[j];
                        ma_file << meta.stem << '_' << pos << '_' << allele << '\n';
                    }
                }
            }
        }

        if (opts.tiered_minor_col) {
            std::ofstream tma(opts.output_dir / "tiered_minor_alleles.txt");
            tma << std::fixed << std::setprecision(6);
            for (auto& meta : metas) {
                if (meta.failed) continue;
                for (size_t j = 0; j < meta.map.size(); ++j) {
                    if (!meta.col_is_minor[j]) continue;
                    auto& [pos, allele] = meta.map[j];
                    tma << meta.stem << '\t' << pos << '\t' << allele << '\t'
                        << meta.col_allele_freq[j] << '\n';
                }
            }
        }

        // Sanity check: features must span at least 1 distinct alignment position
        {
            std::unordered_set<std::string> distinct_positions;
            for (int ri = 0; ri < total_encode; ++ri) {
                if (metas[ri].failed) continue;
                for (auto& [pos, allele] : metas[ri].map)
                    distinct_positions.insert(metas[ri].stem + "_" + std::to_string(pos));
            }
            if (distinct_positions.size() < 1)
                throw std::runtime_error("Feature set covers only "
                    + std::to_string(distinct_positions.size())
                    + " distinct alignment position(s); need at least 1");
        }

        // Compute per-gene column offsets in the features matrix
        std::vector<uint64_t> col_offsets(total_encode, 0);
        {
            uint64_t offset = 0;
            for (int ri = 0; ri < total_encode; ++ri) {
                col_offsets[ri] = offset;
                if (!metas[ri].failed)
                    offset += result_col_counts[ri];
            }
        }

        // Build stem-to-var_site_count map before freeing metadata
        std::unordered_map<std::string, size_t> stem_to_vsc;
        for (auto& meta : metas)
            if (!meta.failed) stem_to_vsc[meta.stem] = meta.var_site_count;

        // Free map/col_is_minor data (no longer needed) before big allocation
        for (auto& meta : metas) {
            { decltype(meta.map) tmp; tmp.swap(meta.map); }
            { decltype(meta.col_is_minor) tmp; tmp.swap(meta.col_is_minor); }
            { decltype(meta.col_allele_freq) tmp; tmp.swap(meta.col_allele_freq); }
            { decltype(meta.missing_sequences) tmp; tmp.swap(meta.missing_sequences); }
        }
        // Return freed metadata pages to OS before the large matrix allocation.
        // Without this, glibc retains the freed pages and the matrix lands on
        // top of them, inflating RSS by the size of the metadata (~7 GB at 40k genes).
        pipeline_utils::release_freed_heap();
        pipeline_utils::log_rss("after free metadata + malloc_trim");

        // ======== Pass 2: Encode directly into features matrix ========
        std::cout << "  Pass 2: encoding into matrix...\n";
        // FASTA cells are 0 or 1, so packed storage needs only codes 0 and 1.
        arma::fmat dense;
        std::unique_ptr<fm::PackedMatrix> packed;
        if (want_packed)
            packed = std::make_unique<fm::PackedMatrix>(
                N, total_cols, std::array<float, 4>{0.0f, 1.0f, 0.0f, 0.0f});
        else
            dense.zeros(N, total_cols);
        const encoder::CellSink sink{want_packed ? nullptr : &dense, packed.get()};
        pipeline_utils::log_rss("after matrix allocation");
        {
            std::mutex queue_mutex, print_mutex;
            std::queue<int> work_queue;
            for (int i = 0; i < total_encode; ++i) {
                if (!metas[i].failed) work_queue.push(i);
            }
            int done_count = 0;
            int total_pass2 = static_cast<int>(work_queue.size());

            auto encode_worker = [&]() {
                while (true) {
                    int idx;
                    {
                        std::lock_guard<std::mutex> lock(queue_mutex);
                        if (work_queue.empty()) break;
                        idx = work_queue.front();
                        work_queue.pop();
                    }
                    try {
                        encoder::encode_pff_into(
                            sink, col_offsets[idx],
                            pff_paths[idx], hyp_seq_names, min_minor,
                            opts.drop_major, opts.dropout_labels, skip_x,
                            metas[idx].has_minor_col, metas[idx].tiered_minor_active);
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lock(print_mutex);
                        std::cerr << "  Pass 2 FAIL: " << pff_paths[idx].filename().string()
                                  << " -> " << e.what() << "\n";
                    }
                    {
                        std::lock_guard<std::mutex> lock(print_mutex);
                        ++done_count;
                        if (done_count % 1000 == 0 || done_count == total_pass2)
                            std::cout << "  [pass 2] " << done_count << "/" << total_pass2 << " encoded\n";
                    }
                }
            };

            unsigned int tc = std::min(encode_workers, static_cast<unsigned int>(total_pass2));
            if (tc == 0) tc = 1;
            std::vector<std::thread> threads;
            threads.reserve(tc);
            for (unsigned int i = 0; i < tc; ++i) threads.emplace_back(encode_worker);
            for (auto& t : threads) t.join();
        }
        if (packed) matrix = std::move(packed);
        else        matrix = std::make_unique<fm::DenseMatrix<float>>(std::move(dense));

        // Build alignment table and group table
        std::cout << "\nWriting alignment table...\n";
        alg_table.zeros(3, n_aligned);
        {
            uint64_t offset = 0;
            int col = 0;
            for (int ri = 0; ri < total_encode; ++ri) {
                if (metas[ri].failed) continue;
                uint64_t ncols = result_col_counts[ri];
                alg_table(0, col) = static_cast<double>(offset + 1);
                alg_table(1, col) = static_cast<double>(offset + ncols);
                {
                    std::ostringstream ss;
                    ss << std::fixed << std::setprecision(6) << std::sqrt(static_cast<double>(ncols));
                    alg_table(2, col) = std::stod(ss.str());
                }
                offset += ncols;
                ++col;
            }
        }

        // Build group_table and write output files
        {
            std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> stem_to_cols;
            int col = 0;
            for (auto& meta : metas) {
                if (meta.failed) continue;
                stem_to_cols[meta.stem] = {
                    static_cast<uint64_t>(alg_table(0, col)),
                    static_cast<uint64_t>(alg_table(1, col))
                };
                ++col;
            }
            arma::mat group_table(3, groups.size());
            std::vector<uint64_t> field_indices;
            std::vector<size_t> grp_var_site_counts(groups.size(), 0);
            std::vector<size_t> grp_feature_lengths(groups.size(), 0);
            {
                uint64_t field_pos = 1;
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    uint64_t grp_start = field_pos;
                    for (auto& p : groups[gi]) {
                        std::string stem = pipeline_utils::input_stem(p);
                        auto it = stem_to_cols.find(stem);
                        if (it == stem_to_cols.end()) continue;
                        for (uint64_t fi = it->second.first; fi <= it->second.second; ++fi) {
                            field_indices.push_back(fi);
                            ++field_pos;
                        }
                        auto vsc_it = stem_to_vsc.find(stem);
                        if (vsc_it != stem_to_vsc.end())
                            grp_var_site_counts[gi] += vsc_it->second;
                    }
                    uint64_t grp_end = field_pos - 1;
                    group_table(0, gi) = static_cast<double>(grp_start);
                    group_table(1, gi) = static_cast<double>(grp_end);
                    grp_feature_lengths[gi] = (grp_end >= grp_start) ? static_cast<size_t>(grp_end - grp_start + 1) : 0;
                    {
                        std::ostringstream ss;
                        ss << std::fixed << std::setprecision(6)
                           << std::sqrt(static_cast<double>(grp_end - grp_start + 1));
                        group_table(2, gi) = std::stod(ss.str());
                    }
                }
            }
            {
                std::ofstream table(opts.output_dir / "alignment_table.txt");
                for (int row = 0; row < 3; ++row) {
                    for (size_t c = 0; c < groups.size(); ++c) {
                        if (c > 0) table << '\t';
                        if (row < 2) table << static_cast<uint64_t>(group_table(row, c));
                        else         table << std::fixed << std::setprecision(6) << group_table(row, c);
                    }
                    table << '\n';
                }
            }
            if (is_overlapping) {
                {
                    std::ofstream ff(opts.output_dir / "field.txt");
                    for (size_t i = 0; i < field_indices.size(); ++i) {
                        if (i > 0) ff << ',';
                        ff << field_indices[i];
                    }
                    ff << '\n';
                }
                {
                    std::ofstream gi_file(opts.output_dir / "group_indices.txt");
                    for (int row = 0; row < 3; ++row) {
                        for (size_t c = 0; c < groups.size(); ++c) {
                            if (c > 0) gi_file << ',';
                            if (row < 2) gi_file << static_cast<uint64_t>(group_table(row, c));
                            else         gi_file << std::fixed << std::setprecision(6) << group_table(row, c);
                        }
                        gi_file << '\n';
                    }
                }
            }
            alg_table = group_table;
            group_var_site_counts = std::move(grp_var_site_counts);
            group_feature_lengths = std::move(grp_feature_lengths);
        }

        if (!all_missing.empty()) {
            std::ofstream missing_file(opts.output_dir / "missing_sequences.txt");
            for (auto& m : all_missing) missing_file << m << '\n';
            std::cout << "Missing sequences: " << all_missing.size()
                      << " -> " << (opts.output_dir / "missing_sequences.txt").string() << "\n";
        }
    }

    // ----------------------------------------------------------------
    // 7. Write feature matrix to file if requested
    // ----------------------------------------------------------------
    auto cell = [&](uint64_t r, uint64_t c) {
        return deferred_norm ? feature_normalize::value(matrix->value(r, c), *deferred_norm, c)
                             : matrix->value(r, c);
    };
    auto write_fmat = [&](const std::string& path, bool transposed) {
        std::ofstream out(path);
        if (!out) {
            std::cerr << "Warning: cannot open '" << path << "' for writing\n";
            return;
        }
        if (!transposed) {
            std::cout << "Writing feature matrix (" << matrix->rows()
                      << " x " << matrix->cols() << ") -> " << path << '\n';
            for (uint64_t r = 0; r < matrix->rows(); ++r) {
                for (uint64_t c = 0; c < matrix->cols(); ++c) {
                    if (c > 0) out << ',';
                    out << cell(r, c);
                }
                out << '\n';
            }
        } else {
            std::cout << "Writing transposed feature matrix (" << matrix->cols()
                      << " x " << matrix->rows() << ") -> " << path << '\n';
            for (uint64_t c = 0; c < matrix->cols(); ++c) {
                for (uint64_t r = 0; r < matrix->rows(); ++r) {
                    if (r > 0) out << ',';
                    out << cell(r, c);
                }
                out << '\n';
            }
        }
    };
    if (!opts.write_features_path.empty())
        write_fmat(opts.write_features_path, false);
    if (!opts.write_features_transposed_path.empty())
        write_fmat(opts.write_features_transposed_path, true);

    // ----------------------------------------------------------------
    // 8. Class balancing
    // ----------------------------------------------------------------
    std::map<std::string, std::string> extra_params;

    if (!balanced_rows.empty()) {
        const uint32_t n_kept = static_cast<uint32_t>(balanced_rows.size());
        std::vector<float>       new_hyp_values(n_kept);
        std::vector<std::string> new_seq_names(n_kept);
        for (uint32_t i = 0; i < n_kept; ++i) {
            new_hyp_values[i]   = hyp_values[balanced_rows[i]];
            new_seq_names[i]    = hyp_seq_names[balanced_rows[i]];
        }
        matrix        = matrix->subset_rows(balanced_rows);
        // The unbalanced matrix is freed. Once the heap has large free regions
        // (a combo or clade after the first), glibc builds a matrix there
        // rather than mapping it, and its pages stay resident until trimmed.
        pipeline_utils::release_freed_heap();
        hyp_values    = std::move(new_hyp_values);
        hyp_seq_names = std::move(new_seq_names);
        N = n_kept;
        if (opts.class_bal == "down")
            std::cout << "Class balance (down): " << N << " samples retained\n";
        else
            std::cout << "Class balance (up): " << N << " samples (upsampled minority)\n";
    } else if (opts.class_bal == "weighted") {
        size_t n_pos = 0, n_neg = 0;
        for (float v : hyp_values) {
            if (v > 0.0f) ++n_pos;
            else if (v < 0.0f) ++n_neg;
        }
        double pos_w = 1.0;
        double neg_w = (n_neg > 0 && n_pos > 0)
                       ? static_cast<double>(n_pos) / n_neg
                       : 1.0;
        fs::path sw_path = opts.output_dir / "sweights.txt";
        {
            std::ofstream sf(sw_path);
            sf << std::fixed << std::setprecision(6);
            sf << pos_w << "\n" << neg_w << "\n";
        }
        extra_params["sWeight"] = sw_path.string();
        std::cout << "Class balance (weighted): sWeight written -> " << sw_path.string()
                  << " (pos=" << pos_w << " neg=" << neg_w << ")\n";
    }

    // ----------------------------------------------------------------
    // 9. Rebuild responses
    // ----------------------------------------------------------------
    arma::frowvec responses(hyp_values.data(), N);

    // ----------------------------------------------------------------
    // 10. Populate and return result
    // ----------------------------------------------------------------
    EncodeResult result;
    // An fp64 run converts a dense matrix to double here, once, rather than in
    // every solver call.
    result.matrix             = fm::in_precision(std::move(matrix),
                                                 opts.precision == regression::Precision::FP64);
    pipeline_utils::release_freed_heap();   // the float matrix an fp64 copy replaced
    std::cout << "Feature matrix storage: " << result.matrix->storage() << ", "
              << fmt_bytes(result.matrix->bytes()) << "\n";
    if (deferred_norm) result.fold_normalize = opts.feature_normalize;
    result.responses          = std::move(responses);
    result.alg_table          = std::move(alg_table);
    result.seq_names          = std::move(hyp_seq_names);
    result.hyp_values         = std::move(hyp_values);
    result.all_stems_ordered  = std::move(all_stems_ordered);
    result.is_overlapping     = is_overlapping;
    result.N                  = N;
    result.total_cols         = total_cols;
    result.solver_threads     = solver_cap;
    result.precision          = opts.precision;
    result.combined_map_path  = opts.output_dir / "combined.map";
    result.alignment_table_path = opts.output_dir / "alignment_table.txt";
    result.field_path         = is_overlapping ? (opts.output_dir / "field.txt") : fs::path{};
    result.extra_params       = std::move(extra_params);
    result.datatype           = pre.datatype;
    result.group_var_site_counts = std::move(group_var_site_counts);
    result.group_feature_lengths = std::move(group_feature_lengths);

    double matrix_mb = static_cast<double>(result.matrix->bytes()) / (1 << 20);
    std::ostringstream plog_m;
    plog_m << std::fixed << std::setprecision(2);
    plog_m << "samples = "   << N          << "\n"
           << "features = "  << total_cols  << "\n"
           << "matrix_mb = " << matrix_mb   << "\n"
           << "matrix_storage = " << result.matrix->storage() << "\n";
    plog.finish(plog_m.str());
    return result;

    } catch (const std::exception& e) {
        plog.fail(e.what());
        throw;
    }
}

std::map<std::string, uint64_t> encode_sizes(const EncodeOptions& opts)
{
    // ----------------------------------------------------------------
    // 1. Read preprocess_config
    // ----------------------------------------------------------------
    PreprocessOptions pre = pipeline::read_preprocess_config(opts.output_dir);

    // ----------------------------------------------------------------
    // 2. Effective min_minor
    // ----------------------------------------------------------------
    int min_minor = (opts.min_minor >= 0) ? opts.min_minor : pre.min_minor;

    // ----------------------------------------------------------------
    // 3. num_threads
    // ----------------------------------------------------------------
    unsigned int num_threads = pre.num_threads;
    if (num_threads == 0) num_threads = pipeline_utils::available_cores();

    // ----------------------------------------------------------------
    // 4. Read hypothesis file
    // ----------------------------------------------------------------
    std::vector<std::string> hyp_seq_names;
    std::vector<float> hyp_values;
    {
        for (auto& e : pipeline_utils::read_hypothesis_file(opts.hyp_path)) {
            hyp_seq_names.push_back(e.name);
            hyp_values.push_back(static_cast<float>(e.value));
        }
    }

    if (hyp_seq_names.size() < 2)
        throw std::runtime_error("Hypothesis file " + opts.hyp_path.string()
            + " contains only " + std::to_string(hyp_seq_names.size())
            + " non-zero sample(s); need at least 2");

    // --auto-bit-ct: override min_minor as percentage of minority class size
    if (opts.auto_bit_ct > 0.0) {
        int pos_count = 0, neg_count = 0;
        for (float v : hyp_values) {
            if (v > 0.0f) ++pos_count;
            else if (v < 0.0f) ++neg_count;
        }
        int min_class = std::min(pos_count, neg_count);
        min_minor = std::max(1, static_cast<int>(std::ceil(opts.auto_bit_ct / 100.0 * min_class)));
    }

    // ----------------------------------------------------------------
    // 5. Read list file
    // ----------------------------------------------------------------
    fs::path list_path = pre.list_path;
    fs::path cache_dir = pre.cache_dir;

    std::vector<fs::path> all_fasta_paths;
    {
        std::string detected = input_detection::maybe_warn_single_file(list_path, pre.datatype);
        if (!detected.empty()) {
            all_fasta_paths.push_back(list_path);
        } else {
            std::unordered_map<std::string, size_t> stem_to_unique_idx;
            std::istringstream list_file(
                pipeline_utils::read_text_file_utf8(list_path));
            fs::path list_dir = list_path.parent_path();
            std::string line;
            while (std::getline(list_file, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                std::stringstream ss(line);
                std::string token;
                while (std::getline(ss, token, ',')) {
                    while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.erase(token.begin());
                    while (!token.empty() && (token.back() == ' ' || token.back() == '\t' || token.back() == '\r')) token.pop_back();
                    if (token.empty()) continue;
                    for (char& c : token) if (c == '\\') c = '/';
                    fs::path p = list_dir / token;
                    std::string stem = p.stem().string();
                    if (stem_to_unique_idx.find(stem) == stem_to_unique_idx.end()) {
                        stem_to_unique_idx[stem] = all_fasta_paths.size();
                        all_fasta_paths.push_back(p);
                    }
                }
            }
        }
    }

    // ----------------------------------------------------------------
    // 6. Encode per file; record column count, discard data
    // ----------------------------------------------------------------
    std::map<std::string, uint64_t> sizes;
    std::mutex queue_mutex, sizes_mutex;

    if (pre.datatype == "numeric" || pre.datatype == "vcf") {
        // ---- Float-matrix branch: metadata only, no read_pnf_data ----
        // Upper bound for VCF: the allele-column filter in encode() can only
        // reduce this count, never raise it.
        const char* cache_ext = (pre.datatype == "vcf") ? ".vnf" : ".pnf";
        std::vector<fs::path> pnf_paths;
        for (auto& tab_path : all_fasta_paths) {
            fs::path pnf_path = cache_dir / (tab_path.stem().string() + cache_ext);
            if (!fs::exists(pnf_path)) {
                std::cerr << "Warning: no " << cache_ext << " for " << tab_path.filename()
                          << ", skipping\n";
                continue;
            }
            pnf_paths.push_back(pnf_path);
        }
        int total_files = static_cast<int>(pnf_paths.size());
        std::queue<int> work_queue;
        for (int i = 0; i < total_files; ++i) work_queue.push(i);
        int done_count = 0;

        auto worker = [&]() {
            while (true) {
                int idx;
                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    if (work_queue.empty()) break;
                    idx = work_queue.front();
                    work_queue.pop();
                }
                std::string stem = pnf_paths[idx].stem().string();
                try {
                    auto meta = numeric::read_pnf_metadata(pnf_paths[idx]);
                    uint64_t count = 0;
                    for (auto& feat : meta.feature_labels) {
                        if (!opts.dropout_labels.count(stem + "_" + feat))
                            ++count;
                    }
                    std::lock_guard<std::mutex> lock(sizes_mutex);
                    sizes[stem] = count;
                    ++done_count;
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(sizes_mutex);
                    ++done_count;
                    std::cerr << "[" << done_count << "/" << total_files << "] FAIL: "
                              << pnf_paths[idx].filename().string() << " -> " << e.what() << "\n";
                }
            }
        };

        unsigned int tc = std::min(num_threads, static_cast<unsigned int>(total_files));
        if (tc == 0) tc = 1;
        std::vector<std::thread> threads;
        threads.reserve(tc);
        for (unsigned int i = 0; i < tc; ++i) threads.emplace_back(worker);
        for (auto& t : threads) t.join();

    } else {
        // ---- FASTA branch: count columns as encode pass 1 does ----
        std::vector<fs::path> pff_paths;
        for (auto& fasta_path : all_fasta_paths) {
            fs::path pff_path = cache_dir / (fasta_path.stem().string() + ".pff");
            if (!fs::exists(pff_path)) {
                std::cerr << "Warning: no .pff for " << fasta_path.filename() << ", skipping\n";
                continue;
            }
            pff_paths.push_back(pff_path);
        }
        int total_encode = static_cast<int>(pff_paths.size());
        bool skip_x = (pre.datatype == "protein" || pre.datatype == "nucleotide");
        {
            // Each worker reads a whole alignment; run as many as fit max_mem.
            std::vector<uint64_t> pff_bytes;
            for (auto& p : pff_paths) {
                std::error_code ec;
                const auto sz = fs::file_size(p, ec);
                if (!ec) pff_bytes.push_back(sz);
            }
            num_threads = memory_model::workers_within(
                memory_model::worker_scratch(std::move(pff_bytes), num_threads),
                memory_model::kBaselineBytes, opts.max_mem, num_threads);
        }

        std::queue<int> work_queue;
        for (int i = 0; i < total_encode; ++i) work_queue.push(i);
        int done_count = 0;

        auto worker = [&]() {
            while (true) {
                int idx;
                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    if (work_queue.empty()) break;
                    idx = work_queue.front();
                    work_queue.pop();
                }
                std::string stem = pff_paths[idx].stem().string();
                try {
                    // Count as encode's pass 1 does: the alignment and its column
                    // map, never the columns themselves.
                    auto meta = encoder::count_pff_columns(
                        pff_paths[idx], hyp_seq_names, min_minor,
                        opts.drop_major, opts.dropout_labels, skip_x,
                        opts.minor_column, opts.tiered_minor_col);
                    const uint64_t ncols = meta.num_cols + (meta.has_minor_col ? 1 : 0)
                                         + meta.num_tiered_minor_cols;
                    std::lock_guard<std::mutex> lock(sizes_mutex);
                    sizes[stem] = ncols;
                    ++done_count;
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(sizes_mutex);
                    ++done_count;
                    std::cerr << "[" << done_count << "/" << total_encode << "] FAIL: "
                              << pff_paths[idx].filename().string() << " -> " << e.what() << "\n";
                }
            }
        };

        unsigned int tc = std::min(num_threads, static_cast<unsigned int>(total_encode));
        if (tc == 0) tc = 1;
        std::vector<std::thread> threads;
        threads.reserve(tc);
        for (unsigned int i = 0; i < tc; ++i) threads.emplace_back(worker);
        for (auto& t : threads) t.join();
    }

    return sizes;
}

} // namespace pipeline
