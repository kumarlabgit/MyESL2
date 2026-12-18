#include "pipeline_adaptive.hpp"
#include "process_log.hpp"
#include "pipeline_preprocess.hpp"
#include "pipeline_encode.hpp"
#include "pipeline_train.hpp"
#include "pipeline_utils.hpp"
#include "memory_model.hpp"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <unordered_map>
#include <cmath>
#include <iostream>

namespace pipeline {

namespace {

// Count the positive and negative hypothesis samples in hyp_path
struct HypCounts { uint32_t pos = 0, neg = 0; uint32_t total() const { return pos + neg; } };
static HypCounts count_hyp_samples(const fs::path& hyp_path)
{
    std::ifstream f(hyp_path);
    if (!f) throw std::runtime_error("adaptive_train: cannot open hypothesis file: " + hyp_path.string());
    HypCounts count;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto delim = line.find('\t');
        if (delim == std::string::npos) delim = line.find(' ');
        if (delim == std::string::npos) continue;
        double val = std::stod(line.substr(delim + 1));
        if (val > 0.0) ++count.pos;
        else if (val < 0.0) ++count.neg;
    }
    return count;
}

using StemEntry = std::pair<std::string, fs::path>;   // (stem, original path)

// The list file: its genes (input files) once each, in first-appearance order,
// and its lines, each a group of genes. Only genes present in `sizes` are kept.
// Adaptive ranks and chooses genes; the lists it writes keep the lines, cut
// down to the chosen genes, so an overlapping list keeps its groups.
struct ListLayout {
    std::vector<StemEntry>                genes;
    std::vector<std::vector<std::string>> lines;      // stems of each line
    std::unordered_map<std::string, fs::path> path_of;
    uint64_t references = 0;                          // gene entries over all lines
};

static ListLayout read_list_layout(const fs::path& list_path,
                                   const std::map<std::string, uint64_t>& sizes)
{
    std::ifstream f(list_path);
    if (!f) throw std::runtime_error("adaptive_train: cannot open list file: " + list_path.string());

    fs::path list_dir = list_path.parent_path();
    ListLayout layout;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        std::vector<std::string> stems;
        std::stringstream ss(line);
        std::string token;
        while (std::getline(ss, token, ',')) {
            while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.erase(token.begin());
            while (!token.empty() && (token.back() == ' ' || token.back() == '\t' || token.back() == '\r')) token.pop_back();
            if (token.empty()) continue;

            for (char& c : token) if (c == '\\') c = '/';
            fs::path p = list_dir / token;
            // input_stem, as encode names genes: "x.vcf.gz" is gene "x".
            std::string stem = pipeline_utils::input_stem(p);
            if (!sizes.count(stem)) continue;
            if (layout.path_of.emplace(stem, p).second) layout.genes.emplace_back(stem, p);
            stems.push_back(std::move(stem));
        }
        layout.references += stems.size();
        if (!stems.empty()) layout.lines.push_back(std::move(stems));
    }
    return layout;
}

// Write a list file holding `genes`: the list's lines cut down to them, empty
// ones dropped, in the order of each line's first gene in `genes`. A list with
// one file per line gives `genes` one per line, in their order.
static void write_list_file(const fs::path& out_path, const ListLayout& layout,
                            const std::vector<StemEntry>& genes)
{
    std::unordered_map<std::string, size_t> rank;
    for (size_t k = 0; k < genes.size(); ++k) rank.emplace(genes[k].first, k);
    std::vector<std::pair<size_t, std::vector<std::string>>> kept;   // (first rank, stems)
    for (const auto& line : layout.lines) {
        std::vector<std::string> cut;
        size_t first = SIZE_MAX;
        for (const auto& stem : line)
            if (auto r = rank.find(stem); r != rank.end()) {
                cut.push_back(stem);
                first = std::min(first, r->second);
            }
        if (!cut.empty()) kept.emplace_back(first, std::move(cut));
    }
    std::stable_sort(kept.begin(), kept.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });

    std::ofstream f(out_path);
    if (!f) throw std::runtime_error("adaptive_train: cannot write list file: " + out_path.string());
    for (const auto& [first, stems] : kept) {
        for (size_t k = 0; k < stems.size(); ++k)
            f << (k ? "," : "") << layout.path_of.at(stems[k]).string();
        f << "\n";
    }
}

// Parse tab-separated "stem\tscore" lines (no header), accumulate into map
static void accumulate_gss(const fs::path& gss_path,
                            std::unordered_map<std::string, double>& summed)
{
    std::ifstream f(gss_path);
    if (!f) return;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string stem = line.substr(0, tab);
        double score = 0.0;
        try { score = std::stod(line.substr(tab + 1)); } catch (...) { continue; }
        summed[stem] += score;
    }
}

static std::string fmt_mb(uint64_t bytes)
{
    std::ostringstream oss;
    oss.precision(2);
    oss << std::fixed << bytes / double(1u << 20) << " MB";
    return oss.str();
}

} // anonymous namespace

void adaptive_train(const EncodeOptions& enc_opts, const TrainOptions& train_opts)
{
    process_log::Section plog(enc_opts.output_dir / "process_log.txt", "adaptive_train");
    plog.param("max_mem_bytes",    enc_opts.max_mem)
        .param("adaptive_l1_spec", train_opts.adaptive_l1_spec)
        .param("adaptive_l2_spec", train_opts.adaptive_l2_spec);

    try {

    // ----------------------------------------------------------------
    // 3a. Probe sizes and count N
    // ----------------------------------------------------------------
    auto sizes = pipeline::encode_sizes(enc_opts);

    const HypCounts hyp_counts = count_hyp_samples(enc_opts.hyp_path);
    uint32_t N = hyp_counts.total();
    if (N == 0) throw std::runtime_error("adaptive_train: no non-zero hypothesis samples found");

    // ----------------------------------------------------------------
    // 3b. Read ordered stems from preprocess_config list file
    // ----------------------------------------------------------------
    auto pre_cfg = pipeline::read_preprocess_config(enc_opts.output_dir);
    const ListLayout layout = read_list_layout(pre_cfg.list_path, sizes);
    auto ordered = layout.genes;

    if (ordered.empty())
        throw std::runtime_error("adaptive_sparsification: no genes with cached PFF found");

    // The method the combos rank genes with: the run's own, or with --method
    // none sg_lasso_logisticr. That one cannot use an overlapping list (a line
    // of several genes, or a gene on several lines), so there its overlap
    // counterpart ol_sg_lasso_logisticr ranks them.
    const bool overlapping = layout.references > ordered.size()
        || std::any_of(layout.lines.begin(), layout.lines.end(),
                       [](const auto& line) { return line.size() > 1; });
    const std::string combo_method = !train_opts.method.empty() ? train_opts.method
        : overlapping ? "ol_sg_lasso_logisticr" : "sg_lasso_logisticr";
    plog.param("method", combo_method);

    // ----------------------------------------------------------------
    // 3c. Chunk the list so each combo (two chunks) fits in max_mem
    //     including solver working-vector overhead.
    // ----------------------------------------------------------------
    // Costs from the shared model (memory_model.hpp), in the storage the
    // chunks' encodes may fall back to: packed for FASTA unless dense was
    // asked for, since encode picks it whenever dense does not fit; VCF only
    // when packed was asked for, as whether its genotypes pack is not known
    // until they are read.
    memory_model::Run mem_run;
    mem_run.samples     = N;
    mem_run.solver_rows = N;
    // Class balancing up/down solves on as many rows of each class as the
    // larger/smaller one has, beside the unbalanced matrix encode built.
    if ((enc_opts.class_bal == "up" || enc_opts.class_bal == "down")
        && hyp_counts.pos > 0 && hyp_counts.neg > 0) {
        mem_run.balanced    = true;
        mem_run.solver_rows = 2 * (enc_opts.class_bal == "up"
            ? std::max(hyp_counts.pos, hyp_counts.neg)
            : std::min(hyp_counts.pos, hyp_counts.neg));
    }
    mem_run.fp64        = (enc_opts.precision == regression::Precision::FP64);
    mem_run.tabular     = (pre_cfg.datatype == "numeric" || pre_cfg.datatype == "vcf");
    const unsigned threads = pipeline_utils::resolve_threads(train_opts.threads);
    // An overlap method holds each column once per group (line) containing it;
    // estimated from the list as gene entries per gene, as encode estimates it.
    // The lists adaptive writes are the list's lines cut down, so a gene is in
    // at most as many groups as there.
    const double expansion = std::max(1.0, static_cast<double>(layout.references)
                                           / static_cast<double>(std::max<size_t>(1, ordered.size())));
    mem_run.coef_vectors = memory_model::coef_vectors(combo_method, expansion);
    mem_run.nfolds      = enc_opts.nfolds;
    {
        if (regression::method_uses_field(combo_method)) {
            mem_run.field_entries = expansion;
            const std::string m = regression::resolve_method_alias(combo_method);
            mem_run.expanded_labels = (m == "ol_sg_lasso_logisticr" || m == "ol_sg_lasso_leastr");
        }
        // Labels are the gene name, then a position and allele ("_123_A", or
        // "_chr1:12345_A" for VCF).
        double stem_chars = 0;
        for (auto& entry : ordered) stem_chars += entry.first.size();
        mem_run.label_length = stem_chars / static_cast<double>(ordered.size())
                             + (pre_cfg.datatype == "vcf" ? 16.0 : 8.0);
    }
    // Each FASTA encode worker reads a whole alignment at a time. Encode runs
    // as many workers as fit, down to one, so a combo or the final list needs
    // room for one alignment buffer, the largest it contains; never for one
    // per thread, which would make the genes chosen depend on --threads.
    std::unordered_map<std::string, uint64_t> alignment_bytes;  // stem -> .pff size
    uint64_t largest_alignment = 0;
    if (!mem_run.tabular) {
        for (auto& entry : ordered) {
            std::error_code ec;
            const auto sz = fs::file_size(pre_cfg.cache_dir / (entry.first + ".pff"), ec);
            if (ec) continue;
            alignment_bytes[entry.first] = sz;
            largest_alignment = std::max<uint64_t>(largest_alignment, sz);
        }
    }
    const memory_model::Storage storage =
        (enc_opts.matrix_storage == "packed"
         || (enc_opts.matrix_storage == "auto" && !mem_run.tabular))
        ? memory_model::Storage::Packed : memory_model::Storage::Dense;
    // The combos train the exploration grid without folds, on as many solver
    // threads as it has points, up to --threads. The final list trains the
    // run's own lambdas and folds, and is sized for one solver thread: encode
    // then runs as many as fit, so threads are cut before genes are dropped.
    uint32_t combo_points = 1;
    try {
        combo_points = static_cast<uint32_t>(
            lambda_sweep(train_opts.adaptive_l1_spec, train_opts.use_logspace).size()
          * lambda_sweep(train_opts.adaptive_l2_spec, train_opts.use_logspace).size());
    } catch (const std::exception&) {}   // the combo's train() reports the bad spec
    const unsigned combo_threads = std::max(1u, std::min(threads, combo_points));
    auto combo_run = [&](unsigned t) {
        memory_model::Run r = mem_run;
        r.nfolds = 0;
        r.solver_threads = t;
        return r;
    };
    memory_model::Run final_run = mem_run;
    final_run.solver_threads = 1;
    // The model is the larger of two linear costs (encode, train); bounding it
    // by the larger fixed part plus the larger slope keeps chunks conservative.
    struct Linear { uint64_t fixed, per_col; };
    auto linear = [&](const memory_model::Run& r) {
        constexpr uint64_t kSlopeCols = uint64_t(1) << 30;
        const uint64_t f = memory_model::estimate(storage, 0, r).peak();
        return Linear{f, (memory_model::estimate(storage, kSlopeCols, r).peak() - f
                          + kSlopeCols - 1) / kSlopeCols};
    };
    // Chunks are sized for that many solver threads, or for fewer when their
    // fixed costs alone leave no room. Chunks hold whole genes, so a combo can
    // still exceed its estimate; its encode then runs fewer threads.
    unsigned size_threads = combo_threads;
    while (size_threads > 1
           && enc_opts.max_mem <= linear(combo_run(size_threads)).fixed + largest_alignment)
        --size_threads;
    const Linear combo_cost = linear(combo_run(size_threads));
    const Linear final_cost = linear(final_run);
    const uint64_t fixed   = combo_cost.fixed;
    const uint64_t per_col = combo_cost.per_col;
    std::cout << "[adaptive] sizing chunks for " << memory_model::name(storage)
              << " storage: " << per_col << " bytes per column with "
              << size_threads << " solver thread(s)";
    if (largest_alignment > 0)
        std::cout << ", plus one alignment buffer of up to " << fmt_mb(largest_alignment);
    if (final_cost.per_col != per_col)
        std::cout << "; the final list " << final_cost.per_col << " bytes per column with one solver thread";
    std::cout << "\n";
    // Each combo merges two chunks and reads one alignment at a time at
    // least; peak = 2×chunk_cost + largest alignment + fixed ≤ max_mem.
    if (enc_opts.max_mem <= std::max(fixed, final_cost.fixed) + largest_alignment) {
        std::string need = "the run's fixed costs (" + fmt_mb(std::max(fixed, final_cost.fixed)) + ")";
        if (largest_alignment > 0)
            need += " and a buffer for its largest alignment (" + fmt_mb(largest_alignment) + ")";
        need += " already need all of it";
        throw std::runtime_error(
            "adaptive_sparsification: max_mem (" + fmt_mb(enc_opts.max_mem)
            + ") leaves no room for any gene: " + need + "; try increasing max_mem");
    }
    // A gene that cannot fit on its own, on one solver thread, in a combo or
    // in the final list can never be chosen, and every combo holding it would
    // exceed max_mem: leave it out.
    {
        auto alone = [&](const std::string& stem) {
            memory_model::Run c = combo_run(1), f = final_run;
            auto ab = alignment_bytes.find(stem);
            c.encode_scratch = f.encode_scratch = (ab == alignment_bytes.end() ? 0 : ab->second);
            const uint64_t cols = sizes.at(stem);
            return std::max(memory_model::estimate(storage, cols, c).peak(),
                            memory_model::estimate(storage, cols, f).peak());
        };
        std::vector<std::string> too_large;
        uint64_t smallest = UINT64_MAX;
        std::vector<std::pair<std::string, fs::path>> kept;
        for (auto& entry : ordered) {
            const uint64_t need = alone(entry.first);
            if (need <= enc_opts.max_mem) { kept.push_back(entry); continue; }
            too_large.push_back(entry.first);
            smallest = std::min(smallest, need);
        }
        if (kept.empty())
            throw std::runtime_error(
                "adaptive_sparsification: no gene fits max_mem (" + fmt_mb(enc_opts.max_mem)
                + ") on its own in " + memory_model::name(storage) + " storage; the smallest needs "
                + fmt_mb(smallest) + "; try increasing max_mem"
                + (storage == memory_model::Storage::Dense && enc_opts.matrix_storage == "dense"
                   && !mem_run.tabular ? " or --matrix-storage packed" : ""));
        if (!too_large.empty()) {
            std::cout << "[adaptive] " << too_large.size() << " gene(s) cannot fit max_mem on their own in "
                      << memory_model::name(storage) << " storage and are left out:";
            for (size_t k = 0; k < too_large.size() && k < 10; ++k) std::cout << " " << too_large[k];
            if (too_large.size() > 10) std::cout << " ...";
            std::cout << "\n";
            ordered = std::move(kept);
        }
    }
    uint64_t target = (enc_opts.max_mem > fixed + largest_alignment)
        ? (enc_opts.max_mem - fixed - largest_alignment) / 2
        : 0;

    std::vector<std::vector<StemEntry>> chunks;

    // Compute total cost to determine equal-sized chunks.
    uint64_t total_cost = 0;
    for (auto& entry : ordered)
        total_cost += sizes.at(entry.first) * per_col;

    // Number of chunks: at least ceil(total_cost / target), minimum 1.
    uint64_t num_chunks = (target > 0 && total_cost > target)
        ? (total_cost + target - 1) / target
        : 1;
    // Equal-sized target: total_cost / num_chunks (≤ original target).
    uint64_t equal_target = total_cost / num_chunks;

    std::vector<StemEntry> cur_chunk;
    uint64_t cur_bytes = 0;
    for (auto& entry : ordered) {
        uint64_t cost = sizes.at(entry.first) * per_col;
        if (!cur_chunk.empty() && cur_bytes + cost > equal_target) {
            chunks.push_back(std::move(cur_chunk));
            cur_chunk.clear();
            cur_bytes = 0;
        }
        cur_chunk.push_back(entry);
        cur_bytes += cost;
    }
    if (!cur_chunk.empty()) chunks.push_back(std::move(cur_chunk));

    if (chunks.size() < 2)
        throw std::runtime_error(
            "adaptive_sparsification: dataset cannot be split into 2+ chunks within max_mem/2; "
            "try increasing max_mem");

    size_t n_chunks = chunks.size();
    size_t n_combos = n_chunks * (n_chunks - 1) / 2;
    std::cout << "[adaptive] " << n_chunks << " chunks, " << n_combos << " combo passes\n";

    // ----------------------------------------------------------------
    // 3d. All C(n,2) combo training passes
    // ----------------------------------------------------------------
    fs::path adap_dir = enc_opts.output_dir / "adaptive";
    fs::create_directories(adap_dir);
    std::unordered_map<std::string, double> summed_gss;

    for (size_t i = 0; i < chunks.size(); ++i) {
        for (size_t j = i + 1; j < chunks.size(); ++j) {
            fs::path combo_dir = adap_dir / ("combo_" + std::to_string(i) + "_" + std::to_string(j));
            fs::create_directories(combo_dir);

            // Merge chunks i and j
            std::vector<StemEntry> combo_stems = chunks[i];
            combo_stems.insert(combo_stems.end(), chunks[j].begin(), chunks[j].end());

            // Write list file
            fs::path combo_list = combo_dir / "aln.txt";
            write_list_file(combo_list, layout, combo_stems);

            // Write preprocess_config pointing to combo list
            auto combo_pre = pre_cfg;
            combo_pre.list_path = combo_list;
            pipeline::write_preprocess_config(combo_dir, combo_pre);

            // Encode against max_mem so --matrix-storage auto picks dense
            // when it fits, but never abort: the combo was sized to fit, and
            // the encode's extrapolation can overshoot at the boundary.
            EncodeOptions enc_combo = enc_opts;
            enc_combo.output_dir = combo_dir;
            enc_combo.method = combo_method;
            enc_combo.disable_mc = true;
            enc_combo.shrink_workers_over_budget = true;
            enc_combo.normalize_per_fold = false;   // the exploration grid has no folds
            enc_combo.nfolds = 0;
            // Chunks hold whole genes, so a combo can exceed its share; encode
            // then runs as many solver threads as fit, and train that many.
            enc_combo.solver_threads = combo_threads;
            enc_combo.lambda_count   = combo_points;
            {   // freed before the heap is released below
                auto enc_result = pipeline::encode(enc_combo);

                // Train with 3x3 exploration grid
                TrainOptions train_combo;
                train_combo.output_dir           = combo_dir;
                train_combo.method               = combo_method;
                train_combo.precision            = train_opts.precision;
                train_combo.params               = train_opts.params;
                train_combo.lambda_grid_specs[0] = train_opts.adaptive_l1_spec;
                train_combo.lambda_grid_specs[1] = train_opts.adaptive_l2_spec;
                train_combo.lambda_grid_set      = true;
                train_combo.use_logspace         = train_opts.use_logspace;
                train_combo.threads              = combo_threads;
                train_combo.prune_skipped_lambda = train_opts.prune_skipped_lambda;
                pipeline::train(enc_result, train_combo);
            }

            // Accumulate gss_median.txt
            fs::path gss_path = combo_dir / "gss_median.txt";
            if (fs::exists(gss_path)) {
                accumulate_gss(gss_path, summed_gss);
            } else {
                std::cerr << "[adaptive] warning: no gss_median.txt for combo_"
                          << i << "_" << j << "\n";
            }

            // Release freed heap pages back to the OS so the next combo
            // (or final sublist) can use the physical memory. The combo's
            // matrix is freed by now: glibc serves a large allocation from free
            // heap space before mapping it, so a matrix freed after this trim
            // would stay resident through the next combo.
            pipeline_utils::release_freed_heap();
        }
    }

    // ----------------------------------------------------------------
    // 3e. Build final sublist
    // ----------------------------------------------------------------
    // Sort by summed score descending
    std::vector<std::pair<double, std::string>> ranked;
    for (auto& [stem, score] : summed_gss)
        ranked.emplace_back(score, stem);
    std::sort(ranked.begin(), ranked.end(), [](auto& a, auto& b){ return a.first > b.first; });

    // Greedy pick within max_mem (accounting for solver + process overhead)
    std::vector<StemEntry> chosen_stems;
    uint64_t total_bytes = 0;
    uint64_t final_budget = (enc_opts.max_mem > final_cost.fixed)
        ? enc_opts.max_mem - final_cost.fixed : 0;

    // Build a map from stem → original path for fast lookup
    std::unordered_map<std::string, fs::path> stem_to_path;
    for (auto& [stem, path] : ordered)
        stem_to_path[stem] = path;

    uint64_t chosen_buffer = 0;  // the largest alignment chosen: one worker's buffer
    for (auto& [score, stem] : ranked) {
        if (!sizes.count(stem)) continue;
        uint64_t cost = sizes.at(stem) * final_cost.per_col;
        auto ab = alignment_bytes.find(stem);
        const uint64_t buffer = std::max(chosen_buffer, ab == alignment_bytes.end() ? 0 : ab->second);
        if (total_bytes + cost + buffer <= final_budget) {
            chosen_stems.emplace_back(stem, stem_to_path[stem]);
            total_bytes += cost;
            chosen_buffer = buffer;
        }
    }

    if (chosen_stems.empty())
        throw std::runtime_error(
            "adaptive_sparsification: no genes fit within max_mem budget after aggregation");

    fs::path final_list = adap_dir / "final_sublist.txt";
    write_list_file(final_list, layout, chosen_stems);
    std::cout << "[adaptive] Final sublist: " << chosen_stems.size()
              << " genes, estimated " << fmt_mb(total_bytes) << "\n";

    {
        std::ostringstream plog_m;
        plog_m << "chunks = "      << n_chunks            << "\n"
               << "combos = "      << n_combos             << "\n"
               << "final_genes = " << chosen_stems.size() << "\n";
        plog.finish(plog_m.str());
    }

    // ----------------------------------------------------------------
    // 3f. Final train with original settings
    // ----------------------------------------------------------------
    auto final_pre = pre_cfg;
    final_pre.list_path = final_list;
    pipeline::write_preprocess_config(enc_opts.output_dir, final_pre);

    // Never abort the final encode — the adaptive greedy selection already
    // guaranteed the sublist fits, and the encode's linear extrapolation can
    // slightly overestimate at the boundary and reject a valid sublist. max_mem
    // still guides --matrix-storage auto.
    EncodeOptions enc_final_opts = enc_opts;
    enc_final_opts.disable_mc = true;
    enc_final_opts.shrink_workers_over_budget = true;
    auto enc_final = pipeline::encode(enc_final_opts);
    pipeline::train(enc_final, train_opts);

    } catch (const std::exception& e) {
        plog.fail(e.what());
        throw;
    }
}

} // namespace pipeline
