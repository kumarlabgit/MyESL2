#include "pipeline_evaluate.hpp"
#include "pipeline_utils.hpp"
#include "process_log.hpp"
#include "fasta_parser.hpp"
#include "input_detection.hpp"
#include "numeric_parser.hpp"
#include "vcf_parser.hpp"
#include "pff_format.hpp"
#include "visualizer.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <thread>
#include <mutex>
#include <queue>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cmath>
#include <limits>

namespace pipeline {

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

// Extract sequence IDs from a FASTA file by reading only header lines. Used
// as a fallback when no PFF metadata is cached for an alignment in list.txt.
// Split one list-file line into paths. A line may name several files separated
// by commas (an overlapping group), exactly as pipeline_preprocess.cpp:150-166
// parses it. Splitting here keeps evaluate's view of the list identical to the
// one preprocess/encode built the model from; without it every file after the
// first comma is invisible and the model's own alignments look "missing".
static void append_list_line(const std::string& raw, const fs::path& list_dir,
                             std::vector<fs::path>& out)
{
    std::stringstream ss(raw);
    std::string token;
    while (std::getline(ss, token, ',')) {
        while (!token.empty() && (token.front() == ' ' || token.front() == '\t'))
            token.erase(token.begin());
        while (!token.empty() &&
               (token.back() == ' ' || token.back() == '\t' || token.back() == '\r'))
            token.pop_back();
        if (token.empty()) continue;
        for (char& c : token) if (c == '\\') c = '/';
        out.push_back(list_dir / token);
    }
}

// Where a file that training left in its output directory may be, relative to one
// of the models it produced, nearest first. A model sits in the run directory, in
// its lambda_N/, or -- when the run swept several group penalties -- one level
// deeper in penalty_N/lambda_N/. The third level is searched only under penalty_N,
// so that an unrelated run higher up the tree is never mistaken for this model's.
static std::vector<fs::path> run_file_candidates(const fs::path& weights_path,
                                                 const std::string& name) {
    // Absolute, so that a bare "weights.txt" still has parents to look in.
    const fs::path dir    = fs::absolute(weights_path).lexically_normal().parent_path();
    const fs::path parent = dir.parent_path();
    std::vector<fs::path> out = {dir / name, parent / name};

    const std::string p = parent.filename().string();
    const std::string prefix = "penalty_";
    if (p.size() > prefix.size() && p.compare(0, prefix.size(), prefix) == 0
        && p.find_first_not_of("0123456789", prefix.size()) == std::string::npos)
        out.push_back(parent.parent_path() / name);
    return out;
}

// `given` if it exists, otherwise the first candidate that does, otherwise empty.
static fs::path find_run_file(const fs::path& weights_path, const std::string& name,
                              const fs::path& given = {}) {
    if (!given.empty() && fs::exists(given)) return given;
    for (const auto& cand : run_file_candidates(weights_path, name))
        if (fs::exists(cand)) return cand;
    return {};
}

static std::vector<std::string> read_fasta_seq_ids_only(const fs::path& p) {
    std::vector<std::string> ids;
    std::ifstream f(p);
    if (!f) return ids;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] != '>') continue;
        size_t end = line.find_first_of(" \t\r", 1);
        std::string id = (end == std::string::npos)
            ? line.substr(1)
            : line.substr(1, end - 1);
        if (!id.empty() && id.back() == '\r') id.pop_back();
        if (!id.empty()) ids.push_back(id);
    }
    return ids;
}

static void write_sps_spp_file(
    const fs::path& out_path,
    const std::vector<std::string>& seq_ids,
    const std::vector<double>& preds,      // linear prediction (intercept already added)
    const std::vector<double>& responses)  // 0 if unlabelled
{
    // SPS is the linear prediction, SPP its logistic transform expit(SPS), and
    // SCP the SPP rescaled per class so the most confident species of each class
    // scores 1: (SPP - 0.5) / (max SPP - 0.5) for positives, and the mirror image
    // for negatives. A misclassified species would score below 0; it reports 0.
    // Unlabelled species (response 0) are scaled as positives.
    auto expit = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    // A NaN prediction means the model could not score that species. Such rows
    // report N/A and are kept out of the normalisation scan, so one unscoreable
    // species cannot rescale every other species' SCP.
    double max_ep_pos = 0.5, min_ep_neg = 0.5;
    for (size_t i = 0; i < seq_ids.size(); ++i) {
        if (std::isnan(preds[i])) continue;
        double ep = expit(preds[i]);
        if (responses[i] > 0.0 && ep > max_ep_pos) max_ep_pos = ep;
        if (responses[i] < 0.0 && ep < min_ep_neg) min_ep_neg = ep;
    }
    double norm_pos = std::max(max_ep_pos - 0.5, 1e-9);
    double norm_neg = std::max(0.5 - min_ep_neg, 1e-9);
    pipeline_utils::AtomicOut sf(out_path);
    sf << std::fixed << std::setprecision(6) << "SeqID\tResponse\tSPS\tSPP\tSCP\n";
    for (size_t i = 0; i < seq_ids.size(); ++i) {
        if (std::isnan(preds[i])) {
            sf << seq_ids[i] << '\t' << responses[i] << "\tN/A\tN/A\tN/A\n";
            continue;
        }
        double spp = expit(preds[i]);
        double scp = responses[i] < 0.0 ? (0.5 - spp) / norm_neg
                                        : (spp - 0.5) / norm_pos;
        if (scp < 0.0) scp = 0.0;
        sf << seq_ids[i] << '\t' << responses[i] << '\t' << preds[i] << '\t' << spp << '\t' << scp << '\n';
    }
}

// ---------------------------------------------------------------------------
// evaluate()
// ---------------------------------------------------------------------------

EvaluateResult evaluate(const EvaluateOptions& opts)
{
    const fs::path& weights_path = opts.weights_path;
    const fs::path& list_path    = opts.list_path;
    const fs::path& output_path  = opts.output_file;
    const fs::path& hyp_path     = opts.hyp_path;
    const std::string& datatype  = opts.datatype;
    bool no_visualize            = opts.no_visualize;

    unsigned int num_threads = opts.num_threads;
    if (num_threads == 0) num_threads = pipeline_utils::available_cores();

    fs::path cache_dir = opts.cache_dir;
    if (cache_dir.empty()) cache_dir = fs::current_path() / "pff_cache";

    EvaluateResult result;

    fs::path eval_log_dir = opts.output_file.parent_path();
    if (eval_log_dir.empty()) eval_log_dir = ".";
    process_log::Section plog(eval_log_dir / "process_log.txt", "evaluate");
    plog.param("weights_path", opts.weights_path)
        .param("list_path",    opts.list_path)
        .param("output_file",  opts.output_file)
        .param("datatype",     opts.datatype);
    if (!opts.hyp_path.empty()) plog.param("hyp_path", opts.hyp_path);

    try {

    double intercept_val = 0.0;
    std::map<std::string, double> species_sums;
    std::vector<std::string> eval_gene_order;
    std::map<std::string, std::map<std::string, double>> eval_gene_scores;
    // Grouped accumulators (populated only when weights_grouped.txt is used)
    // key = "stem[Gn]" for gene-per-group, "Gn" for group-level
    std::map<std::string, std::map<std::string, double>> eval_gene_group_scores;
    std::map<int, std::map<std::string, double>> eval_group_scores;
    std::vector<std::string> eval_gene_group_order; // first-appearance order of "stem[Gn]" keys
    int eval_max_group = -1;
    bool has_grouped_weights = false;
    // Species the model could actually score: those present in at least one of
    // its selected genes. A species in the list but in none of them receives no
    // contribution, so its prediction is exactly the intercept -- indistinguishable
    // from a genuine near-zero score, yet previously folded into the accuracy
    // metrics as though it were a real prediction. Membership comes from each
    // gene's seq_ids rather than from whether a contribution landed, because a
    // species carrying the major allele at every selected position legitimately
    // scores 0 and is still scoreable.
    std::set<std::string> scoreable;

    // -------------------------------------------------------------------------
    // Numeric branch
    // -------------------------------------------------------------------------
    if (datatype == "numeric" || datatype == "vcf") {

        const bool is_vcf = (datatype == "vcf");
        const std::string cache_ext = is_vcf ? ".vnf" : ".pnf";

        // --- Resolve the VCF genotype encoding used at training time ---
        // An explicit --het-mode wins; otherwise recover it from the sidecar that
        // encode() wrote beside the model. Getting this wrong does not fail loudly
        // (labels still resolve) -- it silently rescales every dosage -- so the
        // sidecar is what keeps a plain `evaluate` invocation correct.
        vcf::VcfConvertOptions vopts;
        if (is_vcf) {
            std::string mode = opts.het_mode;
            if (mode.empty()) {
                for (const auto& cand : run_file_candidates(weights_path, "vcf_encoding.txt")) {
                    std::ifstream vf(cand);
                    if (!vf) continue;
                    std::string line;
                    while (std::getline(vf, line)) {
                        auto eq = line.find('=');
                        if (eq == std::string::npos) continue;
                        if (line.substr(0, eq) == "het_mode") {
                            mode = line.substr(eq + 1);
                            if (!mode.empty() && mode.back() == '\r') mode.pop_back();
                        }
                    }
                    if (!mode.empty()) {
                        std::cout << "VCF encoding: het_mode=" << mode
                                  << " (from " << cand.string() << ")\n";
                        break;
                    }
                }
            } else {
                std::cout << "VCF encoding: het_mode=" << mode << " (from --het-mode)\n";
            }
            if (mode.empty()) {
                mode = "dosage";
                std::cerr << "Warning: no vcf_encoding.txt found beside " << weights_path.string()
                          << " and no --het-mode given; assuming '" << mode
                          << "'. If training used a different mode, scores will be wrong.\n";
            }
            if (!vcf::parse_het_mode(mode, vopts.het_mode))
                throw std::runtime_error("Unknown --het-mode: " + mode);
            plog.param("het_mode", mode);
        }

        // --- Load optional feature_normalization.txt written by encode (numeric only) ---
        std::map<std::string, std::pair<double, double>> norm_params;
        std::string norm_mode;
        {
            auto candidates = run_file_candidates(weights_path, "feature_normalization.txt");
            // A cross-validation fold's model has a transform of its own, fitted
            // without the samples it held out: weights_fold_3.txt goes with
            // feature_normalization_fold_3.txt beside it. Fold models from 0.2.84 and
            // earlier have only the run's, which is what they were trained with.
            std::string tag = weights_path.stem().string();
            if (tag.rfind("weights_fold_", 0) == 0) {
                tag = tag.substr(7);
                if (tag.ends_with("_grouped")) tag.resize(tag.size() - 8);
                candidates.insert(candidates.begin(),
                    weights_path.parent_path() / ("feature_normalization" + tag + ".txt"));
            }
            bool found = false;
            for (const auto& cand : candidates) {
                if (!fs::exists(cand)) continue;
                std::ifstream nf(cand);
                if (!nf) continue;
                found = true;
                std::string line;
                while (std::getline(nf, line)) {
                    if (line.empty()) continue;
                    if (line[0] == '#') {
                        auto eq = line.find("mode=");
                        if (eq != std::string::npos) norm_mode = line.substr(eq + 5);
                        continue;
                    }
                    if (line.rfind("Label", 0) == 0) continue; // header
                    size_t t1 = line.find('\t');
                    if (t1 == std::string::npos) continue;
                    size_t t2 = line.find('\t', t1 + 1);
                    if (t2 == std::string::npos) continue;
                    std::string label = line.substr(0, t1);
                    double mean  = std::stod(line.substr(t1 + 1, t2 - t1 - 1));
                    double scale = std::stod(line.substr(t2 + 1));
                    norm_params[label] = {mean, scale};
                }
                std::cout << "Feature normalization: mode=" << norm_mode
                          << ", " << norm_params.size() << " column(s) loaded from "
                          << cand.string() << "\n";
                break;
            }
            // Numeric models are normalized unless training was told otherwise, so
            // not finding the file is worth saying: the scores depend on it.
            if (!found && !is_vcf)
                std::cout << "Feature normalization: none (no feature_normalization.txt found for "
                          << weights_path.string() << ")\n";
        }

        // --- Parse raw weights (label → weight) ---
        std::map<std::string, double> raw_weights;
        {
            std::ifstream wf(weights_path);
            if (!wf) throw std::runtime_error("Cannot open weights file: " + weights_path.string());
            std::string line;
            while (std::getline(wf, line)) {
                if (line.empty()) continue;
                size_t tab = line.find('\t');
                if (tab == std::string::npos) continue;
                std::string label = line.substr(0, tab);
                double w = std::stod(line.substr(tab + 1));
                if (label == "Intercept") { intercept_val = w; continue; }
                // Accumulate (not overwrite) so virtual-expansion overlap methods
                // (ol_sg_lasso_*) that emit multiple rows for the same feature label
                // sum correctly. std::map<>::operator[] zero-initializes on first
                // access, so this also handles the unique-label case.
                raw_weights[label] += w;
            }
        }

        // --- Load list.txt ---
        std::vector<fs::path> all_numeric_paths;
        {
            std::string detected = input_detection::maybe_warn_single_file(list_path, datatype);
            if (!detected.empty()) {
                all_numeric_paths.push_back(list_path);
            } else {
                std::istringstream list_file(
                    pipeline_utils::read_text_file_utf8(list_path));
                fs::path list_dir = list_path.parent_path();
                std::string line;
                while (std::getline(list_file, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
                        line.pop_back();
                    if (line.empty()) continue;
                    append_list_line(line, list_dir, all_numeric_paths);
                }
            }
        }
        std::map<std::string, fs::path> stem_to_numeric;
        for (auto& p : all_numeric_paths)
            stem_to_numeric[pipeline_utils::input_stem(p)] = p;

        // --- Match weight labels to stems (longest-prefix first) ---
        struct NumericEntry { std::string stem, feature; double weight; };
        std::vector<NumericEntry> num_entries;
        {
            std::vector<std::string> sorted_stems;
            for (auto& [s, _] : stem_to_numeric) sorted_stems.push_back(s);
            std::sort(sorted_stems.begin(), sorted_stems.end(),
                [](const std::string& a, const std::string& b){ return a.size() > b.size(); });
            for (auto& [label, w] : raw_weights) {
                for (auto& s : sorted_stems) {
                    if (label.size() > s.size() + 1 &&
                        label.compare(0, s.size(), s) == 0 &&
                        label[s.size()] == '_') {
                        num_entries.push_back({s, label.substr(s.size() + 1), w});
                        break;
                    }
                }
            }
        }

        std::set<std::string> model_stems;
        for (auto& e : num_entries) model_stems.insert(e.stem);
        std::cout << "Model: " << num_entries.size() << " weight(s), "
                  << "intercept=" << intercept_val << ", "
                  << model_stems.size() << " file(s)\n";

        // --- Verify all model files present in list ---
        {
            std::vector<std::string> missing;
            for (auto& s : model_stems)
                if (!stem_to_numeric.count(s)) missing.push_back(s);
            if (!missing.empty()) {
                std::string msg = std::to_string(missing.size()) +
                    " file(s) referenced in the model are missing from the list:\n";
                for (auto& m : missing) msg += "  " + m + "\n";
                throw std::runtime_error(msg);
            }
        }
        std::cout << "All model files present in list.\n";

        // --- Seed species_sums from the full universe of seq_ids in list.txt ---
        // Mirror of the FASTA branch: every species in any input file gets a
        // row, even when the current model doesn't reference that file. See
        // the FASTA-branch comment for the drphylo aggregation rationale.
        {
            for (const auto& p : all_numeric_paths) {
                std::string fstem = pipeline_utils::input_stem(p);
                fs::path pnf_path = cache_dir / (fstem + cache_ext);
                std::vector<std::string> ids;
                if (fs::exists(pnf_path)) {
                    try { ids = numeric::read_pnf_metadata(pnf_path).seq_ids; }
                    catch (...) { ids.clear(); }
                }
                if (ids.empty() && is_vcf) {
                    // VCF sample IDs live in the #CHROM header, not a first column,
                    // so the tabular fallback below would yield chromosome names.
                    ids = vcf::read_sample_ids(p);
                }
                if (ids.empty() && !is_vcf) {
                    // Fall back to scanning the .txt file's first column,
                    // skipping the header row.
                    std::ifstream nf(p);
                    std::string nline;
                    if (std::getline(nf, nline)) { /* discard header */ }
                    while (std::getline(nf, nline)) {
                        if (nline.empty()) continue;
                        size_t end = nline.find_first_of(" \t\r");
                        std::string id = (end == std::string::npos)
                            ? nline : nline.substr(0, end);
                        if (!id.empty()) ids.push_back(id);
                    }
                }
                for (auto& id : ids) species_sums.emplace(id, 0.0);
            }
            std::cout << "Species universe: " << species_sums.size()
                      << " unique seq_id(s) across " << all_numeric_paths.size()
                      << " file(s)\n";
        }

        // --- Phase 1: Convert to the float-matrix cache as needed ---
        fs::create_directories(cache_dir);
        for (auto& stem : model_stems) {
            fs::path txt_path = stem_to_numeric.at(stem);
            fs::path pnf_path = cache_dir / (stem + cache_ext);
            fs::path err_path = cache_dir / (stem + ".err");
            bool needs_convert = true;
            if (fs::exists(pnf_path)) {
                try {
                    auto meta = numeric::read_pnf_metadata(pnf_path);
                    // A cache built under a different het_mode holds different
                    // dosages for the same labels, so it must not be reused.
                    // Reuse only while the cache still describes the file on disk:
                    // path equality alone cannot see a file replaced in place.
                    pipeline_utils::SourceStamp cached{meta.source_size, meta.source_mtime,
                                                      meta.source_stamped};
                    if (meta.source_path == fs::absolute(txt_path).string() &&
                        (!is_vcf || meta.het_mode == vcf::het_mode_name(vopts.het_mode)) &&
                        cached.matches(pipeline_utils::stamp_of(txt_path)))
                        needs_convert = false;
                } catch (...) {}
            }
            if (needs_convert) {
                // Only a live sidecar for this exact input suppresses the retry,
                // and only then is the gene genuinely unscoreable.
                if (pipeline_utils::err_blocks(err_path, txt_path)) {
                    std::cerr << "Warning: " << stem << " failed to convert previously and has"
                                 " no usable cache entry; it will contribute nothing to the"
                                 " score.\n";
                    continue;
                }
                try {
                    if (is_vcf) vcf::vcf_to_vnf(txt_path, pnf_path, vopts);
                    else        numeric::tabular_to_pnf(txt_path, pnf_path);
                    std::error_code rm_ec;
                    fs::remove(err_path, rm_ec);
                    std::cout << "Converted: " << stem << "\n";
                } catch (const std::exception& ex) {
                    pipeline_utils::write_err(err_path, txt_path, ex.what());
                    throw std::runtime_error("Conversion failed for " + stem + ": " + ex.what());
                }
            }
        }

        // --- Phase 2: Accumulate predictions from PNF ---
        std::map<std::string, std::vector<size_t>> stem_to_idxs;
        for (size_t i = 0; i < num_entries.size(); ++i)
            stem_to_idxs[num_entries[i].stem].push_back(i);

        // Build gene order from model_stems preserving first-appearance in entries
        {
            std::set<std::string> seen;
            for (auto& e : num_entries) {
                if (!seen.count(e.stem)) { eval_gene_order.push_back(e.stem); seen.insert(e.stem); }
            }
        }
        for (auto& [stem, idxs] : stem_to_idxs) {
            fs::path pnf_path = cache_dir / (stem + cache_ext);
            if (!fs::exists(pnf_path)) {
                std::cerr << "Warning: no " << cache_ext << " for " << stem << ", skipping\n";
                continue;
            }
            auto meta = numeric::read_pnf_metadata(pnf_path);
            auto data = numeric::read_pnf_data(pnf_path, meta);

            std::unordered_map<std::string, uint32_t> feat_idx;
            for (uint32_t f = 0; f < meta.num_features; ++f)
                feat_idx[meta.feature_labels[f]] = f;

            for (auto& id : meta.seq_ids) {
                species_sums.emplace(id, 0.0);
                scoreable.insert(id);
                eval_gene_scores[stem].emplace(id, 0.0);
            }

            for (size_t idx : idxs) {
                auto& e = num_entries[idx];
                auto it = feat_idx.find(e.feature);
                if (it == feat_idx.end()) continue;
                uint32_t f = it->second;
                // Apply train-time column normalization if present (numeric only).
                // Missing labels fall back to identity transform (mean=0, scale=1).
                double mean = 0.0, scale = 1.0;
                if (!norm_params.empty()) {
                    auto nit = norm_params.find(e.stem + "_" + e.feature);
                    if (nit != norm_params.end()) {
                        mean = nit->second.first;
                        scale = nit->second.second;
                    }
                }
                for (uint32_t si = 0; si < meta.num_sequences; ++si) {
                    double x = (static_cast<double>(data[si][f]) - mean) / scale;
                    double contrib = e.weight * x;
                    species_sums[meta.seq_ids[si]] += contrib;
                    eval_gene_scores[stem][meta.seq_ids[si]] += contrib;
                }
            }
        }

    } else {
        // -------------------------------------------------------------------------
        // FASTA branch
        // -------------------------------------------------------------------------

        // --- Parse weight labels as <stem>_<pos>_<allele> or <stem>_minor ---
        struct ModelEntry {
            std::string stem;
            uint32_t    pos;
            char        allele;
            double      weight;
            int         group = -1;
        };
        struct MinorEntry {
            std::string stem;
            double      weight;
            int         group = -1;
        };
        struct TieredMinorEntry {
            std::string stem;
            float       threshold;
            double      weight;
            int         group = -1;
        };
        std::vector<ModelEntry> model_entries;
        std::vector<MinorEntry> minor_entries;
        std::vector<TieredMinorEntry> tiered_minor_entries;
        int  max_group = -1;

        // Tiered minor suffix table for weight label matching
        static const std::pair<std::string, float> tier_suffixes[] = {
            {"_tminor_0pct",   0.0f},
            {"_tminor_0.1pct", 0.001f},
            {"_tminor_1pct",   0.01f},
            {"_tminor_5pct",   0.05f},
        };

        {
            // Prefer the grouped companion if it exists (ol_sg_lasso methods).
            // Derived from the weights stem so a fold model picks up its own
            // weights_fold_N_grouped.txt rather than the non-fold file:
            //   weights.txt        -> weights_grouped.txt
            //   weights_fold_3.txt -> weights_fold_3_grouped.txt
            const std::string wstem = weights_path.stem().string();
            const bool already_grouped =
                wstem.size() > 8 && wstem.compare(wstem.size() - 8, 8, "_grouped") == 0;
            fs::path grouped_path = already_grouped
                ? weights_path                        // caller passed the grouped file itself
                : weights_path.parent_path() / (wstem + "_grouped.txt");
            fs::path effective_path = fs::exists(grouped_path) ? grouped_path : weights_path;
            has_grouped_weights = (effective_path == grouped_path);

            std::ifstream wf(effective_path);
            if (!wf) throw std::runtime_error("Cannot open weights file: " + effective_path.string());
            std::string line;
            while (std::getline(wf, line)) {
                if (line.empty()) continue;
                size_t tab1 = line.find('\t');
                if (tab1 == std::string::npos) continue;
                std::string label = line.substr(0, tab1);

                // Parse weight and optional group column
                size_t tab2 = line.find('\t', tab1 + 1);
                double w;
                int group = -1;
                if (tab2 != std::string::npos) {
                    w = std::stod(line.substr(tab1 + 1, tab2 - tab1 - 1));
                    group = std::stoi(line.substr(tab2 + 1));
                } else {
                    w = std::stod(line.substr(tab1 + 1));
                }

                if (label == "Intercept") { intercept_val = w; continue; }
                if (group > max_group) max_group = group;

                // Check for {stem}_minor label
                if (label.size() > 6 && label.compare(label.size() - 6, 6, "_minor") == 0) {
                    minor_entries.push_back({label.substr(0, label.size() - 6), w, group});
                    continue;
                }
                // Check for tiered minor labels: {stem}_tminor_*pct
                bool is_tiered = false;
                for (auto& [suffix, threshold] : tier_suffixes) {
                    if (label.size() > suffix.size() &&
                        label.compare(label.size() - suffix.size(), suffix.size(), suffix) == 0) {
                        std::string stem = label.substr(0, label.size() - suffix.size());
                        tiered_minor_entries.push_back({stem, threshold, w, group});
                        is_tiered = true;
                        break;
                    }
                }
                if (is_tiered) continue;

                size_t us2 = label.rfind('_');
                if (us2 == std::string::npos || us2 + 1 >= label.size()) continue;
                char allele = label[us2 + 1];
                size_t us1 = label.rfind('_', us2 - 1);
                if (us1 == std::string::npos) continue;
                uint32_t pos = static_cast<uint32_t>(
                    std::stoul(label.substr(us1 + 1, us2 - us1 - 1)));
                model_entries.push_back({label.substr(0, us1), pos, allele, w, group});
            }
        }

        std::set<std::string> model_stems;
        for (auto& e : model_entries) model_stems.insert(e.stem);
        for (auto& me : minor_entries) model_stems.insert(me.stem);
        for (auto& te : tiered_minor_entries) model_stems.insert(te.stem);
        std::cout << "Model: " << model_entries.size() << " weight(s), "
                  << minor_entries.size() << " minor weight(s), "
                  << tiered_minor_entries.size() << " tiered minor weight(s), "
                  << "intercept=" << intercept_val << ", "
                  << model_stems.size() << " alignment(s)\n";

        // --- Load minor_alleles.txt if minor entries exist ---
        std::map<std::string, std::vector<std::pair<uint32_t, char>>> minor_alleles_by_gene;
        if (!minor_entries.empty()) {
            fs::path ma_path = find_run_file(weights_path, "minor_alleles.txt",
                                             opts.minor_alleles_path);
            std::ifstream mf(ma_path);
            if (!mf) throw std::runtime_error(
                "minor_alleles.txt required for _minor weights but not found near "
                + weights_path.string() + "; pass it with --minor-alleles");
            std::string mline;
            while (std::getline(mf, mline)) {
                if (mline.empty()) continue;
                size_t us2 = mline.rfind('_');
                if (us2 == std::string::npos || us2 + 1 >= mline.size()) continue;
                char allele = mline[us2 + 1];
                size_t us1 = mline.rfind('_', us2 - 1);
                if (us1 == std::string::npos) continue;
                std::string stem = mline.substr(0, us1);
                uint32_t pos = static_cast<uint32_t>(
                    std::stoul(mline.substr(us1 + 1, us2 - us1 - 1)));
                minor_alleles_by_gene[stem].push_back({pos, allele});
            }
            std::cout << "Minor alleles: " << minor_alleles_by_gene.size() << " gene(s)\n";
        }

        // --- Load tiered_minor_alleles.txt if tiered entries exist ---
        // Map: stem -> [(pos, allele, freq), ...]
        std::map<std::string, std::vector<std::tuple<uint32_t, char, float>>> tiered_alleles_by_gene;
        if (!tiered_minor_entries.empty()) {
            fs::path tma_path = find_run_file(weights_path, "tiered_minor_alleles.txt",
                                              opts.tiered_minor_alleles_path);
            std::ifstream tf(tma_path);
            if (!tf) throw std::runtime_error(
                "tiered_minor_alleles.txt required for _tminor weights but not found near "
                + weights_path.string() + "; pass it with --tiered-minor-alleles");
            std::string tline;
            while (std::getline(tf, tline)) {
                if (tline.empty()) continue;
                // Format: stem\tpos\tallele\tfreq
                size_t t1 = tline.find('\t');
                if (t1 == std::string::npos) continue;
                size_t t2 = tline.find('\t', t1 + 1);
                if (t2 == std::string::npos) continue;
                size_t t3 = tline.find('\t', t2 + 1);
                if (t3 == std::string::npos) continue;
                std::string stem = tline.substr(0, t1);
                uint32_t pos = static_cast<uint32_t>(std::stoul(tline.substr(t1 + 1, t2 - t1 - 1)));
                char allele = tline[t2 + 1];
                float freq = std::stof(tline.substr(t3 + 1));
                tiered_alleles_by_gene[stem].push_back({pos, allele, freq});
            }
            std::cout << "Tiered minor alleles: " << tiered_alleles_by_gene.size() << " gene(s)\n";
        }

        // --- Load list.txt ---
        std::vector<fs::path> all_fasta_paths;
        {
            std::string detected = input_detection::maybe_warn_single_file(list_path, "");
            if (!detected.empty()) {
                all_fasta_paths.push_back(list_path);
            } else {
                std::istringstream list_file(
                    pipeline_utils::read_text_file_utf8(list_path));
                fs::path list_dir = list_path.parent_path();
                std::string line;
                while (std::getline(list_file, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
                        line.pop_back();
                    if (line.empty()) continue;
                    append_list_line(line, list_dir, all_fasta_paths);
                }
            }
        }

        std::map<std::string, fs::path> stem_to_fasta;
        for (auto& p : all_fasta_paths)
            stem_to_fasta[pipeline_utils::input_stem(p)] = p;

        // --- Verify all model alignments present in list ---
        {
            std::vector<std::string> missing;
            for (auto& stem : model_stems)
                if (!stem_to_fasta.count(stem))
                    missing.push_back(stem);
            if (!missing.empty()) {
                std::string msg = std::to_string(missing.size()) +
                    " alignment(s) referenced in the model are missing from the list:\n";
                for (auto& m : missing) msg += "  " + m + "\n";
                throw std::runtime_error(msg);
            }
        }
        std::cout << "All model alignments present in list.\n";

        // --- Seed species_sums from the full universe of seq_ids in list.txt ---
        // Every species in any input alignment gets a row in the output, even
        // when the current model doesn't reference that alignment. Species with
        // no contribution stay at 0.0 and emit (intercept + 0) = intercept in
        // the prediction column. This makes the row set invariant across
        // lambdas of a drphylo grid: each lambda's model picks a different
        // subset of alignments but every lambda's eval reports the same
        // species set, so downstream aggregation can key by integer row index.
        {
            for (const auto& p : all_fasta_paths) {
                std::string fstem = pipeline_utils::input_stem(p);
                fs::path pff_path = cache_dir / (fstem + ".pff");
                std::vector<std::string> ids;
                if (fs::exists(pff_path)) {
                    try {
                        auto meta = fasta::read_pff_metadata(pff_path);
                        // Only trust the cache while it still describes the file on
                        // disk. evaluate converts only the model's own genes, so
                        // without this a replaced alignment that the model does not
                        // reference would seed the universe with its previous
                        // species and the output would mix two sample sets.
                        pipeline_utils::SourceStamp cached{meta.source_size, meta.source_mtime,
                                                          meta.source_stamped};
                        if (cached.matches(pipeline_utils::stamp_of(p)))
                            ids = meta.seq_ids;
                    } catch (...) { ids.clear(); }
                }
                if (ids.empty()) ids = read_fasta_seq_ids_only(p);
                for (auto& id : ids) species_sums.emplace(id, 0.0);
            }
            std::cout << "Species universe: " << species_sums.size()
                      << " unique seq_id(s) across " << all_fasta_paths.size()
                      << " alignment(s)\n";
        }

        // --- Load allowed chars ---
        std::unordered_set<char> allowed_chars;
        if (datatype != "universal") {
            // Search for data_defs.ini relative to cache_dir or current path
            fs::path ini = cache_dir.parent_path() / "data_defs.ini";
            if (!fs::exists(ini)) ini = fs::current_path() / "data_defs.ini";
            if (fs::exists(ini)) {
                allowed_chars = pipeline_utils::load_datatype_chars(ini, datatype);
                if (allowed_chars.empty())
                    std::cerr << "Warning: No chars defined for '" << datatype
                              << "' in data_defs.ini, using universal\n";
            } else {
                std::cerr << "Warning: data_defs.ini not found, using universal charset\n";
            }
        }

        // --- Convert model alignments to PFF as needed ---
        fs::create_directories(cache_dir);
        {
            std::queue<fs::path> convert_queue;
            for (auto& stem : model_stems) {
                fs::path fasta_path = stem_to_fasta.at(stem);
                fs::path pff_path   = cache_dir / (stem + ".pff");
                fs::path err_path   = cache_dir / (stem + ".err");
                bool needs_convert = true;
                if (fs::exists(pff_path)) {
                    try {
                        auto meta = fasta::read_pff_metadata(pff_path);
                        // Reuse only while the cache still describes the file on
                        // disk: path equality alone cannot see a replacement.
                        pipeline_utils::SourceStamp cached{meta.source_size, meta.source_mtime,
                                                          meta.source_stamped};
                        if (meta.datatype == datatype &&
                            meta.source_path == fs::absolute(fasta_path).string() &&
                            cached.matches(pipeline_utils::stamp_of(fasta_path)))
                            needs_convert = false;
                    } catch (...) {}
                }
                if (!needs_convert) continue;   // usable cache entry; nothing to report

                // Only a live sidecar for this exact input suppresses the retry,
                // and only then is the gene genuinely unscoreable. Reporting a
                // "skipped" conversion when a valid cache entry exists -- and the
                // gene therefore scores fine -- is what made this message
                // alarming and unactionable.
                if (pipeline_utils::err_blocks(err_path, fasta_path)) {
                    std::cerr << "Warning: " << stem << " failed to convert previously and has"
                                 " no usable cache entry; it will contribute nothing to the"
                                 " score.\n";
                    continue;
                }
                convert_queue.push(fasta_path);
            }

            if (!convert_queue.empty()) {
                int total = static_cast<int>(convert_queue.size());
                std::cout << "Converting " << total << " alignment(s) to PFF...\n";
                auto [converted, failed] = pipeline_utils::run_parallel_conversions(
                    std::move(convert_queue), cache_dir, ".pff", num_threads,
                    [&](const fs::path& src, const fs::path& dst) {
                        fasta::fasta_to_pff(src, dst,
                            pff::Orientation::COLUMN_MAJOR, datatype, allowed_chars);
                    });
                std::cout << "Converted: " << converted << ", failed: " << failed << "\n";
            }
        }

        // --- Compute predictions ---
        // Build gene order from model_entries, minor_entries, and tiered entries (first-appearance order)
        {
            std::set<std::string> seen;
            for (auto& e : model_entries) {
                if (!seen.count(e.stem)) { eval_gene_order.push_back(e.stem); seen.insert(e.stem); }
            }
            for (auto& me : minor_entries) {
                if (!seen.count(me.stem)) { eval_gene_order.push_back(me.stem); seen.insert(me.stem); }
            }
            for (auto& te : tiered_minor_entries) {
                if (!seen.count(te.stem)) { eval_gene_order.push_back(te.stem); seen.insert(te.stem); }
            }
        }
        if (has_grouped_weights) {
            eval_max_group = max_group;
            std::set<std::string> seen_gg;
            for (auto& e : model_entries) {
                if (e.group >= 0) {
                    std::string k = e.stem + "[G" + std::to_string(e.group) + "]";
                    if (!seen_gg.count(k)) { eval_gene_group_order.push_back(k); seen_gg.insert(k); }
                }
            }
            for (auto& me : minor_entries) {
                if (me.group >= 0) {
                    std::string k = me.stem + "[G" + std::to_string(me.group) + "]";
                    if (!seen_gg.count(k)) { eval_gene_group_order.push_back(k); seen_gg.insert(k); }
                }
            }
            for (auto& te : tiered_minor_entries) {
                if (te.group >= 0) {
                    std::string k = te.stem + "[G" + std::to_string(te.group) + "]";
                    if (!seen_gg.count(k)) { eval_gene_group_order.push_back(k); seen_gg.insert(k); }
                }
            }
        }

        std::map<std::string, std::vector<size_t>> stem_entry_indices;
        for (size_t i = 0; i < model_entries.size(); ++i)
            stem_entry_indices[model_entries[i].stem].push_back(i);

        for (auto& [stem, indices] : stem_entry_indices) {
            fs::path pff_path = cache_dir / (stem + ".pff");
            if (!fs::exists(pff_path)) {
                std::cerr << "Warning: no PFF for " << stem << ", skipping its weights\n";
                continue;
            }

            auto meta = fasta::read_pff_metadata(pff_path);
            uint32_t S = meta.num_sequences;
            uint32_t L = meta.alignment_length;

            std::vector<char> raw(meta.get_data_size());
            {
                std::ifstream pf(pff_path, std::ios::binary);
                pf.seekg(static_cast<std::streamoff>(meta.data_offset));
                pf.read(raw.data(), static_cast<std::streamsize>(raw.size()));
            }

            for (auto& id : meta.seq_ids) {
                species_sums.emplace(id, 0.0);
                scoreable.insert(id);
                eval_gene_scores[stem].emplace(id, 0.0);
            }

            bool col_major = (meta.orientation == pff::Orientation::COLUMN_MAJOR);
            for (size_t idx : indices) {
                auto& entry = model_entries[idx];
                if (entry.pos >= L) continue;
                for (uint32_t si = 0; si < S; ++si) {
                    char c = col_major
                        ? raw[static_cast<size_t>(entry.pos) * S + si]
                        : raw[static_cast<size_t>(si) * L + entry.pos];
                    if (c == entry.allele) {
                        species_sums[meta.seq_ids[si]] += entry.weight;
                        eval_gene_scores[stem][meta.seq_ids[si]] += entry.weight;
                        if (has_grouped_weights && entry.group >= 0) {
                            std::string gg_key = stem + "[G" + std::to_string(entry.group) + "]";
                            eval_gene_group_scores[gg_key][meta.seq_ids[si]] += entry.weight;
                            eval_group_scores[entry.group][meta.seq_ids[si]] += entry.weight;
                        }
                    }
                }
            }
        }

        // --- Compute minor column predictions ---
        for (auto& me : minor_entries) {
            auto alleles_it = minor_alleles_by_gene.find(me.stem);
            if (alleles_it == minor_alleles_by_gene.end()) continue;

            fs::path pff_path = cache_dir / (me.stem + ".pff");
            if (!fs::exists(pff_path)) {
                std::cerr << "Warning: no PFF for " << me.stem << " (minor), skipping\n";
                continue;
            }

            auto meta = fasta::read_pff_metadata(pff_path);
            uint32_t S = meta.num_sequences;
            uint32_t L = meta.alignment_length;

            std::vector<char> raw(meta.get_data_size());
            {
                std::ifstream pf(pff_path, std::ios::binary);
                pf.seekg(static_cast<std::streamoff>(meta.data_offset));
                pf.read(raw.data(), static_cast<std::streamsize>(raw.size()));
            }

            for (auto& id : meta.seq_ids) {
                species_sums.emplace(id, 0.0);
                scoreable.insert(id);
                eval_gene_scores[me.stem].emplace(id, 0.0);
            }

            bool col_major = (meta.orientation == pff::Orientation::COLUMN_MAJOR);
            for (uint32_t si = 0; si < S; ++si) {
                bool has_minor = false;
                for (auto& [pos, allele] : alleles_it->second) {
                    if (pos >= L) continue;
                    char c = col_major
                        ? raw[static_cast<size_t>(pos) * S + si]
                        : raw[static_cast<size_t>(si) * L + pos];
                    if (c == allele) { has_minor = true; break; }
                }
                if (has_minor) {
                    species_sums[meta.seq_ids[si]] += me.weight;
                    eval_gene_scores[me.stem][meta.seq_ids[si]] += me.weight;
                    if (has_grouped_weights && me.group >= 0) {
                        std::string gg_key = me.stem + "[G" + std::to_string(me.group) + "]";
                        eval_gene_group_scores[gg_key][meta.seq_ids[si]] += me.weight;
                        eval_group_scores[me.group][meta.seq_ids[si]] += me.weight;
                    }
                }
            }
        }

        // --- Compute tiered minor column predictions (per-gene) ---
        // Group by stem to avoid redundant PFF loads
        std::map<std::string, std::vector<size_t>> tiered_by_stem;
        for (size_t ti = 0; ti < tiered_minor_entries.size(); ++ti)
            tiered_by_stem[tiered_minor_entries[ti].stem].push_back(ti);

        for (auto& [stem, entry_indices] : tiered_by_stem) {
            auto alleles_it = tiered_alleles_by_gene.find(stem);
            if (alleles_it == tiered_alleles_by_gene.end()) continue;

            fs::path pff_path = cache_dir / (stem + ".pff");
            if (!fs::exists(pff_path)) {
                std::cerr << "Warning: no PFF for " << stem << " (tiered minor), skipping\n";
                continue;
            }

            auto meta = fasta::read_pff_metadata(pff_path);
            uint32_t S = meta.num_sequences;
            uint32_t L = meta.alignment_length;

            std::vector<char> raw(meta.get_data_size());
            {
                std::ifstream pf(pff_path, std::ios::binary);
                pf.seekg(static_cast<std::streamoff>(meta.data_offset));
                pf.read(raw.data(), static_cast<std::streamsize>(raw.size()));
            }

            for (auto& id : meta.seq_ids) {
                species_sums.emplace(id, 0.0);
                scoreable.insert(id);
                eval_gene_scores[stem].emplace(id, 0.0);
            }

            bool col_major = (meta.orientation == pff::Orientation::COLUMN_MAJOR);

            // For each tiered minor entry for this gene (per-gene OR: any position qualifies)
            for (size_t ti : entry_indices) {
                auto& te = tiered_minor_entries[ti];
                for (uint32_t si = 0; si < S; ++si) {
                    bool has_tiered = false;
                    for (auto& [apos, allele, freq] : alleles_it->second) {
                        if (apos >= L || freq <= te.threshold) continue;
                        char c = col_major
                            ? raw[static_cast<size_t>(apos) * S + si]
                            : raw[static_cast<size_t>(si) * L + apos];
                        if (c == allele) { has_tiered = true; break; }
                    }
                    if (has_tiered) {
                        species_sums[meta.seq_ids[si]] += te.weight;
                        eval_gene_scores[stem][meta.seq_ids[si]] += te.weight;
                        if (has_grouped_weights && te.group >= 0) {
                            std::string gg_key = stem + "[G" + std::to_string(te.group) + "]";
                            eval_gene_group_scores[gg_key][meta.seq_ids[si]] += te.weight;
                            eval_group_scores[te.group][meta.seq_ids[si]] += te.weight;
                        }
                    }
                }
            }
        }
    } // end FASTA branch

    result.intercept = intercept_val;

    // -------------------------------------------------------------------------
    // Load hypothesis file (optional)
    // -------------------------------------------------------------------------
    std::map<std::string, double> true_values;
    if (!hyp_path.empty()) {
        for (auto& e : pipeline_utils::read_hypothesis_file(hyp_path))
            true_values[e.name] = e.value;
        std::cout << "Hypothesis: " << true_values.size() << " labelled species\n";

        // With a response file supplied, the caller has named the species they
        // asked about; everything else in the alignments is noise in the output.
        // Dropping them here covers every prediction file at once, since all of
        // the writers below iterate species_sums.
        size_t dropped = 0;
        for (auto it = species_sums.begin(); it != species_sums.end(); ) {
            if (true_values.count(it->first)) { ++it; continue; }
            it = species_sums.erase(it);
            ++dropped;
        }
        if (dropped > 0)
            std::cout << "Restricted output to the response file: " << dropped
                      << " unlabelled species dropped, " << species_sums.size()
                      << " retained\n";
    }

    // -------------------------------------------------------------------------
    // Write output_file (eval.txt)
    // -------------------------------------------------------------------------
    {
        fs::path out_dir = output_path.parent_path();
        if (!out_dir.empty()) fs::create_directories(out_dir);

        pipeline_utils::AtomicOut out(output_path);
        if (!out) throw std::runtime_error("Cannot create output file: " + output_path.string());
        out << std::fixed << std::setprecision(6);
        if (!true_values.empty())
            out << "SequenceID\tPredictedValue\tTrueValue\n";
        else
            out << "SequenceID\tPredictedValue\n";
        for (auto& [species, sum] : species_sums) {
            out << species << '\t';
            // A species the model cannot score has no prediction -- reporting the
            // bare intercept here reads as a real near-zero score.
            if (scoreable.count(species)) out << (intercept_val + sum);
            else                          out << "N/A";
            auto it = true_values.find(species);
            if (it != true_values.end())
                out << '\t' << it->second;
            out << '\n';
        }
    }
    std::cout << "Predicted " << species_sums.size() << " species -> " << output_path << "\n";

    // -------------------------------------------------------------------------
    // Write gene_predictions.txt and SPS_SPP.txt
    // -------------------------------------------------------------------------
    fs::path gene_pred_path;
    fs::path svg_path;

    if (!eval_gene_order.empty()) {
        std::string stem_base = output_path.stem().string();
        fs::path out_dir = output_path.parent_path();
        if (out_dir.empty()) out_dir = ".";

        gene_pred_path = out_dir / (stem_base + "_gene_predictions.txt");
        {
            pipeline_utils::AtomicOut gp(gene_pred_path);
            gp << std::fixed << std::setprecision(15);
            gp << "SeqID\tResponse\tPrediction";
            for (auto& g : eval_gene_order) gp << '\t' << g;
            gp << '\n';
            for (auto& [species, sum] : species_sums) {
                double pred = intercept_val + sum;
                double resp = 0.0;
                auto tv = true_values.find(species);
                if (tv != true_values.end()) resp = tv->second;
                gp << species << '\t' << resp << '\t' << pred;
                for (auto& g : eval_gene_order) {
                    auto gm = eval_gene_scores.find(g);
                    if (gm != eval_gene_scores.end()) {
                        auto sm = gm->second.find(species);
                        if (sm != gm->second.end())
                            gp << '\t' << sm->second;
                        else
                            gp << "\tNaN";
                    } else {
                        gp << "\tNaN";
                    }
                }
                gp << '\n';
            }
        }
        std::cout << "Gene predictions -> " << gene_pred_path.string() << "\n";

        // --- Write gene_predictions_grouped.txt (one col per ontology group) ---
        if (has_grouped_weights && eval_max_group >= 0) {
            fs::path gp_grouped = out_dir / (stem_base + "_gene_predictions_grouped.txt");
            {
                pipeline_utils::AtomicOut gf(gp_grouped);
                gf << std::fixed << std::setprecision(15);
                gf << "SeqID\tResponse\tPrediction";
                for (int gi = 0; gi <= eval_max_group; ++gi)
                    gf << "\tG" << gi;
                gf << '\n';
                for (auto& [species, sum] : species_sums) {
                    double pred = intercept_val + sum;
                    double resp = 0.0;
                    auto tv = true_values.find(species);
                    if (tv != true_values.end()) resp = tv->second;
                    gf << species << '\t' << resp << '\t' << pred;
                    for (int gi = 0; gi <= eval_max_group; ++gi) {
                        auto git = eval_group_scores.find(gi);
                        if (git != eval_group_scores.end()) {
                            auto sit = git->second.find(species);
                            if (sit != git->second.end())
                                gf << '\t' << sit->second;
                            else
                                gf << "\tNaN";
                        } else {
                            gf << "\tNaN";
                        }
                    }
                    gf << '\n';
                }
            }
            std::cout << "Gene predictions (grouped) -> " << gp_grouped.string() << "\n";
        }

        // --- Write gene_predictions_by_gene.txt (one col per gene×group pair) ---
        if (has_grouped_weights && !eval_gene_group_order.empty()) {
            fs::path gp_bygene = out_dir / (stem_base + "_gene_predictions_by_gene.txt");
            {
                pipeline_utils::AtomicOut bf(gp_bygene);
                bf << std::fixed << std::setprecision(15);
                bf << "SeqID\tResponse\tPrediction";
                for (auto& k : eval_gene_group_order) bf << '\t' << k;
                bf << '\n';
                for (auto& [species, sum] : species_sums) {
                    double pred = intercept_val + sum;
                    double resp = 0.0;
                    auto tv = true_values.find(species);
                    if (tv != true_values.end()) resp = tv->second;
                    bf << species << '\t' << resp << '\t' << pred;
                    for (auto& k : eval_gene_group_order) {
                        auto gm = eval_gene_group_scores.find(k);
                        if (gm != eval_gene_group_scores.end()) {
                            auto sm = gm->second.find(species);
                            if (sm != gm->second.end())
                                bf << '\t' << sm->second;
                            else
                                bf << "\tNaN";
                        } else {
                            bf << "\tNaN";
                        }
                    }
                    bf << '\n';
                }
            }
            std::cout << "Gene predictions (by gene) -> " << gp_bygene.string() << "\n";
        }

        // --- Write SPS_SPP.txt ---
        fs::path sps_path = out_dir / (stem_base + "_SPS_SPP.txt");
        {
            std::vector<std::string> sps_ids;
            std::vector<double> sps_preds, sps_resps;
            for (auto& [sp, sum] : species_sums) {
                sps_ids.push_back(sp);
                // NaN marks "no prediction"; write_sps_spp_file renders it as N/A
                // and leaves it out of the SCP normalisation scan.
                sps_preds.push_back(scoreable.count(sp)
                                    ? intercept_val + sum
                                    : std::numeric_limits<double>::quiet_NaN());
                auto tv = true_values.find(sp);
                sps_resps.push_back(tv != true_values.end() ? tv->second : 0.0);
            }
            write_sps_spp_file(sps_path, sps_ids, sps_preds, sps_resps);
        }
        std::cout << "SPS/SPP -> " << sps_path.string() << "\n";

        // --- Auto-invoke SVG visualization unless suppressed ---
        svg_path = out_dir / (stem_base + ".svg");
        if (!no_visualize) {
            try {
                viz::VizOptions vopt;
                vopt.m_grid = opts.m_grid;
                vopt.gene_limit    = opts.gene_limit;
                vopt.species_limit = opts.species_limit;
                auto gpt = viz::read_gene_predictions(gene_pred_path);
                viz::write_svg(gpt, svg_path, vopt);
                std::cout << "Visualization -> " << svg_path.string() << "\n";
            } catch (const std::exception& ve) {
                std::cerr << "Warning: visualization failed: " << ve.what() << "\n";
                svg_path.clear();
            }
        } else {
            svg_path.clear();
        }
    }

    result.gene_pred_path = gene_pred_path;
    result.svg_path       = svg_path;

    // -------------------------------------------------------------------------
    // Classification metrics (threshold = 0)
    // -------------------------------------------------------------------------
    if (!true_values.empty()) {
        int tp = 0, tn = 0, fp = 0, fn = 0, unmatched = 0;
        std::vector<std::string> excluded;   // labelled, but the model cannot score them
        std::vector<std::pair<double,int>> score_label;  // (prediction, 1=pos / 0=neg)
        score_label.reserve(true_values.size());
        for (auto& [species, truth] : true_values) {
            auto it = species_sums.find(species);
            if (it == species_sums.end()) { ++unmatched; continue; }
            // Absent from every gene the model selected, so its prediction is just
            // the intercept. Counting that as a prediction silently biases every
            // metric toward whichever class the intercept's sign implies.
            if (!scoreable.count(species)) { excluded.push_back(species); continue; }
            double pred = intercept_val + it->second;
            bool pred_pos = pred > 0.0;
            bool true_pos = truth > 0.0;
            if      ( true_pos &&  pred_pos) ++tp;
            else if (!true_pos && !pred_pos) ++tn;
            else if (!true_pos &&  pred_pos) ++fp;
            else                              ++fn;
            score_label.emplace_back(pred, true_pos ? 1 : 0);
        }
        if (unmatched > 0)
            std::cerr << "Warning: " << unmatched
                      << " hypothesis species had no prediction\n";

        double tpr = (tp + fn) > 0 ? static_cast<double>(tp) / (tp + fn) : 0.0;
        double tnr = (tn + fp) > 0 ? static_cast<double>(tn) / (tn + fp) : 0.0;
        double fpr = (tn + fp) > 0 ? static_cast<double>(fp) / (tn + fp) : 0.0;
        double fnr = (tp + fn) > 0 ? static_cast<double>(fn) / (tp + fn) : 0.0;
        int total = tp + tn + fp + fn;
        double accuracy = total > 0 ? static_cast<double>(tp + tn) / total : 0.0;

        // Mann-Whitney rank-based AUC with tie handling.
        // AUC = (sum of ranks of positives - n_pos*(n_pos+1)/2) / (n_pos * n_neg).
        double auc = std::numeric_limits<double>::quiet_NaN();
        size_t n_pos = 0, n_neg = 0;
        for (auto& [s, lbl] : score_label) { if (lbl) ++n_pos; else ++n_neg; }
        if (n_pos > 0 && n_neg > 0) {
            std::sort(score_label.begin(), score_label.end(),
                      [](const auto& a, const auto& b){ return a.first < b.first; });
            double rank_sum_pos = 0.0;
            size_t i = 0;
            while (i < score_label.size()) {
                size_t j = i + 1;
                while (j < score_label.size() && score_label[j].first == score_label[i].first) ++j;
                double avg_rank = (static_cast<double>(i + 1) + static_cast<double>(j)) / 2.0;
                for (size_t k = i; k < j; ++k)
                    if (score_label[k].second == 1) rank_sum_pos += avg_rank;
                i = j;
            }
            auc = (rank_sum_pos - static_cast<double>(n_pos) * (n_pos + 1) / 2.0)
                  / (static_cast<double>(n_pos) * static_cast<double>(n_neg));
        }

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "\n--- Classification metrics (threshold = 0) ---\n";
        if (!excluded.empty()) {
            // Printed inside the metrics block, before the numbers, because these
            // species silently changed what the numbers mean.
            std::cout << "  NOTE: " << excluded.size() << " of "
                      << (excluded.size() + static_cast<size_t>(tp + tn + fp + fn))
                      << " labelled species are absent from every gene this model\n"
                      << "        selected, so they score as the intercept alone and are\n"
                      << "        EXCLUDED from the metrics below:\n";
            const size_t shown = std::min<size_t>(excluded.size(), 5);
            for (size_t i = 0; i < shown; ++i)
                std::cout << "          " << excluded[i] << "\n";
            if (excluded.size() > shown)
                std::cout << "          ... and " << (excluded.size() - shown) << " more\n";
        }
        std::cout << "  TP=" << tp << "  TN=" << tn
                  << "  FP=" << fp << "  FN=" << fn << "\n";
        std::cout << "  True positive rate (sensitivity): " << tpr << "\n";
        std::cout << "  True negative rate (specificity): " << tnr << "\n";
        std::cout << "  False positive rate:              " << fpr << "\n";
        std::cout << "  False negative rate:              " << fnr << "\n";
        std::cout << "  Accuracy:                         " << accuracy << "\n";
        if (std::isnan(auc))
            std::cout << "  AUC:                              N/A (single-class)\n";
        else
            std::cout << "  AUC:                              " << auc << "\n";

        result.tp  = tp;  result.tn  = tn;
        result.fp  = fp;  result.fn  = fn;
        result.tpr = tpr; result.tnr = tnr;
        result.fpr = fpr; result.fnr = fnr;
        result.accuracy = accuracy;
        result.auc      = auc;
    }

    // -------------------------------------------------------------------------
    // AIM feature ranking (if aim_window > 0)
    // -------------------------------------------------------------------------
    if (opts.aim_window > 0) {
        fs::path run_dir    = weights_path.parent_path();
        fs::path bss_file   = run_dir / "bss_median.txt";
        fs::path lam0_wfile = run_dir / "lambda_0" / "weights.txt";

        std::vector<std::pair<double, std::string>> feature_rank; // (signed_weight, label)

        if (fs::exists(bss_file)) {
            std::ifstream bf(bss_file);
            std::string line;
            while (std::getline(bf, line)) {
                if (line.empty()) continue;
                auto tab = line.find('\t');
                if (tab == std::string::npos) continue;
                std::string lbl = line.substr(0, tab);
                double w = std::stod(line.substr(tab + 1));
                feature_rank.push_back({w, lbl});
            }
        } else if (fs::exists(lam0_wfile)) {
            std::ifstream wf(lam0_wfile);
            std::string line;
            while (std::getline(wf, line)) {
                if (line.empty()) continue;
                auto tab = line.find('\t');
                if (tab == std::string::npos) continue;
                std::string lbl = line.substr(0, tab);
                if (lbl == "Intercept") continue;
                double w = std::stod(line.substr(tab + 1));
                feature_rank.push_back({w, lbl});
            }
        }

        if (!feature_rank.empty()) {
            std::sort(feature_rank.begin(), feature_rank.end(),
                [](const auto& a, const auto& b){
                    return std::abs(a.first) > std::abs(b.first); });
            int window = std::min(opts.aim_window, static_cast<int>(feature_rank.size()));
            feature_rank.resize(window);

            result.ranked_features.reserve(window);
            for (auto& [w, lbl] : feature_rank)
                result.ranked_features.push_back({lbl, w});
        }
    }

    std::ostringstream plog_m;
    plog_m << std::fixed << std::setprecision(4);
    plog_m << "hss = " << result.hss << "\n";
    if (!opts.hyp_path.empty()) {
        plog_m << "tp = "  << result.tp  << "\n"
               << "tn = "  << result.tn  << "\n"
               << "fp = "  << result.fp  << "\n"
               << "fn = "  << result.fn  << "\n"
               << "tpr = " << result.tpr << "\n"
               << "tnr = " << result.tnr << "\n"
               << "accuracy = " << result.accuracy << "\n";
        if (std::isnan(result.auc))
            plog_m << "auc = NaN\n";
        else
            plog_m << "auc = " << result.auc << "\n";
    }
    plog.finish(plog_m.str());
    return result;

    } catch (const std::exception& e) {
        plog.fail(e.what());
        throw;
    }
}

// ---------------------------------------------------------------------------
// evaluate_drphylo_aggregate()
// ---------------------------------------------------------------------------

DrPhyloAggResult evaluate_drphylo_aggregate(
    const fs::path& run_dir,
    double          grid_rmse_cutoff,
    double          grid_acc_cutoff,
    int             gene_limit,
    int             species_limit)
{
    DrPhyloAggResult result;

    // -------------------------------------------------------------------------
    // Scan run_dir for lambda_N dirs (flat) or penalty_N/lambda_M dirs (nested)
    // -------------------------------------------------------------------------
    std::vector<fs::path> lambda_dirs;
    // Check for penalty subdirectories first (multi-penalty output)
    bool has_penalty_dirs = fs::exists(run_dir / "penalty_0");
    if (has_penalty_dirs) {
        for (int pi = 0; ; ++pi) {
            fs::path pd = run_dir / ("penalty_" + std::to_string(pi));
            if (!fs::exists(pd)) break;
            for (int li = 0; ; ++li) {
                fs::path ld = pd / ("lambda_" + std::to_string(li));
                if (!fs::exists(ld)) break;
                if (fs::exists(ld / "weights.txt"))
                    lambda_dirs.push_back(ld);
            }
        }
    } else {
        for (int li = 0; ; ++li) {
            fs::path ld = run_dir / ("lambda_" + std::to_string(li));
            if (!fs::exists(ld)) break;
            if (fs::exists(ld / "weights.txt"))
                lambda_dirs.push_back(ld);
        }
    }
    if (lambda_dirs.empty()) return result;

    // -------------------------------------------------------------------------
    // Parse a gene_predictions file
    // -------------------------------------------------------------------------
    struct LamGP {
        std::vector<std::string> seq_ids;
        std::vector<double> responses, predictions;
        std::vector<std::string> gene_names;
        std::vector<std::vector<double>> gene_scores; // [gene][seq]
        double rmse = 0.0, acc = 0.0;
    };

    auto parse_gp = [](const fs::path& path) -> LamGP {
        LamGP lam;
        std::ifstream f(path);
        if (!f) return lam;
        std::string line;
        if (!std::getline(f, line)) return lam;
        // Parse header
        {
            std::istringstream ss(line);
            std::string col;
            int ci = 0;
            while (std::getline(ss, col, '\t')) {
                if (ci >= 3) lam.gene_names.push_back(col);
                ++ci;
            }
        }
        lam.gene_scores.resize(lam.gene_names.size());
        // Parse data rows
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<std::string> cols;
            {
                std::istringstream ss(line);
                std::string col;
                while (std::getline(ss, col, '\t')) cols.push_back(col);
            }
            if (cols.size() < 3) continue;
            lam.seq_ids.push_back(cols[0]);
            lam.responses.push_back(std::stod(cols[1]));
            lam.predictions.push_back(std::stod(cols[2]));
            for (size_t g = 0; g < lam.gene_names.size(); ++g) {
                if (3 + g < cols.size() && cols[3 + g] != "NaN")
                    lam.gene_scores[g].push_back(std::stod(cols[3 + g]));
                else
                    lam.gene_scores[g].push_back(
                        std::numeric_limits<double>::quiet_NaN());
            }
        }
        // Compute RMSE and accuracy over labelled species
        double sq_sum = 0.0;
        int n_lab = 0, n_cor = 0;
        for (size_t i = 0; i < lam.seq_ids.size(); ++i) {
            double resp = lam.responses[i];
            if (resp == 0.0) continue;
            double diff = lam.predictions[i] - resp;
            sq_sum += diff * diff;
            ++n_lab;
            if ((lam.predictions[i] > 0.0) == (resp > 0.0)) ++n_cor;
        }
        lam.rmse = n_lab > 0 ? std::sqrt(sq_sum / n_lab) : 0.0;
        lam.acc  = n_lab > 0 ? static_cast<double>(n_cor) / n_lab : 0.0;
        return lam;
    };

    // -------------------------------------------------------------------------
    // Filter qualifying lambda models
    // -------------------------------------------------------------------------
    std::vector<LamGP> qualifying;
    std::vector<fs::path> qualifying_dirs;
    for (auto& ld : lambda_dirs) {
        fs::path gp_file = ld / "eval_gene_predictions.txt";
        if (!fs::exists(gp_file)) continue;
        LamGP lam = parse_gp(gp_file);
        if (lam.seq_ids.empty()) continue;
        bool ok = lam.rmse <= grid_rmse_cutoff && lam.acc >= grid_acc_cutoff;
        std::cout << "  " << ld.filename().string()
                  << ": RMSE=" << std::fixed << std::setprecision(4) << lam.rmse
                  << " ACC=" << lam.acc << (ok ? " [OK]" : " [skip]") << "\n";
        if (ok) { qualifying.push_back(std::move(lam)); qualifying_dirs.push_back(ld); }
    }

    if (qualifying.empty()) {
        std::cerr << "Warning: no lambda models passed thresholds for " << run_dir << "\n";
        return result;
    }
    std::cout << qualifying.size() << "/" << lambda_dirs.size()
              << " lambda models included in aggregation\n";

    // -------------------------------------------------------------------------
    // Aggregate qualifying gene_predictions
    // -------------------------------------------------------------------------
    // Union of gene names in first-appearance order
    std::vector<std::string> all_genes;
    {
        std::unordered_map<std::string, size_t> seen;
        for (auto& lam : qualifying)
            for (auto& g : lam.gene_names)
                if (seen.find(g) == seen.end()) {
                    seen[g] = all_genes.size();
                    all_genes.push_back(g);
                }
    }

    const LamGP& ref = qualifying[0];
    size_t N = ref.seq_ids.size();
    size_t G = all_genes.size();
    size_t M = qualifying.size();

    // Prediction: arithmetic mean across qualifying models
    std::vector<double> agg_pred(N, 0.0);
    for (auto& lam : qualifying)
        for (size_t i = 0; i < N; ++i)
            agg_pred[i] += lam.predictions[i] / static_cast<double>(M);

    // Gene scores: median of non-zero values per (gene, seq) cell

    // Build per-model gene→index map for O(1) lookup
    std::vector<std::unordered_map<std::string, size_t>> lam_gene_maps(M);
    for (size_t mi = 0; mi < M; ++mi)
        for (size_t g = 0; g < qualifying[mi].gene_names.size(); ++g)
            lam_gene_maps[mi][qualifying[mi].gene_names[g]] = g;

    std::vector<std::vector<double>> agg_gene(G, std::vector<double>(N, 0.0));
    std::vector<std::vector<bool>>   any_present(G, std::vector<bool>(N, false));
    for (size_t g_out = 0; g_out < G; ++g_out) {
        const std::string& gname = all_genes[g_out];
        for (size_t i = 0; i < N; ++i) {
            std::vector<double> vals;
            for (size_t mi = 0; mi < M; ++mi) {
                auto it = lam_gene_maps[mi].find(gname);
                if (it == lam_gene_maps[mi].end()) continue;
                double v = qualifying[mi].gene_scores[it->second][i];
                if (!std::isnan(v)) {
                    any_present[g_out][i] = true;
                    vals.push_back(v);
                }
            }
            agg_gene[g_out][i] = pipeline_utils::median_nonzero(vals);
        }
    }

    // -------------------------------------------------------------------------
    // Write aggregated eval_gene_predictions.txt
    // -------------------------------------------------------------------------
    fs::path gp_out = run_dir / "eval_gene_predictions.txt";
    {
        pipeline_utils::AtomicOut gp(gp_out);
        gp << std::fixed << std::setprecision(6);
        gp << "SeqID\tResponse\tPrediction_mean";
        for (auto& g : all_genes) gp << '\t' << g;
        gp << '\n';
        for (size_t i = 0; i < N; ++i) {
            gp << ref.seq_ids[i] << '\t' << ref.responses[i] << '\t'
               << agg_pred[i];
            for (size_t g = 0; g < G; ++g) {
                if (!any_present[g][i])
                    gp << "\tNaN";
                else
                    gp << '\t' << agg_gene[g][i];
            }
            gp << '\n';
        }
    }

    // -------------------------------------------------------------------------
    // Aggregate grouped gene prediction files (if present)
    // -------------------------------------------------------------------------
    auto aggregate_gp_file = [&](const std::string& filename) {
        // Only aggregate from lambda dirs that passed the qualifying threshold
        std::vector<LamGP> gq;
        for (auto& ld : qualifying_dirs) {
            fs::path f = ld / filename;
            if (!fs::exists(f)) continue;
            LamGP lam = parse_gp(f);
            if (lam.seq_ids.empty()) continue;
            // Reuse qualifying status: same lambda dirs that passed threshold
            gq.push_back(std::move(lam));
        }
        if (gq.empty()) return;

        // Union of column names
        std::vector<std::string> cols;
        {
            std::unordered_map<std::string, size_t> seen;
            for (auto& lam : gq)
                for (auto& g : lam.gene_names)
                    if (seen.find(g) == seen.end()) {
                        seen[g] = cols.size();
                        cols.push_back(g);
                    }
        }

        size_t Ns = gq[0].seq_ids.size();
        size_t Gs = cols.size();
        size_t Ms = gq.size();

        // Prediction: arithmetic mean
        std::vector<double> pred_mean(Ns, 0.0);
        for (auto& lam : gq)
            for (size_t i = 0; i < Ns; ++i)
                pred_mean[i] += lam.predictions[i] / static_cast<double>(Ms);

        // Build per-model col→index map
        std::vector<std::unordered_map<std::string, size_t>> col_maps(Ms);
        for (size_t mi = 0; mi < Ms; ++mi)
            for (size_t g = 0; g < gq[mi].gene_names.size(); ++g)
                col_maps[mi][gq[mi].gene_names[g]] = g;

        // Median of non-zero values per cell
        std::vector<std::vector<double>> agg(Gs, std::vector<double>(Ns, 0.0));
        std::vector<std::vector<bool>> pres(Gs, std::vector<bool>(Ns, false));
        for (size_t g = 0; g < Gs; ++g) {
            const std::string& cn = cols[g];
            for (size_t i = 0; i < Ns; ++i) {
                std::vector<double> vals;
                for (size_t mi = 0; mi < Ms; ++mi) {
                    auto it = col_maps[mi].find(cn);
                    if (it == col_maps[mi].end()) continue;
                    double v = gq[mi].gene_scores[it->second][i];
                    if (!std::isnan(v)) { pres[g][i] = true; vals.push_back(v); }
                }
                agg[g][i] = pipeline_utils::median_nonzero(vals);
            }
        }

        // Write aggregated file
        fs::path out_file = run_dir / filename;
        {
            pipeline_utils::AtomicOut of(out_file);
            of << std::fixed << std::setprecision(6);
            of << "SeqID\tResponse\tPrediction_mean";
            for (auto& c : cols) of << '\t' << c;
            of << '\n';
            for (size_t i = 0; i < Ns; ++i) {
                of << gq[0].seq_ids[i] << '\t' << gq[0].responses[i] << '\t'
                   << pred_mean[i];
                for (size_t g = 0; g < Gs; ++g) {
                    if (!pres[g][i]) of << "\tNaN";
                    else of << '\t' << agg[g][i];
                }
                of << '\n';
            }
        }
        std::cout << "Aggregated " << filename << " -> " << out_file.string() << "\n";
    };

    aggregate_gp_file("eval_gene_predictions_grouped.txt");
    aggregate_gp_file("eval_gene_predictions_by_gene.txt");

    // -------------------------------------------------------------------------
    // Derive eval.txt from aggregated predictions
    // -------------------------------------------------------------------------
    {
        pipeline_utils::AtomicOut ef(run_dir / "eval.txt");
        ef << std::fixed << std::setprecision(6);
        ef << "SequenceID\tPredictedValue\tTrueValue\n";
        for (size_t i = 0; i < N; ++i)
            ef << ref.seq_ids[i] << '\t' << agg_pred[i] << '\t'
               << ref.responses[i] << '\n';
    }

    // -------------------------------------------------------------------------
    // Derive eval_SPS_SPP.txt
    // -------------------------------------------------------------------------
    {
        std::vector<double> resps_d(ref.responses.begin(), ref.responses.end());
        write_sps_spp_file(run_dir / "eval_SPS_SPP.txt", ref.seq_ids, agg_pred, resps_d);
    }

    // -------------------------------------------------------------------------
    // Generate SVG from aggregated gene_predictions
    // -------------------------------------------------------------------------
    {
        try {
            fs::path svg_out = run_dir / "eval.svg";
            auto gpt = viz::read_gene_predictions(gp_out);
            viz::VizOptions vopt;
            vopt.m_grid = true;
            vopt.gene_limit    = gene_limit;
            vopt.species_limit = species_limit;
            viz::write_svg(gpt, svg_out, vopt);
            std::cout << "Visualization -> " << svg_out.string() << "\n";
        } catch (const std::exception& ve) {
            std::cerr << "Warning: aggregated visualization failed: " << ve.what() << "\n";
        }
    }

    // -------------------------------------------------------------------------
    // HSS: sum of all per-lambda GSS values (not just qualifying)
    // -------------------------------------------------------------------------
    double hss = 0.0;
    for (auto& ldir : lambda_dirs) {
        fs::path gss_file = ldir / "gss.txt";
        if (!fs::exists(gss_file)) continue;
        std::ifstream gf(gss_file);
        std::string gline;
        while (std::getline(gf, gline)) {
            auto tab = gline.find('\t');
            if (tab != std::string::npos)
                hss += std::stod(gline.substr(tab + 1));
        }
    }

    std::cout << run_dir.filename().string() << ": HSS=" << hss << "\n";

    result.hss = hss;
    result.ok  = true;
    return result;
}

} // namespace pipeline
