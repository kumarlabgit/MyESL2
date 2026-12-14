#include "encoder.hpp"
#include "fasta_parser.hpp"
#include "packed_matrix.hpp"

#include <armadillo>
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <map>
#include <unordered_map>

namespace encoder {

AlignmentResult encode_pff(
    const std::filesystem::path& pff_path,
    const std::vector<std::string>& hyp_seq_names,
    int min_minor,
    bool drop_major,
    const std::unordered_set<std::string>& dropout_labels,
    bool skip_x)
{
    AlignmentResult result;
    result.stem = pff_path.stem().string();

    auto metadata = fasta::read_pff_metadata(pff_path);

    // Map each PFF sequence ID to its index
    std::unordered_map<std::string, uint32_t> pff_id_to_idx;
    pff_id_to_idx.reserve(metadata.seq_ids.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(metadata.seq_ids.size()); ++i)
        pff_id_to_idx[metadata.seq_ids[i]] = i;

    // seq_mapping[i] = index in PFF for hypothesis sequence i, or -1 if missing
    uint32_t N = static_cast<uint32_t>(hyp_seq_names.size());
    std::vector<int> seq_mapping(N, -1);
    for (uint32_t i = 0; i < N; ++i) {
        auto it = pff_id_to_idx.find(hyp_seq_names[i]);
        if (it != pff_id_to_idx.end())
            seq_mapping[i] = static_cast<int>(it->second);
        else
            result.missing_sequences.push_back(result.stem + "\t" + hyp_seq_names[i]);
    }

    // Read all binary sequence data in one shot
    uint32_t S = metadata.num_sequences;
    uint32_t L = metadata.alignment_length;
    std::vector<char> raw(metadata.get_data_size());
    {
        std::ifstream file(pff_path, std::ios::binary);
        file.seekg(static_cast<std::streamoff>(metadata.data_offset));
        file.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    }

    // Encode each alignment position
    for (uint32_t p = 0; p < L; ++p) {
        // Count alleles among hypothesis sequences, ignoring '-', '?', and optionally 'X'
        std::map<char, int> counts;
        for (uint32_t i = 0; i < N; ++i) {
            if (seq_mapping[i] < 0) continue;
            char c = raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])];
            if (c == '-' || c == '?' || (skip_x && c == 'X')) continue;
            counts[c]++;
        }

        if (counts.size() < 2) continue; // monomorphic or no valid data

        // Major allele = highest count (ties broken by map order, i.e. lowest char)
        char major = std::max_element(counts.begin(), counts.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; })->first;

        // Total non-major, non-indel characters
        int non_major = 0;
        for (const auto& [c, cnt] : counts)
            if (c != major) non_major += cnt;

        if (non_major < min_minor) continue;

        // One column per allele; skip major if drop_major=true (map iteration = sorted by char)
        for (const auto& [allele, cnt] : counts) {
            if (drop_major && allele == major) continue;
            if (cnt < min_minor) continue; // per-allele count filter (matches old project behaviour)

            // Check dropout
            if (!dropout_labels.empty()) {
                std::string lbl = result.stem + "_" + std::to_string(p) + "_" + allele;
                if (dropout_labels.count(lbl)) continue;
            }

            std::vector<uint8_t> col(N, 0);
            for (uint32_t i = 0; i < N; ++i) {
                if (seq_mapping[i] < 0) continue;
                char c = raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])];
                if (c == allele) col[i] = 1;
            }
            result.columns.push_back(std::move(col));
            result.map.push_back({p, allele});
            result.col_is_minor.push_back(allele != major);
        }
    }

    return result;
}

AlignmentResult encode_pff_dlt(
    const std::filesystem::path& pff_path,
    const std::vector<std::string>& hyp_seq_names,
    int min_minor,
    bool drop_major,
    const std::unordered_set<std::string>& dropout_labels,
    bool skip_x)
{
    AlignmentResult result;
    result.stem = pff_path.stem().string();

    auto metadata = fasta::read_pff_metadata(pff_path);

    std::unordered_map<std::string, uint32_t> pff_id_to_idx;
    pff_id_to_idx.reserve(metadata.seq_ids.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(metadata.seq_ids.size()); ++i)
        pff_id_to_idx[metadata.seq_ids[i]] = i;

    uint32_t N = static_cast<uint32_t>(hyp_seq_names.size());
    std::vector<int> seq_mapping(N, -1);
    for (uint32_t i = 0; i < N; ++i) {
        auto it = pff_id_to_idx.find(hyp_seq_names[i]);
        if (it != pff_id_to_idx.end())
            seq_mapping[i] = static_cast<int>(it->second);
        else
            result.missing_sequences.push_back(result.stem + "\t" + hyp_seq_names[i]);
    }

    uint32_t S = metadata.num_sequences;
    uint32_t L = metadata.alignment_length;
    std::vector<char> raw(metadata.get_data_size());
    {
        std::ifstream file(pff_path, std::ios::binary);
        file.seekg(static_cast<std::streamoff>(metadata.data_offset));
        file.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    }

    // Lookup table: characters to skip when counting alleles
    // '-' and '?' are always skipped; 'X' is skipped only for protein/nucleotide datatypes
    std::array<bool, 256> is_skip{};
    is_skip[static_cast<uint8_t>('-')] = true;
    is_skip[static_cast<uint8_t>('?')] = true;
    if (skip_x) is_skip[static_cast<uint8_t>('X')] = true;

    // Per-position working arrays declared outside the loop
    int     counts[256];   // allele occurrence counts
    int8_t  col_idx[256];  // char -> column index, or -1

    for (uint32_t p = 0; p < L; ++p) {
        // Count alleles via direct array — no character equality comparisons
        std::memset(counts, 0, sizeof(counts));
        for (uint32_t i = 0; i < N; ++i) {
            if (seq_mapping[i] < 0) continue;
            auto c = static_cast<uint8_t>(raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])]);
            if (is_skip[c]) continue;
            ++counts[c];
        }

        // Find major allele (highest count; ties broken by lowest ASCII value)
        int     major_count = 0;
        uint8_t major       = 0;
        int     num_alleles = 0;
        for (int c = 0; c < 256; ++c) {
            if (counts[c] == 0) continue;
            ++num_alleles;
            if (counts[c] > major_count) {
                major_count = counts[c];
                major = static_cast<uint8_t>(c);
            }
        }

        if (num_alleles < 2) continue;

        // Total non-major occurrences
        int non_major = 0;
        for (int c = 0; c < 256; ++c)
            if (c != static_cast<int>(major)) non_major += counts[c];

        if (non_major < min_minor) continue;

        // Build col_idx: assign a column index to each allele to include
        std::memset(col_idx, -1, sizeof(col_idx));
        int8_t next_col = 0;
        for (int c = 0; c < 256; ++c) {
            if (counts[c] == 0) continue;
            if (drop_major && c == static_cast<int>(major)) continue;
            if (counts[c] < min_minor) continue; // per-allele count filter (matches old project behaviour)
            // Check dropout
            if (!dropout_labels.empty()) {
                std::string lbl = result.stem + "_" + std::to_string(p) + "_" + static_cast<char>(c);
                if (dropout_labels.count(lbl)) continue;
            }
            col_idx[c] = next_col++;
        }

        int num_cols = static_cast<int>(next_col);
        if (num_cols == 0) continue;

        // Allocate output columns (all zeros)
        std::vector<std::vector<uint8_t>> new_cols(num_cols, std::vector<uint8_t>(N, 0));

        // Single pass over sequences — lookup replaces per-allele equality comparison
        for (uint32_t i = 0; i < N; ++i) {
            if (seq_mapping[i] < 0) continue;
            auto c  = static_cast<uint8_t>(raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])]);
            int8_t ci = col_idx[c];
            if (ci >= 0) new_cols[ci][i] = 1;
        }

        // Append columns and map entries in column-index order
        for (int j = 0; j < num_cols; ++j)
            result.columns.push_back(std::move(new_cols[j]));
        for (int c = 0; c < 256; ++c) {
            if (col_idx[c] >= 0) {
                result.map.push_back({p, static_cast<char>(c)});
                result.col_is_minor.push_back(c != static_cast<int>(major));
            }
        }
    }

    return result;
}

AlignmentResult encode_raw_sequences(
    const std::string& gene_name,
    const std::vector<std::vector<uint8_t>>& sequences,
    int min_minor)
{
    AlignmentResult result;
    result.stem = gene_name;

    if (sequences.empty()) return result;

    uint32_t N = static_cast<uint32_t>(sequences.size());
    uint32_t L = static_cast<uint32_t>(sequences[0].size());

    // Per-position working arrays
    int counts[256];

    for (uint32_t p = 0; p < L; ++p) {
        std::memset(counts, 0, sizeof(counts));
        for (uint32_t i = 0; i < N; ++i)
            ++counts[sequences[i][p]];

        // Collect non-gap residues
        int non_gap_total = 0;
        int max_count = 0;
        int unique_non_gap = 0;
        uint8_t residues[256];
        int n_residues = 0;

        for (int c = 0; c < 256; ++c) {
            if (counts[c] == 0) continue;
            if (c == '-') continue;
            ++unique_non_gap;
            non_gap_total += counts[c];
            if (counts[c] > max_count) max_count = counts[c];
            residues[n_residues++] = static_cast<uint8_t>(c);
        }

        // PSC filtering (matches Rust build_gene_feature_columns)
        if (unique_non_gap < 2) continue;                          // monomorphic
        if (unique_non_gap == non_gap_total) continue;             // all singletons
        if (max_count == non_gap_total - 1) continue;              // one minority singleton
        ++result.var_site_count;

        // min_minor check: total non-major must be >= min_minor
        if (non_gap_total - max_count < min_minor) continue;

        // Sort residues for deterministic column order
        std::sort(residues, residues + n_residues);

        for (int ri = 0; ri < n_residues; ++ri) {
            uint8_t base = residues[ri];
            if (counts[base] < min_minor) continue;

            std::vector<uint8_t> col(N, 0);
            for (uint32_t i = 0; i < N; ++i)
                if (sequences[i][p] == base) col[i] = 1;

            result.columns.push_back(std::move(col));
            result.map.push_back({p, static_cast<char>(base)});
        }
    }

    return result;
}

// ---- Two-pass encoding implementation ----

AlignmentMeta count_pff_columns(
    const std::filesystem::path& pff_path,
    const std::vector<std::string>& hyp_seq_names,
    int min_minor,
    bool drop_major,
    const std::unordered_set<std::string>& dropout_labels,
    bool skip_x,
    bool minor_column,
    bool tiered_minor_col)
{
    AlignmentMeta meta;
    meta.stem = pff_path.stem().string();

    auto metadata = fasta::read_pff_metadata(pff_path);

    std::unordered_map<std::string, uint32_t> pff_id_to_idx;
    pff_id_to_idx.reserve(metadata.seq_ids.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(metadata.seq_ids.size()); ++i)
        pff_id_to_idx[metadata.seq_ids[i]] = i;

    uint32_t N = static_cast<uint32_t>(hyp_seq_names.size());
    std::vector<int> seq_mapping(N, -1);
    for (uint32_t i = 0; i < N; ++i) {
        auto it = pff_id_to_idx.find(hyp_seq_names[i]);
        if (it != pff_id_to_idx.end())
            seq_mapping[i] = static_cast<int>(it->second);
        else
            meta.missing_sequences.push_back(meta.stem + "\t" + hyp_seq_names[i]);
    }

    uint32_t S = metadata.num_sequences;
    uint32_t L = metadata.alignment_length;
    std::vector<char> raw(metadata.get_data_size());
    {
        std::ifstream file(pff_path, std::ios::binary);
        file.seekg(static_cast<std::streamoff>(metadata.data_offset));
        file.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    }

    std::array<bool, 256> is_skip{};
    is_skip[static_cast<uint8_t>('-')] = true;
    is_skip[static_cast<uint8_t>('?')] = true;
    if (skip_x) is_skip[static_cast<uint8_t>('X')] = true;

    int counts[256];
    int8_t col_idx[256];

    for (uint32_t p = 0; p < L; ++p) {
        std::memset(counts, 0, sizeof(counts));
        for (uint32_t i = 0; i < N; ++i) {
            if (seq_mapping[i] < 0) continue;
            auto c = static_cast<uint8_t>(raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])]);
            if (is_skip[c]) continue;
            ++counts[c];
        }

        int major_count = 0;
        uint8_t major = 0;
        int num_alleles = 0;
        int total_nongap = 0;
        for (int c = 0; c < 256; ++c) {
            if (counts[c] == 0) continue;
            ++num_alleles;
            total_nongap += counts[c];
            if (counts[c] > major_count) {
                major_count = counts[c];
                major = static_cast<uint8_t>(c);
            }
        }

        if (num_alleles < 2) continue;

        // Variable-site counting (matches encode_raw_sequences PSC semantics:
        // polymorphic, not all-singletons, not one-minority-singleton).
        // Counted before min_minor filter so it reflects true polymorphism.
        if (num_alleles != total_nongap && major_count != total_nongap - 1)
            ++meta.var_site_count;

        int non_major = 0;
        for (int c = 0; c < 256; ++c)
            if (c != static_cast<int>(major)) non_major += counts[c];

        if (non_major < min_minor) continue;

        std::memset(col_idx, -1, sizeof(col_idx));
        int8_t next_col = 0;
        for (int c = 0; c < 256; ++c) {
            if (counts[c] == 0) continue;
            if (drop_major && c == static_cast<int>(major)) continue;
            if (counts[c] < min_minor) continue;
            if (!dropout_labels.empty()) {
                std::string lbl = meta.stem + "_" + std::to_string(p) + "_" + static_cast<char>(c);
                if (dropout_labels.count(lbl)) continue;
            }
            col_idx[c] = next_col++;
        }

        int num_cols = static_cast<int>(next_col);
        if (num_cols == 0) continue;

        // Record map entries, minor flags, and allele frequencies
        int total_non_gap = 0;
        if (tiered_minor_col) {
            for (int c = 0; c < 256; ++c) total_non_gap += counts[c];
        }
        for (int c = 0; c < 256; ++c) {
            if (col_idx[c] >= 0) {
                meta.map.push_back({p, static_cast<char>(c)});
                bool is_minor = (c != static_cast<int>(major));
                meta.col_is_minor.push_back(is_minor);
                if (tiered_minor_col) {
                    meta.col_allele_freq.push_back(
                        is_minor ? static_cast<float>(counts[c]) / static_cast<float>(total_non_gap)
                                 : 0.0f);
                }
            }
        }
    }

    meta.num_cols = meta.map.size();

    // Determine if this gene will have a minor column
    if (minor_column && meta.num_cols > 0) {
        for (size_t j = 0; j < meta.col_is_minor.size(); ++j) {
            if (meta.col_is_minor[j]) { meta.has_minor_col = true; break; }
        }
    }

    // Determine which tiered minor tiers are active (per-gene)
    if (tiered_minor_col && meta.num_cols > 0) {
        for (size_t tier = 0; tier < NUM_TIERED_MINOR_TIERS; ++tier) {
            for (size_t j = 0; j < meta.col_allele_freq.size(); ++j) {
                if (meta.col_is_minor[j] &&
                    meta.col_allele_freq[j] > TIERED_MINOR_THRESHOLDS[tier]) {
                    meta.tiered_minor_active[tier] = true;
                    ++meta.num_tiered_minor_cols;
                    break;
                }
            }
        }
    }

    return meta;
}


void CellSink::set_one(uint64_t i, uint64_t j) const
{
    if (packed) packed->set(i, j, 1);
    else        (*dense)(i, j) = 1.0f;
}

bool encode_pff_into(
    const CellSink& features,
    uint64_t col_offset,
    const std::filesystem::path& pff_path,
    const std::vector<std::string>& hyp_seq_names,
    int min_minor,
    bool drop_major,
    const std::unordered_set<std::string>& dropout_labels,
    bool skip_x,
    bool has_minor_col,
    std::array<bool, 4> tiered_minor_active)
{
    std::string stem = pff_path.stem().string();

    auto metadata = fasta::read_pff_metadata(pff_path);

    std::unordered_map<std::string, uint32_t> pff_id_to_idx;
    pff_id_to_idx.reserve(metadata.seq_ids.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(metadata.seq_ids.size()); ++i)
        pff_id_to_idx[metadata.seq_ids[i]] = i;

    uint32_t N = static_cast<uint32_t>(hyp_seq_names.size());
    std::vector<int> seq_mapping(N, -1);
    for (uint32_t i = 0; i < N; ++i) {
        auto it = pff_id_to_idx.find(hyp_seq_names[i]);
        if (it != pff_id_to_idx.end())
            seq_mapping[i] = static_cast<int>(it->second);
    }

    uint32_t S = metadata.num_sequences;
    uint32_t L = metadata.alignment_length;
    std::vector<char> raw(metadata.get_data_size());
    {
        std::ifstream file(pff_path, std::ios::binary);
        file.seekg(static_cast<std::streamoff>(metadata.data_offset));
        file.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    }

    std::array<bool, 256> is_skip{};
    is_skip[static_cast<uint8_t>('-')] = true;
    is_skip[static_cast<uint8_t>('?')] = true;
    if (skip_x) is_skip[static_cast<uint8_t>('X')] = true;

    int counts[256];
    int8_t col_idx[256];

    // Track minor column (OR of all minor allele columns)
    std::vector<uint8_t> minor_buf;
    if (has_minor_col) minor_buf.assign(N, 0);

    // Track tiered minor columns (OR of qualifying alleles per tier)
    std::vector<uint8_t> tiered_bufs[NUM_TIERED_MINOR_TIERS];
    for (size_t tier = 0; tier < NUM_TIERED_MINOR_TIERS; ++tier)
        if (tiered_minor_active[tier]) tiered_bufs[tier].assign(N, 0);

    uint64_t cur_col = col_offset;

    for (uint32_t p = 0; p < L; ++p) {
        std::memset(counts, 0, sizeof(counts));
        for (uint32_t i = 0; i < N; ++i) {
            if (seq_mapping[i] < 0) continue;
            auto c = static_cast<uint8_t>(raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])]);
            if (is_skip[c]) continue;
            ++counts[c];
        }

        int major_count = 0;
        uint8_t major = 0;
        int num_alleles = 0;
        for (int c = 0; c < 256; ++c) {
            if (counts[c] == 0) continue;
            ++num_alleles;
            if (counts[c] > major_count) {
                major_count = counts[c];
                major = static_cast<uint8_t>(c);
            }
        }

        if (num_alleles < 2) continue;

        int non_major = 0;
        for (int c = 0; c < 256; ++c)
            if (c != static_cast<int>(major)) non_major += counts[c];

        if (non_major < min_minor) continue;

        std::memset(col_idx, -1, sizeof(col_idx));
        int8_t next_col = 0;
        for (int c = 0; c < 256; ++c) {
            if (counts[c] == 0) continue;
            if (drop_major && c == static_cast<int>(major)) continue;
            if (counts[c] < min_minor) continue;
            if (!dropout_labels.empty()) {
                std::string lbl = stem + "_" + std::to_string(p) + "_" + static_cast<char>(c);
                if (dropout_labels.count(lbl)) continue;
            }
            col_idx[c] = next_col++;
        }

        int num_cols = static_cast<int>(next_col);
        if (num_cols == 0) continue;

        // Encode sequences directly into features matrix
        for (uint32_t i = 0; i < N; ++i) {
            if (seq_mapping[i] < 0) continue;
            auto c = static_cast<uint8_t>(raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])]);
            int8_t ci = col_idx[c];
            if (ci >= 0) features.set_one(i, cur_col + ci);
        }

        // Update minor column buffer (OR across all positions)
        if (has_minor_col) {
            for (int c = 0; c < 256; ++c) {
                if (col_idx[c] >= 0 && c != static_cast<int>(major)) {
                    for (uint32_t i = 0; i < N; ++i) {
                        if (seq_mapping[i] < 0) continue;
                        auto ch = static_cast<uint8_t>(raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])]);
                        if (ch == static_cast<uint8_t>(c)) minor_buf[i] = 1;
                    }
                }
            }
        }

        // Update tiered minor buffers (OR across all positions, per tier)
        {
            bool any_tiered = false;
            for (size_t tier = 0; tier < NUM_TIERED_MINOR_TIERS; ++tier)
                if (tiered_minor_active[tier]) { any_tiered = true; break; }
            if (any_tiered) {
                int total_non_gap = 0;
                for (int c = 0; c < 256; ++c) total_non_gap += counts[c];
                if (total_non_gap > 0) {
                    for (int c = 0; c < 256; ++c) {
                        if (col_idx[c] < 0 || c == static_cast<int>(major)) continue;
                        float freq = static_cast<float>(counts[c]) / static_cast<float>(total_non_gap);
                        for (size_t tier = 0; tier < NUM_TIERED_MINOR_TIERS; ++tier) {
                            if (!tiered_minor_active[tier]) continue;
                            if (freq > TIERED_MINOR_THRESHOLDS[tier]) {
                                for (uint32_t i = 0; i < N; ++i) {
                                    if (seq_mapping[i] < 0) continue;
                                    auto ch = static_cast<uint8_t>(raw[static_cast<size_t>(p) * S + static_cast<uint32_t>(seq_mapping[i])]);
                                    if (ch == static_cast<uint8_t>(c)) tiered_bufs[tier][i] = 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        cur_col += num_cols;
    }

    // Write per-gene minor column
    if (has_minor_col) {
        for (uint32_t i = 0; i < N; ++i)
            if (minor_buf[i]) features.set_one(i, cur_col);
        ++cur_col;
    }

    // Write per-gene tiered minor columns
    for (size_t tier = 0; tier < NUM_TIERED_MINOR_TIERS; ++tier) {
        if (!tiered_minor_active[tier]) continue;
        for (uint32_t i = 0; i < N; ++i)
            if (tiered_bufs[tier][i]) features.set_one(i, cur_col);
        ++cur_col;
    }

    return true;
}

} // namespace encoder
