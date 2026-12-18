#include "vcf_parser.hpp"
#include "numeric_parser.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#ifdef MYESL2_HAVE_ZLIB
#include <zlib.h>
#endif

namespace vcf {

namespace {

namespace fs = std::filesystem;

// Number of fixed VCF columns before the per-sample genotype columns:
// CHROM POS ID REF ALT QUAL FILTER INFO FORMAT
constexpr size_t kFixedColumns = 9;
constexpr size_t kColChrom  = 0;
constexpr size_t kColPos    = 1;
constexpr size_t kColRef    = 3;
constexpr size_t kColAlt    = 4;
constexpr size_t kColFormat = 8;

bool has_gz_suffix(const fs::path& p) {
    std::string s = p.string();
    return s.size() >= 3 && s.compare(s.size() - 3, 3, ".gz") == 0;
}

// Reads lines from a plain or gzip/bgzip-compressed file. zlib's gzopen reads
// uncompressed files transparently, so when zlib is available a single path
// serves both. bgzip output is a multi-member gzip stream, which gzgets also
// handles, so no BGZF-specific code is needed for sequential reading.
class LineReader {
public:
    explicit LineReader(const fs::path& path) {
#ifdef MYESL2_HAVE_ZLIB
        gz_ = gzopen(path.string().c_str(), "rb");
        if (!gz_)
            throw std::runtime_error("Cannot open VCF file: " + path.string());
#else
        if (has_gz_suffix(path))
            throw std::runtime_error(
                "Cannot read compressed VCF '" + path.string() +
                "': this build has no zlib support. Decompress it first "
                "(gunzip/bgzip -d), or rebuild MyESL2 with zlib available.");
        plain_.open(path, std::ios::binary);
        if (!plain_)
            throw std::runtime_error("Cannot open VCF file: " + path.string());
#endif
    }

    ~LineReader() {
#ifdef MYESL2_HAVE_ZLIB
        if (gz_) gzclose(gz_);
#endif
    }

    LineReader(const LineReader&) = delete;
    LineReader& operator=(const LineReader&) = delete;

    // Returns false at end of input. Strips the trailing newline and any CR.
    bool next(std::string& line) {
#ifdef MYESL2_HAVE_ZLIB
        line.clear();
        char buf[65536];
        while (true) {
            if (gzgets(gz_, buf, static_cast<int>(sizeof(buf))) == nullptr)
                return !line.empty();   // trailing line with no final newline
            line.append(buf);
            if (!line.empty() && line.back() == '\n') {
                line.pop_back();
                if (!line.empty() && line.back() == '\r') line.pop_back();
                return true;
            }
            // Line longer than the buffer: keep appending.
        }
#else
        if (!std::getline(plain_, line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return true;
#endif
    }

private:
#ifdef MYESL2_HAVE_ZLIB
    gzFile gz_ = nullptr;
#else
    std::ifstream plain_;
#endif
};

std::vector<std::string_view> split_view(std::string_view s, char delim) {
    std::vector<std::string_view> out;
    size_t start = 0;
    while (true) {
        size_t p = s.find(delim, start);
        if (p == std::string_view::npos) {
            out.push_back(s.substr(start));
            return out;
        }
        out.push_back(s.substr(start, p - start));
        start = p + 1;
    }
}

// As split_view(s, delim)[n], without building the vector; false if s has
// fewer than n + 1 fields.
bool nth_field(std::string_view s, char delim, size_t n, std::string_view& out) {
    size_t start = 0;
    for (; n > 0; --n) {
        size_t p = s.find(delim, start);
        if (p == std::string_view::npos) return false;
        start = p + 1;
    }
    out = s.substr(start, s.find(delim, start) - start);
    return true;
}

// Feature labels are split at their last '_' downstream to recover the allele,
// so an allele string must not contain one. Only symbolic alleles realistically
// can (e.g. <INS:ME:ALU>); the original text is preserved nowhere else, so this
// is a display-level substitution only.
std::string sanitize_allele(std::string_view allele) {
    std::string out(allele);
    std::replace(out.begin(), out.end(), '_', '-');
    return out;
}

// Splits a GT value on '/' and '|' (phasing is irrelevant to dosage) and
// resolves each copy to an allele index. '.' copies are dropped, so a partial
// call like "./1" is treated as a single called copy.
void parse_genotype(std::string_view gt, size_t num_alleles,
                    std::vector<size_t>& called_out) {
    called_out.clear();
    size_t start = 0;
    const size_t n = gt.size();
    for (size_t i = 0; i <= n; ++i) {
        if (i == n || gt[i] == '/' || gt[i] == '|') {
            std::string_view tok = gt.substr(start, i - start);
            start = i + 1;
            if (tok.empty() || tok == ".") continue;   // missing copy
            size_t idx = 0;
            bool numeric = true;
            for (char c : tok) {
                if (c < '0' || c > '9') { numeric = false; break; }
                idx = idx * 10 + static_cast<size_t>(c - '0');
            }
            // Out-of-range indices indicate a malformed record; ignore the copy
            // rather than reading past the allele list.
            if (numeric && idx < num_alleles) called_out.push_back(idx);
        }
    }
}

// Skips '##' meta lines and returns the sample IDs from the '#CHROM' line,
// leaving the reader at the first record.
std::vector<std::string> read_header(LineReader& reader, const fs::path& input) {
    std::vector<std::string> sample_ids;
    std::string line;
    bool saw_chrom_header = false;
    while (reader.next(line)) {
        if (line.empty()) continue;
        if (line.rfind("##", 0) == 0) continue;
        if (line[0] == '#') {
            auto fields = split_view(line, '\t');
            if (fields.size() <= kFixedColumns)
                throw std::runtime_error(
                    "VCF has no genotype columns (sites-only file): " + input.string());
            for (size_t i = kFixedColumns; i < fields.size(); ++i)
                sample_ids.emplace_back(fields[i]);
            saw_chrom_header = true;
            break;
        }
        throw std::runtime_error("VCF data line before the #CHROM header: " + input.string());
    }
    if (!saw_chrom_header)
        throw std::runtime_error("VCF is missing its #CHROM header line: " + input.string());
    if (sample_ids.empty())
        throw std::runtime_error("VCF declares no samples: " + input.string());
    return sample_ids;
}

// Turns VCF records into allele columns. Both passes of vcf_to_vnf() read the
// file through parse(), so they emit the same columns in the same order.
class RecordParser {
public:
    RecordParser(const fs::path& input, size_t num_samples, HetMode het_mode)
        : input_(input), num_samples_(num_samples), het_mode_(het_mode) {}

    // Calls emit(label, column) for each allele column the line yields. column
    // holds one value per sample when with_values is set, and is empty
    // otherwise. seen_sites, when given, rejects a site already seen.
    template <typename Emit>
    void parse(const std::string& line, std::unordered_set<std::string>* seen_sites,
               bool with_values, Emit&& emit)
    {
        if (line.empty() || line[0] == '#') return;

        auto f = split_view(line, '\t');
        if (f.size() < kFixedColumns + num_samples_)
            throw std::runtime_error(
                "VCF record has " + std::to_string(f.size()) + " columns but " +
                std::to_string(kFixedColumns + num_samples_) + " were expected (" +
                std::string(f[kColChrom]) + ":" + std::string(f[kColPos]) + ") in " +
                input_.string());

        // A '.' ALT means no alternate allele is called at this site, so it can
        // carry no genotype variation; skip it rather than emit a constant column.
        if (f[kColAlt] == ".") return;

        std::string site_key = std::string(f[kColChrom]) + ":" + std::string(f[kColPos]);
        if (seen_sites && !seen_sites->insert(site_key).second)
            throw std::runtime_error(
                "VCF contains more than one record for " + site_key + " in " +
                input_.string() +
                ". Multiallelic sites split across records cannot be encoded "
                "unambiguously; merge them first (bcftools norm -m+any).");

        // Allele list: REF followed by each comma-separated ALT.
        std::vector<std::string_view> alleles;
        alleles.push_back(f[kColRef]);
        for (auto a : split_view(f[kColAlt], ',')) alleles.push_back(a);
        const size_t num_alleles = alleles.size();

        // Locate GT within FORMAT by name; it is conventionally first but the
        // spec does not require it.
        size_t gt_idx = std::string_view::npos;
        {
            auto fmt = split_view(f[kColFormat], ':');
            for (size_t i = 0; i < fmt.size(); ++i)
                if (fmt[i] == "GT") { gt_idx = i; break; }
        }
        if (gt_idx == std::string_view::npos) return;   // no genotypes at this site

        carried_.assign(num_alleles, 0);
        if (with_values) {
            if (site_cols_.size() < num_alleles) site_cols_.resize(num_alleles);
            for (size_t a = 0; a < num_alleles; ++a)
                site_cols_[a].assign(num_samples_, 0.0f);
        }

        for (size_t s = 0; s < num_samples_; ++s) {
            std::string_view gt;
            if (!nth_field(f[kFixedColumns + s], ':', gt_idx, gt))
                continue;                                 // truncated => missing
            parse_genotype(gt, num_alleles, called_);
            if (called_.empty()) continue;                // ./. => all-zero, per convention

            site_values_.assign(num_alleles, 0.0f);
            switch (het_mode_) {
                case HetMode::Dosage: {
                    const float denom = static_cast<float>(called_.size());
                    for (size_t idx : called_) site_values_[idx] += 1.0f / denom;
                    break;
                }
                case HetMode::Presence: {
                    for (size_t idx : called_) site_values_[idx] = 1.0f;
                    break;
                }
                case HetMode::AltDominant: {
                    bool any_alt = false;
                    for (size_t idx : called_) if (idx != 0) { any_alt = true; break; }
                    if (any_alt) {
                        // REF stays 0.0; every observed alternate gets full weight.
                        for (size_t idx : called_) if (idx != 0) site_values_[idx] = 1.0f;
                    } else {
                        site_values_[0] = 1.0f;
                    }
                    break;
                }
            }
            for (size_t a = 0; a < num_alleles; ++a) {
                if (site_values_[a] != 0.0f) carried_[a] = 1;
                if (with_values) site_cols_[a][s] = site_values_[a];
            }
        }

        // Emit one column per allele that any sample actually carries. Dropping
        // all-zero columns keeps the cache compact; encode() would filter them
        // out anyway via the min_minor carrier-count test.
        site_allele_labels_.clear();
        for (size_t a = 0; a < num_alleles; ++a) {
            if (!carried_[a]) continue;

            std::string label = site_key + "_" + sanitize_allele(alleles[a]);
            // Guards a malformed ALT list that repeats an allele (e.g. "G,G"),
            // which would otherwise produce duplicate feature labels.
            if (!site_allele_labels_.insert(label).second) continue;

            emit(std::move(label), with_values ? site_cols_[a] : no_values_);
        }
    }

private:
    const fs::path& input_;
    const size_t num_samples_;
    const HetMode het_mode_;
    std::vector<size_t> called_;                  // reused per genotype
    std::vector<float> site_values_;              // reused per (site, sample)
    std::vector<char> carried_;                   // per allele: any sample nonzero
    std::vector<std::vector<float>> site_cols_;   // per allele, per sample
    std::unordered_set<std::string> site_allele_labels_;
    const std::vector<float> no_values_;
};

} // anonymous namespace

bool parse_het_mode(const std::string& name, HetMode& out) {
    if (name == "dosage")       { out = HetMode::Dosage;      return true; }
    if (name == "presence")     { out = HetMode::Presence;    return true; }
    if (name == "alt-dominant") { out = HetMode::AltDominant; return true; }
    return false;
}

const char* het_mode_name(HetMode mode) {
    switch (mode) {
        case HetMode::Presence:    return "presence";
        case HetMode::AltDominant: return "alt-dominant";
        case HetMode::Dosage:      break;
    }
    return "dosage";
}

std::vector<std::string> read_sample_ids(const fs::path& input) {
    std::vector<std::string> ids;
    try {
        LineReader reader(input);
        std::string line;
        while (reader.next(line)) {
            if (line.empty() || line.rfind("##", 0) == 0) continue;
            if (line[0] != '#') break;              // data before header: no samples
            auto fields = split_view(line, '\t');
            for (size_t i = kFixedColumns; i < fields.size(); ++i)
                ids.emplace_back(fields[i]);
            break;
        }
    } catch (...) {
        ids.clear();
    }
    return ids;
}

void vcf_to_vnf(const fs::path& input,
                const fs::path& output,
                const VcfConvertOptions& opts)
{
    // Pass 1 parses every record and keeps only the labels the header needs;
    // pass 2 parses the file again and streams each column to the writer, so
    // the genotype matrix is never held in memory.
    std::vector<std::string> sample_ids;
    std::vector<std::string> labels;
    {
        LineReader reader(input);
        sample_ids = read_header(reader, input);
        RecordParser parser(input, sample_ids.size(), opts.het_mode);
        std::unordered_set<std::string> seen_sites;
        std::string line;
        while (reader.next(line))
            parser.parse(line, &seen_sites, false,
                         [&](std::string&& label, const std::vector<float>&) {
                             labels.push_back(std::move(label));
                         });
    }

    if (labels.empty())
        throw std::runtime_error(
            "No usable variant sites found in " + input.string() +
            " (every site was monomorphic, uncalled, or lacked a GT field).");

    const size_t num_features = labels.size();
    numeric::PnfColumnWriter writer(output, sample_ids, labels,
                                    fs::absolute(input).string(),
                                    het_mode_name(opts.het_mode));
    std::vector<std::string>().swap(labels);

    auto changed = [&](const std::string& what) {
        return std::runtime_error(
            "VCF changed during conversion (" + what + "): " + input.string());
    };

    LineReader reader(input);
    if (read_header(reader, input) != sample_ids)
        throw changed("its samples differ on the second read");
    RecordParser parser(input, sample_ids.size(), opts.het_mode);
    size_t emitted = 0;
    std::string line;
    while (reader.next(line))
        parser.parse(line, nullptr, true,
                     [&](std::string&&, const std::vector<float>& column) {
                         if (emitted == num_features)
                             throw changed("more than " + std::to_string(num_features) +
                                           " allele columns on the second read");
                         writer.add(column);
                         ++emitted;
                     });
    if (emitted != num_features)
        throw changed(std::to_string(emitted) + " of " + std::to_string(num_features) +
                      " allele columns on the second read");
    writer.finish();
}

} // namespace vcf
