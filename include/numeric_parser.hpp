#pragma once

#include "pnf_format.hpp"
#include <filesystem>
#include <string>
#include <vector>

namespace numeric {

/**
 * @brief Parse a whitespace-delimited tabular file and write a .pnf binary cache.
 *
 * Input format:
 *   - First row: column headers (first token ignored as sample-name label)
 *   - Remaining rows: first token = sample/species name, rest = float values
 *
 * @param input  Path to the tabular input file
 * @param output Path to the output .pnf file
 * @throws std::runtime_error on parse or I/O failure
 */
void tabular_to_pnf(
    const std::filesystem::path& input,
    const std::filesystem::path& output);

/**
 * @brief Write a PNF-layout cache file (text metadata header + row-major float payload).
 *
 * Shared by tabular_to_pnf() and the VCF converter (vcf::vcf_to_vnf), which emit
 * the same on-disk layout under different extensions. See pnf_format.hpp.
 *
 * @param output          Destination path (.pnf or .vnf)
 * @param seq_ids         Sample/species names, one per row
 * @param feature_labels  Column labels, one per feature
 * @param row_major_data  seq_ids.size() * feature_labels.size() floats, row-major
 * @param source_path     Absolute path of the originating input file
 * @param het_mode        VCF genotype-encoding mode; omitted from the header when empty
 * @throws std::runtime_error on I/O failure or size mismatch
 */
void write_pnf(
    const std::filesystem::path& output,
    const std::vector<std::string>& seq_ids,
    const std::vector<std::string>& feature_labels,
    const std::vector<float>& row_major_data,
    const std::string& source_path,
    const std::string& het_mode = "");

/**
 * As write_pnf(), from column-major data (columns[j][s]: feature j, sample s).
 * Rows are written one at a time, so no row-major copy of the data is held.
 *
 * @throws std::runtime_error on I/O failure or size mismatch
 */
void write_pnf_columns(
    const std::filesystem::path& output,
    const std::vector<std::string>& seq_ids,
    const std::vector<std::string>& feature_labels,
    const std::vector<std::vector<float>>& columns,
    const std::string& source_path,
    const std::string& het_mode = "");

/**
 * @brief Read PNF metadata without loading float data.
 * @param pnf_path Path to .pnf file
 * @return PNFMetadata populated from the text header
 * @throws std::runtime_error on I/O or parse failure
 */
pnf::PNFMetadata read_pnf_metadata(const std::filesystem::path& pnf_path);

/**
 * @brief Read all float data from a .pnf file.
 * @param pnf_path Path to .pnf file
 * @param meta     Metadata previously read by read_pnf_metadata()
 * @return data[seq_idx][feat_idx]
 * @throws std::runtime_error on I/O failure
 */
std::vector<std::vector<float>> read_pnf_data(
    const std::filesystem::path& pnf_path,
    const pnf::PNFMetadata& meta);

/**
 * @brief Read a .pnf file straight into per-feature columns over the caller's
 *        samples, one file row at a time, so no whole-file buffer is held.
 * @param rows  rows[i] is the file row (sequence index) of sample i, or -1 if
 *              the file lacks it; such samples are 0 in every column.
 * @return columns[feat_idx][sample_idx], equal to read_pnf_data()'s values.
 * @throws std::runtime_error on I/O failure
 */
std::vector<std::vector<float>> read_pnf_columns(
    const std::filesystem::path& pnf_path,
    const pnf::PNFMetadata& meta,
    const std::vector<int>& rows);

} // namespace numeric
