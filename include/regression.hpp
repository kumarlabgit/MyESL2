#pragma once

#include "feature_matrix.hpp"

#include <armadillo>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace regression {

enum class Precision { FP32, FP64 };

class RegressionAnalysis {
public:
    virtual ~RegressionAnalysis() = default;
    virtual void writeSparseMappedWeightsToStream(std::ofstream& weights_out,
                                                   std::ifstream& feature_map) = 0;

    // Direct parameter access (avoids file-based weight extraction)
    virtual arma::vec getParameters() const = 0;
    virtual double getInterceptValue() const = 0;
};

// Resolve deprecated method aliases.  Returns the canonical name,
// or the input unchanged if it is not a known alias.
// If an alias was resolved, sets *was_alias = true (when non-null).
std::string resolve_method_alias(const std::string& method,
                                 bool* was_alias = nullptr);

// Factory: creates the appropriate RegressionAnalysis subclass for the given method.
//
// Supported methods:
//   "sg_lasso_logisticr"   - SGLassoLogisticR  (logistic, float/double arithmetic)
//   "sg_lasso_leastr"      - SGLassoLeastR     (least-squares, float/double)
//   "olsg_lasso_logisticr" - OLSGLassoLogisticR(dual-variable overlapping, logistic)
//   "olsg_lasso_leastr"    - OLSGLassoLeastR   (dual-variable overlapping, least-squares)
//   "ol_sg_lasso_logisticr"- OLSGLassoLogisticRv(virtual-expansion overlapping, logistic)
//   "ol_sg_lasso_leastr"   - OLSGLassoLeastRv  (virtual-expansion overlapping, least-squares)
//   "gl_logisticr"         - GLLogisticR       (group lasso, logistic)
//
// Deprecated aliases (auto-resolved with warning):
//   "sg_lasso"    -> "sg_lasso_logisticr"
//   "ol_sg_lasso" -> "ol_sg_lasso_logisticr"
//
// features:  rows=sequences, cols=encoded positions, built in the precision the
//            run asks for (fm::make_dense); one matrix is shared by every call.
//            Cross-validation passes the training rows as their own matrix
//            (FeatureMatrix::subset_rows).
// responses: one value per sequence
// alg_table: 3 x alignments weight/index matrix
// params:    key-value options forwarded to the model as slep_opts; recognised keys:
//              "intercept" = "false"  — disable intercept term (default: true)
//              "field"     = <path>   — CSV file of group indices (overlapping methods),
//                                       read only when `field` below is null
//            all other entries are passed through as slep_opts
// lambda:    {lambda1, lambda2}
// precision: FP32 (default) or FP64
// field:     for the overlapping methods, the column of each expanded coefficient
//            (0-based). Load it once with load_field and share it across calls;
//            null makes every call read params["field"] itself.
using Field = std::vector<int32_t>;

/// Whether `method` (aliases resolved) needs a field.
bool method_uses_field(const std::string& method);

/// Read a field CSV: one row of 1-based column indices, as train and psc write it.
Field load_field(const std::string& csv_path);

std::unique_ptr<RegressionAnalysis> createRegressionAnalysis(
    const std::string&                        method,
    const fm::FeatureMatrix&                  features,
    const arma::frowvec&                      responses,
    const arma::mat&                          alg_table,
    const std::map<std::string, std::string>& params,
    const std::array<double, 2>&              lambda,
    Precision                                 precision = Precision::FP32,
    const Field*                              field = nullptr);

} // namespace regression
