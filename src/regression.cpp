#include "regression.hpp"

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <type_traits>

// These headers have no include guards, so they are included only here.
#include <map>
#include <string>
#include "sg_lasso_logisticr_fp32.hpp"
#include "sg_lasso_logisticr_fp64.hpp"
#include "sg_lasso_leastr_fp32.hpp"
#include "sg_lasso_leastr_fp64.hpp"
#include "overlapping_sg_lasso_leastr_fp32.hpp"
#include "overlapping_sg_lasso_leastr_fp64.hpp"
#include "overlapping_sg_lasso_logisticr_fp32.hpp"
#include "overlapping_sg_lasso_logisticr_fp64.hpp"
#include "ol_sg_lasso_logisticr_fp32.hpp"
#include "ol_sg_lasso_logisticr_fp64.hpp"
#include "ol_sg_lasso_leastr_fp32.hpp"
#include "ol_sg_lasso_leastr_fp64.hpp"
#include "gl_logisticr_fp32.hpp"
#include "gl_logisticr_fp64.hpp"

namespace regression {

// ---- Method alias resolution ------------------------------------------------

std::string resolve_method_alias(const std::string& method, bool* was_alias) {
    static const std::pair<const char*, const char*> aliases[] = {
        {"sg_lasso",    "sg_lasso_logisticr"},
        {"ol_sg_lasso", "ol_sg_lasso_logisticr"},
    };
    for (auto& [old_name, new_name] : aliases) {
        if (method == old_name) {
            if (was_alias) *was_alias = true;
            return new_name;
        }
    }
    if (was_alias) *was_alias = false;
    return method;
}

// ---- Helpers ----------------------------------------------------------------

static std::map<std::string, std::string> slep_opts_from(
    const std::map<std::string, std::string>& params)
{
    std::map<std::string, std::string> opts;
    for (auto& [k, v] : params)
        if (k != "intercept" && k != "field")
            opts[k] = v;
    return opts;
}

static bool intercept_from(const std::map<std::string, std::string>& params)
{
    auto it = params.find("intercept");
    return (it == params.end() || it->second != "false");
}

// ---- Field ------------------------------------------------------------------

bool method_uses_field(const std::string& method)
{
    const std::string m = resolve_method_alias(method);
    return m == "olsg_lasso_logisticr" || m == "olsg_lasso_leastr"
        || m == "ol_sg_lasso_logisticr" || m == "ol_sg_lasso_leastr";
}

Field load_field(const std::string& csv_path)
{
    std::ifstream in(csv_path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Failed to load field file: " + csv_path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    // Entries are separated by commas or line breaks, with optional blanks
    // around each. Every entry must be one number: an empty entry ("3,,5", or a
    // trailing comma) would shift every later index, so it is an error. Each
    // number is truncated, as the solvers did with the double row vector this
    // replaces, so "3" and "3.0" mean column 3.
    Field field;
    auto fail = [&](size_t line, const std::string& why) {
        throw std::runtime_error("Failed to load field file: " + csv_path + " (line "
                                 + std::to_string(line) + ": " + why + ")");
    };
    auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r'; };
    size_t line_no = 0, pos = 0;
    while (pos <= text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        const std::string line = text.substr(pos, eol - pos);
        pos = eol + 1;
        ++line_no;
        if (std::all_of(line.begin(), line.end(), blank)) continue;

        size_t start = 0;
        while (true) {
            size_t comma = line.find(',', start);
            if (comma == std::string::npos) comma = line.size();
            size_t a = start, b = comma;
            while (a < b && blank(line[a]))     ++a;
            while (b > a && blank(line[b - 1])) --b;
            if (a == b) fail(line_no, "empty entry");
            const std::string tok = line.substr(a, b - a);
            const std::string shown = tok.size() > 24 ? tok.substr(0, 24) + "..." : tok;
            char* next = nullptr;
            const double v = std::strtod(tok.c_str(), &next);
            if (next != tok.c_str() + tok.size())
                fail(line_no, "'" + shown + "' is not a number");
            // Range-checked before the cast, which is undefined for NaN and for
            // values int32 cannot hold. Column ranges are checked against the
            // matrix by the solver wrapper.
            if (!(v >= 1.0 && v < 2147483648.0))
                fail(line_no, "'" + shown + "' is not a column number (1 or more)");
            field.push_back(static_cast<int32_t>(v) - 1);
            if (comma == line.size()) break;
            start = comma + 1;
        }
    }
    if (field.empty())
        throw std::runtime_error("Failed to load field file: " + csv_path + " (empty)");
    return field;
}

static Field load_field(const std::map<std::string, std::string>& params)
{
    auto it = params.find("field");
    if (it == params.end())
        throw std::runtime_error(
            "This method requires a 'field' parameter (path to feature-group index CSV)");
    return load_field(it->second);
}

// ---- Wrapper ----------------------------------------------------------------
//
// One wrapper for every solver class. FP64 solvers take double responses; the
// overlapping solvers also take the field. The matrix is passed through as is:
// the caller builds it in the run's precision once, instead of every call
// converting its own copy.

template <class Model, bool FP64, bool UsesField>
class Wrapper final : public RegressionAnalysis {
    std::array<double, 2>  lambda_;
    std::unique_ptr<Model> model_;
public:
    Wrapper(const fm::FeatureMatrix&                  features,
            const arma::frowvec&                      responses,
            const arma::mat&                          alg_table,
            const std::map<std::string, std::string>& params,
            const std::array<double, 2>&              lambda,
            const Field*                              field)
        : lambda_(lambda)
    {
        auto y = [&]() {
            if constexpr (FP64) return arma::conv_to<arma::rowvec>::from(responses);
            else                return arma::frowvec(responses);
        };
        if constexpr (UsesField) {
            Field loaded;
            if (!field) { loaded = load_field(params); field = &loaded; }
            for (int32_t c : *field)
                if (c < 0 || static_cast<uint64_t>(c) >= features.cols())
                    throw std::runtime_error(
                        "field refers to column " + std::to_string(int64_t(c) + 1)
                        + " but the feature matrix has " + std::to_string(features.cols()));
            // Group start and end (1-based) index into the field.
            for (arma::uword g = 0; g < alg_table.n_rows && alg_table.n_cols >= 2; ++g)
                if (alg_table(g, 0) < 1 || alg_table(g, 1) > static_cast<double>(field->size()))
                    throw std::runtime_error(
                        "group " + std::to_string(g + 1) + " spans field entries "
                        + std::to_string(static_cast<int64_t>(alg_table(g, 0))) + "-"
                        + std::to_string(static_cast<int64_t>(alg_table(g, 1)))
                        + " but the field has " + std::to_string(field->size()));
            model_ = std::make_unique<Model>(
                features, y(), alg_table, *field,
                lambda_.data(), slep_opts_from(params), intercept_from(params));
        } else {
            model_ = std::make_unique<Model>(
                features, y(), alg_table,
                lambda_.data(), slep_opts_from(params), intercept_from(params));
        }
    }

    void writeSparseMappedWeightsToStream(std::ofstream& out,
                                          std::ifstream& map_in) override
    {
        model_->writeSparseMappedWeightsToStream(out, map_in);
    }

    arma::vec getParameters() const override {
        if constexpr (FP64) return model_->Parameters();
        else                return arma::conv_to<arma::vec>::from(model_->Parameters());
    }
    double getInterceptValue() const override {
        return model_->InterceptValue();
    }
};

// ---- Factory ----------------------------------------------------------------

std::unique_ptr<RegressionAnalysis> createRegressionAnalysis(
    const std::string&                        method,
    const fm::FeatureMatrix&                  features,
    const arma::frowvec&                      responses,
    const arma::mat&                          alg_table,
    const std::map<std::string, std::string>& params,
    const std::array<double, 2>&              lambda,
    Precision                                 precision,
    const Field*                              field)
{
    const std::string m = resolve_method_alias(method);
    const bool fp64 = (precision == Precision::FP64);

    auto make = [&](auto tag32, auto tag64) -> std::unique_ptr<RegressionAnalysis> {
        using W32 = typename decltype(tag32)::type;
        using W64 = typename decltype(tag64)::type;
        if (fp64) return std::make_unique<W64>(features, responses, alg_table, params, lambda, field);
        return std::make_unique<W32>(features, responses, alg_table, params, lambda, field);
    };
    if (m == "sg_lasso_logisticr")
        return make(std::type_identity<Wrapper<SGLassoLogisticRFP32, false, false>>{},
                    std::type_identity<Wrapper<SGLassoLogisticRFP64, true,  false>>{});
    if (m == "sg_lasso_leastr")
        return make(std::type_identity<Wrapper<SGLassoLeastRFP32, false, false>>{},
                    std::type_identity<Wrapper<SGLassoLeastRFP64, true,  false>>{});
    if (m == "olsg_lasso_leastr")
        return make(std::type_identity<Wrapper<OLSGLassoLeastRFP32, false, true>>{},
                    std::type_identity<Wrapper<OLSGLassoLeastRFP64, true,  true>>{});
    if (m == "olsg_lasso_logisticr")
        return make(std::type_identity<Wrapper<OLSGLassoLogisticRFP32, false, true>>{},
                    std::type_identity<Wrapper<OLSGLassoLogisticRFP64, true,  true>>{});
    if (m == "ol_sg_lasso_logisticr")
        return make(std::type_identity<Wrapper<OLSGLassoLogisticRvFP32, false, true>>{},
                    std::type_identity<Wrapper<OLSGLassoLogisticRvFP64, true,  true>>{});
    if (m == "ol_sg_lasso_leastr")
        return make(std::type_identity<Wrapper<OLSGLassoLeastRvFP32, false, true>>{},
                    std::type_identity<Wrapper<OLSGLassoLeastRvFP64, true,  true>>{});
    if (m == "gl_logisticr")
        return make(std::type_identity<Wrapper<GLLogisticRFP32, false, false>>{},
                    std::type_identity<Wrapper<GLLogisticRFP64, true,  false>>{});
    throw std::runtime_error(
        "Unknown regression method: '" + method +
        "'. Valid: sg_lasso_logisticr, sg_lasso_leastr, olsg_lasso_logisticr, olsg_lasso_leastr, ol_sg_lasso_logisticr, ol_sg_lasso_leastr, gl_logisticr");
}

} // namespace regression
