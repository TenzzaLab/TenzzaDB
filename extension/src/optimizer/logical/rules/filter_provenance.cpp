// SPDX-License-Identifier: Apache-2.0
// Logical Rule 7: FilterProvenance
// Wraps `planner/semantic_filter_provenance.{hpp,cpp}` behind the LogicalRule
// interface so it participates in LogicalPassManager telemetry, rule disabling
// (`SET tenzza_disable_rule = 'FilterProvenance'`), and invariant verification.
// Strict -std=c++11.
#include "optimizer/logical/logical_pass_manager.hpp"

#include "planner/semantic_filter_provenance.hpp"

#include "duckdb/planner/logical_operator.hpp"

namespace duckdb {
namespace tenzza {

namespace {

class FilterProvenanceRule : public LogicalRule {
public:
    FilterProvenanceRule(const TenzzaSemanticFilterCapture &capture, bool *rejected_out)
        : capture_(capture), rejected_out_(rejected_out) {}

    const char *Name() const override {
        return "FilterProvenance";
    }

    bool Apply(ClientContext &context, unique_ptr<LogicalOperator> &plan) const override {
        if (rejected_out_ != nullptr) {
            *rejected_out_ = false;
        }
        if (!plan) {
            return false;
        }

        PreserveSemanticFilters(*plan, capture_);

        const bool is_prepared_or_rebound_execute =
            plan->type == LogicalOperatorType::LOGICAL_PREPARE ||
            (plan->type == LogicalOperatorType::LOGICAL_EXECUTE && plan->children.size() == 1u &&
             plan->children[0]);
        if (is_prepared_or_rebound_execute &&
            !VerifyIncompleteSemanticFiltersSurvive(context, plan, capture_)) {
            if (rejected_out_ != nullptr) {
                *rejected_out_ = true;
            }
            return false;
        }

        if (capture_.complete) {
            MarkOptimizerDerivedJoinRangeFilters(*plan, capture_);
        }
        return !capture_.signatures.empty() || capture_.complete;
    }

private:
    const TenzzaSemanticFilterCapture &capture_;
    bool *rejected_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeFilterProvenanceRule(const TenzzaSemanticFilterCapture &capture,
                                                 bool *rejected_out) {
    return make_uniq<FilterProvenanceRule>(capture, rejected_out);
}

} // namespace tenzza
} // namespace duckdb
