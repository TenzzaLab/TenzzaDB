// SPDX-License-Identifier: Apache-2.0
// Dictionary-as-integer group-key lifting for low-cardinality VARCHAR columns
// (global VARCHAR_DICT_REF, VARCHAR_DICT_TRANSIENT, and LOCAL_DICT VARCHAR_NATIVE_REF),
// pre-aggregation projection peeling, deferred Top-K tie-break restore, and
// morsel-pipeline yield analysis.
// Strict -std=c++11.
#pragma once

#include "executor/ops_internal.hpp"

#include <cstdint>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

struct LiftedDictKeyRestore {
    bool active;
    DeviceColumn dict_values;
    uint32_t dict_card;

    LiftedDictKeyRestore() : active(false), dict_card(0u) {}
};

struct PreparedDictLiftedAgg {
    bool prepared;
    bool empty_result;
    bool has_base_table;
    DeviceTable base_table;
    std::vector<int32_t> lifted_input_slot_for_key;
    std::vector<LiftedDictKeyRestore> lifted_restore_for_key;

    PreparedDictLiftedAgg()
        : prepared(false), empty_result(false), has_base_table(false) {}
};

// Shared dictionary-code mapping and canonical transient-dict U32 key lifting helpers
// (also referenced across translation units by ops_agg_fused_e3.cpp).
DeviceColumn BuildMappedDictCodesOnGpu(ExecRuntimeState &state, const DeviceColumn &u32_codes,
                                       uint32_t limit_u32, int32_t fallback_val, bool out_i32);

bool LiftCanonicalTransientDictToU32Key(ExecRuntimeState &state, DeviceColumn td,
                                        DeviceColumn &u32_key_out, DeviceColumn &dict_values_out,
                                        uint32_t &dict_card_out, bool &has_restore_out);

// Lifts single-column VARCHAR group-key expressions `f(col)` (and bare low-card dict keys)
// across VARCHAR_DICT_REF, VARCHAR_DICT_TRANSIENT, and LOCAL_DICT VARCHAR_NATIVE_REF into
// canonical U32 keys (or gathered non-VARCHAR keys) with exact collision deduplication and
// SQL NULL / COALESCE preservation.
bool LiftDictGroupKeyFastOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                  const DeviceTable &input, const Expression &ke,
                                  DeviceColumn &key_col_out, DeviceColumn &dict_values_out,
                                  uint32_t &dict_card_out, bool &has_restore_out);
bool AreAllVarcharGroupKeysDictLiftable(ExecRuntimeState &state, const ExecNode &agg_node, const DeviceTable &input,
                                        const std::vector<uint8_t> *has_pre_opt, const std::vector<DeviceColumn> *pre_opt, const std::vector<int32_t> *lifted_opt);

// Peels 0..4 PROJECTION layers below `agg_node` to lift low-cardinality VARCHAR group keys
// directly from compressed resident store columns BEFORE chunked VARCHAR fallback or eager
// projection evaluation. On miss after executing `*base_child`, populates `out.base_table`
// (`out.has_base_table = true`) so the caller reuses it with zero duplicate scan work.
bool PrepareDictLiftedAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                  const GroupedAggExecOptions *override_opts,
                                  const std::vector<const ExecNode *> &peeled_projs,
                                  const ExecNode *base_child, DeviceTable &input_out,
                                  PreparedDictLiftedAgg &out);

// Variant that reuses an already-executed `base_table` (e.g. after LocalDict pre-agg miss).
bool PrepareDictLiftedAggInputOnBase(ExecRuntimeState &state, const ExecNode &agg_node,
                                        const GroupedAggExecOptions *override_opts,
                                        const std::vector<const ExecNode *> &peeled_projs,
                                        DeviceTable &base_table, DeviceTable &input_out,
                                        PreparedDictLiftedAgg &out);

// Restores a U32 dictionary-lifted output group key column back to its exact VARCHAR strings
// (preserving NULL group rows via -1 gather sentinel).
DeviceColumn RestoreLiftedDictKeyColumnOnGpu(ExecRuntimeState &state, DeviceColumn key_u32_col,
                                             const LiftedDictKeyRestore &restore,
                                             uint64_t out_num_groups);

// Applies deferred exact Top-K / LIMIT sorting after dict-lifted VARCHAR keys have been
// restored (required when secondary tie-breaking orders lexicographically on a lifted key).
DeviceTable ApplyDeferredDictTopKOnGpu(ExecRuntimeState &state, DeviceTable out_tbl,
                                       const ExecNode &agg_node,
                                       const GroupedAggExecOptions &eff_opts,
                                       size_t num_keys, size_t num_aggs);

// Returns true iff the morsel aggregate pipeline should yield to `ExecuteAggregateNodeImpl`
// so a low-cardinality store-backed VARCHAR group-key expression runs via Mode F0 bitmask +
// dictionary-as-integer lifting instead of chunked CPU/GPU morsel streaming.
// Always returns false if any high-cardinality / un-lifted wide VARCHAR expression needs
// bounded morsel streaming to stay within VRAM budget.
bool ShouldYieldMorselAggToDictLift(ExecRuntimeState &state, const ExecNode &agg_node,
                                    const std::vector<const ExecNode *> &ops_bottom_up,
                                    const ExecNode &leaf_scan,
                                    const GroupedAggExecOptions *override_opts);

bool EvalIdentityTransientDictOnGpu(const DeviceColumn &src_col, int64_t param0, uint32_t flags, int32_t dev_id, DeviceColumn &dst_out);
bool LiftVNativeToCanonicalTransientDictOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col, uint32_t max_card, DeviceColumn &td_out);

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
