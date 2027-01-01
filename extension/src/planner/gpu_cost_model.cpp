// SPDX-License-Identifier: Apache-2.0
// Hardware-grounded GPU Cost Model (DeviceProfile HBM/L2/SM/PCIe + generic column/RG stats).
// Drives GPU join reordering, Star-Join ZeroMat detection, SIP pushdown, morsel sizing,
// and VRAM quota estimation for GpuAdmissionGate. Zero table/column/query hardcoding.
// Strict -std=c++11.

#include "planner/gpu_cost_model.hpp"

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/exec_ir.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/operator/logical_window.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

std::atomic<IRuntimeStatsSink *> g_default_runtime_stats_sink(nullptr);

static const uint64_t kMaxCostModelRows = (1ULL << 40);
static const uint64_t kMinDefaultVramBytes = (8ULL << 30);
static const uint64_t kMinDefaultL2Bytes = (4ULL << 20);
static const uint64_t kMinMorselRows = 65536ULL;
static const uint64_t kMaxMorselRows = 4194304ULL;
static const uint64_t kMinPlanVramFloorBytes = (64ULL << 10);

double ClampDouble(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
uint64_t ClampU64(uint64_t v, uint64_t lo, uint64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }
uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a > m - b) ? m : (a + b);
}
uint64_t SaturatingMul(uint64_t a, uint64_t b) {
    const uint64_t m = std::numeric_limits<uint64_t>::max();
    return (a == 0ULL || b == 0ULL) ? 0ULL : ((a > m / b) ? m : (a * b));
}
uint64_t ClampRows(uint64_t rows) { return rows > kMaxCostModelRows ? kMaxCostModelRows : rows; }

double QueryRealHardwareMemBwGbps(int32_t backend_kind, int32_t device_id) {
#if defined(__linux__)
    if (backend_kind == TENZZA_BACKEND_CUDA) {
        void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            typedef int (*InitFn)(unsigned int); typedef int (*DevFn)(int *, int); typedef int (*AttrFn)(int *, int, int);
            InitFn f_init = nullptr; DevFn f_dev = nullptr; AttrFn f_attr = nullptr;
            void *p0 = dlsym(h, "cuInit"), *p1 = dlsym(h, "cuDeviceGet"), *p2 = dlsym(h, "cuDeviceGetAttribute");
            if (p0) std::memcpy(&f_init, &p0, sizeof(f_init));
            if (p1) std::memcpy(&f_dev, &p1, sizeof(f_dev));
            if (p2) std::memcpy(&f_attr, &p2, sizeof(f_attr));
            int dev = 0, clk = 0, bus = 0; double bw = 0.0;
            if (f_init && f_dev && f_attr && f_init(0u) == 0 && f_dev(&dev, device_id) == 0 &&
                f_attr(&clk, 36, dev) == 0 && f_attr(&bus, 37, dev) == 0 && clk > 0 && bus > 0) {
                bw = 2.0 * static_cast<double>(clk) * (static_cast<double>(bus) / 8.0) / 1.0e6;
            }
            dlclose(h); return bw;
        }
    }
#endif
    (void)backend_kind; (void)device_id; return 0.0;
}

void DeriveHardwareBandwidths(GpuHardwareCostProfile &prof) {
    const double vram_gib = static_cast<double>(prof.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double l2_mb = static_cast<double>(prof.l2_cache_bytes) / (1024.0 * 1024.0);
    const double sms = static_cast<double>(prof.sm_count);
    if (prof.unified_memory) {
        prof.est_hbm_bw_gbps = ClampDouble(60.0 + sms * 6.0 + vram_gib * 1.5, 100.0, 800.0);
        prof.est_pcie_bw_gbps = prof.est_hbm_bw_gbps * 0.80;
    } else {
        prof.est_hbm_bw_gbps = ClampDouble(sms * 6.5 + vram_gib * 10.0 + std::sqrt(std::max(1.0, l2_mb)) * 15.0 + 80.0, 150.0, 10000.0);
        prof.est_pcie_bw_gbps = ClampDouble(12.0 + vram_gib * 0.45 + sms * 0.08, 14.0, 64.0);
    }
}

GpuHardwareCostProfile MakeFallbackHardwareProfile(int32_t device_id) {
    GpuHardwareCostProfile prof;
    prof.device_id = device_id;
    prof.backend_kind = TENZZA_BACKEND_UNKNOWN;
    prof.total_vram_bytes = kMinDefaultVramBytes;
    prof.l2_cache_bytes = kMinDefaultL2Bytes;
    prof.sm_count = 32u;
    prof.warp_size = 32u;
    prof.max_shared_mem_bytes = 49152u;
    prof.unified_memory = false;
    DeriveHardwareBandwidths(prof);
    return prof;
}

struct HardwareProfileCache {
    std::mutex mu;
    std::unordered_map<int32_t, GpuHardwareCostProfile> by_device;
};

HardwareProfileCache &GetHardwareProfileCache() {
    static HardwareProfileCache cache;
    return cache;
}

uint32_t EstimateLogicalTypeBytesRecursive(const LogicalType &lt, int depth) {
    if (depth > 6) {
        return 16u;
    }
    switch (lt.id()) {
    case LogicalTypeId::SQLNULL:
        return 1u;
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::UTINYINT:
        return 1u;
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::USMALLINT:
        return 2u;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DATE:
        return 4u;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIME_TZ:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
        return 8u;
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::UUID:
    case LogicalTypeId::INTERVAL:
        return 16u;
    case LogicalTypeId::DECIMAL: {
        const idx_t sz = GetTypeIdSize(lt.InternalType());
        return sz > 0 ? static_cast<uint32_t>(sz) : 8u;
    }
    case LogicalTypeId::VARCHAR:
    case LogicalTypeId::BLOB:
        // Average inline/flat string payload (16B) + offset (4B) + length (4B).
        return 24u;
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP: {
        const uint32_t elem =
            EstimateLogicalTypeBytesRecursive(ListType::GetChildType(lt), depth + 1);
        return 8u + elem * 4u;
    }
    case LogicalTypeId::ARRAY: {
        const uint32_t elem =
            EstimateLogicalTypeBytesRecursive(ArrayType::GetChildType(lt), depth + 1);
        const idx_t cnt = ArrayType::IsAnySize(lt) ? 4u : std::min<idx_t>(ArrayType::GetSize(lt), 64u);
        return static_cast<uint32_t>(std::max<idx_t>(1u, cnt)) * elem;
    }
    case LogicalTypeId::STRUCT: {
        uint32_t sum = 0u;
        const child_list_t<LogicalType> &fields = StructType::GetChildTypes(lt);
        for (size_t i = 0u; i < fields.size(); ++i) {
            sum += EstimateLogicalTypeBytesRecursive(fields[i].second, depth + 1);
        }
        return std::max<uint32_t>(4u, sum);
    }
    default: {
        const idx_t sz = GetTypeIdSize(lt.InternalType());
        return sz > 0 ? static_cast<uint32_t>(sz) : 8u;
    }
    }
}

uint32_t EstimateTypesRowBytes(const vector<LogicalType> &types) {
    if (types.empty()) {
        return 4u;
    }
    uint64_t total = 0ULL;
    for (size_t i = 0u; i < types.size(); ++i) {
        total += static_cast<uint64_t>(EstimateLogicalTypeBytesRecursive(types[i], 0));
    }
    // Include validity bitmask overhead (ceil(num_cols / 8) bytes/row).
    total += static_cast<uint64_t>((types.size() + 7u) / 8u);
    return static_cast<uint32_t>(ClampU64(total, 4ULL, 65536ULL));
}

bool IsStarJoinStageKind(const ExecNode &node) {
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty() ||
        node.join_predicate != nullptr) {
        return false;
    }
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const ExpressionType cmp = node.join_conditions[i].comparison;
        if (cmp != ExpressionType::COMPARE_EQUAL &&
            cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return false;
        }
    }
    switch (node.join_type) {
    case JoinType::INNER:
    case JoinType::SEMI:
    case JoinType::RIGHT_SEMI:
    case JoinType::ANTI:
    case JoinType::RIGHT_ANTI:
    case JoinType::LEFT:
    case JoinType::RIGHT:
    case JoinType::MARK:
        return true;
    default:
        return false;
    }
}

bool IsSipEligibleJoin(const ExecNode &node) {
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty()) {
        return false;
    }
    if (node.join_type != JoinType::INNER && node.join_type != JoinType::SEMI &&
        node.join_type != JoinType::RIGHT_SEMI && node.join_type != JoinType::ANTI &&
        node.join_type != JoinType::RIGHT_ANTI) {
        return false;
    }
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const ExpressionType cmp = node.join_conditions[i].comparison;
        if (cmp == ExpressionType::COMPARE_EQUAL ||
            cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return true;
        }
    }
    return false;
}

struct ExecWalkResult {
    double est_ms;
    uint64_t peak_vram;
    uint64_t live_out;
    uint64_t rows_out;
    uint64_t max_rows;
    uint32_t max_row_bytes;
    bool prefer_zeromat_star;
    bool prefer_sip_pushdown;

    ExecWalkResult()
        : est_ms(0.0),
          peak_vram(0ULL),
          live_out(0ULL),
          rows_out(0ULL),
          max_rows(0ULL),
          max_row_bytes(4u),
          prefer_zeromat_star(false),
          prefer_sip_pushdown(false) {}
};

uint64_t InferExecScanRows(const ExecNode &node) {
    if (node.kind == ExecNodeKind::EMPTY_RESULT) {
        return 0ULL;
    }
    if (node.kind == ExecNodeKind::DUMMY_SCAN) {
        return 1ULL;
    }
    if (node.kind == ExecNodeKind::CHUNK_GET) {
        return node.inline_collection ? static_cast<uint64_t>(node.inline_collection->Count()) : 1ULL;
    }
    if (node.kind == ExecNodeKind::EXPRESSION_GET) {
        return static_cast<uint64_t>(node.expression_rows.size());
    }
    if (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL) {
        return ClampRows(node.estimated_cardinality);
    }
    if (node.kind == ExecNodeKind::SEQ_SCAN && node.bind_data) {
        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(node.bind_data.get());
        if (tz) {
            return ClampRows(tz->total_rows());
        }
    }
    return 65536ULL;
}

uint64_t InferExecNodeRowsQuick(const ExecNode &node, int depth) {
    if (depth > 32) {
        return 65536ULL;
    }
    if (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL) {
        return ClampRows(node.estimated_cardinality);
    }
    switch (node.kind) {
    case ExecNodeKind::SEQ_SCAN:
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
    case ExecNodeKind::CHUNK_GET:
    case ExecNodeKind::DUMMY_SCAN:
    case ExecNodeKind::EMPTY_RESULT:
    case ExecNodeKind::EXPRESSION_GET:
        return InferExecScanRows(node);
    case ExecNodeKind::AGGREGATE:
        if (node.groups.empty() && !node.has_grouping_sets) {
            return 1ULL;
        }
        return node.children.empty() || !node.children[0]
                   ? 1024ULL
                   : std::max<uint64_t>(1ULL, InferExecNodeRowsQuick(*node.children[0], depth + 1) / 8ULL);
    case ExecNodeKind::LIMIT:
    case ExecNodeKind::TOP_N: {
        const uint64_t child_rows =
            (node.children.empty() || !node.children[0])
                ? 0ULL
                : InferExecNodeRowsQuick(*node.children[0], depth + 1);
        if (node.has_limit && node.limit_val >= 0) {
            return std::min<uint64_t>(child_rows, static_cast<uint64_t>(node.limit_val));
        }
        return child_rows;
    }
    case ExecNodeKind::FILTER: {
        const uint64_t child_rows =
            (node.children.empty() || !node.children[0])
                ? 0ULL
                : InferExecNodeRowsQuick(*node.children[0], depth + 1);
        return std::max<uint64_t>(1ULL, child_rows / 4ULL);
    }
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::CROSS_PRODUCT: {
        if (node.children.size() < 2u || !node.children[0] || !node.children[1]) {
            return 1024ULL;
        }
        const uint64_t l = InferExecNodeRowsQuick(*node.children[0], depth + 1);
        const uint64_t r = InferExecNodeRowsQuick(*node.children[1], depth + 1);
        return std::max<uint64_t>(l, r);
    }
    case ExecNodeKind::SET_OP: {
        if (node.children.size() < 2u || !node.children[0] || !node.children[1]) {
            return 1024ULL;
        }
        return ClampRows(SaturatingAdd(InferExecNodeRowsQuick(*node.children[0], depth + 1),
                                       InferExecNodeRowsQuick(*node.children[1], depth + 1)));
    }
    default:
        return (node.children.empty() || !node.children[0])
                   ? 1024ULL
                   : InferExecNodeRowsQuick(*node.children[0], depth + 1);
    }
}

uint64_t PackCostBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

bool CollectCostExprBindingsRec(const Expression &expr,
                                const std::vector<const ExecNode *> &peeled_projs,
                                size_t proj_idx,
                                std::unordered_set<uint64_t> &bindings_out,
                                int depth) {
    if (depth > 32) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t p = proj_idx; p < peeled_projs.size(); ++p) {
            const ExecNode *pn = peeled_projs[p];
            if (!pn) {
                continue;
            }
            for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
                if (pn->output_bindings[i] == cr.binding) {
                    if (!pn->expressions[i]) {
                        return false;
                    }
                    return CollectCostExprBindingsRec(*pn->expressions[i], peeled_projs, p + 1u,
                                                      bindings_out, depth + 1);
                }
            }
        }
        bindings_out.insert(PackCostBindingKey(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF ||
        cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !CollectCostExprBindingsRec(child, peeled_projs, proj_idx, bindings_out,
                                              depth + 1)) {
            ok = false;
        }
    });
    return ok;
}

bool CheckExecStarZeroMatCandidate(const GpuHardwareCostProfile &hw, const ExecNode &agg_node) {
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0] || agg_node.has_grouping_sets || agg_node.has_extended_aggs ||
        agg_node.has_agg_filters) {
        return false;
    }
    std::vector<const ExecNode *> peeled_projs;
    const ExecNode *cur = agg_node.children[0].get();
    for (int hop = 0; hop < 4 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                      cur->children.size() == 1u && cur->children[0];
         ++hop) {
        peeled_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || !IsStarJoinStageKind(*cur)) {
        return false;
    }

    uint32_t dim_joins = 0u;
    uint64_t total_build_rows = 0ULL;
    const ExecNode *probe_leaf = nullptr;
    std::unordered_set<uint64_t> build_bindings;
    uint64_t dim_domain_bound = 1ULL;
    bool dim_domain_valid = true;

    while (cur != nullptr && dim_joins < 8u && IsStarJoinStageKind(*cur)) {
        const ExecNode *lhs = cur->children[0].get();
        const ExecNode *rhs = cur->children[1].get();
        const uint64_t l_rows = InferExecNodeRowsQuick(*lhs, 0);
        const uint64_t r_rows = InferExecNodeRowsQuick(*rhs, 0);

        bool build_is_left = cur->phys_plan.swap_join_sides;
        if (!build_is_left) {
            if (cur->join_type == JoinType::RIGHT_SEMI || cur->join_type == JoinType::RIGHT_ANTI ||
                cur->join_type == JoinType::RIGHT) {
                build_is_left = true;
            } else if (cur->join_type == JoinType::INNER) {
                const bool lhs_is_join = IsStarJoinStageKind(*lhs);
                const bool rhs_is_join = IsStarJoinStageKind(*rhs);
                if (rhs_is_join && !lhs_is_join) {
                    build_is_left = true;
                } else if (!lhs_is_join && !rhs_is_join && l_rows < r_rows) {
                    build_is_left = true;
                }
            }
        }

        const ExecNode *build_child = build_is_left ? lhs : rhs;
        const ExecNode *probe_child = build_is_left ? rhs : lhs;
        const uint64_t stage_build_rows = build_is_left ? l_rows : r_rows;
        const uint64_t stage_probe_rows = build_is_left ? r_rows : l_rows;
        if (stage_build_rows > stage_probe_rows) {
            return false;
        }
        for (size_t i = 0u; i < build_child->output_bindings.size(); ++i) {
            build_bindings.insert(PackCostBindingKey(build_child->output_bindings[i]));
        }
        if (stage_build_rows == 0ULL) {
            dim_domain_valid = false;
        } else if (dim_domain_valid) {
            const uint64_t cap_b = std::min<uint64_t>(stage_build_rows, 1048576ULL);
            if (dim_domain_bound > 1048576ULL / std::max<uint64_t>(1ULL, cap_b)) {
                dim_domain_valid = false;
            } else {
                dim_domain_bound *= cap_b;
            }
        }
        total_build_rows = SaturatingAdd(total_build_rows, stage_build_rows);
        ++dim_joins;
        probe_leaf = probe_child;

        const ExecNode *next = probe_child;
        while (next != nullptr && next->kind == ExecNodeKind::PROJECTION &&
               next->children.size() == 1u && next->children[0]) {
            peeled_projs.push_back(next);
            next = next->children[0].get();
        }
        cur = next;
    }

    if (dim_joins == 0u || probe_leaf == nullptr) {
        return false;
    }
    const uint64_t probe_rows = InferExecNodeRowsQuick(*probe_leaf, 0);

    StarZeroMatCostInput zm;
    zm.probe_rows = probe_rows;
    zm.total_build_rows = total_build_rows;
    zm.est_join_out_rows =
        (!agg_node.children.empty() && agg_node.children[0])
            ? InferExecNodeRowsQuick(*agg_node.children[0], 0)
            : 0ULL;
    zm.num_dimension_joins = dim_joins;
    zm.num_group_keys = static_cast<uint32_t>(agg_node.groups.size());
    zm.num_aggs = std::max<uint32_t>(1u, static_cast<uint32_t>(agg_node.expressions.size()));

    uint32_t key_bytes = 0u;
    bool all_dim = !agg_node.groups.empty();
    for (size_t g = 0u; g < agg_node.groups.size(); ++g) {
        if (!agg_node.groups[g]) {
            all_dim = false;
            continue;
        }
        const LogicalType &gt = agg_node.groups[g]->return_type;
        if (gt.id() == LogicalTypeId::VARCHAR || gt.id() == LogicalTypeId::BLOB) {
            zm.has_varchar_group_key = true;
            key_bytes += 24u;
        } else {
            key_bytes += 8u;
        }
        if (all_dim) {
            std::unordered_set<uint64_t> refs;
            if (!CollectCostExprBindingsRec(*agg_node.groups[g], peeled_projs, 0u, refs, 0)) {
                all_dim = false;
            } else {
                for (std::unordered_set<uint64_t>::const_iterator it = refs.begin();
                     it != refs.end(); ++it) {
                    if (build_bindings.count(*it) == 0u) {
                        all_dim = false;
                        break;
                    }
                }
            }
        }
    }
    zm.agg_slot_bytes = std::max<uint32_t>(8u, key_bytes) + zm.num_aggs * 16u;
    zm.all_keys_bounded_by_dim = all_dim;
    zm.ndv_is_verified =
        (agg_node.est_stats.populated && agg_node.est_stats.from_runtime_aqe) ||
        (all_dim && dim_domain_valid);
    if (!agg_node.groups.empty()) {
        uint64_t ndv = 0ULL;
        if (agg_node.est_stats.populated && agg_node.est_stats.est_ndv > 0ULL) {
            ndv = agg_node.est_stats.est_ndv;
        } else if (agg_node.has_estimated_cardinality && agg_node.estimated_cardinality > 0ULL) {
            ndv = agg_node.estimated_cardinality;
        } else {
            ndv = std::max<uint64_t>(1ULL, probe_rows / 8ULL);
        }
        if (all_dim && dim_domain_valid &&
            !(agg_node.est_stats.populated && agg_node.est_stats.from_runtime_aqe)) {
            ndv = std::min<uint64_t>(ndv, dim_domain_bound);
        }
        zm.est_ndv = ndv;
    }
    return EvaluateStarZeroMatBenefit(hw, zm);
}

bool IsUnfilteredBaseScanCostNode(const ExecNode *node) {
    const ExecNode *cur = node;
    for (int hop = 0; hop < 4 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            const bool has_tf =
                (cur->table_filters != nullptr && !cur->table_filters->filters.empty()) ||
                (cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN &&
                 cur->direct_storage.table_filters != nullptr &&
                 !cur->direct_storage.table_filters->filters.empty());
            return !has_tf && cur->expressions.empty();
        }
        if (cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u &&
            cur->children[0]) {
            cur = cur->children[0].get();
            continue;
        }
        return false;
    }
    return false;
}

ExecWalkResult WalkExecTreeCost(const ExecNode &node, const GpuHardwareCostProfile &hw, int depth) {
    ExecWalkResult res;
    if (depth > 128) {
        return res;
    }
    const double hbm_bytes_per_ms = std::max(50.0, hw.est_hbm_bw_gbps) * 1.0e6;
    const uint32_t out_row_bytes = EstimateTypesRowBytes(node.output_types);
    const bool is_rowid_lookup =
        node.kind == ExecNodeKind::COMPARISON_JOIN &&
        node.phys_plan.join_dispatch == JoinDispatchKind::RowIdPointLookup &&
        node.children.size() == 2u && node.children[0] && node.children[1] &&
        node.phys_plan.row_id_lookup.probe_side <= 1u;
    bool rowid_point_fetch_only = false;
    res.max_row_bytes = is_rowid_lookup ? 0u : out_row_bytes;

    std::vector<ExecWalkResult> child_res(node.children.size());
    if (is_rowid_lookup) {
        const size_t probe_idx = static_cast<size_t>(node.phys_plan.row_id_lookup.probe_side);
        const size_t build_idx = 1u - probe_idx;
        child_res[build_idx] = WalkExecTreeCost(*node.children[build_idx], hw, depth + 1);
        if (child_res[build_idx].rows_out <= 65536ULL) {
            rowid_point_fetch_only = true;
            const ExecNode &probe_child = *node.children[probe_idx];
            uint32_t probe_w = EstimateTypesRowBytes(probe_child.output_types);
            if (node.phys_plan.row_id_lookup.projected && !probe_child.children.empty() &&
                probe_child.children[0]) {
                probe_w = std::max<uint32_t>(
                    probe_w, EstimateTypesRowBytes(probe_child.children[0]->output_types));
            }
            const uint64_t fetch_bytes =
                SaturatingMul(child_res[build_idx].rows_out, static_cast<uint64_t>(probe_w));
            child_res[probe_idx].rows_out = child_res[build_idx].rows_out;
            child_res[probe_idx].max_rows = child_res[build_idx].rows_out;
            child_res[probe_idx].max_row_bytes = 0u;
            child_res[probe_idx].live_out = fetch_bytes;
            child_res[probe_idx].peak_vram = fetch_bytes;
        } else {
            res.max_row_bytes = out_row_bytes;
            child_res[probe_idx] = WalkExecTreeCost(*node.children[probe_idx], hw, depth + 1);
        }
    } else {
        for (size_t i = 0u; i < node.children.size(); ++i) {
            if (node.children[i]) {
                child_res[i] = WalkExecTreeCost(*node.children[i], hw, depth + 1);
            }
        }
    }

    for (size_t i = 0u; i < child_res.size(); ++i) {
        res.est_ms += child_res[i].est_ms;
        res.max_rows = std::max<uint64_t>(res.max_rows, child_res[i].max_rows);
        res.max_row_bytes = std::max<uint32_t>(res.max_row_bytes, child_res[i].max_row_bytes);
        res.prefer_zeromat_star = res.prefer_zeromat_star || child_res[i].prefer_zeromat_star;
        res.prefer_sip_pushdown = res.prefer_sip_pushdown || child_res[i].prefer_sip_pushdown;
    }
    if (rowid_point_fetch_only && res.max_row_bytes < 8u) {
        res.max_row_bytes = 8u;
    }

    switch (node.kind) {
    case ExecNodeKind::EMPTY_RESULT:
        res.rows_out = 0ULL;
        res.live_out = 0ULL;
        res.peak_vram = 0ULL;
        res.est_ms = 0.01;
        return res;

    case ExecNodeKind::SEQ_SCAN:
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
    case ExecNodeKind::CHUNK_GET:
    case ExecNodeKind::DUMMY_SCAN:
    case ExecNodeKind::EXPRESSION_GET: {
        const uint64_t rows = InferExecScanRows(node);
        const uint64_t out_bytes = SaturatingMul(rows, static_cast<uint64_t>(out_row_bytes));
        const uint64_t scratch =
            (node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) ? (out_bytes / 4ULL) : (out_bytes / 8ULL);
        res.rows_out = rows;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows);
        res.live_out = out_bytes;
        res.peak_vram = SaturatingAdd(out_bytes, scratch);
        res.est_ms += 0.05 + static_cast<double>(res.peak_vram) / hbm_bytes_per_ms;
        return res;
    }

    case ExecNodeKind::FILTER: {
        const ExecWalkResult &ch = child_res.empty() ? ExecWalkResult() : child_res[0];
        const uint64_t est_rows = (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL)
                                      ? ClampRows(node.estimated_cardinality)
                                      : std::max<uint64_t>(1ULL, ch.rows_out / 4ULL);
        const uint64_t rows_out = std::min<uint64_t>(est_rows, ch.rows_out);
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t mask_and_ids =
            SaturatingAdd((ch.rows_out + 7ULL) / 8ULL, SaturatingMul(ch.rows_out, 4ULL));
        const uint64_t op_work = SaturatingAdd(SaturatingAdd(ch.live_out, mask_and_ids), out_bytes);
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, op_work);
        res.est_ms += 0.04 + static_cast<double>(SaturatingAdd(ch.live_out, out_bytes)) / hbm_bytes_per_ms;
        return res;
    }

    case ExecNodeKind::PROJECTION: {
        const ExecWalkResult &ch = child_res.empty() ? ExecWalkResult() : child_res[0];
        const uint64_t rows_out = (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL)
                                      ? ClampRows(node.estimated_cardinality)
                                      : ch.rows_out;
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t op_work = SaturatingAdd(ch.live_out, out_bytes);
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, op_work);
        res.est_ms += 0.03 + static_cast<double>(out_bytes) / hbm_bytes_per_ms;
        return res;
    }

    case ExecNodeKind::AGGREGATE: {
        const ExecWalkResult &ch = child_res.empty() ? ExecWalkResult() : child_res[0];
        const bool ungrouped = node.groups.empty() && !node.has_grouping_sets;
        uint64_t rows_out = 1ULL;
        if (!ungrouped) {
            if (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL) {
                rows_out = ClampRows(node.estimated_cardinality);
            } else {
                rows_out = std::max<uint64_t>(1ULL, ch.rows_out / 8ULL);
            }
            if (ch.rows_out > 0ULL && !node.has_grouping_sets) {
                rows_out = std::min<uint64_t>(rows_out, ch.rows_out);
            }
        }
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        uint64_t ht_bytes = 4096ULL;
        if (!ungrouped) {
            const uint64_t num_keys = std::max<uint64_t>(1ULL, static_cast<uint64_t>(node.groups.size()));
            const uint64_t num_aggs =
                std::max<uint64_t>(1ULL, static_cast<uint64_t>(node.expressions.size()));
            const uint64_t slot_bytes = 32ULL + num_keys * 8ULL + num_aggs * 16ULL;
            ht_bytes = SaturatingMul(rows_out, slot_bytes);
            if (node.has_grouping_sets && node.grouping_sets.size() > 1u) {
                ht_bytes = SaturatingMul(ht_bytes, static_cast<uint64_t>(node.grouping_sets.size()));
            }
            if (rows_out > 65536ULL) {
                // Account for radix-partition / sort-agg scratch buffers.
                ht_bytes = SaturatingAdd(ht_bytes, SaturatingMul(ch.rows_out, 12ULL));
            }
        }
        const uint64_t op_work = SaturatingAdd(SaturatingAdd(ch.live_out, ht_bytes), out_bytes);
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, op_work);
        res.est_ms += 0.06 + static_cast<double>(SaturatingAdd(ch.live_out, ht_bytes)) / hbm_bytes_per_ms;
        if (CheckExecStarZeroMatCandidate(hw, node)) {
            res.prefer_zeromat_star = true;
        }
        return res;
    }

    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN: {
        const ExecWalkResult &lhs = child_res.size() > 0u ? child_res[0] : ExecWalkResult();
        const ExecWalkResult &rhs = child_res.size() > 1u ? child_res[1] : ExecWalkResult();
        const uint32_t l_width =
            node.children.size() > 0u && node.children[0]
                ? EstimateTypesRowBytes(node.children[0]->output_types)
                : 8u;
        const uint32_t r_width =
            node.children.size() > 1u && node.children[1]
                ? EstimateTypesRowBytes(node.children[1]->output_types)
                : 8u;
        const uint32_t n_keys =
            std::max<uint32_t>(1u, static_cast<uint32_t>(node.join_conditions.size()));

        uint64_t build_rows = rhs.rows_out;
        uint64_t probe_rows = lhs.rows_out;
        uint32_t build_w = r_width;
        uint32_t probe_w = l_width;
        size_t build_idx = 1u;
        if (rowid_point_fetch_only) {
            const size_t probe_idx = static_cast<size_t>(node.phys_plan.row_id_lookup.probe_side);
            build_idx = 1u - probe_idx;
            build_rows = child_res[build_idx].rows_out;
            probe_rows = child_res[probe_idx].rows_out;
            build_w = (build_idx == 0u) ? l_width : r_width;
            probe_w = (probe_idx == 0u) ? l_width : r_width;
        } else if (node.join_type == JoinType::RIGHT || node.join_type == JoinType::RIGHT_SEMI ||
            node.join_type == JoinType::RIGHT_ANTI) {
            build_idx = 0u;
            build_rows = lhs.rows_out;
            probe_rows = rhs.rows_out;
            build_w = l_width;
            probe_w = r_width;
        } else if (node.join_type == JoinType::INNER && lhs.rows_out < rhs.rows_out) {
            build_idx = 0u;
            build_rows = lhs.rows_out;
            probe_rows = rhs.rows_out;
            build_w = l_width;
            probe_w = r_width;
        }

        const uint64_t rows_out = (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL)
                                      ? ClampRows(node.estimated_cardinality)
                                      : std::max<uint64_t>(lhs.rows_out, rhs.rows_out);
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t ht_bytes =
            SaturatingMul(build_rows, 32ULL + static_cast<uint64_t>(n_keys) * 8ULL);
        const uint64_t match_ids_bytes = SaturatingMul(rows_out, 8ULL);
        const uint64_t inputs_live = SaturatingAdd(lhs.live_out, rhs.live_out);
        const uint64_t op_work =
            SaturatingAdd(SaturatingAdd(inputs_live, ht_bytes),
                          SaturatingAdd(match_ids_bytes, out_bytes));

        const uint64_t peak_children =
            std::max<uint64_t>(lhs.peak_vram, SaturatingAdd(lhs.live_out, rhs.peak_vram));
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(peak_children, op_work);
        res.est_ms += EstimateGpuHashJoinCostMs(hw, build_rows, probe_rows, build_w, probe_w, n_keys);
        const ExecNode *build_child =
            (build_idx < node.children.size()) ? node.children[build_idx].get() : nullptr;
        const bool build_is_filtered = !IsUnfilteredBaseScanCostNode(build_child);
        if (IsSipEligibleJoin(node) &&
            EvaluateSipPushdownBenefit(hw, build_rows, probe_rows, build_is_filtered)) {
            res.prefer_sip_pushdown = true;
        }
        return res;
    }

    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::TOP_N: {
        const ExecWalkResult &ch = child_res.empty() ? ExecWalkResult() : child_res[0];
        uint64_t rows_out = ch.rows_out;
        if (node.kind == ExecNodeKind::TOP_N && node.has_limit && node.limit_val >= 0) {
            rows_out = std::min<uint64_t>(rows_out, static_cast<uint64_t>(node.limit_val));
        }
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t n_ord = std::max<uint64_t>(1ULL, static_cast<uint64_t>(node.orders.size()));
        const uint64_t sort_scratch = SaturatingMul(ch.rows_out, 16ULL + n_ord * 8ULL);
        const uint64_t op_work = SaturatingAdd(SaturatingAdd(ch.live_out, sort_scratch), out_bytes);
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, op_work);
        const double log_n = std::log2(std::max(2.0, static_cast<double>(ch.rows_out)));
        res.est_ms += 0.06 + (static_cast<double>(sort_scratch) * (1.0 + 0.12 * log_n)) / hbm_bytes_per_ms;
        return res;
    }

    case ExecNodeKind::LIMIT: {
        const ExecWalkResult &ch = child_res.empty() ? ExecWalkResult() : child_res[0];
        uint64_t rows_out = ch.rows_out;
        if (node.has_limit && node.limit_val >= 0) {
            rows_out = std::min<uint64_t>(rows_out, static_cast<uint64_t>(node.limit_val));
        }
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, SaturatingAdd(ch.live_out, out_bytes));
        res.est_ms += 0.02 + static_cast<double>(out_bytes) / hbm_bytes_per_ms;
        return res;
    }

    case ExecNodeKind::WINDOW: {
        const ExecWalkResult &ch = child_res.empty() ? ExecWalkResult() : child_res[0];
        const uint64_t rows_out = ch.rows_out;
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t win_scratch = SaturatingMul(ch.rows_out, 24ULL);
        const uint64_t op_work = SaturatingAdd(SaturatingAdd(ch.live_out, win_scratch), out_bytes);
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, op_work);
        res.est_ms += 0.08 + static_cast<double>(SaturatingAdd(win_scratch, out_bytes)) / hbm_bytes_per_ms;
        return res;
    }

    case ExecNodeKind::DISTINCT: {
        const ExecWalkResult &ch = child_res.empty() ? ExecWalkResult() : child_res[0];
        const uint64_t rows_out = (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL)
                                      ? std::min<uint64_t>(ClampRows(node.estimated_cardinality), ch.rows_out)
                                      : std::max<uint64_t>(1ULL, ch.rows_out / 2ULL);
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t ht_bytes =
            SaturatingMul(rows_out, 32ULL + static_cast<uint64_t>(out_row_bytes));
        const uint64_t op_work = SaturatingAdd(SaturatingAdd(ch.live_out, ht_bytes), out_bytes);
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, op_work);
        res.est_ms += 0.06 + static_cast<double>(SaturatingAdd(ch.live_out, ht_bytes)) / hbm_bytes_per_ms;
        return res;
    }

    case ExecNodeKind::SET_OP: {
        const ExecWalkResult &lhs = child_res.size() > 0u ? child_res[0] : ExecWalkResult();
        const ExecWalkResult &rhs = child_res.size() > 1u ? child_res[1] : ExecWalkResult();
        const uint64_t total_in = ClampRows(SaturatingAdd(lhs.rows_out, rhs.rows_out));
        const uint64_t rows_out = (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL)
                                      ? ClampRows(node.estimated_cardinality)
                                      : total_in;
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t dedup_scratch = node.setop_all ? 0ULL : SaturatingMul(total_in, 32ULL);
        const uint64_t inputs_live = SaturatingAdd(lhs.live_out, rhs.live_out);
        const uint64_t op_work =
            SaturatingAdd(SaturatingAdd(inputs_live, dedup_scratch), out_bytes);
        const uint64_t peak_children =
            std::max<uint64_t>(lhs.peak_vram, SaturatingAdd(lhs.live_out, rhs.peak_vram));
        res.rows_out = rows_out;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows_out);
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(peak_children, op_work);
        res.est_ms += 0.05 + static_cast<double>(SaturatingAdd(dedup_scratch, out_bytes)) / hbm_bytes_per_ms;
        return res;
    }

    case ExecNodeKind::MATERIALIZED_CTE: {
        const ExecWalkResult &body = child_res.size() > 0u ? child_res[0] : ExecWalkResult();
        const ExecWalkResult &consumer = child_res.size() > 1u ? child_res[1] : ExecWalkResult();
        res.rows_out = consumer.rows_out;
        res.live_out = consumer.live_out;
        res.peak_vram =
            std::max<uint64_t>(body.peak_vram, SaturatingAdd(body.live_out, consumer.peak_vram));
        return res;
    }

    case ExecNodeKind::DELIM_GET:
    case ExecNodeKind::CTE_REF:
    default: {
        const uint64_t rows = (node.has_estimated_cardinality && node.estimated_cardinality > 0ULL)
                                  ? ClampRows(node.estimated_cardinality)
                                  : 1024ULL;
        const uint64_t out_bytes = SaturatingMul(rows, static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows;
        res.max_rows = std::max<uint64_t>(res.max_rows, rows);
        res.live_out = out_bytes;
        res.peak_vram = out_bytes;
        res.est_ms += 0.02;
        return res;
    }
    }
}

struct LogicalVramWalk {
    uint64_t peak_vram;
    uint64_t live_out;
    uint64_t rows_out;

    LogicalVramWalk() : peak_vram(0ULL), live_out(0ULL), rows_out(0ULL) {}
};

uint32_t EstimateLogicalOpRowBytes(const LogicalOperator &op) {
    if (!op.types.empty()) {
        return EstimateTypesRowBytes(op.types);
    }
    if (!op.expressions.empty()) {
        return static_cast<uint32_t>(
            ClampU64(static_cast<uint64_t>(op.expressions.size()) * 8ULL, 4ULL, 65536ULL));
    }
    if (!op.children.empty() && op.children[0]) {
        return EstimateLogicalOpRowBytes(*op.children[0]);
    }
    return 16u;
}

uint64_t InferLogicalGetRows(const LogicalGet &get) {
    if (get.has_estimated_cardinality && get.estimated_cardinality > 0u) {
        return ClampRows(static_cast<uint64_t>(get.estimated_cardinality));
    }
    if (get.bind_data) {
        std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(get.bind_data.get());
        if (tz) {
            return ClampRows(tz->total_rows());
        }
    }
    return 65536ULL;
}

LogicalVramWalk WalkLogicalPlanVram(const LogicalOperator &op, int depth) {
    LogicalVramWalk res;
    if (depth > 128) {
        return res;
    }

    const uint32_t out_row_bytes = EstimateLogicalOpRowBytes(op);
    std::vector<LogicalVramWalk> child_res;
    child_res.reserve(op.children.size());
    for (size_t i = 0u; i < op.children.size(); ++i) {
        if (op.children[i]) {
            child_res.push_back(WalkLogicalPlanVram(*op.children[i], depth + 1));
        } else {
            child_res.push_back(LogicalVramWalk());
        }
    }

    switch (op.type) {
    case LogicalOperatorType::LOGICAL_EMPTY_RESULT:
        return res;

    case LogicalOperatorType::LOGICAL_DUMMY_SCAN:
        res.rows_out = 1ULL;
        res.live_out = out_row_bytes;
        res.peak_vram = out_row_bytes;
        return res;

    case LogicalOperatorType::LOGICAL_CHUNK_GET: {
        const LogicalColumnDataGet &cget = op.Cast<LogicalColumnDataGet>();
        const uint64_t rows = cget.collection ? static_cast<uint64_t>(cget.collection->Count()) : 1ULL;
        const uint64_t out_bytes = SaturatingMul(rows, static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows;
        res.live_out = out_bytes;
        res.peak_vram = out_bytes;
        return res;
    }

    case LogicalOperatorType::LOGICAL_EXPRESSION_GET: {
        const LogicalExpressionGet &eget = op.Cast<LogicalExpressionGet>();
        const uint64_t rows = static_cast<uint64_t>(eget.expressions.size());
        const uint64_t out_bytes = SaturatingMul(rows, static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows;
        res.live_out = out_bytes;
        res.peak_vram = out_bytes;
        return res;
    }

    case LogicalOperatorType::LOGICAL_GET: {
        const uint64_t rows = InferLogicalGetRows(op.Cast<LogicalGet>());
        const uint64_t out_bytes = SaturatingMul(rows, static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows;
        res.live_out = out_bytes;
        res.peak_vram = SaturatingAdd(out_bytes, out_bytes / 8ULL);
        return res;
    }

    case LogicalOperatorType::LOGICAL_FILTER: {
        const LogicalVramWalk &ch = child_res.empty() ? LogicalVramWalk() : child_res[0];
        const uint64_t rows_out = (op.has_estimated_cardinality && op.estimated_cardinality > 0u)
                                      ? std::min<uint64_t>(ClampRows(op.estimated_cardinality), ch.rows_out)
                                      : std::max<uint64_t>(1ULL, ch.rows_out / 4ULL);
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t scratch =
            SaturatingAdd((ch.rows_out + 7ULL) / 8ULL, SaturatingMul(ch.rows_out, 4ULL));
        res.rows_out = rows_out;
        res.live_out = out_bytes;
        res.peak_vram =
            std::max<uint64_t>(ch.peak_vram, SaturatingAdd(SaturatingAdd(ch.live_out, scratch), out_bytes));
        return res;
    }

    case LogicalOperatorType::LOGICAL_PROJECTION: {
        const LogicalVramWalk &ch = child_res.empty() ? LogicalVramWalk() : child_res[0];
        const uint64_t rows_out = (op.has_estimated_cardinality && op.estimated_cardinality > 0u)
                                      ? ClampRows(op.estimated_cardinality)
                                      : ch.rows_out;
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows_out;
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, SaturatingAdd(ch.live_out, out_bytes));
        return res;
    }

    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        const LogicalVramWalk &ch = child_res.empty() ? LogicalVramWalk() : child_res[0];
        const bool ungrouped = agg.groups.empty() && agg.grouping_sets.size() <= 1u;
        uint64_t rows_out = 1ULL;
        if (!ungrouped) {
            rows_out = (op.has_estimated_cardinality && op.estimated_cardinality > 0u)
                           ? ClampRows(op.estimated_cardinality)
                           : std::max<uint64_t>(1ULL, ch.rows_out / 8ULL);
            if (ch.rows_out > 0ULL && agg.grouping_sets.size() <= 1u) {
                rows_out = std::min<uint64_t>(rows_out, ch.rows_out);
            }
        }
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        uint64_t ht_bytes = 4096ULL;
        if (!ungrouped) {
            const uint64_t n_keys = std::max<uint64_t>(1ULL, static_cast<uint64_t>(agg.groups.size()));
            const uint64_t n_aggs = std::max<uint64_t>(1ULL, static_cast<uint64_t>(agg.expressions.size()));
            ht_bytes = SaturatingMul(rows_out, 32ULL + n_keys * 8ULL + n_aggs * 16ULL);
            if (agg.grouping_sets.size() > 1u) {
                ht_bytes = SaturatingMul(ht_bytes, static_cast<uint64_t>(agg.grouping_sets.size()));
            }
            if (rows_out > 65536ULL) {
                ht_bytes = SaturatingAdd(ht_bytes, SaturatingMul(ch.rows_out, 12ULL));
            }
        }
        res.rows_out = rows_out;
        res.live_out = out_bytes;
        res.peak_vram =
            std::max<uint64_t>(ch.peak_vram, SaturatingAdd(SaturatingAdd(ch.live_out, ht_bytes), out_bytes));
        return res;
    }

    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
        const LogicalVramWalk &lhs = child_res.size() > 0u ? child_res[0] : LogicalVramWalk();
        const LogicalVramWalk &rhs = child_res.size() > 1u ? child_res[1] : LogicalVramWalk();
        uint64_t build_rows = std::min<uint64_t>(lhs.rows_out, rhs.rows_out);
        uint32_t n_keys = 1u;
        if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
            op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
            const LogicalComparisonJoin &join = static_cast<const LogicalComparisonJoin &>(op);
            n_keys = std::max<uint32_t>(1u, static_cast<uint32_t>(join.conditions.size()));
            if (join.join_type == JoinType::LEFT || join.join_type == JoinType::SEMI ||
                join.join_type == JoinType::ANTI || join.join_type == JoinType::MARK) {
                build_rows = rhs.rows_out;
            } else if (join.join_type == JoinType::RIGHT || join.join_type == JoinType::RIGHT_SEMI ||
                       join.join_type == JoinType::RIGHT_ANTI) {
                build_rows = lhs.rows_out;
            }
        }
        const uint64_t rows_out = (op.has_estimated_cardinality && op.estimated_cardinality > 0u)
                                      ? ClampRows(op.estimated_cardinality)
                                      : std::max<uint64_t>(lhs.rows_out, rhs.rows_out);
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t ht_bytes =
            SaturatingMul(build_rows, 32ULL + static_cast<uint64_t>(n_keys) * 8ULL);
        const uint64_t match_ids = SaturatingMul(rows_out, 8ULL);
        const uint64_t op_work =
            SaturatingAdd(SaturatingAdd(SaturatingAdd(lhs.live_out, rhs.live_out), ht_bytes),
                          SaturatingAdd(match_ids, out_bytes));
        const uint64_t child_peak =
            std::max<uint64_t>(lhs.peak_vram, SaturatingAdd(lhs.live_out, rhs.peak_vram));
        res.rows_out = rows_out;
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(child_peak, op_work);
        return res;
    }

    case LogicalOperatorType::LOGICAL_ORDER_BY:
    case LogicalOperatorType::LOGICAL_TOP_N: {
        const LogicalVramWalk &ch = child_res.empty() ? LogicalVramWalk() : child_res[0];
        uint64_t rows_out = ch.rows_out;
        uint64_t n_ord = 1ULL;
        if (op.type == LogicalOperatorType::LOGICAL_TOP_N) {
            const LogicalTopN &tn = op.Cast<LogicalTopN>();
            rows_out = std::min<uint64_t>(rows_out, static_cast<uint64_t>(tn.limit));
            n_ord = std::max<uint64_t>(1ULL, static_cast<uint64_t>(tn.orders.size()));
        } else {
            const LogicalOrder &ord = op.Cast<LogicalOrder>();
            n_ord = std::max<uint64_t>(1ULL, static_cast<uint64_t>(ord.orders.size()));
        }
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t scratch = SaturatingMul(ch.rows_out, 16ULL + n_ord * 8ULL);
        res.rows_out = rows_out;
        res.live_out = out_bytes;
        res.peak_vram =
            std::max<uint64_t>(ch.peak_vram, SaturatingAdd(SaturatingAdd(ch.live_out, scratch), out_bytes));
        return res;
    }

    case LogicalOperatorType::LOGICAL_LIMIT: {
        const LogicalLimit &lim = op.Cast<LogicalLimit>();
        const LogicalVramWalk &ch = child_res.empty() ? LogicalVramWalk() : child_res[0];
        uint64_t rows_out = ch.rows_out;
        if (lim.limit_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            rows_out = std::min<uint64_t>(rows_out, static_cast<uint64_t>(lim.limit_val.GetConstantValue()));
        }
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows_out;
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(ch.peak_vram, SaturatingAdd(ch.live_out, out_bytes));
        return res;
    }

    case LogicalOperatorType::LOGICAL_WINDOW: {
        const LogicalVramWalk &ch = child_res.empty() ? LogicalVramWalk() : child_res[0];
        const uint64_t out_bytes = SaturatingMul(ch.rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t scratch = SaturatingMul(ch.rows_out, 24ULL);
        res.rows_out = ch.rows_out;
        res.live_out = out_bytes;
        res.peak_vram =
            std::max<uint64_t>(ch.peak_vram, SaturatingAdd(SaturatingAdd(ch.live_out, scratch), out_bytes));
        return res;
    }

    case LogicalOperatorType::LOGICAL_DISTINCT: {
        const LogicalVramWalk &ch = child_res.empty() ? LogicalVramWalk() : child_res[0];
        const uint64_t rows_out = (op.has_estimated_cardinality && op.estimated_cardinality > 0u)
                                      ? std::min<uint64_t>(ClampRows(op.estimated_cardinality), ch.rows_out)
                                      : std::max<uint64_t>(1ULL, ch.rows_out / 2ULL);
        const uint64_t out_bytes = SaturatingMul(rows_out, static_cast<uint64_t>(out_row_bytes));
        const uint64_t ht_bytes =
            SaturatingMul(rows_out, 32ULL + static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows_out;
        res.live_out = out_bytes;
        res.peak_vram =
            std::max<uint64_t>(ch.peak_vram, SaturatingAdd(SaturatingAdd(ch.live_out, ht_bytes), out_bytes));
        return res;
    }

    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT: {
        const LogicalSetOperation &setop = op.Cast<LogicalSetOperation>();
        const LogicalVramWalk &lhs = child_res.size() > 0u ? child_res[0] : LogicalVramWalk();
        const LogicalVramWalk &rhs = child_res.size() > 1u ? child_res[1] : LogicalVramWalk();
        const uint64_t total_in = ClampRows(SaturatingAdd(lhs.rows_out, rhs.rows_out));
        const uint64_t out_bytes = SaturatingMul(total_in, static_cast<uint64_t>(out_row_bytes));
        const uint64_t dedup = setop.setop_all ? 0ULL : SaturatingMul(total_in, 32ULL);
        const uint64_t op_work =
            SaturatingAdd(SaturatingAdd(SaturatingAdd(lhs.live_out, rhs.live_out), dedup), out_bytes);
        const uint64_t child_peak =
            std::max<uint64_t>(lhs.peak_vram, SaturatingAdd(lhs.live_out, rhs.peak_vram));
        res.rows_out = total_in;
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(child_peak, op_work);
        return res;
    }

    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
        const LogicalVramWalk &body = child_res.size() > 0u ? child_res[0] : LogicalVramWalk();
        const LogicalVramWalk &consumer = child_res.size() > 1u ? child_res[1] : LogicalVramWalk();
        res.rows_out = consumer.rows_out;
        res.live_out = consumer.live_out;
        res.peak_vram =
            std::max<uint64_t>(body.peak_vram, SaturatingAdd(body.live_out, consumer.peak_vram));
        return res;
    }

    default: {
        uint64_t sum_live = 0ULL;
        uint64_t max_peak = 0ULL;
        uint64_t rows = (op.has_estimated_cardinality && op.estimated_cardinality > 0u)
                            ? ClampRows(op.estimated_cardinality)
                            : 0ULL;
        for (size_t i = 0u; i < child_res.size(); ++i) {
            max_peak = std::max<uint64_t>(max_peak, SaturatingAdd(sum_live, child_res[i].peak_vram));
            sum_live = SaturatingAdd(sum_live, child_res[i].live_out);
            if (rows == 0ULL) {
                rows = child_res[i].rows_out;
            }
        }
        const uint64_t out_bytes = SaturatingMul(rows, static_cast<uint64_t>(out_row_bytes));
        res.rows_out = rows;
        res.live_out = out_bytes;
        res.peak_vram = std::max<uint64_t>(max_peak, SaturatingAdd(sum_live, out_bytes));
        return res;
    }
    }
}

} // namespace

GpuHardwareCostProfile QueryGpuHardwareCostProfile(int32_t device_id) {
    const int32_t dev = (device_id < 0) ? 0 : device_id;
    HardwareProfileCache &cache = GetHardwareProfileCache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        std::unordered_map<int32_t, GpuHardwareCostProfile>::const_iterator it =
            cache.by_device.find(dev);
        if (it != cache.by_device.end()) {
            return it->second;
        }
    }

    const bool engine_loaded =
        NativeEngineBackend::IsFastScanReadyNow() || NativeEngineBackend::IsEngineLoadedNow() ||
        IsPrimitivesEngineLoadedNow() || IsAnalyticalEngineLoadedNow();
    if (!engine_loaded) {
        return MakeFallbackHardwareProfile(dev);
    }

    TenzzaDeviceInfo dev_info;
    std::memset(&dev_info, 0, sizeof(dev_info));
    if (!NativeEngineBackend::QueryDeviceInfo(dev, dev_info)) {
        return MakeFallbackHardwareProfile(dev);
    }

    GpuHardwareCostProfile prof;
    prof.device_id = dev;
    prof.backend_kind = dev_info.backend_kind;
    prof.total_vram_bytes = dev_info.total_vram_bytes;
    prof.l2_cache_bytes = dev_info.l2_cache_bytes;
    prof.sm_count = dev_info.multiprocessor_count;
    prof.warp_size = dev_info.warp_size;
    prof.max_shared_mem_bytes = dev_info.max_shared_mem_per_block;
    prof.unified_memory = (dev_info.unified_memory != 0u);

    if (prof.total_vram_bytes == 0ULL && IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.device_vram_stats != nullptr) {
            uint64_t free_b = 0ULL;
            uint64_t total_b = 0ULL;
            if (papi.device_vram_stats(&free_b, &total_b) == 0 && total_b > 0ULL) {
                prof.total_vram_bytes = total_b;
            }
        }
    }

    if (prof.total_vram_bytes == 0ULL) {
        prof.total_vram_bytes = kMinDefaultVramBytes;
    }
    if (prof.l2_cache_bytes == 0ULL) {
        prof.l2_cache_bytes = kMinDefaultL2Bytes;
    }
    if (prof.sm_count == 0u) {
        prof.sm_count = 32u;
    }
    if (prof.warp_size == 0u) {
        prof.warp_size = 32u;
    }
    if (prof.max_shared_mem_bytes == 0u) {
        prof.max_shared_mem_bytes = 49152u;
    }
    DeriveHardwareBandwidths(prof);
    const double real_bw = QueryRealHardwareMemBwGbps(prof.backend_kind, dev);
    if (real_bw > 10.0) prof.est_hbm_bw_gbps = real_bw;

    {
        std::lock_guard<std::mutex> lk(cache.mu);
        cache.by_device[dev] = prof;
    }
    return prof;
}

double EstimateGpuHashJoinCostMs(const GpuHardwareCostProfile &hw,
                                 uint64_t build_rows,
                                 uint64_t probe_rows,
                                 uint32_t build_row_bytes,
                                 uint32_t probe_row_bytes,
                                 uint32_t num_join_keys) {
    if (build_rows == 0ULL || probe_rows == 0ULL) {
        return 0.02;
    }
    const double hbm_bytes_per_ms = std::max(50.0, hw.est_hbm_bw_gbps) * 1.0e6;
    const double l2_bytes = static_cast<double>(
        hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes);
    const double smem_bytes = static_cast<double>(
        hw.max_shared_mem_bytes > 0u ? hw.max_shared_mem_bytes : 49152u);
    const double sms = static_cast<double>(hw.sm_count > 0u ? hw.sm_count : 32u);

    const double key_bytes = static_cast<double>(std::max<uint32_t>(1u, num_join_keys)) * 8.0;
    const double b_width = static_cast<double>(std::max<uint32_t>(4u, build_row_bytes));
    const double p_width = static_cast<double>(std::max<uint32_t>(4u, probe_row_bytes));
    const double b_rows = static_cast<double>(ClampRows(build_rows));
    const double p_rows = static_cast<double>(ClampRows(probe_rows));

    // Hash table working set: 16B open-address/chained slot at 50% load factor + key storage.
    const double ht_bytes = b_rows * (32.0 + key_bytes);
    const double l2_budget = l2_bytes * 0.75;

    // Build phase: hash key read + atomic hash-table insertion + build payload residency.
    double build_random_penalty = 1.15;
    if (ht_bytes > l2_budget) {
        const double spill_frac = 1.0 - (l2_budget / ht_bytes);
        build_random_penalty = 1.15 + 1.85 * spill_frac;
    }
    const double build_traffic = ht_bytes * build_random_penalty + b_rows * b_width * 0.50;
    const double build_ms = build_traffic / hbm_bytes_per_ms;

    // Probe phase: SMEM broadcast tier, L2-resident tier, or HBM random-probe tier.
    double probe_lookup_bytes_per_row = 8.0;
    if (build_rows <= 4096ULL && ht_bytes <= smem_bytes * 2.0) {
        probe_lookup_bytes_per_row = 2.0;
    } else if (ht_bytes <= l2_budget) {
        probe_lookup_bytes_per_row = 8.0;
    } else {
        const double l2_hit_ratio = ClampDouble(l2_budget / ht_bytes, 0.0, 1.0);
        // Uncoalesced HBM probe pulls wider cachelines when missing L2.
        probe_lookup_bytes_per_row = l2_hit_ratio * 8.0 + (1.0 - l2_hit_ratio) * 64.0;
    }
    const double probe_traffic =
        p_rows * (key_bytes + probe_lookup_bytes_per_row + p_width * 0.25);
    const double probe_ms = probe_traffic / hbm_bytes_per_ms;

    // Kernel launch + compute scheduling overhead scaled by SM count.
    const double compute_ms = 0.05 + ((b_rows + p_rows) / (sms * 1.0e6)) * 0.15;
    return build_ms + probe_ms + compute_ms;
}

bool ShouldSwapJoinBuildSideForGpu(const GpuHardwareCostProfile &hw,
                                   uint64_t left_rows,
                                   uint64_t right_rows,
                                   uint32_t left_row_bytes,
                                   uint32_t right_row_bytes,
                                   uint32_t num_join_keys) {
    if (left_rows == 0ULL || right_rows == 0ULL) {
        return false;
    }
    // Current layout: left = probe, right = build.
    const double cost_current = EstimateGpuHashJoinCostMs(
        hw, right_rows, left_rows, right_row_bytes, left_row_bytes, num_join_keys);
    // Swapped layout: left = build, right = probe.
    const double cost_swapped = EstimateGpuHashJoinCostMs(
        hw, left_rows, right_rows, left_row_bytes, right_row_bytes, num_join_keys);
    return cost_swapped < cost_current * 0.92;
}

bool EvaluateStarZeroMatBenefit(const GpuHardwareCostProfile &hw,
                                const StarZeroMatCostInput &in) {
    if (in.num_dimension_joins == 0u || in.num_dimension_joins > 8u || in.probe_rows < 4096ULL ||
        in.total_build_rows == 0ULL) {
        return false;
    }
    const uint64_t vram =
        hw.total_vram_bytes > 0ULL ? hw.total_vram_bytes : kMinDefaultVramBytes;
    const uint64_t l2 =
        hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes;

    const uint64_t build_ht_bytes = SaturatingMul(ClampRows(in.total_build_rows), 40ULL);
    if (build_ht_bytes > vram / 3ULL) {
        return false;
    }

    const double p_rows = static_cast<double>(ClampRows(in.probe_rows));
    // Eliminating intermediate join row-ID + payload materialization saves ~24 B/row per stage.
    const double saved_bytes = p_rows * static_cast<double>(in.num_dimension_joins) * 24.0;

    // Ungrouped (nk == 0): block-level SMEM/register tree reduction -> zero group hash table.
    if (in.num_group_keys == 0u) {
        const bool partitioned_zeromat =
            ShouldUsePartitionedZeroMatJoin(hw, in.total_build_rows, 40u, in.probe_rows);
        const double l2_pressure_overhead =
            partitioned_zeromat
                ? static_cast<double>(build_ht_bytes) * 0.12
                : ((build_ht_bytes > SaturatingMul(l2, 4ULL))
                       ? static_cast<double>(build_ht_bytes) * 0.25
                       : 0.0);
        // Deep multi-stage chained probe (>= 3 stages) pays heavy per-probe-row register pressure
        // instead of compacting after selective stage 1.
        const double multi_stage_overhead =
            (in.num_dimension_joins >= 3u)
                ? p_rows * static_cast<double>(in.num_dimension_joins - 2u) * 24.0
                : 0.0;
        return saved_bytes > (l2_pressure_overhead + multi_stage_overhead);
    }

    // Grouped StarJoin ZeroMat: fail closed whenever group cardinality is unverified and
    // not provably bounded by dimension build sides (never gamble on fact-table NDV!).
    if (!in.all_keys_bounded_by_dim && !in.ndv_is_verified) {
        return false;
    }
    // Inline ZeroMat has no dict-lifting and performs multi-table random-HBM string comparisons
    // inside the join probe loop; materialized Join + dedicated GpuAggSink is strictly faster.
    if (in.has_varchar_group_key) {
        return false;
    }
    // Partitioned ZeroMat partitions only on the join key, NOT the group key (all partitions still
    // contend on a single unpartitioned global agg hash table), so require L2-resident build.
    if (build_ht_bytes > (l2 / 2ULL) || in.total_build_rows >= in.probe_rows) {
        return false;
    }

    const uint32_t na = std::max<uint32_t>(1u, in.num_aggs);
    const uint64_t eff_ndv = std::max<uint64_t>(1ULL, ClampRows(in.est_ndv));
    const uint32_t eff_slot = std::max<uint32_t>(32u, in.agg_slot_bytes);
    const uint64_t ht_slot_bytes = 48ULL + static_cast<uint64_t>(eff_slot);
    // Open-address 50% load factor global hash table working set.
    const uint64_t agg_ht_bytes = SaturatingMul(SaturatingMul(eff_ndv, 2ULL), ht_slot_bytes);
    const uint64_t l2_half = std::max<uint64_t>(1ULL, l2 / 2ULL);

    // Fail closed to Materialized Join + Radix-Partitioned Agg (A5) when unpartitioned inline
    // group table exceeds L2/2 or exceeds the small-NDV regime where ZeroMat SMEM pre-agg works.
    if (agg_ht_bytes > l2_half ||
        ShouldUseL2RadixAgg(hw, eff_ndv, static_cast<uint32_t>(ht_slot_bytes)) ||
        eff_ndv > 16384ULL) {
        return false;
    }

    // Materialized Join + Dedicated Agg only materializes surviving join rows (`est_join_out_rows`),
    // NOT rejected probe rows. When selective dimension filters discard most probe rows, saved
    // materialization bytes scale with `saved_mat_rows`, while multi-stage `join_chained_probe`
    // (`S >= 2`) still pays fused register-pressure overhead across all `in.probe_rows`.
    const uint64_t saved_mat_rows =
        (in.est_join_out_rows > 0ULL && in.est_join_out_rows < in.probe_rows)
            ? in.est_join_out_rows
            : in.probe_rows;
    const double m_rows = static_cast<double>(ClampRows(saved_mat_rows));
    const double grouped_saved_bytes =
        m_rows * (24.0 + 16.0 * static_cast<double>(in.num_dimension_joins - 1u));

    // Explicitly model ZeroMatBlockPreAgg SMEM cache miss rate (<= 128 slots in 8 KiB SMEM),
    // multi-stage chained probe overhead, and non-inline multi-key lookup overhead.
    // (Tables exceeding L2/2 have already failed closed above.)
    const uint64_t smem_slot_stride = 4ULL + 24ULL * static_cast<uint64_t>(na);
    const uint64_t smem_slots = ClampU64(8192ULL / smem_slot_stride, 4ULL, 128ULL);
    const double smem_miss_rate =
        (eff_ndv <= smem_slots)
            ? 0.05
            : ClampDouble(1.0 - static_cast<double>(smem_slots) / static_cast<double>(eff_ndv),
                          0.05, 0.99);
    const double inline_atomic_penalty_bytes =
        m_rows * smem_miss_rate * (6.0 + 3.0 * static_cast<double>(na));
    const double multi_stage_probe_overhead =
        (in.num_dimension_joins >= 2u)
            ? (p_rows * static_cast<double>(in.num_dimension_joins) * 16.0)
            : 0.0;
    // Multi-key grouped ZeroMat cannot use inline 64-bit key lookup (`IsZeroMatInlineFixedKey`),
    // incurring multi-table HBM key reads on every probe.
    const double multi_key_lookup_penalty_bytes =
        (in.num_group_keys > 1u)
            ? (m_rows * static_cast<double>(in.num_group_keys) * 48.0)
            : 0.0;
    const double build_l2_penalty =
        (build_ht_bytes > (l2 / 4ULL)) ? (static_cast<double>(build_ht_bytes) * 0.25) : 0.0;

    return grouped_saved_bytes >
           (inline_atomic_penalty_bytes + multi_stage_probe_overhead +
            multi_key_lookup_penalty_bytes + build_l2_penalty);
}

bool EvaluateStarZeroMatBenefit(const GpuHardwareCostProfile &hw,
                                uint64_t probe_rows,
                                uint64_t total_build_rows,
                                uint32_t num_dimension_joins) {
    StarZeroMatCostInput in;
    in.probe_rows = probe_rows;
    in.total_build_rows = total_build_rows;
    in.num_dimension_joins = num_dimension_joins;
    in.num_group_keys = 0u;
    in.num_aggs = 1u;
    return EvaluateStarZeroMatBenefit(hw, in);
}

bool ShouldUseL2RadixAgg(const GpuHardwareCostProfile &hw,
                         uint64_t estimated_groups,
                         uint32_t slot_bytes) {
    if (estimated_groups == 0ULL) {
        return false;
    }
    const uint64_t l2 =
        hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes;
    const uint64_t eff_slot = static_cast<uint64_t>(std::max<uint32_t>(16u, slot_bytes));
    const uint64_t l2_half_groups = l2 / (2ULL * eff_slot);
    return estimated_groups > l2_half_groups;
}

bool ShouldUsePartitionedZeroMatJoin(const GpuHardwareCostProfile &hw,
                                     uint64_t build_rows,
                                     uint32_t build_row_bytes,
                                     uint64_t probe_rows) {
    if (build_rows == 0ULL || probe_rows < 4096ULL) {
        return false;
    }
    const uint64_t l2 =
        hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes;
    const uint64_t eff_row_bytes = static_cast<uint64_t>(std::max<uint32_t>(8u, build_row_bytes));
    const uint64_t build_bytes = SaturatingMul(ClampRows(build_rows), eff_row_bytes);
    // Avoid heavy build+probe radix partitioning when the probe branch is small on UMA/low-CU GPUs.
    if ((hw.unified_memory || hw.sm_count < 24u) && probe_rows <= 65536ULL &&
        build_bytes <= SaturatingMul(l2, 2ULL)) {
        return false;
    }
    return build_bytes > (l2 / 2ULL);
}

uint32_t SelectAdaptiveL2RadixPartBits(const GpuHardwareCostProfile &hw,
                                       uint64_t estimated_working_items,
                                       uint32_t bytes_per_item,
                                       uint32_t min_bits,
                                       uint32_t max_bits) {
    if (min_bits >= max_bits) {
        return min_bits;
    }
    uint32_t eff_max = max_bits;
    if (hw.max_shared_mem_bytes > 0u && hw.max_shared_mem_bytes < 16384u) {
        eff_max = std::min<uint32_t>(eff_max, 8u);
    }
    if (hw.sm_count > 0u && hw.sm_count < 16u) {
        eff_max = std::min<uint32_t>(eff_max, 7u);
    }
    if (eff_max < min_bits) {
        eff_max = min_bits;
    }
    const uint64_t l2 =
        hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes;
    const uint64_t l2_cap = (hw.total_vram_bytes > 0ULL) ? std::max<uint64_t>(2ULL << 20, hw.total_vram_bytes / 4ULL) : std::numeric_limits<uint64_t>::max();
    const uint64_t l2_target = ClampU64((l2 / 100ULL) * 55ULL + ((l2 % 100ULL) * 55ULL) / 100ULL, 2ULL << 20, l2_cap);
    // Preserve large-L2 discrete GPU per-partition L2 target while allowing 16-32 MiB L2 / UMA
    // GPUs to keep each partition table resident inside L2 without excessive fanout.
    const uint64_t part_l2_budget =
        (l2 > (32ULL << 20)) ? std::max<uint64_t>(l2_target / 4ULL, 1ULL << 20)
                             : std::max<uint64_t>(l2_target / 2ULL, 1ULL << 20);
    const uint64_t item_bytes = static_cast<uint64_t>(std::max<uint32_t>(16u, bytes_per_item));
    const uint64_t items = std::max<uint64_t>(64ULL, ClampRows(estimated_working_items));

    uint32_t bits = min_bits;
    while (bits < eff_max) {
        const uint64_t parts = 1ULL << bits;
        const uint64_t per_part_items = std::max<uint64_t>(64ULL, (items + parts - 1ULL) / parts);
        uint64_t slots = 1ULL;
        const uint64_t need_slots = SaturatingMul(per_part_items, 2ULL);
        while (slots < need_slots && slots < (1ULL << 40)) {
            slots <<= 1u;
        }
        if (SaturatingMul(slots, item_bytes) <= part_l2_budget) {
            break;
        }
        ++bits;
    }
    return bits;
}

bool ShouldBypassHeavyJoinSetupForSmallBranch(const GpuHardwareCostProfile &hw,
                                              uint64_t build_rows,
                                              uint64_t probe_rows,
                                              uint32_t num_keys) {
    if (build_rows == 0ULL || probe_rows == 0ULL) {
        return true;
    }
    const bool low_cu_or_uma = (hw.unified_memory || (hw.sm_count > 0u && hw.sm_count < 24u));
    const uint64_t small_probe_floor = low_cu_or_uma ? 65536ULL : 16384ULL;
    if (probe_rows < small_probe_floor) {
        return true;
    }
    if (probe_rows <= 65536ULL) {
        if (build_rows <= 4096ULL) {
            return true;
        }
        const uint64_t l2 =
            hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes;
        const uint64_t key_b = static_cast<uint64_t>(std::max<uint32_t>(1u, num_keys)) * 8ULL;
        const uint64_t ht_bytes = SaturatingMul(ClampRows(build_rows), 32ULL + key_b);
        if (ht_bytes <= (l2 / 4ULL)) {
            return true;
        }
    }
    return false;
}

bool ShouldUseResidualJoinBuildGroupRewrite(const GpuHardwareCostProfile &hw,
                                            uint64_t build_rows,
                                            uint64_t probe_rows) {
    if (build_rows < 2ULL || probe_rows == 0ULL) {
        return false;
    }
    if (!hw.unified_memory && hw.sm_count >= 24u) {
        return true;
    }
    const uint64_t l2 =
        hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes;
    const uint64_t est_build_agg_bytes = SaturatingMul(ClampRows(build_rows), 32ULL);
    return est_build_agg_bytes <= (l2 / 2ULL);
}

bool EvaluateBitmaskDistinctEligibility(int64_t min_val,
                                        int64_t max_val,
                                        bool is_signed,
                                        uint16_t &max_span_out) {
    max_span_out = 0u;
    uint64_t span = 0ULL;
    if (is_signed) {
        if (max_val < min_val) {
            return false;
        }
        span = static_cast<uint64_t>(max_val) - static_cast<uint64_t>(min_val);
    } else {
        const uint64_t u_min = static_cast<uint64_t>(min_val);
        const uint64_t u_max = static_cast<uint64_t>(max_val);
        if (u_max < u_min) {
            return false;
        }
        span = u_max - u_min;
    }
    if (span < 64ULL) {
        max_span_out = 64u;
        return true;
    }
    if (span < 256ULL) {
        max_span_out = 256u;
        return true;
    }
    return false;
}

bool IsShortStringKey128Eligible(uint64_t max_str_len, uint64_t row_count) {
    return row_count > 0ULL && max_str_len <= 15ULL;
}

bool EvaluateSipPushdownBenefit(const GpuHardwareCostProfile &hw,
                                uint64_t build_rows,
                                uint64_t probe_rows,
                                bool build_is_filtered) {
    const bool low_cu_or_uma = (hw.unified_memory || (hw.sm_count > 0u && hw.sm_count < 24u));
    const uint64_t min_probe = low_cu_or_uma ? 65537ULL : 16384ULL;
    if (build_rows <= 4096ULL || probe_rows < min_probe) {
        return false;
    }
    if (SaturatingMul(build_rows, 2ULL) > probe_rows) {
        return false;
    }
    const uint64_t l2 =
        hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes;
    const uint64_t bloom_bytes =
        std::max<uint64_t>(4096ULL, (SaturatingMul(ClampRows(build_rows), 10ULL) + 7ULL) / 8ULL);
    const uint64_t max_bloom_bytes = SaturatingMul(std::max<uint64_t>(l2, kMinDefaultL2Bytes), 2ULL);
    if (bloom_bytes > max_bloom_bytes) {
        return false;
    }

    const bool bloom_l2_resident = (bloom_bytes <= l2);
    // Case 2 (unfiltered build or runtime/delim Bloom): only worthwhile when build HT
    // spills L2/2 and the Bloom filter itself fits L2 (turning HBM misses into L2 hits).
    const uint64_t est_build_ht_bytes = SaturatingMul(ClampRows(build_rows), 36ULL);
    if (!build_is_filtered && (est_build_ht_bytes <= (l2 / 2ULL) || !bloom_l2_resident)) {
        return false;
    }

    const double build_cost = static_cast<double>(build_rows) * 16.0;
    const double probe_cost = static_cast<double>(probe_rows) * (bloom_l2_resident ? 4.0 : 12.0);
    // Conservative selectivity (never bogus build_rows / probe_rows).
    const double est_sel = build_is_filtered ? 0.50 : 0.60;
    const double est_savings = (1.0 - est_sel) * static_cast<double>(probe_rows) * 32.0;
    return est_savings > (build_cost + probe_cost);
}

GpuCostEstimate EstimateExecTreeGpuCost(const ExecNode &root, int32_t device_id) {
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(device_id);
    const ExecWalkResult walk = WalkExecTreeCost(root, hw, 0);

    GpuCostEstimate est;
    est.estimated_ms = walk.est_ms;
    est.estimated_vram_bytes =
        (root.kind == ExecNodeKind::EMPTY_RESULT)
            ? 0ULL
            : std::max<uint64_t>(walk.peak_vram, kMinPlanVramFloorBytes);
    est.estimated_rows_out = walk.rows_out;
    est.prefer_zeromat_star = walk.prefer_zeromat_star;
    est.prefer_sip_pushdown = walk.prefer_sip_pushdown;

    const uint64_t vram =
        hw.total_vram_bytes > 0ULL ? hw.total_vram_bytes : kMinDefaultVramBytes;
    const uint64_t l2 =
        hw.l2_cache_bytes > 0ULL ? hw.l2_cache_bytes : kMinDefaultL2Bytes;

    // Trigger automatic morsel pipelining only when estimated working set genuinely exceeds
    // 75% of device VRAM (preserving zero-overhead resident whole-table fast path for 100M
    // compressed GPU column-store queries while streaming out-of-core / 1B-row workloads).
    est.prefer_morsel_pipeline = (est.estimated_vram_bytes > (vram * 75ULL) / 100ULL);

    if (walk.max_rows > 0ULL) {
        const uint64_t target_morsel_bytes = std::min<uint64_t>(
            vram / 8ULL, std::max<uint64_t>(SaturatingMul(l2, 16ULL), 128ULL << 20));
        const uint64_t row_bytes = std::max<uint64_t>(16ULL, static_cast<uint64_t>(walk.max_row_bytes));
        const uint64_t raw_morsel = target_morsel_bytes / row_bytes;
        // Align to 65536-row boundary within [64K, 4M].
        const uint64_t clamped = ClampU64(raw_morsel, kMinMorselRows, kMaxMorselRows);
        est.recommended_morsel_rows = (clamped / kMinMorselRows) * kMinMorselRows;
    } else {
        est.recommended_morsel_rows = 0ULL;
    }
    return est;
}

uint64_t EstimateLogicalPlanVramBytes(const LogicalOperator &root, int32_t device_id) {
    (void)QueryGpuHardwareCostProfile(device_id);
    if (root.type == LogicalOperatorType::LOGICAL_EMPTY_RESULT) {
        return 0ULL;
    }
    const LogicalVramWalk walk = WalkLogicalPlanVram(root, 0);
    return std::max<uint64_t>(walk.peak_vram, kMinPlanVramFloorBytes);
}

void RegisterDefaultRuntimeStatsSink(IRuntimeStatsSink *sink) {
    g_default_runtime_stats_sink.store(sink, std::memory_order_release);
}

IRuntimeStatsSink *GetDefaultRuntimeStatsSink() {
    return g_default_runtime_stats_sink.load(std::memory_order_acquire);
}

} // namespace tenzza
} // namespace duckdb
