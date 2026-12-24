// SPDX-License-Identifier: Apache-2.0
// Zero-bounce Direct Storage GPU Resident Scan pipeline for local Parquet and delete-free
// local Iceberg tables (Stage 0 ZoneMap/Bloom/PageIndex -> Stage 1 Filter-First & SIP Bloom
// -> Stage 2 surviving RG payload -> GPU VRAM DeviceTable with VARCHAR_DICT_TRANSIENT).
// Strict -std=c++11; ZERO optimizer/ includes; Tier-2 policy via PhysicalNodePlan/ExecutionTier; ZERO libcufile link.

#include "executor/direct_storage_gpu_scan.hpp"

#include "abi/column_bridge.hpp"
#include "abi/lakehouse_gpu_loader.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_join_sip.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "storage/parquet_multi_file_adapter.hpp"
#include "storage/parquet_skip_index.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include "parquet_types.h"
#include "thrift/protocol/TCompactProtocol.h"
#include "thrift/transport/TVirtualTransport.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace duckdb {
namespace tenzza {

bool EvalDirectParquetBloomOnTableFilter(const OpenedDirectStorageSource &opened, uint32_t blk,
                                         uint32_t phys_col, const TableFilter &tf,
                                         const LogicalType &col_type) {
    if (!opened.parquet_single && !opened.parquet_multi) return true;
    auto may_contain = [&](const Value &val) -> bool {
        return opened.parquet_single
                   ? opened.parquet_single->MayContainEqualityValue(blk, phys_col, val, col_type)
                   : opened.parquet_multi->MayContainEqualityValue(blk, phys_col, val, col_type);
    };
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        return !opt.child_filter ||
               EvalDirectParquetBloomOnTableFilter(opened, blk, phys_col, *opt.child_filter, col_type);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] &&
                !EvalDirectParquetBloomOnTableFilter(opened, blk, phys_col, *conj.child_filters[i], col_type)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const auto &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) return true;
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i] ||
                EvalDirectParquetBloomOnTableFilter(opened, blk, phys_col, *conj.child_filters[i], col_type)) {
                return true;
            }
        }
        return false;
    }
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cmp = tf.Cast<ConstantFilter>();
        return (cmp.comparison_type == ExpressionType::COMPARE_EQUAL && !cmp.constant.IsNull())
                   ? may_contain(cmp.constant) : true;
    }
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        for (idx_t i = 0; i < inf.values.size(); ++i) {
            if (!inf.values[i].IsNull() && may_contain(inf.values[i])) return true;
        }
        return false;
    }
    default: return true;
    }
}

namespace {

static const uint16_t kPqPageFlagHasNulls = 1u << 0;
static const uint16_t kPqPageFlagIsV2Def = 1u << 1;
static const uint16_t kPqPageFlagIsFlba = 1u << 2;
static const uint32_t kPqColFlagEmitDictCodesOnly = 1u << 0;

bool SetFailOpt(std::string *out, const std::string &msg) {
    if (out != nullptr) *out = msg;
    return false;
}

bool IsSimpleCmpOp(ExpressionType op) {
    return op == ExpressionType::COMPARE_EQUAL || op == ExpressionType::COMPARE_NOTEQUAL ||
           op == ExpressionType::COMPARE_LESSTHAN || op == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
           op == ExpressionType::COMPARE_GREATERTHAN || op == ExpressionType::COMPARE_GREATERTHANOREQUALTO;
}

bool ResolveExprColToPhysIdx(const ExecNode &scan_node, const Expression &col_expr,
                             uint32_t &phys_col_out, LogicalType &col_type_out) {
    const DirectStorageScanSpec &spec = scan_node.direct_storage;
    idx_t out_pos = std::numeric_limits<idx_t>::max();
    if (col_expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const ColumnBinding &b = col_expr.Cast<BoundColumnRefExpression>().binding;
        for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
            if (scan_node.output_bindings[i] == b) { out_pos = static_cast<idx_t>(i); break; }
        }
    } else if (col_expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        out_pos = col_expr.Cast<BoundReferenceExpression>().index;
    } else { return false; }
    const idx_t cid_pos = spec.projection_ids.empty()
                              ? out_pos
                              : ((out_pos < spec.projection_ids.size()) ? spec.projection_ids[out_pos]
                                                                        : std::numeric_limits<idx_t>::max());
    if (cid_pos >= spec.column_ids.size()) return false;
    const ColumnIndex &ci = spec.column_ids[cid_pos];
    if (ci.IsVirtualColumn() || ci.IsRowIdColumn() || ci.IsEmptyColumn() || ci.HasChildren()) return false;
    const idx_t phys = ci.GetPrimaryIndex();
    if (phys >= spec.returned_types.size()) return false;
    phys_col_out = static_cast<uint32_t>(phys);
    col_type_out = spec.returned_types[phys];
    return true;
}

bool TryCastConstForCol(const Value &src, const LogicalType &target_type, Value &out) {
    if (src.IsNull()) return false;
    if (src.type() == target_type) { out = src; return true; }
    try { out = src.DefaultCastAs(target_type); return !out.IsNull(); } catch (...) { return false; }
}

void PushOneTableFilter(TableFilterSet &dst, uint32_t phys_col, unique_ptr<TableFilter> tf) {
    if (!tf) return;
    auto it = dst.filters.find(static_cast<idx_t>(phys_col));
    if (it == dst.filters.end() || !it->second) { dst.filters[phys_col] = std::move(tf); return; }
    if (it->second->filter_type == TableFilterType::CONJUNCTION_AND) {
        it->second->Cast<ConjunctionAndFilter>().child_filters.push_back(std::move(tf));
        return;
    }
    auto conj = make_uniq<ConjunctionAndFilter>();
    conj->child_filters.push_back(std::move(it->second));
    conj->child_filters.push_back(std::move(tf));
    it->second = std::move(conj);
}

bool TryBuildSingleColFilter(const ExecNode &scan_node, const Expression &expr,
                             uint32_t &phys_col_out, unique_ptr<TableFilter> &tf_out) {
    LogicalType col_type;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right || !IsSimpleCmpOp(cmp.type)) return false;
        Value cv;
        if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            ResolveExprColToPhysIdx(scan_node, *cmp.left, phys_col_out, col_type) &&
            TryCastConstForCol(cmp.right->Cast<BoundConstantExpression>().value, col_type, cv)) {
            tf_out = make_uniq<ConstantFilter>(cmp.type, std::move(cv));
            return true;
        }
        if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            ResolveExprColToPhysIdx(scan_node, *cmp.right, phys_col_out, col_type)) {
            const ExpressionType fl = ops_detail::FlipGpuComparisonType(cmp.type);
            if (fl != ExpressionType::INVALID &&
                TryCastConstForCol(cmp.left->Cast<BoundConstantExpression>().value, col_type, cv)) {
                tf_out = make_uniq<ConstantFilter>(fl, std::move(cv));
                return true;
            }
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if (op.children.empty() || !op.children[0] ||
            !ResolveExprColToPhysIdx(scan_node, *op.children[0], phys_col_out, col_type)) return false;
        if (op.type == ExpressionType::OPERATOR_IS_NULL && op.children.size() == 1u) {
            tf_out = make_uniq<IsNullFilter>(); return true;
        }
        if (op.type == ExpressionType::OPERATOR_IS_NOT_NULL && op.children.size() == 1u) {
            tf_out = make_uniq<IsNotNullFilter>(); return true;
        }
        if (op.type == ExpressionType::COMPARE_IN && op.children.size() >= 2u) {
            vector<Value> vals;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] || op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    return false;
                }
                const Value &raw = op.children[i]->Cast<BoundConstantExpression>().value;
                if (raw.IsNull()) continue;
                Value cv;
                if (!TryCastConstForCol(raw, col_type, cv)) return false;
                vals.push_back(std::move(cv));
            }
            if (vals.empty()) return false;
            tf_out = make_uniq<InFilter>(std::move(vals));
            return true;
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.type == ExpressionType::CONJUNCTION_OR && !conj.children.empty()) {
            auto or_tf = make_uniq<ConjunctionOrFilter>();
            uint32_t common_col = 0u;
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                uint32_t ccol = 0u;
                unique_ptr<TableFilter> ctf;
                if (!conj.children[i] || !TryBuildSingleColFilter(scan_node, *conj.children[i], ccol, ctf)) {
                    return false;
                }
                if (i == 0u) common_col = ccol;
                else if (ccol != common_col) return false;
                or_tf->child_filters.push_back(std::move(ctf));
            }
            phys_col_out = common_col;
            tf_out = std::move(or_tf);
            return true;
        }
    }
    return false;
}

void PushExprRecursive(ExecNode &scan_node, const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        expr.type == ExpressionType::CONJUNCTION_AND) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (conj.children[i]) PushExprRecursive(scan_node, *conj.children[i]);
        }
        return;
    }
    uint32_t phys_col = 0u;
    unique_ptr<TableFilter> tf;
    if (!TryBuildSingleColFilter(scan_node, expr, phys_col, tf) || !tf) return;
    if (!scan_node.direct_storage.table_filters) {
        scan_node.direct_storage.table_filters = make_uniq<TableFilterSet>();
    }
    PushOneTableFilter(*scan_node.direct_storage.table_filters, phys_col, std::move(tf));
}

uint32_t LoadU32LEHost(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

uint32_t CodecCapBit(TenzzaBlockCodecKind c) {
    switch (c) {
    case TENZZA_CODEC_SNAPPY: return TENZZA_CODEC_CAP_SNAPPY;
    case TENZZA_CODEC_LZ4_RAW: return TENZZA_CODEC_CAP_LZ4_RAW;
    case TENZZA_CODEC_ZSTD: return TENZZA_CODEC_CAP_ZSTD;
    case TENZZA_CODEC_GZIP: return TENZZA_CODEC_CAP_GZIP;
    default: return TENZZA_CODEC_CAP_NONE;
    }
}

uint64_t AlignUp64(uint64_t v, uint64_t align) { return (v + (align - 1ULL)) & ~(align - 1ULL); }

const ParquetDirectAdapter *ResolveParquetFileAdapter(
    const OpenedDirectStorageSource &opened, uint32_t blk, size_t &multi_fi_out,
    uint32_t &local_rg_out, std::shared_ptr<ParquetDirectAdapter> &holder_out) {
    multi_fi_out = 0u;
    local_rg_out = blk;
    if (opened.parquet_single) return opened.parquet_single.get();
    if (opened.parquet_multi &&
        opened.parquet_multi->ResolveBlockToFileRowGroup(blk, multi_fi_out, local_rg_out)) {
        holder_out = opened.parquet_multi->GetFileAdapter(multi_fi_out);
        return holder_out.get();
    }
    return nullptr;
}

class SliceReadTransport
    : public apache::thrift::transport::TVirtualTransport<SliceReadTransport> {
public:
    SliceReadTransport(const uint8_t *data, uint32_t len) : data_(data), len_(len), pos_(0u) {}
    bool isOpen() const override { return true; }
    bool peek() override { return pos_ < len_; }
    uint32_t read(uint8_t *buf, uint32_t len) {
        const uint32_t take = std::min<uint32_t>(len, len_ - pos_);
        if (take > 0u) { std::memcpy(buf, data_ + pos_, take); pos_ += take; }
        return take;
    }
    uint32_t readAll(uint8_t *buf, uint32_t len) {
        if (len > len_ - pos_) throw std::runtime_error("truncated Parquet PageHeader slice");
        if (len > 0u) { std::memcpy(buf, data_ + pos_, len); pos_ += len; }
        return len;
    }
    uint32_t Position() const { return pos_; }
private:
    const uint8_t *data_;
    uint32_t len_, pos_;
};

class ScopedLakehouseFdReleaseSet {
public:
    ~ScopedLakehouseFdReleaseSet() {
        for (auto it = fds_.begin(); it != fds_.end(); ++it) {
            LakehouseGpuReleaseFd(static_cast<int32_t>(*it));
        }
    }
    void Track(int fd) { if (fd >= 0) fds_.insert(fd); }
private:
    std::set<int> fds_;
};

bool PreadExactHost(int fd, uint64_t offset, uint8_t *dst, size_t len) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    size_t done = 0u;
    while (done < len) {
        const ssize_t rc = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (rc < 0) { if (errno == EINTR) continue; return false; }
        if (rc == 0) return false;
        done += static_cast<size_t>(rc);
    }
    return true;
#else
    (void)fd; (void)offset; (void)dst; (void)len; return false;
#endif
}

bool ReadPageHeaderAtOffset(int fd, uint64_t foff, uint64_t max_avail,
                            duckdb_parquet::PageHeader &hdr_out, uint64_t &hdr_bytes_out,
                            std::vector<uint8_t> &peek_buf) {
    if (fd < 0 || max_avail == 0ULL) return false;
    static const size_t kTry[4] = {512u, 4096u, 32768u, 262144u};
    for (int a = 0; a < 4; ++a) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(max_avail, kTry[a]));
        peek_buf.resize(want);
        if (!PreadExactHost(fd, foff, peek_buf.data(), want)) return false;
        try {
            hdr_out = duckdb_parquet::PageHeader();
            std::shared_ptr<SliceReadTransport> sl(new SliceReadTransport(peek_buf.data(), want));
            apache::thrift::protocol::TCompactProtocolT<SliceReadTransport> proto(sl);
            hdr_out.read(&proto);
            hdr_bytes_out = sl->Position();
            return hdr_bytes_out > 0ULL && hdr_out.compressed_page_size >= 0 &&
                   hdr_out.uncompressed_page_size >= 0;
        } catch (...) {
            if (static_cast<uint64_t>(want) >= max_avail) return false;
        }
    }
    return false;
}

bool IsGpuNativeFixedTypeSupported(const ParquetColumnInfo &ci, const LogicalType &col_type,
                                   TenzzaDType dst_dtype, uint16_t &pw_out, bool &flba_out) {
    pw_out = 0u; flba_out = false;
    if (ci.max_def_level > 1u || ci.max_rep_level > 0u || ci.is_nested) return false;
    if (dst_dtype == TENZZA_DTYPE_VARCHAR) return ci.physical_type == ParquetPhysicalType::BYTE_ARRAY;
    if (dst_dtype == TENZZA_DTYPE_BOOL) { pw_out = 1u; return ci.physical_type == ParquetPhysicalType::BOOLEAN; }
    if (dst_dtype == TENZZA_DTYPE_F32) { pw_out = 4u; return ci.physical_type == ParquetPhysicalType::FLOAT; }
    if (dst_dtype == TENZZA_DTYPE_F64) { pw_out = 8u; return ci.physical_type == ParquetPhysicalType::DOUBLE; }
    if (ci.physical_type == ParquetPhysicalType::INT32) { pw_out = 4u; return true; }
    if (ci.physical_type == ParquetPhysicalType::INT64) { pw_out = 8u; return true; }
    if (ci.physical_type == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY &&
        (ci.is_decimal || col_type.id() == LogicalTypeId::DECIMAL) && ci.type_length > 0) {
        const uint64_t ew = DTypeElementBytes(dst_dtype);
        const uint32_t max_tl = (ew == 16ULL) ? 16u : ((ew == 8ULL) ? 8u : ((ew > 0ULL) ? 4u : 0u));
        if (max_tl > 0u && static_cast<uint32_t>(ci.type_length) <= max_tl) {
            pw_out = static_cast<uint16_t>(ci.type_length); flba_out = true; return true;
        }
    }
    return false;
}

bool MapParquetPageEncodingToGpu(duckdb_parquet::Encoding::type enc, bool is_varchar, bool is_flba,
                                 TenzzaDType dst_dtype, uint16_t pw, uint16_t &gpu_enc_out) {
    if (enc == duckdb_parquet::Encoding::PLAIN) { gpu_enc_out = TENZZA_PQ_ENC_PLAIN; return true; }
    if (enc == duckdb_parquet::Encoding::RLE_DICTIONARY ||
        enc == duckdb_parquet::Encoding::PLAIN_DICTIONARY) {
        gpu_enc_out = TENZZA_PQ_ENC_RLE_DICTIONARY; return true;
    }
    if (enc == duckdb_parquet::Encoding::DELTA_BINARY_PACKED) {
        if (is_varchar || is_flba || dst_dtype == TENZZA_DTYPE_BOOL || dst_dtype == TENZZA_DTYPE_F32 ||
            dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_I128) return false;
        gpu_enc_out = TENZZA_PQ_ENC_DELTA_BINARY_PACKED; return true;
    }
    if (enc == duckdb_parquet::Encoding::BYTE_STREAM_SPLIT) {
        if (is_varchar || is_flba || dst_dtype == TENZZA_DTYPE_BOOL ||
            (pw != 2u && pw != 4u && pw != 8u && pw != 16u)) return false;
        gpu_enc_out = TENZZA_PQ_ENC_BYTE_STREAM_SPLIT; return true;
    }
    return false;
}

struct ParsedGpuPageMeta {
    bool is_v2, known_no_null, has_v2_def, needs_v1_def_readback, has_v1_uncomp_def, in_uncomp_slab;
    uint16_t gpu_encoding;
    uint32_t num_values, rg_row_start, def_bytes, v1_uncomp_def_len;
    TenzzaBlockCodecKind outer_codec;
    uint64_t payload_file_off, payload_comp_bytes, payload_uncomp_bytes, def_file_off;
    uint64_t comp_slab_off, def_slab_off, uncomp_slab_off;
    ParsedGpuPageMeta()
        : is_v2(false), known_no_null(false), has_v2_def(false), needs_v1_def_readback(false),
          has_v1_uncomp_def(false), in_uncomp_slab(false), gpu_encoding(0u), num_values(0u),
          rg_row_start(0u), def_bytes(0u), v1_uncomp_def_len(0u), outer_codec(TENZZA_CODEC_NONE),
          payload_file_off(0ULL), payload_comp_bytes(0ULL), payload_uncomp_bytes(0ULL),
          def_file_off(0ULL), comp_slab_off(0ULL), def_slab_off(0ULL), uncomp_slab_off(0ULL) {}
};

struct ParsedGpuColumnPlan {
    uint32_t logical_col, file_col_idx, dict_num_values, decoded_row_start, decoded_row_count;
    LogicalType col_type;
    TenzzaDType dst_dtype;
    MultiFileColumnSourceKind source_kind;
    Value hive_value;
    const ParquetDirectAdapter *file_adapter;
    ParquetColumnInfo col_info;
    uint16_t phys_width;
    bool is_flba, has_dict_page, dict_in_uncomp_slab, all_pages_rle_dict;
    TenzzaBlockCodecKind dict_codec;
    uint64_t dict_file_off, dict_comp_bytes, dict_uncomp_bytes, dict_comp_slab_off, dict_uncomp_slab_off;
    std::vector<ParsedGpuPageMeta> pages;
    ParsedGpuColumnPlan()
        : logical_col(0u), file_col_idx(0u), dict_num_values(0u), decoded_row_start(0u),
          decoded_row_count(0u), col_type(LogicalType::INVALID), dst_dtype(TENZZA_DTYPE_I64),
          source_kind(MultiFileColumnSourceKind::PHYSICAL), file_adapter(nullptr), phys_width(0u),
          is_flba(false), has_dict_page(false), dict_in_uncomp_slab(false), all_pages_rle_dict(true),
          dict_codec(TENZZA_CODEC_NONE), dict_file_off(0ULL), dict_comp_bytes(0ULL),
          dict_uncomp_bytes(0ULL), dict_comp_slab_off(0ULL), dict_uncomp_slab_off(0ULL) {}
};

bool ScanColumnPageHeadersForGpu(const ParquetDirectAdapter &file_ad, uint32_t local_rg,
                                 uint32_t file_col_idx, const LogicalType &col_type,
                                 TenzzaDType dst_dtype, uint32_t rg_row_count, bool has_row_window,
                                 uint32_t req_lo, uint32_t req_hi, uint32_t gpu_codec_caps,
                                 ParsedGpuColumnPlan &plan_out, std::string *fail_reason) {
    const ParquetColumnInfo *ci = file_ad.GetColumnInfo(file_col_idx);
    if (!ci) return SetFailOpt(fail_reason, "missing ParquetColumnInfo");
    plan_out.file_adapter = &file_ad;
    plan_out.file_col_idx = file_col_idx;
    plan_out.col_info = *ci;
    if (!IsGpuNativeFixedTypeSupported(*ci, col_type, dst_dtype, plan_out.phys_width, plan_out.is_flba)) {
        return SetFailOpt(fail_reason, "column type not eligible for GPU inner decoder");
    }
    ParquetRowGroupColumnSpan span;
    if (!file_ad.GetRowGroupFileSpan(local_rg, file_col_idx, span, fail_reason)) return false;
    if (span.outer_codec != TENZZA_CODEC_NONE && (gpu_codec_caps & CodecCapBit(span.outer_codec)) == 0u) {
        return SetFailOpt(fail_reason, "outer codec unsupported by GPU codec backend");
    }
    StorageBlockStats rg_stats;
    const bool rg_no_null = (ci->max_def_level == 0u) ||
                            (file_ad.GetBlockStats(local_rg, file_col_idx, rg_stats) && !rg_stats.has_null);
    const int buffered_fd = file_ad.GetBufferedFileDescriptor();
    if (buffered_fd < 0) return SetFailOpt(fail_reason, "invalid Parquet buffered fd");

    uint64_t pos = span.file_offset;
    const uint64_t end_pos = span.file_offset + span.byte_length;
    uint32_t rows_seen = 0u, sel_lo = 0u, sel_hi = 0u;
    bool have_sel = false;
    std::vector<uint8_t> peek_buf;
    const bool is_varchar = (dst_dtype == TENZZA_DTYPE_VARCHAR);
    plan_out.pages.clear();
    plan_out.all_pages_rle_dict = true;

    while (pos < end_pos && rows_seen < rg_row_count) {
        duckdb_parquet::PageHeader hdr;
        uint64_t hdr_bytes = 0ULL;
        if (!ReadPageHeaderAtOffset(buffered_fd, pos, end_pos - pos, hdr, hdr_bytes, peek_buf)) {
            return SetFailOpt(fail_reason, "failed to parse Parquet PageHeader");
        }
        const uint64_t comp_sz = static_cast<uint64_t>(hdr.compressed_page_size);
        const uint64_t uncomp_sz = static_cast<uint64_t>(hdr.uncompressed_page_size);
        if (hdr_bytes + comp_sz > end_pos - pos) {
            return SetFailOpt(fail_reason, "Parquet page exceeds ColumnChunk span");
        }
        const uint64_t payload_off = pos + hdr_bytes;
        pos = payload_off + comp_sz;

        if (hdr.type == duckdb_parquet::PageType::DICTIONARY_PAGE) {
            if (!hdr.__isset.dictionary_page_header || hdr.dictionary_page_header.num_values < 0 ||
                plan_out.has_dict_page) {
                return SetFailOpt(fail_reason, "invalid/duplicate Parquet DICTIONARY_PAGE");
            }
            plan_out.has_dict_page = true;
            plan_out.dict_num_values = static_cast<uint32_t>(hdr.dictionary_page_header.num_values);
            plan_out.dict_codec = span.outer_codec;
            plan_out.dict_file_off = payload_off;
            plan_out.dict_comp_bytes = comp_sz;
            plan_out.dict_uncomp_bytes = uncomp_sz;
            continue;
        }
        if (hdr.type != duckdb_parquet::PageType::DATA_PAGE &&
            hdr.type != duckdb_parquet::PageType::DATA_PAGE_V2) continue;
        const bool is_v2 = (hdr.type == duckdb_parquet::PageType::DATA_PAGE_V2);
        if ((is_v2 && !hdr.__isset.data_page_header_v2) || (!is_v2 && !hdr.__isset.data_page_header)) {
            return SetFailOpt(fail_reason, "missing Parquet DataPageHeader");
        }
        const int32_t p_vals_i32 =
            is_v2 ? hdr.data_page_header_v2.num_values : hdr.data_page_header.num_values;
        if (p_vals_i32 < 0) return SetFailOpt(fail_reason, "negative DataPage num_values");
        const uint32_t p_vals = static_cast<uint32_t>(p_vals_i32);
        const uint32_t p_start = rows_seen, p_end = rows_seen + p_vals;
        rows_seen = p_end;
        if (has_row_window && (p_end <= req_lo || p_start >= req_hi)) continue;

        const duckdb_parquet::Encoding::type pq_enc =
            is_v2 ? hdr.data_page_header_v2.encoding : hdr.data_page_header.encoding;
        uint16_t gpu_enc = 0u;
        if (!MapParquetPageEncodingToGpu(pq_enc, is_varchar, plan_out.is_flba, dst_dtype,
                                         plan_out.phys_width, gpu_enc)) {
            return SetFailOpt(fail_reason, "Parquet page encoding not GPU-native");
        }
        if (gpu_enc == TENZZA_PQ_ENC_RLE_DICTIONARY && !plan_out.has_dict_page) {
            return SetFailOpt(fail_reason, "RLE_DICTIONARY page without dictionary page");
        }
        if (gpu_enc != TENZZA_PQ_ENC_RLE_DICTIONARY) plan_out.all_pages_rle_dict = false;

        ParsedGpuPageMeta pm;
        pm.is_v2 = is_v2;
        pm.gpu_encoding = gpu_enc;
        pm.num_values = p_vals;
        pm.rg_row_start = p_start;
        if (is_v2) {
            const auto &v2 = hdr.data_page_header_v2;
            if (v2.repetition_levels_byte_length != 0 || v2.definition_levels_byte_length < 0 ||
                v2.num_nulls < 0) return SetFailOpt(fail_reason, "unsupported DataPageHeaderV2 levels");
            const uint64_t dl = static_cast<uint64_t>(v2.definition_levels_byte_length);
            if (dl > comp_sz || dl > uncomp_sz || dl > UINT32_MAX) {
                return SetFailOpt(fail_reason, "DataPageHeaderV2 def_levels exceed page");
            }
            const bool v2c = (!v2.__isset.is_compressed || v2.is_compressed) &&
                             (span.outer_codec != TENZZA_CODEC_NONE);
            pm.outer_codec = v2c ? span.outer_codec : TENZZA_CODEC_NONE;
            pm.payload_file_off = payload_off + dl;
            pm.payload_comp_bytes = comp_sz - dl;
            pm.payload_uncomp_bytes = uncomp_sz - dl;
            pm.known_no_null = (ci->max_def_level == 0u || v2.num_nulls == 0 || rg_no_null);
            if (!pm.known_no_null) {
                if (dl == 0ULL) return SetFailOpt(fail_reason, "V2 nullable missing def_levels");
                pm.has_v2_def = true; pm.def_file_off = payload_off; pm.def_bytes = static_cast<uint32_t>(dl);
            }
        } else {
            const auto &v1 = hdr.data_page_header;
            if (ci->max_def_level > 0u && v1.definition_level_encoding != duckdb_parquet::Encoding::RLE) {
                return SetFailOpt(fail_reason, "unsupported V1 def_level encoding");
            }
            pm.known_no_null = rg_no_null ||
                               (v1.__isset.statistics && v1.statistics.__isset.null_count &&
                                v1.statistics.null_count == 0);
            pm.outer_codec = span.outer_codec;
            pm.payload_file_off = payload_off;
            pm.payload_comp_bytes = comp_sz;
            pm.payload_uncomp_bytes = uncomp_sz;
            if (span.outer_codec == TENZZA_CODEC_NONE) {
                if (comp_sz != uncomp_sz) return SetFailOpt(fail_reason, "uncompressed V1 mismatch");
                if (ci->max_def_level > 0u) {
                    if (uncomp_sz < 4ULL) return SetFailOpt(fail_reason, "truncated V1 def_len");
                    uint32_t dl = 0u;
                    if (hdr_bytes + 4ULL <= peek_buf.size()) {
                        dl = LoadU32LEHost(peek_buf.data() + hdr_bytes);
                    } else {
                        uint8_t tmp4[4];
                        if (!PreadExactHost(buffered_fd, payload_off, tmp4, 4u)) {
                            return SetFailOpt(fail_reason, "failed to read V1 def_len");
                        }
                        dl = LoadU32LEHost(tmp4);
                    }
                    if (4ULL + dl > uncomp_sz) return SetFailOpt(fail_reason, "V1 def_len exceeds page");
                    if (pm.known_no_null) {
                        pm.payload_file_off = payload_off + 4ULL + dl;
                        pm.payload_comp_bytes = pm.payload_uncomp_bytes = uncomp_sz - 4ULL - dl;
                    } else {
                        pm.has_v1_uncomp_def = true; pm.v1_uncomp_def_len = dl;
                    }
                }
            } else {
                pm.needs_v1_def_readback = (ci->max_def_level > 0u);
            }
        }
        if (!have_sel) { sel_lo = p_start; sel_hi = p_end; have_sel = true; }
        else if (p_start != sel_hi) return SetFailOpt(fail_reason, "non-contiguous Parquet pages");
        else sel_hi = p_end;
        plan_out.pages.push_back(pm);
    }
    if (!has_row_window && rows_seen != rg_row_count) {
        return SetFailOpt(fail_reason, "Parquet page row count mismatch");
    }
    if (has_row_window) {
        if (!have_sel || sel_lo > req_lo || sel_hi < req_hi) {
            return SetFailOpt(fail_reason, "selected Parquet pages do not cover required window");
        }
        plan_out.decoded_row_start = sel_lo; plan_out.decoded_row_count = sel_hi - sel_lo;
    } else {
        plan_out.decoded_row_start = 0u; plan_out.decoded_row_count = rg_row_count;
    }
    if (plan_out.pages.empty()) plan_out.all_pages_rle_dict = false;
    return true;
}

DeviceColumn MakeRowIdColumnOnGpu(uint64_t start_row, uint64_t count, int32_t device_id) {
    DeviceColumn col = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, count, 0ULL, true, device_id);
    if (count > 0ULL) {
        TenzzaColumnView view = col.MakeMutableView();
        CheckPrimStatus(GetPrimitivesApi().elementwise_where(
                            TENZZA_EW_ARANGE, nullptr, nullptr, nullptr,
                            static_cast<int64_t>(start_row), 1LL, &view, device_id),
                        "MakeRowIdColumnOnGpu:ARANGE");
        col.has_nulls = false;
    }
    return col;
}

DeviceColumn SliceDeviceColumnOnGpu(const DeviceColumn &src, uint32_t offset, uint32_t count,
                                    int32_t device_id) {
    if (offset == 0u && count == src.row_count) return ShareColumn(src);
    DeviceBuffer ids = MakeArangeI32OnGpu(offset, count, device_id);
    return GatherColumn(src, ids.As<int32_t>(), count, false, device_id);
}

void InitDecodedColMeta(DeviceColumn &col, const LogicalType &ltype, TenzzaDType dt, uint64_t rows,
                        uint64_t bytes, uint64_t null_cnt, int32_t dev, TenzzaColumnStorageKind sk,
                        DeviceBuffer &d_data, DeviceBuffer &d_valid) {
    col.logical_type = ltype;
    col.dtype = dt;
    col.row_count = rows;
    col.byte_count = bytes;
    col.has_nulls = (null_cnt > 0ULL);
    col.device_id = dev;
    col.storage_kind = sk;
    col.data = std::move(d_data);
    if (col.has_nulls) col.valid_bits = std::move(d_valid);
}

bool DecodeParquetBatchColumnsToGpu(ExecRuntimeState &state, const OpenedDirectStorageSource &opened,
                                    uint32_t blk, const std::vector<uint32_t> &batch_phys_cols,
                                    const vector<LogicalType> &returned_types, uint32_t rg_row_count,
                                    bool has_row_window, uint32_t win_lo, uint32_t win_hi,
                                    uint32_t gpu_codec_caps, ScopedLakehouseFdReleaseSet &fd_guard,
                                    DirectStorageScanTelemetry &telemetry,
                                    std::vector<DeviceColumn> &out_cols, uint64_t &segs_loaded_out,
                                    std::string *fail_reason) {
    out_cols.clear();
    out_cols.resize(batch_phys_cols.size());
    segs_loaded_out = 0ULL;
    if (batch_phys_cols.empty()) return true;

    const uint32_t target_rows = has_row_window ? (win_hi - win_lo) : rg_row_count;
    const int32_t device_id = state.device_id;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const LakehouseGpuApiTable &lapi = GetLakehouseGpuApi();

    size_t multi_fi = 0u;
    uint32_t local_rg = blk;
    std::shared_ptr<ParquetDirectAdapter> file_ad_holder;
    const ParquetDirectAdapter *file_ad =
        ResolveParquetFileAdapter(opened, blk, multi_fi, local_rg, file_ad_holder);

    std::vector<ParsedGpuColumnPlan> plans(batch_phys_cols.size());
    uint64_t total_comp = 0ULL, total_uncomp = 0ULL;
    for (size_t s = 0u; s < batch_phys_cols.size(); ++s) {
        const uint32_t lcol = batch_phys_cols[s];
        ParsedGpuColumnPlan &pl = plans[s];
        pl.logical_col = lcol;
        pl.col_type = returned_types[lcol];
        if (pl.col_type.id() == LogicalTypeId::SQLNULL) {
            pl.source_kind = MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL; continue;
        }
        if (!TryMapLogicalTypeToBridgeDType(pl.col_type, pl.dst_dtype)) {
            return SetFailOpt(fail_reason, "unsupported GPU column type: " + pl.col_type.ToString());
        }
        uint32_t file_col_idx = lcol;
        if (opened.parquet_multi) {
            MultiFileColumnMapping m;
            if (!opened.parquet_multi->GetColumnMapping(multi_fi, lcol, m)) {
                return SetFailOpt(fail_reason, "multi-file column mapping OOB");
            }
            pl.source_kind = m.kind; pl.hive_value = m.hive_value;
            if (m.kind != MultiFileColumnSourceKind::PHYSICAL) { segs_loaded_out += 1ULL; continue; }
            file_col_idx = m.phys_col_idx;
        }
        if (!file_ad) return SetFailOpt(fail_reason, "missing ParquetDirectAdapter");
        if (!ScanColumnPageHeadersForGpu(*file_ad, local_rg, file_col_idx, pl.col_type, pl.dst_dtype,
                                         rg_row_count, has_row_window, win_lo, win_hi, gpu_codec_caps,
                                         pl, fail_reason)) return false;
        segs_loaded_out += pl.pages.size();
        if (pl.has_dict_page && pl.dict_comp_bytes > 0ULL) {
            if (pl.dict_comp_bytes > UINT32_MAX || pl.dict_uncomp_bytes > UINT32_MAX) {
                return SetFailOpt(fail_reason, "Parquet dictionary page > 4 GiB");
            }
            pl.dict_comp_slab_off = AlignUp64(total_comp, 16ULL);
            total_comp = pl.dict_comp_slab_off + pl.dict_comp_bytes;
            if (pl.dict_codec != TENZZA_CODEC_NONE) {
                pl.dict_uncomp_slab_off = AlignUp64(total_uncomp, 16ULL);
                total_uncomp = pl.dict_uncomp_slab_off + pl.dict_uncomp_bytes;
                pl.dict_in_uncomp_slab = true;
            }
        }
        for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
            ParsedGpuPageMeta &pm = pl.pages[pi];
            if (pm.payload_comp_bytes > UINT32_MAX || pm.payload_uncomp_bytes > UINT32_MAX) {
                return SetFailOpt(fail_reason, "Parquet data page > 4 GiB");
            }
            if (pm.has_v2_def && pm.def_bytes > 0u) {
                pm.def_slab_off = AlignUp64(total_comp, 16ULL);
                total_comp = pm.def_slab_off + pm.def_bytes;
            }
            if (pm.payload_comp_bytes > 0ULL) {
                pm.comp_slab_off = AlignUp64(total_comp, 16ULL);
                total_comp = pm.comp_slab_off + pm.payload_comp_bytes;
                if (pm.outer_codec != TENZZA_CODEC_NONE) {
                    pm.uncomp_slab_off = AlignUp64(total_uncomp, 16ULL);
                    total_uncomp = pm.uncomp_slab_off + pm.payload_uncomp_bytes;
                    pm.in_uncomp_slab = true;
                }
            }
        }
    }

    DeviceBuffer d_comp_slab, d_uncomp_slab;
    if (total_comp > 0ULL) {
        d_comp_slab.Allocate(total_comp, device_id);
        uint8_t *d_base = d_comp_slab.As<uint8_t>();
        std::vector<TenzzaLakehouseIoReadReq> io_reqs;
        std::vector<int> buf_fds;
        for (size_t s = 0u; s < plans.size(); ++s) {
            const ParsedGpuColumnPlan &pl = plans[s];
            if (pl.source_kind != MultiFileColumnSourceKind::PHYSICAL) continue;
            const int io_fd = pl.file_adapter->GetFileDescriptor();
            const int bfd = pl.file_adapter->GetBufferedFileDescriptor();
            if (io_fd < 0 || bfd < 0) return SetFailOpt(fail_reason, "invalid Parquet fd");
            auto push_io = [&](uint64_t fo, uint64_t fl, uint64_t so) {
                if (fl == 0ULL) return;
                TenzzaLakehouseIoReadReq r = {static_cast<int32_t>(io_fd), 0u, fo, fl, d_base + so};
                io_reqs.push_back(r);
                buf_fds.push_back(bfd);
            };
            if (pl.has_dict_page) push_io(pl.dict_file_off, pl.dict_comp_bytes, pl.dict_comp_slab_off);
            for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
                if (pl.pages[pi].has_v2_def) {
                    push_io(pl.pages[pi].def_file_off, pl.pages[pi].def_bytes, pl.pages[pi].def_slab_off);
                }
                push_io(pl.pages[pi].payload_file_off, pl.pages[pi].payload_comp_bytes, pl.pages[pi].comp_slab_off);
            }
        }
        if (!io_reqs.empty()) {
            bool staged = false;
            if (lapi.HasIoApi()) {
                for (size_t i = 0u; i < io_reqs.size(); ++i) fd_guard.Track(io_reqs[i].fd);
                IoTransportKind tr = IoTransportKind::PREAD;
                std::string ierr;
                staged = LakehouseGpuReadBatch(io_reqs.data(), io_reqs.size(), nullptr, device_id, &tr, &ierr);
                if (!staged) {
                    bool diff = false;
                    for (size_t i = 0u; i < io_reqs.size(); ++i) {
                        if (io_reqs[i].fd != buf_fds[i]) {
                            io_reqs[i].fd = buf_fds[i]; fd_guard.Track(buf_fds[i]); diff = true;
                        }
                    }
                    if (diff) staged = LakehouseGpuReadBatch(io_reqs.data(), io_reqs.size(), nullptr, device_id, &tr, &ierr);
                }
                if (staged) { telemetry.transport = tr; SetStorageIoTransport(IoTransportKindToName(tr)); }
            }
            if (!staged) {
                std::vector<uint8_t> h_slab(static_cast<size_t>(total_comp), 0u);
                for (size_t i = 0u; i < io_reqs.size(); ++i) {
                    const uint64_t so = static_cast<const uint8_t *>(io_reqs[i].d_dst_buf) - d_base;
                    if (!PreadExactHost(buf_fds[i], io_reqs[i].file_offset, h_slab.data() + so,
                                        static_cast<size_t>(io_reqs[i].byte_length))) {
                        return SetFailOpt(fail_reason, "host fallback pread failed for GPU slab");
                    }
                }
                d_comp_slab.CopyFromHost(h_slab.data(), total_comp);
            }
        }
    }

    if (total_uncomp > 0ULL) {
        if (!papi.HasGpuCodecApi()) return SetFailOpt(fail_reason, "GPU codec API unavailable");
        d_uncomp_slab.Allocate(total_uncomp, device_id);
        std::vector<TenzzaCodecPageDesc> descs;
        auto push_d = [&](uint64_t so, uint64_t doff, uint64_t cb, uint64_t ub, TenzzaBlockCodecKind c) {
            TenzzaCodecPageDesc d = {so, doff, static_cast<uint32_t>(cb), static_cast<uint32_t>(ub),
                                     static_cast<int32_t>(c), 0u};
            descs.push_back(d);
        };
        for (size_t s = 0u; s < plans.size(); ++s) {
            const ParsedGpuColumnPlan &pl = plans[s];
            if (pl.source_kind != MultiFileColumnSourceKind::PHYSICAL) continue;
            if (pl.has_dict_page && pl.dict_in_uncomp_slab && pl.dict_comp_bytes > 0ULL) {
                push_d(pl.dict_comp_slab_off, pl.dict_uncomp_slab_off, pl.dict_comp_bytes, pl.dict_uncomp_bytes, pl.dict_codec);
            }
            for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
                const ParsedGpuPageMeta &pm = pl.pages[pi];
                if (pm.in_uncomp_slab && pm.payload_comp_bytes > 0ULL) {
                    push_d(pm.comp_slab_off, pm.uncomp_slab_off, pm.payload_comp_bytes, pm.payload_uncomp_bytes, pm.outer_codec);
                }
            }
        }
        if (!descs.empty()) {
            const uint32_t nd = static_cast<uint32_t>(descs.size());
            std::vector<uint32_t> actual(nd, 0u);
            std::vector<int32_t> pstat(nd, 0);
            const int32_t rc = papi.gpu_decompress_batch(
                descs.data(), nd, d_comp_slab.As<uint8_t>(), d_comp_slab.SizeBytes(),
                d_uncomp_slab.As<uint8_t>(), d_uncomp_slab.SizeBytes(),
                TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE, nullptr,
                actual.data(), pstat.data());
            if (rc != TENZZA_CODEC_OK) return SetFailOpt(fail_reason, "D2D gpu_decompress_batch failed");
            for (uint32_t i = 0u; i < nd; ++i) {
                if (pstat[i] != TENZZA_CODEC_OK || actual[i] != descs[i].expected_uncompressed_bytes) {
                    return SetFailOpt(fail_reason, "D2D GPU decompression page failure");
                }
            }
            telemetry.gpu_decompressed_pages += nd;
            telemetry.used_gpu_codec = true;
            state.RecordKernelLaunch(nd);
        }
    }

    struct V1DefSlot { size_t s, pi; uint32_t len; };
    std::vector<V1DefSlot> v1_slots;
    const uint8_t *d_comp_ptr = total_comp > 0ULL ? d_comp_slab.As<uint8_t>() : nullptr;
    const uint8_t *d_uncomp_ptr = total_uncomp > 0ULL ? d_uncomp_slab.As<uint8_t>() : nullptr;
    for (size_t s = 0u; s < plans.size(); ++s) {
        if (plans[s].source_kind != MultiFileColumnSourceKind::PHYSICAL) continue;
        for (size_t pi = 0u; pi < plans[s].pages.size(); ++pi) {
            if (plans[s].pages[pi].needs_v1_def_readback && plans[s].pages[pi].payload_uncomp_bytes >= 4ULL) {
                v1_slots.push_back(V1DefSlot{s, pi, 0u});
            }
        }
    }
    if (!v1_slots.empty()) {
        if (papi.memcpy_d2h_batch != nullptr) {
            std::vector<TenzzaD2HSpan> spans(v1_slots.size());
            for (size_t i = 0u; i < v1_slots.size(); ++i) {
                spans[i].host_dst = &v1_slots[i].len;
                spans[i].device_src = d_uncomp_ptr + plans[v1_slots[i].s].pages[v1_slots[i].pi].uncomp_slab_off;
                spans[i].bytes = sizeof(uint32_t);
            }
            if (papi.memcpy_d2h_batch(spans.data(), spans.size(), device_id) != TENZZA_PRIM_OK) {
                return SetFailOpt(fail_reason, "batched V1 def_len readback failed");
            }
        } else {
            for (size_t i = 0u; i < v1_slots.size(); ++i) {
                if (papi.memcpy_d2h(&v1_slots[i].len,
                                    d_uncomp_ptr + plans[v1_slots[i].s].pages[v1_slots[i].pi].uncomp_slab_off,
                                    sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
                    return SetFailOpt(fail_reason, "V1 def_len readback failed");
                }
            }
        }
    }
    size_t v1_cur = 0u;

    for (size_t s = 0u; s < plans.size(); ++s) {
        const ParsedGpuColumnPlan &pl = plans[s];
        if (pl.source_kind == MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL) {
            out_cols[s] = MakeAllNullColumnOnGpu(pl.col_type, target_rows, device_id); continue;
        }
        if (pl.source_kind == MultiFileColumnSourceKind::HIVE_CONSTANT) {
            out_cols[s] = MakeConstantColumnOnGpu(pl.hive_value, pl.col_type, target_rows, device_id); continue;
        }
        const uint32_t col_rows = pl.decoded_row_count;
        if (col_rows == 0u) {
            out_cols[s] = AllocateDeviceColumn(pl.col_type, pl.dst_dtype, 0ULL, 0ULL, true, device_id); continue;
        }
        const uint8_t *d_dict_raw =
            (pl.has_dict_page && pl.dict_uncomp_bytes > 0ULL)
                ? (pl.dict_in_uncomp_slab ? (d_uncomp_ptr + pl.dict_uncomp_slab_off)
                                          : (d_comp_ptr + pl.dict_comp_slab_off)) : nullptr;
        const uint32_t dict_raw_len = d_dict_raw ? static_cast<uint32_t>(pl.dict_uncomp_bytes) : 0u;

        std::vector<TenzzaParquetPageDecodeReq> reqs;
        reqs.reserve(pl.pages.size());
        uint64_t sum_plain_v = 0ULL;
        for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
            const ParsedGpuPageMeta &pm = pl.pages[pi];
            TenzzaParquetPageDecodeReq req;
            std::memset(&req, 0, sizeof(req));
            req.num_values = pm.num_values;
            req.row_offset = pm.rg_row_start - pl.decoded_row_start;
            req.encoding = pm.gpu_encoding;
            req.physical_byte_width = pl.phys_width;
            if (pl.is_flba) req.flags |= kPqPageFlagIsFlba;
            const uint8_t *dp = (pm.payload_comp_bytes > 0ULL)
                                    ? (pm.in_uncomp_slab ? (d_uncomp_ptr + pm.uncomp_slab_off)
                                                         : (d_comp_ptr + pm.comp_slab_off)) : nullptr;
            const uint64_t plen = pm.payload_uncomp_bytes;
            if (pm.is_v2) {
                req.d_page_bytes = dp; req.page_byte_len = static_cast<uint32_t>(plen);
                if (pm.has_v2_def) {
                    req.d_def_bytes = d_comp_ptr + pm.def_slab_off;
                    req.def_byte_len = pm.def_bytes;
                    req.flags |= (kPqPageFlagHasNulls | kPqPageFlagIsV2Def);
                }
            } else if (pm.has_v1_uncomp_def || pm.needs_v1_def_readback) {
                uint64_t dtot = 0ULL;
                if (pm.has_v1_uncomp_def) {
                    dtot = 4ULL + pm.v1_uncomp_def_len;
                } else {
                    if (plen < 4ULL || v1_cur >= v1_slots.size() ||
                        v1_slots[v1_cur].s != s || v1_slots[v1_cur].pi != pi) {
                        return SetFailOpt(fail_reason, "V1 compressed def_len slot mismatch");
                    }
                    dtot = 4ULL + v1_slots[v1_cur++].len;
                    if (dtot > plen) return SetFailOpt(fail_reason, "V1 def_len exceeds page");
                }
                req.d_page_bytes = (plen > dtot) ? (dp + dtot) : nullptr;
                req.page_byte_len = static_cast<uint32_t>(plen - dtot);
                if (pm.has_v1_uncomp_def || !pm.known_no_null) {
                    req.d_def_bytes = dp; req.def_byte_len = static_cast<uint32_t>(dtot);
                    req.flags |= kPqPageFlagHasNulls;
                }
            } else {
                req.d_page_bytes = dp; req.page_byte_len = static_cast<uint32_t>(plen);
            }
            if (pm.gpu_encoding == TENZZA_PQ_ENC_PLAIN && pl.dst_dtype == TENZZA_DTYPE_VARCHAR) {
                sum_plain_v += req.page_byte_len;
            }
            reqs.push_back(req);
        }

        DeviceColumn col;
        const bool is_v = (pl.dst_dtype == TENZZA_DTYPE_VARCHAR);
        if (is_v && pl.all_pages_rle_dict && pl.has_dict_page) {
            if (pl.dict_num_values == 0u) {
                col = MakeAllNullColumnOnGpu(pl.col_type, col_rows, device_id);
            } else {
                const uint64_t m = pl.dict_num_values;
                if (dict_raw_len < m * 4ULL) return SetFailOpt(fail_reason, "corrupt Parquet dict page");
                const uint64_t dchars = dict_raw_len - m * 4ULL;
                DeviceBuffer d_dc(std::max<uint64_t>(16ULL, dchars), device_id);
                DeviceBuffer d_do((m + 1ULL) * sizeof(uint32_t), device_id);
                DeviceBuffer d_dl(m * sizeof(uint32_t), device_id);
                TenzzaParquetPageDecodeReq dreq; std::memset(&dreq, 0, sizeof(dreq));
                dreq.d_page_bytes = d_dict_raw; dreq.page_byte_len = dict_raw_len;
                dreq.num_values = pl.dict_num_values; dreq.encoding = TENZZA_PQ_ENC_PLAIN;
                TenzzaParquetColDecodeOut dout; std::memset(&dout, 0, sizeof(dout));
                dout.d_out_data = d_dc.Data(); dout.d_out_offsets = d_do.As<uint32_t>();
                dout.d_out_lengths = d_dl.As<uint32_t>(); dout.total_rows = m;
                dout.dst_dtype = TENZZA_DTYPE_VARCHAR; dout.out_data_cap_bytes = d_dc.SizeBytes();
                if (!ParquetGpuDecodePageBatch(&dreq, 1u, dout, nullptr, device_id, fail_reason)) return false;
                state.RecordKernelLaunch(1ULL);

                DeviceBuffer d_codes(static_cast<uint64_t>(col_rows) * sizeof(uint32_t), device_id);
                DeviceBuffer d_valid(BitmaskWordCount(col_rows) * sizeof(uint64_t), device_id);
                uint64_t nc = 0ULL;
                TenzzaParquetColDecodeOut cout; std::memset(&cout, 0, sizeof(cout));
                cout.d_out_valid_bits = d_valid.As<uint64_t>(); cout.d_out_offsets = d_codes.As<uint32_t>();
                cout.total_rows = col_rows; cout.dict_num_values = pl.dict_num_values;
                cout.dst_dtype = TENZZA_DTYPE_VARCHAR; cout.flags = kPqColFlagEmitDictCodesOnly;
                cout.h_out_null_count = &nc;
                if (!ParquetGpuDecodePageBatch(reqs.data(), reqs.size(), cout, nullptr, device_id, fail_reason)) {
                    return false;
                }
                state.RecordKernelLaunch(1ULL);
                InitDecodedColMeta(col, pl.col_type, TENZZA_DTYPE_VARCHAR, col_rows, dchars, nc,
                                   device_id, TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT, d_dc, d_valid);
                col.offsets = std::move(d_do); col.lengths = std::move(d_dl);
                col.dict_codes = std::move(d_codes); col.dict_cardinality = pl.dict_num_values;
                col = CanonicalizeTransientDictOnGpu(col, device_id);
            }
        } else if (is_v) {
            uint64_t cap = std::max<uint64_t>(16ULL, sum_plain_v);
            if (pl.has_dict_page) {
                cap = std::min<uint64_t>(256ULL << 20, std::max<uint64_t>(
                    cap, std::max<uint64_t>(static_cast<uint64_t>(dict_raw_len) * 4ULL,
                                            static_cast<uint64_t>(col_rows) * 32ULL)));
            }
            DeviceBuffer d_chars, d_offs((static_cast<uint64_t>(col_rows) + 1ULL) * sizeof(uint32_t), device_id);
            DeviceBuffer d_lens(static_cast<uint64_t>(col_rows) * sizeof(uint32_t), device_id);
            DeviceBuffer d_valid(BitmaskWordCount(col_rows) * sizeof(uint64_t), device_id);
            uint64_t nc = 0ULL; bool ok = false;
            for (int a = 0; a < 2; ++a) {
                d_chars.Allocate(cap, device_id);
                TenzzaParquetColDecodeOut co; std::memset(&co, 0, sizeof(co));
                co.d_out_data = d_chars.Data(); co.d_out_valid_bits = d_valid.As<uint64_t>();
                co.d_out_offsets = d_offs.As<uint32_t>(); co.d_out_lengths = d_lens.As<uint32_t>();
                co.d_dict_bytes = d_dict_raw; co.total_rows = col_rows;
                co.dict_byte_len = dict_raw_len; co.dict_num_values = pl.dict_num_values;
                co.dst_dtype = TENZZA_DTYPE_VARCHAR; co.out_data_cap_bytes = cap; co.h_out_null_count = &nc;
                int32_t st = TENZZA_OK;
                if (ParquetGpuDecodePageBatch(reqs.data(), reqs.size(), co, nullptr, device_id, fail_reason, &st)) {
                    ok = true; break;
                }
                if (st == TENZZA_ERR_BUFFER_TOO_SMALL && pl.has_dict_page && cap < (512ULL << 20)) {
                    cap = std::min<uint64_t>(512ULL << 20, cap * 4ULL); continue;
                }
                return false;
            }
            if (!ok) return false;
            state.RecordKernelLaunch(1ULL);
            uint32_t exact_b = 0u;
            if (papi.memcpy_d2h(&exact_b, d_offs.As<uint32_t>() + col_rows, sizeof(uint32_t),
                                device_id) != TENZZA_PRIM_OK) {
                return SetFailOpt(fail_reason, "failed to read final VARCHAR byte_count");
            }
            InitDecodedColMeta(col, pl.col_type, TENZZA_DTYPE_VARCHAR, col_rows, exact_b, nc,
                               device_id, TENZZA_STORAGE_FLAT, d_chars, d_valid);
            col.offsets = std::move(d_offs); col.lengths = std::move(d_lens);
        } else {
            const uint64_t db = static_cast<uint64_t>(col_rows) * DTypeElementBytes(pl.dst_dtype);
            DeviceBuffer d_data(std::max<uint64_t>(16ULL, db), device_id);
            DeviceBuffer d_valid(BitmaskWordCount(col_rows) * sizeof(uint64_t), device_id);
            uint64_t nc = 0ULL;
            TenzzaParquetColDecodeOut co; std::memset(&co, 0, sizeof(co));
            co.d_out_data = d_data.Data(); co.d_out_valid_bits = d_valid.As<uint64_t>();
            co.d_dict_bytes = d_dict_raw; co.total_rows = col_rows;
            co.dict_byte_len = dict_raw_len; co.dict_num_values = pl.dict_num_values;
            co.dst_dtype = static_cast<int32_t>(pl.dst_dtype); co.out_data_cap_bytes = db;
            co.h_out_null_count = &nc;
            if (!ParquetGpuDecodePageBatch(reqs.data(), reqs.size(), co, nullptr, device_id, fail_reason)) {
                return false;
            }
            state.RecordKernelLaunch(1ULL);
            InitDecodedColMeta(col, pl.col_type, pl.dst_dtype, col_rows, db, nc, device_id,
                               TENZZA_STORAGE_FLAT, d_data, d_valid);
        }
        if (has_row_window && (pl.decoded_row_start != win_lo || pl.decoded_row_count != target_rows)) {
            col = SliceDeviceColumnOnGpu(col, win_lo - pl.decoded_row_start, target_rows, device_id);
        }
        out_cols[s] = std::move(col);
    }
    telemetry.used_gpu_resident_decode = true;
    return true;
}

} // namespace

void PushFilterExpressionsToDirectStorageScan(ExecNode &scan_node,
                                              const vector<unique_ptr<Expression>> &expressions) {
    for (size_t i = 0u; i < expressions.size(); ++i) {
        if (expressions[i]) PushExprRecursive(scan_node, *expressions[i]);
    }
}

bool ScanDirectExternalStorageToDeviceTable(ExecRuntimeState &state, const ExecNode &scan_node,
                                            DeviceTable &out_table,
                                            DirectStorageScanTelemetry *telemetry_out,
                                            std::string *fail_reason) {
    out_table = DeviceTable();
    DirectStorageScanTelemetry local_tel;
    const DirectStorageScanSpec &spec = scan_node.direct_storage;
    if (state.device_id < 0) return SetFailOpt(fail_reason, "invalid GPU device_id");
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const LakehouseGpuApiTable &lapi = GetLakehouseGpuApi();
    if (!papi.HasCorePrimitives() || !lapi.HasParquetDecodeApi()) {
        return SetFailOpt(fail_reason, "GPU primitives or Parquet GPU decode ABI unavailable");
    }
    OpenedDirectStorageSource opened;
    std::string open_err;
    if (!OpenDirectStorageAdapters(state.exec_ctx.client, spec, opened, open_err) || !opened.source) {
        return SetFailOpt(fail_reason, open_err.empty() ? "OpenDirectStorageAdapters failed" : open_err);
    }
    if (opened.backend != StorageBackendKind::PARQUET && opened.backend != StorageBackendKind::ICEBERG) {
        return SetFailOpt(fail_reason, "non-Parquet backend uses direct fallback scan");
    }

    ScopedLakehouseFdReleaseSet fd_guard;
    CompressedStorageSource *source = opened.source;
    const uint32_t src_col_count = source->GetColumnCount();
    const uint32_t gpu_codec_caps = papi.HasGpuCodecApi() ? papi.gpu_codec_probe() : 0u;
    local_tel.backend = opened.backend;
    local_tel.transport = source->TransportKind();
    IoTransportKind probed_tr = local_tel.transport;
    if (lapi.HasIoApi() && LakehouseGpuProbeTransport(state.device_id, probed_tr)) {
        local_tel.transport = probed_tr;
    }

    vector<LogicalType> out_types = spec.output_types.empty() ? scan_node.output_types : spec.output_types;
    vector<ColumnIndex> proj_cidxs;
    if (!spec.projection_ids.empty()) {
        for (size_t i = 0u; i < spec.projection_ids.size(); ++i) {
            if (spec.projection_ids[i] >= spec.column_ids.size()) return SetFailOpt(fail_reason, "projection_id OOB");
            proj_cidxs.push_back(spec.column_ids[spec.projection_ids[i]]);
        }
    } else {
        proj_cidxs = spec.column_ids;
    }
    if (out_types.size() != proj_cidxs.size()) {
        if (!(out_types.empty() && proj_cidxs.size() == 1u && proj_cidxs[0].IsEmptyColumn())) {
            return SetFailOpt(fail_reason, "output_types mismatch with scan projection");
        }
        proj_cidxs.clear();
    }

    enum class OutPlanKind : uint8_t { PHYSICAL = 0, EMPTY = 1, ROW_ID = 2 };
    struct OutColSpec { OutPlanKind kind; uint32_t phys_col; LogicalType type; };
    std::vector<OutColSpec> out_plan(proj_cidxs.size());
    std::unordered_map<uint32_t, size_t> phys_to_s1, phys_to_s2;
    std::vector<uint32_t> s1_cols, s2_cols;
    auto add_s1 = [&](uint32_t pcol, size_t &slot) -> bool {
        if (pcol >= src_col_count || pcol >= spec.returned_types.size()) {
            return SetFailOpt(fail_reason, "Stage-1 physical column OOB");
        }
        auto it = phys_to_s1.find(pcol);
        if (it != phys_to_s1.end()) { slot = it->second; return true; }
        slot = s1_cols.size(); phys_to_s1[pcol] = slot; s1_cols.push_back(pcol); return true;
    };
    for (size_t i = 0u; i < proj_cidxs.size(); ++i) {
        const ColumnIndex &ci = proj_cidxs[i];
        out_plan[i].type = out_types[i]; out_plan[i].phys_col = 0u;
        if (ci.HasChildren()) return SetFailOpt(fail_reason, "nested subfield ineligible");
        if (ci.IsEmptyColumn()) out_plan[i].kind = OutPlanKind::EMPTY;
        else if (ci.IsRowIdColumn()) out_plan[i].kind = OutPlanKind::ROW_ID;
        else if (ci.IsVirtualColumn()) return SetFailOpt(fail_reason, "virtual column ineligible");
        else {
            out_plan[i].kind = OutPlanKind::PHYSICAL;
            out_plan[i].phys_col = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (out_plan[i].phys_col >= src_col_count || out_plan[i].phys_col >= spec.returned_types.size()) {
                return SetFailOpt(fail_reason, "projected physical column OOB");
            }
        }
    }

    struct S1Filter { uint32_t phys_col; size_t s1_slot; LogicalType col_type; const TableFilter *filter; };
    std::vector<S1Filter> bound_filters;
    vector<unique_ptr<Expression>> gpu_filter_exprs;
    if (spec.table_filters) {
        for (auto it = spec.table_filters->filters.begin(); it != spec.table_filters->filters.end(); ++it) {
            if (!it->second || ops_detail::IsTableFilterNoOpOptional(*it->second, 0)) continue;
            if (!ops_detail::IsTableFilterGpuExprSafe(*it->second, 0)) {
                return SetFailOpt(fail_reason, "TableFilter requires CPU fallback");
            }
            const uint32_t phys_col = static_cast<uint32_t>(it->first);
            size_t s1_slot = 0u;
            if (!add_s1(phys_col, s1_slot)) return false;
            S1Filter fs = {phys_col, s1_slot, spec.returned_types[phys_col], it->second.get()};
            auto ref = make_uniq<BoundReferenceExpression>(fs.col_type, fs.s1_slot);
            bool noop = false;
            auto expr = ops_detail::TableFilterToGpuExpression(*fs.filter, *ref, 0, noop);
            if (!noop && !expr) return SetFailOpt(fail_reason, "TableFilterToGpuExpression failed");
            bound_filters.push_back(fs);
            if (!noop && expr) gpu_filter_exprs.push_back(std::move(expr));
        }
    }

    struct MatchedSip { size_t sip_idx, s1_slot; TenzzaDType key_dtype; };
    std::vector<MatchedSip> matched_sips;
    const bool allow_sip = (state.EffectiveExecutionTier() == ExecutionTier::Tier2Spec) &&
                           scan_node.phys_plan.use_sip_bloom;
    if (GetNativeAnalyticalApi().HasHashJoinProbeBloomBitmask() && !state.active_sip_blooms.empty() &&
        allow_sip && state.forced_variant.empty() && scan_node.output_bindings.size() == out_plan.size()) {
        for (size_t si = 0u; si < state.active_sip_blooms.size(); ++si) {
            const ActiveSipBloomBinding &sb = state.active_sip_blooms[si];
            if (sb.applied || !sb.bloom || sb.bloom->device_id != state.device_id) continue;
            for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
                if (out_plan[oc].kind != OutPlanKind::PHYSICAL ||
                    PackSipBindingKey(scan_node.output_bindings[oc]) != sb.probe_binding_key) continue;
                TenzzaDType dt = TENZZA_DTYPE_I64;
                if (!TryMapLogicalTypeToBridgeDType(out_plan[oc].type, dt) || dt != sb.key_dtype) continue;
                size_t slot = 0u;
                if (add_s1(out_plan[oc].phys_col, slot)) matched_sips.push_back(MatchedSip{si, slot, dt});
                break;
            }
        }
    }
    for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
        if (out_plan[oc].kind == OutPlanKind::PHYSICAL && !phys_to_s1.count(out_plan[oc].phys_col) &&
            !phys_to_s2.count(out_plan[oc].phys_col)) {
            phys_to_s2[out_plan[oc].phys_col] = s2_cols.size();
            s2_cols.push_back(out_plan[oc].phys_col);
        }
    }

    shared_ptr<TenzzaStorageStatsState> owned_stats;
    TenzzaStorageStatsState *active_stats = CurrentStorageStatsState();
    if (!active_stats) {
        if (auto hs = GetOrCreateTenzzaState(state.exec_ctx.client)) {
            owned_stats = hs->GetOrCreateStorageStatsState(); active_stats = owned_stats.get();
        }
    }
    ScopedStorageStatsContext scoped_stats(active_stats);
    ResetStorageStats();
    SetStorageBackend(StorageBackendKindToName(opened.backend));
    SetStorageIoTransport(IoTransportKindToName(local_tel.transport));
    if (opened.manifest_files_pruned > 0) {
        local_tel.rg_pruned += opened.manifest_files_pruned;
        AddStorageRgPruned(opened.manifest_files_pruned);
    }

    const uint32_t block_count = source->GetBlockCount();
    std::vector<DeviceTable> rg_tables;
    uint64_t zero_col_rows_total = 0ULL;

    try {
        for (uint32_t blk = 0u; blk < block_count; ++blk) {
            bool block_pruned = false, have_range = false, have_page_ranges = false;
            uint64_t block_row_start = 0ULL;
            uint32_t block_row_count = 0u, local_rg = blk;
            size_t multi_fi = 0u;
            std::shared_ptr<ParquetDirectAdapter> holder;
            const ParquetDirectAdapter *file_ad =
                ResolveParquetFileAdapter(opened, blk, multi_fi, local_rg, holder);
            std::vector<ParquetRowRange> req_ranges;
            for (size_t fi = 0u; fi < bound_filters.size(); ++fi) {
                const S1Filter &bf = bound_filters[fi];
                StorageBlockStats st;
                if (source->GetBlockStats(blk, bf.phys_col, st)) {
                    if (!have_range) { block_row_start = st.row_start; block_row_count = st.row_count; have_range = true; }
                    if (!EvalDirectTableFilterOnBlockStats(*bf.filter, st, bf.col_type)) { block_pruned = true; break; }
                }
                if (!EvalDirectParquetBloomOnTableFilter(opened, blk, bf.phys_col, *bf.filter, bf.col_type)) {
                    block_pruned = true; break;
                }
                if (file_ad) {
                    uint32_t fcol = bf.phys_col; bool is_phys = true;
                    if (opened.parquet_multi) {
                        MultiFileColumnMapping m;
                        if (opened.parquet_multi->GetColumnMapping(multi_fi, bf.phys_col, m) &&
                            m.kind == MultiFileColumnSourceKind::PHYSICAL) fcol = m.phys_col_idx;
                        else is_phys = false;
                    }
                    ParquetPagePruneResult pr;
                    if (is_phys && PrunePagesForRowGroup(*file_ad, local_rg, fcol, *bf.filter, bf.col_type, pr) &&
                        pr.used_page_index) {
                        req_ranges = have_page_ranges ? IntersectParquetRowRanges(req_ranges, pr.surviving_row_ranges)
                                                      : pr.surviving_row_ranges;
                        have_page_ranges = true;
                        if (req_ranges.empty()) { block_pruned = true; break; }
                    }
                }
            }
            if (block_pruned) { local_tel.rg_pruned += 1ULL; AddStorageRgPruned(1); continue; }
            if (!have_range && src_col_count > 0u) {
                StorageBlockStats st;
                if (!source->GetBlockStats(blk, 0u, st)) return SetFailOpt(fail_reason, "GetBlockStats failed");
                block_row_start = st.row_start; block_row_count = st.row_count;
            }
            if (block_row_count == 0u) continue;

            bool has_win = false;
            uint32_t win_lo = 0u, win_hi = block_row_count;
            if (have_page_ranges && !req_ranges.empty()) {
                const uint64_t lo = req_ranges.front().row_start;
                const uint64_t hi = std::min<uint64_t>(req_ranges.back().row_end, block_row_count);
                if (lo < hi && (lo > 0ULL || hi < block_row_count)) {
                    has_win = true; win_lo = static_cast<uint32_t>(lo); win_hi = static_cast<uint32_t>(hi);
                }
            }
            const uint32_t active_rows = has_win ? (win_hi - win_lo) : block_row_count;
            const uint64_t active_start = block_row_start + win_lo;
            auto make_synth = [&](const OutColSpec &oc) -> DeviceColumn {
                if (oc.kind == OutPlanKind::ROW_ID) return MakeRowIdColumnOnGpu(active_start, active_rows, state.device_id);
                return (oc.type.InternalType() == PhysicalType::BOOL)
                           ? MakeConstantColumnOnGpu(Value::BOOLEAN(false), oc.type, active_rows, state.device_id)
                           : MakeAllNullColumnOnGpu(oc.type, active_rows, state.device_id);
            };
            if (s1_cols.empty() && s2_cols.empty()) {
                local_tel.rg_loaded += 1ULL; AddStorageRgLoaded(1); local_tel.rows_emitted += active_rows;
                if (out_plan.empty()) { zero_col_rows_total += active_rows; }
                else {
                    DeviceTable tbl; tbl.row_count = active_rows; tbl.device_id = state.device_id;
                    tbl.bindings = scan_node.output_bindings;
                    for (size_t oc = 0u; oc < out_plan.size(); ++oc) tbl.columns.push_back(make_synth(out_plan[oc]));
                    rg_tables.push_back(std::move(tbl));
                }
                continue;
            }

            std::vector<DeviceColumn> s1_dec, s2_dec;
            uint64_t s1_segs = 0ULL, s2_segs = 0ULL, surv = active_rows;
            bool have_sel = false;
            DeviceBuffer d_surv_ids;
            if (!s1_cols.empty()) {
                if (!DecodeParquetBatchColumnsToGpu(state, opened, blk, s1_cols, spec.returned_types,
                                                    block_row_count, has_win, win_lo, win_hi, gpu_codec_caps,
                                                    fd_guard, local_tel, s1_dec, s1_segs, fail_reason)) return false;
                DeviceTable s1_tbl; s1_tbl.row_count = active_rows; s1_tbl.device_id = state.device_id;
                for (size_t i = 0u; i < s1_dec.size(); ++i) {
                    s1_tbl.columns.push_back(ShareColumn(s1_dec[i]));
                    s1_tbl.bindings.push_back(ColumnBinding(0, i));
                }
                DeviceBuffer mask; bool has_mask = false;
                if (!gpu_filter_exprs.empty()) {
                    DeviceColumn pb = EvaluateConjunctionOnGpu(state, s1_tbl, gpu_filter_exprs, ExprLoweringSite::WHERE_FILTER);
                    mask = PackBoolColumnToBitmaskOnGpu(pb, state.device_id);
                    has_mask = true;
                }
                for (size_t mi = 0u; mi < matched_sips.size(); ++mi) {
                    const MatchedSip &ms = matched_sips[mi];
                    const ActiveSipBloomBinding &sb = state.active_sip_blooms[ms.sip_idx];
                    if (s1_tbl.columns[ms.s1_slot].IsStoreRef()) EnsureFlatOnGpu(s1_tbl.columns[ms.s1_slot], state.device_id);
                    TenzzaColumnView pv = s1_tbl.columns[ms.s1_slot].MakeView();
                    TenzzaTableDesc pd; std::memset(&pd, 0, sizeof(pd));
                    pd.num_cols = 1u; pd.row_count = s1_tbl.row_count; pd.cols = &pv;
                    TenzzaJoinKeySpec ks; std::memset(&ks, 0, sizeof(ks)); ks.cmp_op = TENZZA_JOIN_CMP_EQ;
                    DeviceBuffer sm(BitmaskWordCount(s1_tbl.row_count) * sizeof(uint64_t), state.device_id);
                    uint64_t ssurv = 0ULL;
                    DispatchJoinProbeBloomBitmask(*sb.bloom, pd, &ks, 1u,
                                                  has_mask ? mask.As<uint64_t>() : nullptr,
                                                  sm.As<uint64_t>(), &ssurv, state.device_id);
                    mask = std::move(sm); has_mask = true;
                }
                if (has_mask) {
                    d_surv_ids.Allocate(std::max<uint64_t>(1ULL, active_rows) * sizeof(int32_t), state.device_id);
                    if (papi.select_nonzero(nullptr, mask.As<uint64_t>(), active_rows,
                                            d_surv_ids.As<uint32_t>(), &surv, state.device_id) != TENZZA_PRIM_OK) {
                        return SetFailOpt(fail_reason, "select_nonzero failed");
                    }
                    have_sel = true;
                }
            }
            if (surv == 0ULL) {
                local_tel.rg_loaded += 1ULL; local_tel.compressed_segs_loaded += s1_segs;
                AddStorageRgLoaded(1); AddStorageCompressedSegsLoaded(static_cast<int64_t>(s1_segs));
                continue;
            }
            if (!s2_cols.empty() &&
                !DecodeParquetBatchColumnsToGpu(state, opened, blk, s2_cols, spec.returned_types,
                                                block_row_count, has_win, win_lo, win_hi, gpu_codec_caps,
                                                fd_guard, local_tel, s2_dec, s2_segs, fail_reason)) return false;
            local_tel.rg_loaded += 1ULL;
            local_tel.compressed_segs_loaded += (s1_segs + s2_segs);
            AddStorageRgLoaded(1);
            AddStorageCompressedSegsLoaded(static_cast<int64_t>(s1_segs + s2_segs));
            if (out_plan.empty()) { zero_col_rows_total += surv; local_tel.rows_emitted += surv; continue; }

            DeviceTable rg_tbl; rg_tbl.row_count = active_rows; rg_tbl.device_id = state.device_id;
            rg_tbl.bindings = scan_node.output_bindings;
            for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
                if (out_plan[oc].kind == OutPlanKind::PHYSICAL) {
                    auto it1 = phys_to_s1.find(out_plan[oc].phys_col);
                    rg_tbl.columns.push_back(ShareColumn(
                        (it1 != phys_to_s1.end()) ? s1_dec[it1->second] : s2_dec[phys_to_s2[out_plan[oc].phys_col]]));
                } else {
                    rg_tbl.columns.push_back(make_synth(out_plan[oc]));
                }
            }
            if (have_sel && surv < active_rows) {
                rg_tbl = GatherTable(rg_tbl, d_surv_ids.As<int32_t>(), surv, false, state.device_id);
            }
            local_tel.rows_emitted += rg_tbl.row_count;
            rg_tables.push_back(std::move(rg_tbl));
        }
        if (out_plan.empty()) {
            out_table = DeviceTable(); out_table.row_count = zero_col_rows_total;
            out_table.device_id = state.device_id; out_table.bindings = scan_node.output_bindings;
        } else if (rg_tables.empty()) {
            out_table = ops_detail::MakeEmptyTableFromSchema(out_types, scan_node.output_bindings, state.device_id);
        } else if (rg_tables.size() == 1u) {
            out_table = std::move(rg_tables[0]); out_table.bindings = scan_node.output_bindings;
        } else {
            out_table = ConcatDeviceTablesOnGpu(state, rg_tables, out_types, scan_node.output_bindings);
        }
    } catch (const InterruptException &) { throw; }
    catch (const GpuVramBudgetExceeded &) { throw; }
    catch (const OutOfMemoryException &) { throw; }
    catch (const std::exception &ex) {
        return SetFailOpt(fail_reason, std::string("GPU-resident scan fallback: ") + ex.what());
    }
    if (telemetry_out != nullptr) *telemetry_out = local_tel;
    for (size_t mi = 0u; mi < matched_sips.size(); ++mi) {
        state.active_sip_blooms[matched_sips[mi].sip_idx].applied = true;
    }
    state.stats.storage_backend = local_tel.backend;
    state.RecordVariant("scan.compressed_fixed", "point_select_fixed");
    return true;
}

} // namespace tenzza
} // namespace duckdb
