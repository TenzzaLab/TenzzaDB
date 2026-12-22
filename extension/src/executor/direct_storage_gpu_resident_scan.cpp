// SPDX-License-Identifier: Apache-2.0
// End-to-end zero-bounce Direct Storage GPU Resident Scan pipeline for local Parquet and
// delete-free local Iceberg tables:
//   Stage 0: ZoneMap + Split-Block Bloom + Page Index (ColumnIndex/OffsetIndex) metadata pruning
//   Stage 1: Filter-first column I/O (filter + active SIP bloom columns ONLY) directly to VRAM
//            via tenzza_lakehouse_io_read_batch -> D2D GPU decompress -> tenzza_parquet_decode_page_batch
//            -> GPU predicate evaluation (0 surviving rows skips Stage 2 completely!)
//   Stage 2: Surviving RG payload columns ONLY -> GPU VRAM DeviceTable (emitting
//            TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT for RLE_DICTIONARY VARCHAR columns and
//            GPU-constant columns for Hive/union_by_name partitions without host bounce).
// Strict -std=c++11; ZERO libcufile link dependency; ZERO vendor GPU headers.

#include "executor/direct_storage_gpu_scan.hpp"

#include "abi/column_bridge.hpp"
#include "abi/lakehouse_gpu_loader.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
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
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace duckdb {
namespace tenzza {

// ============================================================================
// Exported Bloom & Parent-FILTER Pushdown Helpers (Shared with direct_storage_gpu_scan.cpp)
// ============================================================================

bool EvalDirectParquetBloomOnTableFilter(const OpenedDirectStorageSource &opened, uint32_t blk,
                                         uint32_t phys_col, const TableFilter &tf,
                                         const LogicalType &col_type) {
    if (!opened.parquet_single && !opened.parquet_multi) {
        return true;
    }
    auto may_contain = [&](const Value &val) -> bool {
        if (opened.parquet_single) {
            return opened.parquet_single->MayContainEqualityValue(blk, phys_col, val, col_type);
        }
        return opened.parquet_multi->MayContainEqualityValue(blk, phys_col, val, col_type);
    };

    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        return !opt.child_filter ||
               EvalDirectParquetBloomOnTableFilter(opened, blk, phys_col, *opt.child_filter,
                                                   col_type);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] &&
                !EvalDirectParquetBloomOnTableFilter(opened, blk, phys_col,
                                                     *conj.child_filters[i], col_type)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const auto &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) { return true; }
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i] ||
                EvalDirectParquetBloomOnTableFilter(opened, blk, phys_col,
                                                    *conj.child_filters[i], col_type)) {
                return true;
            }
        }
        return false;
    }
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cmp = tf.Cast<ConstantFilter>();
        if (cmp.comparison_type == ExpressionType::COMPARE_EQUAL && !cmp.constant.IsNull()) {
            return may_contain(cmp.constant);
        }
        return true;
    }
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        if (inf.values.empty()) { return false; }
        for (idx_t i = 0; i < inf.values.size(); ++i) {
            if (!inf.values[i].IsNull() && may_contain(inf.values[i])) {
                return true;
            }
        }
        return false;
    }
    default:
        return true;
    }
}

namespace {

ExpressionType FlipComparisonOp(ExpressionType op) {
    switch (op) {
    case ExpressionType::COMPARE_EQUAL:                return ExpressionType::COMPARE_EQUAL;
    case ExpressionType::COMPARE_NOTEQUAL:             return ExpressionType::COMPARE_NOTEQUAL;
    case ExpressionType::COMPARE_LESSTHAN:             return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:    return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN:          return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default:                                           return ExpressionType::INVALID;
    }
}

bool IsSimpleCmpOp(ExpressionType op) {
    return op == ExpressionType::COMPARE_EQUAL || op == ExpressionType::COMPARE_NOTEQUAL ||
           op == ExpressionType::COMPARE_LESSTHAN ||
           op == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
           op == ExpressionType::COMPARE_GREATERTHAN ||
           op == ExpressionType::COMPARE_GREATERTHANOREQUALTO;
}

bool ResolveExprColToPhysIdx(const ExecNode &scan_node, const Expression &col_expr,
                             uint32_t &phys_col_out, LogicalType &col_type_out) {
    const DirectStorageScanSpec &spec = scan_node.direct_storage;
    idx_t out_pos = std::numeric_limits<idx_t>::max();
    if (col_expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const ColumnBinding &b = col_expr.Cast<BoundColumnRefExpression>().binding;
        for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
            if (scan_node.output_bindings[i] == b) {
                out_pos = static_cast<idx_t>(i);
                break;
            }
        }
    } else if (col_expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        out_pos = col_expr.Cast<BoundReferenceExpression>().index;
    } else {
        return false;
    }

    const idx_t cid_pos = spec.projection_ids.empty()
                              ? out_pos
                              : ((out_pos < spec.projection_ids.size())
                                     ? spec.projection_ids[out_pos]
                                     : std::numeric_limits<idx_t>::max());
    if (cid_pos >= spec.column_ids.size()) {
        return false;
    }
    const ColumnIndex &ci = spec.column_ids[cid_pos];
    if (ci.IsVirtualColumn() || ci.IsRowIdColumn() || ci.IsEmptyColumn() || ci.HasChildren()) {
        return false;
    }
    const idx_t phys = ci.GetPrimaryIndex();
    if (phys >= spec.returned_types.size()) {
        return false;
    }
    phys_col_out = static_cast<uint32_t>(phys);
    col_type_out = spec.returned_types[phys];
    return true;
}

bool TryCastConstForCol(const Value &src, const LogicalType &target_type, Value &out) {
    if (src.IsNull()) {
        return false;
    }
    if (src.type() == target_type) {
        out = src;
        return true;
    }
    try {
        out = src.DefaultCastAs(target_type);
        return !out.IsNull();
    } catch (...) {
        return false;
    }
}

void PushOneTableFilter(TableFilterSet &dst, uint32_t phys_col, unique_ptr<TableFilter> tf) {
    if (!tf) {
        return;
    }
    const idx_t key = static_cast<idx_t>(phys_col);
    auto it = dst.filters.find(key);
    if (it == dst.filters.end() || !it->second) {
        dst.filters[key] = std::move(tf);
        return;
    }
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
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right || !IsSimpleCmpOp(cmp.type)) {
            return false;
        }
        LogicalType col_type;
        if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            ResolveExprColToPhysIdx(scan_node, *cmp.left, phys_col_out, col_type)) {
            Value cv;
            if (!TryCastConstForCol(cmp.right->Cast<BoundConstantExpression>().value,
                                    col_type, cv)) {
                return false;
            }
            tf_out = make_uniq<ConstantFilter>(cmp.type, std::move(cv));
            return true;
        }
        if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            ResolveExprColToPhysIdx(scan_node, *cmp.right, phys_col_out, col_type)) {
            const ExpressionType flipped = FlipComparisonOp(cmp.type);
            Value cv;
            if (flipped == ExpressionType::INVALID ||
                !TryCastConstForCol(cmp.left->Cast<BoundConstantExpression>().value,
                                    col_type, cv)) {
                return false;
            }
            tf_out = make_uniq<ConstantFilter>(flipped, std::move(cv));
            return true;
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        LogicalType col_type;
        if (op.type == ExpressionType::OPERATOR_IS_NULL && op.children.size() == 1u &&
            op.children[0] &&
            ResolveExprColToPhysIdx(scan_node, *op.children[0], phys_col_out, col_type)) {
            tf_out = make_uniq<IsNullFilter>();
            return true;
        }
        if (op.type == ExpressionType::OPERATOR_IS_NOT_NULL && op.children.size() == 1u &&
            op.children[0] &&
            ResolveExprColToPhysIdx(scan_node, *op.children[0], phys_col_out, col_type)) {
            tf_out = make_uniq<IsNotNullFilter>();
            return true;
        }
        if (op.type == ExpressionType::COMPARE_IN && op.children.size() >= 2u && op.children[0] &&
            ResolveExprColToPhysIdx(scan_node, *op.children[0], phys_col_out, col_type)) {
            vector<Value> vals;
            vals.reserve(op.children.size() - 1u);
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    return false;
                }
                const Value &raw = op.children[i]->Cast<BoundConstantExpression>().value;
                if (raw.IsNull()) { continue; }
                Value cv;
                if (!TryCastConstForCol(raw, col_type, cv)) { return false; }
                vals.push_back(std::move(cv));
            }
            if (vals.empty()) { return false; }
            tf_out = make_uniq<InFilter>(std::move(vals));
            return true;
        }
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.type == ExpressionType::CONJUNCTION_OR && !conj.children.empty()) {
            auto or_tf = make_uniq<ConjunctionOrFilter>();
            bool have_col = false;
            uint32_t common_col = 0u;
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                uint32_t child_col = 0u;
                unique_ptr<TableFilter> child_tf;
                if (!conj.children[i] ||
                    !TryBuildSingleColFilter(scan_node, *conj.children[i], child_col, child_tf)) {
                    return false;
                }
                if (!have_col) {
                    common_col = child_col;
                    have_col = true;
                } else if (child_col != common_col) {
                    return false;
                }
                or_tf->child_filters.push_back(std::move(child_tf));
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
            if (conj.children[i]) { PushExprRecursive(scan_node, *conj.children[i]); }
        }
        return;
    }
    uint32_t phys_col = 0u;
    unique_ptr<TableFilter> tf;
    if (!TryBuildSingleColFilter(scan_node, expr, phys_col, tf) || !tf) {
        return;
    }
    if (!scan_node.direct_storage.table_filters) {
        scan_node.direct_storage.table_filters = make_uniq<TableFilterSet>();
    }
    PushOneTableFilter(*scan_node.direct_storage.table_filters, phys_col, std::move(tf));
}

// ============================================================================
// Zero-Bounce GPU-Resident Parquet Scan Implementation
// ============================================================================

static const uint16_t kPqPageFlagHasNulls = 1u << 0;
static const uint16_t kPqPageFlagIsV2Def = 1u << 1;
static const uint16_t kPqPageFlagIsFlba = 1u << 2;
static const uint32_t kPqColFlagEmitDictCodesOnly = 1u << 0;

bool SetFailOpt(std::string *out, const std::string &msg) {
    if (out != nullptr) {
        *out = msg;
    }
    return false;
}

uint32_t LoadU32LEHost(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

uint32_t CodecCapBit(TenzzaBlockCodecKind codec) {
    switch (codec) {
    case TENZZA_CODEC_SNAPPY:  return static_cast<uint32_t>(TENZZA_CODEC_CAP_SNAPPY);
    case TENZZA_CODEC_LZ4_RAW: return static_cast<uint32_t>(TENZZA_CODEC_CAP_LZ4_RAW);
    case TENZZA_CODEC_ZSTD:    return static_cast<uint32_t>(TENZZA_CODEC_CAP_ZSTD);
    case TENZZA_CODEC_GZIP:    return static_cast<uint32_t>(TENZZA_CODEC_CAP_GZIP);
    default:                   return static_cast<uint32_t>(TENZZA_CODEC_CAP_NONE);
    }
}

uint64_t AlignUp64(uint64_t v, uint64_t align) {
    return (v + (align - 1ULL)) & ~(align - 1ULL);
}

uint64_t GpuDTypeByteWidth(TenzzaDType dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL:
        return 1ULL;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 2ULL;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 4ULL;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 8ULL;
    case TENZZA_DTYPE_I128:
        return 16ULL;
    default:
        return 0ULL;
    }
}

class SliceReadTransport
    : public apache::thrift::transport::TVirtualTransport<SliceReadTransport> {
public:
    SliceReadTransport(const uint8_t *data, uint32_t len) : data_(data), len_(len), pos_(0u) {}
    bool isOpen() const override { return true; }
    bool peek() override { return pos_ < len_; }

    uint32_t read(uint8_t *buf, uint32_t len) {
        const uint32_t avail = len_ - pos_;
        const uint32_t take = (len < avail) ? len : avail;
        if (take > 0u) {
            std::memcpy(buf, data_ + pos_, take);
            pos_ += take;
        }
        return take;
    }

    uint32_t readAll(uint8_t *buf, uint32_t len) {
        if (len > len_ - pos_) {
            throw std::runtime_error("truncated Parquet PageHeader slice");
        }
        if (len > 0u) {
            std::memcpy(buf, data_ + pos_, len);
            pos_ += len;
        }
        return len;
    }

    uint32_t Position() const { return pos_; }

private:
    const uint8_t *data_;
    uint32_t len_;
    uint32_t pos_;
};

// Releases cached GDS cuFileHandle_t entries for any POSIX fd touched during this scan
// BEFORE ParquetDirectAdapter/ParquetMultiFileAdapter destructors close the fds.
class ScopedLakehouseFdReleaseSet {
public:
    ~ScopedLakehouseFdReleaseSet() {
        for (std::set<int>::const_iterator it = fds_.begin(); it != fds_.end(); ++it) {
            LakehouseGpuReleaseFd(static_cast<int32_t>(*it));
        }
    }
    void Track(int fd) {
        if (fd >= 0) { fds_.insert(fd); }
    }

private:
    std::set<int> fds_;
};

bool PreadExactHost(int fd, uint64_t offset, uint8_t *dst, size_t len) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    size_t done = 0u;
    while (done < len) {
        const ssize_t rc = ::pread(fd, dst + done, len - done,
                                   static_cast<off_t>(offset + static_cast<uint64_t>(done)));
        if (rc < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (rc == 0) { return false; }
        done += static_cast<size_t>(rc);
    }
    return true;
#else
    (void)fd; (void)offset; (void)dst; (void)len;
    return false;
#endif
}

bool ReadPageHeaderAtOffset(int buffered_fd, uint64_t file_offset, uint64_t max_avail,
                            duckdb_parquet::PageHeader &hdr_out, uint64_t &hdr_bytes_out,
                            std::vector<uint8_t> &peek_buf_out) {
    if (buffered_fd < 0 || max_avail == 0ULL) {
        return false;
    }
    static const size_t kTrySizes[4] = {512u, 4096u, 32768u, 262144u};
    for (int attempt = 0; attempt < 4; ++attempt) {
        const size_t want = static_cast<size_t>(
            std::min<uint64_t>(max_avail, static_cast<uint64_t>(kTrySizes[attempt])));
        peek_buf_out.resize(want);
        if (!PreadExactHost(buffered_fd, file_offset, peek_buf_out.data(), want)) {
            return false;
        }
        try {
            hdr_out = duckdb_parquet::PageHeader();
            std::shared_ptr<SliceReadTransport> slice(
                new SliceReadTransport(peek_buf_out.data(), static_cast<uint32_t>(want)));
            apache::thrift::protocol::TCompactProtocolT<SliceReadTransport> proto(slice);
            hdr_out.read(&proto);
            hdr_bytes_out = static_cast<uint64_t>(slice->Position());
            if (hdr_bytes_out > 0ULL && hdr_out.compressed_page_size >= 0 &&
                hdr_out.uncompressed_page_size >= 0) {
                return true;
            }
            return false;
        } catch (...) {
            if (static_cast<uint64_t>(want) >= max_avail) {
                return false;
            }
        }
    }
    return false;
}

bool IsGpuNativeFixedTypeSupported(const ParquetColumnInfo &ci, const LogicalType &col_type,
                                   TenzzaDType dst_dtype, uint16_t &phys_width_out,
                                   bool &is_flba_out) {
    phys_width_out = 0u;
    is_flba_out = false;
    if (ci.max_def_level > 1u || ci.max_rep_level > 0u || ci.is_nested) {
        return false;
    }
    if (dst_dtype == TENZZA_DTYPE_VARCHAR) {
        if (ci.physical_type != ParquetPhysicalType::BYTE_ARRAY) {
            return false;
        }
        phys_width_out = 0u;
        return true;
    }
    if (dst_dtype == TENZZA_DTYPE_BOOL) {
        if (ci.physical_type != ParquetPhysicalType::BOOLEAN) {
            return false;
        }
        phys_width_out = 1u;
        return true;
    }
    if (dst_dtype == TENZZA_DTYPE_F32) {
        if (ci.physical_type != ParquetPhysicalType::FLOAT) {
            return false;
        }
        phys_width_out = 4u;
        return true;
    }
    if (dst_dtype == TENZZA_DTYPE_F64) {
        if (ci.physical_type != ParquetPhysicalType::DOUBLE) {
            return false;
        }
        phys_width_out = 8u;
        return true;
    }
    if (ci.physical_type == ParquetPhysicalType::INT32) {
        phys_width_out = 4u;
        return true;
    }
    if (ci.physical_type == ParquetPhysicalType::INT64) {
        phys_width_out = 8u;
        return true;
    }
    if (ci.physical_type == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY &&
        (ci.is_decimal || col_type.id() == LogicalTypeId::DECIMAL) && ci.type_length > 0) {
        const uint32_t tl = static_cast<uint32_t>(ci.type_length);
        if (dst_dtype == TENZZA_DTYPE_I128 && tl <= 16u) {
            phys_width_out = static_cast<uint16_t>(tl);
            is_flba_out = true;
            return true;
        }
        if ((dst_dtype == TENZZA_DTYPE_I64 || dst_dtype == TENZZA_DTYPE_U64) && tl <= 8u) {
            phys_width_out = static_cast<uint16_t>(tl);
            is_flba_out = true;
            return true;
        }
        if ((dst_dtype == TENZZA_DTYPE_I8 || dst_dtype == TENZZA_DTYPE_I16 ||
             dst_dtype == TENZZA_DTYPE_I32 || dst_dtype == TENZZA_DTYPE_U8 ||
             dst_dtype == TENZZA_DTYPE_U16 || dst_dtype == TENZZA_DTYPE_U32) &&
            tl <= 4u) {
            phys_width_out = static_cast<uint16_t>(tl);
            is_flba_out = true;
            return true;
        }
        return false;
    }
    return false;
}

bool MapParquetPageEncodingToGpu(duckdb_parquet::Encoding::type enc, bool is_varchar,
                                 bool is_flba, TenzzaDType dst_dtype, uint16_t phys_width,
                                 uint16_t &gpu_enc_out) {
    switch (enc) {
    case duckdb_parquet::Encoding::PLAIN:
        gpu_enc_out = static_cast<uint16_t>(TENZZA_PQ_ENC_PLAIN);
        return true;
    case duckdb_parquet::Encoding::RLE_DICTIONARY:
    case duckdb_parquet::Encoding::PLAIN_DICTIONARY:
        gpu_enc_out = static_cast<uint16_t>(TENZZA_PQ_ENC_RLE_DICTIONARY);
        return true;
    case duckdb_parquet::Encoding::DELTA_BINARY_PACKED:
        if (is_varchar || is_flba || dst_dtype == TENZZA_DTYPE_BOOL ||
            dst_dtype == TENZZA_DTYPE_F32 || dst_dtype == TENZZA_DTYPE_F64 ||
            dst_dtype == TENZZA_DTYPE_I128) {
            return false;
        }
        gpu_enc_out = static_cast<uint16_t>(TENZZA_PQ_ENC_DELTA_BINARY_PACKED);
        return true;
    case duckdb_parquet::Encoding::BYTE_STREAM_SPLIT:
        if (is_varchar || is_flba || dst_dtype == TENZZA_DTYPE_BOOL) {
            return false;
        }
        if (phys_width != 2u && phys_width != 4u && phys_width != 8u && phys_width != 16u) {
            return false;
        }
        gpu_enc_out = static_cast<uint16_t>(TENZZA_PQ_ENC_BYTE_STREAM_SPLIT);
        return true;
    default:
        return false;
    }
}

struct ParsedGpuPageMeta {
    bool is_v2;
    bool known_no_null;
    bool has_v2_def;
    bool needs_v1_def_readback;
    uint16_t gpu_encoding;
    uint32_t num_values;
    uint32_t rg_row_start;
    TenzzaBlockCodecKind outer_codec;
    // File spans for value payload & optional uncompressed V2 def-levels.
    uint64_t payload_file_off;
    uint64_t payload_comp_bytes;
    uint64_t payload_uncomp_bytes;
    uint64_t def_file_off;
    uint32_t def_bytes;
    // Uncompressed V1 def_len pre-parsed during header scan (if outer_codec == NONE & max_def > 0).
    bool has_v1_uncomp_def;
    uint32_t v1_uncomp_def_len;
    // Slab offsets filled during staging.
    uint64_t comp_slab_off;
    uint64_t def_slab_off;
    uint64_t uncomp_slab_off;
    bool in_uncomp_slab;

    ParsedGpuPageMeta()
        : is_v2(false),
          known_no_null(false),
          has_v2_def(false),
          needs_v1_def_readback(false),
          gpu_encoding(0u),
          num_values(0u),
          rg_row_start(0u),
          outer_codec(TENZZA_CODEC_NONE),
          payload_file_off(0ULL),
          payload_comp_bytes(0ULL),
          payload_uncomp_bytes(0ULL),
          def_file_off(0ULL),
          def_bytes(0u),
          has_v1_uncomp_def(false),
          v1_uncomp_def_len(0u),
          comp_slab_off(0ULL),
          def_slab_off(0ULL),
          uncomp_slab_off(0ULL),
          in_uncomp_slab(false) {}
};

struct ParsedGpuColumnPlan {
    uint32_t logical_col;
    LogicalType col_type;
    TenzzaDType dst_dtype;
    MultiFileColumnSourceKind source_kind;
    Value hive_value;
    // Physical Parquet metadata
    const ParquetDirectAdapter *file_adapter;
    uint32_t file_col_idx;
    ParquetColumnInfo col_info;
    uint16_t phys_width;
    bool is_flba;
    bool has_dict_page;
    uint32_t dict_num_values;
    TenzzaBlockCodecKind dict_codec;
    uint64_t dict_file_off;
    uint64_t dict_comp_bytes;
    uint64_t dict_uncomp_bytes;
    uint64_t dict_comp_slab_off;
    uint64_t dict_uncomp_slab_off;
    bool dict_in_uncomp_slab;
    std::vector<ParsedGpuPageMeta> pages;
    uint32_t decoded_row_start;
    uint32_t decoded_row_count;
    bool all_pages_rle_dict;

    ParsedGpuColumnPlan()
        : logical_col(0u),
          col_type(LogicalType::INVALID),
          dst_dtype(TENZZA_DTYPE_I64),
          source_kind(MultiFileColumnSourceKind::PHYSICAL),
          file_adapter(nullptr),
          file_col_idx(0u),
          phys_width(0u),
          is_flba(false),
          has_dict_page(false),
          dict_num_values(0u),
          dict_codec(TENZZA_CODEC_NONE),
          dict_file_off(0ULL),
          dict_comp_bytes(0ULL),
          dict_uncomp_bytes(0ULL),
          dict_comp_slab_off(0ULL),
          dict_uncomp_slab_off(0ULL),
          dict_in_uncomp_slab(false),
          decoded_row_start(0u),
          decoded_row_count(0u),
          all_pages_rle_dict(true) {}
};

// Parses ONLY Thrift PageHeaders of one RowGroup column chunk (skipping compressed payloads),
// optionally keeping only pages overlapping [req_lo, req_hi) when selective page pruning is active.
bool ScanColumnPageHeadersForGpu(const ParquetDirectAdapter &file_ad, uint32_t local_rg,
                                 uint32_t file_col_idx, const LogicalType &col_type,
                                 TenzzaDType dst_dtype, uint32_t rg_row_count,
                                 bool has_row_window, uint32_t req_lo, uint32_t req_hi,
                                 uint32_t gpu_codec_caps, ParsedGpuColumnPlan &plan_out,
                                 std::string *fail_reason) {
    const ParquetColumnInfo *ci = file_ad.GetColumnInfo(file_col_idx);
    if (!ci) {
        return SetFailOpt(fail_reason, "missing ParquetColumnInfo");
    }
    plan_out.file_adapter = &file_ad;
    plan_out.file_col_idx = file_col_idx;
    plan_out.col_info = *ci;

    if (!IsGpuNativeFixedTypeSupported(*ci, col_type, dst_dtype, plan_out.phys_width,
                                       plan_out.is_flba)) {
        return SetFailOpt(fail_reason, "column type not eligible for GPU inner decoder");
    }

    ParquetRowGroupColumnSpan span;
    if (!file_ad.GetRowGroupFileSpan(local_rg, file_col_idx, span, fail_reason)) {
        return false;
    }
    if (span.outer_codec != TENZZA_CODEC_NONE &&
        (gpu_codec_caps & CodecCapBit(span.outer_codec)) == 0u) {
        return SetFailOpt(fail_reason, "outer codec unsupported by GPU codec backend");
    }

    StorageBlockStats rg_stats;
    const bool have_rg_stats = file_ad.GetBlockStats(local_rg, file_col_idx, rg_stats);
    const bool rg_no_null = (ci->max_def_level == 0u) || (have_rg_stats && !rg_stats.has_null);

    const int buffered_fd = file_ad.GetBufferedFileDescriptor();
    if (buffered_fd < 0) {
        return SetFailOpt(fail_reason, "invalid Parquet buffered file descriptor");
    }

    uint64_t pos = span.file_offset;
    const uint64_t end_pos = span.file_offset + span.byte_length;
    uint32_t rows_seen = 0u;
    std::vector<uint8_t> peek_buf;
    const bool is_varchar = (dst_dtype == TENZZA_DTYPE_VARCHAR);

    plan_out.pages.clear();
    plan_out.all_pages_rle_dict = true;
    bool have_sel_range = false;
    uint32_t sel_lo = 0u;
    uint32_t sel_hi = 0u;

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
            if (!hdr.__isset.dictionary_page_header || hdr.dictionary_page_header.num_values < 0) {
                return SetFailOpt(fail_reason, "invalid Parquet DICTIONARY_PAGE header");
            }
            if (plan_out.has_dict_page) {
                return SetFailOpt(fail_reason, "multiple dictionary pages in one column chunk");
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
            hdr.type != duckdb_parquet::PageType::DATA_PAGE_V2) {
            continue;
        }

        const bool is_v2 = (hdr.type == duckdb_parquet::PageType::DATA_PAGE_V2);
        if ((is_v2 && !hdr.__isset.data_page_header_v2) ||
            (!is_v2 && !hdr.__isset.data_page_header)) {
            return SetFailOpt(fail_reason, "missing Parquet DataPageHeader");
        }
        const int32_t p_vals_i32 = is_v2 ? hdr.data_page_header_v2.num_values
                                         : hdr.data_page_header.num_values;
        if (p_vals_i32 < 0) {
            return SetFailOpt(fail_reason, "negative DataPage num_values");
        }
        const uint32_t p_vals = static_cast<uint32_t>(p_vals_i32);
        const uint32_t page_row_start = rows_seen;
        const uint32_t page_row_end = page_row_start + p_vals;
        rows_seen = page_row_end;

        if (has_row_window) {
            if (page_row_end <= req_lo || page_row_start >= req_hi) {
                continue;
            }
        }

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
        if (gpu_enc != TENZZA_PQ_ENC_RLE_DICTIONARY) {
            plan_out.all_pages_rle_dict = false;
        }

        ParsedGpuPageMeta pm;
        pm.is_v2 = is_v2;
        pm.gpu_encoding = gpu_enc;
        pm.num_values = p_vals;
        pm.rg_row_start = page_row_start;

        if (is_v2) {
            const duckdb_parquet::DataPageHeaderV2 &v2 = hdr.data_page_header_v2;
            if (v2.repetition_levels_byte_length != 0 || v2.definition_levels_byte_length < 0 ||
                v2.num_nulls < 0) {
                return SetFailOpt(fail_reason, "unsupported DataPageHeaderV2 levels");
            }
            const uint64_t def_len = static_cast<uint64_t>(v2.definition_levels_byte_length);
            if (def_len > comp_sz || def_len > uncomp_sz ||
                def_len > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                return SetFailOpt(fail_reason, "DataPageHeaderV2 def_levels exceed page");
            }
            const bool v2_comp =
                (!v2.__isset.is_compressed || v2.is_compressed) &&
                (span.outer_codec != TENZZA_CODEC_NONE);
            pm.outer_codec = v2_comp ? span.outer_codec : TENZZA_CODEC_NONE;
            pm.payload_file_off = payload_off + def_len;
            pm.payload_comp_bytes = comp_sz - def_len;
            pm.payload_uncomp_bytes = uncomp_sz - def_len;
            pm.known_no_null = (ci->max_def_level == 0u || v2.num_nulls == 0 || rg_no_null);
            if (!pm.known_no_null) {
                if (def_len == 0ULL) {
                    return SetFailOpt(fail_reason, "V2 nullable page missing def_levels");
                }
                pm.has_v2_def = true;
                pm.def_file_off = payload_off;
                pm.def_bytes = static_cast<uint32_t>(def_len);
            }
        } else {
            const duckdb_parquet::DataPageHeader &v1 = hdr.data_page_header;
            if (ci->max_def_level > 0u &&
                v1.definition_level_encoding != duckdb_parquet::Encoding::RLE) {
                return SetFailOpt(fail_reason, "unsupported V1 def_level encoding");
            }
            const bool p_has_nc = v1.__isset.statistics && v1.statistics.__isset.null_count;
            pm.known_no_null = rg_no_null || (p_has_nc && v1.statistics.null_count == 0);
            pm.outer_codec = span.outer_codec;

            if (span.outer_codec == TENZZA_CODEC_NONE) {
                if (comp_sz != uncomp_sz) {
                    return SetFailOpt(fail_reason, "uncompressed V1 page size mismatch");
                }
                if (ci->max_def_level > 0u) {
                    if (uncomp_sz < 4ULL) {
                        return SetFailOpt(fail_reason, "truncated uncompressed V1 def_len");
                    }
                    uint32_t def_len = 0u;
                    if (hdr_bytes + 4ULL <= static_cast<uint64_t>(peek_buf.size())) {
                        def_len = LoadU32LEHost(peek_buf.data() + hdr_bytes);
                    } else {
                        uint8_t tmp4[4];
                        if (!PreadExactHost(buffered_fd, payload_off, tmp4, 4u)) {
                            return SetFailOpt(fail_reason, "failed to read V1 def_len");
                        }
                        def_len = LoadU32LEHost(tmp4);
                    }
                    if (4ULL + static_cast<uint64_t>(def_len) > uncomp_sz) {
                        return SetFailOpt(fail_reason, "uncompressed V1 def_len exceeds page");
                    }
                    if (pm.known_no_null) {
                        pm.payload_file_off = payload_off + 4ULL + static_cast<uint64_t>(def_len);
                        pm.payload_comp_bytes = uncomp_sz - 4ULL - static_cast<uint64_t>(def_len);
                        pm.payload_uncomp_bytes = pm.payload_comp_bytes;
                    } else {
                        pm.has_v1_uncomp_def = true;
                        pm.v1_uncomp_def_len = def_len;
                        pm.payload_file_off = payload_off;
                        pm.payload_comp_bytes = uncomp_sz;
                        pm.payload_uncomp_bytes = uncomp_sz;
                    }
                } else {
                    pm.payload_file_off = payload_off;
                    pm.payload_comp_bytes = uncomp_sz;
                    pm.payload_uncomp_bytes = uncomp_sz;
                }
            } else {
                pm.payload_file_off = payload_off;
                pm.payload_comp_bytes = comp_sz;
                pm.payload_uncomp_bytes = uncomp_sz;
                pm.needs_v1_def_readback = (ci->max_def_level > 0u);
            }
        }

        if (!have_sel_range) {
            sel_lo = page_row_start;
            sel_hi = page_row_end;
            have_sel_range = true;
        } else {
            if (page_row_start != sel_hi) {
                return SetFailOpt(fail_reason, "non-contiguous selected Parquet pages");
            }
            sel_hi = page_row_end;
        }
        plan_out.pages.push_back(pm);
    }

    if (!has_row_window && rows_seen != rg_row_count) {
        return SetFailOpt(fail_reason, "Parquet page row count mismatch");
    }
    if (has_row_window) {
        if (!have_sel_range || sel_lo > req_lo || sel_hi < req_hi) {
            return SetFailOpt(fail_reason, "selected Parquet pages do not cover required window");
        }
        plan_out.decoded_row_start = sel_lo;
        plan_out.decoded_row_count = sel_hi - sel_lo;
    } else {
        plan_out.decoded_row_start = 0u;
        plan_out.decoded_row_count = rg_row_count;
    }
    if (plan_out.pages.empty()) {
        plan_out.all_pages_rle_dict = false;
    }
    return true;
}

DeviceColumn MakeRowIdColumnOnGpu(uint64_t start_row, uint64_t count, int32_t device_id) {
    DeviceColumn col =
        AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, count, 0ULL, true, device_id);
    if (count == 0ULL) {
        return col;
    }
    TenzzaColumnView view = col.MakeMutableView();
    const PrimitivesApiTable &api = GetPrimitivesApi();
    const int32_t rc = api.elementwise_where(
        TENZZA_EW_ARANGE, nullptr, nullptr, nullptr, static_cast<int64_t>(start_row), 1LL,
        &view, device_id);
    if (rc != TENZZA_PRIM_OK) {
        throw InternalException("tenzza_prim_elementwise_where(ARANGE I64) failed: " +
                                std::to_string(rc));
    }
    col.has_nulls = false;
    return col;
}

DeviceColumn SliceDeviceColumnOnGpu(const DeviceColumn &src, uint32_t offset, uint32_t count,
                                    int32_t device_id) {
    if (offset == 0u && static_cast<uint64_t>(count) == src.row_count) {
        return ShareColumn(src);
    }
    DeviceBuffer ids = MakeArangeI32OnGpu(static_cast<int64_t>(offset),
                                          static_cast<uint64_t>(count), device_id);
    return GatherColumn(src, ids.As<int32_t>(), static_cast<uint64_t>(count), false, device_id);
}

// Decodes a batch of physical + synthetic Parquet columns for one RowGroup entirely on GPU VRAM:
//   Disk -> d_comp_slab (tenzza_lakehouse_io_read_batch) -> d_uncomp_slab (GPU D2D decompress)
//        -> DeviceColumn (tenzza_parquet_decode_page_batch)
// ZERO D2H payload bounce!
bool DecodeParquetBatchColumnsToGpu(ExecRuntimeState &state,
                                    const OpenedDirectStorageSource &opened, uint32_t blk,
                                    const std::vector<uint32_t> &batch_phys_cols,
                                    const vector<LogicalType> &returned_types,
                                    uint32_t rg_row_count, bool has_row_window,
                                    uint32_t win_lo, uint32_t win_hi, uint32_t gpu_codec_caps,
                                    ScopedLakehouseFdReleaseSet &fd_guard,
                                    DirectStorageScanTelemetry &telemetry,
                                    std::vector<DeviceColumn> &out_cols,
                                    uint64_t &segs_loaded_out, std::string *fail_reason) {
    out_cols.clear();
    out_cols.resize(batch_phys_cols.size());
    segs_loaded_out = 0ULL;
    if (batch_phys_cols.empty()) {
        return true;
    }

    const uint32_t target_rows = has_row_window ? (win_hi - win_lo) : rg_row_count;
    const int32_t device_id = state.device_id;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const LakehouseGpuApiTable &lapi = GetLakehouseGpuApi();

    size_t multi_file_idx = 0u;
    uint32_t local_rg = blk;
    std::shared_ptr<ParquetDirectAdapter> file_ad_holder;
    const ParquetDirectAdapter *file_ad = nullptr;
    if (opened.parquet_single) {
        file_ad = opened.parquet_single.get();
        local_rg = blk;
    } else if (opened.parquet_multi) {
        if (!opened.parquet_multi->ResolveBlockToFileRowGroup(blk, multi_file_idx, local_rg)) {
            return SetFailOpt(fail_reason, "failed to resolve multi-file block");
        }
        file_ad_holder = opened.parquet_multi->GetFileAdapter(multi_file_idx);
        file_ad = file_ad_holder.get();
    }

    std::vector<ParsedGpuColumnPlan> plans(batch_phys_cols.size());
    uint64_t total_comp_bytes = 0ULL;
    uint64_t total_uncomp_bytes = 0ULL;
    const uint64_t kMax32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

    for (size_t s = 0u; s < batch_phys_cols.size(); ++s) {
        const uint32_t lcol = batch_phys_cols[s];
        const LogicalType &col_type = returned_types[lcol];
        ParsedGpuColumnPlan &pl = plans[s];
        pl.logical_col = lcol;
        pl.col_type = col_type;

        if (col_type.id() == LogicalTypeId::SQLNULL) {
            pl.source_kind = MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL;
            continue;
        }
        if (!TryMapLogicalTypeToBridgeDType(col_type, pl.dst_dtype)) {
            return SetFailOpt(fail_reason, "unsupported GPU column type: " + col_type.ToString());
        }

        uint32_t file_col_idx = lcol;
        if (opened.parquet_multi) {
            MultiFileColumnMapping m;
            if (!opened.parquet_multi->GetColumnMapping(multi_file_idx, lcol, m)) {
                return SetFailOpt(fail_reason, "multi-file column mapping OOB");
            }
            pl.source_kind = m.kind;
            pl.hive_value = m.hive_value;
            if (m.kind != MultiFileColumnSourceKind::PHYSICAL) {
                segs_loaded_out += 1ULL;
                continue;
            }
            file_col_idx = m.phys_col_idx;
        }

        if (!file_ad) {
            return SetFailOpt(fail_reason, "missing ParquetDirectAdapter for physical column");
        }
        if (!ScanColumnPageHeadersForGpu(*file_ad, local_rg, file_col_idx, col_type, pl.dst_dtype,
                                         rg_row_count, has_row_window, win_lo, win_hi,
                                         gpu_codec_caps, pl, fail_reason)) {
            return false;
        }
        segs_loaded_out += static_cast<uint64_t>(pl.pages.size());

        // Reserve slab offsets (16-byte aligned) for dictionary page, V2 def-levels, and pages.
        if (pl.has_dict_page && pl.dict_comp_bytes > 0ULL) {
            if (pl.dict_comp_bytes > kMax32 || pl.dict_uncomp_bytes > kMax32) {
                return SetFailOpt(fail_reason, "Parquet dictionary page > 4 GiB");
            }
            pl.dict_comp_slab_off = AlignUp64(total_comp_bytes, 16ULL);
            total_comp_bytes = pl.dict_comp_slab_off + pl.dict_comp_bytes;
            if (pl.dict_codec != TENZZA_CODEC_NONE) {
                pl.dict_uncomp_slab_off = AlignUp64(total_uncomp_bytes, 16ULL);
                total_uncomp_bytes = pl.dict_uncomp_slab_off + pl.dict_uncomp_bytes;
                pl.dict_in_uncomp_slab = true;
            }
        }
        for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
            ParsedGpuPageMeta &pm = pl.pages[pi];
            if (pm.payload_comp_bytes > kMax32 || pm.payload_uncomp_bytes > kMax32) {
                return SetFailOpt(fail_reason, "Parquet data page > 4 GiB");
            }
            if (pm.has_v2_def && pm.def_bytes > 0u) {
                pm.def_slab_off = AlignUp64(total_comp_bytes, 16ULL);
                total_comp_bytes = pm.def_slab_off + static_cast<uint64_t>(pm.def_bytes);
            }
            if (pm.payload_comp_bytes > 0ULL) {
                pm.comp_slab_off = AlignUp64(total_comp_bytes, 16ULL);
                total_comp_bytes = pm.comp_slab_off + pm.payload_comp_bytes;
                if (pm.outer_codec != TENZZA_CODEC_NONE) {
                    pm.uncomp_slab_off = AlignUp64(total_uncomp_bytes, 16ULL);
                    total_uncomp_bytes = pm.uncomp_slab_off + pm.payload_uncomp_bytes;
                    pm.in_uncomp_slab = true;
                }
            }
        }
    }

    // 1. Direct Storage -> GPU VRAM staging via tenzza_lakehouse_io_read_batch (or single H2D).
    DeviceBuffer d_comp_slab;
    if (total_comp_bytes > 0ULL) {
        d_comp_slab.Allocate(total_comp_bytes, device_id);
        uint8_t *d_comp_base = d_comp_slab.As<uint8_t>();

        std::vector<TenzzaLakehouseIoReadReq> io_reqs;
        std::vector<int> buffered_fds;
        for (size_t s = 0u; s < plans.size(); ++s) {
            const ParsedGpuColumnPlan &pl = plans[s];
            if (pl.source_kind != MultiFileColumnSourceKind::PHYSICAL) { continue; }
            const int io_fd = pl.file_adapter->GetFileDescriptor();
            const int buf_fd = pl.file_adapter->GetBufferedFileDescriptor();
            if (io_fd < 0 || buf_fd < 0) {
                return SetFailOpt(fail_reason, "invalid Parquet fd for GPU read batch");
            }
            auto push_req = [&](uint64_t foff, uint64_t flen, uint64_t slab_off) {
                if (flen == 0ULL) { return; }
                TenzzaLakehouseIoReadReq req;
                req.fd = static_cast<int32_t>(io_fd);
                req.flags = 0u;
                req.file_offset = foff;
                req.byte_length = flen;
                req.d_dst_buf = d_comp_base + slab_off;
                io_reqs.push_back(req);
                buffered_fds.push_back(buf_fd);
            };
            if (pl.has_dict_page && pl.dict_comp_bytes > 0ULL) {
                push_req(pl.dict_file_off, pl.dict_comp_bytes, pl.dict_comp_slab_off);
            }
            for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
                const ParsedGpuPageMeta &pm = pl.pages[pi];
                if (pm.has_v2_def && pm.def_bytes > 0u) {
                    push_req(pm.def_file_off, static_cast<uint64_t>(pm.def_bytes), pm.def_slab_off);
                }
                if (pm.payload_comp_bytes > 0ULL) {
                    push_req(pm.payload_file_off, pm.payload_comp_bytes, pm.comp_slab_off);
                }
            }
        }

        if (!io_reqs.empty()) {
            bool staged_ok = false;
            if (lapi.HasIoApi()) {
                for (size_t i = 0u; i < io_reqs.size(); ++i) {
                    fd_guard.Track(static_cast<int>(io_reqs[i].fd));
                }
                IoTransportKind used_tr = IoTransportKind::PREAD;
                std::string io_err;
                staged_ok = LakehouseGpuReadBatch(io_reqs.data(),
                                                  static_cast<uint32_t>(io_reqs.size()),
                                                  nullptr, device_id, &used_tr, &io_err);
                if (!staged_ok) {
                    // Retry once with buffered fds if O_DIRECT rejected an unaligned tail.
                    bool any_diff = false;
                    for (size_t i = 0u; i < io_reqs.size(); ++i) {
                        if (io_reqs[i].fd != static_cast<int32_t>(buffered_fds[i])) {
                            io_reqs[i].fd = static_cast<int32_t>(buffered_fds[i]);
                            fd_guard.Track(buffered_fds[i]);
                            any_diff = true;
                        }
                    }
                    if (any_diff) {
                        staged_ok = LakehouseGpuReadBatch(io_reqs.data(),
                                                          static_cast<uint32_t>(io_reqs.size()),
                                                          nullptr, device_id, &used_tr, &io_err);
                    }
                }
                if (staged_ok) {
                    telemetry.transport = used_tr;
                    SetStorageIoTransport(IoTransportKindToName(used_tr));
                }
            }
            if (!staged_ok) {
                // Single coalesced host -> single H2D fallback when lakehouse I/O symbol is absent.
                std::vector<uint8_t> h_slab(static_cast<size_t>(total_comp_bytes), 0u);
                for (size_t i = 0u; i < io_reqs.size(); ++i) {
                    const uint64_t slab_off = static_cast<uint64_t>(
                        static_cast<const uint8_t *>(io_reqs[i].d_dst_buf) - d_comp_base);
                    if (!PreadExactHost(buffered_fds[i], io_reqs[i].file_offset,
                                        h_slab.data() + slab_off,
                                        static_cast<size_t>(io_reqs[i].byte_length))) {
                        return SetFailOpt(fail_reason, "host fallback pread failed for GPU slab");
                    }
                }
                d_comp_slab.CopyFromHost(h_slab.data(), total_comp_bytes);
            }
        }
    }

    // 2. Device-to-Device GPU Outer Block Decompression (ZERO D2H bounce!).
    DeviceBuffer d_uncomp_slab;
    if (total_uncomp_bytes > 0ULL) {
        if (!papi.HasGpuCodecApi()) {
            return SetFailOpt(fail_reason, "GPU codec API unavailable for compressed Parquet");
        }
        d_uncomp_slab.Allocate(total_uncomp_bytes, device_id);
        std::vector<TenzzaCodecPageDesc> decomp_descs;
        for (size_t s = 0u; s < plans.size(); ++s) {
            const ParsedGpuColumnPlan &pl = plans[s];
            if (pl.source_kind != MultiFileColumnSourceKind::PHYSICAL) { continue; }
            if (pl.has_dict_page && pl.dict_in_uncomp_slab && pl.dict_comp_bytes > 0ULL) {
                TenzzaCodecPageDesc d;
                d.src_offset = pl.dict_comp_slab_off;
                d.dst_offset = pl.dict_uncomp_slab_off;
                d.compressed_bytes = static_cast<uint32_t>(pl.dict_comp_bytes);
                d.expected_uncompressed_bytes = static_cast<uint32_t>(pl.dict_uncomp_bytes);
                d.codec = static_cast<int32_t>(pl.dict_codec);
                d.flags = 0u;
                decomp_descs.push_back(d);
            }
            for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
                const ParsedGpuPageMeta &pm = pl.pages[pi];
                if (pm.in_uncomp_slab && pm.payload_comp_bytes > 0ULL) {
                    TenzzaCodecPageDesc d;
                    d.src_offset = pm.comp_slab_off;
                    d.dst_offset = pm.uncomp_slab_off;
                    d.compressed_bytes = static_cast<uint32_t>(pm.payload_comp_bytes);
                    d.expected_uncompressed_bytes = static_cast<uint32_t>(pm.payload_uncomp_bytes);
                    d.codec = static_cast<int32_t>(pm.outer_codec);
                    d.flags = 0u;
                    decomp_descs.push_back(d);
                }
            }
        }
        if (!decomp_descs.empty()) {
            const uint32_t nd = static_cast<uint32_t>(decomp_descs.size());
            std::vector<uint32_t> actual_bytes(nd, 0u);
            std::vector<int32_t> page_status(nd, 0);
            const uint32_t d2d_flags =
                static_cast<uint32_t>(TENZZA_CODEC_FLAG_SRC_DEVICE) |
                static_cast<uint32_t>(TENZZA_CODEC_FLAG_DST_DEVICE);
            const int32_t rc = papi.gpu_decompress_batch(
                decomp_descs.data(), nd, d_comp_slab.As<uint8_t>(),
                static_cast<size_t>(d_comp_slab.SizeBytes()), d_uncomp_slab.As<uint8_t>(),
                static_cast<size_t>(d_uncomp_slab.SizeBytes()), d2d_flags, nullptr,
                actual_bytes.data(), page_status.data());
            if (rc != TENZZA_CODEC_OK) {
                return SetFailOpt(fail_reason,
                                  "D2D tenzza_codec_decompress_batch failed: " + std::to_string(rc));
            }
            for (uint32_t i = 0u; i < nd; ++i) {
                if (page_status[i] != TENZZA_CODEC_OK ||
                    actual_bytes[i] != decomp_descs[i].expected_uncompressed_bytes) {
                    return SetFailOpt(fail_reason,
                                      "D2D GPU decompression page failure at " + std::to_string(i));
                }
            }
            telemetry.gpu_decompressed_pages += static_cast<uint64_t>(nd);
            telemetry.used_gpu_codec = true;
            state.RecordKernelLaunch(static_cast<uint64_t>(nd));
        }
    }

    // 3. Tiny batched 4-byte def_len readback ONLY for compressed V1 nullable pages
    //    (4 bytes per page vs megabytes of payload; V2 and uncompressed V1 require 0 bytes).
    struct V1DefReadbackSlot {
        size_t col_slot;
        size_t page_idx;
        uint32_t def_len;
        V1DefReadbackSlot() : col_slot(0u), page_idx(0u), def_len(0u) {}
    };
    std::vector<V1DefReadbackSlot> v1_def_slots;
    const uint8_t *d_comp_ptr = total_comp_bytes > 0ULL ? d_comp_slab.As<uint8_t>() : nullptr;
    const uint8_t *d_uncomp_ptr = total_uncomp_bytes > 0ULL ? d_uncomp_slab.As<uint8_t>() : nullptr;

    for (size_t s = 0u; s < plans.size(); ++s) {
        const ParsedGpuColumnPlan &pl = plans[s];
        if (pl.source_kind != MultiFileColumnSourceKind::PHYSICAL) { continue; }
        for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
            const ParsedGpuPageMeta &pm = pl.pages[pi];
            if (pm.needs_v1_def_readback && pm.payload_uncomp_bytes >= 4ULL) {
                V1DefReadbackSlot slot;
                slot.col_slot = s;
                slot.page_idx = pi;
                v1_def_slots.push_back(slot);
            }
        }
    }
    if (!v1_def_slots.empty()) {
        if (papi.memcpy_d2h_batch != nullptr) {
            std::vector<TenzzaD2HSpan> spans(v1_def_slots.size());
            for (size_t i = 0u; i < v1_def_slots.size(); ++i) {
                const ParsedGpuPageMeta &pm =
                    plans[v1_def_slots[i].col_slot].pages[v1_def_slots[i].page_idx];
                spans[i].host_dst = &v1_def_slots[i].def_len;
                spans[i].device_src = d_uncomp_ptr + pm.uncomp_slab_off;
                spans[i].bytes = sizeof(uint32_t);
            }
            if (papi.memcpy_d2h_batch(spans.data(), static_cast<uint32_t>(spans.size()),
                                      device_id) != TENZZA_PRIM_OK) {
                return SetFailOpt(fail_reason, "batched V1 def_len readback failed");
            }
        } else {
            for (size_t i = 0u; i < v1_def_slots.size(); ++i) {
                const ParsedGpuPageMeta &pm =
                    plans[v1_def_slots[i].col_slot].pages[v1_def_slots[i].page_idx];
                if (papi.memcpy_d2h(&v1_def_slots[i].def_len, d_uncomp_ptr + pm.uncomp_slab_off,
                                    sizeof(uint32_t), device_id) != TENZZA_PRIM_OK) {
                    return SetFailOpt(fail_reason, "V1 def_len readback failed");
                }
            }
        }
    }
    size_t v1_slot_cursor = 0u;

    // 4. GPU-Native Inner Page Decoding via tenzza_parquet_decode_page_batch!
    for (size_t s = 0u; s < plans.size(); ++s) {
        const ParsedGpuColumnPlan &pl = plans[s];

        if (pl.source_kind == MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL) {
            out_cols[s] = MakeAllNullColumnOnGpu(pl.col_type, target_rows, device_id);
            continue;
        }
        if (pl.source_kind == MultiFileColumnSourceKind::HIVE_CONSTANT) {
            out_cols[s] = MakeConstantColumnOnGpu(pl.hive_value, pl.col_type, target_rows,
                                                  device_id);
            continue;
        }

        const uint32_t col_rows = pl.decoded_row_count;
        if (col_rows == 0u) {
            out_cols[s] =
                AllocateDeviceColumn(pl.col_type, pl.dst_dtype, 0ULL, 0ULL, true, device_id);
            continue;
        }

        const uint8_t *d_dict_raw = nullptr;
        uint32_t dict_raw_len = 0u;
        if (pl.has_dict_page && pl.dict_uncomp_bytes > 0ULL) {
            d_dict_raw = pl.dict_in_uncomp_slab ? (d_uncomp_ptr + pl.dict_uncomp_slab_off)
                                                : (d_comp_ptr + pl.dict_comp_slab_off);
            dict_raw_len = static_cast<uint32_t>(pl.dict_uncomp_bytes);
        }

        std::vector<TenzzaParquetPageDecodeReq> reqs;
        reqs.reserve(pl.pages.size());
        uint64_t sum_plain_varchar_bytes = 0ULL;

        for (size_t pi = 0u; pi < pl.pages.size(); ++pi) {
            const ParsedGpuPageMeta &pm = pl.pages[pi];
            TenzzaParquetPageDecodeReq req;
            std::memset(&req, 0, sizeof(req));
            req.num_values = pm.num_values;
            req.row_offset = pm.rg_row_start - pl.decoded_row_start;
            req.encoding = pm.gpu_encoding;
            req.physical_byte_width = pl.phys_width;
            req.dict_bit_width = 0u;
            if (pl.is_flba) {
                req.flags |= kPqPageFlagIsFlba;
            }

            const uint8_t *d_page_base = nullptr;
            uint64_t page_len = pm.payload_uncomp_bytes;
            if (pm.payload_comp_bytes > 0ULL) {
                d_page_base = pm.in_uncomp_slab ? (d_uncomp_ptr + pm.uncomp_slab_off)
                                                : (d_comp_ptr + pm.comp_slab_off);
            }

            if (pm.is_v2) {
                req.d_page_bytes = d_page_base;
                req.page_byte_len = static_cast<uint32_t>(page_len);
                if (pm.has_v2_def) {
                    req.d_def_bytes = d_comp_ptr + pm.def_slab_off;
                    req.def_byte_len = pm.def_bytes;
                    req.flags |= (kPqPageFlagHasNulls | kPqPageFlagIsV2Def);
                }
            } else if (pm.has_v1_uncomp_def) {
                const uint64_t def_total = 4ULL + static_cast<uint64_t>(pm.v1_uncomp_def_len);
                req.d_def_bytes = d_page_base;
                req.def_byte_len = static_cast<uint32_t>(def_total);
                req.flags |= kPqPageFlagHasNulls;
                req.d_page_bytes = (page_len > def_total) ? (d_page_base + def_total) : nullptr;
                req.page_byte_len = static_cast<uint32_t>(page_len - def_total);
            } else if (pm.needs_v1_def_readback) {
                if (page_len < 4ULL || v1_slot_cursor >= v1_def_slots.size() ||
                    v1_def_slots[v1_slot_cursor].col_slot != s ||
                    v1_def_slots[v1_slot_cursor].page_idx != pi) {
                    return SetFailOpt(fail_reason, "V1 compressed def_len slot mismatch");
                }
                const uint32_t def_len = v1_def_slots[v1_slot_cursor++].def_len;
                const uint64_t def_total = 4ULL + static_cast<uint64_t>(def_len);
                if (def_total > page_len) {
                    return SetFailOpt(fail_reason, "V1 compressed def_len exceeds page");
                }
                req.d_page_bytes = (page_len > def_total) ? (d_page_base + def_total) : nullptr;
                req.page_byte_len = static_cast<uint32_t>(page_len - def_total);
                if (!pm.known_no_null) {
                    req.d_def_bytes = d_page_base;
                    req.def_byte_len = static_cast<uint32_t>(def_total);
                    req.flags |= kPqPageFlagHasNulls;
                }
            } else {
                req.d_page_bytes = d_page_base;
                req.page_byte_len = static_cast<uint32_t>(page_len);
            }

            if (pm.gpu_encoding == TENZZA_PQ_ENC_PLAIN && pl.dst_dtype == TENZZA_DTYPE_VARCHAR) {
                sum_plain_varchar_bytes += static_cast<uint64_t>(req.page_byte_len);
            }
            reqs.push_back(req);
        }

        DeviceColumn col;
        const bool is_varchar = (pl.dst_dtype == TENZZA_DTYPE_VARCHAR);

        if (is_varchar && pl.all_pages_rle_dict && pl.has_dict_page) {
            // Zero-expansion GPU VARCHAR_DICT_TRANSIENT path!
            if (pl.dict_num_values == 0u) {
                col = MakeAllNullColumnOnGpu(pl.col_type, col_rows, device_id);
            } else {
                const uint64_t m_u64 = static_cast<uint64_t>(pl.dict_num_values);
                if (static_cast<uint64_t>(dict_raw_len) < m_u64 * 4ULL) {
                    return SetFailOpt(fail_reason, "corrupt Parquet VARCHAR dictionary page");
                }
                const uint64_t dict_char_bytes = static_cast<uint64_t>(dict_raw_len) - m_u64 * 4ULL;

                // 4a. Decode PLAIN BYTE_ARRAY dictionary page into GPU (chars, offs, lens).
                DeviceBuffer d_dict_chars(std::max<uint64_t>(16ULL, dict_char_bytes), device_id);
                DeviceBuffer d_dict_offs((m_u64 + 1ULL) * sizeof(uint32_t), device_id);
                DeviceBuffer d_dict_lens(m_u64 * sizeof(uint32_t), device_id);

                TenzzaParquetPageDecodeReq dict_req;
                std::memset(&dict_req, 0, sizeof(dict_req));
                dict_req.d_page_bytes = d_dict_raw;
                dict_req.page_byte_len = dict_raw_len;
                dict_req.num_values = pl.dict_num_values;
                dict_req.row_offset = 0u;
                dict_req.encoding = static_cast<uint16_t>(TENZZA_PQ_ENC_PLAIN);

                TenzzaParquetColDecodeOut dict_out;
                std::memset(&dict_out, 0, sizeof(dict_out));
                dict_out.d_out_data = d_dict_chars.Data();
                dict_out.d_out_offsets = d_dict_offs.As<uint32_t>();
                dict_out.d_out_lengths = d_dict_lens.As<uint32_t>();
                dict_out.total_rows = m_u64;
                dict_out.dst_dtype = static_cast<int32_t>(TENZZA_DTYPE_VARCHAR);
                dict_out.out_data_cap_bytes = d_dict_chars.SizeBytes();

                if (!ParquetGpuDecodePageBatch(&dict_req, 1u, dict_out, nullptr, device_id,
                                               fail_reason)) {
                    return false;
                }
                state.RecordKernelLaunch(1ULL);

                // 4b. Decode data pages into uint32 dict codes + validity bitmask ONLY.
                DeviceBuffer d_codes(static_cast<uint64_t>(col_rows) * sizeof(uint32_t), device_id);
                const uint64_t vwords = BitmaskWordCount(static_cast<uint64_t>(col_rows));
                DeviceBuffer d_valid(vwords * sizeof(uint64_t), device_id);
                uint64_t null_count = 0ULL;

                TenzzaParquetColDecodeOut codes_out;
                std::memset(&codes_out, 0, sizeof(codes_out));
                codes_out.d_out_valid_bits = d_valid.As<uint64_t>();
                codes_out.d_out_offsets = d_codes.As<uint32_t>();
                codes_out.total_rows = static_cast<uint64_t>(col_rows);
                codes_out.dict_num_values = pl.dict_num_values;
                codes_out.dst_dtype = static_cast<int32_t>(TENZZA_DTYPE_VARCHAR);
                codes_out.flags = kPqColFlagEmitDictCodesOnly;
                codes_out.h_out_null_count = &null_count;

                if (!ParquetGpuDecodePageBatch(reqs.data(), static_cast<uint32_t>(reqs.size()),
                                               codes_out, nullptr, device_id, fail_reason)) {
                    return false;
                }
                state.RecordKernelLaunch(1ULL);

                col.logical_type = pl.col_type;
                col.dtype = TENZZA_DTYPE_VARCHAR;
                col.row_count = static_cast<uint64_t>(col_rows);
                col.byte_count = dict_char_bytes;
                col.has_nulls = (null_count > 0ULL);
                col.device_id = device_id;
                col.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
                col.data = std::move(d_dict_chars);
                col.offsets = std::move(d_dict_offs);
                col.lengths = std::move(d_dict_lens);
                col.dict_codes = std::move(d_codes);
                if (col.has_nulls) {
                    col.valid_bits = std::move(d_valid);
                }
                col.dict_cardinality = pl.dict_num_values;
                col.dict_is_canonical = false;
                col.dict_is_sorted_lex = false;
                col = CanonicalizeTransientDictOnGpu(col, device_id);
            }
        } else if (is_varchar) {
            // Flat VARCHAR GPU decode (PLAIN or mixed RLE_DICTIONARY + PLAIN fallback pages).
            uint64_t cap_bytes = std::max<uint64_t>(16ULL, sum_plain_varchar_bytes);
            if (pl.has_dict_page) {
                const uint64_t dict_est =
                    std::max<uint64_t>(static_cast<uint64_t>(dict_raw_len) * 4ULL,
                                       static_cast<uint64_t>(col_rows) * 32ULL);
                cap_bytes = std::min<uint64_t>(256ULL * 1024ULL * 1024ULL,
                                               std::max<uint64_t>(cap_bytes, dict_est));
            }

            DeviceBuffer d_chars;
            DeviceBuffer d_offs((static_cast<uint64_t>(col_rows) + 1ULL) * sizeof(uint32_t),
                                device_id);
            DeviceBuffer d_lens(static_cast<uint64_t>(col_rows) * sizeof(uint32_t), device_id);
            const uint64_t vwords = BitmaskWordCount(static_cast<uint64_t>(col_rows));
            DeviceBuffer d_valid(vwords * sizeof(uint64_t), device_id);
            uint64_t null_count = 0ULL;

            bool decoded_ok = false;
            for (int attempt = 0; attempt < 2; ++attempt) {
                d_chars.Allocate(cap_bytes, device_id);
                TenzzaParquetColDecodeOut col_out;
                std::memset(&col_out, 0, sizeof(col_out));
                col_out.d_out_data = d_chars.Data();
                col_out.d_out_valid_bits = d_valid.As<uint64_t>();
                col_out.d_out_offsets = d_offs.As<uint32_t>();
                col_out.d_out_lengths = d_lens.As<uint32_t>();
                col_out.d_dict_bytes = d_dict_raw;
                col_out.total_rows = static_cast<uint64_t>(col_rows);
                col_out.dict_byte_len = dict_raw_len;
                col_out.dict_num_values = pl.dict_num_values;
                col_out.dst_dtype = static_cast<int32_t>(TENZZA_DTYPE_VARCHAR);
                col_out.out_data_cap_bytes = cap_bytes;
                col_out.h_out_null_count = &null_count;

                int32_t st = TENZZA_OK;
                if (ParquetGpuDecodePageBatch(reqs.data(), static_cast<uint32_t>(reqs.size()),
                                              col_out, nullptr, device_id, fail_reason, &st)) {
                    decoded_ok = true;
                    break;
                }
                if (st == TENZZA_ERR_BUFFER_TOO_SMALL && pl.has_dict_page &&
                    cap_bytes < 512ULL * 1024ULL * 1024ULL) {
                    cap_bytes = std::min<uint64_t>(512ULL * 1024ULL * 1024ULL, cap_bytes * 4ULL);
                    continue;
                }
                return false;
            }
            if (!decoded_ok) {
                return false;
            }
            state.RecordKernelLaunch(1ULL);

            // Read back ONLY the final 4-byte total byte count (d_offs[col_rows]).
            uint32_t exact_bytes = 0u;
            if (papi.memcpy_d2h(&exact_bytes, d_offs.As<uint32_t>() + col_rows, sizeof(uint32_t),
                                device_id) != TENZZA_PRIM_OK) {
                return SetFailOpt(fail_reason, "failed to read final VARCHAR byte_count");
            }

            col.logical_type = pl.col_type;
            col.dtype = TENZZA_DTYPE_VARCHAR;
            col.row_count = static_cast<uint64_t>(col_rows);
            col.byte_count = static_cast<uint64_t>(exact_bytes);
            col.has_nulls = (null_count > 0ULL);
            col.device_id = device_id;
            col.storage_kind = TENZZA_STORAGE_FLAT;
            col.data = std::move(d_chars);
            col.offsets = std::move(d_offs);
            col.lengths = std::move(d_lens);
            if (col.has_nulls) {
                col.valid_bits = std::move(d_valid);
            }
        } else {
            // Fixed-width GPU decode (PLAIN, RLE_DICTIONARY, DELTA_BINARY_PACKED, BYTE_STREAM_SPLIT).
            const uint64_t elem_w = GpuDTypeByteWidth(pl.dst_dtype);
            const uint64_t data_bytes = static_cast<uint64_t>(col_rows) * elem_w;
            DeviceBuffer d_data(std::max<uint64_t>(16ULL, data_bytes), device_id);
            const uint64_t vwords = BitmaskWordCount(static_cast<uint64_t>(col_rows));
            DeviceBuffer d_valid(vwords * sizeof(uint64_t), device_id);
            uint64_t null_count = 0ULL;

            TenzzaParquetColDecodeOut col_out;
            std::memset(&col_out, 0, sizeof(col_out));
            col_out.d_out_data = d_data.Data();
            col_out.d_out_valid_bits = d_valid.As<uint64_t>();
            col_out.d_dict_bytes = d_dict_raw;
            col_out.total_rows = static_cast<uint64_t>(col_rows);
            col_out.dict_byte_len = dict_raw_len;
            col_out.dict_num_values = pl.dict_num_values;
            col_out.dst_dtype = static_cast<int32_t>(pl.dst_dtype);
            col_out.out_data_cap_bytes = data_bytes;
            col_out.h_out_null_count = &null_count;

            if (!ParquetGpuDecodePageBatch(reqs.data(), static_cast<uint32_t>(reqs.size()),
                                           col_out, nullptr, device_id, fail_reason)) {
                return false;
            }
            state.RecordKernelLaunch(1ULL);

            col.logical_type = pl.col_type;
            col.dtype = pl.dst_dtype;
            col.row_count = static_cast<uint64_t>(col_rows);
            col.byte_count = data_bytes;
            col.has_nulls = (null_count > 0ULL);
            col.device_id = device_id;
            col.storage_kind = TENZZA_STORAGE_FLAT;
            col.data = std::move(d_data);
            if (col.has_nulls) {
                col.valid_bits = std::move(d_valid);
            }
        }

        if (has_row_window &&
            (pl.decoded_row_start != win_lo || pl.decoded_row_count != target_rows)) {
            col = SliceDeviceColumnOnGpu(col, win_lo - pl.decoded_row_start, target_rows,
                                         device_id);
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
        if (expressions[i]) {
            PushExprRecursive(scan_node, *expressions[i]);
        }
    }
}

bool ScanDirectExternalStorageToDeviceTable(ExecRuntimeState &state, const ExecNode &scan_node,
                                            DeviceTable &out_table,
                                            DirectStorageScanTelemetry *telemetry_out,
                                            std::string *fail_reason) {
    out_table = DeviceTable();
    DirectStorageScanTelemetry local_tel;
    const DirectStorageScanSpec &spec = scan_node.direct_storage;

    if (state.device_id < 0) {
        return SetFailOpt(fail_reason, "invalid GPU device_id");
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const LakehouseGpuApiTable &lapi = GetLakehouseGpuApi();
    if (!papi.HasCorePrimitives() || !lapi.HasParquetDecodeApi()) {
        return SetFailOpt(fail_reason, "GPU primitives or Parquet GPU decode ABI unavailable");
    }

    OpenedDirectStorageSource opened;
    std::string open_err;
    if (!OpenDirectStorageAdapters(state.exec_ctx.client, spec, opened, open_err) ||
        !opened.source) {
        return SetFailOpt(fail_reason,
                          open_err.empty() ? "OpenDirectStorageAdapters failed" : open_err);
    }

    // Vortex uses FastLanes/FSST/ALP CPU decoding; let caller use upgraded ScanDirectExternalStorage.
    if (opened.backend != StorageBackendKind::PARQUET &&
        opened.backend != StorageBackendKind::ICEBERG) {
        return SetFailOpt(fail_reason, "non-Parquet backend uses direct fallback scan");
    }

    ScopedLakehouseFdReleaseSet fd_guard;
    CompressedStorageSource *source = opened.source;
    const uint32_t src_col_count = source->GetColumnCount();
    const uint32_t gpu_codec_caps = papi.HasGpuCodecApi() ? papi.gpu_codec_probe() : 0u;

    local_tel.backend = opened.backend;
    local_tel.transport = source->TransportKind();
    IoTransportKind probed_gpu_tr = local_tel.transport;
    if (lapi.HasIoApi() && LakehouseGpuProbeTransport(state.device_id, probed_gpu_tr)) {
        local_tel.transport = probed_gpu_tr;
    }

    vector<LogicalType> out_types = spec.output_types;
    if (out_types.empty() && !scan_node.output_types.empty()) {
        out_types = scan_node.output_types;
    }
    vector<ColumnIndex> projected_cidxs;
    if (!spec.projection_ids.empty()) {
        projected_cidxs.reserve(spec.projection_ids.size());
        for (size_t i = 0u; i < spec.projection_ids.size(); ++i) {
            if (spec.projection_ids[i] >= spec.column_ids.size()) {
                return SetFailOpt(fail_reason, "projection_id OOB");
            }
            projected_cidxs.push_back(spec.column_ids[spec.projection_ids[i]]);
        }
    } else {
        projected_cidxs = spec.column_ids;
    }
    if (out_types.size() != projected_cidxs.size()) {
        if (!(out_types.empty() && projected_cidxs.size() == 1u &&
              projected_cidxs[0].IsEmptyColumn())) {
            return SetFailOpt(fail_reason, "output_types mismatch with scan projection");
        }
        projected_cidxs.clear();
    }

    enum class OutPlanKind : uint8_t { PHYSICAL = 0, EMPTY = 1, ROW_ID = 2 };
    struct OutColSpec {
        OutPlanKind kind;
        uint32_t phys_col;
        LogicalType type;
        OutColSpec() : kind(OutPlanKind::EMPTY), phys_col(0u), type(LogicalType::INVALID) {}
    };
    std::vector<OutColSpec> out_plan(projected_cidxs.size());
    std::unordered_map<uint32_t, size_t> phys_to_stage1;
    std::vector<uint32_t> stage1_cols;
    std::unordered_map<uint32_t, size_t> phys_to_stage2;
    std::vector<uint32_t> stage2_cols;

    auto add_stage1_col = [&](uint32_t pcol, size_t &slot_out) -> bool {
        if (pcol >= src_col_count || pcol >= spec.returned_types.size()) {
            return SetFailOpt(fail_reason, "Stage-1 physical column OOB");
        }
        auto it = phys_to_stage1.find(pcol);
        if (it != phys_to_stage1.end()) {
            slot_out = it->second;
            return true;
        }
        slot_out = stage1_cols.size();
        phys_to_stage1[pcol] = slot_out;
        stage1_cols.push_back(pcol);
        return true;
    };

    for (size_t i = 0u; i < projected_cidxs.size(); ++i) {
        const ColumnIndex &ci = projected_cidxs[i];
        out_plan[i].type = out_types[i];
        if (ci.HasChildren()) {
            return SetFailOpt(fail_reason, "nested subfield ineligible");
        }
        if (ci.IsEmptyColumn()) {
            out_plan[i].kind = OutPlanKind::EMPTY;
        } else if (ci.IsRowIdColumn()) {
            out_plan[i].kind = OutPlanKind::ROW_ID;
        } else if (ci.IsVirtualColumn()) {
            return SetFailOpt(fail_reason, "virtual column ineligible");
        } else {
            out_plan[i].kind = OutPlanKind::PHYSICAL;
            out_plan[i].phys_col = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (out_plan[i].phys_col >= src_col_count ||
                out_plan[i].phys_col >= spec.returned_types.size()) {
                return SetFailOpt(fail_reason, "projected physical column OOB");
            }
        }
    }

    // Collect Stage-1 pushed TableFilters and validate GPU-expression lowerability up front.
    struct Stage1FilterSpec {
        uint32_t phys_col;
        size_t stage1_slot;
        LogicalType col_type;
        const TableFilter *filter;
        Stage1FilterSpec() : phys_col(0u), stage1_slot(0u), filter(nullptr) {}
    };
    std::vector<Stage1FilterSpec> bound_filters;
    vector<unique_ptr<Expression>> gpu_filter_exprs;
    if (spec.table_filters) {
        for (auto it = spec.table_filters->filters.begin();
             it != spec.table_filters->filters.end(); ++it) {
            if (!it->second) { continue; }
            if (ops_detail::IsTableFilterNoOpOptional(*it->second, 0)) { continue; }
            if (!ops_detail::IsTableFilterGpuExprSafe(*it->second, 0)) {
                return SetFailOpt(fail_reason, "TableFilter requires CPU fallback evaluation");
            }
            Stage1FilterSpec fs;
            fs.phys_col = static_cast<uint32_t>(it->first);
            if (!add_stage1_col(fs.phys_col, fs.stage1_slot)) { return false; }
            fs.col_type = spec.returned_types[fs.phys_col];
            fs.filter = it->second.get();
            unique_ptr<Expression> col_ref =
                make_uniq<BoundReferenceExpression>(fs.col_type, fs.stage1_slot);
            bool is_noop = false;
            unique_ptr<Expression> expr =
                ops_detail::TableFilterToGpuExpression(*fs.filter, *col_ref, 0, is_noop);
            if (!is_noop && !expr) {
                return SetFailOpt(fail_reason, "TableFilterToGpuExpression failed");
            }
            bound_filters.push_back(fs);
            if (!is_noop && expr) {
                gpu_filter_exprs.push_back(std::move(expr));
            }
        }
    }

    // Match live join-build SIP Bloom filters pushed down along the probe spine into Stage 1!
    struct MatchedSipBloom {
        size_t sip_idx;
        size_t stage1_slot;
        TenzzaDType key_dtype;
    };
    std::vector<MatchedSipBloom> matched_sips;
    const NativeAnalyticalApiTable &ops_api = GetNativeAnalyticalApi();
    if (ops_api.HasHashJoinProbeBloomBitmask() && !state.active_sip_blooms.empty() &&
        !state.disable_specializations && state.forced_variant.empty() &&
        scan_node.output_bindings.size() == out_plan.size()) {
        for (size_t si = 0u; si < state.active_sip_blooms.size(); ++si) {
            const ActiveSipBloomBinding &sb = state.active_sip_blooms[si];
            if (sb.applied || !sb.bloom || sb.bloom->device_id != state.device_id) { continue; }
            for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
                if (out_plan[oc].kind != OutPlanKind::PHYSICAL) { continue; }
                if (PackSipBindingKey(scan_node.output_bindings[oc]) == sb.probe_binding_key) {
                    TenzzaDType col_dt = TENZZA_DTYPE_I64;
                    if (!TryMapLogicalTypeToBridgeDType(out_plan[oc].type, col_dt) ||
                        col_dt != sb.key_dtype) {
                        continue;
                    }
                    size_t s1_slot = 0u;
                    if (add_stage1_col(out_plan[oc].phys_col, s1_slot)) {
                        MatchedSipBloom ms;
                        ms.sip_idx = si;
                        ms.stage1_slot = s1_slot;
                        ms.key_dtype = sb.key_dtype;
                        matched_sips.push_back(ms);
                    }
                    break;
                }
            }
        }
    }

    // Partition remaining output columns into Stage 2 (NEVER read for 0-survivor RowGroups!).
    for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
        if (out_plan[oc].kind != OutPlanKind::PHYSICAL) { continue; }
        const uint32_t pcol = out_plan[oc].phys_col;
        if (phys_to_stage1.find(pcol) != phys_to_stage1.end()) { continue; }
        if (phys_to_stage2.find(pcol) == phys_to_stage2.end()) {
            phys_to_stage2[pcol] = stage2_cols.size();
            stage2_cols.push_back(pcol);
        }
    }

    // Set up storage telemetry scope.
    shared_ptr<TenzzaStorageStatsState> owned_stats_state;
    TenzzaStorageStatsState *active_stats = CurrentStorageStatsState();
    if (!active_stats) {
        if (auto hook_state = GetOrCreateTenzzaState(state.exec_ctx.client)) {
            owned_stats_state = hook_state->GetOrCreateStorageStatsState();
            active_stats = owned_stats_state.get();
        }
    }
    ScopedStorageStatsContext scoped_stats(active_stats);
    ResetStorageStats();
    SetStorageBackend(StorageBackendKindToName(opened.backend));
    SetStorageIoTransport(IoTransportKindToName(local_tel.transport));
    if (opened.manifest_files_pruned > 0) {
        local_tel.rg_pruned += static_cast<uint64_t>(opened.manifest_files_pruned);
        AddStorageRgPruned(opened.manifest_files_pruned);
    }

    const uint32_t block_count = source->GetBlockCount();
    std::vector<DeviceTable> rg_tables;
    uint64_t zero_col_rows_total = 0ULL;

    try {
        for (uint32_t blk = 0u; blk < block_count; ++blk) {
            // ================================================================
            // Stage 0: Metadata Pruning (ZoneMap + Split-Block Bloom + Page Index)
            // ================================================================
            bool block_pruned = false;
            bool have_range = false;
            uint64_t block_row_start = 0ULL;
            uint32_t block_row_count = 0u;

            size_t multi_fi = 0u;
            uint32_t local_rg = blk;
            std::shared_ptr<ParquetDirectAdapter> file_ad_holder;
            const ParquetDirectAdapter *file_ad = nullptr;
            if (opened.parquet_single) {
                file_ad = opened.parquet_single.get();
            } else if (opened.parquet_multi &&
                       opened.parquet_multi->ResolveBlockToFileRowGroup(blk, multi_fi, local_rg)) {
                file_ad_holder = opened.parquet_multi->GetFileAdapter(multi_fi);
                file_ad = file_ad_holder.get();
            }

            bool have_page_ranges = false;
            std::vector<ParquetRowRange> req_ranges;

            for (size_t fi = 0u; fi < bound_filters.size(); ++fi) {
                const Stage1FilterSpec &bf = bound_filters[fi];
                StorageBlockStats st;
                if (source->GetBlockStats(blk, bf.phys_col, st)) {
                    if (!have_range) {
                        block_row_start = st.row_start;
                        block_row_count = st.row_count;
                        have_range = true;
                    }
                    if (!EvalDirectTableFilterOnBlockStats(*bf.filter, st, bf.col_type)) {
                        block_pruned = true;
                        break;
                    }
                }
                if (!EvalDirectParquetBloomOnTableFilter(opened, blk, bf.phys_col, *bf.filter,
                                                         bf.col_type)) {
                    block_pruned = true;
                    break;
                }
                // Check Parquet ColumnIndex + OffsetIndex Page Index pruning.
                if (file_ad) {
                    uint32_t fcol = bf.phys_col;
                    bool is_phys_col = true;
                    if (opened.parquet_multi) {
                        MultiFileColumnMapping m;
                        if (opened.parquet_multi->GetColumnMapping(multi_fi, bf.phys_col, m) &&
                            m.kind == MultiFileColumnSourceKind::PHYSICAL) {
                            fcol = m.phys_col_idx;
                        } else {
                            is_phys_col = false;
                        }
                    }
                    if (is_phys_col) {
                        ParquetPagePruneResult pr;
                        if (PrunePagesForRowGroup(*file_ad, local_rg, fcol, *bf.filter,
                                                  bf.col_type, pr) &&
                            pr.used_page_index) {
                            if (pr.surviving_row_ranges.empty()) {
                                block_pruned = true;
                                break;
                            }
                            if (!have_page_ranges) {
                                req_ranges = pr.surviving_row_ranges;
                                have_page_ranges = true;
                            } else {
                                req_ranges =
                                    IntersectParquetRowRanges(req_ranges, pr.surviving_row_ranges);
                                if (req_ranges.empty()) {
                                    block_pruned = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if (block_pruned) {
                local_tel.rg_pruned += 1ULL;
                AddStorageRgPruned(1);
                continue;
            }
            if (!have_range) {
                if (src_col_count > 0u) {
                    StorageBlockStats st;
                    if (!source->GetBlockStats(blk, 0u, st)) {
                        return SetFailOpt(fail_reason, "GetBlockStats failed");
                    }
                    block_row_start = st.row_start;
                    block_row_count = st.row_count;
                }
            }
            if (block_row_count == 0u) {
                continue;
            }

            // Determine optional selective single contiguous row window from Page Index.
            bool has_row_window = false;
            uint32_t win_lo = 0u;
            uint32_t win_hi = block_row_count;
            if (have_page_ranges && !req_ranges.empty()) {
                const uint64_t lo64 = req_ranges.front().row_start;
                const uint64_t hi64 = std::min<uint64_t>(req_ranges.back().row_end,
                                                         static_cast<uint64_t>(block_row_count));
                if (lo64 < hi64 && (lo64 > 0ULL || hi64 < static_cast<uint64_t>(block_row_count))) {
                    has_row_window = true;
                    win_lo = static_cast<uint32_t>(lo64);
                    win_hi = static_cast<uint32_t>(hi64);
                }
            }
            const uint32_t active_rows = has_row_window ? (win_hi - win_lo) : block_row_count;
            const uint64_t active_row_start = block_row_start + static_cast<uint64_t>(win_lo);

            // Metadata-only COUNT(*) / synthetic-only RG fast path (0 data reads!).
            if (stage1_cols.empty() && stage2_cols.empty()) {
                local_tel.rg_loaded += 1ULL;
                AddStorageRgLoaded(1);
                if (out_plan.empty()) {
                    zero_col_rows_total += static_cast<uint64_t>(active_rows);
                    local_tel.rows_emitted += static_cast<uint64_t>(active_rows);
                } else {
                    DeviceTable tbl;
                    tbl.row_count = static_cast<uint64_t>(active_rows);
                    tbl.device_id = state.device_id;
                    tbl.bindings = scan_node.output_bindings;
                    tbl.columns.reserve(out_plan.size());
                    for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
                        if (out_plan[oc].kind == OutPlanKind::ROW_ID) {
                            tbl.columns.push_back(MakeRowIdColumnOnGpu(
                                active_row_start, static_cast<uint64_t>(active_rows),
                                state.device_id));
                        } else if (out_plan[oc].type.InternalType() == PhysicalType::BOOL) {
                            tbl.columns.push_back(MakeConstantColumnOnGpu(
                                Value::BOOLEAN(false), out_plan[oc].type,
                                static_cast<uint64_t>(active_rows), state.device_id));
                        } else {
                            tbl.columns.push_back(MakeAllNullColumnOnGpu(
                                out_plan[oc].type, static_cast<uint64_t>(active_rows),
                                state.device_id));
                        }
                    }
                    local_tel.rows_emitted += static_cast<uint64_t>(active_rows);
                    rg_tables.push_back(std::move(tbl));
                }
                continue;
            }

            // ================================================================
            // Stage 1: Filter-First Column I/O & GPU Predicate Evaluation
            // ================================================================
            std::vector<DeviceColumn> stage1_decoded;
            uint64_t stage1_segs = 0ULL;
            bool have_filter_selection = false;
            DeviceBuffer d_surv_ids;
            uint64_t surviving_rows = static_cast<uint64_t>(active_rows);

            if (!stage1_cols.empty()) {
                if (!DecodeParquetBatchColumnsToGpu(state, opened, blk, stage1_cols,
                                                    spec.returned_types, block_row_count,
                                                    has_row_window, win_lo, win_hi, gpu_codec_caps,
                                                    fd_guard, local_tel, stage1_decoded,
                                                    stage1_segs, fail_reason)) {
                    return false;
                }

                DeviceTable s1_tbl;
                s1_tbl.row_count = static_cast<uint64_t>(active_rows);
                s1_tbl.device_id = state.device_id;
                s1_tbl.columns.reserve(stage1_decoded.size());
                s1_tbl.bindings.reserve(stage1_decoded.size());
                for (size_t i = 0u; i < stage1_decoded.size(); ++i) {
                    s1_tbl.columns.push_back(ShareColumn(stage1_decoded[i]));
                    s1_tbl.bindings.push_back(ColumnBinding(0, static_cast<idx_t>(i)));
                }

                DeviceBuffer combined_mask;
                bool has_mask = false;

                if (!gpu_filter_exprs.empty()) {
                    DeviceColumn pred_bool = EvaluateConjunctionOnGpu(
                        state, s1_tbl, gpu_filter_exprs, ExprLoweringSite::WHERE_FILTER);
                    combined_mask = PackBoolColumnToBitmaskOnGpu(pred_bool, state.device_id);
                    has_mask = true;
                }

                // Probe live Join-Build SIP Bloom filters in Stage 1 before Stage 2 payload I/O!
                for (size_t mi = 0u; mi < matched_sips.size(); ++mi) {
                    const MatchedSipBloom &ms = matched_sips[mi];
                    const ActiveSipBloomBinding &sb = state.active_sip_blooms[ms.sip_idx];
                    if (s1_tbl.columns[ms.stage1_slot].IsStoreRef()) {
                        EnsureFlatOnGpu(s1_tbl.columns[ms.stage1_slot], state.device_id);
                    }
                    std::vector<TenzzaColumnView> pviews(1u);
                    pviews[0] = s1_tbl.columns[ms.stage1_slot].MakeView();
                    TenzzaTableDesc pdesc;
                    std::memset(&pdesc, 0, sizeof(pdesc));
                    pdesc.num_cols = 1u;
                    pdesc.row_count = s1_tbl.row_count;
                    pdesc.cols = pviews.data();
                    TenzzaJoinKeySpec kspec;
                    std::memset(&kspec, 0, sizeof(kspec));
                    kspec.build_col_idx = 0u;
                    kspec.probe_col_idx = 0u;
                    kspec.cmp_op = TENZZA_JOIN_CMP_EQ;
                    const uint64_t mwords = BitmaskWordCount(s1_tbl.row_count);
                    DeviceBuffer sip_mask(mwords * sizeof(uint64_t), state.device_id);
                    uint64_t sip_surv = 0ULL;
                    DispatchJoinProbeBloomBitmask(
                        *sb.bloom, pdesc, &kspec, 1u,
                        has_mask ? combined_mask.As<uint64_t>() : nullptr,
                        sip_mask.As<uint64_t>(), &sip_surv, state.device_id);
                    combined_mask = std::move(sip_mask);
                    has_mask = true;
                }

                if (has_mask) {
                    d_surv_ids.Allocate(
                        std::max<uint64_t>(1ULL, static_cast<uint64_t>(active_rows)) *
                            sizeof(int32_t),
                        state.device_id);
                    const int32_t sel_rc = papi.select_nonzero(
                        nullptr, combined_mask.As<uint64_t>(), static_cast<uint64_t>(active_rows),
                        d_surv_ids.As<uint32_t>(), &surviving_rows, state.device_id);
                    if (sel_rc != TENZZA_PRIM_OK) {
                        return SetFailOpt(fail_reason,
                                          "tenzza_prim_select_nonzero failed: " +
                                              std::to_string(sel_rc));
                    }
                    have_filter_selection = true;
                }
            }

            // Filter-First short-circuit: 0 surviving rows -> SKIP Stage 2 I/O completely!!
            if (surviving_rows == 0ULL) {
                local_tel.rg_loaded += 1ULL;
                local_tel.compressed_segs_loaded += stage1_segs;
                AddStorageRgLoaded(1);
                AddStorageCompressedSegsLoaded(static_cast<int64_t>(stage1_segs));
                continue;
            }

            // ================================================================
            // Stage 2: Surviving RG Payload Columns ONLY
            // ================================================================
            std::vector<DeviceColumn> stage2_decoded;
            uint64_t stage2_segs = 0ULL;
            if (!stage2_cols.empty()) {
                if (!DecodeParquetBatchColumnsToGpu(state, opened, blk, stage2_cols,
                                                    spec.returned_types, block_row_count,
                                                    has_row_window, win_lo, win_hi, gpu_codec_caps,
                                                    fd_guard, local_tel, stage2_decoded,
                                                    stage2_segs, fail_reason)) {
                    return false;
                }
            }

            const uint64_t total_blk_segs = stage1_segs + stage2_segs;
            local_tel.rg_loaded += 1ULL;
            local_tel.compressed_segs_loaded += total_blk_segs;
            AddStorageRgLoaded(1);
            AddStorageCompressedSegsLoaded(static_cast<int64_t>(total_blk_segs));

            if (out_plan.empty()) {
                zero_col_rows_total += surviving_rows;
                local_tel.rows_emitted += surviving_rows;
                continue;
            }

            // Assemble full RG DeviceTable purely on GPU.
            DeviceTable rg_tbl;
            rg_tbl.row_count = static_cast<uint64_t>(active_rows);
            rg_tbl.device_id = state.device_id;
            rg_tbl.bindings = scan_node.output_bindings;
            rg_tbl.columns.reserve(out_plan.size());

            for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
                if (out_plan[oc].kind == OutPlanKind::PHYSICAL) {
                    const uint32_t pcol = out_plan[oc].phys_col;
                    auto it1 = phys_to_stage1.find(pcol);
                    if (it1 != phys_to_stage1.end()) {
                        rg_tbl.columns.push_back(ShareColumn(stage1_decoded[it1->second]));
                    } else {
                        const size_t s2_slot = phys_to_stage2[pcol];
                        rg_tbl.columns.push_back(ShareColumn(stage2_decoded[s2_slot]));
                    }
                } else if (out_plan[oc].kind == OutPlanKind::ROW_ID) {
                    rg_tbl.columns.push_back(MakeRowIdColumnOnGpu(
                        active_row_start, static_cast<uint64_t>(active_rows), state.device_id));
                } else if (out_plan[oc].type.InternalType() == PhysicalType::BOOL) {
                    rg_tbl.columns.push_back(MakeConstantColumnOnGpu(
                        Value::BOOLEAN(false), out_plan[oc].type,
                        static_cast<uint64_t>(active_rows), state.device_id));
                } else {
                    rg_tbl.columns.push_back(MakeAllNullColumnOnGpu(
                        out_plan[oc].type, static_cast<uint64_t>(active_rows), state.device_id));
                }
            }

            // Compact on GPU when filter eliminated rows (GatherTable keeps VARCHAR_DICT_TRANSIENT
            // zero-copy by gathering only uint32 codes!).
            if (have_filter_selection && surviving_rows < static_cast<uint64_t>(active_rows)) {
                rg_tbl = GatherTable(rg_tbl, d_surv_ids.As<int32_t>(), surviving_rows, false,
                                     state.device_id);
            }

            local_tel.rows_emitted += rg_tbl.row_count;
            rg_tables.push_back(std::move(rg_tbl));
        }

        // Combine surviving RowGroup DeviceTables strictly on GPU VRAM.
        if (out_plan.empty()) {
            out_table = DeviceTable();
            out_table.row_count = zero_col_rows_total;
            out_table.device_id = state.device_id;
            out_table.bindings = scan_node.output_bindings;
        } else if (rg_tables.empty()) {
            out_table = ops_detail::MakeEmptyTableFromSchema(out_types, scan_node.output_bindings,
                                                 state.device_id);
        } else if (rg_tables.size() == 1u) {
            out_table = std::move(rg_tables[0]);
            out_table.bindings = scan_node.output_bindings;
        } else {
            out_table = ConcatDeviceTablesOnGpu(state, rg_tables, out_types,
                                                scan_node.output_bindings);
        }
    } catch (const std::exception &ex) {
        return SetFailOpt(fail_reason, std::string("GPU-resident scan fallback: ") + ex.what());
    }

    if (telemetry_out != nullptr) {
        *telemetry_out = local_tel;
    }
    for (size_t mi = 0u; mi < matched_sips.size(); ++mi) {
        state.active_sip_blooms[matched_sips[mi].sip_idx].applied = true;
    }
    state.stats.storage_backend = local_tel.backend;
    state.RecordVariant("scan.compressed_fixed", "point_select_fixed");
    return true;
}

} // namespace tenzza
} // namespace duckdb
