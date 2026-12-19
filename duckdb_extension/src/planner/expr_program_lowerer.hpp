// SPDX-License-Identifier: Apache-2.0
// DuckDB 1.3.0 C++11 expression DAG lowerer into compact <2 KB TqexExprProgramDesc,
// extracted LoweredStringOp descriptors (TqexLikePatternDesc / TqexStringSliceDesc),
// mandatory binary-collation fail-closed guard, variant recommendation, and error mapping.
#pragma once

#include "runtime/kernel_registry.hpp"
#include "tqex_expr_engine_c_api.h"
#include "tqex_string_engine_c_api.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {

class BoundCaseExpression;
class BoundCastExpression;
class BoundComparisonExpression;
class BoundConstantExpression;
class BoundFunctionExpression;
class BoundOperatorExpression;

namespace tqex {

// Bit masks for TqexExprInstr::flags and TqexExprProgramDesc::flags.
enum {
    TQEX_EXPR_INSTR_FLAG_CONST_NULL = 0x01u,
    TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW = 0x02u,
    TQEX_EXPR_INSTR_FLAG_UTF8 = 0x04u,

    TQEX_EXPR_PROG_FLAG_USES_INT128 = 0x01u,
    TQEX_EXPR_PROG_FLAG_PRODUCES_VARCHAR = 0x02u,
};

enum class ExprLoweringSite : uint8_t {
    PROJECTION = 0,
    WHERE_FILTER = 1,
    GROUP_BY_KEY = 2,
    AGG_INPUT = 3,
    AGG_FILTER = 4,
    HAVING_FILTER = 5,
    JOIN_RESIDUAL = 6,
};

struct ExprInputColumn {
    ColumnBinding binding;
    idx_t ref_index;
    bool is_bound_ref;
    LogicalType logical_type;
    TqexTcrDType tcr_dtype;
    uint8_t decimal_width;
    uint8_t decimal_scale;

    ExprInputColumn()
        : binding(0, 0),
          ref_index(0),
          is_bound_ref(false),
          logical_type(LogicalType::INVALID),
          tcr_dtype(TQEX_TCR_I64),
          decimal_width(0),
          decimal_scale(0) {}
};

// Self-contained string operation extracted during expression lowering.
// Keeps pattern/wildcard buffers owned and rebinds raw C-API pointers on copy/move.
struct LoweredStringOp {
    TqexStringOpKind op_kind;
    TqexStringVariantHint recommended_variant;
    uint8_t input_col_index;
    bool has_like_desc;
    bool has_slice_desc;
    bool has_wildcard;
    bool has_capture_spec;
    std::vector<uint8_t> pattern_storage;
    std::vector<uint8_t> wildcard_storage;
    TqexLikePatternDesc like_desc;
    TqexStringSliceDesc slice_desc;
    TqexDelimitedCaptureSpec capture_spec;

    LoweredStringOp()
        : op_kind(TQEX_STR_OP_EQ),
          recommended_variant(TQEX_STR_VARIANT_AUTO),
          input_col_index(0),
          has_like_desc(false),
          has_slice_desc(false),
          has_wildcard(false),
          has_capture_spec(false) {
        std::memset(&like_desc, 0, sizeof(like_desc));
        std::memset(&slice_desc, 0, sizeof(slice_desc));
        std::memset(&capture_spec, 0, sizeof(capture_spec));
    }

    LoweredStringOp(const LoweredStringOp &other)
        : op_kind(other.op_kind),
          recommended_variant(other.recommended_variant),
          input_col_index(other.input_col_index),
          has_like_desc(other.has_like_desc),
          has_slice_desc(other.has_slice_desc),
          has_wildcard(other.has_wildcard),
          has_capture_spec(other.has_capture_spec),
          pattern_storage(other.pattern_storage),
          wildcard_storage(other.wildcard_storage),
          like_desc(other.like_desc),
          slice_desc(other.slice_desc),
          capture_spec(other.capture_spec) {
        SyncPointers();
    }

    LoweredStringOp &operator=(const LoweredStringOp &other) {
        if (this == &other) {
            return *this;
        }
        op_kind = other.op_kind;
        recommended_variant = other.recommended_variant;
        input_col_index = other.input_col_index;
        has_like_desc = other.has_like_desc;
        has_slice_desc = other.has_slice_desc;
        has_wildcard = other.has_wildcard;
        has_capture_spec = other.has_capture_spec;
        pattern_storage = other.pattern_storage;
        wildcard_storage = other.wildcard_storage;
        like_desc = other.like_desc;
        slice_desc = other.slice_desc;
        capture_spec = other.capture_spec;
        SyncPointers();
        return *this;
    }

    LoweredStringOp(LoweredStringOp &&other)
        : op_kind(other.op_kind),
          recommended_variant(other.recommended_variant),
          input_col_index(other.input_col_index),
          has_like_desc(other.has_like_desc),
          has_slice_desc(other.has_slice_desc),
          has_wildcard(other.has_wildcard),
          has_capture_spec(other.has_capture_spec),
          pattern_storage(std::move(other.pattern_storage)),
          wildcard_storage(std::move(other.wildcard_storage)),
          like_desc(other.like_desc),
          slice_desc(other.slice_desc),
          capture_spec(other.capture_spec) {
        SyncPointers();
    }

    LoweredStringOp &operator=(LoweredStringOp &&other) {
        if (this == &other) {
            return *this;
        }
        op_kind = other.op_kind;
        recommended_variant = other.recommended_variant;
        input_col_index = other.input_col_index;
        has_like_desc = other.has_like_desc;
        has_slice_desc = other.has_slice_desc;
        has_wildcard = other.has_wildcard;
        has_capture_spec = other.has_capture_spec;
        pattern_storage = std::move(other.pattern_storage);
        wildcard_storage = std::move(other.wildcard_storage);
        like_desc = other.like_desc;
        slice_desc = other.slice_desc;
        capture_spec = other.capture_spec;
        SyncPointers();
        return *this;
    }

    void SyncPointers() {
        like_desc.pattern_bytes =
            pattern_storage.empty() ? nullptr : &pattern_storage[0];
        like_desc.total_pattern_bytes =
            static_cast<uint32_t>(pattern_storage.size());
        like_desc.wildcard_mask =
            (has_wildcard && !wildcard_storage.empty()) ? &wildcard_storage[0] : nullptr;
    }

    TqexLikePatternDesc BuildLikeDesc() const {
        TqexLikePatternDesc desc = like_desc;
        desc.pattern_bytes =
            pattern_storage.empty() ? nullptr : &pattern_storage[0];
        desc.total_pattern_bytes =
            static_cast<uint32_t>(pattern_storage.size());
        desc.wildcard_mask =
            (has_wildcard && !wildcard_storage.empty()) ? &wildcard_storage[0] : nullptr;
        return desc;
    }
};

struct ExprLoweringOptions {
    ExprLoweringSite site;
    bool is_compressed_storage;
    bool is_rle_or_dict_encoded;
    bool has_lex_dictionary;
    bool is_aggregate_sum_input;
    std::vector<LogicalType> external_input_types;

    ExprLoweringOptions()
        : site(ExprLoweringSite::PROJECTION),
          is_compressed_storage(false),
          is_rle_or_dict_encoded(false),
          has_lex_dictionary(false),
          is_aggregate_sum_input(false) {}
};

struct LoweredExprProgram {
    bool ok;
    int32_t fail_code;
    std::string error;
    ExprLoweringSite site;
    TqexExprProgramDesc program;
    std::vector<ExprInputColumn> inputs;
    std::vector<LoweredStringOp> string_ops;
    TqexExprVariantHint recommended_expr_variant;
    TqexStringVariantHint recommended_string_variant;
    bool uses_int128;
    bool produces_varchar;
    bool has_checked_overflow;
    bool is_pure_affine;
    bool matches_aot_template;
    int32_t aot_template_id;

    LoweredExprProgram()
        : ok(false),
          fail_code(0),
          site(ExprLoweringSite::PROJECTION),
          recommended_expr_variant(TQEX_EXPR_VARIANT_AUTO),
          recommended_string_variant(TQEX_STR_VARIANT_AUTO),
          uses_int128(false),
          produces_varchar(false),
          has_checked_overflow(false),
          is_pure_affine(false),
          matches_aot_template(false),
          aot_template_id(-1) {
        std::memset(&program, 0, sizeof(program));
    }

    std::string RecommendedExprVariantId() const;
    std::string RecommendedStringVariantId() const;
};

class ExprProgramLowerer {
public:
    // Lowers a single DuckDB bound expression DAG into a compact <2 KB TqexExprProgramDesc
    // plus any extracted string predicates / slices.
    static LoweredExprProgram LowerExpression(
        const Expression &expr,
        const ExprLoweringOptions &options = ExprLoweringOptions());

    // Lowers a conjunction of predicates (e.g., WHERE / HAVING / Join residual predicates).
    static LoweredExprProgram LowerConjunction(
        const vector<unique_ptr<Expression>> &predicates,
        const ExprLoweringOptions &options = ExprLoweringOptions());

    // Convenience wrappers for relational operator sites.
    static LoweredExprProgram LowerLogicalFilter(
        const LogicalFilter &filter,
        const ExprLoweringOptions &options = ExprLoweringOptions());

    static std::vector<LoweredExprProgram> LowerAggregateExpressions(
        const LogicalAggregate &agg,
        const ExprLoweringOptions &options = ExprLoweringOptions());

    static LoweredExprProgram LowerJoinResidual(
        const LogicalComparisonJoin &join,
        const ExprLoweringOptions &options = ExprLoweringOptions());

    static LoweredExprProgram LowerAnyJoinCondition(
        const LogicalAnyJoin &join,
        const ExprLoweringOptions &options = ExprLoweringOptions());

    // Parses an arbitrary SQL LIKE / NOT LIKE / ILIKE / NOT ILIKE pattern with multi-% segments
    // and '_' wildcards.
    static bool ParseLikePattern(const std::string &pattern, bool negated,
                                 bool collation_is_non_binary,
                                 LoweredStringOp &out_op, int32_t &fail_code,
                                 std::string &error, bool case_insensitive = false);

    // Mandatory binary-collation guard: returns true if ANY VARCHAR node in `expr`
    // carries a non-empty collation (e.g., NOCASE, NOACCENT, en_US).
    static bool HasNonBinaryVarcharCollation(const Expression &expr,
                                             std::string &found_collation);

    static bool TryMapLogicalTypeToTcrDType(const LogicalType &type,
                                            TqexTcrDType &out_dtype,
                                            uint8_t &out_dec_width,
                                            uint8_t &out_dec_scale);

    static TqexExprVariantHint RecommendExprVariant(
        const TqexExprProgramDesc &program, const ExprLoweringOptions &options,
        bool is_pure_affine, bool matches_aot_template);

    static TqexStringVariantHint RecommendStringVariant(
        const LoweredStringOp &op, const ExprLoweringOptions &options);
};

// Parameterized anchored delimited-capture parser shared across native planner
// and ExprProgramLowerer (strict C++11, zero external regex dependency).
bool ParseAnchoredDelimitedCapture(const std::string &pattern,
                                   const std::string &replacement,
                                   TqexDelimitedCaptureSpec &out_spec);
bool DelimitedCaptureSpecEquals(const TqexDelimitedCaptureSpec &a,
                                const TqexDelimitedCaptureSpec &b);

const char *ExprVariantHintToRegistryId(TqexExprVariantHint hint);
const char *StringVariantHintToRegistryId(TqexStringVariantHint hint);

// Maps GPU Expr Engine status codes to exact DuckDB exceptions (fail-closed on overflow/collation).
void MapExprEngineStatusToDuckDBException(int32_t status,
                                          const std::string &context);

// Maps GPU String Engine status codes to exact DuckDB exceptions (fail-closed on collation).
void MapStringEngineStatusToDuckDBException(int32_t status,
                                            const std::string &context);

// ---------------------------------------------------------------------------
// Runtime dlsym bridge & KernelRegistry wiring (string_expr_variants.cpp)
// ---------------------------------------------------------------------------

typedef uint32_t (*TqexStringAbiVersionFn)(void);
typedef int32_t (*TqexStringEvalCompressedFn)(const TqexTcrColumnView *, int32_t,
                                              const TqexLikePatternDesc *,
                                              const TqexStringSliceDesc *,
                                              TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringTcrFlatEvalFn)(const TqexTcrColumnView *, int32_t,
                                           const TqexLikePatternDesc *,
                                           const TqexStringSliceDesc *,
                                           TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringRadix257KeysFn)(const TqexTcrColumnView *, uint8_t,
                                            uint64_t *, uint64_t *, uint8_t *,
                                            int32_t);
typedef int32_t (*TqexStringRadix257CompareFn)(const TqexTcrColumnView *,
                                               const uint32_t *, const uint32_t *,
                                               uint64_t, uint8_t, int8_t *,
                                               int32_t);
typedef int32_t (*TqexStringLexDictEvalFn)(const uint32_t *, uint64_t,
                                           const TqexTcrColumnView *, int32_t,
                                           const TqexLikePatternDesc *,
                                           const TqexStringSliceDesc *,
                                           TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringBloomTopKFn)(const TqexTcrColumnView *,
                                         const uint64_t *, uint8_t,
                                         TqexStringBloomTopKResult *, int32_t);
typedef int32_t (*TqexStringEvalCompressedV2Fn)(const TqexTcrColumnView *, int32_t,
                                                const TqexLikePatternDesc *,
                                                const TqexStringSliceDesc *,
                                                const TqexDelimitedCaptureSpec *,
                                                TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringTcrFlatEvalV2Fn)(const TqexTcrColumnView *, int32_t,
                                             const TqexLikePatternDesc *,
                                             const TqexStringSliceDesc *,
                                             const TqexDelimitedCaptureSpec *,
                                             TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringLexDictEvalV2Fn)(const uint32_t *, uint64_t,
                                             const TqexTcrColumnView *, int32_t,
                                             const TqexLikePatternDesc *,
                                             const TqexStringSliceDesc *,
                                             const TqexDelimitedCaptureSpec *,
                                             TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringConcatFn)(const TqexTcrColumnView *, uint32_t, uint8_t,
                                      const char *, uint32_t, uint8_t,
                                      TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringReplaceSplitFn)(const TqexTcrColumnView *, uint8_t,
                                            const char *, uint32_t,
                                            const char *, uint32_t, int64_t,
                                            TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringRegexpFn)(const TqexTcrColumnView *, uint8_t,
                                      const char *, uint32_t,
                                      const char *, uint32_t, int32_t,
                                      TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringCaseWhenFn)(const TqexTcrColumnView *,
                                        const TqexTcrColumnView *, uint32_t,
                                        const TqexTcrColumnView *, uint64_t,
                                        TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringCastIntToVarcharFn)(const TqexTcrColumnView *,
                                                TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexStringCastTypedToVarcharFn)(const TqexTcrColumnView *, const TqexTextFormat *,
                                                  TqexTcrColumnView *, int32_t);

typedef uint32_t (*TqexExprAbiVersionFn)(void);
typedef int32_t (*TqexExprEvalLiftFn)(const TqexExprProgramDesc *,
                                      const TqexExprLiftSpec *,
                                      const TqexTcrColumnView *, uint32_t,
                                      TqexTcrColumnView *, double *, int32_t);
typedef int32_t (*TqexExprEvalAotFn)(int32_t, const TqexTcrColumnView *, uint32_t,
                                     int64_t, int64_t, TqexTcrColumnView *,
                                     double *, int32_t);
typedef int32_t (*TqexExprEvalVmFn)(const TqexExprProgramDesc *,
                                    const TqexTcrColumnView *, uint32_t,
                                    const uint8_t *, uint32_t,
                                    TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexExprEvalMicrotileFn)(const TqexExprProgramDesc *,
                                           const TqexTcrColumnView *, uint32_t,
                                           const uint8_t *, uint32_t,
                                           TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexExprEvalInListFn)(const TqexTcrColumnView *,
                                        const TqexTcrColumnView *, uint8_t, uint8_t,
                                        TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexExprEvalStrftimeFn)(const TqexTcrColumnView *,
                                          const char *, uint32_t,
                                          TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexExprEvalTryCastVarcharFn)(const TqexTcrColumnView *,
                                                int32_t, int32_t, int32_t,
                                                TqexTcrColumnView *, int32_t);

struct StringExprEngineApiTable {
    bool library_loaded;
    std::string library_path;
    uint32_t string_abi_version;
    uint32_t expr_abi_version;

    TqexStringAbiVersionFn string_abi_version_fn;
    TqexStringEvalCompressedFn string_eval_compressed;
    TqexStringTcrFlatEvalFn string_tcr_flat_eval;
    TqexStringRadix257KeysFn string_radix257_keys;
    TqexStringRadix257CompareFn string_radix257_compare;
    TqexStringLexDictEvalFn string_lex_dict_eval;
    TqexStringBloomTopKFn string_bloom_topk;
    TqexStringEvalCompressedV2Fn string_eval_compressed_v2;
    TqexStringTcrFlatEvalV2Fn string_tcr_flat_eval_v2;
    TqexStringLexDictEvalV2Fn string_lex_dict_eval_v2;
    TqexStringConcatFn string_concat;
    TqexStringReplaceSplitFn string_replace_split;
    TqexStringRegexpFn string_regexp;
    TqexStringCaseWhenFn string_case_when;
    TqexStringCastIntToVarcharFn string_cast_int_to_varchar;

    TqexExprAbiVersionFn expr_abi_version_fn;
    TqexExprEvalLiftFn expr_eval_lift;
    TqexExprEvalAotFn expr_eval_aot;
    TqexExprEvalVmFn expr_eval_vm;
    TqexExprEvalMicrotileFn expr_eval_microtile;
    TqexExprEvalInListFn expr_eval_in_list;
    TqexExprEvalStrftimeFn expr_eval_strftime;
    TqexExprEvalTryCastVarcharFn expr_eval_try_cast_varchar;
    TqexStringCastTypedToVarcharFn string_cast_typed_to_varchar;

    StringExprEngineApiTable()
        : library_loaded(false),
          string_abi_version(0),
          expr_abi_version(0),
          string_abi_version_fn(nullptr),
          string_eval_compressed(nullptr),
          string_tcr_flat_eval(nullptr),
          string_radix257_keys(nullptr),
          string_radix257_compare(nullptr),
          string_lex_dict_eval(nullptr),
          string_bloom_topk(nullptr),
          string_eval_compressed_v2(nullptr),
          string_tcr_flat_eval_v2(nullptr),
          string_lex_dict_eval_v2(nullptr),
          string_concat(nullptr),
          string_replace_split(nullptr),
          string_regexp(nullptr),
          string_case_when(nullptr),
          string_cast_int_to_varchar(nullptr),
          expr_abi_version_fn(nullptr),
          expr_eval_lift(nullptr),
          expr_eval_aot(nullptr),
          expr_eval_vm(nullptr),
          expr_eval_microtile(nullptr),
          expr_eval_in_list(nullptr),
          expr_eval_strftime(nullptr),
          expr_eval_try_cast_varchar(nullptr),
          string_cast_typed_to_varchar(nullptr) {}
};

// Idempotently registers all 5 String variants (S1..S5) under STRING_OP and all 4 Expr
// variants (E1..E4) under EXPR_EVAL while preserving RegisteredClassCount() == 10 <= 10.
void RegisterStringExprEngineVariants();

// Lazily resolves tqex_string_*_v1 and tqex_expr_*_v1 from libtqex_rocm_fast.so.
// Returns an empty/unavailable table cleanly on CPU-only environments without libtqex_rocm_fast.so.
const StringExprEngineApiTable &GetStringExprEngineApi();

// Resets and re-probes the lazy dlsym cache (for unit tests verifying absent-library paths).
void ReloadStringExprEngineApiForTesting();

bool IsStringVariantAvailable(TqexStringVariantHint hint);
bool IsExprVariantAvailable(TqexExprVariantHint hint);

// Internal builder shared between expr_program_lowerer.cpp and expr_program_lowerer_ext.cpp.
namespace expr_lower_detail {

inline TqexExprInstr MakeExprInstr(TqexExprOp op, TqexTcrDType dtype, uint8_t s0 = 0u,
                                   uint8_t s1 = 0u, uint8_t s2 = 0u, uint8_t flags = 0u,
                                   uint8_t aux = 0u, int64_t imm_i = 0LL,
                                   uint64_t imm_u = 0ULL) {
    TqexExprInstr ins;
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = static_cast<uint8_t>(op);
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = static_cast<uint8_t>(dtype);
    ins.flags = flags;
    ins.aux_u8 = aux;
    ins.imm_i64 = imm_i;
    ins.imm_u64 = imm_u;
    return ins;
}

bool IsNullConstExpr(const Expression &expr);
bool TryExtractConstInt64(const Expression &expr, int64_t &out_val);
bool TryExtractConstVarchar(const Expression &expr, bool &is_null, std::string &out_str);

class ExprLoweringBuilder {
public:
    ExprLoweringBuilder(const ExprLoweringOptions &opts_p, LoweredExprProgram &out_p);

    bool Fail(int32_t code, const std::string &msg);
    bool FailCollation(const std::string &coll);
    bool MapTypeOrFail(const LogicalType &type, TqexTcrDType &dtype,
                       uint8_t &dec_w, uint8_t &dec_s, const char *ctx);
    bool EmitInstr(const TqexExprInstr &raw, uint8_t &out_ssa_reg);
    bool FindOrAddInputColumn(const Expression &expr, uint8_t &out_idx);
    bool InternStringLiteral(const std::string &lit, uint8_t &out_idx,
                             uint16_t &out_off, uint16_t &out_len);
    bool EmitNullConst(const LogicalType &type, uint8_t &out_reg);
    bool LowerConstant(const BoundConstantExpression &cexpr, uint8_t &out_reg);
    bool EmitStringOpRef(const LoweredStringOp &op_in, TqexTcrDType rtype,
                         uint8_t extra_flags, uint8_t &out_reg);
    bool ResolveDirectStringConstBinary(const BoundFunctionExpression &fn,
                                        const std::string &lname,
                                        uint8_t &col_idx, bool &rhs_is_null,
                                        std::string &literal);
    bool LowerStringComparison(const BoundComparisonExpression &cmp,
                               TqexStringOpKind str_op, uint8_t &out_reg);
    bool LowerStringFunction(const BoundFunctionExpression &fn,
                             const std::string &lname, uint8_t &out_reg,
                             bool &handled);
    bool LowerCase(const BoundCaseExpression &ce, uint8_t &out_reg);
    bool LowerOperator(const BoundOperatorExpression &op_expr, uint8_t &out_reg);
    bool LowerNode(const Expression &expr, uint8_t &out_reg);
    void FinalizeProgram(uint8_t root_ssa, const LogicalType &root_type);

    // Extended lowering methods implemented in expr_program_lowerer_ext.cpp.
    bool LowerTemporalFunction(const BoundFunctionExpression &fn,
                               const std::string &lname, uint8_t &out_reg,
                               bool &handled);
    bool LowerCompressedMaterializationIntegralFunction(const BoundFunctionExpression &fn,
                                                        const std::string &lname,
                                                        uint8_t &out_reg, bool &handled);
    bool LowerDecimalRoundTrunc(const BoundFunctionExpression &fn,
                                const std::string &lname, uint8_t &out_reg,
                                bool &handled);
    bool LowerFunction(const BoundFunctionExpression &fn, uint8_t &out_reg);
    bool LowerCast(const BoundCastExpression &ce, uint8_t &out_reg);
    bool LowerDistinctOrBoolTest(const BoundComparisonExpression &cmp, uint8_t &out_reg);

private:
    void ClassifyProgramShape();

    const ExprLoweringOptions &opts;
    LoweredExprProgram &out;
};

} // namespace expr_lower_detail

} // namespace tqex
} // namespace duckdb
