// SPDX-License-Identifier: Apache-2.0
// Cross-operator dictionary-as-integer propagation (VARCHAR_DICT_REF -> VARCHAR_DICT_TRANSIENT
// gather preservation, M-entry dictionary LUT predicate/length evaluation, shared-dictionary
// U32 equi-join lowering, exact-lex sorted dictionary remapping) and native GPU Unicode UTF-8
// ILIKE lowering (strict -std=c++11).
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "tenzza_expr_api.h"
#include "tenzza_types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

// Gathers a resident VARCHAR_DICT_REF column into a compact VARCHAR_DICT_TRANSIENT column
// (gathering only uint32 dictionary codes on GPU without flattening full strings).
// Returns false cleanly when unavailable so caller can fall back to IndexedStoreRef/flat gather.
bool TryGatherVarcharDictRefToTransientDictOnGpu(const DeviceColumn &src,
                                                 const int32_t *d_row_ids,
                                                 uint64_t out_rows,
                                                 bool allow_null_sentinel,
                                                 int32_t device_id,
                                                 DeviceColumn &dst_out);

// Returns true iff `dict_col` is a low-cardinality VARCHAR_DICT_TRANSIENT eligible for
// O(M) dictionary-entry LUT evaluation + O(N) u32 code gather (M <= 65536 && N > 4 * M).
bool IsEligibleForTransientDictUnaryLut(const ExecRuntimeState &state,
                                        const DeviceColumn &dict_col);

// Evaluates a unary string predicate or length op (`=`, `!=`, `LIKE`/`ILIKE`, `prefix`, `suffix`,
// `contains`, `strlen`/`length`) once on the M-entry flat dictionary and gathers the BOOL/I64
// LUT via dict_codes with exact 3-valued NULL propagation.
bool TryEvalUnaryStringOpOnTransientDict(ExecRuntimeState &state,
                                         const DeviceColumn &dict_col,
                                         const LoweredStringOp &op,
                                         const LogicalType &out_ltype,
                                         TenzzaDType out_dtype,
                                         DeviceColumn &out_col);

// Evaluates a constant comparison (`=`, `!=`, `<`, `<=`, `>`, `>=`) on a VARCHAR_DICT_TRANSIENT
// column via O(M) dictionary LUT + O(N) gather with exact SQL NULL semantics.
bool TryEvalStringCmpConstOnTransientDict(ExecRuntimeState &state,
                                          const DeviceColumn &dict_col,
                                          TenzzaExprOp cmp_op,
                                          const Value &rhs_const,
                                          bool dict_on_lhs,
                                          DeviceColumn &out_col);

// Evaluates an IN / NOT IN constant list predicate on a VARCHAR_DICT_TRANSIENT column
// via O(M) dictionary LUT + O(N) gather with exact 3-valued SQL NULL semantics.
bool TryEvalInListOnTransientDict(ExecRuntimeState &state,
                                  const DeviceColumn &dict_col,
                                  const TenzzaColumnView *list_view_ptr,
                                  uint8_t list_has_null,
                                  bool is_not_in,
                                  DeviceColumn &out_col);

// When build & probe equi-join keys share the exact same canonical dictionary (either identical
// VARCHAR_DICT_REF `(ref_table_hash, ref_table_rows, ref_col_idx)` or canonical
// VARCHAR_DICT_TRANSIENT sharing identical dictionary storage), lowers both keys directly to
// exact-NULL TENZZA_DTYPE_U32 integer join keys.
bool TryBindSharedDictJoinKeyAsU32(ExecRuntimeState &state,
                                   const DeviceColumn &build_key,
                                   const DeviceColumn &probe_key,
                                   uint8_t cmp_op,
                                   DeviceColumn &u32_build_out,
                                   DeviceColumn &u32_probe_out);

// For a low-cardinality VARCHAR_DICT_TRANSIENT column (`M <= 65536 && N > 4 * M`), sorts the
// M-entry flat dictionary once in binary UTF-8 lexicographical order, builds the inverse rank
// LUT `rank[old_code] = new_sorted_code`, remaps `dict_codes` on GPU, and stamps
// `dict_is_canonical = true; dict_is_sorted_lex = true` for native U32 radix sort.
bool EnsureLexSortedTransientDictOnGpu(DeviceColumn &col, int32_t device_id);

// Native GPU Unicode UTF-8 ILIKE helpers (shared by expr_eval_recursive.cpp & expr_eval_vm.cpp).
bool PatternHasNonAsciiBytes(const std::string &pat);
bool PatternHasNonAsciiBytes(const std::vector<uint8_t> &pat_bytes);
std::string Utf8LowerPattern(const std::string &pat);
bool EvaluateUnicodeLowerOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                               DeviceColumn &out_col);
bool TryEvalNonAsciiIlikeOnGpu(ExecRuntimeState &state, const DeviceColumn &hay,
                               const std::string &pat, bool is_neg, DeviceColumn &out_col);
bool TryEvalNonAsciiIlikeLoweredOpOnGpu(ExecRuntimeState &state, const DeviceColumn &hay,
                                        const LoweredStringOp &op, DeviceColumn &out_col);

} // namespace tenzza
} // namespace duckdb
