/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 Core Data Types, Opaque Stream Handle, Column Views & Table Descriptors.
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_TYPES_H
#define TENZZA_TYPES_H

#include "tenzza_version.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Vendor-free opaque asynchronous compute stream handle (NULL selects default/pool stream). */
typedef void *TenzzaStream;

#define TENZZA_NO_COL 0xFFFFFFFFu

typedef enum TenzzaDType {
    TENZZA_DTYPE_I8 = 0,
    TENZZA_DTYPE_I16 = 1,
    TENZZA_DTYPE_I32 = 2,
    TENZZA_DTYPE_I64 = 3,
    TENZZA_DTYPE_U8 = 4,
    TENZZA_DTYPE_U16 = 5,
    TENZZA_DTYPE_U32 = 6,
    TENZZA_DTYPE_U64 = 7,
    TENZZA_DTYPE_F32 = 8,
    TENZZA_DTYPE_F64 = 9,
    TENZZA_DTYPE_BOOL = 10,
    TENZZA_DTYPE_VARCHAR = 11,
    TENZZA_DTYPE_I128 = 12,
    TENZZA_DTYPE_LIST = 13,
    TENZZA_DTYPE_STRUCT = 14,
    TENZZA_DTYPE_MAP = 15,
    TENZZA_DTYPE_FIXED_VECTOR = 16
} TenzzaDType;

typedef enum TenzzaColumnStorageKind {
    TENZZA_STORAGE_FLAT = 0,
    TENZZA_STORAGE_FIXED_COMP_REF = 1,
    TENZZA_STORAGE_VARCHAR_NATIVE_REF = 2,
    TENZZA_STORAGE_VARCHAR_DICT_REF = 3,
    TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT = 4,
    TENZZA_STORAGE_NESTED_LIST = 5,
    TENZZA_STORAGE_NESTED_STRUCT = 6,
    TENZZA_STORAGE_NESTED_MAP = 7,
    TENZZA_STORAGE_FIXED_VECTOR = 8,
    TENZZA_STORAGE_FIXED_DICT_TRANSIENT = 9,
    TENZZA_STORAGE_TRANSIENT_RLE = 10
} TenzzaColumnStorageKind;

typedef enum TenzzaOrderFlags {
    TENZZA_ORDER_ASC = 0u,
    TENZZA_ORDER_DESC = 1u,
    TENZZA_ORDER_NULLS_FIRST = 0u,
    TENZZA_ORDER_NULLS_LAST = 2u
} TenzzaOrderFlags;

/* Zero-copy device column descriptor (flat materialized or resident compressed store ref). */
typedef struct TenzzaColumnView {
    void *d_data;                      /* flat values buffer or VARCHAR char_arr device ptr */
    uint32_t *d_offs;                  /* VARCHAR offsets[row_count + 1] device ptr (optional) */
    uint32_t *d_lens;                  /* VARCHAR lengths[row_count] device ptr (optional) */
    uint64_t *d_valid_bits;            /* LSB-first validity bitmask (1 = valid, NULL = all valid) */
    uint64_t row_count;
    uint64_t byte_count;               /* total char_arr bytes for VARCHAR */
    int32_t dtype;                     /* TenzzaDType */
    int32_t storage_kind;              /* TenzzaColumnStorageKind */
    uint8_t has_nulls;                 /* 0 if provably no NULLs */
    uint8_t _pad[7];
    /* Resident compressed reference key (when storage_kind != TENZZA_STORAGE_FLAT). */
    uint64_t store_table_hash;
    uint64_t store_table_rows;
    uint32_t store_col_idx;
    uint32_t _pad2;
    /* Optional deferred-gather row-ID indirection for IndexedStoreRef columns. */
    const int32_t *d_indexed_row_ids;
    uint8_t indexed_allow_null_sentinel;
    uint8_t _pad3[7];
    /* M2 Unified IR extensions (offsets 104..159):
     * - VARCHAR_DICT_TRANSIENT: d_dict_codes[row_count] shares codes zero-copy; d_data/d_offs/d_lens
     *   store the M=dict_cardinality dictionary entries, optional d_dict_valid_bits[M] marks
     *   transform-induced NULL dict entries, dict_is_canonical=1 guarantees bijective u32 codes.
     * - NESTED_{LIST,STRUCT,MAP}: d_offs holds Arrow uint32 offsets[row_count+1] (for LIST/MAP),
     *   nested_children[0..nested_num_children-1] holds child TenzzaColumnView descriptors.
     * - FIXED_VECTOR: d_data holds row_count * fixed_vec_dim elements of fixed_vec_elem_dtype. */
    const uint32_t *d_dict_codes;
    uint32_t dict_cardinality;
    uint8_t dict_is_canonical;
    uint8_t dict_is_sorted_lex;
    uint16_t nested_num_children;
    const struct TenzzaColumnView *nested_children;
    const uint64_t *d_dict_valid_bits;
    uint32_t fixed_vec_dim;
    int32_t fixed_vec_elem_dtype;
    uint64_t nested_schema_hash;
    uint64_t _reserved_m2;
} TenzzaColumnView;

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(TenzzaColumnView) == 160u, "TenzzaColumnView must remain 160 bytes");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(TenzzaColumnView) == 160u, "TenzzaColumnView must remain 160 bytes");
#endif

typedef struct TenzzaTableDesc {
    uint32_t num_cols;
    uint32_t _pad;
    uint64_t row_count;
    const TenzzaColumnView *cols;
} TenzzaTableDesc;

typedef struct TenzzaI128 {
    uint64_t lo;
    int64_t hi;
} TenzzaI128;

typedef struct TenzzaColKey {
    uint64_t table_hash;
    uint64_t row_count;
    uint32_t col_idx;
    uint32_t _pad;
} TenzzaColKey;

/* Shared predicate & integer-transform descriptors used by RowGroup pruner and TZDB CPU source. */
typedef enum TenzzaPredOp {
    TENZZA_PRED_EQ = 0,
    TENZZA_PRED_NE = 1,
    TENZZA_PRED_LT = 2,
    TENZZA_PRED_LE = 3,
    TENZZA_PRED_GT = 4,
    TENZZA_PRED_GE = 5,
    TENZZA_PRED_IN = 6
} TenzzaPredOp;

typedef enum TenzzaIntTransform {
    TENZZA_TR_IDENTITY = 0,
    TENZZA_TR_EXTRACT_MINUTE_US = 1,    /* extract(minute FROM timestamp_us) -> [0..59] */
    TENZZA_TR_DATE_TRUNC_MINUTE_US = 2, /* floor_div(timestamp_us, 60_000_000) * 60_000_000 (+/-inf safe) */
    TENZZA_TR_DATE_TRUNC_SECOND_US = 3, /* floor_div(timestamp_us, 1_000_000) * 1_000_000 (+/-inf safe) */
    TENZZA_TR_DATE_TRUNC_HOUR_US = 4,   /* floor_div(timestamp_us, 3_600_000_000) * 3_600_000_000 (+/-inf safe) */
    TENZZA_TR_DATE_TRUNC_DAY_DAYS = 5   /* floor_div(timestamp_us, 86_400_000_000) -> DATE days */
} TenzzaIntTransform;

typedef struct TenzzaFixedPred {
    uint32_t col_idx;
    int32_t op;       /* TenzzaPredOp */
    int32_t in_count; /* 1..8 for TENZZA_PRED_IN, else 1 */
    int32_t _pad;
    int64_t vals[8];
} TenzzaFixedPred;

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_TYPES_H */
