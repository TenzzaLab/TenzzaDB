// Dynamic temporal unit changes are licensed under LicenseRef-MITNAR-1.0.
// Interval multiplication changes are licensed under LicenseRef-MITNAR-1.0.
// Interval division changes are licensed under LicenseRef-MITNAR-1.0.
#pragma once
#include "tenzza_string_api.h"
#include "duckdb/common/types.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb { namespace tenzza { namespace dyn_dispatch {
enum MathExtSubOp : uint32_t {
    kMathSinh = 1u, kMathCosh = 2u, kMathTanh = 3u, kMathAsinh = 4u, kMathAcosh = 5u,
    kMathAtanh = 6u, kMathCot = 7u, kMathEven = 8u, kMathGamma = 9u, kMathLgamma = 10u,
    kMathSignbit = 11u, kMathNextafter = 12u, kMathFdiv = 13u, kMathRoundFloatDyn = 14u,
    kMathFactorial = 15u, kMathGcd = 16u, kMathLcm = 17u, kMathRoundIntDyn = 18u,
    kMathSignAny = 19u, kMathDecFloor = 20u, kMathDecCeil = 21u, kMathDecTrunc = 22u,
    kMathDecRound = 23u, kMathTemporalIsFinite = 24u, kMathTemporalIsInf = 25u,
    kMathIntervalExtract = 26u, kMathTsAddDynInterval = 27u
};

enum DynArgKind : uint8_t {
    DYN_ARG_NONE = 0,
    DYN_ARG_VARCHAR,
    DYN_ARG_VARCHAR_OR_BLOB,
    DYN_ARG_BLOB,
    DYN_ARG_DYN_INT,
    DYN_ARG_INT_ANY,
    DYN_ARG_INT_OR_HUGE,
    DYN_ARG_UINT_OR_HUGE,
    DYN_ARG_INT_NO_HUGE,
    DYN_ARG_F64,
    DYN_ARG_FLOAT_OR_F64,
    DYN_ARG_SAME_AS_RET,
    DYN_ARG_ANY_TO_F64,
    DYN_ARG_SIGN_ANY,
    DYN_ARG_TEMPORAL_FINITE,
    DYN_ARG_ANY_PASSTHROUGH,
    DYN_ARG_INT_TO_I32_OR_I64,
    DYN_ARG_I64,
    DYN_ARG_INTERVAL_DIVISOR,
    DYN_ARG_DATE,
    DYN_ARG_TIMESTAMP
};

enum DynRetKind : uint8_t {
    DYN_RET_VARCHAR = 0,
    DYN_RET_BLOB,
    DYN_RET_BOOL,
    DYN_RET_I8,
    DYN_RET_I32,
    DYN_RET_I64_CAST_INT,
    DYN_RET_U64,
    DYN_RET_U128,
    DYN_RET_I128,
    DYN_RET_F64,
    DYN_RET_FLOAT_OR_F64,
    DYN_RET_TIME,
    DYN_RET_TS_NS,
    DYN_RET_TS_TZ,
    DYN_RET_INT_NO_HUGE_I64,
    DYN_RET_ROUND_DYN_TYPE,
    DYN_RET_INTERVAL
};

enum DynSubOpKind : uint8_t {
    DYN_SUBOP_CONST = 0,
    DYN_SUBOP_UHUGE_FLAG_0_1,
    DYN_SUBOP_UHUGE_FLAG_1_2,
    DYN_SUBOP_PARAM0_UHUGE_0_1,
    DYN_SUBOP_ROUND_DYN
};

enum DynSpecFlags : uint8_t {
    DYN_FLAG_NONE = 0u,
    DYN_FLAG_NULL_SC = 1u,
    DYN_FLAG_COERCE_ARGS_I64 = 2u,
    DYN_FLAG_COERCE_ARG1_I32 = 4u,
    DYN_FLAG_COERCE_LAST_F64 = 8u
};

struct DynScalarOpSpec {
    const char *name;
    uint8_t min_args;
    uint8_t max_args;
    uint8_t mode;
    uint8_t ret_kind;
    uint8_t arg_kinds[3];
    uint8_t sub_op_kind;
    uint32_t sub_op;
    uint8_t flags;
    const char *variant_tag;
};

// ---------------------------------------------------------------------------
// Table 1 (Pre-Key-Encoded) & Table 2 (Post-Key-Encoded) Dynamic Scalar Ops
// Note: edit distance (levenshtein) is intentionally excluded (CPU sentinel).
// ---------------------------------------------------------------------------

#define DYN_OP(nm, mn, mx, md, rk, a0, a1, a2, sk, so, fl, tag) \
    {nm, mn, mx, md, rk, {a0, a1, a2}, sk, so, fl, tag}

static const DynScalarOpSpec kPreKeyDynOps[] = {
    DYN_OP("__internal_decompress_string", 1, 1, TENZZA_STR_DYN_DECOMPRESS_STRING, DYN_RET_VARCHAR, DYN_ARG_UINT_OR_HUGE, 0, 0, DYN_SUBOP_UHUGE_FLAG_0_1, 0u, DYN_FLAG_NONE, "str.decompress_string"),
    DYN_OP("__internal_compress_string_hugeint", 1, 1, TENZZA_STR_DYN_CAST_EXT, DYN_RET_I128, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 10u, DYN_FLAG_NONE, "str.compress_hugeint"),
    DYN_OP("decode", 1, 1, TENZZA_STR_DYN_DECODE_UTF8, DYN_RET_VARCHAR, DYN_ARG_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.decode_utf8"),
    DYN_OP("md5", 1, 1, TENZZA_STR_DYN_MD5, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.md5"),
    DYN_OP("md5_number", 1, 1, TENZZA_STR_DYN_MD5_NUMBER, DYN_RET_U128, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.md5_number"),
    DYN_OP("md5_number_lower", 1, 1, TENZZA_STR_DYN_MD5_NUMBER, DYN_RET_U64, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NONE, "str.md5_number"),
    DYN_OP("md5_number_upper", 1, 1, TENZZA_STR_DYN_MD5_NUMBER, DYN_RET_U64, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 2u, DYN_FLAG_NONE, "str.md5_number"),
    DYN_OP("sha256", 1, 1, TENZZA_STR_DYN_SHA256, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.sha256"),
    DYN_OP("sha1", 1, 1, TENZZA_STR_DYN_SHA1, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.sha1"),
    DYN_OP("hex", 1, 1, TENZZA_STR_DYN_HEX, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.hex"),
    DYN_OP("to_hex", 1, 1, TENZZA_STR_DYN_HEX, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.hex"),
    DYN_OP("hex", 1, 1, TENZZA_STR_DYN_HEX, DYN_RET_VARCHAR, DYN_ARG_INT_OR_HUGE, 0, 0, DYN_SUBOP_UHUGE_FLAG_1_2, 0u, DYN_FLAG_NONE, "str.to_hex"),
    DYN_OP("to_hex", 1, 1, TENZZA_STR_DYN_HEX, DYN_RET_VARCHAR, DYN_ARG_INT_OR_HUGE, 0, 0, DYN_SUBOP_UHUGE_FLAG_1_2, 0u, DYN_FLAG_NONE, "str.to_hex"),
    DYN_OP("from_hex", 1, 1, TENZZA_STR_DYN_UNHEX, DYN_RET_BLOB, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.from_hex"),
    DYN_OP("base64", 1, 1, TENZZA_STR_DYN_BASE64_ENC, DYN_RET_VARCHAR, DYN_ARG_VARCHAR_OR_BLOB, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.base64"),
    DYN_OP("from_base64", 1, 1, TENZZA_STR_DYN_BASE64_DEC, DYN_RET_BLOB, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.from_base64"),
    DYN_OP("bin", 1, 1, TENZZA_STR_DYN_BIN, DYN_RET_VARCHAR, DYN_ARG_INT_OR_HUGE, 0, 0, DYN_SUBOP_UHUGE_FLAG_1_2, 0u, DYN_FLAG_NONE, "str.bin"),
    DYN_OP("unbin", 1, 1, TENZZA_STR_DYN_UNBIN, DYN_RET_BLOB, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.unbin"),
    DYN_OP("url_encode", 1, 1, TENZZA_STR_DYN_URL_ENCODE, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.url_codec"),
    DYN_OP("url_decode", 1, 1, TENZZA_STR_DYN_URL_DECODE, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.url_codec"),
    DYN_OP("regexp_escape", 1, 1, TENZZA_STR_DYN_REGEXP_ESCAPE, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.regexp_escape"),
    DYN_OP("to_base", 2, 3, TENZZA_STR_DYN_TO_BASE, DYN_RET_VARCHAR, DYN_ARG_DYN_INT, DYN_ARG_DYN_INT, DYN_ARG_DYN_INT, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.to_base"),
    DYN_OP("array_extract", 2, 2, TENZZA_STR_DYN_ARRAY_EXTRACT_STR, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.array_extract"),
    DYN_OP("list_extract", 2, 2, TENZZA_STR_DYN_ARRAY_EXTRACT_STR, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.array_extract"),
    DYN_OP("hamming", 2, 2, TENZZA_STR_DYN_SIMILARITY, DYN_RET_I64_CAST_INT, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.similarity"),
    DYN_OP("jaccard", 2, 2, TENZZA_STR_DYN_SIMILARITY, DYN_RET_F64, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NONE, "str.similarity"),
    DYN_OP("jaro_similarity", 2, 3, TENZZA_STR_DYN_SIMILARITY, DYN_RET_F64, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_ANY_TO_F64, DYN_SUBOP_CONST, 2u, DYN_FLAG_NULL_SC, "str.similarity"),
    DYN_OP("jaro_winkler_similarity", 2, 3, TENZZA_STR_DYN_SIMILARITY, DYN_RET_F64, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_ANY_TO_F64, DYN_SUBOP_CONST, 3u, DYN_FLAG_NULL_SC, "str.similarity"),
    DYN_OP("make_time", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_TIME, DYN_ARG_ANY_PASSTHROUGH, DYN_ARG_ANY_PASSTHROUGH, DYN_ARG_ANY_TO_F64, DYN_SUBOP_CONST, 2u, DYN_FLAG_NONE, "temporal.make_time"),
    DYN_OP("make_timestamp_ns", 1, 1, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_TS_NS, DYN_ARG_INT_ANY, 0, 0, DYN_SUBOP_CONST, 3u, DYN_FLAG_NONE, "temporal.make_ts_ns"),
    DYN_OP("make_timestamptz", 1, 1, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_TS_TZ, DYN_ARG_INT_ANY, 0, 0, DYN_SUBOP_CONST, 3u, DYN_FLAG_NONE, "temporal.make_tstz_us"),
    DYN_OP("*", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INTERVAL, DYN_ARG_I64, DYN_ARG_SAME_AS_RET, 0, DYN_SUBOP_CONST, 11u, DYN_FLAG_NONE, "temporal.scale_interval"),
    DYN_OP("*", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INTERVAL, DYN_ARG_SAME_AS_RET, DYN_ARG_F64, 0, DYN_SUBOP_CONST, 11u, DYN_FLAG_NONE, "temporal.scale_interval"),
    DYN_OP("/", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INTERVAL, DYN_ARG_SAME_AS_RET, DYN_ARG_INTERVAL_DIVISOR, 0, DYN_SUBOP_CONST, 11u, DYN_FLAG_NONE, "temporal.divide_interval"),
#ifndef __APPLE__
    DYN_OP("date_part", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_DATE, 0, DYN_SUBOP_CONST, 13u, DYN_FLAG_NONE, "temporal.dyn_date_part"),
    DYN_OP("date_part", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_TIMESTAMP, 0, DYN_SUBOP_CONST, 13u, DYN_FLAG_NONE, "temporal.dyn_date_part"),
    DYN_OP("datepart", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_DATE, 0, DYN_SUBOP_CONST, 13u, DYN_FLAG_NONE, "temporal.dyn_date_part"),
    DYN_OP("datepart", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_TIMESTAMP, 0, DYN_SUBOP_CONST, 13u, DYN_FLAG_NONE, "temporal.dyn_date_part"),
    DYN_OP("extract", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_DATE, 0, DYN_SUBOP_CONST, 13u, DYN_FLAG_NONE, "temporal.dyn_date_part"),
    DYN_OP("extract", 2, 2, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_TIMESTAMP, 0, DYN_SUBOP_CONST, 13u, DYN_FLAG_NONE, "temporal.dyn_date_part"),
    DYN_OP("date_diff", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_DATE, DYN_ARG_DATE, DYN_SUBOP_CONST, 14u, DYN_FLAG_NONE, "temporal.dyn_date_diff"),
    DYN_OP("date_diff", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_TIMESTAMP, DYN_ARG_TIMESTAMP, DYN_SUBOP_CONST, 14u, DYN_FLAG_NONE, "temporal.dyn_date_diff"),
    DYN_OP("datediff", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_DATE, DYN_ARG_DATE, DYN_SUBOP_CONST, 14u, DYN_FLAG_NONE, "temporal.dyn_date_diff"),
    DYN_OP("datediff", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_TIMESTAMP, DYN_ARG_TIMESTAMP, DYN_SUBOP_CONST, 14u, DYN_FLAG_NONE, "temporal.dyn_date_diff"),
    DYN_OP("date_sub", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_DATE, DYN_ARG_DATE, DYN_SUBOP_CONST, 15u, DYN_FLAG_NONE, "temporal.dyn_date_sub"),
    DYN_OP("date_sub", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_TIMESTAMP, DYN_ARG_TIMESTAMP, DYN_SUBOP_CONST, 15u, DYN_FLAG_NONE, "temporal.dyn_date_sub"),
    DYN_OP("datesub", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_DATE, DYN_ARG_DATE, DYN_SUBOP_CONST, 15u, DYN_FLAG_NONE, "temporal.dyn_date_sub"),
    DYN_OP("datesub", 3, 3, TENZZA_STR_DYN_TEMPORAL_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_VARCHAR, DYN_ARG_TIMESTAMP, DYN_ARG_TIMESTAMP, DYN_SUBOP_CONST, 15u, DYN_FLAG_NONE, "temporal.dyn_date_sub"),
#endif
};

static const DynScalarOpSpec kPostKeyDynOps[] = {
    DYN_OP("length_grapheme", 1, 1, TENZZA_STR_DYN_LENGTH_GRAPHEME, DYN_RET_I64_CAST_INT, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.length_grapheme"),
    DYN_OP("left_grapheme", 2, 2, TENZZA_STR_DYN_LEFT_GRAPHEME, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_INT_ANY, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.slice_grapheme"),
    DYN_OP("right_grapheme", 2, 2, TENZZA_STR_DYN_RIGHT_GRAPHEME, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_INT_ANY, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.slice_grapheme"),
    DYN_OP("substring_grapheme", 2, 3, TENZZA_STR_DYN_SUBSTRING_GRAPHEME, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_INT_ANY, DYN_ARG_INT_ANY, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.substring_grapheme"),
    DYN_OP("substr_grapheme", 2, 3, TENZZA_STR_DYN_SUBSTRING_GRAPHEME, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_INT_ANY, DYN_ARG_INT_ANY, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.substring_grapheme"),
    DYN_OP("glob", 2, 2, TENZZA_STR_DYN_GLOB, DYN_RET_BOOL, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.glob"),
    DYN_OP("~~~", 2, 2, TENZZA_STR_DYN_GLOB, DYN_RET_BOOL, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.glob"),
    DYN_OP("!~~~", 2, 2, TENZZA_STR_DYN_GLOB, DYN_RET_BOOL, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NONE, "str.glob"),
    DYN_OP("strip_accents", 1, 1, TENZZA_STR_DYN_STRIP_ACCENTS, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.strip_accents"),
    DYN_OP("repeat", 2, 2, TENZZA_STR_DYN_REPEAT, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NONE, "str.repeat"),
    DYN_OP("trim", 1, 2, TENZZA_STR_DYN_TRIM, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_trim"),
    DYN_OP("btrim", 1, 2, TENZZA_STR_DYN_TRIM, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_trim"),
    DYN_OP("ltrim", 1, 2, TENZZA_STR_DYN_LTRIM, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_trim"),
    DYN_OP("rtrim", 1, 2, TENZZA_STR_DYN_RTRIM, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_trim"),
    DYN_OP("lpad", 3, 3, TENZZA_STR_DYN_LPAD, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, DYN_ARG_VARCHAR, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_pad"),
    DYN_OP("rpad", 3, 3, TENZZA_STR_DYN_RPAD, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_DYN_INT, DYN_ARG_VARCHAR, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_pad"),
    DYN_OP("translate", 3, 3, TENZZA_STR_DYN_TRANSLATE, DYN_RET_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, DYN_ARG_VARCHAR, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_translate"),
    DYN_OP("ascii", 1, 1, TENZZA_STR_DYN_ASCII, DYN_RET_I32, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_ascii_unicode"),
    DYN_OP("unicode", 1, 1, TENZZA_STR_DYN_UNICODE, DYN_RET_I32, DYN_ARG_VARCHAR, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_ascii_unicode"),
    DYN_OP("chr", 1, 1, TENZZA_STR_DYN_CHR, DYN_RET_VARCHAR, DYN_ARG_DYN_INT, 0, 0, DYN_SUBOP_CONST, 0u, DYN_FLAG_NULL_SC, "str.dynamic_chr"),
    DYN_OP("sinh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathSinh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("cosh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathCosh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("tanh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathTanh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("asinh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathAsinh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("acosh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathAcosh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("atanh", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathAtanh, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("cot", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathCot, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("even", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathEven, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("gamma", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathGamma, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("lgamma", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, kMathLgamma, DYN_FLAG_NULL_SC, "math.ext_unary_f64"),
    DYN_OP("signbit", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_BOOL, DYN_ARG_FLOAT_OR_F64, 0, 0, DYN_SUBOP_CONST, kMathSignbit, DYN_FLAG_NULL_SC, "math.signbit"),
    DYN_OP("factorial", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_I128, DYN_ARG_INT_TO_I32_OR_I64, 0, 0, DYN_SUBOP_CONST, kMathFactorial, DYN_FLAG_NULL_SC, "math.factorial"),
    DYN_OP("!", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_I128, DYN_ARG_INT_TO_I32_OR_I64, 0, 0, DYN_SUBOP_CONST, kMathFactorial, DYN_FLAG_NULL_SC, "math.factorial"),
    DYN_OP("nextafter", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_FLOAT_OR_F64, DYN_ARG_SAME_AS_RET, DYN_ARG_SAME_AS_RET, 0, DYN_SUBOP_CONST, kMathNextafter, DYN_FLAG_NONE, "math.nextafter"),
    DYN_OP("fdiv", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_F64, DYN_ARG_F64, DYN_ARG_F64, 0, DYN_SUBOP_CONST, kMathFdiv, DYN_FLAG_NONE, "math.fdiv"),
    DYN_OP("gcd", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_INT_ANY, DYN_ARG_INT_ANY, 0, DYN_SUBOP_CONST, kMathGcd, DYN_FLAG_COERCE_ARGS_I64, "math.gcd_lcm"),
    DYN_OP("lcm", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_INT_NO_HUGE_I64, DYN_ARG_INT_ANY, DYN_ARG_INT_ANY, 0, DYN_SUBOP_CONST, kMathLcm, DYN_FLAG_COERCE_ARGS_I64, "math.gcd_lcm"),
    DYN_OP("round", 2, 2, TENZZA_STR_DYN_MATH_EXT, DYN_RET_ROUND_DYN_TYPE, DYN_ARG_SAME_AS_RET, DYN_ARG_INT_ANY, 0, DYN_SUBOP_ROUND_DYN, 0u, DYN_FLAG_COERCE_ARG1_I32, "math.round_dyn"),
    DYN_OP("sign", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_I8, DYN_ARG_SIGN_ANY, 0, 0, DYN_SUBOP_PARAM0_UHUGE_0_1, kMathSignAny, DYN_FLAG_NULL_SC, "math.sign_any"),
    DYN_OP("isfinite", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_BOOL, DYN_ARG_TEMPORAL_FINITE, 0, 0, DYN_SUBOP_CONST, kMathTemporalIsFinite, DYN_FLAG_NONE, "temporal.isfinite_isinf"),
    DYN_OP("isinf", 1, 1, TENZZA_STR_DYN_MATH_EXT, DYN_RET_BOOL, DYN_ARG_TEMPORAL_FINITE, 0, 0, DYN_SUBOP_CONST, kMathTemporalIsInf, DYN_FLAG_NONE, "temporal.isfinite_isinf"),
    DYN_OP("log2", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("cbrt", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 2u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("sin", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 3u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("cos", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 4u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("tan", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 5u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("asin", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 6u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("acos", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 7u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("atan", 1, 1, TENZZA_STR_DYN_MATH_UNARY_F64, DYN_RET_F64, DYN_ARG_F64, 0, 0, DYN_SUBOP_CONST, 8u, DYN_FLAG_NULL_SC, "math.dynamic_unary_f64"),
    DYN_OP("atan2", 2, 2, TENZZA_STR_DYN_MATH_BINARY_F64, DYN_RET_F64, DYN_ARG_F64, DYN_ARG_F64, 0, DYN_SUBOP_CONST, 1u, DYN_FLAG_NULL_SC, "math.dynamic_binary_f64"),
    DYN_OP("log", 2, 2, TENZZA_STR_DYN_MATH_BINARY_F64, DYN_RET_F64, DYN_ARG_F64, DYN_ARG_F64, 0, DYN_SUBOP_CONST, 2u, DYN_FLAG_NULL_SC, "math.dynamic_binary_f64"),
};

#undef DYN_OP

// Stable spec ID bases:
//   0u                                       -> invalid / not found
//   kPreKeyDynSpecIdBase  + idx              -> kPreKeyDynOps[idx]
//   kPostKeyDynSpecIdBase + idx              -> kPostKeyDynOps[idx]
static const uint32_t kPreKeyDynSpecIdBase = 1u;
static const uint32_t kPostKeyDynSpecIdBase = 1001u;

inline size_t PreKeyDynOpsCount() {
    return sizeof(kPreKeyDynOps) / sizeof(kPreKeyDynOps[0]);
}

inline size_t PostKeyDynOpsCount() {
    return sizeof(kPostKeyDynOps) / sizeof(kPostKeyDynOps[0]);
}

inline const DynScalarOpSpec *GetDynamicScalarSpecById(uint32_t spec_id,
                                                       bool *is_post_key_out = nullptr) {
    const size_t pre_n = PreKeyDynOpsCount();
    if (spec_id >= kPreKeyDynSpecIdBase && spec_id < kPreKeyDynSpecIdBase + pre_n) {
        if (is_post_key_out != nullptr) {
            *is_post_key_out = false;
        }
        return &kPreKeyDynOps[spec_id - kPreKeyDynSpecIdBase];
    }
    const size_t post_n = PostKeyDynOpsCount();
    if (spec_id >= kPostKeyDynSpecIdBase && spec_id < kPostKeyDynSpecIdBase + post_n) {
        if (is_post_key_out != nullptr) {
            *is_post_key_out = true;
        }
        return &kPostKeyDynOps[spec_id - kPostKeyDynSpecIdBase];
    }
    return nullptr;
}

inline const DynScalarOpSpec *LookupDynamicScalarSpecInTable(
    const DynScalarOpSpec *table, size_t count, uint32_t base_id, const char *canon_name,
    size_t num_args = static_cast<size_t>(-1), uint32_t *spec_id_out = nullptr,
    bool prefer_int_overload = false) {
    if (table == nullptr || canon_name == nullptr || canon_name[0] == '\0') {
        return nullptr;
    }
    const char c0 = canon_name[0];
    const bool wildcard_arity = (num_args == static_cast<size_t>(-1));
    const DynScalarOpSpec *fallback_match = nullptr;
    uint32_t fallback_id = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const DynScalarOpSpec &s = table[i];
        if (s.name[0] != c0 || std::strcmp(s.name, canon_name) != 0) {
            continue;
        }
        if (!wildcard_arity &&
            (num_args < static_cast<size_t>(s.min_args) ||
             num_args > static_cast<size_t>(s.max_args))) {
            continue;
        }
        const uint32_t id = base_id + static_cast<uint32_t>(i);
        if (prefer_int_overload) {
            const uint8_t a0 = s.arg_kinds[0];
            const bool is_str_arg0 =
                (a0 == DYN_ARG_VARCHAR || a0 == DYN_ARG_VARCHAR_OR_BLOB || a0 == DYN_ARG_BLOB);
            if (is_str_arg0) {
                if (fallback_match == nullptr) {
                    fallback_match = &s;
                    fallback_id = id;
                }
                continue;
            }
        }
        if (spec_id_out != nullptr) {
            *spec_id_out = id;
        }
        return &s;
    }
    if (fallback_match != nullptr) {
        if (spec_id_out != nullptr) {
            *spec_id_out = fallback_id;
        }
        return fallback_match;
    }
    return nullptr;
}

inline const DynScalarOpSpec *LookupDynamicScalarSpecByCanonicalName(
    const char *canon_name, size_t num_args = static_cast<size_t>(-1),
    uint32_t *spec_id_out = nullptr, bool *is_post_key_out = nullptr,
    bool prefer_int_overload = false) {
    if (const DynScalarOpSpec *pre = LookupDynamicScalarSpecInTable(
            kPreKeyDynOps, PreKeyDynOpsCount(), kPreKeyDynSpecIdBase, canon_name, num_args,
            spec_id_out, prefer_int_overload)) {
        if (is_post_key_out != nullptr) {
            *is_post_key_out = false;
        }
        return pre;
    }
    if (const DynScalarOpSpec *post = LookupDynamicScalarSpecInTable(
            kPostKeyDynOps, PostKeyDynOpsCount(), kPostKeyDynSpecIdBase, canon_name, num_args,
            spec_id_out, prefer_int_overload)) {
        if (is_post_key_out != nullptr) {
            *is_post_key_out = true;
        }
        return post;
    }
    return nullptr;
}

inline const DynScalarOpSpec *LookupDynamicScalarSpecByCanonicalName(
    const std::string &canon_name, size_t num_args = static_cast<size_t>(-1),
    uint32_t *spec_id_out = nullptr, bool *is_post_key_out = nullptr,
    bool prefer_int_overload = false) {
    return LookupDynamicScalarSpecByCanonicalName(canon_name.c_str(), num_args, spec_id_out,
                                                  is_post_key_out, prefer_int_overload);
}

// ---------------------------------------------------------------------------
// Type-checked single-source spec validation mirroring executor CheckDynArgType,
// ResolveDynRetType, and DYN_FLAG_NULL_SC (pure plan/ leaf, zero heap churn).
// ---------------------------------------------------------------------------

inline bool IsDynScalarIntArgType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        return true;
    default:
        return false;
    }
}

inline bool IsDynScalarIntOrHugeTypeId(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UHUGEINT:
        return true;
    default:
        return false;
    }
}

inline bool CheckDynScalarArgType(const LogicalType &ct, const LogicalType &rt, uint8_t kind) {
    const LogicalTypeId id = ct.id();
    switch (static_cast<DynArgKind>(kind)) {
    case DYN_ARG_NONE:
    case DYN_ARG_ANY_TO_F64:
    case DYN_ARG_ANY_PASSTHROUGH:
        return true;
    case DYN_ARG_VARCHAR:
        return id == LogicalTypeId::VARCHAR;
    case DYN_ARG_VARCHAR_OR_BLOB:
        return id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BLOB;
    case DYN_ARG_BLOB:
        return id == LogicalTypeId::BLOB;
    case DYN_ARG_DYN_INT:
        return IsDynScalarIntArgType(ct);
    case DYN_ARG_INT_ANY:
    case DYN_ARG_INT_TO_I32_OR_I64:
        return ct.IsIntegral();
    case DYN_ARG_INT_OR_HUGE:
        return IsDynScalarIntOrHugeTypeId(id);
    case DYN_ARG_UINT_OR_HUGE:
        return id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
               id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT ||
               id == LogicalTypeId::HUGEINT || id == LogicalTypeId::UHUGEINT;
    case DYN_ARG_INT_NO_HUGE:
        return ct.IsIntegral() && id != LogicalTypeId::HUGEINT && id != LogicalTypeId::UHUGEINT;
    case DYN_ARG_I64:
        return id == LogicalTypeId::BIGINT;
    case DYN_ARG_INTERVAL_DIVISOR:
    case DYN_ARG_F64:
        return id == LogicalTypeId::DOUBLE;
    case DYN_ARG_FLOAT_OR_F64:
        return id == LogicalTypeId::FLOAT || id == LogicalTypeId::DOUBLE;
    case DYN_ARG_SAME_AS_RET:
        return ct == rt;
    case DYN_ARG_SIGN_ANY:
        return id == LogicalTypeId::DECIMAL || id == LogicalTypeId::HUGEINT ||
               id == LogicalTypeId::UHUGEINT || ct.IsIntegral() ||
               id == LogicalTypeId::FLOAT || id == LogicalTypeId::DOUBLE;
    case DYN_ARG_TEMPORAL_FINITE:
        return id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
               id == LogicalTypeId::TIMESTAMP_TZ;
    case DYN_ARG_DATE:
        return id == LogicalTypeId::DATE;
    case DYN_ARG_TIMESTAMP:
        return id == LogicalTypeId::TIMESTAMP;
    default:
        return false;
    }
}

inline bool CheckDynScalarRetType(const LogicalType &rt, uint8_t ret_kind) {
    const LogicalTypeId rid = rt.id();
    switch (static_cast<DynRetKind>(ret_kind)) {
    case DYN_RET_VARCHAR: return rid == LogicalTypeId::VARCHAR;
    case DYN_RET_BLOB:    return rid == LogicalTypeId::BLOB;
    case DYN_RET_BOOL:    return rid == LogicalTypeId::BOOLEAN;
    case DYN_RET_I8:      return rid == LogicalTypeId::TINYINT;
    case DYN_RET_I32:     return rid == LogicalTypeId::INTEGER;
    case DYN_RET_U64:     return rid == LogicalTypeId::UBIGINT;
    case DYN_RET_U128:    return rid == LogicalTypeId::UHUGEINT;
    case DYN_RET_I128:    return rid == LogicalTypeId::HUGEINT;
    case DYN_RET_INTERVAL: return rid == LogicalTypeId::INTERVAL;
    case DYN_RET_F64:     return rid == LogicalTypeId::DOUBLE;
    case DYN_RET_TIME:    return rid == LogicalTypeId::TIME;
    case DYN_RET_TS_NS:   return rid == LogicalTypeId::TIMESTAMP_NS;
    case DYN_RET_TS_TZ:   return rid == LogicalTypeId::TIMESTAMP_TZ;
    case DYN_RET_I64_CAST_INT:
        return rt.IsIntegral();
    case DYN_RET_INT_NO_HUGE_I64:
        return rt.IsIntegral() && rid != LogicalTypeId::HUGEINT && rid != LogicalTypeId::UHUGEINT;
    case DYN_RET_FLOAT_OR_F64:
        return rid == LogicalTypeId::FLOAT || rid == LogicalTypeId::DOUBLE;
    case DYN_RET_ROUND_DYN_TYPE:
        return rid == LogicalTypeId::FLOAT || rid == LogicalTypeId::DOUBLE ||
               rid == LogicalTypeId::TINYINT || rid == LogicalTypeId::SMALLINT ||
               rid == LogicalTypeId::INTEGER || rid == LogicalTypeId::BIGINT;
    default:
        return false;
    }
}

inline bool MatchDynScalarOpSpecTyped(const DynScalarOpSpec &sp, const LogicalType &ret_type,
                                      const LogicalType *arg_types, size_t arity) {
    if (arity < static_cast<size_t>(sp.min_args) || arity > static_cast<size_t>(sp.max_args) ||
        arity > 3u) {
        return false;
    }
    if (!CheckDynScalarRetType(ret_type, sp.ret_kind)) {
        return false;
    }
    for (size_t a = 0u; a < arity; ++a) {
        if (arg_types == nullptr) {
            return false;
        }
        if (arg_types[a].id() == LogicalTypeId::SQLNULL) {
            if ((sp.flags & DYN_FLAG_NULL_SC) != 0u) {
                continue;
            }
            return false;
        }
        if (!CheckDynScalarArgType(arg_types[a], ret_type, sp.arg_kinds[a])) {
            return false;
        }
    }
    return true;
}

inline const DynScalarOpSpec *LookupDynamicScalarSpecInTableTyped(
    const DynScalarOpSpec *table, size_t count, uint32_t base_id, const char *canon_name,
    const LogicalType &ret_type, const LogicalType *arg_types, size_t arity,
    uint32_t *spec_id_out = nullptr) {
    if (table == nullptr || canon_name == nullptr || canon_name[0] == '\0' || arity > 3u) {
        return nullptr;
    }
    const char c0 = canon_name[0];
    for (size_t i = 0u; i < count; ++i) {
        const DynScalarOpSpec &s = table[i];
        if (s.name[0] != c0 || std::strcmp(s.name, canon_name) != 0) {
            continue;
        }
        if (!MatchDynScalarOpSpecTyped(s, ret_type, arg_types, arity)) {
            continue;
        }
        if (spec_id_out != nullptr) {
            *spec_id_out = base_id + static_cast<uint32_t>(i);
        }
        return &s;
    }
    return nullptr;
}

inline const DynScalarOpSpec *LookupDynamicScalarSpecTyped(
    const char *canon_name, const LogicalType &ret_type, const LogicalType *arg_types,
    size_t arity, uint32_t *spec_id_out = nullptr, bool *is_post_key_out = nullptr) {
    if (const DynScalarOpSpec *pre = LookupDynamicScalarSpecInTableTyped(
            kPreKeyDynOps, PreKeyDynOpsCount(), kPreKeyDynSpecIdBase, canon_name, ret_type,
            arg_types, arity, spec_id_out)) {
        if (is_post_key_out != nullptr) {
            *is_post_key_out = false;
        }
        return pre;
    }
    if (const DynScalarOpSpec *post = LookupDynamicScalarSpecInTableTyped(
            kPostKeyDynOps, PostKeyDynOpsCount(), kPostKeyDynSpecIdBase, canon_name, ret_type,
            arg_types, arity, spec_id_out)) {
        if (is_post_key_out != nullptr) {
            *is_post_key_out = true;
        }
        return post;
    }
    return nullptr;
}

inline const DynScalarOpSpec *LookupDynamicScalarSpecTyped(
    const std::string &canon_name, const LogicalType &ret_type,
    const std::vector<LogicalType> &arg_types, uint32_t *spec_id_out = nullptr,
    bool *is_post_key_out = nullptr) {
    return LookupDynamicScalarSpecTyped(canon_name.c_str(), ret_type,
                                        arg_types.empty() ? nullptr : &arg_types[0],
                                        arg_types.size(), spec_id_out, is_post_key_out);
}

}}}
