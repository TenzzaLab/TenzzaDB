#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_DECIMAL_C_API __declspec(dllexport)
#else
#define TQEX_DECIMAL_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_DECIMAL_C_API_VERSION 2u
#define TQEX_DECIMAL_C_API_ERROR_CAPACITY 256u

typedef struct tqex_decimal_product_sum_spec {
    int32_t lhs_width;
    int32_t lhs_scale;
    int32_t rhs_width;
    int32_t rhs_scale;
    int32_t product_width;
    int32_t product_scale;
    int32_t aggregate_width;
    int32_t aggregate_scale;
} tqex_decimal_product_sum_spec;

typedef struct tqex_decimal_product_sum_result {
    int32_t status;
    int32_t is_null;
    int32_t width;
    int32_t scale;
    uint64_t int128_lower;
    int64_t int128_upper;
    char error[TQEX_DECIMAL_C_API_ERROR_CAPACITY];
} tqex_decimal_product_sum_result;

typedef struct tqex_decimal_affine_product_sum_state tqex_decimal_product_sum_state;
typedef struct tqex_decimal_affine_product_sum_spec {
    int32_t lhs_width;
    int32_t lhs_scale;
    int32_t rhs_width;
    int32_t rhs_scale;
    int64_t rhs_multiplier;
    int64_t rhs_offset;
    int32_t product_width;
    int32_t product_scale;
    int32_t aggregate_width;
    int32_t aggregate_scale;
    int32_t predicate_bool_slot;
} tqex_decimal_affine_product_sum_spec;

typedef tqex_decimal_product_sum_result tqex_decimal_affine_product_sum_result;
typedef struct tqex_decimal_affine_product_sum_state tqex_decimal_affine_product_sum_state;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_DECIMAL_C_API uint32_t tqex_decimal_c_api_version(void);

// Returns 1 when the backend can allocate and execute on the requested device.
// device_index = -1 selects CPU; non-negative values select a CUDA device.
TQEX_DECIMAL_C_API int32_t tqex_decimal_backend_available(int32_t device_index, char *error,
                                                          size_t error_capacity);

// Creates a canonical revenue state for SUM(lhs * rhs). lhs/rhs are int64
// decimal carriers. product_scale and aggregate_scale must equal lhs_scale +
// rhs_scale. product_width is the per-row DECIMAL carrier width (canonical Q6
// uses 18), and aggregate_width is the final SUM carrier width (canonical Q6
// uses 38).
TQEX_DECIMAL_C_API int32_t tqex_decimal_product_sum_state_create(
    const tqex_decimal_product_sum_spec *spec, int32_t device_index,
    tqex_decimal_product_sum_state **state, char *error, size_t error_capacity);

// Updates from a resident NativeBatch. The batch selection mask is intersected
// with both column validity masks. Columns must contain int64 decimal carriers.
TQEX_DECIMAL_C_API int32_t tqex_decimal_product_sum_state_update_batch(
    tqex_decimal_product_sum_state *state, const tqex_batch_state *batch, int32_t lhs_slot,
    int32_t rhs_slot, char *error, size_t error_capacity);

// Finalizes the streaming sum into a DECIMAL(aggregate_width,aggregate_scale)
// carrier stored as a signed INT128 two-limb pair.
TQEX_DECIMAL_C_API int32_t tqex_decimal_product_sum_state_finalize(
    tqex_decimal_product_sum_state *state, tqex_decimal_product_sum_result *result,
    char *error, size_t error_capacity);

TQEX_DECIMAL_C_API void tqex_decimal_product_sum_state_destroy(
    tqex_decimal_product_sum_state *state);

// Creates a canonical affine revenue state for
// SUM(lhs * (rhs_multiplier * rhs + rhs_offset)). The predicate slot is
// optional; when provided, it is intersected with the batch selection and both
// operand validity masks before accumulation.
TQEX_DECIMAL_C_API int32_t tqex_decimal_affine_product_sum_state_create(
    const tqex_decimal_affine_product_sum_spec *spec, int32_t device_index,
    tqex_decimal_affine_product_sum_state **state, char *error, size_t error_capacity);

TQEX_DECIMAL_C_API int32_t tqex_decimal_affine_product_sum_state_update_batch(
    tqex_decimal_affine_product_sum_state *state, const tqex_batch_state *batch,
    int32_t lhs_slot, int32_t rhs_slot, int32_t predicate_bool_slot, char *error,
    size_t error_capacity);

TQEX_DECIMAL_C_API int32_t tqex_decimal_affine_product_sum_state_finalize(
    tqex_decimal_affine_product_sum_state *state, tqex_decimal_affine_product_sum_result *result,
    char *error, size_t error_capacity);

TQEX_DECIMAL_C_API void tqex_decimal_affine_product_sum_state_destroy(
    tqex_decimal_affine_product_sum_state *state);

#ifdef __cplusplus
}
#endif
