#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_C_API __declspec(dllexport)
#else
#define TQEX_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_C_API_VERSION 2u
#define TQEX_C_API_ERROR_CAPACITY 256u

typedef enum tqex_scalar_type {
    TQEX_SCALAR_INT32 = 1,
    TQEX_SCALAR_INT64 = 2,
    TQEX_SCALAR_FLOAT32 = 3,
    TQEX_SCALAR_FLOAT64 = 4,
} tqex_scalar_type;

typedef struct tqex_avg_result {
    int32_t status;
    int32_t is_null;
    double value;
    char error[TQEX_C_API_ERROR_CAPACITY];
} tqex_avg_result;

typedef struct tqex_avg_state tqex_avg_state;

TQEX_C_API uint32_t tqex_c_api_version(void);

// Returns 1 when the requested backend can allocate and execute, otherwise 0.
// device_index=-1 selects CPU; non-negative values select a CUDA device.
TQEX_C_API int32_t tqex_backend_available(int32_t device_index, char *error, size_t error_capacity);

// Computes AVG over a dense, non-null input buffer using float64 accumulation.
// count=0 succeeds with result.is_null=1 and permits data=nullptr.
TQEX_C_API int32_t tqex_avg_dense(const void *data, int64_t count, int32_t scalar_type,
                                  int32_t device_index, tqex_avg_result *result);

// Streaming AVG API. The opaque state owns a float64 sum on the selected
// backend and a row count; update accepts dense, non-null chunks.
TQEX_C_API int32_t tqex_avg_state_create(int32_t scalar_type, int32_t device_index,
                                         tqex_avg_state **state, char *error,
                                         size_t error_capacity);
TQEX_C_API int32_t tqex_avg_state_update(tqex_avg_state *state, const void *data, int64_t count,
                                         char *error, size_t error_capacity);
TQEX_C_API int32_t tqex_avg_state_finalize(tqex_avg_state *state, tqex_avg_result *result);
TQEX_C_API void tqex_avg_state_destroy(tqex_avg_state *state);

#ifdef __cplusplus
}
#endif
