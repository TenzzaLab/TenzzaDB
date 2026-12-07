// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_GROUPED_TOPN_PIPELINE_C_API __declspec(dllexport)
#else
#define TQEX_GROUPED_TOPN_PIPELINE_C_API \
    __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_GROUPED_TOPN_PIPELINE_C_API_VERSION 1u
#define TQEX_GROUPED_TOPN_PIPELINE_C_API_ERROR_CAPACITY 256u
#define TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT 2u
#define TQEX_GROUPED_TOPN_PIPELINE_OUTPUT_FIELD_COUNT 6u
#define TQEX_GROUPED_TOPN_PIPELINE_MAX_ROWS 2097152LL
#define TQEX_GROUPED_TOPN_PIPELINE_MAX_LIMIT 100LL

typedef enum tqex_grouped_topn_pipeline_scalar_type {
    TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT32 = 1,
    TQEX_GROUPED_TOPN_PIPELINE_SCALAR_INT64 = 2,
} tqex_grouped_topn_pipeline_scalar_type;

// Native-only MVP for a two-key grouped SUM/AVG/COUNT(*) Top-N physical shape. The current resident
// batch selection is consumed by prepare and then frozen into the state. Every
// referenced key/SUM/AVG column must be non-NULL. Inclusive planner-proven
// ranges validate every selected value and make signed INT64 SUM/AVG
// accumulation exact. Group discovery uses collision-free mixed-radix packing
// when the range product fits INT64, otherwise an exact stable two-key
// lexicographic prepare path. Replay consumes only the resulting fixed dense
// ids, so both prepare strategies share one capture contract.
// ORDER BY is fixed to COUNT(*) DESC, OFFSET 0.
typedef struct tqex_grouped_topn_pipeline_spec {
    int32_t key_slots[TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT];
    int32_t key_scalar_types[TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT];
    int64_t key_min_values[TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT];
    int64_t key_max_values[TQEX_GROUPED_TOPN_PIPELINE_KEY_COUNT];

    int32_t sum_slot;
    int32_t sum_scalar_type;
    int64_t sum_min_value;
    int64_t sum_max_value;

    int32_t avg_slot;
    int32_t avg_scalar_type;
    int64_t avg_min_value;
    int64_t avg_max_value;

    int64_t max_input_rows;
    int64_t limit;
    int64_t offset;
    int32_t order_descending;
} tqex_grouped_topn_pipeline_spec;

// One final host row. avg_value is computed on the host from the exact signed
// avg_sum/avg_count pair after one packed device-to-host transfer.
typedef struct tqex_grouped_topn_pipeline_row {
    int64_t key0;
    int64_t key1;
    int64_t count;
    int64_t sum;
    int64_t avg_sum;
    int64_t avg_count;
    double avg_value;
} tqex_grouped_topn_pipeline_row;

typedef struct tqex_grouped_topn_pipeline_metrics {
    int32_t prepared;
    int32_t capture_attempted;
    int32_t captured;
    int32_t capture_fallback;
    int32_t last_replay_used_graph;
    int64_t row_count;
    int64_t selected_row_count;
    int64_t active_group_count;
    int64_t output_row_count;
    int64_t eager_replay_count;
    int64_t graph_replay_count;
    // Conservative retained admission charge. Prepare includes owned tensors,
    // pinned output and the full storage of borrowed input aliases. Successful
    // capture additionally includes every private allocator-pool segment,
    // including unused blocks. Shared inputs/output may be charged twice;
    // driver allocations and transient execution peaks are not measured here.
    int64_t resident_payload_bytes;
    uint64_t capture_key;
} tqex_grouped_topn_pipeline_metrics;

typedef struct tqex_grouped_topn_pipeline_state
    tqex_grouped_topn_pipeline_state;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_GROUPED_TOPN_PIPELINE_C_API uint32_t
tqex_grouped_topn_pipeline_c_api_version(void);

// device_index=-1 selects CPU eager execution. Non-negative devices select
// CUDA when LibTorch was built with CUDA support.
TQEX_GROUPED_TOPN_PIPELINE_C_API int32_t
tqex_grouped_topn_pipeline_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

TQEX_GROUPED_TOPN_PIPELINE_C_API int32_t
tqex_grouped_topn_pipeline_state_create(
    const tqex_grouped_topn_pipeline_spec *spec, int32_t device_index,
    tqex_grouped_topn_pipeline_state **state, char *error,
    size_t error_capacity);

// Freezes the current selection and referenced immutable resident columns,
// builds collision-free dense group metadata once, and preallocates every
// replay/output tensor. A state may be prepared exactly once.
TQEX_GROUPED_TOPN_PIPELINE_C_API int32_t
tqex_grouped_topn_pipeline_state_prepare_batch(
    tqex_grouped_topn_pipeline_state *state, const tqex_batch_state *batch,
    char *error, size_t error_capacity);

// Warms and captures the fixed-shape replay on a state-owned CUDA stream.
// Unsupported/capture-time CUDA failures are soft: the state records a
// capture_fallback metric and remains reusable through eager replay. Invalid
// state transitions remain hard errors.
TQEX_GROUPED_TOPN_PIPELINE_C_API int32_t
tqex_grouped_topn_pipeline_state_capture(
    tqex_grouped_topn_pipeline_state *state, char *error,
    size_t error_capacity);

// Recomputes COUNT/SUM/AVG, COUNT-descending Top-N, and the fixed resident
// output window. A captured CUDA state uses one graph replay; otherwise the
// exact same fixed-shape ATen program runs eagerly.
TQEX_GROUPED_TOPN_PIPELINE_C_API int32_t
tqex_grouped_topn_pipeline_state_replay(
    tqex_grouped_topn_pipeline_state *state, char *error,
    size_t error_capacity);

// Copies the complete fixed [6,K] INT64 output tensor to host once, performs
// exactly one device synchronization on CUDA, and derives avg_value on CPU.
TQEX_GROUPED_TOPN_PIPELINE_C_API int32_t
tqex_grouped_topn_pipeline_state_export(
    tqex_grouped_topn_pipeline_state *state,
    tqex_grouped_topn_pipeline_row *rows, int64_t capacity,
    int64_t *written, char *error, size_t error_capacity);

TQEX_GROUPED_TOPN_PIPELINE_C_API int32_t
tqex_grouped_topn_pipeline_state_metrics(
    const tqex_grouped_topn_pipeline_state *state,
    tqex_grouped_topn_pipeline_metrics *metrics, char *error,
    size_t error_capacity);

TQEX_GROUPED_TOPN_PIPELINE_C_API void
tqex_grouped_topn_pipeline_state_destroy(
    tqex_grouped_topn_pipeline_state *state);

#ifdef __cplusplus
}
#endif
