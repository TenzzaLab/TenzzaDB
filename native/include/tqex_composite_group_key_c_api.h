#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define TQEX_COMPOSITE_GROUP_KEY_C_API __declspec(dllexport)
#else
#define TQEX_COMPOSITE_GROUP_KEY_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TQEX_COMPOSITE_GROUP_KEY_C_API_VERSION 8u
#define TQEX_COMPOSITE_GROUP_KEY_C_API_ERROR_CAPACITY 256u
#define TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS 8u

typedef enum tqex_composite_group_key_scalar_type {
    TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 = 1,
    TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 = 2,
    TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING = 6,
} tqex_composite_group_key_scalar_type;

// Inclusive logical domain for one packed numeric component. nullable must be
// 0 or 1. A nullable domain reserves digit zero for SQL NULL and shifts valid
// values by one. The checked product of all resulting radix widths must be no
// greater than INT64_MAX.
typedef struct tqex_composite_group_key_numeric_range {
    int64_t min_value;
    int64_t max_value;
    int32_t nullable;
} tqex_composite_group_key_numeric_range;

typedef enum tqex_composite_group_key_component_domain_kind {
    // The component has no trusted finite domain. A mixed constructor that
    // contains this kind keeps the existing fingerprint-plus-exact path.
    TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_UNKNOWN = 0,
    TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_NUMERIC_RANGE = 1,
    TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_AUTHORITATIVE_DICTIONARY = 2,
} tqex_composite_group_key_component_domain_kind;

// Planner-proven domain for one component of a mixed numeric/VARCHAR tuple.
// NUMERIC_RANGE consumes inclusive min_value/max_value. An authoritative
// dictionary consumes dictionary_domain_id/cardinality and uses its exact
// zero-based INT32 code as the valid digit. nullable reserves digit zero for
// SQL NULL and shifts every valid digit by one. UNKNOWN explicitly requests
// the generic exact fallback; its remaining fields are ignored.
typedef struct tqex_composite_group_key_component_domain {
    int32_t kind;
    int32_t nullable;
    int64_t min_value;
    int64_t max_value;
    uint64_t dictionary_domain_id;
    int64_t dictionary_cardinality;
} tqex_composite_group_key_component_domain;

typedef struct tqex_composite_group_key_state tqex_composite_group_key_state;
typedef struct tqex_batch_state tqex_batch_state;

TQEX_COMPOSITE_GROUP_KEY_C_API uint32_t tqex_composite_group_key_c_api_version(void);

// device_index=-1 selects CPU; non-negative values select CUDA.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t tqex_composite_group_key_backend_available(
    int32_t device_index, char *error, size_t error_capacity);

// Creates an append-only dense encoder for one to eight INT32, INT64, or
// resident VARCHAR tuple components. DATE and TIMESTAMP use their physical
// INT32/INT64 carriers. VARCHAR identity is exact over raw bytes; SQL NULL is
// distinct from a valid empty string.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t tqex_composite_group_key_state_create(
    const int32_t *scalar_types, int32_t key_count, int32_t device_index,
    tqex_composite_group_key_state **state, char *error, size_t error_capacity);

// Creates an unbounded numeric-only encoder whose declared component domains
// admit exact collision-free mixed-radix packing into nonnegative INT64. Calls
// fail before mutation if a selected valid value is outside its declared range
// or a selected NULL appears in a component declared non-nullable. The generic
// constructor remains available for all other numeric and VARCHAR shapes.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_create_packed_numeric(
    const int32_t *scalar_types,
    const tqex_composite_group_key_numeric_range *ranges,
    int32_t key_count, int32_t device_index,
    tqex_composite_group_key_state **state, char *error,
    size_t error_capacity);

// Creates an unbounded mixed numeric/VARCHAR encoder. When every component
// has a trusted finite domain and the checked product of the null-tagged radix
// widths fits in INT64_MAX, tuple identity uses one collision-free resident
// INT64 key. VARCHAR digits are accepted only from the exact authoritative
// dictionary declared in the matching component domain. Unknown domains or a
// product overflow are not errors: the state keeps the existing resident
// fingerprint-plus-exact comparison path. Numeric ranges/nullability are
// planner/schema proofs and are trusted without a per-batch host-synchronizing
// recheck. Authoritative VARCHAR metadata and dictionary codes are still
// validated for every batch before persistent mutation.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_create_packed_mixed(
    const int32_t *scalar_types,
    const tqex_composite_group_key_component_domain *domains,
    int32_t key_count, int32_t device_index,
    tqex_composite_group_key_state **state, char *error,
    size_t error_capacity);

// Creates the same append-only encoder with hard logical and resident-payload
// bounds. max_groups counts exact tuple identities. max_string_bytes counts
// the authoritative raw bytes retained across every VARCHAR component (NULL
// contributes zero). max_live_payload_bytes includes state-owned resident
// tensor payload, conservative in-call ATen workspace, encoded output and
// validity, and old/new tensor overlap during arena growth and LSM merges.
// Caller-owned NativeBatch input payload, host-side objects/buffers, allocator
// metadata, caching allocator reserves, and framework/runtime overhead are not
// included. All bounds are non-negative; INT64_MAX disables an individual
// bound. A budget rejection before the call's first persistent publication
// leaves the state reusable. If an adaptive multi-chunk call has already
// published a complete prefix, any later budget rejection or other exception
// poisons the state so no partial-call state can be observed through encode,
// metrics, or exports.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_create_bounded(
    const int32_t *scalar_types, int32_t key_count, int32_t device_index,
    int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes, tqex_composite_group_key_state **state,
    char *error, size_t error_capacity);

// Encodes the selected rows into one resident INT64 dense-id column and appends
// it to batch. output_slot receives the appended slot. Dense ids are stable
// across calls and follow first-selected-row discovery order.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t tqex_composite_group_key_state_encode_batch(
    tqex_composite_group_key_state *state, tqex_batch_state *batch,
    const int32_t *key_slots, int32_t key_count, int32_t *output_slot,
    char *error, size_t error_capacity);

// Looks up the selected rows without inserting keys. The MVP accepts one to
// eight INT32/INT64 components and appends one resident INT64 dense-id column.
// Present non-NULL tuples are valid; absent tuples, tuples containing SQL NULL,
// and unselected rows have invalid output with a canonical zero value.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t tqex_composite_group_key_state_lookup_batch(
    const tqex_composite_group_key_state *state, tqex_batch_state *batch,
    const int32_t *key_slots, int32_t key_count, int32_t *output_slot,
    char *error, size_t error_capacity);

TQEX_COMPOSITE_GROUP_KEY_C_API int64_t
tqex_composite_group_key_active_group_count(const tqex_composite_group_key_state *state);

// Metric getters return -1 for a null or poisoned state. A valid empty state
// reports zero logical groups/string bytes; live payload includes the encoder's
// initial resident arenas. current_string_bytes is the authoritative raw byte
// total across all retained VARCHAR components. peak_live_payload_bytes is the
// largest conservative live-payload estimate reached by a successful call.
TQEX_COMPOSITE_GROUP_KEY_C_API int64_t
tqex_composite_group_key_current_string_bytes(
    const tqex_composite_group_key_state *state);
TQEX_COMPOSITE_GROUP_KEY_C_API int64_t
tqex_composite_group_key_current_live_payload_bytes(
    const tqex_composite_group_key_state *state);
TQEX_COMPOSITE_GROUP_KEY_C_API int64_t
tqex_composite_group_key_peak_live_payload_bytes(
    const tqex_composite_group_key_state *state);

// Exports one numeric component in dense-id order. INT32 values are widened to
// INT64. NULL values have validity_out[i]==0 and a canonical value of zero.
// VARCHAR components are rejected and must use the string export API below.
// Host transfer occurs only at these explicit final-export boundaries.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_export_dense_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    int64_t start_index, int64_t *values_out, uint8_t *validity_out,
    int64_t capacity, int64_t *written, char *error, size_t error_capacity);

// Exports one VARCHAR component in dense-id order. offsets_out receives N+1
// offsets for N strings and starts at zero; validity_out receives N bytes.
// Export stops before the first string that would exceed bytes_out_capacity,
// and strings are never split across calls. NULL payloads are canonical empty
// spans and remain distinguishable from valid empty strings via validity_out.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_export_dense_string_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    int64_t start_index, int64_t *offsets_out, int64_t offsets_out_capacity,
    uint8_t *bytes_out, int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *offsets_written,
    int64_t *bytes_written, char *error, size_t error_capacity);

// Exports one numeric component for arbitrary dense ids in caller order.
// Duplicate ids are allowed. The dense-id vector is uploaded as one tensor;
// values and exact validity are gathered with resident index_select.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_export_selected_dense_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    const int64_t *dense_ids, int64_t dense_id_count, int64_t *values_out,
    uint8_t *validity_out, int64_t output_capacity, int64_t *written,
    char *error, size_t error_capacity);

// Exports one VARCHAR component for arbitrary dense ids in caller order.
// Duplicate ids are allowed. offsets_out receives dense_id_count+1 packed
// offsets beginning at zero. NULL payloads remain canonical empty spans.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_export_selected_dense_string_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    const int64_t *dense_ids, int64_t dense_id_count, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out,
    int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *offsets_written,
    int64_t *bytes_written, char *error, size_t error_capacity);

// Exports authoritative exact-lex dictionary codes for one VARCHAR component
// at arbitrary dense ids in caller order. The component must have entered
// dictionary mode during encode; raw VARCHAR components fail closed. Codes
// remain INT32 and domain_out identifies the immutable source dictionary used
// by every morsel. NULL outputs have canonical code zero and validity zero.
TQEX_COMPOSITE_GROUP_KEY_C_API int32_t
tqex_composite_group_key_state_export_selected_dense_dictionary_codes(
    const tqex_composite_group_key_state *state, int32_t component_index,
    const int64_t *dense_ids, int64_t dense_id_count, int32_t *codes_out,
    uint8_t *validity_out, int64_t output_capacity,
    uint64_t *domain_id_out, int64_t *domain_cardinality_out,
    int32_t *domain_semantics_out, int64_t *written,
    char *error, size_t error_capacity);

TQEX_COMPOSITE_GROUP_KEY_C_API void
tqex_composite_group_key_state_destroy(tqex_composite_group_key_state *state);

#ifdef __cplusplus
}
#endif
