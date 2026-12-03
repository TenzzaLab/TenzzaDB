// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* One producer owns each worker ID. Offsets are monotone, start at zero,
 * and end at nbytes; codes index entries (UINT32_MAX denotes SQL NULL).
 * Host buffers may be reused after push returns. finish follows all pushes. */
typedef struct {
    const uint8_t *bytes;
    const uint32_t *ends, *codes;
    const int64_t *positions;
    uint32_t nbytes, entries, rows;
} tqex_compact_packet;
typedef struct {
    uint64_t token, count, first;
} tqex_compact_winner;
typedef int (*tqex_compact_emit)(void *, unsigned, const tqex_compact_winner *, const uint8_t *,
                                 unsigned);
enum { TQEX_COMPACT_OK = 0, TQEX_COMPACT_RETRY = 1, TQEX_COMPACT_ERROR = -1 };
/* Each error buffer has space for 256 bytes. Only RETRY permits rescan. */
typedef struct {
    int (*create)(unsigned, unsigned, uint64_t, void **, char *);
    int (*push)(void *, unsigned, const tqex_compact_packet *, char *);
    int (*finish)(void *, unsigned, tqex_compact_emit, void *, char *);
    void (*destroy)(void *);
} tqex_compact_count_api;
const tqex_compact_count_api *tqex_rocm_compact_text_count_v1(void);
const tqex_compact_count_api *tqex_rocm_compact_count_v1(void);
/* Same packet ABI; v2 additionally accepts large inputs with bounded owned keys. */
const tqex_compact_count_api *tqex_rocm_compact_count_v2(void);
/* Entries are [0 or 1 validity][signed int64 (0 for NULL)][exact group bytes]. */
const tqex_compact_count_api *tqex_rocm_compact_distinct_v1(void);
typedef struct {
    const int64_t *ends; /* rows + 1 offsets, starting at zero */
    const uint8_t *bytes, *valid;
    uint32_t nbytes;
} tqex_small_text;
typedef struct { uint32_t first, minimum, count; } tqex_small_group;
/* Output row references are one-based; zero minimum denotes SQL NULL. */
int tqex_rocm_small_text_min_count_v1(tqex_small_text keys, tqex_small_text values,
    uint32_t rows, uint32_t limit, tqex_small_group *out, uint32_t *written, char *error);
/* One synchronous filter packet at a time per worker. Output is one byte per row. */
typedef struct {
    int (*match)(void **worker, tqex_small_text, uint32_t rows, const uint8_t *, uint32_t length,
                 uint8_t *matches, char *error);
    void (*destroy)(void *worker);
} tqex_text_contains_api;
const tqex_text_contains_api *tqex_rocm_text_contains_v1(void);
/* Two caller-writable slots, each with byte_cap bytes and row_cap rows.
 * Wait before reading flags or refilling a submitted slot. destroy drains both. */
typedef struct { uint8_t *bytes, *valid, *flags; uint32_t *ends; } tqex_contains_slot;
typedef struct {
    int (*create)(uint32_t row_cap, uint32_t byte_cap, const uint8_t *literal, uint32_t length,
                  void **worker, tqex_contains_slot slots[2], char *error);
    int (*submit)(void *worker, unsigned slot, unsigned rows, char *error);
    int (*wait)(void *worker, unsigned slot, char *error);
    void (*destroy)(void *worker);
} tqex_async_contains_api;
const tqex_async_contains_api *tqex_rocm_async_contains_v1(void);
/* Keys: validity byte (text=1, integer=2, timestamp=4), int64, int64
 * microsecond TIMESTAMP, then VARCHAR bytes. finish returns the timestamp
 * field normalized to a nullable int64 SQL minute on the device. */
const tqex_compact_count_api *tqex_rocm_compact_minute_count_v1(void);
/* Full mixed keys as specified by tqex_compact_case_key.hpp. */
const tqex_compact_count_api *tqex_rocm_compact_case_count_v1(void);
/* Optional for sessions from this library: rank [0, end), emit [skip, end).
 * conditional selects the mixed CASE packet layout used to create the keys. */
int tqex_rocm_compact_count_window_v1(void *session, unsigned end, unsigned skip,
                                      int conditional, tqex_compact_emit emit, void *ctx, char *err);
#ifdef __cplusplus
}
#endif
