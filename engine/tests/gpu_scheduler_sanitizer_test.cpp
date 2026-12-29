// SPDX-License-Identifier: Apache-2.0
// Pure-C11-ABI host test driver for TenzzaDB GPU-Based Scheduler (compute-sanitizer
// memcheck & synccheck target). Links only libtenzza_engine.so via engine/include/.

#include "tenzza_primitives_api.h"
#include "tenzza_tzdb_format.h"
#include "tenzza_version.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct TempChunkStore {
    int fd = -1;
    std::string path;
    uint64_t write_cursor = 0ULL;

    TempChunkStore() {
        char tmpl[] = "/tmp/tenzza_gpusched_test_XXXXXX";
        fd = ::mkstemp(tmpl);
        CHECK(fd >= 0, "mkstemp failed");
        path = tmpl;
    }

    ~TempChunkStore() {
        if (fd >= 0) ::close(fd);
        if (!path.empty()) ::unlink(path.c_str());
    }

    uint64_t AppendAligned(const std::vector<uint8_t> &bytes) {
        write_cursor = tzdb_align_up_u64(write_cursor, 4096ULL);
        const uint64_t off = write_cursor;
        size_t written = 0u;
        while (written < bytes.size()) {
            const ssize_t n = ::pwrite(fd, bytes.data() + written, bytes.size() - written,
                                       static_cast<off_t>(off + written));
            CHECK(n > 0, "pwrite failed");
            written += static_cast<size_t>(n);
        }
        write_cursor = off + bytes.size();
        return off;
    }
};

void WriteU32Le(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void WriteU64Le(uint8_t *p, uint64_t v) {
    WriteU32Le(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    WriteU32Le(p + 4u, static_cast<uint32_t>(v >> 32u));
}

void PackBitsU32(std::vector<uint8_t> &out, const std::vector<uint64_t> &deltas, uint32_t bw) {
    const uint32_t bytes = tzdb_bitpack_bytes_u64(static_cast<uint32_t>(deltas.size()), bw);
    const size_t base = out.size();
    out.resize(base + bytes, 0u);
    if (bw == 0u) return;
    if (bw <= 32u) {
        for (size_t i = 0u; i < deltas.size(); ++i) {
            const uint64_t bit_pos = static_cast<uint64_t>(i) * bw;
            const uint64_t widx = bit_pos >> 5u;
            const uint32_t boff = static_cast<uint32_t>(bit_pos & 31ULL);
            const uint32_t v = static_cast<uint32_t>(deltas[i] & ((bw == 32u) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL)));
            uint32_t w0 = tzdb_read_u32_le(out.data() + base + (widx << 2u));
            w0 |= (v << boff);
            WriteU32Le(out.data() + base + (widx << 2u), w0);
            if (boff + bw > 32u) {
                uint32_t w1 = tzdb_read_u32_le(out.data() + base + ((widx + 1ULL) << 2u));
                w1 |= (v >> (32u - boff));
                WriteU32Le(out.data() + base + ((widx + 1ULL) << 2u), w1);
            }
        }
    } else {
        for (size_t i = 0u; i < deltas.size(); ++i) {
            const uint64_t bit_pos = static_cast<uint64_t>(i) * bw;
            const uint64_t widx = bit_pos >> 6u;
            const uint32_t boff = static_cast<uint32_t>(bit_pos & 63ULL);
            const uint64_t v = (bw == 64u) ? deltas[i] : (deltas[i] & ((1ULL << bw) - 1ULL));
            uint64_t w0 = tzdb_read_u64_le(out.data() + base + (widx << 3u));
            w0 |= (v << boff);
            WriteU64Le(out.data() + base + (widx << 3u), w0);
            if (boff + bw > 64u) {
                uint64_t w1 = tzdb_read_u64_le(out.data() + base + ((widx + 1ULL) << 3u));
                w1 |= (v >> (64u - boff));
                WriteU64Le(out.data() + base + ((widx + 1ULL) << 3u), w1);
            }
        }
    }
}

template <typename T>
TenzzaGpuSchedColChunkMeta WriteRawFixedChunk(TempChunkStore &store,
                                              const std::vector<T> &vals,
                                              const std::vector<uint8_t> *valid_flags,
                                              uint64_t row_start,
                                              bool is_signed,
                                              bool is_floating) {
    const uint32_t n = static_cast<uint32_t>(vals.size());
    const uint32_t elem_b = static_cast<uint32_t>(sizeof(T));
    const uint32_t nsp = std::min<uint32_t>(TZDB_SUBPAGES_PER_RG,
                                            (n + TZDB_SUBPAGE_ROWS - 1u) / TZDB_SUBPAGE_ROWS);

    std::vector<uint8_t> buf(16u + static_cast<size_t>(n) * elem_b, 0u);
    TzdbInnerRawFixedHeader hdr{n, elem_b, 0u, 0u};
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + 16u, vals.data(), static_cast<size_t>(n) * elem_b);

    uint32_t val_off = 0u;
    uint32_t val_bytes = 0u;
    uint64_t null_cnt = 0ULL;
    uint8_t val_mode = TZDB_VAL_ALL_VALID;
    if (valid_flags != nullptr) {
        val_mode = TZDB_VAL_BITMASK;
        val_off = tzdb_align_up_u32(static_cast<uint32_t>(buf.size()), 8u);
        val_bytes = tzdb_valid_bitmask_bytes(n);
        buf.resize(val_off + val_bytes, 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            if ((*valid_flags)[i]) {
                buf[val_off + (i >> 3u)] |= static_cast<uint8_t>(1u << (i & 7u));
            } else {
                ++null_cnt;
            }
        }
    }

    const uint64_t foff = store.AppendAligned(buf);
    TenzzaGpuSchedColChunkMeta meta{};
    meta.fd = store.fd;
    meta.file_offset = foff;
    meta.compressed_bytes = static_cast<uint32_t>(buf.size());
    meta.uncompressed_bytes = static_cast<uint32_t>(buf.size());
    meta.row_start = row_start;
    meta.row_count = n;
    meta.inner_codec = TZDB_INNER_RAW_FIXED;
    meta.outer_codec = 0u;
    meta.validity_mode = val_mode;
    meta.elem_bytes = static_cast<uint8_t>(elem_b);
    meta.is_signed = is_signed ? 1u : 0u;
    meta.is_floating = is_floating ? 1u : 0u;
    meta.null_count = null_cnt;
    meta.has_zone_map = 0u;
    meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER;
    meta.subpage_entry.num_subpages = static_cast<uint8_t>(nsp);
    meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
    meta.subpage_entry.header_bytes = 16u;
    meta.subpage_entry.valid_offset = val_off;
    meta.subpage_entry.valid_bytes = val_bytes;
    for (uint32_t s = 0u; s <= nsp; ++s) {
        const uint32_t r = std::min<uint32_t>(n, s * TZDB_SUBPAGE_ROWS);
        meta.subpage_entry.sp_offsets[s] = 16u + r * elem_b;
    }
    return meta;
}

TenzzaGpuSchedColChunkMeta WriteForBpChunkI64(TempChunkStore &store,
                                              const std::vector<int64_t> &vals,
                                              const std::vector<uint8_t> *valid_flags,
                                              uint64_t row_start,
                                              uint32_t elem_b) {
    const uint32_t n = static_cast<uint32_t>(vals.size());
    const uint32_t nsp = std::min<uint32_t>(TZDB_SUBPAGES_PER_RG,
                                            (n + TZDB_SUBPAGE_ROWS - 1u) / TZDB_SUBPAGE_ROWS);
    int64_t min_v = vals[0];
    int64_t max_v = vals[0];
    for (uint32_t i = 0u; i < n; ++i) {
        if (valid_flags != nullptr && !(*valid_flags)[i]) continue;
        if (vals[i] < min_v) min_v = vals[i];
        if (vals[i] > max_v) max_v = vals[i];
    }
    const uint64_t span = static_cast<uint64_t>(max_v - min_v);
    const uint32_t bw = std::max<uint32_t>(1u, tzdb_bits_required_u64(span));

    std::vector<uint64_t> deltas(n, 0ULL);
    for (uint32_t i = 0u; i < n; ++i) {
        const int64_t v = (valid_flags != nullptr && !(*valid_flags)[i]) ? min_v : vals[i];
        deltas[i] = static_cast<uint64_t>(v - min_v);
    }

    std::vector<uint8_t> buf(24u, 0u);
    TzdbInnerForBpHeader hdr{};
    hdr.base_val = min_v;
    hdr.bit_width = bw;
    hdr.num_rows = n;
    hdr.elem_bytes = elem_b;
    hdr.flags = 0u;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    PackBitsU32(buf, deltas, bw);

    uint32_t val_off = 0u;
    uint32_t val_bytes = 0u;
    uint64_t null_cnt = 0ULL;
    uint8_t val_mode = TZDB_VAL_ALL_VALID;
    if (valid_flags != nullptr) {
        val_mode = TZDB_VAL_BITMASK;
        val_off = tzdb_align_up_u32(static_cast<uint32_t>(buf.size()), 8u);
        val_bytes = tzdb_valid_bitmask_bytes(n);
        buf.resize(val_off + val_bytes, 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            if ((*valid_flags)[i]) {
                buf[val_off + (i >> 3u)] |= static_cast<uint8_t>(1u << (i & 7u));
            } else {
                ++null_cnt;
            }
        }
    }

    const uint64_t foff = store.AppendAligned(buf);
    TenzzaGpuSchedColChunkMeta meta{};
    meta.fd = store.fd;
    meta.file_offset = foff;
    meta.compressed_bytes = static_cast<uint32_t>(buf.size());
    meta.uncompressed_bytes = static_cast<uint32_t>(buf.size());
    meta.row_start = row_start;
    meta.row_count = n;
    meta.min_i64 = min_v;
    meta.max_i64 = max_v;
    meta.null_count = null_cnt;
    meta.inner_codec = TZDB_INNER_FOR_BP;
    meta.outer_codec = 0u;
    meta.validity_mode = val_mode;
    meta.elem_bytes = static_cast<uint8_t>(elem_b);
    meta.is_signed = 1u;
    meta.is_floating = 0u;
    meta.has_zone_map = 1u;
    meta.subpage_entry.layout_kind = TZDB_SP_LAYOUT_CONTIGUOUS_INNER;
    meta.subpage_entry.num_subpages = static_cast<uint8_t>(nsp);
    meta.subpage_entry.rows_per_sp = TZDB_SUBPAGE_ROWS;
    meta.subpage_entry.header_bytes = 24u;
    meta.subpage_entry.valid_offset = val_off;
    meta.subpage_entry.valid_bytes = val_bytes;
    meta.subpage_entry.aux_u32 = bw;
    // 7680 * bw is always a multiple of 64 bits (8 bytes), so every sub-page starts byte-aligned.
    for (uint32_t s = 0u; s <= nsp; ++s) {
        const uint32_t r = std::min<uint32_t>(n, s * TZDB_SUBPAGE_ROWS);
        meta.subpage_entry.sp_offsets[s] = 24u + tzdb_bitpack_bytes_u64(r, bw);
    }
    return meta;
}

uint64_t QueryLiveBytes(int32_t dev) {
    TenzzaMemoryArbitratorStats st{};
    CHECK(tenzza_mem_arbitrator_stats(dev, &st) == TENZZA_PRIM_OK, "arbitrator stats failed");
    return st.query_live_bytes;
}

struct RefGroup {
    uint64_t cnt_star = 0ULL;
    uint64_t cnt_col = 0ULL;
    __int128 sum_i128 = 0;
    double sum_f64 = 0.0;
    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();
    double min_f64 = std::numeric_limits<double>::infinity();
    double max_f64 = -std::numeric_limits<double>::infinity();
    uint64_t valid_i64 = 0ULL;
    uint64_t valid_f64 = 0ULL;
};

} // namespace

int main() {
    int32_t dev_count = 0;
    CHECK(tenzza_device_count(&dev_count) == TENZZA_OK && dev_count > 0, "no GPU device");
    const int32_t dev = 0;

    // 1. Probe
    TenzzaGpuSchedulerCaps caps{};
    CHECK(tenzza_gpu_scheduler_probe(dev, &caps) == TENZZA_PRIM_OK, "probe failed");
    CHECK(caps.abi_version == 1u, "abi_version != 1");
    CHECK(caps.available == 1u && caps.mapped_ring_ok == 1u, "scheduler unavailable");
    CHECK(caps.transport_kind != TENZZA_GPUSCHED_TRANSPORT_NONE, "transport_kind NONE");
    std::printf("[TEST] probe OK (transport=%u, io_uring=%u, rec_pool=%llu MiB)\n",
                caps.transport_kind, caps.io_uring_ok,
                static_cast<unsigned long long>(caps.recommended_pool_bytes >> 20));

    // 2. Create -> verify 0 bytes idle GPU VRAM!
    CHECK(QueryLiveBytes(dev) == 0ULL, "pre-create query_live_bytes != 0");
    TenzzaGpuSchedulerConfig cfg{};
    cfg.vram_pool_budget_bytes = 64ULL << 20;
    cfg.host_spill_cap_bytes = 32ULL << 20;
    cfg.sq_ring_capacity = 1024u;
    cfg.wave_budget_ms = 2u;
    cfg.max_in_flight_ios = 64u;
    cfg.enable_coalescing = 1u;
    cfg.prefer_o_direct = 1u;

    uint64_t sched = 0ULL;
    CHECK(tenzza_gpu_scheduler_create(dev, &cfg, &sched) == TENZZA_PRIM_OK && sched != 0ULL,
          "create failed");
    CHECK(QueryLiveBytes(dev) == 0ULL, "create leaked idle GPU VRAM");
    std::printf("[TEST] create OK (idle query_live_bytes == 0)\n");

    // 3. Build 4-RG (491,520 rows = 64 sub-pages) RAW_FIXED sparse + FOR_BP dense fixtures.
    constexpr uint32_t kRGs = 4u;
    constexpr uint32_t kRgRows = TZDB_SUBPAGES_PER_RG * TZDB_SUBPAGE_ROWS; // 122,880
    constexpr uint32_t kNumGroups = 32u;
    TempChunkStore store;

    std::vector<TenzzaGpuSchedColChunkMeta> raw_flt(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> raw_grp(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> raw_val_i64(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> raw_val_f64(kRGs);

    std::vector<TenzzaGpuSchedColChunkMeta> bp_flt(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> bp_grp(kRGs);
    std::vector<TenzzaGpuSchedColChunkMeta> bp_val(kRGs);

    std::map<int64_t, RefGroup> sparse_ref;
    std::map<int64_t, RefGroup> dense_ref;
    uint64_t sparse_expected_matches = 0ULL;
    uint64_t dense_expected_matches = 0ULL;

    for (uint32_t rg = 0u; rg < kRGs; ++rg) {
        std::vector<int32_t> flt_v(kRgRows, 0);
        std::vector<uint8_t> flt_ok(kRgRows, 1u);
        std::vector<int32_t> grp_v(kRgRows, 0);
        std::vector<int64_t> vi64(kRgRows, 0LL);
        std::vector<uint8_t> val_ok(kRgRows, 1u);
        std::vector<double> vf64(kRgRows, 0.0);

        std::vector<int64_t> bp_f(kRgRows, 0LL);
        std::vector<int64_t> bp_g(kRgRows, 0LL);
        std::vector<int64_t> bp_x(kRgRows, 0LL);
        std::vector<uint8_t> bp_ok(kRgRows, 1u);

        const uint32_t active_sp = (rg * 3u + 2u) % TZDB_SUBPAGES_PER_RG;
        for (uint32_t sp = 0u; sp < TZDB_SUBPAGES_PER_RG; ++sp) {
            for (uint32_t lr = 0u; lr < TZDB_SUBPAGE_ROWS; ++lr) {
                const uint32_t r = sp * TZDB_SUBPAGE_ROWS + lr;
                // Sparse RAW_FIXED: only sub-page `active_sp` has matching key 777777
                if (sp == active_sp && (lr % 32u == 5u)) {
                    flt_v[r] = 777777;
                } else {
                    flt_v[r] = static_cast<int32_t>((r + rg * 13u) % 50000u);
                }
                if (lr % 97u == 0u) flt_ok[r] = 0u;

                const int32_t g = static_cast<int32_t>((rg * 7u + lr) % kNumGroups);
                grp_v[r] = g;
                const int64_t x = ((lr & 1u) ? -1LL : 1LL) * static_cast<int64_t>(1000LL + (lr % 500u) + rg * 10u);
                vi64[r] = x;
                vf64[r] = static_cast<double>(x) * 0.25;
                if (lr % 11u == 0u) val_ok[r] = 0u;

                if (flt_ok[r] && flt_v[r] == 777777) {
                    ++sparse_expected_matches;
                    RefGroup &ref = sparse_ref[static_cast<int64_t>(g)];
                    ++ref.cnt_star;
                    if (val_ok[r]) {
                        ++ref.cnt_col;
                        ref.sum_i128 += x;
                        ref.sum_f64 += vf64[r];
                        ref.min_i64 = std::min(ref.min_i64, x);
                        ref.max_i64 = std::max(ref.max_i64, x);
                        ref.min_f64 = std::min(ref.min_f64, vf64[r]);
                        ref.max_f64 = std::max(ref.max_f64, vf64[r]);
                        ++ref.valid_i64;
                        ++ref.valid_f64;
                    }
                }

                // Dense FOR_BP: ~50% of all rows in every sub-page match `bp_f BETWEEN 1000 AND 1999`
                const int64_t bf = 1000LL + static_cast<int64_t>((r + rg) % 2000u);
                const int64_t bg = static_cast<int64_t>((sp * 5u + lr) % kNumGroups);
                const int64_t bx = -500LL + static_cast<int64_t>((r * 3u + rg) % 4096u);
                bp_f[r] = bf;
                bp_g[r] = bg;
                bp_x[r] = bx;
                if (lr % 19u == 0u) bp_ok[r] = 0u;

                if (bf >= 1000LL && bf <= 1999LL) {
                    ++dense_expected_matches;
                    RefGroup &dref = dense_ref[bg];
                    ++dref.cnt_star;
                    if (bp_ok[r]) {
                        ++dref.cnt_col;
                        dref.sum_i128 += bx;
                        dref.min_i64 = std::min(dref.min_i64, bx);
                        dref.max_i64 = std::max(dref.max_i64, bx);
                        ++dref.valid_i64;
                    }
                }
            }
        }

        const uint64_t rs = static_cast<uint64_t>(rg) * kRgRows;
        raw_flt[rg] = WriteRawFixedChunk<int32_t>(store, flt_v, &flt_ok, rs, true, false);
        raw_grp[rg] = WriteRawFixedChunk<int32_t>(store, grp_v, nullptr, rs, true, false);
        raw_val_i64[rg] = WriteRawFixedChunk<int64_t>(store, vi64, &val_ok, rs, true, false);
        raw_val_f64[rg] = WriteRawFixedChunk<double>(store, vf64, &val_ok, rs, false, true);

        bp_flt[rg] = WriteForBpChunkI64(store, bp_f, nullptr, rs, 4u);
        bp_grp[rg] = WriteForBpChunkI64(store, bp_g, nullptr, rs, 4u);
        bp_val[rg] = WriteForBpChunkI64(store, bp_x, &bp_ok, rs, 8u);
    }

    // 4. Test A: Sparse RAW_FIXED grouped scan+agg (verifies 16-way Sub-Page pruning & bit-exact aggs)
    {
        std::vector<TenzzaGpuSchedColChunkMeta> pay_chunks;
        pay_chunks.insert(pay_chunks.end(), raw_grp.begin(), raw_grp.end());
        pay_chunks.insert(pay_chunks.end(), raw_val_i64.begin(), raw_val_i64.end());
        pay_chunks.insert(pay_chunks.end(), raw_val_f64.begin(), raw_val_f64.end());

        TenzzaGpuSchedPredSpec pred{};
        pred.col_slot = 0u;
        pred.op = TENZZA_GPUSCHED_PRED_EQ;
        pred.lo_i64 = 777777LL;

        const uint32_t gkey_slots[1] = {0u};
        TenzzaGpuSchedAggSpec aggs[8]{};
        aggs[0] = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        aggs[1] = {TENZZA_GPUSCHED_AGG_COUNT_COL, 1u, 1u, 0u};
        aggs[2] = {TENZZA_GPUSCHED_AGG_SUM_I128, 1u, 2u, 0u};
        aggs[3] = {TENZZA_GPUSCHED_AGG_SUM_F64, 2u, 3u, 0u};
        aggs[4] = {TENZZA_GPUSCHED_AGG_MIN_I64, 1u, 4u, 0u};
        aggs[5] = {TENZZA_GPUSCHED_AGG_MAX_I64, 1u, 5u, 0u};
        aggs[6] = {TENZZA_GPUSCHED_AGG_MIN_F64, 2u, 6u, 0u};
        aggs[7] = {TENZZA_GPUSCHED_AGG_MAX_F64, 2u, 7u, 0u};

        std::vector<int64_t> out_gk(64u, 0LL);
        std::vector<uint8_t> out_gkv(64u, 0u);
        std::vector<std::vector<uint64_t>> out_lo(8u, std::vector<uint64_t>(64u, 0ULL));
        std::vector<std::vector<int64_t>> out_hi(8u, std::vector<int64_t>(64u, 0LL));
        std::vector<std::vector<uint8_t>> out_val(8u, std::vector<uint8_t>(64u, 0u));

        int64_t *gk_ptrs[1] = {out_gk.data()};
        uint8_t *gkv_ptrs[1] = {out_gkv.data()};
        uint64_t *lo_ptrs[8];
        int64_t *hi_ptrs[8];
        uint8_t *val_ptrs[8];
        for (int a = 0; a < 8; ++a) {
            lo_ptrs[a] = out_lo[a].data();
            hi_ptrs[a] = out_hi[a].data();
            val_ptrs[a] = out_val[a].data();
        }

        TenzzaGpuSchedScanAggDesc desc{};
        desc.num_rgs = kRGs;
        desc.num_filter_cols = 1u;
        desc.num_payload_cols = 3u;
        desc.num_preds = 1u;
        desc.num_group_keys = 1u;
        desc.num_aggs = 8u;
        desc.max_groups = 64u;
        desc.filter_chunks = raw_flt.data();
        desc.payload_chunks = pay_chunks.data();
        desc.preds = &pred;
        desc.group_key_payload_slots = gkey_slots;
        desc.aggs = aggs;
        desc.out_group_keys = gk_ptrs;
        desc.out_group_key_valid = gkv_ptrs;
        desc.out_agg_lo = lo_ptrs;
        desc.out_agg_hi = hi_ptrs;
        desc.out_agg_valid = val_ptrs;

        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
              "sparse RAW_FIXED exec failed");
        CHECK(QueryLiveBytes(dev) == 0ULL, "sparse exec leaked VRAM");
        CHECK(res.matched_rows == sparse_expected_matches, "sparse matched_rows mismatch");
        CHECK(res.out_group_count == sparse_ref.size(), "sparse group count mismatch");
        CHECK(res.stats.waves_executed > 0ULL, "sparse waves_executed == 0");
        CHECK(res.stats.subpages_read == kRGs, "sparse subpages_read != 4");
        CHECK(res.stats.subpages_skipped == kRGs * (TZDB_SUBPAGES_PER_RG - 1u),
              "sparse subpages_skipped mismatch");

        for (uint64_t i = 0ULL; i < res.out_group_count; ++i) {
            CHECK(out_gkv[i] == 1u, "group key should be valid");
            auto it = sparse_ref.find(out_gk[i]);
            CHECK(it != sparse_ref.end(), "unexpected group key");
            const RefGroup &ref = it->second;
            CHECK(out_lo[0][i] == ref.cnt_star, "COUNT(*) mismatch");
            CHECK(out_lo[1][i] == ref.cnt_col, "COUNT(col) mismatch");
            const __int128 got_sum =
                (static_cast<__int128>(out_hi[2][i]) << 64) | static_cast<__int128>(out_lo[2][i]);
            CHECK(got_sum == ref.sum_i128, "SUM_I128 mismatch");
            double got_f64 = 0.0;
            std::memcpy(&got_f64, &out_lo[3][i], sizeof(double));
            CHECK(std::fabs(got_f64 - ref.sum_f64) < 1e-6, "SUM_F64 mismatch");
            CHECK(static_cast<int64_t>(out_lo[4][i]) == ref.min_i64, "MIN_I64 mismatch");
            CHECK(static_cast<int64_t>(out_lo[5][i]) == ref.max_i64, "MAX_I64 mismatch");
            double got_min_f = 0.0, got_max_f = 0.0;
            std::memcpy(&got_min_f, &out_lo[6][i], sizeof(double));
            std::memcpy(&got_max_f, &out_lo[7][i], sizeof(double));
            CHECK(got_min_f == ref.min_f64 && got_max_f == ref.max_f64, "MIN/MAX_F64 mismatch");
        }
        std::printf("[TEST] Sparse RAW_FIXED PASS (waves=%llu, sp_read=%llu, sp_skipped=%llu)\n",
                    static_cast<unsigned long long>(res.stats.waves_executed),
                    static_cast<unsigned long long>(res.stats.subpages_read),
                    static_cast<unsigned long long>(res.stats.subpages_skipped));
    }

    // 5. Test B: Dense FOR_BP grouped scan+agg (verifies FOR_BP sub-page decode + coalesced_ios > 0)
    {
        std::vector<TenzzaGpuSchedColChunkMeta> pay_chunks;
        pay_chunks.insert(pay_chunks.end(), bp_grp.begin(), bp_grp.end());
        pay_chunks.insert(pay_chunks.end(), bp_val.begin(), bp_val.end());

        TenzzaGpuSchedPredSpec pred{};
        pred.col_slot = 0u;
        pred.op = TENZZA_GPUSCHED_PRED_BETWEEN;
        pred.lo_i64 = 1000LL;
        pred.hi_i64 = 1999LL;

        const uint32_t gkey_slots[1] = {0u};
        TenzzaGpuSchedAggSpec aggs[5]{};
        aggs[0] = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        aggs[1] = {TENZZA_GPUSCHED_AGG_COUNT_COL, 1u, 1u, 0u};
        aggs[2] = {TENZZA_GPUSCHED_AGG_SUM_I128, 1u, 2u, 0u};
        aggs[3] = {TENZZA_GPUSCHED_AGG_MIN_I64, 1u, 3u, 0u};
        aggs[4] = {TENZZA_GPUSCHED_AGG_MAX_I64, 1u, 4u, 0u};

        std::vector<int64_t> out_gk(64u, 0LL);
        std::vector<std::vector<uint64_t>> out_lo(5u, std::vector<uint64_t>(64u, 0ULL));
        std::vector<std::vector<int64_t>> out_hi(5u, std::vector<int64_t>(64u, 0LL));
        int64_t *gk_ptrs[1] = {out_gk.data()};
        uint64_t *lo_ptrs[5];
        int64_t *hi_ptrs[5];
        for (int a = 0; a < 5; ++a) {
            lo_ptrs[a] = out_lo[a].data();
            hi_ptrs[a] = out_hi[a].data();
        }

        TenzzaGpuSchedScanAggDesc desc{};
        desc.num_rgs = kRGs;
        desc.num_filter_cols = 1u;
        desc.num_payload_cols = 2u;
        desc.num_preds = 1u;
        desc.num_group_keys = 1u;
        desc.num_aggs = 5u;
        desc.max_groups = 64u;
        desc.filter_chunks = bp_flt.data();
        desc.payload_chunks = pay_chunks.data();
        desc.preds = &pred;
        desc.group_key_payload_slots = gkey_slots;
        desc.aggs = aggs;
        desc.out_group_keys = gk_ptrs;
        desc.out_agg_lo = lo_ptrs;
        desc.out_agg_hi = hi_ptrs;

        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
              "dense FOR_BP exec failed");
        CHECK(QueryLiveBytes(dev) == 0ULL, "dense exec leaked VRAM");
        CHECK(res.matched_rows == dense_expected_matches, "dense matched_rows mismatch");
        CHECK(res.out_group_count == dense_ref.size(), "dense group count mismatch");
        CHECK(res.stats.waves_executed > 0ULL, "dense waves_executed == 0");
        CHECK(res.stats.subpages_read == kRGs * TZDB_SUBPAGES_PER_RG, "dense subpages_read mismatch");
        CHECK(res.stats.coalesced_ios > 0ULL, "dense coalesced_ios == 0");

        for (uint64_t i = 0ULL; i < res.out_group_count; ++i) {
            auto it = dense_ref.find(out_gk[i]);
            CHECK(it != dense_ref.end(), "unexpected dense group key");
            const RefGroup &ref = it->second;
            CHECK(out_lo[0][i] == ref.cnt_star, "dense COUNT(*) mismatch");
            CHECK(out_lo[1][i] == ref.cnt_col, "dense COUNT(col) mismatch");
            const __int128 got_sum =
                (static_cast<__int128>(out_hi[2][i]) << 64) | static_cast<__int128>(out_lo[2][i]);
            CHECK(got_sum == ref.sum_i128, "dense SUM_I128 mismatch");
            CHECK(static_cast<int64_t>(out_lo[3][i]) == ref.min_i64, "dense MIN_I64 mismatch");
            CHECK(static_cast<int64_t>(out_lo[4][i]) == ref.max_i64, "dense MAX_I64 mismatch");
        }
        std::printf("[TEST] Dense FOR_BP PASS (waves=%llu, sp_read=%llu, coalesced_ios=%llu)\n",
                    static_cast<unsigned long long>(res.stats.waves_executed),
                    static_cast<unsigned long long>(res.stats.subpages_read),
                    static_cast<unsigned long long>(res.stats.coalesced_ios));
    }

    // 6. Test C: Oversized Chunk Pre-Check -> TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS cleanly!
    {
        TenzzaGpuSchedulerConfig tiny_cfg = cfg;
        tiny_cfg.vram_pool_budget_bytes = 65536ULL; // Smaller than 1 filter RG chunk (~491 KiB)
        uint64_t tiny_sched = 0ULL;
        CHECK(tenzza_gpu_scheduler_create(dev, &tiny_cfg, &tiny_sched) == TENZZA_PRIM_OK,
              "tiny create failed");

        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        uint64_t out_cnt = 0ULL;
        uint64_t *lo_ptrs[1] = {&out_cnt};
        TenzzaGpuSchedScanAggDesc desc{};
        desc.num_rgs = kRGs;
        desc.num_filter_cols = 1u;
        desc.num_aggs = 1u;
        desc.max_groups = 1u;
        desc.filter_chunks = raw_flt.data();
        desc.aggs = &agg;
        desc.out_agg_lo = lo_ptrs;

        TenzzaGpuSchedScanAggResult res{};
        const int32_t rc = tenzza_gpu_scheduler_exec_scan_agg(tiny_sched, &desc, &res);
        CHECK(rc == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS && res.status == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS,
              "oversized chunk pre-check did not return EMPTY_OR_BOUNDS");
        CHECK(QueryLiveBytes(dev) == 0ULL, "oversized pre-check leaked VRAM");
        CHECK(tenzza_gpu_scheduler_destroy(tiny_sched) == TENZZA_PRIM_OK, "tiny destroy failed");
        std::printf("[TEST] Oversized Chunk Pre-Check PASS\n");
    }

    // 7. Test D: Injected bad fd / EIO aborts in <100ms & recovers cleanly on next valid query!
    {
        std::vector<TenzzaGpuSchedColChunkMeta> bad_flt = raw_flt;
        bad_flt[1].fd = -1; // Inject EBADF on RG 1

        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        uint64_t out_cnt = 0ULL;
        uint64_t *lo_ptrs[1] = {&out_cnt};
        TenzzaGpuSchedScanAggDesc desc{};
        desc.num_rgs = kRGs;
        desc.num_filter_cols = 1u;
        desc.num_aggs = 1u;
        desc.max_groups = 1u;
        desc.filter_chunks = bad_flt.data();
        desc.aggs = &agg;
        desc.out_agg_lo = lo_ptrs;

        TenzzaGpuSchedScanAggResult res{};
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        CHECK(rc == TENZZA_PRIM_ERR_IO && res.status == TENZZA_PRIM_ERR_IO,
              "injected bad fd did not return TENZZA_PRIM_ERR_IO");
        CHECK(ms < 100.0, "bad fd abort exceeded 100 ms");
        CHECK(QueryLiveBytes(dev) == 0ULL, "bad fd abort leaked VRAM");

        // Recovery check: immediately run valid query on the SAME handle!
        desc.filter_chunks = raw_flt.data();
        TenzzaGpuSchedScanAggResult rec_res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &rec_res) == TENZZA_PRIM_OK,
              "recovery query after IO error failed");
        CHECK(out_cnt == static_cast<uint64_t>(kRGs) * kRgRows, "recovery COUNT(*) mismatch");
        CHECK(QueryLiveBytes(dev) == 0ULL, "recovery query leaked VRAM");
        std::printf("[TEST] Injected IO Error Abort (%.2f ms) + Clean Recovery PASS\n", ms);
    }

    // 8. Test E: CancellationToken mid-wave abort (<10ms) + clean recovery!
    {
        uint64_t tok = 0ULL;
        CHECK(tenzza_cancel_token_create(dev, &tok) == TENZZA_PRIM_OK && tok != 0ULL,
              "cancel token create failed");

        // Reuse the 4 on-disk RGs across 48 logical RGs (768 sub-pages) so cancel hits mid-wave.
        constexpr uint32_t kCancelRGs = 48u;
        std::vector<TenzzaGpuSchedColChunkMeta> c_flt(kCancelRGs);
        std::vector<TenzzaGpuSchedColChunkMeta> c_pay(kCancelRGs * 2u);
        for (uint32_t rg = 0u; rg < kCancelRGs; ++rg) {
            c_flt[rg] = bp_flt[rg % kRGs];
            c_pay[rg] = bp_grp[rg % kRGs];
            c_pay[kCancelRGs + rg] = bp_val[rg % kRGs];
        }

        TenzzaGpuSchedPredSpec pred{};
        pred.col_slot = 0u;
        pred.op = TENZZA_GPUSCHED_PRED_BETWEEN;
        pred.lo_i64 = 1000LL;
        pred.hi_i64 = 1999LL;

        const uint32_t gkey_slots[1] = {0u};
        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        std::vector<int64_t> out_gk(64u, 0LL);
        std::vector<uint64_t> out_cnt(64u, 0ULL);
        int64_t *gk_ptrs[1] = {out_gk.data()};
        uint64_t *lo_ptrs[1] = {out_cnt.data()};

        TenzzaGpuSchedScanAggDesc desc{};
        desc.cancel_token_handle = tok;
        desc.num_rgs = kCancelRGs;
        desc.num_filter_cols = 1u;
        desc.num_payload_cols = 2u;
        desc.num_preds = 1u;
        desc.num_group_keys = 1u;
        desc.num_aggs = 1u;
        desc.max_groups = 64u;
        desc.filter_chunks = c_flt.data();
        desc.payload_chunks = c_pay.data();
        desc.preds = &pred;
        desc.group_key_payload_slots = gkey_slots;
        desc.aggs = &agg;
        desc.out_group_keys = gk_ptrs;
        desc.out_agg_lo = lo_ptrs;

        std::atomic<int64_t> trigger_ns{0};
        std::thread cancel_thr([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            trigger_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count(),
                             std::memory_order_release);
            (void)tenzza_cancel_token_trigger(tok);
        });

        TenzzaGpuSchedScanAggResult res{};
        const int32_t rc = tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res);
        const int64_t done_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
        cancel_thr.join();

        if (rc == TENZZA_PRIM_ERR_CANCELLED) {
            const double after_ms =
                static_cast<double>(done_ns - trigger_ns.load(std::memory_order_acquire)) / 1e6;
            CHECK(after_ms < 10.0, "mid-wave cancel took >= 10 ms");
            std::printf("[TEST] Mid-wave Cancellation PASS (abort=%.2f ms, waves=%llu)\n",
                        after_ms, static_cast<unsigned long long>(res.stats.waves_executed));
        } else {
            // Also verify immediate pre-triggered cancel latency if fast hardware beat the 1ms timer.
            CHECK(rc == TENZZA_PRIM_OK, "unexpected status during cancel race");
            const auto ct0 = std::chrono::steady_clock::now();
            const int32_t crc = tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res);
            const double cms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - ct0)
                                   .count();
            CHECK(crc == TENZZA_PRIM_ERR_CANCELLED && cms < 10.0,
                  "triggered cancel token did not abort < 10 ms");
            std::printf("[TEST] Pre-triggered Cancellation PASS (abort=%.2f ms)\n", cms);
        }
        CHECK(QueryLiveBytes(dev) == 0ULL, "cancel leaked VRAM");
        CHECK(tenzza_cancel_token_destroy(tok) == TENZZA_PRIM_OK, "cancel destroy failed");

        // Recovery query after cancellation!
        TenzzaGpuSchedAggSpec rec_agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        uint64_t rec_cnt = 0ULL;
        uint64_t *rec_lo[1] = {&rec_cnt};
        TenzzaGpuSchedScanAggDesc rec_desc{};
        rec_desc.num_rgs = kRGs;
        rec_desc.num_filter_cols = 1u;
        rec_desc.num_aggs = 1u;
        rec_desc.max_groups = 1u;
        rec_desc.filter_chunks = raw_flt.data();
        rec_desc.aggs = &rec_agg;
        rec_desc.out_agg_lo = rec_lo;
        TenzzaGpuSchedScanAggResult rec_res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &rec_desc, &rec_res) == TENZZA_PRIM_OK,
              "recovery after cancel failed");
        CHECK(rec_cnt == static_cast<uint64_t>(kRGs) * kRgRows, "post-cancel COUNT(*) mismatch");
        CHECK(QueryLiveBytes(dev) == 0ULL, "post-cancel recovery leaked VRAM");
    }

    // 9. Test G (P0-2): 16 coalesced nullable FOR_BP sub-pages exceeding naive single-run staging headroom
    {
        std::vector<int32_t> f_vals(kRgRows, 1);
        std::vector<int64_t> p_vals(kRgRows, 0LL);
        std::vector<uint8_t> p_ok(kRgRows, 1u);
        __int128 ref_sum = 0;
        uint64_t ref_cnt_col = 0ULL;
        int64_t ref_min = std::numeric_limits<int64_t>::max();
        int64_t ref_max = std::numeric_limits<int64_t>::min();
        for (uint32_t r = 0u; r < kRgRows; ++r) {
            // Wide ~31-bit span -> 31-bit FOR_BP (~480 KiB/RG) + 16x nullable validity spans
            const int64_t v = -1000000000LL + static_cast<int64_t>((r * 17389ULL) % 2000000000ULL);
            p_vals[r] = v;
            if ((r % 13u) == 0u) {
                p_ok[r] = 0u;
            } else {
                ++ref_cnt_col;
                ref_sum += v;
                ref_min = std::min(ref_min, v);
                ref_max = std::max(ref_max, v);
            }
        }
        TenzzaGpuSchedColChunkMeta f_meta =
            WriteRawFixedChunk<int32_t>(store, f_vals, nullptr, 0ULL, true, false);
        TenzzaGpuSchedColChunkMeta p_meta =
            WriteForBpChunkI64(store, p_vals, &p_ok, 0ULL, 8u);

        TenzzaGpuSchedAggSpec aggs[5]{};
        aggs[0] = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        aggs[1] = {TENZZA_GPUSCHED_AGG_COUNT_COL, 0u, 1u, 0u};
        aggs[2] = {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 2u, 0u};
        aggs[3] = {TENZZA_GPUSCHED_AGG_MIN_I64, 0u, 3u, 0u};
        aggs[4] = {TENZZA_GPUSCHED_AGG_MAX_I64, 0u, 4u, 0u};
        uint64_t out_lo[5]{};
        int64_t out_hi[5]{};
        uint64_t *lo_ptrs[5] = {&out_lo[0], &out_lo[1], &out_lo[2], &out_lo[3], &out_lo[4]};
        int64_t *hi_ptrs[5] = {&out_hi[0], &out_hi[1], &out_hi[2], &out_hi[3], &out_hi[4]};

        TenzzaGpuSchedScanAggDesc desc{};
        desc.num_rgs = 1u;
        desc.num_filter_cols = 1u;
        desc.num_payload_cols = 1u;
        desc.num_aggs = 5u;
        desc.max_groups = 1u;
        desc.filter_chunks = &f_meta;
        desc.payload_chunks = &p_meta;
        desc.aggs = aggs;
        desc.out_agg_lo = lo_ptrs;
        desc.out_agg_hi = hi_ptrs;

        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
              "P0-2 16 coalesced nullable FOR_BP sub-pages failed (possible ENOBUFS)");
        CHECK(res.stats.subpages_read == TZDB_SUBPAGES_PER_RG, "P0-2 subpages_read != 16");
        CHECK(res.stats.coalesced_ios > 0ULL, "P0-2 coalesced_ios == 0");
        CHECK(out_lo[0] == kRgRows && out_lo[1] == ref_cnt_col, "P0-2 counts mismatch");
        const __int128 got_sum =
            (static_cast<__int128>(out_hi[2]) << 64) | static_cast<__int128>(out_lo[2]);
        CHECK(got_sum == ref_sum, "P0-2 SUM_I128 mismatch");
        CHECK(static_cast<int64_t>(out_lo[3]) == ref_min &&
                  static_cast<int64_t>(out_lo[4]) == ref_max,
              "P0-2 MIN/MAX mismatch");
        CHECK(QueryLiveBytes(dev) == 0ULL, "P0-2 leaked VRAM");
        std::printf("[TEST] P0-2 16 Coalesced Nullable FOR_BP Sub-Pages PASS (coalesced_ios=%llu)\n",
                    static_cast<unsigned long long>(res.stats.coalesced_ios));
    }

    // 10. Test H (P1-4): UINT64 >= 2^63 SUM_I128 exact unsigned carry (no negative sign-extension!)
    {
        constexpr uint32_t kU64Rows = 1024u;
        std::vector<uint64_t> u_vals(kU64Rows, 0ULL);
        unsigned __int128 expected_u128 = 0;
        for (uint32_t r = 0u; r < kU64Rows; ++r) {
            u_vals[r] = (1ULL << 63) + 17ULL + static_cast<uint64_t>(r) * 1000003ULL;
            expected_u128 += static_cast<unsigned __int128>(u_vals[r]);
        }
        TenzzaGpuSchedColChunkMeta u_meta =
            WriteRawFixedChunk<uint64_t>(store, u_vals, nullptr, 0ULL, false, false);

        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 0u, 0u};
        uint64_t out_lo = 0ULL;
        int64_t out_hi = 0LL;
        uint64_t *lo_ptrs[1] = {&out_lo};
        int64_t *hi_ptrs[1] = {&out_hi};

        TenzzaGpuSchedScanAggDesc desc{};
        desc.num_rgs = 1u;
        desc.num_filter_cols = 0u;
        desc.num_payload_cols = 1u;
        desc.num_aggs = 1u;
        desc.max_groups = 1u;
        desc.payload_chunks = &u_meta;
        desc.aggs = &agg;
        desc.out_agg_lo = lo_ptrs;
        desc.out_agg_hi = hi_ptrs;

        TenzzaGpuSchedScanAggResult res{};
        CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
              "P1-4 UINT64 SUM_I128 exec failed");
        const unsigned __int128 got_u128 =
            (static_cast<unsigned __int128>(static_cast<uint64_t>(out_hi)) << 64) |
            static_cast<unsigned __int128>(out_lo);
        CHECK(out_hi > 0LL && got_u128 == expected_u128, "P1-4 UINT64 >= 2^63 SUM_I128 mismatch");
        CHECK(QueryLiveBytes(dev) == 0ULL, "P1-4 leaked VRAM");
        std::printf("[TEST] P1-4 UINT64 >= 2^63 SUM_I128 PASS (hi=%lld, lo=%llu)\n",
                    static_cast<long long>(out_hi), static_cast<unsigned long long>(out_lo));
    }

    // 11. Test I (P1-2): DuckDB 1.3.0 NaN & -0.0 float total-order predicates + GROUP BY merge
    {
        auto bits_to_f64 = [](uint64_t b) -> double {
            double d = 0.0;
            std::memcpy(&d, &b, sizeof(d));
            return d;
        };
        const double neg_zero = bits_to_f64(0x8000000000000000ULL);
        const double pos_zero = bits_to_f64(0x0000000000000000ULL);
        const double nan_a = bits_to_f64(0x7FF8000000000001ULL);
        const double nan_b = bits_to_f64(0xFFF8000000001234ULL);
        const double pos_inf = std::numeric_limits<double>::infinity();
        const double neg_inf = -std::numeric_limits<double>::infinity();

        constexpr uint32_t kFRows = 800u;
        std::vector<double> fvals(kFRows, 0.0);
        std::vector<uint8_t> fvalid(kFRows, 1u);
        uint64_t exp_eq_nan = 0ULL;
        uint64_t exp_ge_zero = 0ULL;
        for (uint32_t r = 0u; r < kFRows; ++r) {
            switch (r % 8u) {
                case 0u: fvals[r] = neg_zero; ++exp_ge_zero; break;
                case 1u: fvals[r] = pos_zero; ++exp_ge_zero; break;
                case 2u: fvals[r] = nan_a; ++exp_eq_nan; ++exp_ge_zero; break;
                case 3u: fvals[r] = nan_b; ++exp_eq_nan; ++exp_ge_zero; break;
                case 4u: fvals[r] = pos_inf; ++exp_ge_zero; break;
                case 5u: fvals[r] = neg_inf; break;
                case 6u: fvals[r] = -2.5; break;
                default: fvals[r] = 1.5; fvalid[r] = 0u; break; // NULL row
            }
        }
        TenzzaGpuSchedColChunkMeta f_meta =
            WriteRawFixedChunk<double>(store, fvals, &fvalid, 0ULL, false, true);

        // (a) Predicate EQ NaN (flags=1 => float total order: NaN == NaN for both NaN payloads)
        {
            TenzzaGpuSchedPredSpec pred{};
            pred.col_slot = 0u;
            pred.op = TENZZA_GPUSCHED_PRED_EQ;
            pred.lo_f64 = bits_to_f64(0x7FF8000000000000ULL);
            pred.flags = 1u;

            TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
            uint64_t out_cnt = 0ULL;
            uint64_t *lo_ptrs[1] = {&out_cnt};
            TenzzaGpuSchedScanAggDesc desc{};
            desc.num_rgs = 1u;
            desc.num_filter_cols = 1u;
            desc.num_preds = 1u;
            desc.num_aggs = 1u;
            desc.max_groups = 1u;
            desc.filter_chunks = &f_meta;
            desc.preds = &pred;
            desc.aggs = &agg;
            desc.out_agg_lo = lo_ptrs;
            TenzzaGpuSchedScanAggResult res{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
                  "P1-2 EQ NaN exec failed");
            CHECK(out_cnt == exp_eq_nan, "P1-2 EQ NaN count mismatch");
        }

        // (b) Predicate GE 0.0 (flags=1 => includes -0.0, +0.0, +Inf, both NaNs; excludes -Inf, -2.5, NULL)
        {
            TenzzaGpuSchedPredSpec pred{};
            pred.col_slot = 0u;
            pred.op = TENZZA_GPUSCHED_PRED_GE;
            pred.lo_f64 = 0.0;
            pred.flags = 1u;

            TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
            uint64_t out_cnt = 0ULL;
            uint64_t *lo_ptrs[1] = {&out_cnt};
            TenzzaGpuSchedScanAggDesc desc{};
            desc.num_rgs = 1u;
            desc.num_filter_cols = 1u;
            desc.num_preds = 1u;
            desc.num_aggs = 1u;
            desc.max_groups = 1u;
            desc.filter_chunks = &f_meta;
            desc.preds = &pred;
            desc.aggs = &agg;
            desc.out_agg_lo = lo_ptrs;
            TenzzaGpuSchedScanAggResult res{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
                  "P1-2 GE 0.0 exec failed");
            CHECK(out_cnt == exp_ge_zero, "P1-2 GE 0.0 count mismatch");
        }

        // (c) GROUP BY on double column: -0.0 & +0.0 merge into 1 group (0x0000...),
        //     both NaN payloads merge into 1 group (canonical qNaN 0x7FF8000000000000ULL),
        //     plus +Inf, -Inf, -2.5, and NULL => exactly 6 groups!
        {
            const uint32_t gslots[1] = {0u};
            TenzzaGpuSchedAggSpec aggs[2]{};
            aggs[0] = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
            aggs[1] = {TENZZA_GPUSCHED_AGG_SUM_F64, 0u, 1u, 0u};

            std::vector<int64_t> out_gk(16u, 0LL);
            std::vector<uint8_t> out_gkv(16u, 0u);
            std::vector<uint64_t> out_cnt(16u, 0ULL);
            std::vector<uint64_t> out_sum(16u, 0ULL);
            int64_t *gk_ptrs[1] = {out_gk.data()};
            uint8_t *gkv_ptrs[1] = {out_gkv.data()};
            uint64_t *lo_ptrs[2] = {out_cnt.data(), out_sum.data()};

            TenzzaGpuSchedScanAggDesc desc{};
            desc.num_rgs = 1u;
            desc.num_filter_cols = 0u;
            desc.num_payload_cols = 1u;
            desc.num_group_keys = 1u;
            desc.num_aggs = 2u;
            desc.max_groups = 16u;
            desc.payload_chunks = &f_meta;
            desc.group_key_payload_slots = gslots;
            desc.aggs = aggs;
            desc.out_group_keys = gk_ptrs;
            desc.out_group_key_valid = gkv_ptrs;
            desc.out_agg_lo = lo_ptrs;

            TenzzaGpuSchedScanAggResult res{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &desc, &res) == TENZZA_PRIM_OK,
                  "P1-2 float GROUP BY exec failed");
            CHECK(res.out_group_count == 6ULL, "P1-2 float GROUP BY did not merge -0.0/+0.0 & NaNs");
            bool saw_zero = false;
            bool saw_nan = false;
            for (uint64_t i = 0ULL; i < res.out_group_count; ++i) {
                if (out_gkv[i] == 0u) {
                    CHECK(out_cnt[i] == 100ULL, "P1-2 NULL group count mismatch");
                } else if (static_cast<uint64_t>(out_gk[i]) == 0x0000000000000000ULL) {
                    saw_zero = true;
                    CHECK(out_cnt[i] == 200ULL, "P1-2 -0.0/+0.0 merged group count mismatch");
                } else if (static_cast<uint64_t>(out_gk[i]) == 0x7FF8000000000000ULL) {
                    saw_nan = true;
                    CHECK(out_cnt[i] == 200ULL, "P1-2 NaN merged group count mismatch");
                    CHECK(out_sum[i] == 0x7FF8000000000000ULL,
                          "P1-2 SUM_F64 NaN not canonicalized");
                }
            }
            CHECK(saw_zero && saw_nan, "P1-2 missing canonical +0.0 or canonical NaN group");
        }
        CHECK(QueryLiveBytes(dev) == 0ULL, "P1-2 leaked VRAM");
        std::printf("[TEST] P1-2 DuckDB Float Total-Order Predicates & GROUP BY Merge PASS\n");
    }

    // 12. Test J (P0-6, P1-3, P1-6): Validation guards & non-64-aligned sub-page WHOLE_RG fallback
    {
        TenzzaGpuSchedAggSpec agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, 0u};
        uint64_t out_cnt = 0ULL;
        uint64_t *lo_ptrs[1] = {&out_cnt};

        // P0-6: num_rgs > 0 && num_filter_cols == 0 && num_payload_cols == 0 -> INVALID_ARG
        {
            TenzzaGpuSchedScanAggDesc d{};
            d.num_rgs = 1u;
            d.num_aggs = 1u;
            d.max_groups = 1u;
            d.aggs = &agg;
            d.out_agg_lo = lo_ptrs;
            TenzzaGpuSchedScanAggResult r{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_ERR_INVALID_ARG,
                  "P0-6 zero-column num_rgs>0 did not return INVALID_ARG");
        }

        // P1-6: limit_k != 0 -> UNSUPPORTED
        {
            TenzzaGpuSchedScanAggDesc d{};
            d.num_rgs = 1u;
            d.num_filter_cols = 1u;
            d.num_aggs = 1u;
            d.max_groups = 1u;
            d.limit_k = 10u;
            d.filter_chunks = raw_flt.data();
            d.aggs = &agg;
            d.out_agg_lo = lo_ptrs;
            TenzzaGpuSchedScanAggResult r{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_ERR_UNSUPPORTED,
                  "P1-6 limit_k != 0 did not return UNSUPPORTED");
        }

        // P1-6: out_agg_lo[0] == nullptr or dst_slot >= num_aggs -> INVALID_ARG
        {
            uint64_t *null_lo[1] = {nullptr};
            TenzzaGpuSchedScanAggDesc d{};
            d.num_rgs = 1u;
            d.num_filter_cols = 1u;
            d.num_aggs = 1u;
            d.max_groups = 1u;
            d.filter_chunks = raw_flt.data();
            d.aggs = &agg;
            d.out_agg_lo = null_lo;
            TenzzaGpuSchedScanAggResult r{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_ERR_INVALID_ARG,
                  "P1-6 null out_agg_lo[0] did not return INVALID_ARG");

            TenzzaGpuSchedAggSpec bad_agg = {TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 2u, 0u};
            d.aggs = &bad_agg;
            d.out_agg_lo = lo_ptrs;
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_ERR_INVALID_ARG,
                  "P2 bad dst_slot did not return INVALID_ARG");
        }

        // P1-3: Non-64-aligned rows_per_sp nullable payload falls back safely to WHOLE_RG
        {
            std::vector<int64_t> vals(300u, 10LL);
            std::vector<uint8_t> valid(300u, 1u);
            for (uint32_t i = 0u; i < 300u; i += 3u) valid[i] = 0u;
            TenzzaGpuSchedColChunkMeta pm =
                WriteRawFixedChunk<int64_t>(store, vals, &valid, 0ULL, true, false);
            pm.subpage_entry.rows_per_sp = 100u; // Not a multiple of 64 -> must fall back to WHOLE_RG!
            pm.subpage_entry.num_subpages = 3u;
            pm.subpage_entry.sp_offsets[0] = 16u;
            pm.subpage_entry.sp_offsets[1] = 16u + 100u * 8u;
            pm.subpage_entry.sp_offsets[2] = 16u + 200u * 8u;
            pm.subpage_entry.sp_offsets[3] = 16u + 300u * 8u;

            TenzzaGpuSchedAggSpec sum_agg = {TENZZA_GPUSCHED_AGG_SUM_I128, 0u, 0u, 0u};
            uint64_t s_lo = 0ULL;
            int64_t s_hi = 0LL;
            uint64_t *s_lo_p[1] = {&s_lo};
            int64_t *s_hi_p[1] = {&s_hi};
            TenzzaGpuSchedScanAggDesc d{};
            d.num_rgs = 1u;
            d.num_payload_cols = 1u;
            d.num_aggs = 1u;
            d.max_groups = 1u;
            d.payload_chunks = &pm;
            d.aggs = &sum_agg;
            d.out_agg_lo = s_lo_p;
            d.out_agg_hi = s_hi_p;
            TenzzaGpuSchedScanAggResult r{};
            CHECK(tenzza_gpu_scheduler_exec_scan_agg(sched, &d, &r) == TENZZA_PRIM_OK,
                  "P1-3 non-64-aligned rows_per_sp fallback failed");
            CHECK(s_hi == 0LL && s_lo == 2000ULL, "P1-3 fallback SUM mismatch");
        }
        CHECK(QueryLiveBytes(dev) == 0ULL, "Test J leaked VRAM");
        std::printf("[TEST] P0-6/P1-3/P1-6 Validation & WHOLE_RG Fallback Guards PASS\n");
    }

    // 13. Test F: SIP Probe & Spill Agg clean UNSUPPORTED stubs + stats API
    {
        TenzzaGpuSchedSipProbeDesc sip_d{};
        TenzzaGpuSchedSipProbeResult sip_r{};
        CHECK(tenzza_gpu_scheduler_exec_sip_probe(sched, &sip_d, &sip_r) ==
                  TENZZA_PRIM_ERR_UNSUPPORTED,
              "exec_sip_probe stub status mismatch");

        TenzzaGpuSchedSpillAggDesc sp_d{};
        TenzzaGpuSchedSpillAggResult sp_r{};
        CHECK(tenzza_gpu_scheduler_exec_spill_agg(sched, &sp_d, &sp_r) ==
                  TENZZA_PRIM_ERR_UNSUPPORTED,
              "exec_spill_agg stub status mismatch");

        TenzzaGpuSchedulerStats st{};
        CHECK(tenzza_gpu_scheduler_stats(sched, &st) == TENZZA_PRIM_OK, "stats failed");
        CHECK(st.waves_executed > 0ULL && st.transport_kind != TENZZA_GPUSCHED_TRANSPORT_NONE,
              "stats fields invalid");
    }

    CHECK(tenzza_gpu_scheduler_destroy(sched) == TENZZA_PRIM_OK, "destroy failed");
    CHECK(QueryLiveBytes(dev) == 0ULL, "post-destroy query_live_bytes != 0");
    std::printf("[TEST] ALL GPU_SCHEDULER SANITIZER TESTS PASSED\n");
    return 0;
}
