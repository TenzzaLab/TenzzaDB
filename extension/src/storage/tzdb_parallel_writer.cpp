// SPDX-License-Identifier: Apache-2.0
// TzdbLocalRgBuffer, TzdbParallelWriter, and WriteQueryToTzdb/AppendQueryToTzdb.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"
#include "storage/tzdb_delta_compactor.hpp"

namespace duckdb {
namespace tenzza {

namespace tzdb_detail {
void ResolveRefDagTargets(const std::vector<FlattenedColumn> &cols,
                          const std::vector<TzdbColSchema> &schemas, uint32_t rg_rows,
                          const std::vector<uint32_t> &fixed_cols,
                          const std::vector<uint32_t> &varchar_cols,
                          std::vector<int> &out_ref_target);
bool EncodeFixedRefDeltaWithDecodedBase(const std::vector<FlattenedColumn> &cols,
                                        const std::vector<TzdbColSchema> &schemas, uint32_t c,
                                        uint32_t ref_idx, const uint8_t *decoded_base_data,
                                        uint32_t rg_rows, uint32_t outer_codec_pref,
                                        std::vector<uint8_t> &out_bytes, TzdbChunkDesc &out_desc,
                                        TzdbRgAggStats *out_agg = nullptr,
                                        TzdbRgSubPageEntry *out_subpage = nullptr);
} // namespace tzdb_detail

using namespace tzdb_detail;

// ============================================================================
// TzdbLocalRgBuffer & TzdbParallelWriter Implementation
// ============================================================================

struct TzdbLocalRgBuffer::Impl {
    std::vector<FlattenedColumn> cols;
    std::vector<uint32_t> varchar_col_indices;
    std::vector<uint8_t> fixed_dst_scratch;
    std::vector<uint8_t> varchar_dst_scratch;

    void Init(const std::vector<TzdbColSchema> &schemas, uint32_t rg_target_rows) {
        cols.resize(schemas.size());
        varchar_col_indices.clear();
        for (size_t c = 0; c < schemas.size(); ++c) {
            InitFlattenedColumn(cols[c], schemas[c], rg_target_rows);
            if (schemas[c].logical_type == TZDB_TYPE_VARCHAR) {
                varchar_col_indices.push_back(static_cast<uint32_t>(c));
            }
        }
    }

    void ResetKeepingCapacity() {
        const size_t kMaxRetainedColBytes = 48u * 1024u * 1024u;
        for (size_t c = 0; c < cols.size(); ++c) {
            ResetFlattenedColumnKeepingCapacity(cols[c]);
            if (cols[c].str_bytes.capacity() > kMaxRetainedColBytes) {
                cols[c].str_bytes.Release();
            }
            if (cols[c].fixed_bytes.capacity() > kMaxRetainedColBytes) {
                cols[c].fixed_bytes.Release();
            }
        }
        if (fixed_dst_scratch.capacity() > 32u * 1024u * 1024u) {
            std::vector<uint8_t>().swap(fixed_dst_scratch);
        }
        if (varchar_dst_scratch.capacity() > 32u * 1024u * 1024u) {
            std::vector<uint8_t>().swap(varchar_dst_scratch);
        }
    }

    size_t EstimateBytes() const {
        size_t total = 0u;
        for (size_t c = 0; c < cols.size(); ++c) {
            const FlattenedColumn &fc = cols[c];
            total += fc.fixed_bytes.size() + fc.str_bytes.size() +
                     fc.str_offsets.size() * sizeof(uint32_t) +
                     fc.valid_bits.size() * sizeof(uint64_t);
        }
        return total;
    }
};

TzdbLocalRgBuffer::TzdbLocalRgBuffer()
    : impl_(new Impl()), buffered_rows_(0u), rg_target_rows_(kDefaultRgRows) {}

TzdbLocalRgBuffer::~TzdbLocalRgBuffer() {}

void TzdbLocalRgBuffer::Init(const std::vector<TzdbColSchema> &schemas, uint32_t rg_target_rows) {
    rg_target_rows_ = (rg_target_rows > 0u) ? rg_target_rows : kDefaultRgRows;
    buffered_rows_ = 0u;
    impl_->Init(schemas, rg_target_rows_);
}

void TzdbLocalRgBuffer::AppendChunk(DataChunk &chunk) {
    const idx_t cnt = chunk.size();
    if (cnt == 0u) {
        return;
    }
    const size_t num_cols = impl_->cols.size();
    for (size_t c = 0; c < num_cols; ++c) {
        FlattenedColumn &col = impl_->cols[c];
        if (col.is_varchar) {
            AppendVarcharVectorToCol(col, chunk.data[c], cnt);
        } else {
            AppendFixedVectorToCol(col, chunk.data[c], cnt);
        }
    }
    buffered_rows_ += static_cast<uint32_t>(cnt);
}

bool TzdbLocalRgBuffer::ShouldFlush() const {
    if (buffered_rows_ >= rg_target_rows_) {
        return true;
    }
    for (size_t i = 0; i < impl_->varchar_col_indices.size(); ++i) {
        const uint32_t c = impl_->varchar_col_indices[i];
        if (impl_->cols[c].str_bytes.size() >= kMaxLocalVarcharRgBytes) {
            return true;
        }
    }
    return false;
}

void TzdbLocalRgBuffer::ResetKeepingCapacity() {
    impl_->ResetKeepingCapacity();
    buffered_rows_ = 0u;
}

struct TzdbParallelWriter::Impl {
    std::string file_path;
    std::string tmp_path;
    bool append;
    bool opened;
    bool committed;
    int fd;
    uint32_t outer_codec_pref;
    uint32_t rg_target_rows;
    uint64_t flush_threshold;
    std::vector<TzdbColSchema> col_schemas;
    std::vector<uint32_t> fixed_col_indices;
    std::vector<uint32_t> varchar_col_indices;
    const TenzzaTzdbCodecAPI *api;
    std::atomic<bool> gpu_encode_available;
    std::atomic<uint32_t> in_flight_encodes;
    CountingSemaphore gpu_sem;

    std::mutex mu;
    uint64_t next_row_start;
    uint32_t next_rg_idx;
    uint32_t next_stripe_idx;
    uint64_t file_cursor;
    uint64_t rows_written;
    uint32_t rgs_written;
    uint64_t next_submit_rg_seq;
    uint64_t next_commit_rg_seq;
    struct CompletedRgCommit {
        uint32_t rg_rows;
        std::vector<EncodedChunkItem> rg_encoded;
        CompletedRgCommit() : rg_rows(0u) {}
    };
    std::map<uint64_t, CompletedRgCommit> reorder_rgs;
    bool emit_agg_stats;
    bool emit_skip_index;
    bool emit_subpage_index;
    ActiveStripeBuffer active_stripe;
    std::vector<TzdbStripeDesc> all_stripes;
    std::vector<TzdbChunkDesc> all_chunks;
    std::vector<TzdbRgAggStats> all_agg_stats;
    std::vector<TzdbRgSkipIndexData> all_skip_idx;
    std::vector<TzdbRgSubPageEntry> all_subpages;
    std::chrono::steady_clock::time_point t0;

    // Bounded async RG encode queue + recycled TzdbLocalRgBuffer::Impl free-list: decouples
    // DuckDB scanner threads from TZDB inner encoding + Zstd compression so Parquet scanning
    // overlaps ~100% with background RG encoding & stripe flushing.
    struct PendingRgEncode {
        std::unique_ptr<TzdbLocalRgBuffer::Impl> rg_impl;
        uint32_t rg_rows;
        size_t approx_bytes;
        uint64_t rg_seq;

        PendingRgEncode() : rg_rows(0u), approx_bytes(0u), rg_seq(0ULL) {}
    };
    std::mutex enc_mu;
    std::condition_variable enc_not_full_cv;
    std::condition_variable enc_done_cv;
    std::deque<PendingRgEncode> enc_queue;
    std::vector<std::unique_ptr<TzdbLocalRgBuffer::Impl>> free_rg_bufs;
    size_t enc_queued_bytes;
    size_t max_encode_workers;
    size_t max_queued_rgs;
    size_t max_queued_bytes;
    size_t active_pool_workers;
    bool enc_stop;
    bool enc_abort;
    bool enc_failed;
    std::string enc_err;

    // Bounded depth-1 background stripe flusher: moves stripe NVMe writes OUT of impl_->mu
    // so all encoding threads continue encoding stripe N+1 while stripe N flushes in parallel!
    std::mutex flush_mu;
    std::condition_variable flush_cv;
    uint32_t next_flush_stripe_idx;
    bool has_pending_stripe;
    bool flush_stop;
    bool flush_failed;
    std::string flush_err;
    ActiveStripeBuffer pending_stripe;
    std::thread flusher_thread;

    Impl()
        : append(false),
          opened(false),
          committed(false),
          fd(-1),
          outer_codec_pref(TENZZA_TZDB_OUTER_PREF_AUTO),
          rg_target_rows(kDefaultRgRows),
          flush_threshold(0ULL),
          api(nullptr),
          gpu_encode_available(false),
          in_flight_encodes(0u),
          gpu_sem(GetMaxConcurrentGpuEncoders()),
          next_row_start(0ULL),
          next_rg_idx(0u),
          next_stripe_idx(0u),
          file_cursor(0ULL),
          rows_written(0ULL),
          rgs_written(0u),
          next_submit_rg_seq(0ULL),
          next_commit_rg_seq(0ULL),
          emit_agg_stats(false),
          emit_skip_index(false),
          emit_subpage_index(false),
          enc_queued_bytes(0u),
          max_encode_workers(4u),
          max_queued_rgs(8u),
          max_queued_bytes(512ULL << 20),
          active_pool_workers(0u),
          enc_stop(false),
          enc_abort(false),
          enc_failed(false),
          next_flush_stripe_idx(0u),
          has_pending_stripe(false),
          flush_stop(false),
          flush_failed(false) {}

    bool CanEnqueueRgLocked() const {
        return enc_queue.size() < 2u ||
               (enc_queue.size() < max_queued_rgs && enc_queued_bytes < max_queued_bytes);
    }

    void ConfigureAsyncEncoders() {
        size_t workers = GetTzdbLoadThreads();
        if (ScopedWriteThreadsCapSlot() > 0u) {
            workers = std::min<size_t>(workers, ScopedWriteThreadsCapSlot());
        }
        max_encode_workers = std::max<size_t>(1u, workers);
        // Tightly bound queued raw RGs so scanners recycle L3-warm buffers without triggering
        // multi-GiB glibc mmap / zero-fill page-fault / munmap storms while encoders never starve.
        max_queued_rgs =
            std::max<size_t>(2u, std::min<size_t>(4u, (max_encode_workers + 1u) / 2u));
        max_queued_bytes = 512ULL << 20;
    }

    bool EncodeAndCommitRg(std::unique_ptr<TzdbLocalRgBuffer::Impl> rg_impl, uint32_t rg_rows,
                           uint64_t rg_seq,
                           std::string &err) {
        const uint32_t num_cols = static_cast<uint32_t>(col_schemas.size());
        std::vector<FlattenedColumn> &cols = rg_impl->cols;
        for (uint32_t c = 0u; c < num_cols; ++c) {
            FinalizeFlattenedColumn(cols[c]);
        }

        std::vector<EncodedChunkItem> rg_encoded(num_cols);
        std::atomic<bool> rg_failed(false);
        std::mutex rg_err_mu;
        std::string rg_err;

        auto record_err = [&](const std::string &msg) {
            if (!rg_failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(rg_err_mu);
                rg_err = msg;
            }
        };

        // 1. O(1) zero-GPU fast-path for all-NULL and all-valid constant columns.
        const bool emit_agg = emit_agg_stats;
        const bool emit_skip = emit_skip_index;
        const bool emit_sp = emit_subpage_index;
        std::vector<uint32_t> gpu_fixed_cols;
        gpu_fixed_cols.reserve(fixed_col_indices.size());
        for (size_t k = 0; k < fixed_col_indices.size(); ++k) {
            const uint32_t c = fixed_col_indices[k];
            const FlattenedColumn &fc = cols[c];
            if (fc.all_null || (fc.all_constant && !fc.has_null)) {
                EmitConstantFixedChunk(fc, col_schemas[c], 0ULL, rg_rows, rg_encoded[c].bytes,
                                       rg_encoded[c].desc, emit_agg ? &rg_encoded[c].agg : nullptr,
                                       emit_sp ? &rg_encoded[c].subpage : nullptr);
                if (!fc.all_null && rg_rows > 0u) {
                    if (!IsTzdbFixedFloating(col_schemas[c].logical_type) ||
                        rg_encoded[c].desc.zone_map.has_min_max != 0u) {
                        rg_encoded[c].desc.zone_map.reserved[0] |=
                            (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC);
                    }
                    if (rg_rows == 1u) rg_encoded[c].desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_UNIQUE;
                    rg_encoded[c].desc.zone_map.distinct_count = 1ULL;
                }
            } else {
                gpu_fixed_cols.push_back(c);
            }
        }

        std::vector<uint32_t> gpu_varchar_cols;
        gpu_varchar_cols.reserve(varchar_col_indices.size());
        for (size_t k = 0; k < varchar_col_indices.size(); ++k) {
            const uint32_t c = varchar_col_indices[k];
            const FlattenedColumn &fc = cols[c];
            if (fc.all_null || (fc.all_constant && !fc.has_null)) {
                EmitConstantVarcharChunk(fc, 0ULL, rg_rows, rg_encoded[c].bytes, rg_encoded[c].desc,
                                         emit_agg ? &rg_encoded[c].agg : nullptr,
                                         emit_sp ? &rg_encoded[c].subpage : nullptr);
                if (!fc.all_null && rg_rows > 0u) {
                    rg_encoded[c].desc.zone_map.reserved[0] |=
                        (TZDB_ZM_FLAG_SORTED_ASC | TZDB_ZM_FLAG_SORTED_DESC);
                    if (rg_rows == 1u) rg_encoded[c].desc.zone_map.reserved[0] |= TZDB_ZM_FLAG_UNIQUE;
                    rg_encoded[c].desc.zone_map.distinct_count = 1ULL;
                }
                if (emit_skip) {
                    BuildVarcharConstantRgSkipIndex(fc.all_null, fc.const_str_val,
                                                    rg_encoded[c].skip_idx);
                }
            } else {
                gpu_varchar_cols.push_back(c);
            }
        }

        if (gpu_varchar_cols.size() > 1u) {
            std::sort(gpu_varchar_cols.begin(), gpu_varchar_cols.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (cols[a].str_bytes.size() != cols[b].str_bytes.size()) {
                              return cols[a].str_bytes.size() > cols[b].str_bytes.size();
                          }
                          return a < b;
                      });
        }

        auto encode_fixed_group = [&](std::vector<uint8_t> &fixed_dst) {
            if (gpu_fixed_cols.empty()) return;
            const uint32_t nf = static_cast<uint32_t>(gpu_fixed_cols.size());
            std::vector<TzdbFixedEncodeInput> inputs(nf);
            size_t est_cap = 0u;
            for (uint32_t k = 0u; k < nf; ++k) {
                const uint32_t c = gpu_fixed_cols[k];
                const TzdbColSchema &sc = col_schemas[c];
                const FlattenedColumn &fc = cols[c];
                TzdbFixedEncodeInput &in = inputs[k];
                std::memset(&in, 0, sizeof(in));
                in.data = fc.fixed_bytes.data();
                in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
                in.row_start = 0ULL;
                in.row_count = rg_rows;
                in.elem_bytes = sc.type_width;
                in.logical_type = sc.logical_type;
                in.is_signed = IsTzdbFixedSigned(sc.logical_type) ? 1u : 0u;
                in.is_floating = IsTzdbFixedFloating(sc.logical_type) ? 1u : 0u;
                in.has_null = fc.has_null ? 1u : 0u;
                const size_t vbytes = fc.has_null ? tzdb_valid_bitmask_bytes(rg_rows) : 0u;
                est_cap += static_cast<size_t>(rg_rows) * sc.type_width + vbytes + 8192u;
            }

            if (gpu_encode_available.load(std::memory_order_relaxed)) {
                if (fixed_dst.size() < est_cap) {
                    fixed_dst.resize(est_cap);
                }
                std::vector<TzdbChunkDesc> descs(nf);
                size_t total_written = 0u;
                int32_t rc = api->encode_fixed_batch(
                    inputs.data(), nf, outer_codec_pref, TENZZA_CODEC_FLAG_HOST_IO, nullptr,
                    fixed_dst.data(), fixed_dst.size(), descs.data(), &total_written);
                if (rc == TENZZA_CODEC_ERR_OUTPUT_OVERFLOW && total_written > 0u) {
                    fixed_dst.resize(total_written);
                    rc = api->encode_fixed_batch(
                        inputs.data(), nf, outer_codec_pref, TENZZA_CODEC_FLAG_HOST_IO, nullptr,
                        fixed_dst.data(), fixed_dst.size(), descs.data(), &total_written);
                }
                if (rc == TENZZA_CODEC_OK) {
                    for (uint32_t k = 0u; k < nf; ++k) {
                        const uint32_t c = gpu_fixed_cols[k];
                        EncodedChunkItem &item = rg_encoded[c];
                        item.desc = descs[k];
                        const uint32_t cbytes = descs[k].compressed_bytes;
                        if (cbytes > 0u) {
                            const uint64_t off = descs[k].file_offset;
                            if (off + cbytes > fixed_dst.size()) {
                                record_err("GPU fixed encoder returned out-of-range chunk slice");
                                return;
                            }
                            item.bytes.assign(fixed_dst.data() + off,
                                              fixed_dst.data() + off + cbytes);
                        }
                        if (emit_sp) {
                            BuildOrReframeGpuEncodedChunkSubPage(outer_codec_pref, true, item.bytes,
                                                                 item.desc, item.subpage);
                        }
                    }
                    return;
                }
                if (rc == TENZZA_CODEC_ERR_DEVICE) {
                    gpu_encode_available.store(false, std::memory_order_relaxed);
                } else {
                    record_err("tenzza_tzdb_encode_fixed_batch failed with status " +
                               std::to_string(rc));
                    return;
                }
            }

            for (uint32_t k = 0u; k < nf; ++k) {
                const uint32_t c = gpu_fixed_cols[k];
                EncodeFixedRgCpuFallback(inputs[k], rg_encoded[c].bytes, rg_encoded[c].desc,
                                         nullptr, emit_sp ? &rg_encoded[c].subpage : nullptr,
                                         emit_sp);
            }
        };

        auto encode_varchar_one = [&](uint32_t c, std::vector<uint8_t> &v_dst) {
            const FlattenedColumn &fc = cols[c];
            TzdbVarcharEncodeInput in;
            std::memset(&in, 0, sizeof(in));
            in.offsets = fc.str_offsets.data();
            in.bytes = fc.str_bytes.empty() ? nullptr : fc.str_bytes.data();
            in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
            in.row_start = 0ULL;
            in.row_count = rg_rows;
            in.bytes_len = static_cast<uint32_t>(fc.str_bytes.size());
            in.has_null = fc.has_null ? 1u : 0u;

            if (gpu_encode_available.load(std::memory_order_relaxed)) {
                const size_t vbytes = fc.has_null ? tzdb_valid_bitmask_bytes(rg_rows) : 0u;
                const size_t est_cap = sizeof(TzdbInnerVarcharRawHeader) +
                                       (static_cast<size_t>(rg_rows) + 1u) * sizeof(uint32_t) +
                                       fc.str_bytes.size() + vbytes + 16384u;
                if (v_dst.size() < est_cap) {
                    v_dst.resize(est_cap);
                }
                TzdbChunkDesc desc;
                std::memset(&desc, 0, sizeof(desc));
                int32_t rc = api->encode_varchar_rg(&in, outer_codec_pref, TENZZA_CODEC_FLAG_HOST_IO,
                                                    nullptr, v_dst.data(), v_dst.size(), &desc);
                if (rc == TENZZA_CODEC_ERR_OUTPUT_OVERFLOW && desc.compressed_bytes > 0u) {
                    v_dst.resize(desc.compressed_bytes);
                    rc = api->encode_varchar_rg(&in, outer_codec_pref, TENZZA_CODEC_FLAG_HOST_IO,
                                                nullptr, v_dst.data(), v_dst.size(), &desc);
                }
                if (rc == TENZZA_CODEC_OK) {
                    rg_encoded[c].desc = desc;
                    if (desc.compressed_bytes > 0u) {
                        rg_encoded[c].bytes.assign(v_dst.data(),
                                                   v_dst.data() + desc.compressed_bytes);
                    } else {
                        rg_encoded[c].bytes.clear();
                    }
                    if (emit_sp) {
                        BuildOrReframeGpuEncodedChunkSubPage(outer_codec_pref, true,
                                                             rg_encoded[c].bytes,
                                                             rg_encoded[c].desc,
                                                             rg_encoded[c].subpage);
                    }
                    return;
                }
                if (rc == TENZZA_CODEC_ERR_DEVICE) {
                    gpu_encode_available.store(false, std::memory_order_relaxed);
                } else {
                    record_err("tenzza_tzdb_encode_varchar_rg failed with status " +
                               std::to_string(rc));
                    return;
                }
            }

            EncodeVarcharRgCpuFallback(in, rg_encoded[c].bytes, rg_encoded[c].desc, nullptr,
                                       emit_sp ? &rg_encoded[c].subpage : nullptr, emit_sp);
        };

        // 2. Multi-core general CPU encoder (Zstd/LZ4 + ByteSplit/DictBS/VarcharSubstream)
        // runs across async encode workers with zero GPU semaphore bottleneck!
        const bool has_fixed = !gpu_fixed_cols.empty();
        const size_t nv = gpu_varchar_cols.size();
        const size_t total_tasks = (has_fixed ? 1u : 0u) + nv;

        if (total_tasks > 0u && UseFastCpuTzdbEncoder(outer_codec_pref)) {
            ScopedAtomicCounter in_flight(in_flight_encodes);
            const size_t total_col_tasks = gpu_fixed_cols.size() + gpu_varchar_cols.size();
            const bool parallel_cols =
                (in_flight.value_after_inc <= 2u && total_col_tasks >= 4u &&
                 max_encode_workers > 1u);

            // Order-independent depth-1 Ref DAG (allows forward refs ref > c & nullable roots).
            std::vector<int> ref_target(num_cols, -1);
            ResolveRefDagTargets(cols, col_schemas, rg_rows, gpu_fixed_cols, gpu_varchar_cols,
                                 ref_target);

            // Decoded base values for nullable fixed root columns referenced by fixed leaves.
            std::vector<std::vector<uint8_t>> decoded_root_vals(num_cols);

            auto encode_one_fixed = [&](uint32_t c, int preselected_ref) {
                TzdbRgAggStats *agg_ptr = emit_agg ? &rg_encoded[c].agg : nullptr;
                TzdbRgSubPageEntry *sp_ptr = emit_sp ? &rg_encoded[c].subpage : nullptr;
                if (preselected_ref >= 0) {
                    const uint32_t ridx = static_cast<uint32_t>(preselected_ref);
                    const uint8_t *base_ptr =
                        !decoded_root_vals[ridx].empty() ? decoded_root_vals[ridx].data() : nullptr;
                    if (EncodeFixedRefDeltaWithDecodedBase(cols, col_schemas, c, ridx, base_ptr,
                                                           rg_rows, outer_codec_pref,
                                                           rg_encoded[c].bytes, rg_encoded[c].desc,
                                                           agg_ptr, sp_ptr)) {
                        return;
                    }
                }
                const TzdbColSchema &sc = col_schemas[c];
                const FlattenedColumn &fc = cols[c];
                TzdbFixedEncodeInput in;
                std::memset(&in, 0, sizeof(in));
                in.data = fc.fixed_bytes.data();
                in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
                in.row_start = 0ULL;
                in.row_count = rg_rows;
                in.elem_bytes = sc.type_width;
                in.logical_type = sc.logical_type;
                in.is_signed = IsTzdbFixedSigned(sc.logical_type) ? 1u : 0u;
                in.is_floating = IsTzdbFixedFloating(sc.logical_type) ? 1u : 0u;
                in.has_null = fc.has_null ? 1u : 0u;
                EncodeFixedRgFastCpu(in, outer_codec_pref, rg_encoded[c].bytes, rg_encoded[c].desc,
                                     agg_ptr, sp_ptr, emit_sp);
            };

            auto encode_one_varchar = [&](uint32_t c, int preselected_ref) {
                TzdbRgAggStats *agg_ptr = emit_agg ? &rg_encoded[c].agg : nullptr;
                TzdbRgSubPageEntry *sp_ptr = emit_sp ? &rg_encoded[c].subpage : nullptr;
                if (preselected_ref >= 0 &&
                    EncodeVarcharRefMaskWithTarget(cols, c, static_cast<uint32_t>(preselected_ref),
                                                   rg_rows, outer_codec_pref, rg_encoded[c].bytes,
                                                   rg_encoded[c].desc, agg_ptr, sp_ptr)) {
                    return;
                }
                const FlattenedColumn &fc = cols[c];
                TzdbVarcharEncodeInput in;
                std::memset(&in, 0, sizeof(in));
                in.offsets = fc.str_offsets.data();
                in.bytes = fc.str_bytes.empty() ? nullptr : fc.str_bytes.data();
                in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
                in.row_start = 0ULL;
                in.row_count = rg_rows;
                in.bytes_len = static_cast<uint32_t>(fc.str_bytes.size());
                in.has_null = fc.has_null ? 1u : 0u;
                EncodeVarcharRgFastCpu(in, outer_codec_pref, rg_encoded[c].bytes,
                                       rg_encoded[c].desc, agg_ptr, sp_ptr, emit_sp);
            };

            struct ColEncodeTask {
                uint32_t col_idx;
                bool is_varchar;
                size_t weight;
            };
            std::vector<ColEncodeTask> root_tasks;
            std::vector<ColEncodeTask> leaf_tasks;
            root_tasks.reserve(total_col_tasks);
            for (size_t vi = 0u; vi < gpu_varchar_cols.size(); ++vi) {
                const uint32_t c = gpu_varchar_cols[vi];
                ColEncodeTask t{c, true, cols[c].str_bytes.size() + static_cast<size_t>(rg_rows) * 4u + 1u};
                if (ref_target[c] >= 0) leaf_tasks.push_back(t);
                else root_tasks.push_back(t);
            }
            for (size_t k = 0u; k < gpu_fixed_cols.size(); ++k) {
                const uint32_t c = gpu_fixed_cols[k];
                ColEncodeTask t{c, false, static_cast<size_t>(rg_rows) * col_schemas[c].type_width};
                if (ref_target[c] >= 0) leaf_tasks.push_back(t);
                else root_tasks.push_back(t);
            }
            auto by_weight_desc = [](const ColEncodeTask &a, const ColEncodeTask &b) {
                if (a.weight != b.weight) return a.weight > b.weight;
                return a.col_idx < b.col_idx;
            };
            std::sort(root_tasks.begin(), root_tasks.end(), by_weight_desc);
            std::sort(leaf_tasks.begin(), leaf_tasks.end(), by_weight_desc);

            auto run_phase = [&](const std::vector<ColEncodeTask> &tasks) {
                if (tasks.empty()) return;
                if (parallel_cols && tasks.size() >= 2u) {
                    TzdbDecompPool().ParallelFor(
                        tasks.size(),
                        [&](size_t idx) {
                            const ColEncodeTask &t = tasks[idx];
                            if (t.is_varchar) encode_one_varchar(t.col_idx, ref_target[t.col_idx]);
                            else encode_one_fixed(t.col_idx, ref_target[t.col_idx]);
                        },
                        max_encode_workers);
                } else {
                    for (size_t idx = 0u; idx < tasks.size(); ++idx) {
                        const ColEncodeTask &t = tasks[idx];
                        if (t.is_varchar) encode_one_varchar(t.col_idx, ref_target[t.col_idx]);
                        else encode_one_fixed(t.col_idx, ref_target[t.col_idx]);
                    }
                }
            };

            // Phase 1: encode all root / standalone columns.
            run_phase(root_tasks);

            // Decode nullable fixed roots ONCE so leaf residuals match every CPU/GPU reader bit-for-bit!
            if (!leaf_tasks.empty()) {
                std::vector<uint8_t> need_decode_root(num_cols, 0u);
                for (size_t i = 0u; i < leaf_tasks.size(); ++i) {
                    if (!leaf_tasks[i].is_varchar) {
                        const int r = ref_target[leaf_tasks[i].col_idx];
                        if (r >= 0 && cols[static_cast<uint32_t>(r)].has_null) {
                            need_decode_root[static_cast<uint32_t>(r)] = 1u;
                        }
                    }
                }
                for (uint32_t r = 0u; r < num_cols; ++r) {
                    if (!need_decode_root[r]) continue;
                    const uint32_t eb = col_schemas[r].type_width;
                    decoded_root_vals[r].assign(static_cast<size_t>(rg_rows) * eb, 0u);
                    const EncodedChunkItem &item = rg_encoded[r];
                    TzdbFixedDecodeChunkDesc fd;
                    std::memset(&fd, 0, sizeof(fd));
                    fd.row_count = rg_rows;
                    fd.elem_bytes = eb;
                    fd.compressed_bytes = item.desc.compressed_bytes;
                    fd.uncompressed_bytes = item.desc.uncompressed_bytes;
                    fd.inner_codec = item.desc.inner_codec;
                    fd.outer_codec = item.desc.outer_codec;
                    fd.validity_mode = item.desc.validity_mode;
                    if (FallbackCpuDecodeFixedChunk(&fd, item.bytes.empty() ? nullptr : item.bytes.data(),
                                                    decoded_root_vals[r].data(), nullptr, false) !=
                        TENZZA_CODEC_OK) {
                        // Fail-closed: disable fixed leaves targeting this root if decode declined.
                        decoded_root_vals[r].clear();
                        for (size_t i = 0u; i < leaf_tasks.size(); ++i) {
                            if (!leaf_tasks[i].is_varchar &&
                                ref_target[leaf_tasks[i].col_idx] == static_cast<int>(r)) {
                                ref_target[leaf_tasks[i].col_idx] = -1;
                            }
                        }
                    }
                }
                // Phase 2: encode all leaf ref-delta / ref-mask columns.
                run_phase(leaf_tasks);
            }
        } else if (total_tasks > 0u) {
            ScopedAtomicCounter in_flight(in_flight_encodes);
            if (gpu_encode_available.load(std::memory_order_relaxed)) {
                SemaphorePermitGuard base_permit(gpu_sem, 1u);
                const size_t want_extra =
                    (in_flight.value_after_inc <= 2u && total_tasks > 1u)
                        ? std::min<size_t>(kMaxIntraRgHelperPermits, total_tasks - 1u)
                        : 0u;
                ExtraPermitsGuard extra_permits(gpu_sem, want_extra);

                if (extra_permits.count == 0u) {
                    if (has_fixed) {
                        encode_fixed_group(rg_impl->fixed_dst_scratch);
                    }
                    for (size_t vi = 0; vi < nv && !rg_failed.load(std::memory_order_acquire);
                         ++vi) {
                        encode_varchar_one(gpu_varchar_cols[vi], rg_impl->varchar_dst_scratch);
                    }
                } else {
                    std::atomic<size_t> next_task(0u);
                    auto run_tasks = [&](std::vector<uint8_t> &v_scratch) {
                        for (;;) {
                            if (rg_failed.load(std::memory_order_acquire)) return;
                            const size_t t = next_task.fetch_add(1u, std::memory_order_relaxed);
                            if (t >= total_tasks) return;
                            if (has_fixed && t == 0u) {
                                encode_fixed_group(rg_impl->fixed_dst_scratch);
                            } else {
                                const size_t vi = has_fixed ? (t - 1u) : t;
                                encode_varchar_one(gpu_varchar_cols[vi], v_scratch);
                            }
                        }
                    };
                    std::vector<std::thread> helpers;
                    helpers.reserve(extra_permits.count);
                    for (size_t h = 0; h < extra_permits.count; ++h) {
                        helpers.push_back(std::thread([&]() {
                            std::vector<uint8_t> helper_v_scratch;
                            run_tasks(helper_v_scratch);
                        }));
                    }
                    run_tasks(rg_impl->varchar_dst_scratch);
                    for (size_t h = 0; h < helpers.size(); ++h) {
                        if (helpers[h].joinable()) helpers[h].join();
                    }
                }
            } else {
                if (has_fixed) {
                    encode_fixed_group(rg_impl->fixed_dst_scratch);
                }
                for (size_t vi = 0; vi < nv && !rg_failed.load(std::memory_order_acquire); ++vi) {
                    encode_varchar_one(gpu_varchar_cols[vi], rg_impl->varchar_dst_scratch);
                }
            }
        }

        // Build optional per-RG Split-Block Bloom & Trigram skip indexes before recycling `cols`
        // (covers all encoding paths: fast CPU, ref-delta/ref-mask, GPU batch, and CPU fallback).
        if (emit_skip && !rg_failed.load(std::memory_order_acquire)) {
            auto build_skip_for_col = [&](uint32_t c) {
                const TzdbColSchema &sc = col_schemas[c];
                const FlattenedColumn &fc = cols[c];
                if (sc.logical_type == TZDB_TYPE_VARCHAR) {
                    TzdbVarcharEncodeInput in;
                    std::memset(&in, 0, sizeof(in));
                    in.offsets = fc.str_offsets.data();
                    in.bytes = fc.str_bytes.empty() ? nullptr : fc.str_bytes.data();
                    in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
                    in.row_start = 0ULL;
                    in.row_count = rg_rows;
                    in.bytes_len = static_cast<uint32_t>(fc.str_bytes.size());
                    in.has_null = fc.has_null ? 1u : 0u;
                    BuildVarcharRgSkipIndex(in, rg_encoded[c].desc, rg_encoded[c].skip_idx);
                } else {
                    TzdbFixedEncodeInput in;
                    std::memset(&in, 0, sizeof(in));
                    in.data = fc.fixed_bytes.data();
                    in.valid_bits = fc.has_null ? fc.valid_bits.data() : nullptr;
                    in.row_start = 0ULL;
                    in.row_count = rg_rows;
                    in.elem_bytes = sc.type_width;
                    in.logical_type = sc.logical_type;
                    in.is_signed = IsTzdbFixedSigned(sc.logical_type) ? 1u : 0u;
                    in.is_floating = IsTzdbFixedFloating(sc.logical_type) ? 1u : 0u;
                    in.has_null = fc.has_null ? 1u : 0u;
                    BuildFixedRgSkipIndex(in, rg_encoded[c].desc, rg_encoded[c].skip_idx);
                }
            };
            std::vector<uint32_t> skip_cols;
            skip_cols.reserve(gpu_fixed_cols.size() + gpu_varchar_cols.size());
            skip_cols.insert(skip_cols.end(), gpu_fixed_cols.begin(), gpu_fixed_cols.end());
            skip_cols.insert(skip_cols.end(), gpu_varchar_cols.begin(), gpu_varchar_cols.end());
            if (skip_cols.size() >= 4u && max_encode_workers > 1u) {
                TzdbDecompPool().ParallelFor(
                    skip_cols.size(), [&](size_t idx) { build_skip_for_col(skip_cols[idx]); },
                    max_encode_workers);
            } else {
                for (size_t idx = 0u; idx < skip_cols.size(); ++idx) {
                    build_skip_for_col(skip_cols[idx]);
                }
            }
        }

        // Recycle the RG buffer back to the bounded free-list immediately so DuckDB scanner
        // threads reuse its vectors without page-faulting fresh heap allocations.
        rg_impl->ResetKeepingCapacity();
        {
            std::lock_guard<std::mutex> lk(enc_mu);
            if (!enc_stop && !enc_abort && free_rg_bufs.size() < max_queued_rgs + 8u) {
                free_rg_bufs.push_back(std::move(rg_impl));
            }
        }
        rg_impl.reset();

        if (rg_failed.load(std::memory_order_acquire)) {
            err = rg_err;
            return false;
        }

        // 3. Commit encoded RGs in strict input submission order (preserving COPY ORDER BY
        //    clustering & ZoneMap monotonicity) while keeping encoding 100% parallel.
        std::vector<ActiveStripeBuffer> stripes_to_flush;
        {
            std::lock_guard<std::mutex> lk(mu);
            CompletedRgCommit item;
            item.rg_rows = rg_rows;
            item.rg_encoded = std::move(rg_encoded);
            reorder_rgs[rg_seq] = std::move(item);

            while (!reorder_rgs.empty() && reorder_rgs.begin()->first == next_commit_rg_seq) {
                CompletedRgCommit ready = std::move(reorder_rgs.begin()->second);
                reorder_rgs.erase(reorder_rgs.begin());
                ++next_commit_rg_seq;

                const uint64_t rg_row_start = next_row_start;
                next_row_start += ready.rg_rows;
                const uint32_t rg_idx = next_rg_idx++;

                if (active_stripe.num_rgs == 0u) {
                    active_stripe.Reset(next_stripe_idx, rg_row_start, rg_idx, num_cols);
                }
                uint64_t rg_comp_bytes = 0ULL;
                for (uint32_t c = 0u; c < num_cols; ++c) {
                    ready.rg_encoded[c].desc.row_start = rg_row_start;
                    ready.rg_encoded[c].desc.rg_idx = rg_idx;
                    rg_comp_bytes += ready.rg_encoded[c].bytes.size();
                    active_stripe.col_chunks[c].push_back(std::move(ready.rg_encoded[c]));
                }
                active_stripe.row_count += ready.rg_rows;
                active_stripe.num_rgs += 1u;
                active_stripe.total_compressed_bytes += rg_comp_bytes;
                rows_written += ready.rg_rows;
                rgs_written += 1u;

                if (active_stripe.total_compressed_bytes >= flush_threshold) {
                    stripes_to_flush.push_back(std::move(active_stripe));
                    ++next_stripe_idx;
                    active_stripe.Reset(next_stripe_idx, next_row_start, next_rg_idx, num_cols);
                }
            }
        }
        for (size_t si = 0u; si < stripes_to_flush.size(); ++si) {
            if (!EnqueueStripeFlush(std::move(stripes_to_flush[si]), err)) {
                return false;
            }
        }
        return true;
    }

    void DrainAvailableRgs() {
        for (;;) {
            PendingRgEncode job;
            {
                std::lock_guard<std::mutex> lk(enc_mu);
                if (enc_abort || enc_failed || enc_queue.empty()) {
                    --active_pool_workers;
                    if (active_pool_workers == 0u) {
                        enc_done_cv.notify_all();
                    }
                    return;
                }
                job = std::move(enc_queue.front());
                enc_queue.pop_front();
                if (enc_queued_bytes >= job.approx_bytes) {
                    enc_queued_bytes -= job.approx_bytes;
                } else {
                    enc_queued_bytes = 0u;
                }
            }
            enc_not_full_cv.notify_one();

            std::string lerr;
            if (!EncodeAndCommitRg(std::move(job.rg_impl), job.rg_rows, job.rg_seq, lerr)) {
                {
                    std::lock_guard<std::mutex> lk(enc_mu);
                    if (!enc_failed) {
                        enc_failed = true;
                        enc_err = lerr;
                    }
                    --active_pool_workers;
                    if (active_pool_workers == 0u) {
                        enc_done_cv.notify_all();
                    }
                }
                enc_not_full_cv.notify_all();
                return;
            }
        }
    }

    bool StopAndDrainEncoders(std::string &err, bool abort) {
        {
            std::unique_lock<std::mutex> lk(enc_mu);
            enc_stop = true;
            if (abort) {
                enc_abort = true;
            }
            enc_not_full_cv.notify_all();
            enc_done_cv.wait(lk, [this]() { return active_pool_workers == 0u; });
            enc_queue.clear();
            enc_queued_bytes = 0u;
            free_rg_bufs.clear();
            if (enc_failed) {
                err = enc_err;
                return false;
            }
        }
        return true;
    }

    void StartFlusher() {
        next_flush_stripe_idx = next_stripe_idx;
        flusher_thread = std::thread([this]() {
            for (;;) {
                ActiveStripeBuffer work;
                {
                    std::unique_lock<std::mutex> lk(flush_mu);
                    flush_cv.wait(lk, [this]() { return has_pending_stripe || flush_stop; });
                    if (!has_pending_stripe && flush_stop) {
                        return;
                    }
                    work = std::move(pending_stripe);
                    has_pending_stripe = false;
                    flush_cv.notify_all();
                }
                if (work.num_rgs > 0u) {
                    std::string lerr;
                    const bool ok = FlushStripeToFile(fd, work, file_cursor, all_stripes,
                                                      all_chunks, all_agg_stats, emit_agg_stats,
                                                      lerr, &all_skip_idx, emit_skip_index,
                                                      &all_subpages, emit_subpage_index);
                    if (!ok) {
                        std::lock_guard<std::mutex> lk(flush_mu);
                        if (!flush_failed) {
                            flush_failed = true;
                            flush_err = lerr;
                        }
                        flush_cv.notify_all();
                    }
                }
            }
        });
    }

    bool EnqueueStripeFlush(ActiveStripeBuffer &&stripe_to_flush, std::string &err) {
        std::unique_lock<std::mutex> lk(flush_mu);
        const uint32_t want_idx = stripe_to_flush.stripe_idx;
        flush_cv.wait(lk, [this, want_idx]() {
            return flush_failed || (!has_pending_stripe && want_idx == next_flush_stripe_idx);
        });
        if (flush_failed) {
            err = flush_err;
            return false;
        }
        pending_stripe = std::move(stripe_to_flush);
        has_pending_stripe = true;
        ++next_flush_stripe_idx;
        flush_cv.notify_all();
        return true;
    }

    bool StopAndDrainFlusher(std::string &err) {
        if (flusher_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(flush_mu);
                flush_stop = true;
            }
            flush_cv.notify_all();
            flusher_thread.join();
        }
        if (flush_failed) {
            err = flush_err;
            return false;
        }
        return true;
    }

    ~Impl() {
        std::string ignore_err;
        (void)StopAndDrainEncoders(ignore_err, /*abort=*/true);
        (void)StopAndDrainFlusher(ignore_err);
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (!committed && !tmp_path.empty()) {
            (void)::unlink(tmp_path.c_str());
        }
#endif
    }
};

TzdbParallelWriter::TzdbParallelWriter() : impl_(new Impl()) {}

TzdbParallelWriter::~TzdbParallelWriter() {}

const std::vector<TzdbColSchema> &TzdbParallelWriter::col_schemas() const {
    return impl_->col_schemas;
}

uint32_t TzdbParallelWriter::rg_target_rows() const {
    return impl_->rg_target_rows;
}

bool TzdbParallelWriter::Open(const TzdbParallelWriteOptions &opts, std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (opts.file_path.empty()) {
        err = "tzdb output file path must not be empty";
        return false;
    }
    if (opts.col_names.size() != opts.col_types.size() || opts.col_names.empty()) {
        err = "tzdb output schema must have at least one column";
        return false;
    }
    if (opts.rg_target_rows == 0u) {
        err = "tzdb rg_target_rows must be positive";
        return false;
    }

    impl_->file_path = opts.file_path;
    impl_->append = opts.append;
    impl_->outer_codec_pref = opts.outer_codec_pref;
    impl_->rg_target_rows = opts.rg_target_rows;
    impl_->flush_threshold = GetStripeFlushThresholdBytes();
    impl_->api = NativeEngineBackend::TzdbCodecAPI();
    impl_->gpu_encode_available.store(impl_->api != nullptr && impl_->api->HasGpuEncode(),
                                      std::memory_order_relaxed);

    const size_t num_cols = opts.col_names.size();
    std::vector<TzdbColSchema> input_schemas(num_cols);
    for (size_t c = 0; c < num_cols; ++c) {
        if (!LogicalTypeToTzdbSchema(opts.col_names[c], opts.col_types[c], input_schemas[c], err)) {
            return false;
        }
    }

    if (opts.append) {
        std::shared_ptr<TzdbTableHandle> existing = OpenDeltaBase(opts.file_path, err);
        if (!existing) {
            return false;
        }
        if (existing->num_cols() != num_cols) {
            std::ostringstream oss;
            oss << "tzdb append column count mismatch: input has " << num_cols
                << " columns, existing file has " << existing->num_cols();
            err = oss.str();
            return false;
        }
        for (size_t c = 0; c < num_cols; ++c) {
            const TzdbColSchema &es = existing->col_schema(static_cast<uint32_t>(c));
            const TzdbColSchema &is = input_schemas[c];
            if (es.logical_type != is.logical_type || es.type_width != is.type_width ||
                es.type_precision != is.type_precision || es.type_scale != is.type_scale) {
                std::ostringstream oss;
                oss << "tzdb append schema mismatch at column " << c << " ('" << es.name
                    << "'): expected " << TzdbSchemaLogicalTypeString(es) << ", got "
                    << TzdbSchemaLogicalTypeString(is);
                err = oss.str();
                return false;
            }
        }

        impl_->col_schemas = existing->col_schemas();
        impl_->emit_agg_stats = existing->has_agg_stats();
        impl_->emit_skip_index = existing->has_skip_index();
        impl_->emit_subpage_index = existing->has_subpage_index();
    } else {
        impl_->col_schemas = input_schemas;
        impl_->emit_agg_stats = opts.emit_agg_stats;
        impl_->emit_skip_index = opts.emit_skip_index;
        impl_->emit_subpage_index = opts.emit_subpage_index;
    }

    static std::atomic<uint64_t> s_tmp_seq(0ULL);
    int oflags = O_CREAT | O_EXCL | O_RDWR;
#ifdef O_CLOEXEC
    oflags |= O_CLOEXEC;
#endif
    for (;;) {
        const uint64_t seq = s_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
        std::string staged_path = opts.file_path + ".tmp." +
                                  std::to_string(static_cast<long long>(::getpid())) + "." +
                                  std::to_string(seq) + ".tzdb";
        const mode_t mode = opts.append || DeltaMaterializing() ? 0600 : 0644;
        impl_->fd = ::open(staged_path.c_str(), oflags, mode);
        if (impl_->fd >= 0) {
            impl_->tmp_path.swap(staged_path);
            break;
        }
        if (errno != EEXIST) {
            err = "failed to create temporary tzdb file '" + staged_path + "': " +
                  std::strerror(errno);
            return false;
        }
    }
    std::vector<uint8_t> zero_sb(TZDB_SUPERBLOCK_BYTES, 0u);
    if (!PwriteAll(impl_->fd, zero_sb.data(), zero_sb.size(), 0ULL, err)) {
        return false;
    }
    impl_->file_cursor = TZDB_SUPERBLOCK_BYTES;

    impl_->fixed_col_indices.clear();
    impl_->varchar_col_indices.clear();
    for (uint32_t c = 0u; c < static_cast<uint32_t>(num_cols); ++c) {
        if (impl_->col_schemas[c].logical_type == TZDB_TYPE_VARCHAR) {
            impl_->varchar_col_indices.push_back(c);
        } else {
            impl_->fixed_col_indices.push_back(c);
        }
    }
    impl_->active_stripe.Reset(impl_->next_stripe_idx, impl_->next_row_start, impl_->next_rg_idx,
                               static_cast<uint32_t>(num_cols));
    impl_->rows_written = 0ULL;
    impl_->rgs_written = 0u;
    impl_->t0 = std::chrono::steady_clock::now();
    impl_->ConfigureAsyncEncoders();
    impl_->StartFlusher();
    impl_->opened = true;
    impl_->committed = false;
    return true;
#else
    (void)opts;
    err = "TzdbParallelWriter unsupported on non-POSIX platform";
    return false;
#endif
}

bool TzdbParallelWriter::FlushLocalRg(TzdbLocalRgBuffer &local, std::string &err) {
    const uint32_t rg_rows = local.buffered_rows_;
    if (rg_rows == 0u) {
        return true;
    }
    if (!impl_->opened) {
        err = "TzdbParallelWriter::FlushLocalRg called before Open";
        return false;
    }

    const size_t approx_bytes = local.impl_->EstimateBytes();
    std::unique_ptr<TzdbLocalRgBuffer::Impl> filled;
    std::unique_ptr<TzdbLocalRgBuffer::Impl> recycled;
    bool submit_worker = false;
    bool run_inline = false;
    uint32_t inline_rg_rows = rg_rows;
    uint64_t inline_rg_seq = 0ULL;
    {
        std::unique_lock<std::mutex> lk(impl_->enc_mu);
        impl_->enc_not_full_cv.wait(lk, [this]() {
            return impl_->enc_failed || impl_->enc_abort || impl_->CanEnqueueRgLocked();
        });
        if (impl_->enc_failed) {
            err = impl_->enc_err;
            lk.unlock();
            local.ResetKeepingCapacity();
            return false;
        }
        if (impl_->enc_abort) {
            err = "TzdbParallelWriter aborted";
            lk.unlock();
            local.ResetKeepingCapacity();
            return false;
        }

        filled = std::move(local.impl_);
        local.buffered_rows_ = 0u;
        if (!impl_->free_rg_bufs.empty()) {
            recycled = std::move(impl_->free_rg_bufs.back());
            impl_->free_rg_bufs.pop_back();
        }

        Impl::PendingRgEncode job;
        job.rg_impl = std::move(filled);
        job.rg_rows = rg_rows;
        job.approx_bytes = approx_bytes;
        job.rg_seq = impl_->next_submit_rg_seq++;
        impl_->enc_queue.push_back(std::move(job));
        impl_->enc_queued_bytes += approx_bytes;

        if (impl_->active_pool_workers < impl_->max_encode_workers) {
            ++impl_->active_pool_workers;
            submit_worker = true;
        }
    }

    if (submit_worker) {
        Impl *impl_raw = impl_.get();
        if (!TzdbEncodePool().Submit([impl_raw]() { impl_raw->DrainAvailableRgs(); })) {
            std::lock_guard<std::mutex> lk(impl_->enc_mu);
            --impl_->active_pool_workers;
            if (impl_->active_pool_workers == 0u) {
                if (!impl_->enc_queue.empty()) {
                    Impl::PendingRgEncode inline_job = std::move(impl_->enc_queue.back());
                    impl_->enc_queue.pop_back();
                    if (impl_->enc_queued_bytes >= inline_job.approx_bytes) {
                        impl_->enc_queued_bytes -= inline_job.approx_bytes;
                    } else {
                        impl_->enc_queued_bytes = 0u;
                    }
                    filled = std::move(inline_job.rg_impl);
                    inline_rg_rows = inline_job.rg_rows;
                    inline_rg_seq = inline_job.rg_seq;
                    run_inline = true;
                }
                impl_->enc_done_cv.notify_all();
            }
        }
    }

    if (run_inline) {
        if (!recycled) {
            recycled.reset(new TzdbLocalRgBuffer::Impl());
            recycled->Init(impl_->col_schemas, local.rg_target_rows_);
        }
        local.impl_ = std::move(recycled);
        return impl_->EncodeAndCommitRg(std::move(filled), inline_rg_rows, inline_rg_seq, err);
    }

    if (!recycled) {
        recycled.reset(new TzdbLocalRgBuffer::Impl());
        recycled->Init(impl_->col_schemas, local.rg_target_rows_);
    }
    local.impl_ = std::move(recycled);
    return true;
}

bool TzdbParallelWriter::Finalize(TzdbWriteStats &out_stats, uint64_t *out_footer_bytes,
                                  std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->opened) {
            err = "TzdbParallelWriter::Finalize called before Open";
            return false;
        }
        if (impl_->committed) {
            return true;
        }
    }

    // Drain all async RG encode workers OUTSIDE impl_->mu before stopping the stripe flusher.
    if (!impl_->StopAndDrainEncoders(err, /*abort=*/false)) {
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->committed) {
        return true;
    }

    if (!impl_->StopAndDrainFlusher(err)) {
        return false;
    }

    if (impl_->active_stripe.num_rgs > 0u) {
        if (!FlushStripeToFile(impl_->fd, impl_->active_stripe, impl_->file_cursor,
                               impl_->all_stripes, impl_->all_chunks, impl_->all_agg_stats,
                               impl_->emit_agg_stats, err, &impl_->all_skip_idx,
                               impl_->emit_skip_index, &impl_->all_subpages,
                               impl_->emit_subpage_index)) {
            return false;
        }
        ++impl_->next_stripe_idx;
    }

    const uint64_t final_total_rows = impl_->rows_written;
    const uint64_t meta_start_offset = tzdb_align_up_u64(impl_->file_cursor, TZDB_BLOCK_ALIGN);
    if (meta_start_offset > impl_->file_cursor) {
        std::vector<uint8_t> pad(static_cast<size_t>(meta_start_offset - impl_->file_cursor), 0u);
        if (!PwriteAll(impl_->fd, pad.data(), pad.size(), impl_->file_cursor, err)) {
            return false;
        }
    }

    uint64_t footer_offset = meta_start_offset;
    uint8_t footer_codec = static_cast<uint8_t>(TENZZA_CODEC_NONE);
    uint64_t footer_comp_bytes = 0ULL;
    uint64_t footer_uncomp_bytes = 0ULL;
    if (!SerializeAndWriteFooter(impl_->fd, meta_start_offset, impl_->col_schemas,
                                 impl_->all_stripes, impl_->all_chunks, impl_->all_agg_stats,
                                 final_total_rows, impl_->outer_codec_pref, footer_offset,
                                 footer_codec, footer_comp_bytes, footer_uncomp_bytes, err,
                                 impl_->emit_skip_index ? &impl_->all_skip_idx : nullptr,
                                 impl_->emit_subpage_index ? &impl_->all_subpages : nullptr)) {
        return false;
    }

    const uint64_t final_bytes = footer_offset + footer_comp_bytes;
    TzdbSuperblock sb;
    PopulateSuperblock(sb, static_cast<uint32_t>(impl_->col_schemas.size()),
                       static_cast<uint32_t>(impl_->all_stripes.size()), final_total_rows,
                       footer_offset, footer_comp_bytes, footer_uncomp_bytes, footer_codec,
                       static_cast<uint32_t>(impl_->all_chunks.size()));

    if (!PwriteAll(impl_->fd, &sb, sizeof(sb), 0ULL, err)) {
        return false;
    }
    if (::fsync(impl_->fd) != 0) {
        err = FormatErrno("fsync", errno);
        return false;
    }
    const int close_result = ::close(impl_->fd);
    impl_->fd = -1;
    if (close_result != 0) {
        err = FormatErrno("close", errno);
        return false;
    }

    uint64_t total_bytes = final_bytes;
    try {
        if (impl_->append) {
            CommitDeltaAppend(impl_->file_path, impl_->tmp_path, total_bytes);
            (void)::unlink(impl_->tmp_path.c_str());
        } else {
            PublishStaticTzdb(impl_->file_path, impl_->tmp_path);
        }
    } catch (const std::exception &ex) {
        err = ex.what();
        return false;
    }

    impl_->committed = true;
    TzdbRegistry::Instance().Invalidate(impl_->file_path);

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - impl_->t0).count();
    out_stats.rows_written = impl_->rows_written;
    out_stats.total_rows = final_total_rows;
    out_stats.file_bytes = total_bytes;
    out_stats.num_stripes = static_cast<uint32_t>(impl_->all_stripes.size());
    out_stats.num_rgs = impl_->rgs_written;
    out_stats.elapsed_sec = elapsed;
    if (out_footer_bytes) {
        *out_footer_bytes = footer_comp_bytes;
    }
    return true;
#else
    (void)out_stats;
    (void)out_footer_bytes;
    err = "TzdbParallelWriter::Finalize unsupported on non-POSIX platform";
    return false;
#endif
}

// ============================================================================
// WriteQueryToTzdb & AppendQueryToTzdb (Routed Through Parallel COPY TENZZA)
// ============================================================================

bool WriteQueryToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                      const std::string &table_name, const std::string &source_sql,
                      uint32_t outer_codec_pref, uint64_t &out_rows, uint64_t &out_bytes,
                      std::string &err, TzdbWriteStats *out_stats) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    out_rows = 0ULL;
    out_bytes = 0ULL;
    if (tzdb_path.empty()) {
        err = "tzdb_path must not be empty";
        return false;
    }
    const std::string clean_sql = StripTrailingSemicolons(source_sql);
    if (clean_sql.empty()) {
        err = "source_sql must not be empty";
        return false;
    }
    if (!ctx.db) {
        err = "missing DatabaseInstance in ClientContext";
        return false;
    }

    const std::string expanded_path = FileSystem::GetFileSystem(ctx).ExpandPath(tzdb_path);
    ScopedPreserveInsertionOrderGuard preserve_guard(*ctx.db);

    Connection conn(*ctx.db);
    (void)conn.Query("SET tenzza_execution_mode='duckdb'");
    const bool explicit_load_env = HasExplicitTzdbLoadThreadsEnv();
    const size_t desired_threads = GetTzdbLoadThreads();
    const idx_t current_threads = DBConfig::GetConfig(*ctx.db).options.maximum_threads;
    size_t effective_threads = desired_threads;
    // Only scale threads upward when explicitly requested or unset; shrinking TaskScheduler
    // threads while running inside a DuckDB table function worker can self-join, and respecting
    // caller-configured threads avoids oversubscribing bounded CPU quotas.
    if (current_threads == DConstants::INVALID_INDEX || current_threads == 0) {
        (void)conn.Query("SET threads=" + std::to_string(desired_threads));
    } else if (explicit_load_env && desired_threads > static_cast<size_t>(current_threads)) {
        (void)conn.Query("SET threads=" + std::to_string(desired_threads));
    } else {
        effective_threads = std::min<size_t>(desired_threads, static_cast<size_t>(current_threads));
    }
    (void)conn.Query("SET preserve_insertion_order=false");

    std::ostringstream oss;
    oss << "COPY (\n" << clean_sql << "\n) TO '" << EscapeSqlSingleQuoted(expanded_path)
        << "' (FORMAT TENZZA, CODEC '" << TzdbOuterCodecPrefName(outer_codec_pref)
        << "', APPEND false";
    if (!table_name.empty()) {
        oss << ", TABLE_NAME '" << EscapeSqlSingleQuoted(table_name) << "'";
    }
    oss << ")";

    ScopedWriteThreadsCap write_threads_cap(effective_threads);
    unique_ptr<MaterializedQueryResult> res = conn.Query(oss.str());
    if (!res || res->HasError()) {
        err = std::string("tzdb parallel copy write failed: ") +
              (res ? res->GetError() : std::string("null result"));
        return false;
    }

    std::shared_ptr<TzdbTableHandle> handle =
        TzdbRegistry::Instance().OpenOrGet(expanded_path, err);
    if (!handle) {
        err = "tzdb write succeeded but failed to open output '" + expanded_path + "': " + err;
        return false;
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out_rows = handle->total_rows();
    out_bytes = handle->file_size();
    if (out_stats) {
        out_stats->rows_written = handle->total_rows();
        out_stats->total_rows = handle->total_rows();
        out_stats->file_bytes = handle->file_size();
        out_stats->num_stripes = handle->num_stripes();
        out_stats->num_rgs = handle->rg_count();
        out_stats->elapsed_sec = elapsed;
    }
    return true;
#else
    (void)ctx;
    (void)tzdb_path;
    (void)table_name;
    (void)source_sql;
    (void)outer_codec_pref;
    (void)out_rows;
    (void)out_bytes;
    (void)out_stats;
    err = "WriteQueryToTzdb unsupported on non-POSIX platform";
    return false;
#endif
}

bool AppendQueryToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                       const std::string &source_sql, uint32_t outer_codec_pref,
                       uint64_t &out_rows_appended, uint64_t &out_total_bytes, std::string &err,
                       TzdbWriteStats *out_stats) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    out_rows_appended = 0ULL;
    out_total_bytes = 0ULL;
    if (tzdb_path.empty()) {
        err = "tzdb_path must not be empty";
        return false;
    }
    const std::string clean_sql = StripTrailingSemicolons(source_sql);
    if (clean_sql.empty()) {
        err = "source_sql must not be empty";
        return false;
    }
    if (!ctx.db) {
        err = "missing DatabaseInstance in ClientContext";
        return false;
    }

    const std::string expanded_path = FileSystem::GetFileSystem(ctx).ExpandPath(tzdb_path);

    ScopedPreserveInsertionOrderGuard preserve_guard(*ctx.db);

    Connection conn(*ctx.db);
    (void)conn.Query("SET tenzza_execution_mode='duckdb'");
    const bool explicit_load_env = HasExplicitTzdbLoadThreadsEnv();
    const size_t desired_threads = GetTzdbLoadThreads();
    const idx_t current_threads = DBConfig::GetConfig(*ctx.db).options.maximum_threads;
    size_t effective_threads = desired_threads;
    if (current_threads == DConstants::INVALID_INDEX || current_threads == 0) {
        (void)conn.Query("SET threads=" + std::to_string(desired_threads));
    } else if (explicit_load_env && desired_threads > static_cast<size_t>(current_threads)) {
        (void)conn.Query("SET threads=" + std::to_string(desired_threads));
    } else {
        effective_threads = std::min<size_t>(desired_threads, static_cast<size_t>(current_threads));
    }
    (void)conn.Query("SET preserve_insertion_order=false");

    std::ostringstream oss;
    oss << "COPY (\n" << clean_sql << "\n) TO '" << EscapeSqlSingleQuoted(expanded_path)
        << "' (FORMAT TENZZA, CODEC '" << TzdbOuterCodecPrefName(outer_codec_pref)
        << "', APPEND true)";

    ScopedWriteThreadsCap write_threads_cap(effective_threads);
    unique_ptr<MaterializedQueryResult> res = conn.Query(oss.str());
    if (!res || res->HasError()) {
        err = std::string("tzdb parallel copy append failed: ") +
              (res ? res->GetError() : std::string("null result"));
        return false;
    }

    TzdbWriteStats stats;
    try {
        stats = ReadDeltaWriteStats(expanded_path);
    } catch (const std::exception &ex) {
        err = "tzdb append succeeded but failed to read output metadata: " + std::string(ex.what());
        return false;
    }

    const uint64_t rows_appended = res->GetValue(0, 0).GetValue<uint64_t>();
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out_rows_appended = rows_appended;
    out_total_bytes = stats.file_bytes;
    if (out_stats) {
        *out_stats = stats;
        out_stats->rows_written = rows_appended;
        out_stats->elapsed_sec = elapsed;
    }
    return true;
#else
    (void)ctx;
    (void)tzdb_path;
    (void)source_sql;
    (void)outer_codec_pref;
    (void)out_rows_appended;
    (void)out_total_bytes;
    (void)out_stats;
    err = "AppendQueryToTzdb unsupported on non-POSIX platform";
    return false;
#endif
}

} // namespace tenzza
} // namespace duckdb
