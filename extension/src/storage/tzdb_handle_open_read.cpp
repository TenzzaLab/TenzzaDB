// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Companion ownership changes: MITNAR-1.0, TenzzaLab 2026.
// TzdbTableHandle open, lazy column metadata loading, aligned span I/O, and TzdbRegistry.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"
#include "storage/tzdb_delta_compactor.hpp"
#include "compat/duckdb_host_cast.hpp"
#include "duckdb/catalog/duck_catalog.hpp"

namespace duckdb {
namespace tenzza {

using namespace tzdb_detail;

// ============================================================================
// TzdbTableHandle Implementation
// ============================================================================

TzdbTableHandle::TzdbTableHandle()
    : fd_buffered_(-1),
      fd_direct_(-1),
      direct_disabled_(false),
      file_size_(0ULL),
      stat_dev_(0ULL),
      stat_ino_(0ULL),
      stat_mtime_sec_(0LL),
      stat_mtime_nsec_(0LL),
      table_hash_(0ULL),
      total_rgs_(0u),
      has_agg_stats_(false),
      has_skip_index_(false),
      has_subpage_index_(false),
      has_subpage_stats_(false),
      is_col_indexed_(false),
      transport_inited_(false) {
    std::memset(&sb_, 0, sizeof(sb_));
}

TzdbTableHandle::~TzdbTableHandle() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (fd_direct_ >= 0) {
        ::close(fd_direct_);
        fd_direct_ = -1;
    }
    if (fd_buffered_ >= 0) {
        ::close(fd_buffered_);
        fd_buffered_ = -1;
    }
#endif
}

std::shared_ptr<TzdbTableHandle> TzdbTableHandle::Open(const std::string &path, std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (path.empty()) {
        err = "tzdb path is empty";
        return std::shared_ptr<TzdbTableHandle>();
    }
    int bflags = O_RDONLY;
#ifdef O_CLOEXEC
    bflags |= O_CLOEXEC;
#endif
    const int fd_buf = ::open(path.c_str(), bflags);
    if (fd_buf < 0) {
        err = "failed to open tzdb '" + path + "': " + std::strerror(errno);
        return std::shared_ptr<TzdbTableHandle>();
    }

    struct stat st;
    if (::fstat(fd_buf, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = "tzdb path is not a regular file: " + path;
        ::close(fd_buf);
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (st.st_size < static_cast<off_t>(TZDB_SUPERBLOCK_BYTES)) {
        err = "tzdb file smaller than 4096-byte superblock: " + path;
        ::close(fd_buf);
        return std::shared_ptr<TzdbTableHandle>();
    }

    std::shared_ptr<TzdbTableHandle> h(new TzdbTableHandle());
    h->path_ = CanonicalizePath(path);
    h->fd_buffered_ = fd_buf;
    h->file_size_ = static_cast<uint64_t>(st.st_size);
    h->stat_dev_ = static_cast<uint64_t>(st.st_dev);
    h->stat_ino_ = static_cast<uint64_t>(st.st_ino);
#if defined(__APPLE__)
    h->stat_mtime_sec_ = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    h->stat_mtime_nsec_ = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    h->stat_mtime_sec_ = static_cast<int64_t>(st.st_mtim.tv_sec);
    h->stat_mtime_nsec_ = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif

#ifdef O_DIRECT
    int dflags = O_RDONLY | O_DIRECT;
#ifdef O_CLOEXEC
    dflags |= O_CLOEXEC;
#endif
    const int fd_dir = ::open(path.c_str(), dflags);
    h->fd_direct_ = (fd_dir >= 0) ? fd_dir : -1;
    struct stat direct_stat;
    if (fd_dir >= 0 && (::fstat(fd_dir, &direct_stat) || direct_stat.st_dev != st.st_dev ||
                        direct_stat.st_ino != st.st_ino)) {
        ::close(fd_dir);
        h->fd_direct_ = -1;
    }
#else
    h->fd_direct_ = -1;
#endif

    // pread #1: 4096-byte superblock at offset 0.
    if (!PreadAll(h->fd_buffered_, &h->sb_, TZDB_SUPERBLOCK_BYTES, 0ULL, err)) {
        err = "failed to read tzdb superblock: " + err;
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (std::memcmp(h->sb_.magic, TZDB_MAGIC_STR, TZDB_MAGIC_BYTES) != 0) {
        err = "invalid tzdb superblock magic in '" + path + "'";
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (h->sb_.version != TZDB_FORMAT_VERSION_V1 && h->sb_.version != TZDB_FORMAT_VERSION) {
        err = "unsupported tzdb version " + std::to_string(h->sb_.version);
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (h->sb_.flags != 0u) {
        err = "unsupported tzdb superblock flags " + std::to_string(h->sb_.flags);
        return std::shared_ptr<TzdbTableHandle>();
    }
    const uint64_t expected_crc = tzdb_crc64(&h->sb_, 64u);
    if (expected_crc != h->sb_.superblock_crc64) {
        err = "tzdb superblock CRC64 mismatch in '" + path + "'";
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (h->sb_.footer_offset < TZDB_SUPERBLOCK_BYTES ||
        (h->sb_.footer_offset & (TZDB_BLOCK_ALIGN - 1u)) != 0ULL ||
        h->sb_.footer_offset > h->file_size_ ||
        h->sb_.footer_compressed_bytes > h->file_size_ - h->sb_.footer_offset) {
        err = "tzdb footer byte range invalid in '" + path + "'";
        return std::shared_ptr<TzdbTableHandle>();
    }
    if (h->sb_.footer_uncompressed_bytes < sizeof(TzdbFooterHeader) ||
        h->sb_.footer_uncompressed_bytes > 0xFFFFFFFFULL ||
        h->sb_.footer_compressed_bytes > 0xFFFFFFFFULL) {
        err = "tzdb footer size out of supported range";
        return std::shared_ptr<TzdbTableHandle>();
    }

    // pread #2: compact compressed footer at footer_offset (coalescing up to 64 KiB of
    // optional post-footer TZDB_SEC_SUBPAGE_STATS directory into the same pread call).
    const uint64_t avail_after_footer = h->file_size_ - h->sb_.footer_offset;
    const uint64_t read_tail_len = std::min<uint64_t>(
        avail_after_footer, h->sb_.footer_compressed_bytes + 65536ULL);
    std::vector<uint8_t> footer_and_ext(static_cast<size_t>(read_tail_len));
    if (!PreadAll(h->fd_buffered_, footer_and_ext.data(), footer_and_ext.size(),
                  h->sb_.footer_offset, err)) {
        err = "failed to read tzdb footer: " + err;
        return std::shared_ptr<TzdbTableHandle>();
    }

    std::vector<uint8_t> raw_footer;
    const uint8_t *fp = nullptr;
    if (h->sb_.footer_outer_codec == TENZZA_CODEC_NONE) {
        if (h->sb_.footer_compressed_bytes != h->sb_.footer_uncompressed_bytes) {
            err = "tzdb uncompressed footer size mismatch";
            return std::shared_ptr<TzdbTableHandle>();
        }
        fp = footer_and_ext.data();
    } else {
        raw_footer.resize(static_cast<size_t>(h->sb_.footer_uncompressed_bytes));
        if (!DecompressTzdbOuterCpu(static_cast<uint8_t>(h->sb_.footer_outer_codec),
                                    footer_and_ext.data(),
                                    static_cast<uint32_t>(h->sb_.footer_compressed_bytes),
                                    raw_footer.data(),
                                    static_cast<uint32_t>(raw_footer.size()), err)) {
            err = "failed to decompress tzdb footer: " + err;
            return std::shared_ptr<TzdbTableHandle>();
        }
        fp = raw_footer.data();
    }

    TzdbFooterHeader fh;
    std::memcpy(&fh, fp, sizeof(fh));
    if (fh.magic != TZDB_FOOTER_MAGIC || fh.version != h->sb_.version ||
        fh.num_cols != h->sb_.num_cols || fh.num_stripes != h->sb_.num_stripes ||
        fh.num_chunks != h->sb_.num_chunks || fh.total_rows != h->sb_.total_rows) {
        err = "tzdb footer header inconsistent with superblock";
        return std::shared_ptr<TzdbTableHandle>();
    }

    const uint32_t known_footer_flags =
        TZDB_FOOTER_FLAG_RG_AGG_STATS | TZDB_FOOTER_FLAG_COL_INDEXED |
        TZDB_FOOTER_FLAG_DELTA_MODE | TZDB_FOOTER_FLAG_SKIP_INDEX |
        TZDB_FOOTER_FLAG_SUBPAGE_INDEX | TZDB_FOOTER_FLAG_SUBPAGE_STATS;
    if ((fh.flags & ~known_footer_flags) != 0u) {
        err = "unsupported tzdb footer flags " + std::to_string(fh.flags);
        return std::shared_ptr<TzdbTableHandle>();
    }

    const bool has_agg_stats = ((fh.flags & TZDB_FOOTER_FLAG_RG_AGG_STATS) != 0u);
    const bool has_skip_index = ((fh.flags & TZDB_FOOTER_FLAG_SKIP_INDEX) != 0u);
    const bool has_subpage_index = ((fh.flags & TZDB_FOOTER_FLAG_SUBPAGE_INDEX) != 0u);
    const bool has_subpage_stats = ((fh.flags & TZDB_FOOTER_FLAG_SUBPAGE_STATS) != 0u);
    const bool is_col_indexed = ((fh.flags & TZDB_FOOTER_FLAG_COL_INDEXED) != 0u);

    if (is_col_indexed) {
        // Fast column-indexed lazy footer: parse only the compact Base Footer (~20 KiB) with
        // zero per-column chunk descriptor allocation or decompression during Open().
        const uint64_t min_base_bytes =
            sizeof(TzdbFooterHeader) +
            static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbColSchema) +
            static_cast<uint64_t>(fh.num_stripes) * sizeof(TzdbStripeDesc) +
            static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbColFooterEntry);
        if (h->sb_.footer_uncompressed_bytes < min_base_bytes) {
            err = "tzdb column-indexed footer truncated";
            return std::shared_ptr<TzdbTableHandle>();
        }

        size_t pos = sizeof(TzdbFooterHeader);
        h->col_schemas_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            std::memcpy(h->col_schemas_.data(), fp + pos,
                        static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema));
            pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema);
        }

        h->duckdb_types_.reserve(fh.num_cols);
        h->col_names_.reserve(fh.num_cols);
        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            h->col_schemas_[c].name[TZDB_COL_NAME_MAX - 1u] = '\0';
            const LogicalType lt = TzdbSchemaToLogicalType(h->col_schemas_[c]);
            if (lt.id() == LogicalTypeId::INVALID) {
                err = "tzdb unsupported column logical_type in footer";
                return std::shared_ptr<TzdbTableHandle>();
            }
            h->duckdb_types_.push_back(lt);
            h->col_names_.push_back(std::string(h->col_schemas_[c].name));
        }

        h->stripes_.resize(fh.num_stripes);
        if (fh.num_stripes > 0u) {
            std::memcpy(h->stripes_.data(), fp + pos,
                        static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc));
            pos += static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc);
        }

        uint64_t total_rgs_64 = 0ULL;
        uint64_t stripe_rows_sum = 0ULL;
        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
            total_rgs_64 += h->stripes_[s].num_rgs_in_stripe;
            stripe_rows_sum += h->stripes_[s].row_count;
        }
        if (total_rgs_64 > 0xFFFFFFFFULL || stripe_rows_sum != fh.total_rows) {
            err = "tzdb stripe row/RG totals inconsistent with superblock";
            return std::shared_ptr<TzdbTableHandle>();
        }
        if (static_cast<uint64_t>(fh.num_cols) * total_rgs_64 !=
            static_cast<uint64_t>(fh.num_chunks)) {
            err = "tzdb chunk count does not equal num_cols * total_rgs";
            return std::shared_ptr<TzdbTableHandle>();
        }

        h->total_rgs_ = static_cast<uint32_t>(total_rgs_64);
        const uint64_t skip_entries_bytes =
            has_skip_index ? (static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbColSkipIndexEntry))
                           : 0ULL;
        const uint64_t subpage_entries_bytes =
            has_subpage_index
                ? (static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbSubPageColDirEntry))
                : 0ULL;
        const uint64_t need_bytes =
            min_base_bytes + static_cast<uint64_t>(h->total_rgs_) * sizeof(uint32_t) +
            skip_entries_bytes + subpage_entries_bytes;
        if (need_bytes != h->sb_.footer_uncompressed_bytes) {
            err = "tzdb column-indexed footer byte length mismatch";
            return std::shared_ptr<TzdbTableHandle>();
        }

        h->col_footer_entries_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            std::memcpy(h->col_footer_entries_.data(), fp + pos,
                        static_cast<size_t>(fh.num_cols) * sizeof(TzdbColFooterEntry));
            pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbColFooterEntry);
        }

        h->rg_row_counts_.resize(h->total_rgs_, 0u);
        if (h->total_rgs_ > 0u) {
            std::memcpy(h->rg_row_counts_.data(), fp + pos,
                        static_cast<size_t>(h->total_rgs_) * sizeof(uint32_t));
            pos += static_cast<size_t>(h->total_rgs_) * sizeof(uint32_t);
        }

        if (has_skip_index) {
            h->col_skip_entries_.resize(fh.num_cols);
            if (fh.num_cols > 0u) {
                std::memcpy(h->col_skip_entries_.data(), fp + pos,
                            static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSkipIndexEntry));
                pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSkipIndexEntry);
            }
        }

        if (has_subpage_index) {
            h->col_subpage_dirs_.resize(fh.num_cols);
            if (fh.num_cols > 0u) {
                std::memcpy(h->col_subpage_dirs_.data(), fp + pos,
                            static_cast<size_t>(fh.num_cols) * sizeof(TzdbSubPageColDirEntry));
                pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbSubPageColDirEntry);
            }
        }

        h->rg_row_starts_.resize(h->total_rgs_, 0ULL);
        h->rg_stripe_idx_.resize(h->total_rgs_, 0u);
        uint64_t cur_row = 0ULL;
        uint32_t rg_base = 0u;
        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
            const TzdbStripeDesc &sd = h->stripes_[s];
            const uint64_t expected_chunk_end =
                static_cast<uint64_t>(sd.first_chunk_idx) +
                static_cast<uint64_t>(fh.num_cols) * static_cast<uint64_t>(sd.num_rgs_in_stripe);
            if (expected_chunk_end > fh.num_chunks || sd.row_start != cur_row) {
                err = "tzdb stripe metadata inconsistent in column-indexed footer";
                return std::shared_ptr<TzdbTableHandle>();
            }
            uint64_t stripe_sum = 0ULL;
            for (uint32_t r = 0u; r < sd.num_rgs_in_stripe; ++r) {
                const uint32_t global_rg = rg_base + r;
                h->rg_row_starts_[global_rg] = cur_row;
                h->rg_stripe_idx_[global_rg] = s;
                const uint64_t rc = static_cast<uint64_t>(h->rg_row_counts_[global_rg]);
                cur_row += rc;
                stripe_sum += rc;
            }
            if (stripe_sum != static_cast<uint64_t>(sd.row_count)) {
                err = "tzdb stripe row_count mismatch with rg_row_counts";
                return std::shared_ptr<TzdbTableHandle>();
            }
            rg_base += sd.num_rgs_in_stripe;
        }
        if (cur_row != fh.total_rows) {
            err = "tzdb total_rows mismatch with rg_row_counts sum";
            return std::shared_ptr<TzdbTableHandle>();
        }

        h->is_col_indexed_ = true;
        h->has_agg_stats_ = (has_agg_stats && fh.num_chunks > 0u);
        h->col_has_ref_chunks_.assign(fh.num_cols, 0u);
        h->col_compressed_bytes_.assign(fh.num_cols, 0ULL);
        h->col_chunks_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            h->col_chunks_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
        }
        if (h->has_agg_stats_) {
            h->col_agg_stats_.resize(fh.num_cols);
            if (fh.num_cols > 0u) {
                h->col_agg_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
            }
        }

        const uint64_t exp_chunks_uncomp =
            static_cast<uint64_t>(h->total_rgs_) * sizeof(TzdbChunkDesc);
        const uint64_t exp_agg_uncomp =
            h->has_agg_stats_ ? (static_cast<uint64_t>(h->total_rgs_) * sizeof(TzdbRgAggStats))
                              : 0ULL;
        if (exp_chunks_uncomp > 0xFFFFFFFFULL || exp_agg_uncomp > 0xFFFFFFFFULL) {
            err = "tzdb per-column metadata size exceeds 32-bit limit";
            return std::shared_ptr<TzdbTableHandle>();
        }

        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            const TzdbColFooterEntry &ce = h->col_footer_entries_[c];
            if (ce.num_rgs != h->total_rgs_ ||
                ce.chunks_uncompressed_bytes != static_cast<uint32_t>(exp_chunks_uncomp) ||
                ce.col_has_ref_chunks > 1u || ce.reserved != 0u) {
                err = "tzdb invalid column footer directory entry for col " + std::to_string(c);
                return std::shared_ptr<TzdbTableHandle>();
            }
            if (h->total_rgs_ == 0u) {
                if (ce.chunks_compressed_bytes != 0u || ce.chunks_file_offset != 0ULL) {
                    err = "tzdb non-empty chunks blob in 0-RG column footer entry";
                    return std::shared_ptr<TzdbTableHandle>();
                }
            } else {
                if (ce.chunks_compressed_bytes == 0u ||
                    ce.chunks_file_offset < TZDB_SUPERBLOCK_BYTES ||
                    ce.chunks_file_offset > h->sb_.footer_offset ||
                    static_cast<uint64_t>(ce.chunks_compressed_bytes) >
                        h->sb_.footer_offset - ce.chunks_file_offset) {
                    err = "tzdb column chunk metadata range out of bounds for col " +
                          std::to_string(c);
                    return std::shared_ptr<TzdbTableHandle>();
                }
                if (ce.chunks_outer_codec == TENZZA_CODEC_NONE &&
                    ce.chunks_compressed_bytes != ce.chunks_uncompressed_bytes) {
                    err = "tzdb uncompressed column chunk metadata size mismatch";
                    return std::shared_ptr<TzdbTableHandle>();
                }
            }
            if (h->has_agg_stats_) {
                if (ce.agg_uncompressed_bytes != static_cast<uint32_t>(exp_agg_uncomp) ||
                    ce.agg_compressed_bytes == 0u ||
                    ce.agg_file_offset < TZDB_SUPERBLOCK_BYTES ||
                    ce.agg_file_offset > h->sb_.footer_offset ||
                    static_cast<uint64_t>(ce.agg_compressed_bytes) >
                        h->sb_.footer_offset - ce.agg_file_offset) {
                    err = "tzdb column agg stats metadata range out of bounds for col " +
                          std::to_string(c);
                    return std::shared_ptr<TzdbTableHandle>();
                }
                if (ce.agg_outer_codec == TENZZA_CODEC_NONE &&
                    ce.agg_compressed_bytes != ce.agg_uncompressed_bytes) {
                    err = "tzdb uncompressed column agg stats metadata size mismatch";
                    return std::shared_ptr<TzdbTableHandle>();
                }
                h->col_agg_loaded_[c].store(0u, std::memory_order_release);
            } else {
                if (ce.agg_compressed_bytes != 0u || ce.agg_uncompressed_bytes != 0u ||
                    ce.agg_file_offset != 0ULL) {
                    err = "tzdb unexpected agg stats metadata without RG_AGG_STATS flag";
                    return std::shared_ptr<TzdbTableHandle>();
                }
            }
            h->col_compressed_bytes_[c] = ce.col_compressed_bytes;
            h->col_has_ref_chunks_[c] = ce.col_has_ref_chunks;
            h->col_chunks_loaded_[c].store((h->total_rgs_ == 0u) ? 1u : 0u,
                                           std::memory_order_release);
        }

        if (has_skip_index) {
            h->has_skip_index_ = true;
            h->col_skip_data_.resize(fh.num_cols);
            if (fh.num_cols > 0u) {
                h->col_skip_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
            }
            for (uint32_t c = 0u; c < fh.num_cols; ++c) {
                const TzdbColSkipIndexEntry &se = h->col_skip_entries_[c];
                if (se.reserved != 0u) {
                    err = "tzdb invalid skip-index directory entry for col " + std::to_string(c);
                    return std::shared_ptr<TzdbTableHandle>();
                }
                if (se.bloom_compressed_bytes > 0u) {
                    if (se.bloom_blob_offset < TZDB_SUPERBLOCK_BYTES ||
                        se.bloom_blob_offset > h->sb_.footer_offset ||
                        static_cast<uint64_t>(se.bloom_compressed_bytes) >
                            h->sb_.footer_offset - se.bloom_blob_offset) {
                        err = "tzdb bloom skip-index byte range out of bounds for col " +
                              std::to_string(c);
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                }
                if (se.trigram_compressed_bytes > 0u) {
                    if (se.trigram_blob_offset < TZDB_SUPERBLOCK_BYTES ||
                        se.trigram_blob_offset > h->sb_.footer_offset ||
                        static_cast<uint64_t>(se.trigram_compressed_bytes) >
                            h->sb_.footer_offset - se.trigram_blob_offset) {
                        err = "tzdb trigram skip-index byte range out of bounds for col " +
                              std::to_string(c);
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                }
                h->col_skip_loaded_[c].store(0u, std::memory_order_release);
            }
        }

        if (has_subpage_index) {
            const uint64_t exp_sp_uncomp =
                static_cast<uint64_t>(h->total_rgs_) * sizeof(TzdbRgSubPageEntry);
            if (exp_sp_uncomp > 0xFFFFFFFFULL) {
                err = "tzdb per-column sub-page metadata size exceeds 32-bit limit";
                return std::shared_ptr<TzdbTableHandle>();
            }
            h->has_subpage_index_ = true;
            h->col_subpages_.resize(fh.num_cols);
            if (fh.num_cols > 0u) {
                h->col_subpages_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
            }
            for (uint32_t c = 0u; c < fh.num_cols; ++c) {
                const TzdbSubPageColDirEntry &sd = h->col_subpage_dirs_[c];
                bool reserved_zero = true;
                for (size_t k = 0u; k < sizeof(sd.reserved); ++k) {
                    if (sd.reserved[k] != 0u) reserved_zero = false;
                }
                if (sd.num_rgs != h->total_rgs_ ||
                    sd.subpages_uncompressed_bytes != static_cast<uint32_t>(exp_sp_uncomp) ||
                    sd.subpage_flags != 0u || !reserved_zero) {
                    err = "tzdb invalid sub-page directory entry for col " + std::to_string(c);
                    return std::shared_ptr<TzdbTableHandle>();
                }
                if (h->total_rgs_ == 0u) {
                    if (sd.subpages_compressed_bytes != 0u || sd.subpages_file_offset != 0ULL) {
                        err = "tzdb non-empty sub-page blob in 0-RG column directory entry";
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                } else {
                    if (sd.subpages_compressed_bytes == 0u ||
                        sd.subpages_file_offset < TZDB_SUPERBLOCK_BYTES ||
                        sd.subpages_file_offset > h->sb_.footer_offset ||
                        static_cast<uint64_t>(sd.subpages_compressed_bytes) >
                            h->sb_.footer_offset - sd.subpages_file_offset) {
                        err = "tzdb column sub-page metadata range out of bounds for col " +
                              std::to_string(c);
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                    if (sd.outer_codec == TENZZA_CODEC_NONE &&
                        sd.subpages_compressed_bytes != sd.subpages_uncompressed_bytes) {
                        err = "tzdb uncompressed column sub-page metadata size mismatch";
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                }
                h->col_subpages_loaded_[c].store((h->total_rgs_ == 0u) ? 1u : 0u,
                                                 std::memory_order_release);
            }
        }

        if (has_subpage_stats) {
            if (!has_subpage_index) {
                err = "tzdb SUBPAGE_STATS flag requires SUBPAGE_INDEX";
                return std::shared_ptr<TzdbTableHandle>();
            }
            if (fh.num_cols > 0u) {
                const uint64_t ext_off =
                    tzdb_align_up_u64(h->sb_.footer_offset + h->sb_.footer_compressed_bytes, 8u);
                const uint64_t need_pay =
                    static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbSubPageStatsColDirEntry);
                const uint64_t need_ext = sizeof(TzdbExtSectionHeader) + need_pay;
                if (ext_off <= h->file_size_ && need_ext <= h->file_size_ - ext_off) {
                    std::vector<uint8_t> ext_owned;
                    const uint8_t *ep = nullptr;
                    const uint64_t rel_off = ext_off - h->sb_.footer_offset;
                    if (rel_off + need_ext <= footer_and_ext.size()) {
                        ep = footer_and_ext.data() + static_cast<size_t>(rel_off);
                    } else {
                        ext_owned.resize(static_cast<size_t>(need_ext));
                        if (!PreadAll(h->fd_buffered_, ext_owned.data(), ext_owned.size(), ext_off,
                                      err)) {
                            err = "failed to read tzdb TZDB_SEC_SUBPAGE_STATS header: " + err;
                            return std::shared_ptr<TzdbTableHandle>();
                        }
                        ep = ext_owned.data();
                    }
                    TzdbExtSectionHeader eh;
                    std::memcpy(&eh, ep, sizeof(eh));
                    if (eh.magic != TZDB_EXT_SEC_MAGIC || eh.version != TZDB_EXT_SEC_VERSION ||
                        eh.section_id != TZDB_SEC_SUBPAGE_STATS || eh.entry_count != fh.num_cols ||
                        eh.payload_bytes != need_pay ||
                        eh.crc64 != tzdb_crc64(ep + sizeof(eh), static_cast<size_t>(need_pay))) {
                        err = "tzdb invalid TZDB_SEC_SUBPAGE_STATS section header or CRC64";
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                    h->col_sp_stats_dirs_.resize(fh.num_cols);
                    if (need_pay > 0ULL) {
                        std::memcpy(h->col_sp_stats_dirs_.data(), ep + sizeof(eh),
                                    static_cast<size_t>(need_pay));
                    }
                    h->col_sp_stats_.resize(fh.num_cols);
                    h->col_sp_resets_.resize(fh.num_cols);
                    h->col_sp_stats_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
                    for (uint32_t c = 0u; c < fh.num_cols; ++c) {
                        const TzdbSubPageStatsColDirEntry &ssd = h->col_sp_stats_dirs_[c];
                        if (ssd.num_rgs != h->total_rgs_ || ssd.reserved != 0u) {
                            err = "tzdb invalid sub-page stats dir entry for col " + std::to_string(c);
                            return std::shared_ptr<TzdbTableHandle>();
                        }
                        if (ssd.stats_compressed_bytes > 0u &&
                            (ssd.stats_file_offset < TZDB_SUPERBLOCK_BYTES ||
                             ssd.stats_file_offset > h->sb_.footer_offset ||
                             static_cast<uint64_t>(ssd.stats_compressed_bytes) >
                                 h->sb_.footer_offset - ssd.stats_file_offset)) {
                            err = "tzdb sub-page stats blob out of bounds for col " + std::to_string(c);
                            return std::shared_ptr<TzdbTableHandle>();
                        }
                        if (ssd.resets_compressed_bytes > 0u &&
                            (ssd.resets_file_offset < TZDB_SUPERBLOCK_BYTES ||
                             ssd.resets_file_offset > h->sb_.footer_offset ||
                             static_cast<uint64_t>(ssd.resets_compressed_bytes) >
                                 h->sb_.footer_offset - ssd.resets_file_offset)) {
                            err = "tzdb sub-page resets blob out of bounds for col " + std::to_string(c);
                            return std::shared_ptr<TzdbTableHandle>();
                        }
                        h->col_sp_stats_loaded_[c].store((h->total_rgs_ == 0u) ? 1u : 0u,
                                                         std::memory_order_release);
                    }
                    h->has_subpage_stats_ = true;
                } else {
                    err = "tzdb truncated TZDB_SEC_SUBPAGE_STATS section";
                    return std::shared_ptr<TzdbTableHandle>();
                }
            }
        }
    } else {
        if (has_skip_index) {
            err = "tzdb SKIP_INDEX flag requires column-indexed footer";
            return std::shared_ptr<TzdbTableHandle>();
        }
        if (has_subpage_index || has_subpage_stats) {
            err = "tzdb SUBPAGE_INDEX/SUBPAGE_STATS flag requires column-indexed footer";
            return std::shared_ptr<TzdbTableHandle>();
        }
        // Legacy v1/v2 flat footer (100% backward compatible): load all chunk descriptors eagerly.
        const uint64_t need_bytes =
            sizeof(TzdbFooterHeader) +
            static_cast<uint64_t>(fh.num_cols) * sizeof(TzdbColSchema) +
            static_cast<uint64_t>(fh.num_stripes) * sizeof(TzdbStripeDesc) +
            static_cast<uint64_t>(fh.num_chunks) * sizeof(TzdbChunkDesc) +
            (has_agg_stats ? (static_cast<uint64_t>(fh.num_chunks) * sizeof(TzdbRgAggStats))
                           : 0ULL);
        if (need_bytes != h->sb_.footer_uncompressed_bytes) {
            err = "tzdb footer byte length mismatch";
            return std::shared_ptr<TzdbTableHandle>();
        }

        size_t pos = sizeof(TzdbFooterHeader);
        h->col_schemas_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            std::memcpy(h->col_schemas_.data(), fp + pos,
                        static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema));
            pos += static_cast<size_t>(fh.num_cols) * sizeof(TzdbColSchema);
        }

        h->duckdb_types_.reserve(fh.num_cols);
        h->col_names_.reserve(fh.num_cols);
        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            h->col_schemas_[c].name[TZDB_COL_NAME_MAX - 1u] = '\0';
            const LogicalType lt = TzdbSchemaToLogicalType(h->col_schemas_[c]);
            if (lt.id() == LogicalTypeId::INVALID) {
                err = "tzdb unsupported column logical_type in footer";
                return std::shared_ptr<TzdbTableHandle>();
            }
            h->duckdb_types_.push_back(lt);
            h->col_names_.push_back(std::string(h->col_schemas_[c].name));
        }

        h->stripes_.resize(fh.num_stripes);
        if (fh.num_stripes > 0u) {
            std::memcpy(h->stripes_.data(), fp + pos,
                        static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc));
            pos += static_cast<size_t>(fh.num_stripes) * sizeof(TzdbStripeDesc);
        }

        std::vector<TzdbChunkDesc> raw_chunks(fh.num_chunks);
        if (fh.num_chunks > 0u) {
            std::memcpy(raw_chunks.data(), fp + pos,
                        static_cast<size_t>(fh.num_chunks) * sizeof(TzdbChunkDesc));
            pos += static_cast<size_t>(fh.num_chunks) * sizeof(TzdbChunkDesc);
        }
        std::vector<TzdbRgAggStats> raw_agg_stats;
        if (has_agg_stats && fh.num_chunks > 0u) {
            raw_agg_stats.resize(fh.num_chunks);
            std::memcpy(raw_agg_stats.data(), fp + pos,
                        static_cast<size_t>(fh.num_chunks) * sizeof(TzdbRgAggStats));
        }

        uint64_t total_rgs_64 = 0ULL;
        uint64_t stripe_rows_sum = 0ULL;
        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
            total_rgs_64 += h->stripes_[s].num_rgs_in_stripe;
            stripe_rows_sum += h->stripes_[s].row_count;
        }
        if (total_rgs_64 > 0xFFFFFFFFULL || stripe_rows_sum != fh.total_rows) {
            err = "tzdb stripe row/RG totals inconsistent with superblock";
            return std::shared_ptr<TzdbTableHandle>();
        }
        if (static_cast<uint64_t>(fh.num_cols) * total_rgs_64 !=
            static_cast<uint64_t>(fh.num_chunks)) {
            err = "tzdb chunk count does not equal num_cols * total_rgs";
            return std::shared_ptr<TzdbTableHandle>();
        }

        h->total_rgs_ = static_cast<uint32_t>(total_rgs_64);
        h->is_col_indexed_ = false;
        h->has_agg_stats_ = (has_agg_stats && fh.num_chunks > 0u);
        h->col_chunks_.resize(fh.num_cols);
        if (fh.num_cols > 0u) {
            h->col_chunks_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
        }
        if (h->has_agg_stats_) {
            h->col_agg_stats_.resize(fh.num_cols);
            if (fh.num_cols > 0u) {
                h->col_agg_loaded_.reset(new std::atomic<uint8_t>[fh.num_cols]);
            }
        }
        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            h->col_chunks_[c].resize(h->total_rgs_);
            if (h->has_agg_stats_) {
                h->col_agg_stats_[c].resize(h->total_rgs_);
            }
        }
        h->col_has_ref_chunks_.assign(fh.num_cols, 0u);
        h->col_compressed_bytes_.assign(fh.num_cols, 0ULL);
        h->rg_row_starts_.resize(h->total_rgs_, 0ULL);
        h->rg_row_counts_.resize(h->total_rgs_, 0u);
        h->rg_stripe_idx_.resize(h->total_rgs_, 0u);

        uint32_t rg_base = 0u;
        for (uint32_t s = 0u; s < fh.num_stripes; ++s) {
            const TzdbStripeDesc &sd = h->stripes_[s];
            const uint64_t expected_chunk_end =
                static_cast<uint64_t>(sd.first_chunk_idx) +
                static_cast<uint64_t>(fh.num_cols) * static_cast<uint64_t>(sd.num_rgs_in_stripe);
            if (expected_chunk_end > fh.num_chunks) {
                err = "tzdb stripe chunk index range out of bounds";
                return std::shared_ptr<TzdbTableHandle>();
            }
            for (uint32_t c = 0u; c < fh.num_cols; ++c) {
                for (uint32_t r = 0u; r < sd.num_rgs_in_stripe; ++r) {
                    const uint32_t raw_idx = sd.first_chunk_idx + c * sd.num_rgs_in_stripe + r;
                    const TzdbChunkDesc &cd = raw_chunks[raw_idx];
                    const uint32_t global_rg = rg_base + r;
                    if (cd.col_idx != c || cd.rg_idx != global_rg) {
                        err = "tzdb chunk descriptor ordering mismatch in footer";
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                    h->col_chunks_[c][global_rg] = cd;
                    h->col_compressed_bytes_[c] += static_cast<uint64_t>(cd.compressed_bytes);
                    if (h->has_agg_stats_) {
                        h->col_agg_stats_[c][global_rg] = raw_agg_stats[raw_idx];
                    }
                    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA ||
                        cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
                        h->col_has_ref_chunks_[c] = 1u;
                    }
                    if (c == 0u) {
                        h->rg_row_starts_[global_rg] = cd.row_start;
                        h->rg_row_counts_[global_rg] = cd.row_count;
                        h->rg_stripe_idx_[global_rg] = s;
                    }
                }
            }
            rg_base += sd.num_rgs_in_stripe;
        }
        for (uint32_t c = 0u; c < fh.num_cols; ++c) {
            h->col_chunks_loaded_[c].store(1u, std::memory_order_release);
            if (h->has_agg_stats_) {
                h->col_agg_loaded_[c].store(1u, std::memory_order_release);
            }
        }
    }

    // Deterministic 64-bit table identity hash.
    uint64_t th = tzdb_hash_bytes64(reinterpret_cast<const uint8_t *>(h->path_.data()),
                                    static_cast<uint32_t>(h->path_.size()));
    th ^= tzdb_mix64(h->file_size_);
    th ^= tzdb_mix64(static_cast<uint64_t>(h->stat_mtime_sec_) ^
                     (static_cast<uint64_t>(h->stat_mtime_nsec_) << 17u));
    th ^= tzdb_mix64(h->sb_.total_rows);
    th ^= tzdb_mix64(h->sb_.superblock_crc64);
    h->table_hash_ = th ? th : 1ULL;

    if (!DeltaBaseOnly() && ((fh.flags & TZDB_FOOTER_FLAG_DELTA_MODE) || HasDeltaManifest(h->path_))) {
        return PinDeltaView(h, err);
    }
    return h;
#else
    (void)path;
    err = "tzdb container unsupported on non-POSIX platform";
    return std::shared_ptr<TzdbTableHandle>();
#endif
}

bool TzdbTableHandle::EnsureColumnChunksLoaded(uint32_t col_idx, std::string &err) const {
    if (col_idx >= sb_.num_cols) {
        err = "tzdb column index out of range";
        return false;
    }
    if (col_chunks_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }

    std::lock_guard<std::mutex> lk(col_load_mus_[col_idx & (kColLoadLockStripes - 1u)]);
    if (col_chunks_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }
    if (total_rgs_ == 0u) {
        col_chunks_[col_idx].clear();
        col_chunks_loaded_[col_idx].store(1u, std::memory_order_release);
        return true;
    }
    if (!is_col_indexed_ || col_idx >= col_footer_entries_.size()) {
        err = "tzdb column chunk metadata unavailable for col " + std::to_string(col_idx);
        return false;
    }

    const TzdbColFooterEntry &ce = col_footer_entries_[col_idx];
    std::vector<TzdbChunkDesc> loaded(total_rgs_);
    if (ce.chunks_outer_codec == TENZZA_CODEC_NONE) {
        if (!PreadAll(fd_buffered_, loaded.data(), ce.chunks_compressed_bytes,
                      ce.chunks_file_offset, err)) {
            err = "failed to read tzdb column chunk metadata (col " + std::to_string(col_idx) +
                  "): " + err;
            return false;
        }
    } else {
        std::vector<uint8_t> comp_buf(ce.chunks_compressed_bytes);
        if (!PreadAll(fd_buffered_, comp_buf.data(), comp_buf.size(), ce.chunks_file_offset, err)) {
            err = "failed to read tzdb column chunk metadata (col " + std::to_string(col_idx) +
                  "): " + err;
            return false;
        }
        if (!DecompressTzdbOuterCpuSerial(ce.chunks_outer_codec, comp_buf.data(),
                                          ce.chunks_compressed_bytes,
                                          reinterpret_cast<uint8_t *>(loaded.data()),
                                          ce.chunks_uncompressed_bytes, err)) {
            err = "failed to decompress tzdb column chunk metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
    }

    for (uint32_t rg = 0u; rg < total_rgs_; ++rg) {
        const TzdbChunkDesc &cd = loaded[rg];
        if (cd.col_idx != col_idx || cd.rg_idx != rg || cd.row_start != rg_row_starts_[rg] ||
            cd.row_count != rg_row_counts_[rg]) {
            err = "tzdb column chunk descriptor invariant mismatch (col " +
                  std::to_string(col_idx) + ", rg " + std::to_string(rg) + ")";
            return false;
        }
    }

    col_chunks_[col_idx].swap(loaded);
    col_chunks_loaded_[col_idx].store(1u, std::memory_order_release);
    return true;
}

void TzdbTableHandle::EnsureColumnChunksLoadedOrThrow(uint32_t col_idx) const {
    std::string err;
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        throw IOException("%s", err.c_str());
    }
}

bool TzdbTableHandle::EnsureColumnAggStatsLoaded(uint32_t col_idx, std::string &err) const {
    if (!has_agg_stats_) {
        err = "tzdb file does not contain RG aggregate stats";
        return false;
    }
    if (col_idx >= sb_.num_cols) {
        err = "tzdb column index out of range";
        return false;
    }
    if (col_agg_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }

    std::lock_guard<std::mutex> lk(col_load_mus_[col_idx & (kColLoadLockStripes - 1u)]);
    if (col_agg_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }
    if (total_rgs_ == 0u) {
        col_agg_stats_[col_idx].clear();
        col_agg_loaded_[col_idx].store(1u, std::memory_order_release);
        return true;
    }
    if (!is_col_indexed_ || col_idx >= col_footer_entries_.size()) {
        err = "tzdb column agg stats metadata unavailable for col " + std::to_string(col_idx);
        return false;
    }

    const TzdbColFooterEntry &ce = col_footer_entries_[col_idx];
    std::vector<TzdbRgAggStats> loaded(total_rgs_);
    if (ce.agg_outer_codec == TENZZA_CODEC_NONE) {
        if (!PreadAll(fd_buffered_, loaded.data(), ce.agg_compressed_bytes, ce.agg_file_offset,
                      err)) {
            err = "failed to read tzdb column agg stats metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
    } else {
        std::vector<uint8_t> comp_buf(ce.agg_compressed_bytes);
        if (!PreadAll(fd_buffered_, comp_buf.data(), comp_buf.size(), ce.agg_file_offset, err)) {
            err = "failed to read tzdb column agg stats metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
        if (!DecompressTzdbOuterCpuSerial(ce.agg_outer_codec, comp_buf.data(),
                                          ce.agg_compressed_bytes,
                                          reinterpret_cast<uint8_t *>(loaded.data()),
                                          ce.agg_uncompressed_bytes, err)) {
            err = "failed to decompress tzdb column agg stats metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
    }

    col_agg_stats_[col_idx].swap(loaded);
    col_agg_loaded_[col_idx].store(1u, std::memory_order_release);
    return true;
}

void TzdbTableHandle::EnsureColumnAggStatsLoadedOrThrow(uint32_t col_idx) const {
    std::string err;
    if (!EnsureColumnAggStatsLoaded(col_idx, err)) {
        throw IOException("%s", err.c_str());
    }
}

bool TzdbTableHandle::EnsureColumnSubPagesLoaded(uint32_t col_idx, std::string &err) const {
    if (!has_subpage_index_) {
        err = "tzdb file does not contain sub-page index metadata";
        return false;
    }
    if (col_idx >= sb_.num_cols) {
        err = "tzdb column index out of range";
        return false;
    }
    if (col_subpages_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }

    std::lock_guard<std::mutex> lk(col_load_mus_[col_idx & (kColLoadLockStripes - 1u)]);
    if (col_subpages_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }
    if (total_rgs_ == 0u) {
        col_subpages_[col_idx].clear();
        col_subpages_loaded_[col_idx].store(1u, std::memory_order_release);
        return true;
    }
    if (!is_col_indexed_ || col_idx >= col_subpage_dirs_.size()) {
        err = "tzdb column sub-page metadata unavailable for col " + std::to_string(col_idx);
        return false;
    }

    const TzdbSubPageColDirEntry &sd = col_subpage_dirs_[col_idx];
    std::vector<TzdbRgSubPageEntry> loaded(total_rgs_);
    if (sd.outer_codec == TENZZA_CODEC_NONE) {
        if (!PreadAll(fd_buffered_, loaded.data(), sd.subpages_compressed_bytes,
                      sd.subpages_file_offset, err)) {
            err = "failed to read tzdb column sub-page metadata (col " + std::to_string(col_idx) +
                  "): " + err;
            return false;
        }
    } else {
        std::vector<uint8_t> comp_buf(sd.subpages_compressed_bytes);
        if (!PreadAll(fd_buffered_, comp_buf.data(), comp_buf.size(), sd.subpages_file_offset,
                      err)) {
            err = "failed to read tzdb column sub-page metadata (col " + std::to_string(col_idx) +
                  "): " + err;
            return false;
        }
        if (!DecompressTzdbOuterCpuSerial(sd.outer_codec, comp_buf.data(),
                                          sd.subpages_compressed_bytes,
                                          reinterpret_cast<uint8_t *>(loaded.data()),
                                          sd.subpages_uncompressed_bytes, err)) {
            err = "failed to decompress tzdb column sub-page metadata (col " +
                  std::to_string(col_idx) + "): " + err;
            return false;
        }
    }

    for (uint32_t rg = 0u; rg < total_rgs_; ++rg) {
        if (!ValidateTzdbSubPageEntryBasic(loaded[rg], err)) {
            err = "tzdb invalid sub-page entry (col " + std::to_string(col_idx) + ", rg " +
                  std::to_string(rg) + "): " + err;
            return false;
        }
    }

    col_subpages_[col_idx].swap(loaded);
    col_subpages_loaded_[col_idx].store(1u, std::memory_order_release);
    return true;
}

void TzdbTableHandle::EnsureColumnSubPagesLoadedOrThrow(uint32_t col_idx) const {
    std::string err;
    if (!EnsureColumnSubPagesLoaded(col_idx, err)) {
        throw IOException("%s", err.c_str());
    }
}

bool TzdbTableHandle::ResolveSubPageEntry(uint32_t col_idx, uint32_t rg_idx,
                                          TzdbRgSubPageEntry &out_entry, std::string &err) const {
    if (col_idx >= sb_.num_cols || rg_idx >= total_rgs_) {
        err = "ResolveSubPageEntry: (col_idx, rg_idx) out of range";
        return false;
    }
    if (has_subpage_index_) {
        if (!EnsureColumnSubPagesLoaded(col_idx, err)) {
            return false;
        }
        out_entry = col_subpages_[col_idx][rg_idx];
        return true;
    }
    return ResolveLegacyTzdbSubPageEntry(*this, col_idx, rg_idx, out_entry, err);
}

bool TzdbTableHandle::EnsureColumnSubPageStatsLoaded(uint32_t col_idx, std::string &err) const {
    if (!has_subpage_stats_ || col_idx >= sb_.num_cols || col_idx >= col_sp_stats_dirs_.size()) {
        err = "tzdb file does not contain sub-page stats metadata";
        return false;
    }
    if (col_sp_stats_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }
    std::lock_guard<std::mutex> lk(col_load_mus_[col_idx & (kColLoadLockStripes - 1u)]);
    if (col_sp_stats_loaded_[col_idx].load(std::memory_order_acquire) != 0u) {
        return true;
    }
    const TzdbSubPageStatsColDirEntry &ssd = col_sp_stats_dirs_[col_idx];
    const size_t total_slots = static_cast<size_t>(total_rgs_) * TZDB_SUBPAGES_PER_RG;
    auto load_blob = [&](uint64_t foff, uint32_t cbytes, uint32_t ubytes, void *dst) -> bool {
        if (ubytes == 0u) return true;
        if (ssd.outer_codec == TENZZA_CODEC_NONE) {
            if (cbytes != ubytes) {
                err = "tzdb uncompressed sub-page stats blob size mismatch";
                return false;
            }
            return PreadAll(fd_buffered_, dst, ubytes, foff, err);
        }
        std::vector<uint8_t> comp(cbytes);
        if (!PreadAll(fd_buffered_, comp.data(), comp.size(), foff, err)) return false;
        return DecompressTzdbOuterCpuSerial(ssd.outer_codec, comp.data(), cbytes,
                                            static_cast<uint8_t *>(dst), ubytes, err);
    };

    std::vector<TzdbSubPageStatsEntry> loaded_stats;
    if ((ssd.stats_flags & TZDB_SPS_COL_FLAG_HAS_STATS) != 0u &&
        ssd.stats_uncompressed_bytes == total_slots * sizeof(TzdbSubPageStatsEntry)) {
        loaded_stats.resize(total_slots);
        if (!load_blob(ssd.stats_file_offset, ssd.stats_compressed_bytes,
                       ssd.stats_uncompressed_bytes, loaded_stats.data())) {
            return false;
        }
    }
    std::vector<TzdbSubPageResetEntry> loaded_resets;
    if ((ssd.stats_flags & TZDB_SPS_COL_FLAG_HAS_RESETS) != 0u &&
        ssd.resets_uncompressed_bytes == total_slots * sizeof(TzdbSubPageResetEntry)) {
        loaded_resets.resize(total_slots);
        if (!load_blob(ssd.resets_file_offset, ssd.resets_compressed_bytes,
                       ssd.resets_uncompressed_bytes, loaded_resets.data())) {
            return false;
        }
    }
    col_sp_stats_[col_idx].swap(loaded_stats);
    col_sp_resets_[col_idx].swap(loaded_resets);
    col_sp_stats_loaded_[col_idx].store(1u, std::memory_order_release);
    return true;
}

bool TzdbTableHandle::ReadSubPageStats(uint32_t col_idx, uint32_t rg_idx,
                                       TzdbSubPageStatsEntry out_stats[TZDB_SUBPAGES_PER_RG],
                                       std::string &err) const {
    std::memset(out_stats, 0, sizeof(TzdbSubPageStatsEntry) * TZDB_SUBPAGES_PER_RG);
    if (!has_subpage_stats_ || col_idx >= sb_.num_cols || rg_idx >= total_rgs_) {
        return false;
    }
    if (!EnsureColumnSubPageStatsLoaded(col_idx, err)) return false;
    const size_t base = static_cast<size_t>(rg_idx) * TZDB_SUBPAGES_PER_RG;
    if (base + TZDB_SUBPAGES_PER_RG > col_sp_stats_[col_idx].size()) return false;
    std::memcpy(out_stats, col_sp_stats_[col_idx].data() + base,
                sizeof(TzdbSubPageStatsEntry) * TZDB_SUBPAGES_PER_RG);
    return true;
}

bool TzdbTableHandle::ReadSubPageResets(uint32_t col_idx, uint32_t rg_idx,
                                        TzdbSubPageResetEntry out_resets[TZDB_SUBPAGES_PER_RG],
                                        bool &out_has_resets, std::string &err) const {
    std::memset(out_resets, 0, sizeof(TzdbSubPageResetEntry) * TZDB_SUBPAGES_PER_RG);
    out_has_resets = false;
    if (!has_subpage_stats_ || col_idx >= sb_.num_cols || rg_idx >= total_rgs_) {
        return true;
    }
    if (!EnsureColumnSubPageStatsLoaded(col_idx, err)) return false;
    const size_t base = static_cast<size_t>(rg_idx) * TZDB_SUBPAGES_PER_RG;
    if (base + TZDB_SUBPAGES_PER_RG > col_sp_resets_[col_idx].size()) return true;
    std::memcpy(out_resets, col_sp_resets_[col_idx].data() + base,
                sizeof(TzdbSubPageResetEntry) * TZDB_SUBPAGES_PER_RG);
    for (uint32_t s = 0u; s < TZDB_SUBPAGES_PER_RG; ++s) {
        if (out_resets[s].reset_kind != TZDB_SP_RESET_NONE) {
            out_has_resets = true;
            break;
        }
    }
    return true;
}

bool TzdbTableHandle::ResolveGpuSchedColChunkMetas(
    const std::vector<uint32_t> &col_indices, std::vector<TenzzaGpuSchedColChunkMeta> &out_metas,
    std::string &err, bool prefer_direct_fd) const {
    return BuildTzdbGpuSchedColChunkMetas(*this, col_indices, prefer_direct_fd, out_metas, err);
}

const std::shared_ptr<AsyncIoTransport> &TzdbTableHandle::EnsureTransport() const {
    if (!transport_inited_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(transport_mu_);
        if (!transport_inited_.load(std::memory_order_relaxed)) {
            transport_ = CreateBestAsyncIoTransport(path_);
            transport_inited_.store(true, std::memory_order_release);
        }
    }
    return transport_;
}

IoTransportKind TzdbTableHandle::transport_kind() const {
    const std::shared_ptr<AsyncIoTransport> &t = EnsureTransport();
    return t ? t->Kind() : IoTransportKind::PREAD;
}

bool TzdbTableHandle::IsVarcharColumnAllAscii(uint32_t col_idx) const {
    if (col_idx >= num_cols() || col_schemas_[col_idx].logical_type != TZDB_TYPE_VARCHAR) {
        return false;
    }
    for (uint32_t rg = 0u; rg < total_rgs_; ++rg) {
        const TzdbChunkDesc &cd = chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) continue;
        if ((cd.zone_map.reserved[0] & TZDB_ZM_FLAG_ALL_ASCII) == 0u) {
            return false;
        }
    }
    return true;
}

bool TzdbTableHandle::FindColumnIndex(const std::string &name, uint32_t &out_col_idx) const {
    for (uint32_t c = 0u; c < col_names_.size(); ++c) {
        if (EqualsIgnoreCaseAscii(col_names_[c], name)) {
            out_col_idx = c;
            return true;
        }
    }
    return false;
}

bool TzdbTableHandle::MatchesDuckSchema(const ColumnList &cols) const {
    if (cols.LogicalColumnCount() != num_cols()) {
        return false;
    }
    uint32_t c = 0u;
    for (auto &col : cols.Logical()) {
        if (c >= num_cols()) {
            return false;
        }
        if (!EqualsIgnoreCaseAscii(col.Name(), col_names_[c])) {
            return false;
        }
        if (col.Type() != duckdb_types_[c]) {
            return false;
        }
        ++c;
    }
    return c == num_cols();
}

bool TzdbTableHandle::ExecuteAlignedReadSpans(const std::vector<uint64_t> &file_offsets,
                                              const std::vector<uint64_t> &byte_lengths,
                                              const std::vector<void *> &dst_ptrs,
                                              bool dst_4k_aligned, std::string &err,
                                              bool prefer_direct) const {
    if (file_offsets.empty()) {
        return true;
    }

    const bool eff_direct = prefer_direct && TzdbShouldUseDirectIo(file_size_);
    bool can_direct = eff_direct && (fd_direct_ >= 0) &&
                      !direct_disabled_.load(std::memory_order_relaxed) && dst_4k_aligned;
    if (can_direct) {
        for (size_t i = 0; i < file_offsets.size(); ++i) {
            if ((file_offsets[i] & (TZDB_BLOCK_ALIGN - 1u)) != 0ULL ||
                (byte_lengths[i] & (TZDB_BLOCK_ALIGN - 1u)) != 0ULL ||
                file_offsets[i] + byte_lengths[i] > file_size_) {
                can_direct = false;
                break;
            }
        }
    }

    auto run_reads = [&](int fd, bool use_direct_fd, std::string &local_err) -> bool {
        const uint64_t max_sub = use_direct_fd ? kMaxSubReadBytes : kMaxBufferedSubReadBytes;
        std::vector<IoReadRequest> reqs;
        reqs.reserve(file_offsets.size());
        for (size_t i = 0; i < file_offsets.size(); ++i) {
            uint64_t off = file_offsets[i];
            uint64_t rem = byte_lengths[i];
            uint8_t *dst = static_cast<uint8_t *>(dst_ptrs[i]);
            while (rem > 0ULL) {
                const uint64_t chunk_len = std::min<uint64_t>(rem, max_sub);
                IoReadRequest r;
                r.fd = fd;
                r.file_offset = off;
                r.byte_length = chunk_len;
                r.dst_buffer = dst;
                r.dst_is_device = false;
                reqs.push_back(r);
                off += chunk_len;
                dst += chunk_len;
                rem -= chunk_len;
            }
        }
        if (reqs.empty()) {
            return true;
        }

        if (reqs.size() == 1u) {
            return PreadAll(reqs[0].fd, reqs[0].dst_buffer,
                            static_cast<size_t>(reqs[0].byte_length), reqs[0].file_offset,
                            local_err);
        }

        // Dispatch multi-span reads through the lock-free sharded AsyncIoTransport (thread-local
        // io_uring rings with 4 KiB fixed buffers + pipelined SQ/CQ, or persistent pread worker
        // pool) so concurrent column loaders scale without mutex contention and honor
        // TENZZA_IO_TRANSPORT.
        const std::shared_ptr<AsyncIoTransport> &transport = EnsureTransport();
        if (transport) {
            return transport->ReadBatch(reqs, &local_err);
        }

        std::atomic<bool> failed(false);
        std::mutex err_mu;
        std::string first_err;
        TzdbIoPool().ParallelFor(reqs.size(), [&](size_t idx) {
            if (failed.load(std::memory_order_acquire)) return;
            std::string lerr;
            if (!PreadAll(reqs[idx].fd, reqs[idx].dst_buffer,
                          static_cast<size_t>(reqs[idx].byte_length), reqs[idx].file_offset,
                          lerr)) {
                if (!failed.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    first_err = lerr;
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) {
            local_err = first_err;
            return false;
        }
        return true;
    };

    if (can_direct) {
        std::string direct_err;
        if (run_reads(fd_direct_, true, direct_err)) {
            return true;
        }
        // Gracefully fall back to buffered I/O if the filesystem rejects O_DIRECT at runtime.
        direct_disabled_.store(true, std::memory_order_relaxed);
    }
    return run_reads(fd_buffered_, false, err);
}

bool TzdbTableHandle::ReadColumnChunks(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                                       std::vector<uint8_t> &out_buf,
                                       std::vector<uint64_t> &out_offsets,
                                       std::string &err, bool prefer_direct) const {
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids, num_rgs, items, spans, eff_count, err)) {
        return false;
    }
    out_offsets.assign(eff_count, 0ULL);
    if (items.empty()) {
        out_buf.clear();
        return true;
    }

    // Fast lock-free buffered single-RG path (uses OS page cache, zero posix_memalign / memcpy).
    if (!prefer_direct && items.size() == 1u && fd_buffered_ >= 0) {
        const ChunkReadItem &it = items[0];
        out_buf.resize(static_cast<size_t>(it.compressed_bytes));
        if (it.compressed_bytes > 0u) {
            if (!PreadAll(fd_buffered_, out_buf.data(), static_cast<size_t>(it.compressed_bytes),
                          it.file_offset, err)) {
                return false;
            }
        }
        out_offsets[it.req_slot] = 0ULL;
        return true;
    }

    size_t total_aligned_bytes = 0u;
    std::vector<size_t> span_buf_offs(spans.size(), 0u);
    for (size_t s = 0; s < spans.size(); ++s) {
        total_aligned_bytes =
            static_cast<size_t>(tzdb_align_up_u64(total_aligned_bytes, TZDB_BLOCK_ALIGN));
        span_buf_offs[s] = total_aligned_bytes;
        total_aligned_bytes += static_cast<size_t>(spans[s].aligned_len);
    }

    const size_t kMaxTlAlignedBytes = 64u * 1024u * 1024u;
    thread_local AlignedBuffer tl_aligned;
    AlignedBuffer local_aligned;
    AlignedBuffer &aligned =
        (total_aligned_bytes <= kMaxTlAlignedBytes) ? tl_aligned : local_aligned;
    if (!aligned.EnsureCapacity(total_aligned_bytes, TZDB_BLOCK_ALIGN)) {
        err = "failed to allocate 4 KiB-aligned O_DIRECT read buffer (" +
              std::to_string(total_aligned_bytes) + " bytes)";
        return false;
    }

    std::vector<uint64_t> foffs(spans.size());
    std::vector<uint64_t> flens(spans.size());
    std::vector<void *> dptrs(spans.size());
    for (size_t s = 0; s < spans.size(); ++s) {
        foffs[s] = spans[s].aligned_off;
        flens[s] = spans[s].aligned_len;
        dptrs[s] = aligned.ptr + span_buf_offs[s];
    }

    if (!ExecuteAlignedReadSpans(foffs, flens, dptrs, true, err, prefer_direct)) {
        return false;
    }

    // Pack requested chunks tightly into `out_buf` (handles both contiguous & sparse/duplicate RGs).
    uint64_t packed_total = 0ULL;
    for (size_t i = 0; i < items.size(); ++i) {
        packed_total += items[i].compressed_bytes;
    }
    out_buf.resize(static_cast<size_t>(packed_total));

    uint64_t dst_pos = 0ULL;
    for (size_t s = 0; s < spans.size(); ++s) {
        const CoalescedSpan &sp = spans[s];
        const uint8_t *span_ptr = aligned.ptr + span_buf_offs[s];
        for (size_t k = sp.item_begin; k < sp.item_end; ++k) {
            const ChunkReadItem &it = items[k];
            const uint64_t rel = it.file_offset - sp.aligned_off;
            std::memcpy(out_buf.data() + dst_pos, span_ptr + rel, it.compressed_bytes);
            out_offsets[it.req_slot] = dst_pos;
            dst_pos += it.compressed_bytes;
        }
    }
    return true;
}

size_t TzdbTableHandle::EstimateColumnContiguousBytes(uint32_t col_idx, const uint32_t *rg_ids,
                                                      uint32_t num_rgs) const {
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    std::string ignore_err;
    if (!EnsureColumnChunksLoaded(col_idx, ignore_err)) {
        return 0u;
    }
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids, num_rgs, items, spans, eff_count, ignore_err)) {
        return 0u;
    }
    size_t total = 0u;
    for (size_t s = 0; s < spans.size(); ++s) {
        total = static_cast<size_t>(tzdb_align_up_u64(total, TZDB_BLOCK_ALIGN));
        total += static_cast<size_t>(spans[s].aligned_len);
    }
    return total;
}

bool TzdbTableHandle::ReadColumnContiguousInto(uint32_t col_idx, void *aligned_dst, size_t dst_cap,
                                               uint64_t &out_base_offset, size_t &out_total_bytes,
                                               std::vector<uint64_t> &out_rg_offsets,
                                               std::string &err, const uint32_t *rg_ids,
                                               uint32_t num_rgs) const {
    out_base_offset = 0ULL;
    out_total_bytes = 0u;
    if (!EnsureColumnChunksLoaded(col_idx, err)) {
        return false;
    }
    std::vector<ChunkReadItem> items;
    std::vector<CoalescedSpan> spans;
    uint32_t eff_count = 0u;
    if (!PlanCoalescedSpans(*this, col_idx, rg_ids, num_rgs, items, spans, eff_count, err)) {
        return false;
    }
    out_rg_offsets.assign(eff_count, 0ULL);
    if (items.empty()) {
        return true;
    }

    size_t cursor = 0u;
    std::vector<size_t> span_dst_offs(spans.size(), 0u);
    for (size_t s = 0; s < spans.size(); ++s) {
        cursor = static_cast<size_t>(tzdb_align_up_u64(cursor, TZDB_BLOCK_ALIGN));
        span_dst_offs[s] = cursor;
        cursor += static_cast<size_t>(spans[s].aligned_len);
    }
    out_total_bytes = cursor;
    out_base_offset = spans[0].aligned_off;
    if (cursor > dst_cap || aligned_dst == nullptr) {
        err = "ReadColumnContiguousInto buffer capacity " + std::to_string(dst_cap) +
              " smaller than required " + std::to_string(cursor) + " bytes";
        return false;
    }

    uint8_t *dst_base = static_cast<uint8_t *>(aligned_dst);
    const bool is_4k = (reinterpret_cast<uintptr_t>(aligned_dst) & (TZDB_BLOCK_ALIGN - 1u)) == 0u;
    std::vector<uint64_t> foffs(spans.size());
    std::vector<uint64_t> flens(spans.size());
    std::vector<void *> dptrs(spans.size());
    for (size_t s = 0; s < spans.size(); ++s) {
        foffs[s] = spans[s].aligned_off;
        flens[s] = spans[s].aligned_len;
        dptrs[s] = dst_base + span_dst_offs[s];
        for (size_t k = spans[s].item_begin; k < spans[s].item_end; ++k) {
            const ChunkReadItem &it = items[k];
            out_rg_offsets[it.req_slot] =
                static_cast<uint64_t>(span_dst_offs[s]) + (it.file_offset - spans[s].aligned_off);
        }
    }

    return ExecuteAlignedReadSpans(foffs, flens, dptrs, is_4k, err);
}

bool TzdbTableHandle::ReadColumnContiguousInto(uint32_t col_idx, void *aligned_dst, size_t dst_cap,
                                               uint64_t &out_base_offset, size_t &out_total_bytes,
                                               std::string &err) const {
    std::vector<uint64_t> rg_offsets;
    return ReadColumnContiguousInto(col_idx, aligned_dst, dst_cap, out_base_offset, out_total_bytes,
                                    rg_offsets, err, nullptr, 0u);
}

// ============================================================================
// TzdbRegistry Implementation
// ============================================================================

namespace {

std::atomic<uint64_t> g_tzdb_registry_epoch(1ULL);

inline void BumpTzdbRegistryEpoch() {
    g_tzdb_registry_epoch.fetch_add(1ULL, std::memory_order_acq_rel);
}

// An unqualified archive names a table or falls back to the database stem.
// A matching column layout and row count alone cannot identify the owner.
// Recheck cached paths against the visible catalog after DDL and on reopen.
bool IsUniqueCompanionOwner(ClientContext *ctx, DuckTableEntry &table,
                            const TzdbTableHandle &handle, const std::string &db_path,
                            bool explicitly_named) {
    std::string dir, db_stem, db_filename, archive;
    SplitPathDirStem(db_path, dir, db_stem);
    SplitPathDirStem(db_path + ".tzdb", dir, db_filename);
    SplitPathDirStem(handle.path(), dir, archive);
    // A dot can be part of a quoted identifier. Compare complete stems
    // against every applicable convention instead of splitting at a dot.
    auto names_table = [&](const std::string &name) {
        return EqualsIgnoreCaseAscii(archive, name) ||
               EqualsIgnoreCaseAscii(archive, db_stem + "." + name);
    };
    // OpenOrGet resolves symlinks. An unrelated target stem carries no
    // table identity, so a single compatible table must own that archive.
    const bool needs_unique_schema = EqualsIgnoreCaseAscii(archive, db_stem) ||
                                     EqualsIgnoreCaseAscii(archive, db_filename) ||
                                     !names_table(table.name);
    bool seen = false, ambiguous = false;
    auto inspect = [&](CatalogEntry &entry) {
        if (ambiguous || entry.internal || entry.type != CatalogType::TABLE_ENTRY) return;
        auto *other = TryAsDuckTableEntry(entry);
        if (!other) return;
        if (other == &table) {
            seen = true;
            return;
        }
        // Explicit registrations are keyed by database and table, without
        // a schema. Discovered paths can also alias a different identifier.
        if (EqualsIgnoreCaseAscii(other->name, table.name) ||
            (!explicitly_named && (names_table(other->name) ||
             (needs_unique_schema && handle.MatchesDuckSchema(other->GetColumns()))))) ambiguous = true;
    };
    auto &catalog = table.ParentCatalog();
    if (ctx) {
        const auto schemas = catalog.GetSchemas(*ctx);
        for (auto &schema : schemas) {
            schema.get().Scan(*ctx, CatalogType::TABLE_ENTRY, inspect);
            if (ambiguous) break;
        }
    } else {
        auto *duck_catalog = TryAsDuckCatalog(catalog);
        if (!duck_catalog) return false;
        duck_catalog->ScanSchemas([&](SchemaCatalogEntry &schema) {
            if (!ambiguous) schema.Scan(CatalogType::TABLE_ENTRY, inspect);
        });
    }
    return seen && !ambiguous;
}

struct IntraQueryTzdbMemoSlot {
    // Addresses and query identifiers can repeat after a database is reopened.
    weak_ptr<DatabaseInstance> owner;
    const ClientContext *ctx;
    const DuckTableEntry *dt;
    const DuckTransaction *dtx;
    transaction_t tx_id;
    transaction_t qid;
    uint64_t duck_rows;
    uint64_t reg_epoch;
    bool valid;
    bool has_handle;
    std::weak_ptr<TzdbTableHandle> handle;

    IntraQueryTzdbMemoSlot()
        : ctx(nullptr),
          dt(nullptr),
          dtx(nullptr),
          tx_id(0),
          qid(0),
          duck_rows(0ULL),
          reg_epoch(0ULL),
          valid(false),
          has_handle(false) {}
};

struct IntraQueryTzdbMemo {
    static const size_t kSlots = 4u;
    IntraQueryTzdbMemoSlot slots[kSlots];
    size_t next_slot;

    IntraQueryTzdbMemo() : next_slot(0u) {}
};

} // namespace

TzdbRegistry &TzdbRegistry::Instance() {
    static TzdbRegistry *inst = new TzdbRegistry();
    return *inst;
}

bool TzdbRegistry::IsTzdbDiscoveryEnabled(ClientContext *ctx) {
    (void)ctx;
    const char *env = std::getenv("TENZZA_STORAGE_FORMAT");
    if (env && env[0]) {
        const std::string val = ToLowerAscii(TrimAscii(std::string(env)));
        if (val == "duckdb") {
            return false;
        }
    }
    return true;
}

std::shared_ptr<TzdbTableHandle> TzdbRegistry::OpenOrGet(const std::string &tzdb_path,
                                                         std::string &err) {
    const std::string canon = CanonicalizePath(tzdb_path);
    uint64_t dev = 0ULL;
    uint64_t ino = 0ULL;
    uint64_t sz = 0ULL;
    int64_t msec = 0LL;
    int64_t mnsec = 0LL;
    if (!StatFileInfo(canon, dev, ino, sz, msec, mnsec)) {
        err = "tzdb file not found or not a regular file: " + tzdb_path;
        return std::shared_ptr<TzdbTableHandle>();
    }

    if (HasDeltaManifest(canon)) {
        return TzdbTableHandle::Open(canon, err);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        std::unordered_map<std::string, CachedHandleEntry>::const_iterator it = handles_.find(canon);
        if (it != handles_.end()) {
            const CachedHandleEntry &e = it->second;
            if (e.handle && e.dev == dev && e.ino == ino && e.size == sz &&
                e.mtime_sec == msec && e.mtime_nsec == mnsec) {
                return e.handle;
            }
        }
    }

    std::shared_ptr<TzdbTableHandle> opened = TzdbTableHandle::Open(canon, err);
    if (!opened) {
        return std::shared_ptr<TzdbTableHandle>();
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        CachedHandleEntry entry;
        entry.dev = dev;
        entry.ino = ino;
        entry.size = sz;
        entry.mtime_sec = msec;
        entry.mtime_nsec = mnsec;
        entry.handle = opened;
        handles_[canon] = entry;
    }
    return opened;
}

void TzdbRegistry::Invalidate(const std::string &tzdb_path) {
    ClearPointBlockCache();
    ClearColStatsSummaryCache();
    const std::string canon = CanonicalizePath(tzdb_path);
    std::string tz_dir;
    std::string tz_stem;
    SplitPathDirStem(canon, tz_dir, tz_stem);
    const std::string tz_stem_low = ToLowerAscii(tz_stem);

    std::lock_guard<std::mutex> lk(mu_);
    handles_.erase(canon);
    handles_.erase(tzdb_path);
    negative_table_cache_.clear();
    BumpTzdbRegistryEpoch();

    // Re-enable companion discovery only for DB/table invalidations matching this freshly written
    // `.tzdb` path (never un-invalidate unrelated mutated databases in the same directory).
    for (std::unordered_set<std::string>::iterator it = invalidated_tables_.begin();
         it != invalidated_tables_.end();) {
        const size_t sep = it->find('\x1f');
        bool match = false;
        if (sep != std::string::npos) {
            const std::string db_part = it->substr(0u, sep);
            const std::string tbl_part = it->substr(sep + 1u);
            std::string db_dir;
            std::string db_stem;
            SplitPathDirStem(db_part, db_dir, db_stem);
            const std::string db_stem_low = ToLowerAscii(db_stem);
            if (db_dir == tz_dir &&
                (canon == db_part + ".tzdb" || tz_stem_low == db_stem_low ||
                 tz_stem_low == tbl_part || tz_stem_low == db_stem_low + "." + tbl_part)) {
                match = true;
            }
        }
        if (match) {
            it = invalidated_tables_.erase(it);
        } else {
            ++it;
        }
    }
    for (std::unordered_set<std::string>::iterator it = invalidated_dbs_.begin();
         it != invalidated_dbs_.end();) {
        std::string db_dir;
        std::string db_stem;
        SplitPathDirStem(*it, db_dir, db_stem);
        const std::string db_stem_low = ToLowerAscii(db_stem);
        const bool match = (db_dir == tz_dir) &&
                           (canon == *it + ".tzdb" || tz_stem_low == db_stem_low ||
                            (tz_stem_low.size() > db_stem_low.size() + 1u &&
                             tz_stem_low.compare(0u, db_stem_low.size(), db_stem_low) == 0 &&
                             tz_stem_low[db_stem_low.size()] == '.'));
        if (match) {
            it = invalidated_dbs_.erase(it);
        } else {
            ++it;
        }
    }
}

void TzdbRegistry::InvalidateAll() {
    ClearPointBlockCache();
    ClearColStatsSummaryCache();
    std::lock_guard<std::mutex> lk(mu_);
    handles_.clear();
    discovered_table_paths_.clear();
    table_hashes_.clear();
    negative_table_cache_.clear();
    invalidated_tables_.clear();
    invalidated_dbs_.clear();
    BumpTzdbRegistryEpoch();
}

static std::string MakeTableCacheKey(const std::string &db_path, const std::string &table_name) {
    return CanonicalizePath(db_path) + "\x1f" + ToLowerAscii(table_name);
}

std::vector<uint64_t> TzdbRegistry::InvalidateTable(const std::string &db_path,
                                                    const std::string &table_name) {
    const std::string canon_db = CanonicalizePath(db_path);
    const std::string key = MakeTableCacheKey(db_path, table_name);
    std::vector<uint64_t> evicted_hashes;
    std::unordered_set<uint64_t> seen;
    auto push_hash = [&](uint64_t h) {
        if (h != 0ULL && seen.insert(h).second) {
            evicted_hashes.push_back(h);
        }
    };

    std::lock_guard<std::mutex> lk(mu_);
    std::unordered_map<std::string, uint64_t>::iterator hit = table_hashes_.find(key);
    if (hit != table_hashes_.end()) {
        push_hash(hit->second);
        table_hashes_.erase(hit);
    }
    std::unordered_map<std::string, std::string>::iterator dit = discovered_table_paths_.find(key);
    if (dit != discovered_table_paths_.end()) {
        std::unordered_map<std::string, CachedHandleEntry>::const_iterator ch =
            handles_.find(dit->second);
        if (ch != handles_.end() && ch->second.handle) {
            push_hash(ch->second.handle->table_hash());
        }
        discovered_table_paths_.erase(dit);
    }
    std::unordered_map<std::string, std::string>::iterator eit = explicit_table_paths_.find(key);
    if (eit != explicit_table_paths_.end()) {
        std::unordered_map<std::string, CachedHandleEntry>::const_iterator ch =
            handles_.find(eit->second);
        if (ch != handles_.end() && ch->second.handle) {
            push_hash(ch->second.handle->table_hash());
        }
        explicit_table_paths_.erase(eit);
    }
    negative_table_cache_.erase(key);
    if (!canon_db.empty() && db_path != ":memory:") {
        invalidated_tables_.insert(key);
    }
    ClearColStatsSummaryCache();
    BumpTzdbRegistryEpoch();
    return evicted_hashes;
}

std::vector<uint64_t> TzdbRegistry::InvalidateDatabase(const std::string &db_path) {
    const std::string canon_db = CanonicalizePath(db_path);
    std::vector<uint64_t> evicted_hashes;
    std::unordered_set<uint64_t> seen;
    auto push_hash = [&](uint64_t h) {
        if (h != 0ULL && seen.insert(h).second) {
            evicted_hashes.push_back(h);
        }
    };

    std::lock_guard<std::mutex> lk(mu_);
    if (canon_db.empty() || db_path == ":memory:") {
        for (std::unordered_map<std::string, uint64_t>::const_iterator it = table_hashes_.begin();
             it != table_hashes_.end(); ++it) {
            push_hash(it->second);
        }
        for (std::unordered_map<std::string, CachedHandleEntry>::const_iterator it =
                 handles_.begin();
             it != handles_.end(); ++it) {
            if (it->second.handle) {
                push_hash(it->second.handle->table_hash());
            }
        }
        table_hashes_.clear();
        discovered_table_paths_.clear();
        handles_.clear();
        negative_table_cache_.clear();
        ClearColStatsSummaryCache();
        BumpTzdbRegistryEpoch();
        return evicted_hashes;
    }

    const std::string prefix = canon_db + "\x1f";
    for (std::unordered_map<std::string, uint64_t>::iterator it = table_hashes_.begin();
         it != table_hashes_.end();) {
        if (it->first.compare(0u, prefix.size(), prefix) == 0) {
            push_hash(it->second);
            it = table_hashes_.erase(it);
        } else {
            ++it;
        }
    }
    for (std::unordered_map<std::string, std::string>::iterator it = discovered_table_paths_.begin();
         it != discovered_table_paths_.end();) {
        if (it->first.compare(0u, prefix.size(), prefix) == 0) {
            std::unordered_map<std::string, CachedHandleEntry>::const_iterator ch =
                handles_.find(it->second);
            if (ch != handles_.end() && ch->second.handle) {
                push_hash(ch->second.handle->table_hash());
            }
            it = discovered_table_paths_.erase(it);
        } else {
            ++it;
        }
    }
    for (std::unordered_map<std::string, std::string>::iterator it = explicit_table_paths_.begin();
         it != explicit_table_paths_.end();) {
        if (it->first.compare(0u, prefix.size(), prefix) == 0) {
            std::unordered_map<std::string, CachedHandleEntry>::const_iterator ch =
                handles_.find(it->second);
            if (ch != handles_.end() && ch->second.handle) {
                push_hash(ch->second.handle->table_hash());
            }
            it = explicit_table_paths_.erase(it);
        } else {
            ++it;
        }
    }
    for (std::unordered_set<std::string>::iterator it = negative_table_cache_.begin();
         it != negative_table_cache_.end();) {
        if (it->compare(0u, prefix.size(), prefix) == 0) {
            it = negative_table_cache_.erase(it);
        } else {
            ++it;
        }
    }
    invalidated_dbs_.insert(canon_db);
    ClearColStatsSummaryCache();
    BumpTzdbRegistryEpoch();
    return evicted_hashes;
}

void TzdbRegistry::RegisterTablePath(const std::string &db_path, const std::string &table_name,
                                     const std::string &tzdb_path) {
    const std::string canon_db = CanonicalizePath(db_path);
    const std::string key = canon_db + "\x1f" + ToLowerAscii(table_name);
    const std::string canon = CanonicalizePath(tzdb_path);
    std::lock_guard<std::mutex> lk(mu_);
    explicit_table_paths_[key] = canon;
    discovered_table_paths_.erase(key);
    negative_table_cache_.erase(key);
    invalidated_tables_.erase(key);
    if (!canon_db.empty()) {
        invalidated_dbs_.erase(canon_db);
    }
    BumpTzdbRegistryEpoch();
}

void TzdbRegistry::UnregisterTablePath(const std::string &db_path, const std::string &table_name) {
    const std::string key = MakeTableCacheKey(db_path, table_name);
    std::lock_guard<std::mutex> lk(mu_);
    explicit_table_paths_.erase(key);
    discovered_table_paths_.erase(key);
    table_hashes_.erase(key);
    negative_table_cache_.erase(key);
    BumpTzdbRegistryEpoch();
}

void TzdbRegistry::ClearNegativeCache() {
    std::lock_guard<std::mutex> lk(mu_);
    negative_table_cache_.clear();
    BumpTzdbRegistryEpoch();
}

std::shared_ptr<TzdbTableHandle> TzdbRegistry::FindForDuckTable(ClientContext &ctx,
                                                                DuckTableEntry &dt) {
    return FindForDuckTableImpl(&ctx, dt);
}

std::shared_ptr<TzdbTableHandle> TzdbRegistry::FindForDuckTable(DuckTableEntry &dt) {
    return FindForDuckTableImpl(nullptr, dt);
}

std::shared_ptr<TzdbTableHandle> TzdbRegistry::FindForDuckTableImpl(ClientContext *ctx,
                                                                    DuckTableEntry &dt) {
    if (dt.deleted || !IsTzdbDiscoveryEnabled(ctx)) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    DataTable &storage = dt.GetStorage();
    const uint64_t duck_rows = static_cast<uint64_t>(storage.GetTotalRows());

    // 1. Reject immediately if the active transaction has uncommitted LocalStorage rows, and
    //    check the strictly intra-query verification memo (expires automatically on next query_id
    //    or any registry invalidation) to avoid O(num_cols) repeated realpath/stat/schema checks
    //    during wide-projection optimizer statistics propagation.
    // The lookup and insert paths must share the same per-thread slots.
    thread_local IntraQueryTzdbMemo tl_memo;
    const DuckTransaction *dtx_ptr = nullptr;
    transaction_t dtx_id = 0;
    transaction_t active_qid = MAXIMUM_QUERY_ID;
    const uint64_t reg_epoch = g_tzdb_registry_epoch.load(std::memory_order_acquire);
    if (ctx != nullptr) {
        DuckTransaction &dtx = DuckTransaction::Get(*ctx, dt.catalog);
        if (LocalStorage::Get(dtx).Find(storage)) {
            return std::shared_ptr<TzdbTableHandle>();
        }
        dtx_ptr = &dtx;
        dtx_id = dtx.transaction_id;
        active_qid = dtx.active_query.load(std::memory_order_relaxed);
        if (active_qid != MAXIMUM_QUERY_ID) {
            for (size_t i = 0u; i < IntraQueryTzdbMemo::kSlots; ++i) {
                const IntraQueryTzdbMemoSlot &s = tl_memo.slots[i];
                if (s.valid && s.ctx == ctx && s.dt == &dt && s.dtx == dtx_ptr &&
                    s.tx_id == dtx_id && s.qid == active_qid && s.duck_rows == duck_rows &&
                    s.reg_epoch == reg_epoch && s.owner.lock().get() == ctx->db.get()) {
                    if (!s.has_handle) {
                        return std::shared_ptr<TzdbTableHandle>();
                    }
                    std::shared_ptr<TzdbTableHandle> h = s.handle.lock();
                    if (h) {
                        return h;
                    }
                    break;
                }
            }
        }
    }

    auto record_intra_query_memo = [&](const std::shared_ptr<TzdbTableHandle> &h)
        -> std::shared_ptr<TzdbTableHandle> {
        if (ctx != nullptr && dtx_ptr != nullptr && active_qid != MAXIMUM_QUERY_ID &&
            g_tzdb_registry_epoch.load(std::memory_order_acquire) == reg_epoch) {
            size_t slot_idx = tl_memo.next_slot;
            for (size_t i = 0u; i < IntraQueryTzdbMemo::kSlots; ++i) {
                const IntraQueryTzdbMemoSlot &s = tl_memo.slots[i];
                if (s.valid && s.ctx == ctx && s.dt == &dt && s.qid == active_qid) {
                    slot_idx = i;
                    break;
                }
            }
            if (slot_idx == tl_memo.next_slot) {
                tl_memo.next_slot = (tl_memo.next_slot + 1u) % IntraQueryTzdbMemo::kSlots;
            }
            IntraQueryTzdbMemoSlot &dst = tl_memo.slots[slot_idx];
            dst.owner = ctx->db;
            dst.ctx = ctx;
            dst.dt = &dt;
            dst.dtx = dtx_ptr;
            dst.tx_id = dtx_id;
            dst.qid = active_qid;
            dst.duck_rows = duck_rows;
            dst.reg_epoch = reg_epoch;
            dst.valid = true;
            dst.has_handle = static_cast<bool>(h);
            dst.handle = h;
        }
        return h;
    };

    auto &attached = dt.ParentCatalog().GetAttached();
    auto &manager = attached.GetStorageManager();
    const bool is_read_only = attached.IsReadOnly();
    const std::string db_path = manager.GetDBPath();
    const std::string canon_db = CanonicalizePath(db_path);
    const std::string table_name = dt.name;
    const std::string key = canon_db + "\x1f" + ToLowerAscii(table_name);
    // Strictly preserve read-only 0-row metadata stubs (e.g. shell.db + shell.tzdb).
    const bool is_ro_zero_stub = (is_read_only && duck_rows == 0ULL);

    // 2. Check in-process invalidation and cached path lookup under registry mutex.
    std::string known_path;
    bool explicitly_named = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_ro_zero_stub &&
            (invalidated_tables_.find(key) != invalidated_tables_.end() ||
             (!canon_db.empty() && invalidated_dbs_.find(canon_db) != invalidated_dbs_.end()))) {
            return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
        }
        if (negative_table_cache_.find(key) != negative_table_cache_.end()) {
            return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
        }
        std::unordered_map<std::string, std::string>::const_iterator eit =
            explicit_table_paths_.find(key);
        if (eit != explicit_table_paths_.end()) {
            known_path = eit->second;
            explicitly_named = true;
        } else {
            std::unordered_map<std::string, std::string>::const_iterator dit =
                discovered_table_paths_.find(key);
            if (dit != discovered_table_paths_.end()) {
                known_path = dit->second;
            }
        }
    }

    // 3. Reject non-stub tables when WAL or writable DuckDB storage has uncommitted/committed DML.
    const bool has_wal_mem = (!manager.InMemory() && manager.GetWALSize() > 0);
    bool wal_file_nonempty = false;
    if (!is_ro_zero_stub && !db_path.empty() && db_path != ":memory:") {
        uint64_t wdev = 0ULL, wino = 0ULL, wsz = 0ULL;
        int64_t wmsec = 0LL, wmnsec = 0LL;
        if (StatFileInfo(db_path + ".wal", wdev, wino, wsz, wmsec, wmnsec) && wsz > 0ULL) {
            wal_file_nonempty = true;
        }
    }
    if (!is_ro_zero_stub && (has_wal_mem || wal_file_nonempty)) {
        return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
    }
    if (!is_read_only && duck_rows > 0ULL) {
        if (!storage.IsMainTable() || !storage.IsRoot()) {
            return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
        }
        const vector<ColumnSegmentInfo> segs = storage.GetColumnSegmentInfo();
        for (size_t i = 0u; i < segs.size(); ++i) {
            if (segs[i].has_updates || !segs[i].persistent) {
                return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
            }
        }
        if (ctx != nullptr) {
            const vector<PartitionStatistics> pstats = storage.GetPartitionStats(*ctx);
            uint64_t part_rows = 0ULL;
            for (size_t i = 0u; i < pstats.size(); ++i) {
                if (pstats[i].count_type != CountType::COUNT_EXACT) {
                    return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
                }
                part_rows += static_cast<uint64_t>(pstats[i].count);
            }
            if (part_rows != duck_rows) {
                return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
            }
        }
    }

    auto is_companion_fresh = [&](const std::shared_ptr<TzdbTableHandle> &h) -> bool {
        if (!h || !h->MatchesDuckSchema(dt.GetColumns())) {
            return false;
        }
        if (!IsUniqueCompanionOwner(ctx, dt, *h, db_path, explicitly_named)) return false;
        // Strictly preserve 0-row metadata stubs (duck_rows == 0).
        if (duck_rows == 0ULL) {
            return true;
        }
        // For populated DuckDB tables (duck_rows > 0), fail closed if row counts diverge or if
        // the DuckDB file was modified after the companion `.tzdb` (catches same-row-count
        // UPDATE + CHECKPOINT across process restarts).
        if (duck_rows != h->total_rows()) {
            return false;
        }
        if (!db_path.empty() && db_path != ":memory:") {
            uint64_t ddev = 0ULL, dino = 0ULL, dsz = 0ULL;
            int64_t dmsec = 0LL, dmnsec = 0LL;
            if (StatFileInfo(db_path, ddev, dino, dsz, dmsec, dmnsec)) {
                const bool db_newer =
                    (dmsec > h->mtime_sec()) ||
                    (dmsec == h->mtime_sec() && dmnsec > h->mtime_nsec());
                if (db_newer) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!known_path.empty()) {
        std::shared_ptr<TzdbTableHandle> h;
        uint64_t dev = 0ULL, ino = 0ULL, sz = 0ULL;
        int64_t msec = 0LL, mnsec = 0LL;
        if (StatFileInfo(known_path, dev, ino, sz, msec, mnsec)) {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = handles_.find(known_path);
            if (it != handles_.end() && it->second.handle && it->second.dev == dev &&
                it->second.ino == ino && it->second.size == sz &&
                it->second.mtime_sec == msec && it->second.mtime_nsec == mnsec) {
                h = it->second.handle;
            }
        }
        if (!h) {
            std::string err;
            h = OpenOrGet(known_path, err);
        }
        if (is_companion_fresh(h)) {
            std::lock_guard<std::mutex> lk(mu_);
            table_hashes_[key] = h->table_hash();
            return record_intra_query_memo(h);
        }
        return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
    }

    // Companion discovery (100% general; zero hardcoded table names).
    std::vector<std::string> candidates;
    if (!db_path.empty() && db_path != ":memory:") {
        std::string db_dir;
        std::string db_stem;
        SplitPathDirStem(db_path, db_dir, db_stem);
        const std::string t_low = ToLowerAscii(table_name);

        candidates.push_back(db_dir + "/" + db_stem + "." + table_name + ".tzdb");
        if (t_low != table_name) {
            candidates.push_back(db_dir + "/" + db_stem + "." + t_low + ".tzdb");
        }
        candidates.push_back(db_dir + "/" + table_name + ".tzdb");
        if (t_low != table_name) {
            candidates.push_back(db_dir + "/" + t_low + ".tzdb");
        }
        candidates.push_back(db_path + ".tzdb");
        candidates.push_back(db_dir + "/" + db_stem + ".tzdb");
    }

    bool saw_stale_candidate = false;
    for (size_t i = 0; i < candidates.size(); ++i) {
        uint64_t dev = 0ULL, ino = 0ULL, sz = 0ULL;
        int64_t msec = 0LL, mnsec = 0LL;
        if (!StatFileInfo(candidates[i], dev, ino, sz, msec, mnsec)) {
            continue;
        }
        std::string err;
        std::shared_ptr<TzdbTableHandle> h = OpenOrGet(candidates[i], err);
        if (h && h->MatchesDuckSchema(dt.GetColumns())) {
            if (!is_companion_fresh(h)) {
                saw_stale_candidate = true;
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                discovered_table_paths_[key] = h->path();
                table_hashes_[key] = h->table_hash();
            }
            return record_intra_query_memo(h);
        }
    }

    if (!saw_stale_candidate) {
        std::lock_guard<std::mutex> lk(mu_);
        negative_table_cache_.insert(key);
    }
    return record_intra_query_memo(std::shared_ptr<TzdbTableHandle>());
}

uint32_t PreopenCompanionTzdbMetadata(ClientContext &ctx) {
    // Warm persistent I/O, decompression, and bounded point-read pools before Query 1
    // (zero table data read).
    (void)TzdbDecompPool();
    (void)TzdbIoPool();
    (void)TzdbPointReadPool();
    if (!TzdbRegistry::IsTzdbDiscoveryEnabled(&ctx)) {
        return 0u;
    }
    uint32_t opened = 0u;
    try {
        auto schemas = Catalog::GetAllSchemas(ctx);
        for (auto &schema_ref : schemas) {
            SchemaCatalogEntry &schema = schema_ref.get();
            if (schema.ParentCatalog().IsSystemCatalog() ||
                schema.ParentCatalog().IsTemporaryCatalog()) {
                continue;
            }
            // CatalogSet::Scan holds the table-set lock during its callback.
            // Resolve ownership only after the scan releases that lock.
            std::vector<DuckTableEntry *> tables;
            schema.Scan(ctx, CatalogType::TABLE_ENTRY, [&](CatalogEntry &entry) {
                if (entry.type != CatalogType::TABLE_ENTRY || entry.internal) return;
                if (auto *dt = TryAsDuckTableEntry(entry)) tables.push_back(dt);
            });
            for (auto *dt : tables) {
                if (TzdbRegistry::Instance().FindForDuckTable(ctx, *dt)) ++opened;
            }
        }
    } catch (...) {
        // Metadata pre-open is strictly best-effort; never fail catalog open.
    }
    return opened;
}

} // namespace tenzza
} // namespace duckdb
