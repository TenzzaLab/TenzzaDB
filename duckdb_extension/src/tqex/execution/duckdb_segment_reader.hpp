// SPDX-License-Identifier: Apache-2.0
// Isolated DuckDB 1.3.0 persistent segment reader for zero-copy compressed GPU uploads.
// Strict -std=c++11; zero patches to third_party/duckdb; fail-closed on unsupported encodings.
#pragma once

#ifdef TQEX_PACKED_VARCHAR_130

#include "runtime/table_cache_invalidation.hpp"
#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/bitpacking.hpp"
#include "duckdb/common/checksum.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/enums/compression_type.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/buffer/buffer_handle.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/storage/storage_info.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/compression/dict_fsst/common.hpp"
#include "duckdb/storage/string_uncompressed.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace duckdb {
namespace tqex {

// ============================================================================
// Common Helpers: Checkpointed Read-Only Guard & FSST Symbol Table Importer
// ============================================================================

inline bool IsReadOnlyCheckpointedTableForSegments(ClientContext &ctx, DuckTableEntry &dt) {
    return IsTableCleanForGpuResidentCache(ctx, dt);
}

// Self-contained, bounds-checked FSST symbol table importer (exact match to duckdb_fsst_import).
// Simultaneously populates:
//   - sym_out[256]:      little-endian symbol bytes
//   - len_out[256]:      byte length per symbol
//   - utf8_len_out[256]: (optional) count of non-continuation UTF-8 bytes ((b & 0xC0u) != 0x80u)
//   - has_nl_out[4]:     (optional) 256-bit mask with bit c set iff symbol c contains '\n'
// Returns serialized symbol-table byte length (>0) on success, or 0 if no symbol table / invalid.
inline size_t ImportFsstDecoder(const uint8_t *buf, size_t max_bytes,
                                uint64_t sym_out[256], uint8_t len_out[256],
                                uint8_t utf8_len_out[256] = nullptr,
                                uint64_t has_nl_out[4] = nullptr) {
    static const uint64_t kFsstVersion = 20190218ULL;
    if (!buf || max_bytes < 17u) {
        return 0u;
    }
    uint64_t version = 0;
    std::memcpy(&version, buf, 8u);
    if ((version >> 32u) != kFsstVersion) {
        return 0u;
    }
    const uint8_t zero_term = buf[8] & 1u;
    uint8_t len_histo[8];
    std::memcpy(len_histo, buf + 9, 8u);

    std::memset(sym_out, 0, 256u * sizeof(uint64_t));
    std::memset(len_out, 0, 256u);
    if (utf8_len_out) {
        std::memset(utf8_len_out, 0, 256u);
    }
    if (has_nl_out) {
        std::memset(has_nl_out, 0, 4u * sizeof(uint64_t));
    }

    // Code 0 represents NUL ('\0') when zero_term == 1 (1 byte, 1 UTF-8 codepoint, not '\n').
    // When zero_term == 0, code 0 is overwritten by the first decoded symbol below.
    len_out[0] = 1u;
    sym_out[0] = 0ULL;
    if (utf8_len_out) {
        utf8_len_out[0] = 1u;
    }

    uint32_t code = zero_term;
    if (zero_term) {
        if (len_histo[0] == 0u) {
            return 0u;
        }
        len_histo[0]--;
    }
    size_t pos = 17u;
    for (uint32_t l = 1u; l <= 8u; ++l) {
        const uint32_t count = len_histo[l & 7u];
        const uint8_t slen = static_cast<uint8_t>((l & 7u) + 1u);
        for (uint32_t i = 0; i < count; ++i, ++code) {
            if (code >= 255u || pos + slen > max_bytes) {
                return 0u;
            }
            len_out[code] = slen;
            uint64_t sym = 0;
            uint8_t u8_cnt = 0;
            bool has_nl = false;
            for (uint32_t j = 0; j < slen; ++j) {
                const uint8_t b = buf[pos++];
                sym |= static_cast<uint64_t>(b) << (j << 3u);
                if ((b & 0xC0u) != 0x80u) {
                    ++u8_cnt;
                }
                if (b == static_cast<uint8_t>('\n')) {
                    has_nl = true;
                }
            }
            sym_out[code] = sym;
            if (utf8_len_out) {
                utf8_len_out[code] = u8_cnt;
            }
            if (has_nl_out && has_nl) {
                has_nl_out[code >> 6u] |= (uint64_t(1) << (code & 63u));
            }
        }
    }
    return pos;
}

// ============================================================================
// Zero-Copy Read-Only Persistent File Block View (POSIX mmap, Fail-Closed)
// ============================================================================

class DirectReadOnlyFileView {
public:
    static inline bool IsEnabledByEnv() {
        const char *env = std::getenv("TQEX_DIRECT_FILE_VIEW");
        if (env && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        return true;
    }

    static inline bool IsVerifyAllBlocksEnabledByEnv() {
        const char *env = std::getenv("TQEX_DIRECT_VERIFY_ALL_BLOCKS");
        if (!env || env[0] == '\0') {
            return false;
        }
        char buf[8];
        size_t n = 0u;
        for (; env[n] != '\0' && n < sizeof(buf) - 1u; ++n) {
            const char c = env[n];
            buf[n] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
        }
        buf[n] = '\0';
        if (env[n] != '\0') {
            return false;
        }
        return std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 ||
               std::strcmp(buf, "yes") == 0 || std::strcmp(buf, "on") == 0;
    }

    ~DirectReadOnlyFileView() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (mapped_base_ && mapped_size_ > 0u) {
            ::munmap(const_cast<uint8_t *>(mapped_base_), mapped_size_);
            mapped_base_ = nullptr;
            mapped_size_ = 0u;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    // Issues asynchronous kernel page-cache prefetch for a single persistent segment range.
    inline void PrefetchBlockRange(block_id_t block_id, idx_t seg_off, idx_t seg_len) const {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#ifdef POSIX_FADV_WILLNEED
        if (fd_ < 0 || !mapped_base_ || probe_state_.load(std::memory_order_acquire) < 0) {
            return;
        }
        if (block_id < 0 || block_id >= MAXIMUM_BLOCK || block_alloc_size_ == 0ULL) {
            return;
        }
        static const uint64_t kBlockStart = static_cast<uint64_t>(Storage::FILE_HEADER_SIZE) * 3ULL;
        const uint64_t u_bid = static_cast<uint64_t>(block_id);
        if (u_bid > (std::numeric_limits<uint64_t>::max() - kBlockStart) / block_alloc_size_) {
            return;
        }
        const uint64_t block_file_off = kBlockStart + u_bid * block_alloc_size_;
        if (block_file_off >= file_size_ || block_alloc_size_ > file_size_ - block_file_off) {
            return;
        }
        const uint64_t off_in_block = block_header_size_ + static_cast<uint64_t>(seg_off);
        if (off_in_block >= block_alloc_size_) {
            return;
        }
        const uint64_t max_len = block_alloc_size_ - off_in_block;
        const uint64_t req_len =
            (seg_len > 0 && static_cast<uint64_t>(seg_len) < max_len)
                ? static_cast<uint64_t>(seg_len)
                : max_len;
        if (req_len == 0ULL) {
            return;
        }
        (void)::posix_fadvise(fd_, static_cast<off_t>(block_file_off + off_in_block),
                              static_cast<off_t>(req_len), POSIX_FADV_WILLNEED);
#else
        (void)block_id;
        (void)seg_off;
        (void)seg_len;
#endif
#else
        (void)block_id;
        (void)seg_off;
        (void)seg_len;
#endif
    }

    // Returns pointer to user block bytes (after the 8-byte checksum header) for persistent
    // `block_id`, or nullptr if ineligible, out of bounds, or checksum/layout probe fails.
    // Callers MUST fall back transparently to DuckDB's BufferManager::Pin(seg->block) on nullptr.
    inline const uint8_t *GetBlockDataPtr(block_id_t block_id) const {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        const int st = probe_state_.load(std::memory_order_acquire);
        if (st < 0 || !mapped_base_) {
            return nullptr;
        }
        if (block_id < 0 || block_id >= MAXIMUM_BLOCK) {
            return nullptr;
        }
        static const uint64_t kBlockStart = static_cast<uint64_t>(Storage::FILE_HEADER_SIZE) * 3ULL;
        const uint64_t u_bid = static_cast<uint64_t>(block_id);
        if (block_alloc_size_ == 0ULL ||
            u_bid > (std::numeric_limits<uint64_t>::max() - kBlockStart) / block_alloc_size_) {
            return nullptr;
        }
        const uint64_t file_off = kBlockStart + u_bid * block_alloc_size_;
        if (file_off > file_size_ || block_alloc_size_ > file_size_ - file_off) {
            return nullptr;
        }
        const uint8_t *block_ptr = mapped_base_ + static_cast<size_t>(file_off);
        if (st == 0) {
            if (!VerifyFirstBlock(block_ptr)) {
                return nullptr;
            }
        } else if (IsVerifyAllBlocksEnabledByEnv()) {
            if (!VerifyBlockChecksumLockFree(block_ptr)) {
                probe_state_.store(-1, std::memory_order_release);
                return nullptr;
            }
        }
        return block_ptr + static_cast<size_t>(block_header_size_);
#else
        (void)block_id;
        return nullptr;
#endif
    }

    inline bool IsIneligible() const {
        return probe_state_.load(std::memory_order_acquire) < 0 || mapped_base_ == nullptr;
    }

    // Prefaults mapped segment pages on worker threads so downstream single-threaded
    // pinned staging memcpy avoids serial minor page faults (parallel per-VMA faults on Linux).
    static inline void PrefaultRange(const uint8_t *ptr, size_t len) {
        if (!ptr || len < 8192u) {
            return;
        }
        uint64_t acc = 0u;
        for (size_t off = 4096u; off < len; off += 4096u) {
            acc += ptr[off];
        }
        acc += ptr[len - 1u];
        volatile uint8_t sink = static_cast<uint8_t>(acc);
        (void)sink;
    }

    // Process-cached POSIX mmap acquisition for read-only checkpointed local
    // SingleFileStorageManager files. Fails closed (returns nullptr) on any mismatch or error.
    static inline std::shared_ptr<DirectReadOnlyFileView> AcquireForAttached(
        AttachedDatabase &attached, BlockManager **expected_bm_out = nullptr) {
        if (expected_bm_out) {
            *expected_bm_out = nullptr;
        }
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (!IsEnabledByEnv()) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        if (!attached.IsReadOnly()) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        StorageManager &manager = attached.GetStorageManager();
        if (!dynamic_cast<SingleFileStorageManager *>(&manager) || !manager.IsLoaded() ||
            manager.InMemory() || manager.GetWALSize() != 0) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        BlockManager &bm = manager.GetBlockManager();
        if (bm.InMemory() || bm.IsRemote()) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        const uint64_t alloc_size = static_cast<uint64_t>(bm.GetBlockAllocSize());
        const uint64_t hdr_size = static_cast<uint64_t>(bm.GetBlockHeaderSize());
        const uint64_t blk_size = static_cast<uint64_t>(bm.GetBlockSize());
        if (hdr_size != sizeof(uint64_t) || alloc_size <= hdr_size ||
            blk_size != alloc_size - hdr_size) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        const std::string db_path = manager.GetDBPath();
        if (db_path.empty()) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }

        struct stat st;
        if (::stat(db_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);
        static const uint64_t kBlockStart = static_cast<uint64_t>(Storage::FILE_HEADER_SIZE) * 3ULL;
        if (file_size < kBlockStart + alloc_size ||
            file_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }

        CacheKey key;
        key.dev = static_cast<uint64_t>(st.st_dev);
        key.ino = static_cast<uint64_t>(st.st_ino);
        key.size = file_size;
        ExtractMtime(st, key.mtime_sec, key.mtime_nsec);
        key.block_alloc_size = alloc_size;
        key.block_header_size = hdr_size;

        Cache &cache = GetCache();
        {
            std::lock_guard<std::mutex> lk(cache.mu);
            for (size_t i = 0; i < cache.entries.size(); ++i) {
                if (cache.entries[i].key == key) {
                    if (cache.entries[i].ineligible ||
                        (cache.entries[i].view && cache.entries[i].view->IsIneligible())) {
                        cache.entries[i].ineligible = true;
                        cache.entries[i].view.reset();
                        return std::shared_ptr<DirectReadOnlyFileView>();
                    }
                    if (expected_bm_out) {
                        *expected_bm_out = &bm;
                    }
                    return cache.entries[i].view;
                }
            }
        }

        int open_flags = O_RDONLY;
#ifdef O_CLOEXEC
        open_flags |= O_CLOEXEC;
#endif
        const int fd = ::open(db_path.c_str(), open_flags);
        if (fd < 0) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        struct stat fst;
        if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_size <= 0) {
            ::close(fd);
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        CacheKey fkey;
        fkey.dev = static_cast<uint64_t>(fst.st_dev);
        fkey.ino = static_cast<uint64_t>(fst.st_ino);
        fkey.size = static_cast<uint64_t>(fst.st_size);
        ExtractMtime(fst, fkey.mtime_sec, fkey.mtime_nsec);
        fkey.block_alloc_size = alloc_size;
        fkey.block_header_size = hdr_size;
        if (!(fkey == key)) {
            ::close(fd);
            return std::shared_ptr<DirectReadOnlyFileView>();
        }

        const size_t map_len = static_cast<size_t>(file_size);
        void *mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
        if (mapped == MAP_FAILED || !mapped) {
            ::close(fd);
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
#ifdef POSIX_FADV_RANDOM
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
#ifdef MADV_RANDOM
        (void)::madvise(mapped, map_len, MADV_RANDOM);
#endif

        const uint8_t *base = static_cast<const uint8_t *>(mapped);
        // Header magic and unencrypted guard: DuckDB main header has "DUCK" at offset 8,
        // 8B version_number at offset 12, and 8B flags[0] at offset 20.
        static const char kMagic[4] = {'D', 'U', 'C', 'K'};
        const size_t magic_off = static_cast<size_t>(MainHeader::MAGIC_BYTE_OFFSET);
        if (map_len < magic_off + 20u || std::memcmp(base + magic_off, kMagic, 4u) != 0) {
            ::munmap(mapped, map_len);
            ::close(fd);
            MarkIneligible(cache, key);
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        uint64_t flag0 = 0;
        std::memcpy(&flag0, base + magic_off + 12u, sizeof(uint64_t));
        if (flag0 == MainHeader::ENCRYPTED_DATABASE_FLAG) {
            ::munmap(mapped, map_len);
            ::close(fd);
            MarkIneligible(cache, key);
            return std::shared_ptr<DirectReadOnlyFileView>();
        }

        std::shared_ptr<DirectReadOnlyFileView> created(new DirectReadOnlyFileView(
            base, map_len, file_size, alloc_size, hdr_size, blk_size, fd));

        std::lock_guard<std::mutex> lk(cache.mu);
        for (size_t i = 0; i < cache.entries.size(); ++i) {
            if (cache.entries[i].key == key) {
                if (cache.entries[i].ineligible ||
                    (cache.entries[i].view && cache.entries[i].view->IsIneligible())) {
                    cache.entries[i].ineligible = true;
                    cache.entries[i].view.reset();
                    return std::shared_ptr<DirectReadOnlyFileView>();
                }
                if (expected_bm_out) {
                    *expected_bm_out = &bm;
                }
                return cache.entries[i].view;
            }
        }
        static const size_t kMaxCachedFiles = 16u;
        if (cache.entries.size() >= kMaxCachedFiles) {
            cache.entries.pop_front();
        }
        CacheEntry ent;
        ent.key = key;
        ent.view = created;
        ent.ineligible = false;
        cache.entries.push_back(std::move(ent));
        if (expected_bm_out) {
            *expected_bm_out = &bm;
        }
        return created;
#else
        (void)attached;
        return std::shared_ptr<DirectReadOnlyFileView>();
#endif
    }

private:
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    struct CacheKey {
        uint64_t dev;
        uint64_t ino;
        uint64_t size;
        int64_t mtime_sec;
        int64_t mtime_nsec;
        uint64_t block_alloc_size;
        uint64_t block_header_size;

        bool operator==(const CacheKey &o) const {
            return dev == o.dev && ino == o.ino && size == o.size && mtime_sec == o.mtime_sec &&
                   mtime_nsec == o.mtime_nsec && block_alloc_size == o.block_alloc_size &&
                   block_header_size == o.block_header_size;
        }
    };

    struct CacheEntry {
        CacheKey key;
        std::shared_ptr<DirectReadOnlyFileView> view;
        bool ineligible;
    };

    struct Cache {
        std::mutex mu;
        std::deque<CacheEntry> entries;
    };

    static inline Cache &GetCache() {
        // Immortal singleton avoids static teardown races while in-flight scans unwind.
        static Cache *inst = new Cache();
        return *inst;
    }

    static inline void MarkIneligible(Cache &cache, const CacheKey &key) {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (size_t i = 0; i < cache.entries.size(); ++i) {
            if (cache.entries[i].key == key) {
                cache.entries[i].ineligible = true;
                cache.entries[i].view.reset();
                return;
            }
        }
        static const size_t kMaxCachedFiles = 16u;
        if (cache.entries.size() >= kMaxCachedFiles) {
            cache.entries.pop_front();
        }
        CacheEntry ent;
        ent.key = key;
        ent.ineligible = true;
        cache.entries.push_back(std::move(ent));
    }

    static inline void ExtractMtime(const struct stat &st, int64_t &sec_out, int64_t &nsec_out) {
#if defined(__linux__)
        sec_out = static_cast<int64_t>(st.st_mtim.tv_sec);
        nsec_out = static_cast<int64_t>(st.st_mtim.tv_nsec);
#elif defined(__APPLE__)
        sec_out = static_cast<int64_t>(st.st_mtimespec.tv_sec);
        nsec_out = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
        sec_out = static_cast<int64_t>(st.st_mtime);
        nsec_out = 0;
#endif
    }

    inline bool VerifyBlockChecksumLockFree(const uint8_t *block_ptr) const {
        if (!block_ptr || block_header_size_ != sizeof(uint64_t) || block_size_ == 0ULL ||
            block_alloc_size_ <= block_header_size_ ||
            block_alloc_size_ - block_header_size_ != block_size_) {
            return false;
        }
        uint64_t stored_checksum = 0;
        std::memcpy(&stored_checksum, block_ptr, sizeof(uint64_t));
        const uint64_t computed_checksum = Checksum(
            const_cast<uint8_t *>(block_ptr + static_cast<size_t>(block_header_size_)),
            static_cast<size_t>(block_size_));
        return stored_checksum == computed_checksum;
    }

    bool VerifyFirstBlock(const uint8_t *block_ptr) const {
        {
            std::lock_guard<std::mutex> lk(probe_mu_);
            const int cur = probe_state_.load(std::memory_order_relaxed);
            if (cur == 0) {
                const bool ok = VerifyBlockChecksumLockFree(block_ptr);
                probe_state_.store(ok ? 1 : -1, std::memory_order_release);
                return ok;
            }
            if (cur < 0) {
                return false;
            }
        }
        if (IsVerifyAllBlocksEnabledByEnv() && !VerifyBlockChecksumLockFree(block_ptr)) {
            probe_state_.store(-1, std::memory_order_release);
            return false;
        }
        return true;
    }
#endif

    DirectReadOnlyFileView(const uint8_t *base, size_t map_len, uint64_t file_size,
                           uint64_t alloc_size, uint64_t hdr_size, uint64_t blk_size,
                           int fd = -1)
        : mapped_base_(base),
          mapped_size_(map_len),
          file_size_(file_size),
          block_alloc_size_(alloc_size),
          block_header_size_(hdr_size),
          block_size_(blk_size),
          fd_(fd),
          probe_state_(0) {}

    DirectReadOnlyFileView(const DirectReadOnlyFileView &) = delete;
    DirectReadOnlyFileView &operator=(const DirectReadOnlyFileView &) = delete;

    const uint8_t *mapped_base_;
    size_t mapped_size_;
    uint64_t file_size_;
    uint64_t block_alloc_size_;
    uint64_t block_header_size_;
    uint64_t block_size_;
    int fd_;
    mutable std::atomic<int> probe_state_;
    mutable std::mutex probe_mu_;
};

namespace detail {
inline void PrefetchColumnScanSegments(const ColumnScanState &col_scan,
                                       const DirectReadOnlyFileView *direct_view,
                                       const BlockManager *direct_bm) {
    if (!direct_view || !direct_bm || !col_scan.current) {
        return;
    }
    for (ColumnSegment *seg = col_scan.current; seg;
         seg = col_scan.segment_tree ? col_scan.segment_tree->GetNextSegment(seg) : nullptr) {
        if (seg->segment_type == ColumnSegmentType::PERSISTENT && seg->block &&
            &seg->GetBlockManager() == direct_bm) {
            direct_view->PrefetchBlockRange(seg->GetBlockId(), seg->GetBlockOffset(),
                                            seg->SegmentSize());
        }
    }
}
} // namespace detail

// ============================================================================
// Buffer Pin & Owned Auxiliary Buffer Holder (Pointer-Stable Across Appends)
// ============================================================================

struct SegmentPinOwner {
    std::shared_ptr<DirectReadOnlyFileView> direct_view;
    BlockManager *direct_block_manager;
    bool direct_view_resolved;
    bool rg_already_prefetched;
    std::deque<BufferHandle> pins;
    std::deque<std::vector<uint64_t> > owned_valid_words;
    std::deque<std::vector<uint32_t> > owned_u32_bufs;

    SegmentPinOwner()
        : direct_view(),
          direct_block_manager(nullptr),
          direct_view_resolved(false),
          rg_already_prefetched(false) {}

    void Clear() {
        owned_u32_bufs.clear();
        owned_valid_words.clear();
        if (!pins.empty()) {
            pins.clear();
        }
        direct_view.reset();
        direct_block_manager = nullptr;
        direct_view_resolved = false;
        rg_already_prefetched = false;
    }

    // Transfers ownership of all pins and owned buffers while preserving raw data pointers.
    void AppendFrom(SegmentPinOwner &src) {
        if (!direct_view && src.direct_view) {
            direct_view = src.direct_view;
            direct_block_manager = src.direct_block_manager;
            direct_view_resolved = true;
        }
        if (!src.pins.empty()) {
            for (size_t i = 0; i < src.pins.size(); ++i) {
                pins.push_back(std::move(src.pins[i]));
            }
            src.pins.clear();
        }
        if (!src.owned_valid_words.empty()) {
            for (size_t i = 0; i < src.owned_valid_words.size(); ++i) {
                owned_valid_words.push_back(std::move(src.owned_valid_words[i]));
            }
            src.owned_valid_words.clear();
        }
        if (!src.owned_u32_bufs.empty()) {
            for (size_t i = 0; i < src.owned_u32_bufs.size(); ++i) {
                owned_u32_bufs.push_back(std::move(src.owned_u32_bufs[i]));
            }
            src.owned_u32_bufs.clear();
        }
        src.direct_view.reset();
        src.direct_block_manager = nullptr;
        src.direct_view_resolved = false;
    }
};

inline void AttachDirectReadOnlyFileView(AttachedDatabase &attached, SegmentPinOwner &owner) {
    owner.direct_view_resolved = true;
    owner.direct_block_manager = nullptr;
    owner.direct_view =
        DirectReadOnlyFileView::AcquireForAttached(attached, &owner.direct_block_manager);
}

inline bool CanUseDirectReadOnlyFileView(DuckTableEntry &dt) {
    BlockManager *bm = nullptr;
    std::shared_ptr<DirectReadOnlyFileView> view =
        DirectReadOnlyFileView::AcquireForAttached(dt.ParentCatalog().GetAttached(), &bm);
    return view != nullptr && bm != nullptr && !view->IsIneligible();
}

// ============================================================================
// Per-Segment Validity Reader (ValiditySegmentView)
// ============================================================================

struct ValiditySegmentView {
    uint8_t valid_kind;             // tqex_gpu_store::TqexValidityKind
    uint32_t valid_bytes;           // byte length of valid_bits_ptr (when TQEX_VALID_BITMASK)
    const uint64_t *valid_bits_ptr; // LSB-first packed uint64_t words (1 = valid, 0 = NULL)
    bool has_null;                  // true iff valid_kind != TQEX_VALID_ALL_VALID

    ValiditySegmentView()
        : valid_kind(static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID)),
          valid_bytes(0u),
          valid_bits_ptr(nullptr),
          has_null(false) {}

    inline bool RowIsValid(idx_t rel_row) const {
        if (valid_kind == static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID)) {
            return true;
        }
        if (valid_kind == static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_NULL)) {
            return false;
        }
        if (!valid_bits_ptr) {
            return false;
        }
        return ((valid_bits_ptr[rel_row >> 6u] >> (rel_row & 63u)) & uint64_t(1)) != 0u;
    }
};

namespace detail {

struct ResolvedSegmentBlock {
    const uint8_t *block_data;
    BufferHandle pin;
    bool used_direct;

    ResolvedSegmentBlock() : block_data(nullptr), pin(), used_direct(false) {}

    inline void CommitTo(SegmentPinOwner &owner) {
        if (!used_direct && pin.IsValid()) {
            owner.pins.push_back(std::move(pin));
        }
    }
};

inline bool ResolveSegmentBlockData(ColumnSegment *seg, SegmentPinOwner &owner,
                                    ResolvedSegmentBlock &out) {
    out.block_data = nullptr;
    out.used_direct = false;
    if (!seg || !seg->block || seg->segment_type != ColumnSegmentType::PERSISTENT) {
        return false;
    }
    if (owner.direct_view && owner.direct_block_manager == &seg->GetBlockManager()) {
        const block_id_t bid = seg->block->BlockId();
        if (bid == seg->GetBlockId()) {
            const uint8_t *direct_ptr = owner.direct_view->GetBlockDataPtr(bid);
            if (direct_ptr) {
                out.block_data = direct_ptr;
                out.used_direct = true;
                return true;
            }
        }
    }
    out.pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
    if (!out.pin.IsValid()) {
        return false;
    }
    out.block_data = out.pin.Ptr();
    out.used_direct = false;
    return out.block_data != nullptr;
}

inline void SetBitRange(uint64_t *dst, idx_t dst_bit0, idx_t nbits) {
    idx_t pos = dst_bit0;
    idx_t rem = nbits;
    while (rem > 0) {
        const idx_t w = pos >> 6u;
        const unsigned bit = static_cast<unsigned>(pos & 63u);
        const unsigned take =
            static_cast<unsigned>(std::min<idx_t>(rem, static_cast<idx_t>(64u - bit)));
        const uint64_t mask =
            (take == 64u) ? ~uint64_t(0) : (((uint64_t(1) << take) - uint64_t(1)) << bit);
        dst[w] |= mask;
        pos += take;
        rem -= take;
    }
}

inline void CopyBitRange(uint64_t *dst, idx_t dst_bit0, const uint8_t *src_bytes,
                         idx_t src_byte_len, idx_t src_bit0, idx_t nbits) {
    idx_t dpos = dst_bit0;
    idx_t spos = src_bit0;
    idx_t rem = nbits;
    while (rem > 0) {
        const idx_t sw = spos >> 6u;
        const unsigned sbit = static_cast<unsigned>(spos & 63u);
        const idx_t dw = dpos >> 6u;
        const unsigned dbit = static_cast<unsigned>(dpos & 63u);
        const unsigned s_avail = 64u - sbit;
        const unsigned d_avail = 64u - dbit;
        unsigned take = (s_avail < d_avail) ? s_avail : d_avail;
        if (rem < static_cast<idx_t>(take)) {
            take = static_cast<unsigned>(rem);
        }
        uint64_t sword = 0;
        const idx_t byte_off = sw * sizeof(uint64_t);
        const size_t copy_n = static_cast<size_t>(
            std::min<idx_t>(sizeof(uint64_t), src_byte_len > byte_off ? src_byte_len - byte_off : 0));
        if (copy_n > 0) {
            std::memcpy(&sword, src_bytes + byte_off, copy_n);
        }
        const uint64_t bits =
            (take == 64u) ? sword : ((sword >> sbit) & ((uint64_t(1) << take) - uint64_t(1)));
        dst[dw] |= (bits << dbit);
        dpos += take;
        spos += take;
        rem -= take;
    }
}

inline bool CheckBitmapAllOneOrZero(const std::vector<uint64_t> &words, idx_t bit_count,
                                    bool &all_one_out, bool &all_zero_out) {
    all_one_out = true;
    all_zero_out = true;
    if (bit_count == 0) {
        return true;
    }
    const idx_t full_words = bit_count >> 6u;
    for (idx_t w = 0; w < full_words; ++w) {
        const uint64_t v = words[static_cast<size_t>(w)];
        if (v != ~uint64_t(0)) {
            all_one_out = false;
        }
        if (v != uint64_t(0)) {
            all_zero_out = false;
        }
        if (!all_one_out && !all_zero_out) {
            return true;
        }
    }
    const unsigned tail_bits = static_cast<unsigned>(bit_count & 63u);
    if (tail_bits > 0u) {
        const uint64_t tail_mask = (uint64_t(1) << tail_bits) - uint64_t(1);
        const uint64_t v = words[static_cast<size_t>(full_words)] & tail_mask;
        if (v != tail_mask) {
            all_one_out = false;
        }
        if (v != uint64_t(0)) {
            all_zero_out = false;
        }
    }
    return true;
}

template <class T>
struct FixedPhysicalTypeTrait;

template <>
struct FixedPhysicalTypeTrait<int8_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::INT8; }
    static inline uint8_t Width() { return 1u; }
    static inline uint8_t IsSigned() { return 1u; }
    static inline int64_t ToInt64BitCast(int8_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(int8_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<int16_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::INT16; }
    static inline uint8_t Width() { return 2u; }
    static inline uint8_t IsSigned() { return 1u; }
    static inline int64_t ToInt64BitCast(int16_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(int16_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<int32_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::INT32; }
    static inline uint8_t Width() { return 4u; }
    static inline uint8_t IsSigned() { return 1u; }
    static inline int64_t ToInt64BitCast(int32_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(int32_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<int64_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::INT64; }
    static inline uint8_t Width() { return 8u; }
    static inline uint8_t IsSigned() { return 1u; }
    static inline int64_t ToInt64BitCast(int64_t v) { return v; }
    static inline bool ToInt64Ordered(int64_t v, int64_t &out) {
        out = v;
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<uint8_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::UINT8; }
    static inline uint8_t Width() { return 1u; }
    static inline uint8_t IsSigned() { return 0u; }
    static inline int64_t ToInt64BitCast(uint8_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(uint8_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<uint16_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::UINT16; }
    static inline uint8_t Width() { return 2u; }
    static inline uint8_t IsSigned() { return 0u; }
    static inline int64_t ToInt64BitCast(uint16_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(uint16_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<uint32_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::UINT32; }
    static inline uint8_t Width() { return 4u; }
    static inline uint8_t IsSigned() { return 0u; }
    static inline int64_t ToInt64BitCast(uint32_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(uint32_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<uint64_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::UINT64; }
    static inline uint8_t Width() { return 8u; }
    static inline uint8_t IsSigned() { return 0u; }
    static inline int64_t ToInt64BitCast(uint64_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(uint64_t v, int64_t &out) {
        if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(v);
        return true;
    }
};

} // namespace detail

// Resolves a DuckDB LogicalType to fixed integer width (1, 2, 4, 8) and signedness (1 or 0).
// Returns false for unsupported types (FLOAT/DOUBLE/HUGEINT/BOOLEAN/VARCHAR/nested).
inline bool ResolveFixedLogicalType(const LogicalType &type, uint8_t &src_width_out,
                                    uint8_t &is_signed_out) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
        src_width_out = 1u;
        is_signed_out = 1u;
        return true;
    case LogicalTypeId::SMALLINT:
        src_width_out = 2u;
        is_signed_out = 1u;
        return true;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        src_width_out = 4u;
        is_signed_out = 1u;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIME:
        src_width_out = 8u;
        is_signed_out = 1u;
        return true;
    case LogicalTypeId::UTINYINT:
        src_width_out = 1u;
        is_signed_out = 0u;
        return true;
    case LogicalTypeId::USMALLINT:
        src_width_out = 2u;
        is_signed_out = 0u;
        return true;
    case LogicalTypeId::UINTEGER:
        src_width_out = 4u;
        is_signed_out = 0u;
        return true;
    case LogicalTypeId::UBIGINT:
        src_width_out = 8u;
        is_signed_out = 0u;
        return true;
    case LogicalTypeId::DECIMAL:
        switch (type.InternalType()) {
        case PhysicalType::INT16:
            src_width_out = 2u;
            is_signed_out = 1u;
            return true;
        case PhysicalType::INT32:
            src_width_out = 4u;
            is_signed_out = 1u;
            return true;
        case PhysicalType::INT64:
            src_width_out = 8u;
            is_signed_out = 1u;
            return true;
        default:
            return false;
        }
    default:
        return false;
    }
}

// Reads per-segment validity metadata for `[data_seg->start, data_seg->start + data_seg->count)`.
// - Fast path: !CanHaveNull() -> TQEX_VALID_ALL_VALID (0 pins, 0 bytes).
// - Walks col_scan.child_states[0] validity segments covering the data segment:
//   * COMPRESSION_CONSTANT     -> ALL_VALID or ALL_NULL
//   * COMPRESSION_UNCOMPRESSED -> zero-copy bounds-checked uint64_t bitmap (or exact bit-sliced
//                                 copy when crossing validity segment / 64-bit word boundaries)
//   * COMPRESSION_ROARING or transient validity -> fail closed (returns false).
inline bool ReadValiditySegmentView(ColumnSegment *data_seg, const BaseStatistics *rg_stats,
                                    ColumnScanState &col_scan, SegmentPinOwner &owner,
                                    ValiditySegmentView &out,
                                    bool allow_empty_validity = false) {
    out = ValiditySegmentView();
    if (!data_seg) {
        return false;
    }
    const idx_t seg_start = data_seg->start;
    const idx_t seg_count = data_seg->count.load();
    if (seg_count == 0) {
        return true;
    }
    if (rg_stats != nullptr && !rg_stats->CanHaveNull()) {
        out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID);
        out.valid_bytes = 0u;
        out.valid_bits_ptr = nullptr;
        out.has_null = false;
        return true;
    }

    if (col_scan.child_states.empty()) {
        return false;
    }
    ColumnScanState &vs = col_scan.child_states[0];
    ColumnSegment *vseg = nullptr;
    if (vs.current && vs.current->start <= seg_start) {
        vseg = vs.current;
    } else if (vs.segment_tree) {
        vseg = vs.segment_tree->GetRootSegment();
    } else {
        vseg = vs.current;
    }
    while (vseg && vseg->start + vseg->count.load() <= seg_start) {
        vseg = vs.segment_tree ? vs.segment_tree->GetNextSegment(vseg) : nullptr;
    }
    if (!vseg || vseg->start > seg_start) {
        return false;
    }

    const idx_t seg_end = seg_start + seg_count;
    std::vector<ColumnSegment *> overlap;
    idx_t covered = seg_start;
    while (covered < seg_end) {
        if (!vseg) {
            return false;
        }
        const idx_t vstart = vseg->start;
        const idx_t vcount = vseg->count.load();
        if (vcount == 0) {
            vseg = vs.segment_tree ? vs.segment_tree->GetNextSegment(vseg) : nullptr;
            continue;
        }
        if (vstart > covered) {
            return false;
        }
        if (vseg->segment_type != ColumnSegmentType::PERSISTENT) {
            return false;
        }
        const CompressionType vct = vseg->GetCompressionFunction().type;
        if (vct != CompressionType::COMPRESSION_CONSTANT &&
            vct != CompressionType::COMPRESSION_UNCOMPRESSED &&
            !(allow_empty_validity && vct == CompressionType::COMPRESSION_EMPTY)) {
            // Fail closed on COMPRESSION_ROARING or any other validity encoding.
            return false;
        }
        if (vct == CompressionType::COMPRESSION_UNCOMPRESSED) {
            if (!vseg->block) {
                return false;
            }
            const idx_t voff = vseg->GetBlockOffset();
            const idx_t vblk_sz = vseg->GetBlockManager().GetBlockSize();
            if (voff >= vblk_sz) {
                return false;
            }
            const idx_t vseg_sz = std::min<idx_t>(vseg->SegmentSize(), vblk_sz - voff);
            const idx_t req_words = (vcount + 63u) / 64u;
            if (req_words > vseg_sz / sizeof(uint64_t)) {
                return false;
            }
        }
        overlap.push_back(vseg);
        covered = std::min<idx_t>(seg_end, vstart + vcount);
        if (covered < seg_end) {
            vseg = vs.segment_tree ? vs.segment_tree->GetNextSegment(vseg) : nullptr;
        }
    }
    if (overlap.empty()) {
        return false;
    }

    // Check uniform constant / inline-encoded (COMPRESSION_EMPTY) validity across all segments.
    bool all_const_or_empty = true;
    bool any_const_valid = false;
    bool any_const_null = false;
    bool any_empty = false;
    for (size_t i = 0; i < overlap.size(); ++i) {
        const CompressionType oct = overlap[i]->GetCompressionFunction().type;
        if (oct == CompressionType::COMPRESSION_EMPTY && allow_empty_validity) {
            any_empty = true;
            continue;
        }
        if (oct != CompressionType::COMPRESSION_CONSTANT) {
            all_const_or_empty = false;
            break;
        }
        if (overlap[i]->stats.statistics.CanHaveNull()) {
            any_const_null = true;
        } else {
            any_const_valid = true;
        }
    }
    if (all_const_or_empty) {
        if (any_empty && !any_const_null) {
            // Nulls are encoded inline by the data segment (e.g. DICT_FSST code 0 = NULL).
            out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID);
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.has_null = data_seg->stats.statistics.CanHaveNull();
            return true;
        }
        if (!any_const_null) {
            out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID);
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.has_null = false;
            return true;
        }
        if (!any_const_valid && !any_empty) {
            out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_NULL);
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.has_null = true;
            return true;
        }
    }
    if (any_empty) {
        // Mixed COMPRESSION_EMPTY with non-constant/all-null segments: fail closed cleanly.
        return false;
    }

    const idx_t out_words = (seg_count + 63u) / 64u;
    const idx_t out_bytes = out_words * sizeof(uint64_t);
    if (out_bytes > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    // Zero-copy fast path: single aligned COMPRESSION_UNCOMPRESSED validity segment.
    if (overlap.size() == 1u &&
        overlap[0]->GetCompressionFunction().type == CompressionType::COMPRESSION_UNCOMPRESSED) {
        ColumnSegment *s = overlap[0];
        const idx_t bit_off = seg_start - s->start;
        if ((bit_off & 63u) == 0u) {
            detail::ResolvedSegmentBlock blk;
            if (!detail::ResolveSegmentBlockData(s, owner, blk)) {
                return false;
            }
            const idx_t voff = s->GetBlockOffset();
            const idx_t vblk_sz = s->GetBlockManager().GetBlockSize();
            const idx_t vseg_sz = std::min<idx_t>(s->SegmentSize(), vblk_sz - voff);
            const idx_t byte_off = (bit_off >> 6u) * sizeof(uint64_t);
            if (byte_off <= vseg_sz && out_bytes <= vseg_sz - byte_off) {
                const uint8_t *ptr = blk.block_data + voff + byte_off;
                if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
                    blk.CommitTo(owner);
                    out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_BITMASK);
                    out.valid_bytes = static_cast<uint32_t>(out_bytes);
                    out.valid_bits_ptr = reinterpret_cast<const uint64_t *>(ptr);
                    out.has_null = true;
                    return true;
                }
            }
        }
    }

    // General exact bitmask synthesis for multi-segment or unaligned validity slices.
    owner.owned_valid_words.push_back(std::vector<uint64_t>(static_cast<size_t>(out_words), 0ULL));
    std::vector<uint64_t> &dst = owner.owned_valid_words.back();
    for (size_t i = 0; i < overlap.size(); ++i) {
        ColumnSegment *s = overlap[i];
        const idx_t lo = std::max<idx_t>(seg_start, s->start);
        const idx_t hi = std::min<idx_t>(seg_end, s->start + s->count.load());
        const idx_t dst_bit0 = lo - seg_start;
        const idx_t nbits = hi - lo;
        if (s->GetCompressionFunction().type == CompressionType::COMPRESSION_CONSTANT) {
            if (!s->stats.statistics.CanHaveNull()) {
                detail::SetBitRange(dst.data(), dst_bit0, nbits);
            }
        } else {
            detail::ResolvedSegmentBlock blk;
            if (!detail::ResolveSegmentBlockData(s, owner, blk)) {
                owner.owned_valid_words.pop_back();
                return false;
            }
            const idx_t voff = s->GetBlockOffset();
            const idx_t vblk_sz = s->GetBlockManager().GetBlockSize();
            const idx_t vseg_sz = std::min<idx_t>(s->SegmentSize(), vblk_sz - voff);
            const uint8_t *vbase = blk.block_data + voff;
            detail::CopyBitRange(dst.data(), dst_bit0, vbase, vseg_sz, lo - s->start, nbits);
        }
    }

    bool all_one = false;
    bool all_zero = false;
    detail::CheckBitmapAllOneOrZero(dst, seg_count, all_one, all_zero);
    if (all_one) {
        owner.owned_valid_words.pop_back();
        out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID);
        out.valid_bytes = 0u;
        out.valid_bits_ptr = nullptr;
        out.has_null = false;
        return true;
    }
    if (all_zero) {
        owner.owned_valid_words.pop_back();
        out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_NULL);
        out.valid_bytes = 0u;
        out.valid_bits_ptr = nullptr;
        out.has_null = true;
        return true;
    }

    out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_BITMASK);
    out.valid_bytes = static_cast<uint32_t>(out_bytes);
    out.valid_bits_ptr = dst.data();
    out.has_null = true;
    return true;
}

// ============================================================================
// Fixed-Width Persistent Segment Reader (Constant / RLE / BitPacking / Uncompressed)
// ============================================================================

struct FixedCompSegmentBatch {
    std::vector<tqex_gpu_store::TqexFixedCompSegInput> segs;
    SegmentPinOwner owner;
    uint64_t total_rows;
    uint8_t src_width;
    uint8_t is_signed;
    bool has_null;

    FixedCompSegmentBatch() : total_rows(0), src_width(0), is_signed(1), has_null(false) {}

    void Clear() {
        segs.clear();
        owner.Clear();
        total_rows = 0;
        src_width = 0;
        is_signed = 1;
        has_null = false;
    }

    // Moves all segments and owned pins from `src` into `*this` without invalidating pointers.
    void AppendFrom(FixedCompSegmentBatch &src) {
        if (src.segs.empty()) {
            return;
        }
        segs.insert(segs.end(), src.segs.begin(), src.segs.end());
        owner.AppendFrom(src.owner);
        total_rows += src.total_rows;
        if (src_width == 0u) {
            src_width = src.src_width;
            is_signed = src.is_signed;
        }
        has_null = has_null || src.has_null;
        src.Clear();
    }
};

// Reads a single persistent fixed-width segment into `TqexFixedCompSegInput`.
// Supports: COMPRESSION_CONSTANT, COMPRESSION_RLE, COMPRESSION_BITPACKING, COMPRESSION_UNCOMPRESSED.
// Fails closed cleanly (returns false) on ALP, ALPRD, ZSTD, CHIMP, PATAS, ROARING, or transient.
template <class T>
inline bool ReadPersistentFixedSegment(ColumnSegment *seg, uint64_t row_start_out,
                                       const BaseStatistics *rg_stats, ColumnScanState &col_scan,
                                       SegmentPinOwner &owner,
                                       tqex_gpu_store::TqexFixedCompSegInput &out) {
    typedef typename std::make_unsigned<T>::type T_U;
    typedef detail::FixedPhysicalTypeTrait<T> Trait;

    if (!seg || seg->segment_type != ColumnSegmentType::PERSISTENT) {
        return false;
    }
    if (seg->type.InternalType() != Trait::ExpectedPhysicalType() ||
        seg->type_size != sizeof(T)) {
        return false;
    }
    const idx_t seg_count = seg->count.load();
    if (seg_count == 0 || seg_count > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    std::memset(&out, 0, sizeof(out));
    out.row_start = row_start_out;
    out.row_count = static_cast<uint32_t>(seg_count);
    out.src_width = Trait::Width();
    out.is_signed = Trait::IsSigned();

    const BaseStatistics &sstats = seg->stats.statistics;
    bool has_valid_minmax = false;
    T seg_min = T(0);
    T seg_max = T(0);
    if (sstats.CanHaveNoNull() && NumericStats::HasMinMax(sstats)) {
        seg_min = NumericStats::GetMin<T>(sstats);
        seg_max = NumericStats::GetMax<T>(sstats);
        if (seg_min <= seg_max) {
            has_valid_minmax = true;
            int64_t mn64 = 0;
            int64_t mx64 = 0;
            if (Trait::ToInt64Ordered(seg_min, mn64) && Trait::ToInt64Ordered(seg_max, mx64)) {
                out.min_val = mn64;
                out.max_val = mx64;
                out.has_minmax = 1;
            }
        }
    }

    const CompressionType ct = seg->GetCompressionFunction().type;

    if (ct == CompressionType::COMPRESSION_CONSTANT) {
        // seg->block == nullptr is valid for COMPRESSION_CONSTANT.
        if (!sstats.CanHaveNoNull()) {
            out.encoding = tqex_gpu_store::TQEX_FIXED_SEG_CONST_ALL_NULL;
            out.seg_has_null = 1u;
            out.valid_kind = static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_NULL);
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.payload_ptr = nullptr;
            out.payload_bytes = 0u;
            out.has_minmax = 0;
            out.min_val = 0;
            out.max_val = 0;
            return true;
        }
        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }
        if (vview.valid_kind == static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_NULL)) {
            out.encoding = tqex_gpu_store::TQEX_FIXED_SEG_CONST_ALL_NULL;
            out.seg_has_null = 1u;
            out.valid_kind = vview.valid_kind;
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.payload_ptr = nullptr;
            out.payload_bytes = 0u;
            out.has_minmax = 0;
            out.min_val = 0;
            out.max_val = 0;
            return true;
        }
        if (!has_valid_minmax) {
            return false;
        }
        out.encoding = tqex_gpu_store::TQEX_FIXED_SEG_CONST_VAL;
        out.const_val = Trait::ToInt64BitCast(seg_min);
        out.seg_has_null =
            (vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID)) ? 1u
                                                                                             : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.payload_ptr = nullptr;
        out.payload_bytes = 0u;
        return true;
    }

    if (ct == CompressionType::COMPRESSION_RLE) {
        if (!seg->block) {
            return false;
        }
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 8u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        uint64_t rle_count_offset = 0;
        std::memcpy(&rle_count_offset, base, sizeof(uint64_t));
        if (rle_count_offset < 8u || rle_count_offset > static_cast<uint64_t>(seg_size)) {
            return false;
        }
        const uint64_t max_by_vals = (rle_count_offset - 8u) / sizeof(T);
        const uint64_t max_by_cnts =
            (static_cast<uint64_t>(seg_size) - rle_count_offset) / sizeof(uint16_t);
        const uint64_t max_entries = std::min<uint64_t>(max_by_vals, max_by_cnts);

        // Sum uint16_t run lengths until cumulative sum == seg_count.
        // Guards trailing run_lengths[k] == 0 (emitted on exact multiples of 65535) and
        // never assumes adjacent runs hold distinct values (>65535 runs split across entries).
        uint64_t sum = 0;
        uint32_t exact_entries = 0;
        for (uint64_t k = 0; k < max_entries; ++k) {
            uint16_t rl = 0;
            std::memcpy(&rl, base + rle_count_offset + k * sizeof(uint16_t), sizeof(uint16_t));
            if (rl == 0u) {
                if (sum == static_cast<uint64_t>(seg_count)) {
                    break;
                }
                return false;
            }
            sum += static_cast<uint64_t>(rl);
            if (sum > static_cast<uint64_t>(seg_count)) {
                return false;
            }
            exact_entries = static_cast<uint32_t>(k + 1u);
            if (sum == static_cast<uint64_t>(seg_count)) {
                break;
            }
        }
        if (sum != static_cast<uint64_t>(seg_count) || exact_entries == 0u) {
            return false;
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(seg_size));
        }
        out.encoding = tqex_gpu_store::TQEX_FIXED_SEG_RLE;
        // Critical NULL invariant: RLE absorbs SQL NULLs into last_seen_count; gate GPU
        // run-weight shortcuts strictly on !seg_has_null.
        out.seg_has_null =
            (sstats.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.payload_ptr = base;
        out.payload_bytes = static_cast<uint32_t>(seg_size);
        out.aux_off = static_cast<uint32_t>(rle_count_offset);
        out.entry_count = exact_entries;
        return true;
    }

    if (ct == CompressionType::COMPRESSION_BITPACKING) {
        static const idx_t kBpMetaGroupSize =
            (STANDARD_VECTOR_SIZE > 512 ? STANDARD_VECTOR_SIZE : 2048);
        if (kBpMetaGroupSize != 2048u || !seg->block) {
            return false;
        }
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 8u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        uint64_t meta_end_off = 0;
        std::memcpy(&meta_end_off, base, sizeof(uint64_t));
        if (meta_end_off < 8u || meta_end_off > static_cast<uint64_t>(seg_size)) {
            return false;
        }
        const uint64_t num_groups = (static_cast<uint64_t>(seg_count) + 2047u) / 2048u;
        if (num_groups == 0u ||
            num_groups > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
            meta_end_off < 8u + num_groups * 4u) {
            return false;
        }
        const uint64_t meta_start_off = meta_end_off - num_groups * 4u;

        // Validate every downwards metadata word and per-group payload bounds.
        for (uint64_t g = 0; g < num_groups; ++g) {
            uint32_t enc = 0;
            std::memcpy(&enc, base + meta_end_off - (g + 1u) * 4u, sizeof(uint32_t));
            const uint8_t mode = static_cast<uint8_t>(enc >> 24u);
            const uint64_t off = static_cast<uint64_t>(enc & 0x00FFFFFFu);
            if (off < 8u || off > meta_start_off) {
                return false;
            }
            const uint64_t group_rows =
                std::min<uint64_t>(2048u, static_cast<uint64_t>(seg_count) - g * 2048u);
            if (mode == tqex_gpu_store::TQEX_BP_CONSTANT) {
                if (sizeof(T) > meta_start_off - off) {
                    return false;
                }
            } else if (mode == tqex_gpu_store::TQEX_BP_CONSTANT_DELTA) {
                if (2u * sizeof(T) > meta_start_off - off) {
                    return false;
                }
            } else if (mode == tqex_gpu_store::TQEX_BP_FOR ||
                       mode == tqex_gpu_store::TQEX_BP_DELTA_FOR) {
                const uint64_t hdr_bytes = (mode == tqex_gpu_store::TQEX_BP_FOR)
                                               ? (2u * sizeof(T))
                                               : (3u * sizeof(T));
                if (hdr_bytes > meta_start_off - off) {
                    return false;
                }
                T raw_width = T(0);
                std::memcpy(&raw_width, base + off + sizeof(T), sizeof(T));
                const uint64_t width_u = static_cast<uint64_t>(static_cast<T_U>(raw_width));
                if (width_u > sizeof(T) * 8u) {
                    return false;
                }
                const uint64_t rounded_rows = (group_rows + 31u) & ~uint64_t(31u);
                const uint64_t bp_bytes = (rounded_rows * width_u) / 8u;
                if (bp_bytes > meta_start_off - off - hdr_bytes) {
                    return false;
                }
            } else {
                return false;
            }
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(seg_size));
        }
        out.encoding = tqex_gpu_store::TQEX_FIXED_SEG_BITPACKING;
        out.seg_has_null =
            (vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID)) ? 1u
                                                                                             : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.payload_ptr = base;
        out.payload_bytes = static_cast<uint32_t>(seg_size);
        out.aux_off = static_cast<uint32_t>(meta_end_off);
        out.entry_count = static_cast<uint32_t>(num_groups);
        return true;
    }

    if (ct == CompressionType::COMPRESSION_UNCOMPRESSED) {
        if (!seg->block) {
            return false;
        }
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        const uint64_t raw_bytes = static_cast<uint64_t>(seg_count) * sizeof(T);
        if (raw_bytes > static_cast<uint64_t>(seg_size) ||
            raw_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(raw_bytes));
        }
        out.encoding = tqex_gpu_store::TQEX_FIXED_SEG_UNCOMPRESSED;
        out.seg_has_null =
            (vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID)) ? 1u
                                                                                             : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.payload_ptr = base;
        out.payload_bytes = static_cast<uint32_t>(raw_bytes);
        out.aux_off = 0u;
        out.entry_count = 0u;
        return true;
    }

    // Fail closed cleanly on ALP, ALPRD, ZSTD, CHIMP, PATAS, ROARING, PFOR_DELTA, etc.
    return false;
}

// Reads all persistent fixed-width segments belonging to a single RowGroup.
// `row_base_offset` is typically `rg->start` for full-column uploads or `0` for sparse RG slices.
// On failure, rolls back `out` cleanly to its prior state and returns false.
template <class T>
inline bool ReadPersistentFixedRowGroupSegments(RowGroup *rg, idx_t col_primary_idx,
                                                ColumnScanState &col_scan,
                                                uint64_t row_base_offset,
                                                FixedCompSegmentBatch &out) {
    typedef detail::FixedPhysicalTypeTrait<T> Trait;
    if (!rg) {
        return false;
    }
    const idx_t rg_count = rg->count.load();
    if (rg->GetCommittedRowCount() != rg_count) {
        return false;
    }
    if (rg_count == 0) {
        if (out.src_width == 0u) {
            out.src_width = Trait::Width();
            out.is_signed = Trait::IsSigned();
        }
        return true;
    }
    if (!col_scan.current) {
        return false;
    }

    const size_t orig_segs = out.segs.size();
    const size_t orig_pins = out.owner.pins.size();
    const size_t orig_valid = out.owner.owned_valid_words.size();
    const size_t orig_u32 = out.owner.owned_u32_bufs.size();
    const uint64_t orig_total = out.total_rows;
    const uint8_t orig_width = out.src_width;
    const uint8_t orig_signed = out.is_signed;
    const bool orig_has_null = out.has_null;

    auto rollback = [&]() {
        out.segs.resize(orig_segs);
        while (out.owner.pins.size() > orig_pins) {
            out.owner.pins.pop_back();
        }
        while (out.owner.owned_valid_words.size() > orig_valid) {
            out.owner.owned_valid_words.pop_back();
        }
        while (out.owner.owned_u32_bufs.size() > orig_u32) {
            out.owner.owned_u32_bufs.pop_back();
        }
        out.total_rows = orig_total;
        out.src_width = orig_width;
        out.is_signed = orig_signed;
        out.has_null = orig_has_null;
    };

    if (!out.owner.direct_view_resolved) {
        AttachDirectReadOnlyFileView(rg->GetCollection().GetAttached(), out.owner);
    }
    if (!out.owner.rg_already_prefetched && out.owner.direct_view && out.owner.direct_block_manager) {
        detail::PrefetchColumnScanSegments(col_scan, out.owner.direct_view.get(),
                                           out.owner.direct_block_manager);
    }

    unique_ptr<BaseStatistics> rg_stats = rg->GetStatistics(col_primary_idx);
    const idx_t rg_start = rg->start;
    idx_t rg_rows_read = 0;

    for (ColumnSegment *seg = col_scan.current; seg;
         seg = col_scan.segment_tree ? col_scan.segment_tree->GetNextSegment(seg) : nullptr) {
        const idx_t scount = seg->count.load();
        if (scount == 0) {
            continue;
        }
        if (seg->start != rg_start + rg_rows_read || rg_rows_read + scount > rg_count) {
            rollback();
            return false;
        }
        tqex_gpu_store::TqexFixedCompSegInput seg_in;
        if (!ReadPersistentFixedSegment<T>(seg, row_base_offset + rg_rows_read, rg_stats.get(),
                                           col_scan, out.owner, seg_in)) {
            rollback();
            return false;
        }
        out.segs.push_back(seg_in);
        rg_rows_read += scount;
        if (seg_in.seg_has_null != 0u) {
            out.has_null = true;
        }
    }

    if (rg_rows_read != rg_count) {
        rollback();
        return false;
    }
    out.total_rows += static_cast<uint64_t>(rg_rows_read);
    out.src_width = Trait::Width();
    out.is_signed = Trait::IsSigned();
    return true;
}

// Non-templated LogicalType dispatcher for ReadPersistentFixedRowGroupSegments.
inline bool ReadPersistentFixedRowGroupSegments(RowGroup *rg, idx_t col_primary_idx,
                                                const LogicalType &col_type,
                                                ColumnScanState &col_scan,
                                                uint64_t row_base_offset,
                                                FixedCompSegmentBatch &out) {
    uint8_t src_w = 0u;
    uint8_t is_signed = 1u;
    if (!ResolveFixedLogicalType(col_type, src_w, is_signed)) {
        return false;
    }
    if (is_signed) {
        if (src_w == 1u) {
            return ReadPersistentFixedRowGroupSegments<int8_t>(rg, col_primary_idx, col_scan,
                                                               row_base_offset, out);
        }
        if (src_w == 2u) {
            return ReadPersistentFixedRowGroupSegments<int16_t>(rg, col_primary_idx, col_scan,
                                                                row_base_offset, out);
        }
        if (src_w == 4u) {
            return ReadPersistentFixedRowGroupSegments<int32_t>(rg, col_primary_idx, col_scan,
                                                                row_base_offset, out);
        }
        return ReadPersistentFixedRowGroupSegments<int64_t>(rg, col_primary_idx, col_scan,
                                                            row_base_offset, out);
    } else {
        if (src_w == 1u) {
            return ReadPersistentFixedRowGroupSegments<uint8_t>(rg, col_primary_idx, col_scan,
                                                                row_base_offset, out);
        }
        if (src_w == 2u) {
            return ReadPersistentFixedRowGroupSegments<uint16_t>(rg, col_primary_idx, col_scan,
                                                                 row_base_offset, out);
        }
        if (src_w == 4u) {
            return ReadPersistentFixedRowGroupSegments<uint32_t>(rg, col_primary_idx, col_scan,
                                                                 row_base_offset, out);
        }
        return ReadPersistentFixedRowGroupSegments<uint64_t>(rg, col_primary_idx, col_scan,
                                                             row_base_offset, out);
    }
}

// Reads all persistent fixed-width segments for a single column across an entire table,
// parallelizing across contiguous RowGroup ranges when num_rgs >= 16 while keeping the main
// thread's TableScanState / checkpoint_lock alive for the entire duration.
template <class T>
inline bool ReadPersistentFixedColumnSegmentsParallel(ClientContext &ctx, DuckTableEntry &dt,
                                                      StorageIndex col_idx,
                                                      FixedCompSegmentBatch &out,
                                                      size_t max_threads) {
    out.Clear();
    if (!IsReadOnlyCheckpointedTableForSegments(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0) {
        return false;
    }
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    vector<StorageIndex> col_ids;
    col_ids.push_back(col_idx);
    TableScanState st;
    dt.GetStorage().InitializeScan(ctx, tx, st, col_ids, nullptr);
    RowGroup *rg0 = st.table_state.row_group;
    if (!rg0) {
        return false;
    }
    RowGroupCollection &coll = rg0->GetCollection();
    const idx_t col_primary = col_idx.GetPrimaryIndex();

    std::vector<RowGroup *> rgs;
    for (int64_t rg_idx = 0;; ++rg_idx) {
        RowGroup *rg = coll.GetRowGroup(rg_idx);
        if (!rg) {
            break;
        }
        const idx_t rg_count = rg->count.load();
        if (rg->GetCommittedRowCount() != rg_count) {
            return false;
        }
        if (rg_count > 0) {
            rgs.push_back(rg);
        }
    }
    if (rgs.empty()) {
        return false;
    }

    BlockManager *direct_bm = nullptr;
    std::shared_ptr<DirectReadOnlyFileView> direct_view =
        DirectReadOnlyFileView::AcquireForAttached(dt.ParentCatalog().GetAttached(), &direct_bm);

    const size_t num_rgs = rgs.size();
    const size_t hw_threads = static_cast<size_t>(std::thread::hardware_concurrency());
    const size_t direct_cap = std::min<size_t>(20u, std::max<size_t>(12u, hw_threads));
    const size_t thread_upper_cap = (direct_view && num_rgs >= 4u) ? direct_cap : 8u;
    const size_t capped_threads =
        std::max<size_t>(1u, std::min<size_t>(thread_upper_cap, max_threads));
    const size_t num_threads =
        (num_rgs >= 4u && capped_threads > 1u)
            ? std::min<size_t>(capped_threads, std::max<size_t>(1u, (num_rgs + 1u) / 2u))
            : 1u;

    if (num_threads <= 1u) {
        out.owner.direct_view = direct_view;
        out.owner.direct_block_manager = direct_bm;
        out.owner.direct_view_resolved = true;
        out.segs.reserve(num_rgs * 2u);
        try {
            for (size_t i = 0; i < num_rgs; ++i) {
                RowGroup *rg = rgs[i];
                const idx_t rg_count = rg->count.load();
                if (!RowGroupCollection::InitializeScanInRowGroup(st.table_state, coll, *rg, 0,
                                                                  rg->start + rg_count)) {
                    out.Clear();
                    return false;
                }
                if (!ReadPersistentFixedRowGroupSegments<T>(
                        rg, col_primary, st.table_state.column_scans[0],
                        static_cast<uint64_t>(rg->start), out)) {
                    out.Clear();
                    return false;
                }
            }
        } catch (...) {
            out.Clear();
            return false;
        }
        if (out.total_rows != total_rows) {
            out.Clear();
            return false;
        }
        return true;
    }

    std::deque<FixedCompSegmentBatch> worker_batches(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
        worker_batches[t].owner.direct_view = direct_view;
        worker_batches[t].owner.direct_block_manager = direct_bm;
        worker_batches[t].owner.direct_view_resolved = true;
    }
    std::atomic<bool> failed(false);

    auto worker_fn = [&](size_t t) {
        try {
            const size_t rg_begin = (num_rgs * t) / num_threads;
            const size_t rg_end = (num_rgs * (t + 1u)) / num_threads;
            if (rg_begin >= rg_end) {
                return;
            }
            FixedCompSegmentBatch &wbatch = worker_batches[t];
            wbatch.segs.reserve((rg_end - rg_begin) * 2u);

            vector<StorageIndex> local_col_ids;
            local_col_ids.push_back(col_idx);
            TableScanState local_st;
            local_st.Initialize(std::move(local_col_ids), ctx, nullptr);

            const bool use_prefetch = (direct_view && direct_bm != nullptr);
            static const size_t kPrefetchAhead = 16u;
            size_t prefetched_until = rg_begin;
            if (use_prefetch) {
                const size_t init_end = std::min<size_t>(rg_end, rg_begin + kPrefetchAhead);
                for (; prefetched_until < init_end; ++prefetched_until) {
                    if (failed.load(std::memory_order_relaxed)) {
                        return;
                    }
                    RowGroup *prg = rgs[prefetched_until];
                    const idx_t pcnt = prg->count.load();
                    if (RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll,
                                                                     *prg, 0, prg->start + pcnt)) {
                        detail::PrefetchColumnScanSegments(local_st.table_state.column_scans[0],
                                                           direct_view.get(), direct_bm);
                    }
                }
            }

            for (size_t i = rg_begin; i < rg_end; ++i) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                if (use_prefetch && prefetched_until < rg_end &&
                    prefetched_until < i + kPrefetchAhead) {
                    RowGroup *prg = rgs[prefetched_until];
                    const idx_t pcnt = prg->count.load();
                    if (RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll,
                                                                     *prg, 0, prg->start + pcnt)) {
                        detail::PrefetchColumnScanSegments(local_st.table_state.column_scans[0],
                                                           direct_view.get(), direct_bm);
                    }
                    ++prefetched_until;
                }
                RowGroup *rg = rgs[i];
                const idx_t rg_count = rg->count.load();
                if (!RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll, *rg,
                                                                  0, rg->start + rg_count)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                wbatch.owner.rg_already_prefetched = use_prefetch;
                if (!ReadPersistentFixedRowGroupSegments<T>(
                        rg, col_primary, local_st.table_state.column_scans[0],
                        static_cast<uint64_t>(rg->start), wbatch)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(num_threads - 1u);
    try {
        for (size_t t = 1u; t < num_threads; ++t) {
            threads.push_back(std::thread(worker_fn, t));
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t i = 0; i < threads.size(); ++i) {
            if (threads[i].joinable()) {
                threads[i].join();
            }
        }
        out.Clear();
        return false;
    }
    worker_fn(0u);
    for (size_t i = 0; i < threads.size(); ++i) {
        if (threads[i].joinable()) {
            threads[i].join();
        }
    }

    if (failed.load(std::memory_order_acquire)) {
        out.Clear();
        return false;
    }

    size_t total_segs = 0u;
    for (size_t t = 0; t < num_threads; ++t) {
        total_segs += worker_batches[t].segs.size();
    }
    out.segs.reserve(total_segs);
    for (size_t t = 0; t < num_threads; ++t) {
        out.AppendFrom(worker_batches[t]);
    }
    if (out.total_rows != total_rows) {
        out.Clear();
        return false;
    }
    return true;
}

template <class T>
inline bool ReadPersistentFixedColumnSegments(ClientContext &ctx, DuckTableEntry &dt,
                                              StorageIndex col_idx,
                                              FixedCompSegmentBatch &out) {
    return ReadPersistentFixedColumnSegmentsParallel<T>(ctx, dt, col_idx, out, 20u);
}

inline bool ReadPersistentFixedColumnSegmentsParallel(ClientContext &ctx, DuckTableEntry &dt,
                                                      StorageIndex col_idx,
                                                      const LogicalType &col_type,
                                                      FixedCompSegmentBatch &out,
                                                      size_t max_threads) {
    uint8_t src_w = 0u;
    uint8_t is_signed = 1u;
    if (!ResolveFixedLogicalType(col_type, src_w, is_signed)) {
        return false;
    }
    if (is_signed) {
        if (src_w == 1u) {
            return ReadPersistentFixedColumnSegmentsParallel<int8_t>(ctx, dt, col_idx, out,
                                                                     max_threads);
        }
        if (src_w == 2u) {
            return ReadPersistentFixedColumnSegmentsParallel<int16_t>(ctx, dt, col_idx, out,
                                                                      max_threads);
        }
        if (src_w == 4u) {
            return ReadPersistentFixedColumnSegmentsParallel<int32_t>(ctx, dt, col_idx, out,
                                                                      max_threads);
        }
        return ReadPersistentFixedColumnSegmentsParallel<int64_t>(ctx, dt, col_idx, out,
                                                                  max_threads);
    } else {
        if (src_w == 1u) {
            return ReadPersistentFixedColumnSegmentsParallel<uint8_t>(ctx, dt, col_idx, out,
                                                                      max_threads);
        }
        if (src_w == 2u) {
            return ReadPersistentFixedColumnSegmentsParallel<uint16_t>(ctx, dt, col_idx, out,
                                                                       max_threads);
        }
        if (src_w == 4u) {
            return ReadPersistentFixedColumnSegmentsParallel<uint32_t>(ctx, dt, col_idx, out,
                                                                       max_threads);
        }
        return ReadPersistentFixedColumnSegmentsParallel<uint64_t>(ctx, dt, col_idx, out,
                                                                   max_threads);
    }
}

inline bool ReadPersistentFixedColumnSegments(ClientContext &ctx, DuckTableEntry &dt,
                                              StorageIndex col_idx, const LogicalType &col_type,
                                              FixedCompSegmentBatch &out) {
    return ReadPersistentFixedColumnSegmentsParallel(ctx, dt, col_idx, col_type, out, 20u);
}

// Convenience helper for sparse-RG loading: initializes a scan in a specific RowGroup of `coll`
// and extracts its persistent fixed segments (relative to RG start when `rg_relative` is true).
inline bool ReadPersistentFixedRowGroupByIdx(ClientContext &ctx, RowGroupCollection &coll,
                                             uint32_t rg_idx, StorageIndex col_idx,
                                             const LogicalType &col_type, bool rg_relative,
                                             FixedCompSegmentBatch &out) {
    out.Clear();
    RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(rg_idx));
    if (!rg) {
        return false;
    }
    const idx_t rg_count = rg->count.load();
    if (rg->GetCommittedRowCount() != rg_count) {
        return false;
    }
    if (rg_count == 0) {
        return ResolveFixedLogicalType(col_type, out.src_width, out.is_signed);
    }
    AttachDirectReadOnlyFileView(coll.GetAttached(), out.owner);
    vector<StorageIndex> col_ids;
    col_ids.push_back(col_idx);
    TableScanState st;
    st.Initialize(col_ids, ctx, nullptr);
    if (!RowGroupCollection::InitializeScanInRowGroup(st.table_state, coll, *rg, 0,
                                                      rg->start + rg_count)) {
        return false;
    }
    const uint64_t row_base = rg_relative ? 0ULL : static_cast<uint64_t>(rg->start);
    return ReadPersistentFixedRowGroupSegments(rg, col_idx.GetPrimaryIndex(), col_type,
                                               st.table_state.column_scans[0], row_base, out);
}

// ============================================================================
// VARCHAR Persistent Segment Reader (LocalDict / FSST / Uncompressed In-Block)
// ============================================================================

struct FsstSegmentSymTables {
    uint64_t sym_table[256];
    uint8_t sym_len[256];
    uint8_t sym_utf8_len[256];
    uint64_t sym_has_nl[4];
};

// Pointer-stable slab allocator for FSST symbol tables: amortizes per-segment heap allocations
// across 64-entry slabs while preserving all raw pointers across AppendFrom and rollback.
struct FsstSymTableSlab {
    static const size_t kCapacity = 64u;
    FsstSegmentSymTables entries[kCapacity];
    size_t used;
    FsstSymTableSlab() : used(0u) {}
};

struct FsstSymTablePool {
    std::vector<std::unique_ptr<FsstSymTableSlab> > slabs;

    struct Bookmark {
        size_t slab_count;
        size_t last_used;
    };

    void Clear() { slabs.clear(); }

    Bookmark Save() const {
        Bookmark bm;
        bm.slab_count = slabs.size();
        bm.last_used = slabs.empty() ? 0u : slabs.back()->used;
        return bm;
    }

    void Restore(const Bookmark &bm) {
        if (slabs.size() > bm.slab_count) {
            slabs.resize(bm.slab_count);
        }
        if (!slabs.empty()) {
            slabs.back()->used = bm.last_used;
        }
    }

    FsstSegmentSymTables *Alloc() {
        if (slabs.empty() || slabs.back()->used >= FsstSymTableSlab::kCapacity) {
            slabs.push_back(std::unique_ptr<FsstSymTableSlab>(new FsstSymTableSlab()));
        }
        FsstSymTableSlab *slab = slabs.back().get();
        return &slab->entries[slab->used++];
    }

    void PopLast() {
        if (!slabs.empty() && slabs.back()->used > 0u) {
            --slabs.back()->used;
        }
    }

    void AppendFrom(FsstSymTablePool &src) {
        if (src.slabs.empty()) {
            return;
        }
        slabs.reserve(slabs.size() + src.slabs.size());
        for (size_t i = 0; i < src.slabs.size(); ++i) {
            slabs.push_back(std::move(src.slabs[i]));
        }
        src.slabs.clear();
    }
};

struct VarcharNativeSegmentBatch {
    std::vector<tqex_gpu_store::TqexVarcharNativeSegInput> segs;
    SegmentPinOwner owner;
    // Pointer-stable slab-allocated symbol tables so AppendFrom preserves all raw pointers.
    FsstSymTablePool fsst_syms;
    // Owned flat buffers for per-segment >4 KB overflow fallback materialization.
    std::deque<std::vector<uint32_t> > owned_flat_ends;
    std::deque<std::vector<uint8_t> > owned_flat_bytes;
    uint64_t total_rows;
    bool has_null;
    uint64_t fallback_segments;

    VarcharNativeSegmentBatch() : total_rows(0), has_null(false), fallback_segments(0) {}

    void Clear() {
        segs.clear();
        owner.Clear();
        fsst_syms.Clear();
        owned_flat_ends.clear();
        owned_flat_bytes.clear();
        total_rows = 0;
        has_null = false;
        fallback_segments = 0;
    }

    void AppendFrom(VarcharNativeSegmentBatch &src) {
        if (src.segs.empty()) {
            return;
        }
        segs.insert(segs.end(), src.segs.begin(), src.segs.end());
        owner.AppendFrom(src.owner);
        fsst_syms.AppendFrom(src.fsst_syms);
        for (size_t i = 0; i < src.owned_flat_ends.size(); ++i) {
            owned_flat_ends.push_back(std::move(src.owned_flat_ends[i]));
        }
        src.owned_flat_ends.clear();
        for (size_t i = 0; i < src.owned_flat_bytes.size(); ++i) {
            owned_flat_bytes.push_back(std::move(src.owned_flat_bytes[i]));
        }
        src.owned_flat_bytes.clear();
        total_rows += src.total_rows;
        has_null = has_null || src.has_null;
        fallback_segments += src.fallback_segments;
        src.Clear();
    }
};

// Reads a single persistent VARCHAR segment into `TqexVarcharNativeSegInput`.
// Supports:
//   - COMPRESSION_DICTIONARY (LocalDict): raw bitpacked codes (ZERO CPU UnPackBuffer), idx_buf,
//     backwards byte pool [base + dict_end - dict_size .. base + dict_end), empty_code, validity.
//   - COMPRESSION_FSST: handles header->dict_size == 0 uncompacted blocks, has_symtable == false,
//     raw bitpacked compressed lengths (ZERO CPU UnPackBuffer), sym_table[256], sym_len[256],
//     sym_utf8_len[256], sym_has_nl[4], validity.
//   - COMPRESSION_DICT_FSST: handles all 3 modes (DICTIONARY=0, DICT_FSST=1, FSST_ONLY=2)
//     for storage_compatibility_version='latest' via TQEX_VNATIVE_SEG_DICT_FSST (GPU-promoted).
//   - COMPRESSION_UNCOMPRESSED: null-checks seg->GetSegmentState(), checks on_disk_blocks.empty(),
//     scans offsets[0..seg->count-1] for negative overflow markers (< 0) -> fails closed per-segment,
//     confirms backwards layout (base + dict_end - offsets[i]) for TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK.
// Fails closed cleanly (returns false) on ZSTD, transient, or overflow segments.
inline bool ReadPersistentVarcharSegment(
    ColumnSegment *seg, uint64_t row_start_out, const BaseStatistics *rg_stats,
    ColumnScanState &col_scan, SegmentPinOwner &owner, FsstSymTablePool &fsst_syms,
    tqex_gpu_store::TqexVarcharNativeSegInput &out) {
    if (!seg || !seg->block || seg->segment_type != ColumnSegmentType::PERSISTENT ||
        seg->type.InternalType() != PhysicalType::VARCHAR) {
        return false;
    }
    const idx_t seg_count = seg->count.load();
    if (seg_count == 0 || seg_count > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    std::memset(&out, 0, sizeof(out));
    out.row_start = row_start_out;
    out.row_count = static_cast<uint32_t>(seg_count);
    out.empty_code = 0xFFFFFFFFu;

    const CompressionType ct = seg->GetCompressionFunction().type;

    if (ct == CompressionType::COMPRESSION_DICTIONARY) {
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 20u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        uint32_t dict_size = 0;
        uint32_t dict_end = 0;
        uint32_t idx_off = 0;
        uint32_t entries = 0;
        uint32_t bits = 0;
        std::memcpy(&dict_size, base, 4u);
        std::memcpy(&dict_end, base + 4u, 4u);
        std::memcpy(&idx_off, base + 8u, 4u);
        std::memcpy(&entries, base + 12u, 4u);
        std::memcpy(&bits, base + 16u, 4u);
        if (bits > 32u || dict_end > seg_size || dict_size > dict_end || entries == 0u) {
            return false;
        }
        const bitpacking_width_t width = static_cast<bitpacking_width_t>(bits);
        const uint64_t packed_sz =
            static_cast<uint64_t>(BitpackingPrimitives::GetRequiredSize(seg_count, width));
        if (static_cast<uint64_t>(idx_off) != 20ULL + packed_sz ||
            idx_off > dict_end - dict_size || entries > (dict_end - dict_size - idx_off) / 4u) {
            return false;
        }

        const uint32_t *idx_ptr = nullptr;
        const uint8_t *idx_raw = base + idx_off;
        bool copied_idx = false;
        if ((reinterpret_cast<uintptr_t>(idx_raw) & 3u) == 0u) {
            idx_ptr = reinterpret_cast<const uint32_t *>(idx_raw);
        } else {
            owner.owned_u32_bufs.push_back(std::vector<uint32_t>(static_cast<size_t>(entries)));
            std::memcpy(owner.owned_u32_bufs.back().data(), idx_raw,
                        static_cast<size_t>(entries) * sizeof(uint32_t));
            idx_ptr = owner.owned_u32_bufs.back().data();
            copied_idx = true;
        }

        if (idx_ptr[0] != 0u) {
            if (copied_idx) {
                owner.owned_u32_bufs.pop_back();
            }
            return false;
        }
        uint32_t empty_code = 0xFFFFFFFFu;
        uint32_t prev = 0u;
        for (uint32_t i = 1u; i < entries; ++i) {
            const uint32_t at = idx_ptr[i];
            if (at < prev || at > dict_size) {
                if (copied_idx) {
                    owner.owned_u32_bufs.pop_back();
                }
                return false;
            }
            if (at == prev) {
                if (empty_code != 0xFFFFFFFFu) {
                    if (copied_idx) {
                        owner.owned_u32_bufs.pop_back();
                    }
                    return false;
                }
                empty_code = i;
            }
            prev = at;
        }
        if (prev != dict_size) {
            if (copied_idx) {
                owner.owned_u32_bufs.pop_back();
            }
            return false;
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            if (copied_idx) {
                owner.owned_u32_bufs.pop_back();
            }
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(dict_end));
        }
        out.encoding = tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT;
        out.bit_width = static_cast<uint8_t>(bits);
        out.has_symtable = 0u;
        out.seg_has_null =
            (seg->stats.statistics.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.num_entries = entries;
        out.empty_code = empty_code;
        out.packed_bytes = static_cast<uint32_t>(packed_sz);
        out.packed_ptr = (packed_sz > 0u) ? (base + 20u) : nullptr;
        out.idx_count = entries;
        out.idx_ptr = idx_ptr;
        out.bytes_len = dict_size;
        out.bytes_ptr = (dict_size > 0u) ? (base + dict_end - dict_size) : nullptr;
        return true;
    }

    if (ct == CompressionType::COMPRESSION_FSST) {
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 16u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        // Note: DuckDB FSSTCompressionState::Finalize leaves header->dict_size == 0 on uncompacted
        // full blocks while dict_end == block_size; the backwards compressed payload always sits in
        // [base + sym_off + sym_bytes .. base + dict_end) in both compacted and uncompacted blocks.
        uint32_t dict_end = 0;
        uint32_t bits = 0;
        uint32_t sym_off = 0;
        std::memcpy(&dict_end, base + 4u, 4u);
        std::memcpy(&bits, base + 8u, 4u);
        std::memcpy(&sym_off, base + 12u, 4u);
        if (bits > 32u || dict_end > seg_size) {
            return false;
        }
        const bitpacking_width_t width = static_cast<bitpacking_width_t>(bits);
        const uint64_t packed_sz =
            static_cast<uint64_t>(BitpackingPrimitives::GetRequiredSize(seg_count, width));
        if (static_cast<uint64_t>(sym_off) != 16ULL + packed_sz || sym_off > dict_end) {
            return false;
        }

        bool has_symtable = false;
        const uint8_t *payload_ptr = nullptr;
        uint32_t payload_len = 0u;
        FsstSegmentSymTables *syms = nullptr;
        const size_t sym_avail = static_cast<size_t>(dict_end - sym_off);
        if (sym_avail >= 17u) {
            syms = fsst_syms.Alloc();
            const size_t sym_bytes =
                ImportFsstDecoder(base + sym_off, sym_avail, syms->sym_table, syms->sym_len,
                                  syms->sym_utf8_len, syms->sym_has_nl);
            if (sym_bytes > 0u) {
                const uint64_t payload_off =
                    static_cast<uint64_t>(sym_off) + static_cast<uint64_t>(sym_bytes);
                if (payload_off > static_cast<uint64_t>(dict_end)) {
                    fsst_syms.PopLast();
                    return false;
                }
                has_symtable = true;
                payload_len = static_cast<uint32_t>(static_cast<uint64_t>(dict_end) - payload_off);
                payload_ptr = (payload_len > 0u) ? (base + payload_off) : nullptr;
            } else {
                fsst_syms.PopLast();
                syms = nullptr;
            }
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            if (has_symtable) {
                fsst_syms.PopLast();
            }
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(dict_end));
        }
        out.encoding = tqex_gpu_store::TQEX_VNATIVE_SEG_FSST;
        out.bit_width = static_cast<uint8_t>(bits);
        out.has_symtable = has_symtable ? 1u : 0u;
        out.seg_has_null =
            (seg->stats.statistics.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.num_entries = 0u;
        out.empty_code = 0xFFFFFFFFu;
        out.packed_bytes = static_cast<uint32_t>(packed_sz);
        out.packed_ptr = (packed_sz > 0u) ? (base + 16u) : nullptr;
        out.idx_count = 0u;
        out.idx_ptr = nullptr;
        out.bytes_len = payload_len;
        out.bytes_ptr = payload_ptr;
        if (has_symtable && syms) {
            out.fsst_sym_table = syms->sym_table;
            out.fsst_sym_len = syms->sym_len;
            out.fsst_sym_utf8_len = syms->sym_utf8_len;
            out.fsst_sym_has_nl = syms->sym_has_nl;
        }
        return true;
    }

    if (ct == CompressionType::COMPRESSION_DICT_FSST) {
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        static const size_t kHdrSize = sizeof(dict_fsst::dict_fsst_compression_header_t);
        if (seg_size < static_cast<idx_t>(kHdrSize) ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        dict_fsst::dict_fsst_compression_header_t hdr;
        std::memcpy(&hdr, base, kHdrSize);

        const uint8_t mode_u8 = static_cast<uint8_t>(hdr.mode);
        if (mode_u8 >= static_cast<uint8_t>(dict_fsst::DictFSSTMode::COUNT) ||
            hdr.dict_count == 0u || hdr.string_lengths_width > 32u ||
            hdr.dictionary_indices_width > 32u) {
            return false;
        }
        if (hdr.mode == dict_fsst::DictFSSTMode::FSST_ONLY) {
            if (static_cast<uint64_t>(hdr.dict_count) != static_cast<uint64_t>(seg_count) + 1ULL ||
                hdr.dictionary_indices_width != 0u) {
                return false;
            }
        }

        const bitpacking_width_t len_width = static_cast<bitpacking_width_t>(hdr.string_lengths_width);
        const bitpacking_width_t idx_width =
            static_cast<bitpacking_width_t>(hdr.dictionary_indices_width);
        const uint64_t len_space =
            static_cast<uint64_t>(BitpackingPrimitives::GetRequiredSize(hdr.dict_count, len_width));
        const uint64_t idx_space =
            static_cast<uint64_t>(BitpackingPrimitives::GetRequiredSize(seg_count, idx_width));

        const uint64_t seg_size_u64 = static_cast<uint64_t>(seg_size);
        const uint64_t dict_dest = static_cast<uint64_t>(
            AlignValue<idx_t>(dict_fsst::DictFSSTCompression::DICTIONARY_HEADER_SIZE));
        if (dict_dest > seg_size_u64 || hdr.dict_size > seg_size_u64 - dict_dest) {
            return false;
        }
        const uint64_t sym_dest =
            static_cast<uint64_t>(AlignValue<idx_t>(static_cast<idx_t>(dict_dest + hdr.dict_size)));
        if (sym_dest > seg_size_u64 || hdr.symbol_table_size > seg_size_u64 - sym_dest) {
            return false;
        }
        const uint64_t len_dest = static_cast<uint64_t>(
            AlignValue<idx_t>(static_cast<idx_t>(sym_dest + hdr.symbol_table_size)));
        if (len_dest > seg_size_u64 || len_space > seg_size_u64 - len_dest) {
            return false;
        }
        const uint64_t idx_dest =
            static_cast<uint64_t>(AlignValue<idx_t>(static_cast<idx_t>(len_dest + len_space)));
        if (idx_dest > seg_size_u64 || idx_space > seg_size_u64 - idx_dest) {
            return false;
        }
        const uint64_t total_space = idx_dest + idx_space;

        const size_t unpack_elems = static_cast<size_t>(
            AlignValue<uint32_t, BitpackingPrimitives::BITPACKING_ALGORITHM_GROUP_SIZE>(
                hdr.dict_count));
        owner.owned_u32_bufs.push_back(std::vector<uint32_t>(unpack_elems, 0u));
        uint32_t *ends_ptr = owner.owned_u32_bufs.back().data();
        BitpackingPrimitives::UnPackBuffer<uint32_t>(
            reinterpret_cast<data_ptr_t>(ends_ptr), const_cast<data_ptr_t>(base + len_dest),
            hdr.dict_count, len_width);
        if (ends_ptr[0] != 0u) {
            owner.owned_u32_bufs.pop_back();
            return false;
        }

        uint32_t empty_code = 0xFFFFFFFFu;
        bool dup_empty = false;
        uint32_t running = 0u;
        for (uint32_t i = 1u; i < hdr.dict_count; ++i) {
            const uint32_t slen = ends_ptr[i];
            if (slen > hdr.dict_size - running) {
                owner.owned_u32_bufs.pop_back();
                return false;
            }
            if (slen == 0u && hdr.mode != dict_fsst::DictFSSTMode::FSST_ONLY) {
                if (empty_code == 0xFFFFFFFFu && !dup_empty) {
                    empty_code = i;
                } else {
                    empty_code = 0xFFFFFFFFu;
                    dup_empty = true;
                }
            }
            running += slen;
            ends_ptr[i] = running;
        }
        if (running != hdr.dict_size) {
            owner.owned_u32_bufs.pop_back();
            return false;
        }

        FsstSegmentSymTables *syms = nullptr;
        const bool is_fsst_mode = (hdr.mode == dict_fsst::DictFSSTMode::DICT_FSST ||
                                   hdr.mode == dict_fsst::DictFSSTMode::FSST_ONLY);
        if (is_fsst_mode) {
            if (hdr.symbol_table_size > 0u) {
                syms = fsst_syms.Alloc();
                const size_t sym_bytes = ImportFsstDecoder(
                    base + sym_dest, static_cast<size_t>(hdr.symbol_table_size), syms->sym_table,
                    syms->sym_len, syms->sym_utf8_len, syms->sym_has_nl);
                if (sym_bytes == 0u) {
                    fsst_syms.PopLast();
                    owner.owned_u32_bufs.pop_back();
                    return false;
                }
            } else if (hdr.dict_size > 0u) {
                owner.owned_u32_bufs.pop_back();
                return false;
            }
        }

        ValiditySegmentView vview;
        const bool allow_empty_val = (hdr.mode != dict_fsst::DictFSSTMode::FSST_ONLY);
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview, allow_empty_val)) {
            if (syms) {
                fsst_syms.PopLast();
            }
            owner.owned_u32_bufs.pop_back();
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(total_space));
        }
        out.encoding = tqex_gpu_store::TQEX_VNATIVE_SEG_DICT_FSST;
        out.bit_width = (hdr.mode == dict_fsst::DictFSSTMode::FSST_ONLY)
                            ? 0u
                            : hdr.dictionary_indices_width;
        out.has_symtable = mode_u8;
        out.seg_has_null =
            (seg->stats.statistics.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.num_entries = hdr.dict_count;
        out.empty_code = empty_code;
        out.packed_bytes =
            (hdr.mode == dict_fsst::DictFSSTMode::FSST_ONLY) ? 0u : static_cast<uint32_t>(idx_space);
        out.packed_ptr = (out.packed_bytes > 0u) ? (base + idx_dest) : nullptr;
        out.idx_count = hdr.dict_count;
        out.idx_ptr = ends_ptr;
        out.bytes_len = hdr.dict_size;
        out.bytes_ptr = (hdr.dict_size > 0u) ? (base + dict_dest) : nullptr;
        if (syms) {
            out.fsst_sym_table = syms->sym_table;
            out.fsst_sym_len = syms->sym_len;
            out.fsst_sym_utf8_len = syms->sym_utf8_len;
            out.fsst_sym_has_nl = syms->sym_has_nl;
        }
        return true;
    }

    if (ct == CompressionType::COMPRESSION_UNCOMPRESSED) {
        // Mandatory null-check on seg->GetSegmentState() before Cast<UncompressedStringSegmentState>().
        optional_ptr<CompressedSegmentState> seg_state = seg->GetSegmentState();
        if (seg_state) {
            const auto &ustr_state = seg_state->Cast<UncompressedStringSegmentState>();
            if (!ustr_state.on_disk_blocks.empty()) {
                // External >4 KB overflow blocks present: fail closed per-segment.
                return false;
            }
        }

        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 8u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        uint32_t dict_size = 0;
        uint32_t dict_end = 0;
        std::memcpy(&dict_size, base, 4u);
        std::memcpy(&dict_end, base + 4u, 4u);
        if (dict_end > seg_size || dict_size > dict_end) {
            return false;
        }
        const uint64_t offsets_end = 8ULL + static_cast<uint64_t>(seg_count) * sizeof(int32_t);
        if (offsets_end > static_cast<uint64_t>(dict_end - dict_size)) {
            return false;
        }

        // Scan offsets[0..seg_count-1]: reject any negative offset (>4 KB overflow marker)
        // and verify monotonic backwards offsets in [0 .. dict_size].
        const uint8_t *offsets_raw = base + 8u;
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(offsets_raw) & 3u) == 0u);
        uint32_t prev = 0u;
        for (idx_t i = 0; i < seg_count; ++i) {
            int32_t cur = 0;
            if (aligned4) {
                cur = reinterpret_cast<const int32_t *>(offsets_raw)[i];
            } else {
                std::memcpy(&cur, offsets_raw + i * sizeof(int32_t), sizeof(int32_t));
            }
            if (cur < 0) {
                // External >4 KB overflow marker: fail closed per-segment.
                return false;
            }
            const uint32_t cur_u = static_cast<uint32_t>(cur);
            if (cur_u < prev || cur_u > dict_size) {
                return false;
            }
            prev = cur_u;
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }

        const uint32_t *idx_ptr = nullptr;
        if (aligned4) {
            idx_ptr = reinterpret_cast<const uint32_t *>(offsets_raw);
        } else {
            owner.owned_u32_bufs.push_back(std::vector<uint32_t>(static_cast<size_t>(seg_count)));
            std::memcpy(owner.owned_u32_bufs.back().data(), offsets_raw,
                        static_cast<size_t>(seg_count) * sizeof(uint32_t));
            idx_ptr = owner.owned_u32_bufs.back().data();
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(dict_end));
        }
        out.encoding = tqex_gpu_store::TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK;
        out.bit_width = 0u;
        out.has_symtable = 0u;
        out.seg_has_null =
            (seg->stats.statistics.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.num_entries = 0u;
        out.empty_code = 0xFFFFFFFFu;
        out.packed_bytes = 0u;
        out.packed_ptr = nullptr;
        out.idx_count = static_cast<uint32_t>(seg_count);
        out.idx_ptr = idx_ptr;
        // Backwards layout: row i with offset offsets[i] lives at
        //   bytes_ptr + bytes_len - offsets[i] == base + dict_end - offsets[i].
        out.bytes_len = dict_size;
        out.bytes_ptr = (dict_size > 0u) ? (base + dict_end - dict_size) : nullptr;
        return true;
    }

    // Fail closed on COMPRESSION_ZSTD or any other unsupported encoding.
    return false;
}

// Per-segment fallback for COMPRESSION_UNCOMPRESSED VARCHAR segments containing external (>4 KB)
// overflow strings. Materializes ONLY that single segment into TQEX_VNATIVE_SEG_FALLBACK_FLAT
// without discarding fast compressed segments in other segments or RowGroups.
inline bool MaterializeUncompressedOverflowVarcharSegmentFlat(ColumnSegment *seg,
                                                              uint64_t row_start_out,
                                                              const BaseStatistics *rg_stats,
                                                              ColumnScanState &col_scan,
                                                              VarcharNativeSegmentBatch &out) {
    if (!seg || !seg->block || seg->segment_type != ColumnSegmentType::PERSISTENT ||
        seg->type.InternalType() != PhysicalType::VARCHAR ||
        seg->GetCompressionFunction().type != CompressionType::COMPRESSION_UNCOMPRESSED) {
        return false;
    }
    const idx_t seg_count = seg->count.load();
    if (seg_count == 0 || seg_count > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    BufferHandle pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
    const idx_t offset = seg->GetBlockOffset();
    const idx_t block_size = seg->GetBlockManager().GetBlockSize();
    if (offset >= block_size) {
        return false;
    }
    const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
    if (seg_size < 8u || seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const uint8_t *base = pin.Ptr() + offset;
    uint32_t dict_size = 0;
    uint32_t dict_end = 0;
    std::memcpy(&dict_size, base, 4u);
    std::memcpy(&dict_end, base + 4u, 4u);
    if (dict_end > seg_size || dict_size > dict_end) {
        return false;
    }
    const uint64_t offsets_end = 8ULL + static_cast<uint64_t>(seg_count) * sizeof(int32_t);
    if (offsets_end > static_cast<uint64_t>(dict_end - dict_size)) {
        return false;
    }

    const size_t orig_pins = out.owner.pins.size();
    const size_t orig_valid = out.owner.owned_valid_words.size();
    auto rollback_owner = [&]() {
        while (out.owner.pins.size() > orig_pins) {
            out.owner.pins.pop_back();
        }
        while (out.owner.owned_valid_words.size() > orig_valid) {
            out.owner.owned_valid_words.pop_back();
        }
    };

    ValiditySegmentView vview;
    if (!ReadValiditySegmentView(seg, rg_stats, col_scan, out.owner, vview)) {
        rollback_owner();
        return false;
    }

    std::vector<uint32_t> ends(static_cast<size_t>(seg_count) + 1u, 0u);
    std::vector<uint8_t> bytes;
    bytes.reserve(static_cast<size_t>(dict_size));

    const uint8_t *offsets_raw = base + 8u;
    uint32_t prev_abs = 0u;
    for (idx_t i = 0; i < seg_count; ++i) {
        int32_t cur_off = 0;
        std::memcpy(&cur_off, offsets_raw + i * sizeof(int32_t), sizeof(int32_t));
        if (cur_off == std::numeric_limits<int32_t>::min()) {
            rollback_owner();
            return false;
        }
        const uint32_t cur_abs =
            static_cast<uint32_t>(cur_off < 0 ? -cur_off : cur_off);
        if (cur_abs < prev_abs || cur_abs > dict_size) {
            rollback_owner();
            return false;
        }
        const uint32_t raw_len = cur_abs - prev_abs;
        prev_abs = cur_abs;

        if (!vview.RowIsValid(i)) {
            ends[static_cast<size_t>(i) + 1u] = static_cast<uint32_t>(bytes.size());
            continue;
        }

        if (cur_off >= 0) {
            if (bytes.size() + raw_len >
                static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                rollback_owner();
                return false;
            }
            if (raw_len > 0u) {
                const uint8_t *src = base + dict_end - cur_abs;
                bytes.insert(bytes.end(), src, src + raw_len);
            }
        } else {
            if (cur_abs < UncompressedStringStorage::BIG_STRING_MARKER_SIZE) {
                rollback_owner();
                return false;
            }
            Vector tmp_vec(LogicalType::VARCHAR, 1u);
            const string_t fetched = UncompressedStringStorage::FetchStringFromDict(
                *seg, dict_end, tmp_vec, const_cast<data_ptr_t>(base), cur_off, raw_len);
            const idx_t slen = fetched.GetSize();
            if (bytes.size() + static_cast<size_t>(slen) >
                static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                rollback_owner();
                return false;
            }
            if (slen > 0) {
                const uint8_t *src = reinterpret_cast<const uint8_t *>(fetched.GetData());
                bytes.insert(bytes.end(), src, src + slen);
            }
        }
        ends[static_cast<size_t>(i) + 1u] = static_cast<uint32_t>(bytes.size());
    }

    out.owned_flat_ends.push_back(std::move(ends));
    out.owned_flat_bytes.push_back(std::move(bytes));

    tqex_gpu_store::TqexVarcharNativeSegInput seg_in;
    std::memset(&seg_in, 0, sizeof(seg_in));
    seg_in.row_start = row_start_out;
    seg_in.row_count = static_cast<uint32_t>(seg_count);
    seg_in.encoding = tqex_gpu_store::TQEX_VNATIVE_SEG_FALLBACK_FLAT;
    seg_in.bit_width = 0u;
    seg_in.has_symtable = 0u;
    seg_in.seg_has_null =
        (seg->stats.statistics.CanHaveNull() ||
         vview.valid_kind != static_cast<uint8_t>(tqex_gpu_store::TQEX_VALID_ALL_VALID))
            ? 1u
            : 0u;
    seg_in.valid_kind = vview.valid_kind;
    seg_in.valid_bytes = vview.valid_bytes;
    seg_in.valid_bits_ptr = vview.valid_bits_ptr;
    seg_in.num_entries = 0u;
    seg_in.empty_code = 0xFFFFFFFFu;
    seg_in.idx_count = static_cast<uint32_t>(seg_count + 1u);
    seg_in.idx_ptr = out.owned_flat_ends.back().data();
    seg_in.bytes_len = static_cast<uint32_t>(out.owned_flat_bytes.back().size());
    seg_in.bytes_ptr =
        out.owned_flat_bytes.back().empty() ? nullptr : out.owned_flat_bytes.back().data();

    out.segs.push_back(seg_in);
    out.fallback_segments += 1u;
    if (seg_in.seg_has_null != 0u) {
        out.has_null = true;
    }
    return true;
}

// Reads all persistent VARCHAR segments belonging to a single RowGroup.
// When `allow_overflow_seg_fallback` is true, COMPRESSION_UNCOMPRESSED segments with >4 KB
// overflow strings fail closed PER-SEGMENT via MaterializeUncompressedOverflowVarcharSegmentFlat
// (incrementing `out.fallback_segments`) instead of dropping fast compressed segments.
inline bool ReadPersistentVarcharRowGroupSegments(RowGroup *rg, idx_t col_primary_idx,
                                                  ColumnScanState &col_scan,
                                                  uint64_t row_base_offset,
                                                  VarcharNativeSegmentBatch &out,
                                                  bool allow_overflow_seg_fallback = true) {
    if (!rg) {
        return false;
    }
    const idx_t rg_count = rg->count.load();
    if (rg->GetCommittedRowCount() != rg_count) {
        return false;
    }
    if (rg_count == 0) {
        return true;
    }
    if (!col_scan.current) {
        return false;
    }

    const size_t orig_segs = out.segs.size();
    const size_t orig_pins = out.owner.pins.size();
    const size_t orig_valid = out.owner.owned_valid_words.size();
    const size_t orig_u32 = out.owner.owned_u32_bufs.size();
    const FsstSymTablePool::Bookmark orig_fsst = out.fsst_syms.Save();
    const size_t orig_flat_ends = out.owned_flat_ends.size();
    const size_t orig_flat_bytes = out.owned_flat_bytes.size();
    const uint64_t orig_total = out.total_rows;
    const bool orig_has_null = out.has_null;
    const uint64_t orig_fb = out.fallback_segments;

    auto rollback = [&]() {
        out.segs.resize(orig_segs);
        while (out.owner.pins.size() > orig_pins) {
            out.owner.pins.pop_back();
        }
        while (out.owner.owned_valid_words.size() > orig_valid) {
            out.owner.owned_valid_words.pop_back();
        }
        while (out.owner.owned_u32_bufs.size() > orig_u32) {
            out.owner.owned_u32_bufs.pop_back();
        }
        out.fsst_syms.Restore(orig_fsst);
        while (out.owned_flat_ends.size() > orig_flat_ends) {
            out.owned_flat_ends.pop_back();
        }
        while (out.owned_flat_bytes.size() > orig_flat_bytes) {
            out.owned_flat_bytes.pop_back();
        }
        out.total_rows = orig_total;
        out.has_null = orig_has_null;
        out.fallback_segments = orig_fb;
    };

    if (!out.owner.direct_view_resolved) {
        AttachDirectReadOnlyFileView(rg->GetCollection().GetAttached(), out.owner);
    }
    if (!out.owner.rg_already_prefetched && out.owner.direct_view && out.owner.direct_block_manager) {
        detail::PrefetchColumnScanSegments(col_scan, out.owner.direct_view.get(),
                                           out.owner.direct_block_manager);
    }

    unique_ptr<BaseStatistics> rg_stats = rg->GetStatistics(col_primary_idx);
    const idx_t rg_start = rg->start;
    idx_t rg_rows_read = 0;

    for (ColumnSegment *seg = col_scan.current; seg;
         seg = col_scan.segment_tree ? col_scan.segment_tree->GetNextSegment(seg) : nullptr) {
        const idx_t scount = seg->count.load();
        if (scount == 0) {
            continue;
        }
        if (seg->start != rg_start + rg_rows_read || rg_rows_read + scount > rg_count) {
            rollback();
            return false;
        }
        tqex_gpu_store::TqexVarcharNativeSegInput seg_in;
        if (ReadPersistentVarcharSegment(seg, row_base_offset + rg_rows_read, rg_stats.get(),
                                         col_scan, out.owner, out.fsst_syms, seg_in)) {
            out.segs.push_back(seg_in);
            if (seg_in.seg_has_null != 0u) {
                out.has_null = true;
            }
        } else if (allow_overflow_seg_fallback &&
                   seg->segment_type == ColumnSegmentType::PERSISTENT &&
                   seg->GetCompressionFunction().type ==
                       CompressionType::COMPRESSION_UNCOMPRESSED &&
                   MaterializeUncompressedOverflowVarcharSegmentFlat(
                       seg, row_base_offset + rg_rows_read, rg_stats.get(), col_scan, out)) {
            // Per-segment fallback succeeded; out.fallback_segments incremented.
        } else {
            rollback();
            return false;
        }
        rg_rows_read += scount;
    }

    if (rg_rows_read != rg_count) {
        rollback();
        return false;
    }
    out.total_rows += static_cast<uint64_t>(rg_rows_read);
    return true;
}

inline bool ReadPersistentVarcharColumnSegmentsParallel(ClientContext &ctx, DuckTableEntry &dt,
                                                        StorageIndex col_idx,
                                                        VarcharNativeSegmentBatch &out,
                                                        bool allow_overflow_seg_fallback,
                                                        size_t max_threads) {
    out.Clear();
    if (!IsReadOnlyCheckpointedTableForSegments(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0) {
        return false;
    }
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    vector<StorageIndex> col_ids;
    col_ids.push_back(col_idx);
    TableScanState st;
    dt.GetStorage().InitializeScan(ctx, tx, st, col_ids, nullptr);
    RowGroup *rg0 = st.table_state.row_group;
    if (!rg0) {
        return false;
    }
    RowGroupCollection &coll = rg0->GetCollection();
    const idx_t col_primary = col_idx.GetPrimaryIndex();

    std::vector<RowGroup *> rgs;
    for (int64_t rg_idx = 0;; ++rg_idx) {
        RowGroup *rg = coll.GetRowGroup(rg_idx);
        if (!rg) {
            break;
        }
        const idx_t rg_count = rg->count.load();
        if (rg->GetCommittedRowCount() != rg_count) {
            return false;
        }
        if (rg_count > 0) {
            rgs.push_back(rg);
        }
    }
    if (rgs.empty()) {
        return false;
    }

    BlockManager *direct_bm = nullptr;
    std::shared_ptr<DirectReadOnlyFileView> direct_view =
        DirectReadOnlyFileView::AcquireForAttached(dt.ParentCatalog().GetAttached(), &direct_bm);

    const size_t num_rgs = rgs.size();
    const size_t hw_threads = static_cast<size_t>(std::thread::hardware_concurrency());
    const size_t direct_cap = std::min<size_t>(20u, std::max<size_t>(12u, hw_threads));
    const size_t thread_upper_cap = (direct_view && num_rgs >= 4u) ? direct_cap : 8u;
    const size_t capped_threads =
        std::max<size_t>(1u, std::min<size_t>(thread_upper_cap, max_threads));
    const size_t num_threads =
        (num_rgs >= 4u && capped_threads > 1u)
            ? std::min<size_t>(capped_threads, std::max<size_t>(1u, (num_rgs + 1u) / 2u))
            : 1u;

    if (num_threads <= 1u) {
        out.owner.direct_view = direct_view;
        out.owner.direct_block_manager = direct_bm;
        out.owner.direct_view_resolved = true;
        out.segs.reserve(num_rgs * 8u);
        try {
            for (size_t i = 0; i < num_rgs; ++i) {
                RowGroup *rg = rgs[i];
                const idx_t rg_count = rg->count.load();
                if (!RowGroupCollection::InitializeScanInRowGroup(st.table_state, coll, *rg, 0,
                                                                  rg->start + rg_count)) {
                    out.Clear();
                    return false;
                }
                if (!ReadPersistentVarcharRowGroupSegments(
                        rg, col_primary, st.table_state.column_scans[0],
                        static_cast<uint64_t>(rg->start), out, allow_overflow_seg_fallback)) {
                    out.Clear();
                    return false;
                }
            }
        } catch (...) {
            out.Clear();
            return false;
        }
        if (out.total_rows != total_rows) {
            out.Clear();
            return false;
        }
        return true;
    }

    std::deque<VarcharNativeSegmentBatch> worker_batches(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
        worker_batches[t].owner.direct_view = direct_view;
        worker_batches[t].owner.direct_block_manager = direct_bm;
        worker_batches[t].owner.direct_view_resolved = true;
    }
    std::atomic<bool> failed(false);

    auto worker_fn = [&](size_t t) {
        try {
            const size_t rg_begin = (num_rgs * t) / num_threads;
            const size_t rg_end = (num_rgs * (t + 1u)) / num_threads;
            if (rg_begin >= rg_end) {
                return;
            }
            VarcharNativeSegmentBatch &wbatch = worker_batches[t];
            wbatch.segs.reserve((rg_end - rg_begin) * 8u);

            vector<StorageIndex> local_col_ids;
            local_col_ids.push_back(col_idx);
            TableScanState local_st;
            local_st.Initialize(std::move(local_col_ids), ctx, nullptr);

            const bool use_prefetch = (direct_view && direct_bm != nullptr);
            static const size_t kPrefetchAhead = 16u;
            size_t prefetched_until = rg_begin;
            if (use_prefetch) {
                const size_t init_end = std::min<size_t>(rg_end, rg_begin + kPrefetchAhead);
                for (; prefetched_until < init_end; ++prefetched_until) {
                    if (failed.load(std::memory_order_relaxed)) {
                        return;
                    }
                    RowGroup *prg = rgs[prefetched_until];
                    const idx_t pcnt = prg->count.load();
                    if (RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll,
                                                                     *prg, 0, prg->start + pcnt)) {
                        detail::PrefetchColumnScanSegments(local_st.table_state.column_scans[0],
                                                           direct_view.get(), direct_bm);
                    }
                }
            }

            for (size_t i = rg_begin; i < rg_end; ++i) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                if (use_prefetch && prefetched_until < rg_end &&
                    prefetched_until < i + kPrefetchAhead) {
                    RowGroup *prg = rgs[prefetched_until];
                    const idx_t pcnt = prg->count.load();
                    if (RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll,
                                                                     *prg, 0, prg->start + pcnt)) {
                        detail::PrefetchColumnScanSegments(local_st.table_state.column_scans[0],
                                                           direct_view.get(), direct_bm);
                    }
                    ++prefetched_until;
                }
                RowGroup *rg = rgs[i];
                const idx_t rg_count = rg->count.load();
                if (!RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll, *rg,
                                                                  0, rg->start + rg_count)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                wbatch.owner.rg_already_prefetched = use_prefetch;
                if (!ReadPersistentVarcharRowGroupSegments(
                        rg, col_primary, local_st.table_state.column_scans[0],
                        static_cast<uint64_t>(rg->start), wbatch, allow_overflow_seg_fallback)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(num_threads - 1u);
    try {
        for (size_t t = 1u; t < num_threads; ++t) {
            threads.push_back(std::thread(worker_fn, t));
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t i = 0; i < threads.size(); ++i) {
            if (threads[i].joinable()) {
                threads[i].join();
            }
        }
        out.Clear();
        return false;
    }
    worker_fn(0u);
    for (size_t i = 0; i < threads.size(); ++i) {
        if (threads[i].joinable()) {
            threads[i].join();
        }
    }

    if (failed.load(std::memory_order_acquire)) {
        out.Clear();
        return false;
    }

    size_t total_segs = 0u;
    for (size_t t = 0; t < num_threads; ++t) {
        total_segs += worker_batches[t].segs.size();
    }
    out.segs.reserve(total_segs);
    for (size_t t = 0; t < num_threads; ++t) {
        out.AppendFrom(worker_batches[t]);
    }
    if (out.total_rows != total_rows) {
        out.Clear();
        return false;
    }
    return true;
}

inline bool ReadPersistentVarcharColumnSegments(ClientContext &ctx, DuckTableEntry &dt,
                                                StorageIndex col_idx,
                                                VarcharNativeSegmentBatch &out,
                                                bool allow_overflow_seg_fallback = true) {
    return ReadPersistentVarcharColumnSegmentsParallel(ctx, dt, col_idx, out,
                                                       allow_overflow_seg_fallback, 20u);
}

inline bool ReadPersistentVarcharRowGroupByIdx(ClientContext &ctx, RowGroupCollection &coll,
                                               uint32_t rg_idx, StorageIndex col_idx,
                                               bool rg_relative, VarcharNativeSegmentBatch &out,
                                               bool allow_overflow_seg_fallback = true) {
    out.Clear();
    RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(rg_idx));
    if (!rg) {
        return false;
    }
    const idx_t rg_count = rg->count.load();
    if (rg->GetCommittedRowCount() != rg_count) {
        return false;
    }
    if (rg_count == 0) {
        return true;
    }
    AttachDirectReadOnlyFileView(coll.GetAttached(), out.owner);
    vector<StorageIndex> col_ids;
    col_ids.push_back(col_idx);
    TableScanState st;
    st.Initialize(col_ids, ctx, nullptr);
    if (!RowGroupCollection::InitializeScanInRowGroup(st.table_state, coll, *rg, 0,
                                                      rg->start + rg_count)) {
        return false;
    }
    const uint64_t row_base = rg_relative ? 0ULL : static_cast<uint64_t>(rg->start);
    return ReadPersistentVarcharRowGroupSegments(rg, col_idx.GetPrimaryIndex(),
                                                 st.table_state.column_scans[0], row_base, out,
                                                 allow_overflow_seg_fallback);
}

} // namespace tqex
} // namespace duckdb

#endif // TQEX_PACKED_VARCHAR_130
