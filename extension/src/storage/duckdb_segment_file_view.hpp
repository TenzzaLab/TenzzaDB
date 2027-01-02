// SPDX-License-Identifier: Apache-2.0
// Isolated DuckDB 1.3.0 read-only persistent file view, pin owner, and validity segment reader.
// Strict -std=c++11; zero patches to third_party/duckdb; fail-closed on unsupported encodings.
#pragma once

#ifdef TENZZA_PACKED_VARCHAR_130

#include "compat/duckdb_host_cast.hpp"
#include "storage/table_cache_invalidation.hpp"
#include "storage/storage_workers.hpp"
#include "tenzza_storage_api.h"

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
namespace tenzza {

// ============================================================================
// Common Helpers: Checkpointed Read-Only Guard & FSST Symbol Table Importer
// ============================================================================

inline bool IsReadOnlyCheckpointedTableForSegments(ClientContext &ctx, DuckTableEntry &dt) {
    return IsTableCleanForGpuResidentCache(ctx, dt);
}

// ============================================================================
// Zero-Copy Read-Only Persistent File Block View (POSIX mmap, Fail-Closed)
// ============================================================================

class DirectReadOnlyFileView {
public:
    static inline bool IsEnabledByEnv() {
        const char *env = std::getenv("TENZZA_DIRECT_FILE_VIEW");
        if (env && env[0] == '0' && env[1] == '\0') {
            return false;
        }
        return true;
    }

    static inline bool IsVerifyAllBlocksEnabledByEnv() {
        const char *env = std::getenv("TENZZA_DIRECT_VERIFY_ALL_BLOCKS");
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
        if (!IsPersistentSingleFileStorage(attached)) {
            return std::shared_ptr<DirectReadOnlyFileView>();
        }
        StorageManager &manager = attached.GetStorageManager();
        if (manager.GetWALSize() != 0) {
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
    uint8_t valid_kind;             // TenzzaValidityKind
    uint32_t valid_bytes;           // byte length of valid_bits_ptr (when TENZZA_VALID_BITMASK)
    const uint64_t *valid_bits_ptr; // LSB-first packed uint64_t words (1 = valid, 0 = NULL)
    bool has_null;                  // true iff valid_kind != TENZZA_VALID_ALL_VALID

    ValiditySegmentView()
        : valid_kind(static_cast<uint8_t>(TENZZA_VALID_ALL_VALID)),
          valid_bytes(0u),
          valid_bits_ptr(nullptr),
          has_null(false) {}

    inline bool RowIsValid(idx_t rel_row) const {
        if (valid_kind == static_cast<uint8_t>(TENZZA_VALID_ALL_VALID)) {
            return true;
        }
        if (valid_kind == static_cast<uint8_t>(TENZZA_VALID_ALL_NULL)) {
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

} // namespace detail

// Reads per-segment validity metadata for `[data_seg->start, data_seg->start + data_seg->count)`.
// - Fast path: !CanHaveNull() -> TENZZA_VALID_ALL_VALID (0 pins, 0 bytes).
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
        out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_ALL_VALID);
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
            out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_ALL_VALID);
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.has_null = data_seg->stats.statistics.CanHaveNull();
            return true;
        }
        if (!any_const_null) {
            out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_ALL_VALID);
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.has_null = false;
            return true;
        }
        if (!any_const_valid && !any_empty) {
            out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_ALL_NULL);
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
                    out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_BITMASK);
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
        out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_ALL_VALID);
        out.valid_bytes = 0u;
        out.valid_bits_ptr = nullptr;
        out.has_null = false;
        return true;
    }
    if (all_zero) {
        owner.owned_valid_words.pop_back();
        out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_ALL_NULL);
        out.valid_bytes = 0u;
        out.valid_bits_ptr = nullptr;
        out.has_null = true;
        return true;
    }

    out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_BITMASK);
    out.valid_bytes = static_cast<uint32_t>(out_bytes);
    out.valid_bits_ptr = dst.data();
    out.has_null = true;
    return true;
}

} // namespace tenzza
} // namespace duckdb

#endif // TENZZA_PACKED_VARCHAR_130
