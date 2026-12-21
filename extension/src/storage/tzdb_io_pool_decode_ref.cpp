// SPDX-License-Identifier: Apache-2.0
// OS/POSIX I/O helpers, persistent thread pools, Zstd TLS context, CPU reference fallback
// decoders, and coalesced disk span planner for `.tzdb` storage.
// Strict -std=c++11; zero patches to third_party/duckdb.
#include "storage/tzdb_store_internal.hpp"

namespace duckdb {
namespace tenzza {
namespace tzdb_detail {

namespace {

uint64_t DetectHostTotalRamBytes() {
    static const uint64_t bytes = []() -> uint64_t {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        const long psize = ::sysconf(_SC_PAGESIZE);
        if (pages > 0L && psize > 0L) {
            return static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
        }
#endif
        return 0ULL;
    }();
    return bytes;
}

} // namespace

bool TzdbShouldUseDirectIo(uint64_t file_size) {
    const char *env = std::getenv("TENZZA_TZDB_DIRECT_IO");
    if (env && env[0] != '\0') {
        const std::string v = ToLowerAscii(std::string(env));
        if (v == "1" || v == "true" || v == "yes" || v == "on" || v == "always") {
            return true;
        }
        if (v == "0" || v == "false" || v == "no" || v == "off" || v == "never") {
            return false;
        }
    }
    // Preserve warm OS page-cache bandwidth when the container fits comfortably within half of
    // host physical RAM, and switch automatically to O_DIRECT for larger-than-RAM containers to
    // avoid page-cache thrashing during cold out-of-core scans.
    const uint64_t total_ram = DetectHostTotalRamBytes();
    if (total_ram > 0ULL && file_size <= (total_ram >> 1u)) {
        return false;
    }
    return true;
}

std::string ToLowerAscii(const std::string &s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool EqualsIgnoreCaseAscii(const std::string &a, const std::string &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0u; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca != cb && std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return true;
}

std::string TrimAscii(const std::string &s) {
    size_t b = 0u;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string StripTrailingSemicolons(const std::string &sql) {
    std::string s = TrimAscii(sql);
    while (!s.empty() && s.back() == ';') {
        s.pop_back();
        s = TrimAscii(s);
    }
    return s;
}

std::string FormatErrno(const char *op, int err_num) {
    std::string msg(op ? op : "io");
    msg += " failed: ";
    const char *desc = std::strerror(err_num);
    msg += (desc ? desc : "unknown error");
    return msg;
}

bool PreadAll(int fd, void *dst, size_t len, uint64_t file_offset, std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    uint8_t *p = static_cast<uint8_t *>(dst);
    size_t done = 0u;
    while (done < len) {
        const size_t want = static_cast<size_t>(
            std::min<uint64_t>(static_cast<uint64_t>(len - done), kMaxSinglePosixIoBytes));
        const ssize_t n =
            ::pread(fd, p + done, want, static_cast<off_t>(file_offset + static_cast<uint64_t>(done)));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = FormatErrno("pread", errno);
            return false;
        }
        if (n == 0) {
            err = "pread reached unexpected EOF";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
#else
    (void)fd;
    (void)dst;
    (void)len;
    (void)file_offset;
    err = "POSIX pread unsupported on this platform";
    return false;
#endif
}

bool PwriteAll(int fd, const void *src, size_t len, uint64_t file_offset, std::string &err) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const uint8_t *p = static_cast<const uint8_t *>(src);
    size_t done = 0u;
    while (done < len) {
        const size_t want = static_cast<size_t>(
            std::min<uint64_t>(static_cast<uint64_t>(len - done), kMaxSinglePosixIoBytes));
        const ssize_t n =
            ::pwrite(fd, p + done, want, static_cast<off_t>(file_offset + static_cast<uint64_t>(done)));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = FormatErrno("pwrite", errno);
            return false;
        }
        if (n == 0) {
            err = "pwrite made zero progress";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
#else
    (void)fd;
    (void)src;
    (void)len;
    (void)file_offset;
    err = "POSIX pwrite unsupported on this platform";
    return false;
#endif
}

bool StatFileInfo(const std::string &path, uint64_t &dev_out, uint64_t &ino_out,
                  uint64_t &size_out, int64_t &mtime_sec_out, int64_t &mtime_nsec_out) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    struct stat st;
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return false;
    }
    dev_out = static_cast<uint64_t>(st.st_dev);
    ino_out = static_cast<uint64_t>(st.st_ino);
    size_out = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    mtime_sec_out = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    mtime_nsec_out = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    mtime_sec_out = static_cast<int64_t>(st.st_mtim.tv_sec);
    mtime_nsec_out = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    return true;
#else
    (void)path;
    (void)dev_out;
    (void)ino_out;
    (void)size_out;
    (void)mtime_sec_out;
    (void)mtime_nsec_out;
    return false;
#endif
}

std::string CanonicalizePath(const std::string &path) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (path.empty()) {
        return path;
    }
    char resolved[PATH_MAX];
    if (::realpath(path.c_str(), resolved) != nullptr) {
        return std::string(resolved);
    }
    const size_t sep = path.find_last_of('/');
    if (sep != std::string::npos) {
        const std::string dir = (sep == 0u) ? "/" : path.substr(0u, sep);
        const std::string base = path.substr(sep + 1u);
        if (::realpath(dir.c_str(), resolved) != nullptr) {
            std::string out(resolved);
            if (!out.empty() && out.back() != '/') {
                out.push_back('/');
            }
            out += base;
            return out;
        }
    }
#endif
    return path;
}

void FsyncParentDirBestEffort(const std::string &path) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const size_t sep = path.find_last_of('/');
    const std::string dir =
        (sep == std::string::npos) ? std::string(".") : ((sep == 0u) ? std::string("/") : path.substr(0u, sep));
    int flags = O_RDONLY;
#ifdef O_DIRECTORY
    flags |= O_DIRECTORY;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int dfd = ::open(dir.c_str(), flags);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
#else
    (void)path;
#endif
}

void SplitPathDirStem(const std::string &path, std::string &dir_out, std::string &stem_out) {
    const size_t sep = path.find_last_of('/');
    std::string fname;
    if (sep == std::string::npos) {
        dir_out = ".";
        fname = path;
    } else {
        dir_out = (sep == 0u) ? "/" : path.substr(0u, sep);
        fname = path.substr(sep + 1u);
    }
    const size_t dot = fname.find_last_of('.');
    if (dot != std::string::npos && dot > 0u) {
        stem_out = fname.substr(0u, dot);
    } else {
        stem_out = fname;
    }
}

uint64_t GetStripeFlushThresholdBytes() {
    const char *env = std::getenv("TENZZA_TZDB_STRIPE_FLUSH_MB");
    if (env && env[0]) {
        const long long mb = std::atoll(env);
        if (mb >= 1LL) {
            return static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
        }
    }
    uint64_t host_ram = 16ULL * 1024ULL * 1024ULL * 1024ULL;
#if defined(__linux__) && defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_sz > 0) {
        host_ram = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    }
#endif
    const uint64_t min_bytes = 256ULL * 1024ULL * 1024ULL;
    // Cap active in-memory stripe to <= 384 MiB (100% column-contiguous per stripe) so background
    // pwrite + sync_file_range overlaps writeback with encoding without fragmenting into tiny
    // stripes or stalling encode workers on depth-1 stripe flushes.
    const uint64_t cap = 384ULL * 1024ULL * 1024ULL;
    const uint64_t frac = host_ram / 8ULL;
    return std::max<uint64_t>(min_bytes, std::min<uint64_t>(cap, frac));
}

size_t GetEffectiveCpuBudget() {
    size_t hw = static_cast<size_t>(std::thread::hardware_concurrency());
    if (hw == 0u) hw = 8u;
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int aff = CPU_COUNT(&mask);
        if (aff > 0) {
            hw = std::min<size_t>(hw, static_cast<size_t>(aff));
        }
    }
#endif
    const char *env_cores = std::getenv("TENZZA_MAX_CPU_CORES");
    if (env_cores && env_cores[0]) {
        const long long n = std::atoll(env_cores);
        if (n >= 1LL) {
            hw = std::min<size_t>(hw, static_cast<size_t>(n));
        }
    }
    const char *env_thr = std::getenv("TENZZA_MAX_CPU_THREADS");
    if (env_thr && env_thr[0]) {
        const long long n = std::atoll(env_thr);
        if (n >= 1LL) {
            hw = std::min<size_t>(hw, static_cast<size_t>(n));
        }
    }
    return std::max<size_t>(1u, hw);
}

bool HasExplicitTzdbLoadThreadsEnv() {
    const char *env = std::getenv("TENZZA_TZDB_LOAD_THREADS");
    if (!env || !env[0]) {
        env = std::getenv("BENCH_TENZZA_LOAD_THREADS");
    }
    return (env && env[0] && std::atoll(env) >= 1LL);
}

size_t GetTzdbLoadThreads() {
    const size_t cpu_cap = std::min<size_t>(32u, GetEffectiveCpuBudget());
    const char *env = std::getenv("TENZZA_TZDB_LOAD_THREADS");
    if (!env || !env[0]) {
        env = std::getenv("BENCH_TENZZA_LOAD_THREADS");
    }
    if (env && env[0]) {
        const long long n = std::atoll(env);
        if (n >= 1LL) {
            return std::min<size_t>(cpu_cap, static_cast<size_t>(n));
        }
    }
    return cpu_cap;
}

size_t &ScopedWriteThreadsCapSlot() {
    thread_local size_t g_scoped_write_threads_cap = 0u;
    return g_scoped_write_threads_cap;
}

size_t GetMaxConcurrentGpuEncoders() {
    const char *env = std::getenv("TENZZA_TZDB_MAX_GPU_ENCODERS");
    if (env && env[0]) {
        const long long n = std::atoll(env);
        if (n >= 1LL) {
            return static_cast<size_t>(std::min<long long>(16LL, n));
        }
    }
    return kDefaultMaxGpuEncoders;
}

std::string EscapeSqlSingleQuoted(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\'') {
            out.push_back('\'');
            out.push_back('\'');
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

// ============================================================================
// Built-in Zero-Dependency CPU Reference Fallback Decoders & Thread Pools
// ============================================================================

namespace {

int32_t FallbackCpuLz4Raw(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    uint32_t sp = 0u;
    uint32_t dp = 0u;
    while (sp < src_len) {
        const uint8_t tok = src[sp++];
        uint64_t lit = tok >> 4u;
        if (lit == 15u) {
            for (;;) {
                if (sp >= src_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint8_t ex = src[sp++];
                lit += ex;
                if (lit > static_cast<uint64_t>(src_len - sp)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                if (ex != 255u) break;
            }
        }
        if (lit > static_cast<uint64_t>(src_len - sp)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        if (lit > static_cast<uint64_t>(dst_len - dp)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        if (lit > 0u) {
            std::memcpy(dst + dp, src + sp, static_cast<size_t>(lit));
            sp += static_cast<uint32_t>(lit);
            dp += static_cast<uint32_t>(lit);
        }
        if (sp == src_len) break;
        if (src_len - sp < 2u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t off = ReadU16Le(src + sp);
        sp += 2u;
        if (off == 0u || off > dp) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        uint64_t mlen = static_cast<uint64_t>(tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            for (;;) {
                if (sp >= src_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint8_t ex = src[sp++];
                mlen += ex;
                if (mlen > static_cast<uint64_t>(dst_len - dp)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                if (ex != 255u) break;
            }
        }
        if (mlen > static_cast<uint64_t>(dst_len - dp)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        const uint32_t msrc = dp - off;
        for (uint32_t k = 0u; k < static_cast<uint32_t>(mlen); ++k) {
            dst[dp + k] = dst[msrc + k];
        }
        dp += static_cast<uint32_t>(mlen);
    }
    return (sp == src_len && dp == dst_len) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
}

int32_t FallbackCpuRans32(const uint8_t *src, uint32_t src_len, uint8_t *dst, uint32_t dst_len) {
    if (dst_len == 0u) {
        return (src_len == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    if (src_len < TZDB_RANS32_HEADER_BYTES) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    const uint32_t raw_size = tzdb_read_u32_le(src);
    if (raw_size != dst_len) {
        return (raw_size > dst_len) ? TENZZA_CODEC_ERR_OUTPUT_OVERFLOW : TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    uint16_t freq[256];
    uint16_t cdf[257];
    uint8_t sym_lut[TZDB_RANS32_M];
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        freq[s] = ReadU16Le(src + 4u + (s << 1u));
        cdf[s] = static_cast<uint16_t>(acc);
        for (uint32_t k = 0u; k < freq[s] && (acc + k) < TZDB_RANS32_M; ++k) {
            sym_lut[acc + k] = static_cast<uint8_t>(s);
        }
        acc += freq[s];
    }
    cdf[256] = static_cast<uint16_t>(acc);
    if (acc != TZDB_RANS32_M) return TENZZA_CODEC_ERR_CORRUPT_INPUT;

    uint32_t states[TZDB_RANS32_LANES];
    uint32_t lane_off[TZDB_RANS32_LANES + 1u];
    uint64_t total_words = 0ULL;
    for (uint32_t k = 0u; k < TZDB_RANS32_LANES; ++k) {
        states[k] = tzdb_read_u32_le(src + 516u + (k << 2u));
        if (states[k] < TZDB_RANS32_L) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t cnt = tzdb_read_u32_le(src + 644u + (k << 2u));
        if (total_words > 0xFFFFFFFFULL - cnt) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        lane_off[k] = static_cast<uint32_t>(total_words);
        total_words += cnt;
    }
    lane_off[TZDB_RANS32_LANES] = static_cast<uint32_t>(total_words);
    if (static_cast<uint64_t>(TZDB_RANS32_HEADER_BYTES) + (total_words << 1u) !=
        static_cast<uint64_t>(src_len)) {
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    const uint8_t *words_base = src + TZDB_RANS32_HEADER_BYTES;
    for (uint32_t lane = 0u; lane < TZDB_RANS32_LANES; ++lane) {
        uint32_t st = states[lane];
        uint32_t wpos = lane_off[lane];
        const uint32_t wend = lane_off[lane + 1u];
        for (uint32_t pos = lane; pos < dst_len; pos += TZDB_RANS32_LANES) {
            const uint32_t slot = st & (TZDB_RANS32_M - 1u);
            const uint8_t sym = sym_lut[slot];
            dst[pos] = sym;
            st = static_cast<uint32_t>(freq[sym]) * (st >> TZDB_RANS32_LOG_M) +
                 (slot - static_cast<uint32_t>(cdf[sym]));
            if (st < TZDB_RANS32_L) {
                if (wpos >= wend) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t w = ReadU16Le(words_base + (wpos << 1u));
                ++wpos;
                st = (st << 16u) | w;
            }
        }
        if (st != TZDB_RANS32_L || wpos != wend) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    return TENZZA_CODEC_OK;
}

} // namespace

ThreadLocalZstdCtx::ThreadLocalZstdCtx()
    : cctx(nullptr),
      cctx_small(nullptr),
      probe_cctx(nullptr),
      dctx(nullptr),
      cctx_lvl(std::numeric_limits<int>::min()),
      cctx_wlog(-1),
      cctx_small_lvl(std::numeric_limits<int>::min()),
      str_gen(0u),
      fixed_gen(0u) {}

ThreadLocalZstdCtx::~ThreadLocalZstdCtx() {
    if (cctx) {
        duckdb_zstd::ZSTD_freeCCtx(cctx);
        cctx = nullptr;
    }
    if (cctx_small) {
        duckdb_zstd::ZSTD_freeCCtx(cctx_small);
        cctx_small = nullptr;
    }
    if (probe_cctx) {
        duckdb_zstd::ZSTD_freeCCtx(probe_cctx);
        probe_cctx = nullptr;
    }
    if (dctx) {
        duckdb_zstd::ZSTD_freeDCtx(dctx);
        dctx = nullptr;
    }
}

duckdb_zstd::ZSTD_CCtx *ThreadLocalZstdCtx::EnsureCCtx(int lvl, int wlog) {
    if (!cctx) {
        cctx = duckdb_zstd::ZSTD_createCCtx();
        cctx_lvl = std::numeric_limits<int>::min();
        cctx_wlog = -1;
    }
    if (cctx && (cctx_lvl != lvl || cctx_wlog != wlog)) {
        duckdb_zstd::ZSTD_CCtx_reset(cctx, duckdb_zstd::ZSTD_reset_session_and_parameters);
        duckdb_zstd::ZSTD_CCtx_setParameter(cctx, duckdb_zstd::ZSTD_c_compressionLevel, lvl);
        duckdb_zstd::ZSTD_CCtx_setParameter(cctx, duckdb_zstd::ZSTD_c_windowLog, wlog);
        duckdb_zstd::ZSTD_CCtx_setParameter(cctx, duckdb_zstd::ZSTD_c_checksumFlag, 0);
        cctx_lvl = lvl;
        cctx_wlog = wlog;
    }
    return cctx;
}

duckdb_zstd::ZSTD_CCtx *ThreadLocalZstdCtx::EnsureSmallCCtx(int lvl) {
    if (!cctx_small) {
        cctx_small = duckdb_zstd::ZSTD_createCCtx();
        cctx_small_lvl = std::numeric_limits<int>::min();
    }
    if (cctx_small && cctx_small_lvl != lvl) {
        duckdb_zstd::ZSTD_CCtx_reset(cctx_small,
                                     duckdb_zstd::ZSTD_reset_session_and_parameters);
        duckdb_zstd::ZSTD_CCtx_setParameter(cctx_small, duckdb_zstd::ZSTD_c_compressionLevel,
                                            lvl);
        duckdb_zstd::ZSTD_CCtx_setParameter(cctx_small, duckdb_zstd::ZSTD_c_windowLog, 17);
        duckdb_zstd::ZSTD_CCtx_setParameter(cctx_small, duckdb_zstd::ZSTD_c_checksumFlag, 0);
        cctx_small_lvl = lvl;
    }
    return cctx_small;
}

duckdb_zstd::ZSTD_CCtx *ThreadLocalZstdCtx::EnsureProbeCCtx() {
    if (!probe_cctx) {
        probe_cctx = duckdb_zstd::ZSTD_createCCtx();
        if (probe_cctx) {
            duckdb_zstd::ZSTD_CCtx_setParameter(probe_cctx, duckdb_zstd::ZSTD_c_compressionLevel,
                                                1);
            duckdb_zstd::ZSTD_CCtx_setParameter(probe_cctx, duckdb_zstd::ZSTD_c_windowLog, 12);
            duckdb_zstd::ZSTD_CCtx_setParameter(probe_cctx, duckdb_zstd::ZSTD_c_checksumFlag,
                                                0);
        }
    }
    return probe_cctx;
}

duckdb_zstd::ZSTD_DCtx *ThreadLocalZstdCtx::EnsureDCtx() {
    if (!dctx) {
        dctx = duckdb_zstd::ZSTD_createDCtx();
    }
    return dctx;
}

ThreadLocalZstdCtx &GetThreadLocalZstdCtx() {
    thread_local ThreadLocalZstdCtx ctx;
    return ctx;
}

struct TzdbThreadPool::Batch {
    size_t total;
    size_t max_workers;
    std::atomic<size_t> next;
    std::atomic<size_t> done;
    std::atomic<size_t> active_workers;
    const std::function<void(size_t)> *fn;
    std::mutex wait_mu;
    std::condition_variable wait_cv;
    Batch(size_t t, size_t mw, const std::function<void(size_t)> *f)
        : total(t), max_workers(mw), next(0u), done(0u), active_workers(0u), fn(f) {}
};

TzdbThreadPool::TzdbThreadPool(size_t max_workers) {
    const size_t hw = GetEffectiveCpuBudget();
    num_workers_ = std::min<size_t>(max_workers, hw);
    for (size_t i = 0u; i < num_workers_; ++i) {
        std::thread([this]() { WorkerLoop(); }).detach();
    }
}

void TzdbThreadPool::ParallelFor(size_t total, const std::function<void(size_t)> &fn,
                                 size_t max_concurrency) {
    if (total == 0u) return;
    const size_t max_bg =
        (max_concurrency == 0u)
            ? num_workers_
            : ((max_concurrency > 1u) ? std::min<size_t>(num_workers_, max_concurrency - 1u)
                                      : 0u);
    if (total <= 1u || max_bg == 0u) {
        for (size_t i = 0u; i < total; ++i) fn(i);
        return;
    }
    Batch batch(total, max_bg, &fn);
    {
        std::lock_guard<std::mutex> lk(mu_);
        batches_.push_back(&batch);
    }
    const size_t wake = std::min<size_t>(total - 1u, max_bg);
    if (wake >= num_workers_) {
        cv_.notify_all();
    } else {
        for (size_t w = 0u; w < wake; ++w) {
            cv_.notify_one();
        }
    }
    for (;;) {
        const size_t idx = batch.next.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= total) break;
        fn(idx);
        batch.done.fetch_add(1u, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = batches_.begin(); it != batches_.end(); ++it) {
            if (*it == &batch) {
                batches_.erase(it);
                break;
            }
        }
    }
    {
        std::unique_lock<std::mutex> dlk(batch.wait_mu);
        batch.wait_cv.wait(dlk, [&]() {
            return batch.done.load(std::memory_order_acquire) >= total &&
                   batch.active_workers.load(std::memory_order_acquire) == 0u;
        });
    }
}

void TzdbThreadPool::WorkerLoop() {
    for (;;) {
        Batch *b = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() {
                for (size_t i = 0u; i < batches_.size(); ++i) {
                    if (batches_[i]->next.load(std::memory_order_relaxed) <
                            batches_[i]->total &&
                        batches_[i]->active_workers.load(std::memory_order_relaxed) <
                            batches_[i]->max_workers) {
                        return true;
                    }
                }
                return false;
            });
            for (size_t i = 0u; i < batches_.size(); ++i) {
                Batch *cand = batches_[i];
                if (cand->next.load(std::memory_order_relaxed) < cand->total &&
                    cand->active_workers.load(std::memory_order_relaxed) < cand->max_workers) {
                    cand->active_workers.fetch_add(1u, std::memory_order_acq_rel);
                    b = cand;
                    break;
                }
            }
        }
        if (!b) continue;
        for (;;) {
            const size_t idx = b->next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= b->total) break;
            (*b->fn)(idx);
            b->done.fetch_add(1u, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> dlk(b->wait_mu);
            b->active_workers.fetch_sub(1u, std::memory_order_release);
            b->wait_cv.notify_one();
        }
    }
}

TzdbThreadPool &TzdbDecompPool() {
    static TzdbThreadPool *inst = []() {
        const size_t eff = GetEffectiveCpuBudget();
        const size_t n = std::min<size_t>(32u, std::max<size_t>(1u, eff));
        return new TzdbThreadPool(n);
    }();
    return *inst;
}

TzdbThreadPool &TzdbIoPool() {
    static TzdbThreadPool *inst = []() {
        const size_t eff = GetEffectiveCpuBudget();
        const size_t n = std::min<size_t>(16u, std::max<size_t>(2u, eff));
        return new TzdbThreadPool(n);
    }();
    return *inst;
}

TzdbThreadPool &TzdbPointReadPool() {
    static TzdbThreadPool *inst = []() {
        const size_t eff = GetEffectiveCpuBudget();
        const size_t bg = (eff > 1u) ? std::min<size_t>(7u, eff - 1u) : 0u;
        return new TzdbThreadPool(bg);
    }();
    return *inst;
}

TzdbAsyncWorkPool::TzdbAsyncWorkPool(size_t max_workers) : max_workers_(max_workers), spawned_(0u) {}

bool TzdbAsyncWorkPool::Submit(std::function<void()> fn) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (idle_ == 0u && spawned_ < max_workers_) {
            try {
                std::thread([this]() { WorkerLoop(); }).detach();
                ++spawned_;
            } catch (...) {
                if (spawned_ == 0u) {
                    return false;
                }
            }
        }
        tasks_.push_back(std::move(fn));
    }
    cv_.notify_one();
    return true;
}

void TzdbAsyncWorkPool::WorkerLoop() {
    for (;;) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lk(mu_);
            ++idle_;
            cv_.wait(lk, [this]() { return !tasks_.empty(); });
            --idle_;
            task = std::move(tasks_.front());
            tasks_.pop_front();
        }
        task();
    }
}

TzdbAsyncWorkPool &TzdbEncodePool() {
    static TzdbAsyncWorkPool *inst = []() {
        const size_t eff = GetEffectiveCpuBudget();
        const size_t n = std::min<size_t>(32u, std::max<size_t>(1u, eff));
        return new TzdbAsyncWorkPool(n);
    }();
    return *inst;
}

bool TzdbGpuSupportsZstd() {
    const char *force_cpu = std::getenv("BENCH_TENZZA_TZDB_CPU_ZSTD");
    if (force_cpu && force_cpu[0] == '1') {
        return false;
    }
    // Multi-core host libzstd (BMI2/AVX-512) outpaces the single-lane portable GPU Zstd kernel
    // on large 512 KiB outer blocks; enable GPU Zstd for .tzdb streaming when explicitly opted in.
    const char *force_gpu = std::getenv("BENCH_TENZZA_TZDB_GPU_ZSTD");
    if (!force_gpu || force_gpu[0] != '1') {
        return false;
    }
    static std::atomic<int> s_state(-1);
    const int cur = s_state.load(std::memory_order_acquire);
    if (cur >= 0) {
        return cur != 0;
    }
    const auto &papi = GetPrimitivesApi();
    if (papi.HasGpuCodecApi() && papi.gpu_codec_probe) {
        const uint32_t caps = papi.gpu_codec_probe();
        const int sup = ((caps & TENZZA_CODEC_CAP_ZSTD) != 0u) ? 1 : 0;
        s_state.store(sup, std::memory_order_release);
        return sup != 0;
    }
    return false;
}

bool UseFastCpuTzdbEncoder(uint32_t outer_codec_pref) {
    const char *env = std::getenv("BENCH_TENZZA_TZDB_ENCODER");
    if (env && env[0] != '\0') {
        if (std::strcmp(env, "gpu") == 0 || std::strcmp(env, "GPU") == 0) {
            return false;
        }
        if (std::strcmp(env, "cpu") == 0 || std::strcmp(env, "CPU") == 0) {
            return true;
        }
    }
    return outer_codec_pref == TENZZA_TZDB_OUTER_PREF_AUTO ||
           outer_codec_pref == TENZZA_TZDB_OUTER_PREF_ZSTD ||
           outer_codec_pref == TENZZA_TZDB_OUTER_PREF_LZ4_RAW ||
           outer_codec_pref == TENZZA_TZDB_OUTER_PREF_NONE;
}

int32_t FallbackCpuBlockDecompress(int32_t codec, const uint8_t *src, uint32_t src_bytes,
                                   uint8_t *dst, uint32_t expected_dst_bytes) {
    if (codec == TENZZA_CODEC_NONE) {
        if (src_bytes != expected_dst_bytes) {
            return (src_bytes > expected_dst_bytes) ? TENZZA_CODEC_ERR_OUTPUT_OVERFLOW
                                                    : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (src_bytes > 0u) std::memcpy(dst, src, src_bytes);
        return TENZZA_CODEC_OK;
    }
    if (codec == TENZZA_CODEC_LZ4_RAW) {
        if (expected_dst_bytes == 0u) {
            return (src_bytes == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const int dec = duckdb_lz4::LZ4_decompress_safe(
            reinterpret_cast<const char *>(src), reinterpret_cast<char *>(dst),
            static_cast<int>(src_bytes), static_cast<int>(expected_dst_bytes));
        if (dec < 0) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        return (static_cast<uint32_t>(dec) == expected_dst_bytes) ? TENZZA_CODEC_OK
                                                                  : TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    if (codec == TENZZA_CODEC_ZSTD) {
        if (expected_dst_bytes == 0u) {
            return (src_bytes == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        duckdb_zstd::ZSTD_DCtx *dctx = GetThreadLocalZstdCtx().EnsureDCtx();
        const size_t res = dctx ? duckdb_zstd::ZSTD_decompressDCtx(
                                      dctx, dst, expected_dst_bytes, src, src_bytes)
                                : duckdb_zstd::ZSTD_decompress(dst, expected_dst_bytes, src,
                                                               src_bytes);
        if (duckdb_zstd::ZSTD_isError(res)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        return (static_cast<uint32_t>(res) == expected_dst_bytes) ? TENZZA_CODEC_OK
                                                                  : TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    if (codec == TENZZA_CODEC_RANS_32) {
        return FallbackCpuRans32(src, src_bytes, dst, expected_dst_bytes);
    }
    if (codec == TENZZA_CODEC_LZ4_RANS) {
        if (expected_dst_bytes == 0u) {
            return (src_bytes == 0u) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (src_bytes < TZDB_RANS32_HEADER_BYTES) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        const uint32_t rans_raw = tzdb_read_u32_le(src);
        const uint64_t max_lz4 =
            static_cast<uint64_t>(expected_dst_bytes) + (expected_dst_bytes / 255u) + 32u;
        if (rans_raw < 4u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        if (rans_raw > max_lz4) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        std::vector<uint8_t> tmp(rans_raw);
        const int32_t rc = FallbackCpuRans32(src, src_bytes, tmp.data(), rans_raw);
        if (rc != TENZZA_CODEC_OK) return rc;
        const uint32_t lz4_len = tzdb_read_u32_le(tmp.data());
        if (lz4_len != rans_raw - 4u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        return FallbackCpuLz4Raw(tmp.data() + 4u, lz4_len, dst, expected_dst_bytes);
    }
    return TENZZA_CODEC_ERR_UNSUPPORTED;
}

bool DecompressTzdbOuterCpuSerial(uint8_t outer_codec, const uint8_t *src, uint32_t src_bytes,
                                  uint8_t *dst, uint32_t expected_uncompressed_bytes,
                                  std::string &err) {
    if (expected_uncompressed_bytes == 0u) {
        if (src_bytes != 0u) {
            err = "tzdb outer blob expected 0 bytes but received non-empty payload";
            return false;
        }
        return true;
    }
    if (!src || !dst) {
        err = "tzdb outer decompress received null buffer";
        return false;
    }
    if (outer_codec == TENZZA_CODEC_NONE) {
        if (src_bytes != expected_uncompressed_bytes) {
            err = "tzdb raw outer payload size mismatch";
            return false;
        }
        std::memcpy(dst, src, src_bytes);
        return true;
    }
    if (src_bytes < sizeof(TzdbOuterFrameHeader)) {
        err = "tzdb outer frame truncated";
        return false;
    }
    TzdbOuterFrameHeader fhdr;
    std::memcpy(&fhdr, src, sizeof(fhdr));
    if (fhdr.magic != TZDB_OUTER_FRAME_MAGIC || fhdr.num_blocks == 0u ||
        fhdr.uncompressed_bytes != expected_uncompressed_bytes) {
        err = "tzdb outer frame header invalid";
        return false;
    }
    const uint64_t hdr_total =
        sizeof(TzdbOuterFrameHeader) +
        static_cast<uint64_t>(fhdr.num_blocks) * sizeof(TzdbOuterBlockDesc);
    if (hdr_total > src_bytes) {
        err = "tzdb outer frame block table truncated";
        return false;
    }
    const uint8_t *pay_base = src + hdr_total;
    const uint64_t pay_avail = static_cast<uint64_t>(src_bytes) - hdr_total;
    uint32_t dst_pos = 0u;
    for (uint32_t b = 0u; b < fhdr.num_blocks; ++b) {
        TzdbOuterBlockDesc bd;
        std::memcpy(&bd, src + sizeof(fhdr) + static_cast<size_t>(b) * sizeof(bd), sizeof(bd));
        if (static_cast<uint64_t>(bd.payload_offset) > pay_avail ||
            static_cast<uint64_t>(bd.compressed_bytes) > pay_avail - bd.payload_offset ||
            bd.uncompressed_bytes > expected_uncompressed_bytes - dst_pos) {
            err = "tzdb outer micro-block out of bounds";
            return false;
        }
        const int32_t rc = FallbackCpuBlockDecompress(
            static_cast<int32_t>(bd.codec), pay_base + bd.payload_offset, bd.compressed_bytes,
            dst + dst_pos, bd.uncompressed_bytes);
        if (rc != TENZZA_CODEC_OK) {
            err = "tzdb CPU outer decompress failed with status " + std::to_string(rc);
            return false;
        }
        dst_pos += bd.uncompressed_bytes;
    }
    if (dst_pos != expected_uncompressed_bytes) {
        err = "tzdb outer decompress byte count mismatch";
        return false;
    }
    return true;
}

void WriteValidMaskFallback(uint64_t *dst_valid_bits, uint32_t row_count, uint8_t validity_mode,
                            const uint8_t *src_valid_bytes) {
    if (!dst_valid_bits || row_count == 0u) return;
    const uint32_t words = (row_count + 63u) / 64u;
    if (validity_mode == TZDB_VAL_ALL_VALID) {
        for (uint32_t w = 0u; w < words; ++w) dst_valid_bits[w] = 0xFFFFFFFFFFFFFFFFULL;
        const uint32_t tail = row_count & 63u;
        if (tail != 0u) dst_valid_bits[words - 1u] = (1ULL << tail) - 1ULL;
    } else if (validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
    } else if (src_valid_bytes != nullptr) {
        std::memcpy(dst_valid_bits, src_valid_bytes, static_cast<size_t>(words) * 8u);
    }
}

int32_t FallbackCpuDecodeFixedChunk(const TzdbFixedDecodeChunkDesc *desc, const uint8_t *src_chunk,
                                    void *dst_values, uint64_t *dst_valid_bits,
                                    bool allow_parallel_blocks) {
    if (!desc) return TENZZA_CODEC_ERR_INVALID_ARG;
    const uint32_t eb = desc->elem_bytes;
    if (eb != 1u && eb != 2u && eb != 4u && eb != 8u && eb != 16u) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    if (desc->row_count == 0u) return TENZZA_CODEC_OK;
    if (!dst_values) return TENZZA_CODEC_ERR_INVALID_ARG;

    uint8_t *out = static_cast<uint8_t *>(dst_values);
    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(out, 0, static_cast<size_t>(desc->row_count) * eb);
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TENZZA_CODEC_OK;
    }
    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TENZZA_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (desc->uncompressed_bytes > 0u && !src_chunk) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        std::string outer_err;
        if (!DecompressTzdbOuterCpu(desc->outer_codec, src_chunk, desc->compressed_bytes,
                                    inner.data(), desc->uncompressed_bytes, outer_err,
                                    allow_parallel_blocks)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        in = inner.data();
    }
    const uint32_t in_len = desc->uncompressed_bytes;
    const uint32_t vbytes =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
    if (vbytes > in_len) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    const uint8_t *vptr =
        (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
    WriteValidMaskFallback(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
    if (desc->inner_codec == TZDB_INNER_CONSTANT) {
        const uint32_t need = (eb == 16u) ? 16u : 8u;
        if (in_len < need + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            std::memcpy(out + static_cast<size_t>(r) * eb, in, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_RAW_FIXED) {
        TzdbInnerRawFixedHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t need = sizeof(hdr) + static_cast<uint64_t>(desc->row_count) * eb;
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || need + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        std::memcpy(out, in + sizeof(hdr), static_cast<size_t>(desc->row_count) * eb);
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_RLE) {
        TzdbInnerRleHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t vals_padded = tzdb_align_up_u32(hdr.num_runs * eb, 4u);
        const uint64_t need =
            sizeof(hdr) + vals_padded + static_cast<uint64_t>(hdr.num_runs) * 4ULL;
        if (hdr.num_runs == 0u || hdr.num_rows != desc->row_count || hdr.elem_bytes != eb ||
            need + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *vals = in + sizeof(hdr);
        const uint8_t *lens = vals + vals_padded;
        uint32_t row = 0u;
        for (uint32_t run = 0u; run < hdr.num_runs; ++run) {
            const uint32_t rlen = tzdb_read_u32_le(lens + static_cast<size_t>(run) * 4u);
            if (rlen > desc->row_count - row) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            const uint8_t *vp = vals + static_cast<size_t>(run) * eb;
            for (uint32_t k = 0u; k < rlen; ++k) {
                std::memcpy(out + static_cast<size_t>(row + k) * eb, vp, eb);
            }
            row += rlen;
        }
        return (row == desc->row_count) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }
    if (desc->inner_codec == TZDB_INNER_FOR_BP) {
        TzdbInnerForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(desc->row_count, hdr.bit_width);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        uint64_t base_u64 = 0ULL;
        std::memcpy(&base_u64, &hdr.base_val, 8u);
        const uint8_t *packed = in + sizeof(hdr);
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint64_t val = base_u64 + tzdb_unpack_u64(packed, r, hdr.bit_width);
            std::memcpy(out + static_cast<size_t>(r) * eb, &val, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DELTA_FOR_BP) {
        TzdbInnerDeltaForBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t nd = (desc->row_count > 1u) ? (desc->row_count - 1u) : 0u;
        const uint32_t pbytes = tzdb_bitpack_bytes_u64(nd, hdr.bit_width);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.bit_width > 64u ||
            sizeof(hdr) + pbytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        uint64_t acc = 0ULL;
        uint64_t min_d = 0ULL;
        std::memcpy(&acc, &hdr.first_val, 8u);
        std::memcpy(&min_d, &hdr.min_delta, 8u);
        std::memcpy(out, &acc, eb);
        const uint8_t *packed = in + sizeof(hdr);
        for (uint32_t r = 1u; r < desc->row_count; ++r) {
            acc += min_d + tzdb_unpack_u64(packed, r - 1u, hdr.bit_width);
            std::memcpy(out + static_cast<size_t>(r) * eb, &acc, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DICT_BP) {
        TzdbInnerDictBpHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 4u);
        const uint32_t pbytes = tzdb_bitpack_bytes_u32(desc->row_count, hdr.bit_width);
        if (hdr.num_dict == 0u || hdr.num_rows != desc->row_count || hdr.elem_bytes != eb ||
            hdr.bit_width > 32u || sizeof(hdr) + dict_padded + pbytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *packed = dvals + dict_padded;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, hdr.bit_width);
            if (code >= hdr.num_dict) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(r) * eb,
                        dvals + static_cast<size_t>(code) * eb, eb);
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_BYTE_SPLIT) {
        TzdbInnerByteSplitHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t planes_bytes =
            static_cast<uint64_t>(hdr.active_bytes) * static_cast<uint64_t>(desc->row_count);
        if (hdr.num_rows != desc->row_count || hdr.elem_bytes != eb || hdr.active_bytes == 0u ||
            hdr.active_bytes > eb || sizeof(hdr) + planes_bytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *planes = in + sizeof(hdr);
        const uint64_t scale_factor =
            ((hdr.flags & TZDB_BS_FLAG_SCALED) != 0u && hdr.scale_factor > 1ULL) ? hdr.scale_factor
                                                                                : 1ULL;
        if ((hdr.flags & TZDB_BS_FLAG_ZIGZAG_DELTA) != 0u) {
            if (eb > 8u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            uint64_t acc = hdr.base_val;
            std::memcpy(out, &acc, eb);
            for (uint32_t r = 1u; r < desc->row_count; ++r) {
                uint64_t zz = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    zz |= static_cast<uint64_t>(planes[static_cast<size_t>(b) * desc->row_count + r])
                          << (b * 8u);
                }
                const uint64_t sdelta = (zz >> 1u) ^ (0ULL - (zz & 1ULL));
                acc += sdelta * scale_factor;
                std::memcpy(out + static_cast<size_t>(r) * eb, &acc, eb);
            }
        } else if (eb == 16u) {
            std::memset(out, 0, static_cast<size_t>(desc->row_count) * 16u);
            for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                const uint8_t *pb = planes + static_cast<size_t>(b) * desc->row_count;
                for (uint32_t r = 0u; r < desc->row_count; ++r) {
                    out[static_cast<size_t>(r) * 16u + b] = pb[r];
                }
            }
        } else {
            for (uint32_t r = 0u; r < desc->row_count; ++r) {
                uint64_t delta = 0ULL;
                for (uint32_t b = 0u; b < hdr.active_bytes; ++b) {
                    delta |= static_cast<uint64_t>(
                                 planes[static_cast<size_t>(b) * desc->row_count + r])
                             << (b * 8u);
                }
                const uint64_t val = hdr.base_val + delta * scale_factor;
                std::memcpy(out + static_cast<size_t>(r) * eb, &val, eb);
            }
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_DICT_BYTE_SPLIT) {
        TzdbInnerDictBsHeader hdr;
        if (in_len < sizeof(hdr) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint32_t dict_padded = tzdb_align_up_u32(hdr.num_dict * eb, 8u);
        const uint64_t cbytes =
            static_cast<uint64_t>(hdr.code_bytes) * static_cast<uint64_t>(desc->row_count);
        if (hdr.num_dict == 0u || hdr.num_dict > 65536u || hdr.num_rows != desc->row_count ||
            hdr.elem_bytes != eb || (hdr.code_bytes != 1u && hdr.code_bytes != 2u) ||
            sizeof(hdr) + dict_padded + cbytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *dvals = in + sizeof(hdr);
        const uint8_t *cplanes = dvals + dict_padded;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            uint32_t code = static_cast<uint32_t>(cplanes[r]);
            if (hdr.code_bytes >= 2u) {
                code |= static_cast<uint32_t>(cplanes[static_cast<size_t>(desc->row_count) + r])
                        << 8u;
            }
            if (code >= hdr.num_dict) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            std::memcpy(out + static_cast<size_t>(r) * eb, dvals + static_cast<size_t>(code) * eb,
                        eb);
        }
        return TENZZA_CODEC_OK;
    }
    return TENZZA_CODEC_ERR_UNSUPPORTED;
}

int32_t FallbackCpuDecodeVarcharChunk(const TzdbVarcharDecodeChunkDesc *desc,
                                      const uint8_t *src_chunk, uint32_t *dst_offsets,
                                      uint8_t *dst_bytes, size_t dst_bytes_cap,
                                      uint64_t *dst_valid_bits, size_t *out_total_bytes,
                                      bool allow_parallel_blocks) {
    if (!desc || !dst_offsets || !out_total_bytes) return TENZZA_CODEC_ERR_INVALID_ARG;
    *out_total_bytes = 0u;
    if (desc->row_count == 0u) {
        dst_offsets[0] = 0u;
        return TENZZA_CODEC_OK;
    }
    if (desc->validity_mode == TZDB_VAL_ALL_NULL) {
        std::memset(dst_offsets, 0, (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, TZDB_VAL_ALL_NULL, nullptr);
        return TENZZA_CODEC_OK;
    }
    std::vector<uint8_t> inner;
    const uint8_t *in = nullptr;
    if (desc->outer_codec == TENZZA_CODEC_NONE) {
        if (desc->compressed_bytes != desc->uncompressed_bytes) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        if (desc->uncompressed_bytes > 0u && !src_chunk) {
            return TENZZA_CODEC_ERR_INVALID_ARG;
        }
        in = src_chunk;
    } else {
        inner.resize(desc->uncompressed_bytes);
        std::string outer_err;
        if (!DecompressTzdbOuterCpu(desc->outer_codec, src_chunk, desc->compressed_bytes,
                                    inner.data(), desc->uncompressed_bytes, outer_err,
                                    allow_parallel_blocks)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        in = inner.data();
    }
    const uint32_t in_len = desc->uncompressed_bytes;
    if (desc->inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharConstHeader) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharConstHeader hdr;
        std::memcpy(&hdr, in, sizeof(hdr));
        if (hdr.num_rows != desc->row_count || sizeof(hdr) + hdr.str_len + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint8_t *vptr =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        const uint64_t *vwords = reinterpret_cast<const uint64_t *>(vptr);
        size_t need = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const bool valid = (desc->validity_mode != TZDB_VAL_BITMASK) ||
                               (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (valid) need += hdr.str_len;
        }
        *out_total_bytes = need;
        if (need > 0u && (!dst_bytes || dst_bytes_cap < need)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const bool valid = (desc->validity_mode != TZDB_VAL_BITMASK) ||
                               (((vwords[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
            if (valid && hdr.str_len > 0u) {
                std::memcpy(dst_bytes + pos, in + sizeof(hdr), hdr.str_len);
                pos += hdr.str_len;
            }
            dst_offsets[r + 1u] = pos;
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_VARCHAR_RAW) {
        const uint32_t vbytes =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? tzdb_valid_bitmask_bytes(desc->row_count) : 0u;
        if (in_len < sizeof(TzdbInnerVarcharRawHeader) + vbytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharRawHeader hdr;
        std::memcpy(&hdr, in, sizeof(hdr));
        const uint64_t off_bytes =
            sizeof(hdr) + (static_cast<uint64_t>(desc->row_count) + 1ULL) * 4ULL;
        if (hdr.num_rows != desc->row_count || off_bytes + hdr.total_bytes + vbytes > in_len) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        *out_total_bytes = hdr.total_bytes;
        if (hdr.total_bytes > 0u && (!dst_bytes || dst_bytes_cap < hdr.total_bytes)) {
            return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        }
        std::memcpy(dst_offsets, in + sizeof(hdr),
                    (static_cast<size_t>(desc->row_count) + 1u) * sizeof(uint32_t));
        if (hdr.total_bytes > 0u) {
            std::memcpy(dst_bytes, in + off_bytes, hdr.total_bytes);
        }
        const uint8_t *vptr =
            (desc->validity_mode == TZDB_VAL_BITMASK) ? (in + in_len - vbytes) : nullptr;
        WriteValidMaskFallback(dst_valid_bits, desc->row_count, desc->validity_mode, vptr);
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
        if (in_len < sizeof(TzdbInnerVarcharFcDictHeader)) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        TzdbInnerVarcharFcDictHeader fh;
        std::memcpy(&fh, in, sizeof(fh));
        if (fh.dict_entries == 0u || fh.restart_interval == 0u || fh.bit_width > 32u) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const uint32_t ng = (fh.dict_entries + fh.restart_interval - 1u) / fh.restart_interval;
        const size_t off_ro = sizeof(fh);
        const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
        const size_t off_fc = off_roo + static_cast<size_t>(ng) * 4u;
        const size_t off_codes = off_fc + tzdb_align_up_u32(fh.fc_stream_bytes, 4u);
        if (off_codes + fh.codes_bytes > in_len ||
            fh.codes_bytes < tzdb_bitpack_bytes_u32(desc->row_count, fh.bit_width)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        std::vector<uint8_t> dict_buf(fh.total_dict_bytes);
        std::vector<uint32_t> dict_off(fh.dict_entries + 1u, 0u);
        const uint8_t *fc = in + off_fc;
        for (uint32_t g = 0u; g < ng; ++g) {
            const uint32_t e_begin = g * fh.restart_interval;
            const uint32_t e_end =
                std::min<uint32_t>(e_begin + fh.restart_interval, fh.dict_entries);
            uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
            uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
            if (fpos > fh.fc_stream_bytes || opos > fh.total_dict_bytes) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            uint32_t prev_off = 0u;
            uint32_t prev_len = 0u;
            for (uint32_t e = e_begin; e < e_end; ++e) {
                if (fpos + 2u > fh.fc_stream_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                const uint32_t lcp = fc[fpos++];
                uint32_t slen = fc[fpos++];
                if (slen == 255u) {
                    if (fpos + 4u > fh.fc_stream_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    slen = tzdb_read_u32_le(fc + fpos);
                    fpos += 4u;
                }
                if (lcp > prev_len || slen > fh.fc_stream_bytes - fpos) {
                    return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                }
                const uint32_t flen = lcp + slen;
                if (flen > fh.total_dict_bytes - opos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                dict_off[e] = opos;
                if (lcp > 0u) std::memcpy(dict_buf.data() + opos, dict_buf.data() + prev_off, lcp);
                if (slen > 0u) std::memcpy(dict_buf.data() + opos + lcp, fc + fpos, slen);
                prev_off = opos;
                prev_len = flen;
                fpos += slen;
                opos += flen;
                dict_off[e + 1u] = opos;
            }
        }
        const uint8_t *packed = in + off_codes;
        size_t need = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
            if (code >= fh.dict_entries) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (code != 0u) need += (dict_off[code + 1u] - dict_off[code]);
        }
        *out_total_bytes = need;
        if (need > 0u && (!dst_bytes || dst_bytes_cap < need)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        if (dst_valid_bits) {
            const uint32_t words = (desc->row_count + 63u) / 64u;
            std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
        }
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = tzdb_unpack_u32(packed, r, fh.bit_width);
            if (code != 0u) {
                if (dst_valid_bits) dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t d0 = dict_off[code];
                const uint32_t dlen = dict_off[code + 1u] - d0;
                if (dlen > 0u) {
                    std::memcpy(dst_bytes + pos, dict_buf.data() + d0, dlen);
                    pos += dlen;
                }
            }
            dst_offsets[r + 1u] = pos;
        }
        return TENZZA_CODEC_OK;
    }
    if (desc->inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
        if (in_len < sizeof(TzdbInnerVarcharDictSubstreamHeader)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        TzdbInnerVarcharDictSubstreamHeader sh;
        std::memcpy(&sh, in, sizeof(sh));
        const uint64_t codes_bytes =
            static_cast<uint64_t>(sh.code_bytes) * static_cast<uint64_t>(desc->row_count);
        if (sh.num_rows != desc->row_count || sh.dict_entries == 0u ||
            (sh.code_bytes < 1u || sh.code_bytes > 3u)) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        const size_t off_ends = sizeof(sh);
        std::vector<uint32_t> dict_ends(sh.dict_entries, 0u);
        std::vector<uint8_t> fc_dict_buf;
        const uint8_t *db = nullptr;
        const uint8_t *cp = nullptr;
        bool is_backwards = (sh.bytes_backwards != 0u);

        if (sh.ends_mode == 2u) {
            const uint32_t ng =
                (sh.dict_entries + TZDB_FC_RESTART_INTERVAL - 1u) / TZDB_FC_RESTART_INTERVAL;
            const uint32_t exp_ends_bytes = ng * 8u;
            const size_t off_ro = off_ends;
            const size_t off_roo = off_ro + static_cast<size_t>(ng) * 4u;
            const size_t off_fc = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_fc + tzdb_align_up_u64(sh.fc_stream_bytes, 8u);
            if (sh.bytes_backwards != 2u || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            fc_dict_buf.resize(sh.total_dict_bytes);
            const uint8_t *fc = in + off_fc;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t e_begin = g * TZDB_FC_RESTART_INTERVAL;
                const uint32_t e_end =
                    std::min<uint32_t>(e_begin + TZDB_FC_RESTART_INTERVAL, sh.dict_entries);
                uint32_t fpos = tzdb_read_u32_le(in + off_ro + static_cast<size_t>(g) * 4u);
                uint32_t opos = tzdb_read_u32_le(in + off_roo + static_cast<size_t>(g) * 4u);
                if (fpos > sh.fc_stream_bytes || opos > sh.total_dict_bytes) {
                    return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                }
                uint32_t prev_off = 0u;
                uint32_t prev_len = 0u;
                for (uint32_t e = e_begin; e < e_end; ++e) {
                    if (fpos + 2u > sh.fc_stream_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    const uint32_t lcp = fc[fpos++];
                    uint32_t slen = fc[fpos++];
                    if (slen == 255u) {
                        if (fpos + 4u > sh.fc_stream_bytes) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        slen = tzdb_read_u32_le(fc + fpos);
                        fpos += 4u;
                    }
                    if (lcp > prev_len || slen > sh.fc_stream_bytes - fpos) {
                        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    }
                    const uint32_t flen = lcp + slen;
                    if (flen > sh.total_dict_bytes - opos) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    if (lcp > 0u) {
                        std::memcpy(fc_dict_buf.data() + opos, fc_dict_buf.data() + prev_off, lcp);
                    }
                    if (slen > 0u) {
                        std::memcpy(fc_dict_buf.data() + opos + lcp, fc + fpos, slen);
                    }
                    prev_off = opos;
                    prev_len = flen;
                    fpos += slen;
                    opos += flen;
                    dict_ends[e] = opos;
                }
            }
            db = fc_dict_buf.empty() ? nullptr : fc_dict_buf.data();
            cp = in + off_codes;
            is_backwards = false;
        } else {
            const uint32_t exp_ends_bytes =
                (sh.ends_mode == 1u) ? (sh.dict_entries * 2u) : (sh.dict_entries * 4u);
            const size_t off_bytes = off_ends + tzdb_align_up_u64(sh.ends_bytes, 8u);
            const size_t off_codes = off_bytes + tzdb_align_up_u64(sh.total_dict_bytes, 8u);
            if ((sh.ends_mode != 0u && sh.ends_mode != 1u) || sh.ends_bytes != exp_ends_bytes ||
                off_codes + codes_bytes > in_len) {
                return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            }
            if (sh.ends_mode == 0u) {
                std::memcpy(dict_ends.data(), in + off_ends,
                            static_cast<size_t>(sh.dict_entries) * sizeof(uint32_t));
            } else {
                uint32_t acc = 0u;
                for (uint32_t e = 0u; e < sh.dict_entries; ++e) {
                    const uint32_t ln = static_cast<uint32_t>(
                        ReadU16Le(in + off_ends + static_cast<size_t>(e) * 2u));
                    if (ln > sh.total_dict_bytes - acc) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
                    acc += ln;
                    dict_ends[e] = acc;
                }
            }
            db = in + off_bytes;
            cp = in + off_codes;
        }
        if (dict_ends[0] != 0u) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        auto read_code = [&](uint32_t r) -> uint32_t {
            uint32_t c = static_cast<uint32_t>(cp[r]);
            if (sh.code_bytes >= 2u) {
                c |= static_cast<uint32_t>(cp[static_cast<size_t>(desc->row_count) + r]) << 8u;
            }
            if (sh.code_bytes >= 3u) {
                c |= static_cast<uint32_t>(cp[static_cast<size_t>(desc->row_count) * 2u + r])
                     << 16u;
            }
            return c;
        };
        size_t need = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = read_code(r);
            if (code >= sh.dict_entries) return TENZZA_CODEC_ERR_CORRUPT_INPUT;
            if (code != 0u) need += (dict_ends[code] - dict_ends[code - 1u]);
        }
        *out_total_bytes = need;
        if (need > 0u && (!dst_bytes || dst_bytes_cap < need)) return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
        if (dst_valid_bits) {
            const uint32_t words = (desc->row_count + 63u) / 64u;
            std::memset(dst_valid_bits, 0, static_cast<size_t>(words) * 8u);
        }
        uint32_t pos = 0u;
        dst_offsets[0] = 0u;
        for (uint32_t r = 0u; r < desc->row_count; ++r) {
            const uint32_t code = read_code(r);
            if (code != 0u) {
                if (dst_valid_bits) dst_valid_bits[r >> 6u] |= (1ULL << (r & 63u));
                const uint32_t e0 = dict_ends[code - 1u];
                const uint32_t e1 = dict_ends[code];
                const uint32_t dlen = e1 - e0;
                if (dlen > 0u) {
                    const uint8_t *sp =
                        is_backwards ? (db + (sh.total_dict_bytes - e1)) : (db + e0);
                    std::memcpy(dst_bytes + pos, sp, dlen);
                    pos += dlen;
                }
            }
            dst_offsets[r + 1u] = pos;
        }
        return TENZZA_CODEC_OK;
    }
    return TENZZA_CODEC_ERR_UNSUPPORTED;
}

// ============================================================================
// Coalesced Disk Span Planning
// ============================================================================

bool PlanCoalescedSpans(const TzdbTableHandle &handle, uint32_t col_idx, const uint32_t *rg_ids,
                        uint32_t num_rgs, std::vector<ChunkReadItem> &items_out,
                        std::vector<CoalescedSpan> &spans_out, uint32_t &eff_count_out,
                        std::string &err) {
    if (col_idx >= handle.num_cols()) {
        err = "tzdb column index out of range";
        return false;
    }
    const uint32_t total_rgs = handle.rg_count();
    eff_count_out = (rg_ids == nullptr) ? total_rgs : num_rgs;
    items_out.clear();
    spans_out.clear();
    if (eff_count_out == 0u) {
        return true;
    }
    items_out.reserve(eff_count_out);
    for (uint32_t i = 0u; i < eff_count_out; ++i) {
        const uint32_t rg = (rg_ids == nullptr) ? i : rg_ids[i];
        if (rg >= total_rgs) {
            err = "tzdb row-group index out of range";
            return false;
        }
        const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
        if (cd.compressed_bytes == 0u) {
            continue;
        }
        if (cd.file_offset > handle.file_size() ||
            static_cast<uint64_t>(cd.compressed_bytes) > handle.file_size() - cd.file_offset) {
            err = "tzdb chunk file range exceeds file size";
            return false;
        }
        ChunkReadItem it;
        it.file_offset = cd.file_offset;
        it.compressed_bytes = cd.compressed_bytes;
        it.req_slot = i;
        items_out.push_back(it);
    }
    if (items_out.empty()) {
        return true;
    }

    std::sort(items_out.begin(), items_out.end(),
              [](const ChunkReadItem &a, const ChunkReadItem &b) {
                  return a.file_offset < b.file_offset;
              });

    size_t i = 0u;
    while (i < items_out.size()) {
        const uint64_t span_start = items_out[i].file_offset;
        uint64_t span_end = span_start + items_out[i].compressed_bytes;
        const size_t begin = i;
        ++i;
        while (i < items_out.size()) {
            const uint64_t next_start = items_out[i].file_offset;
            const uint64_t next_end = next_start + items_out[i].compressed_bytes;
            // Coalesce contiguous chunks or chunks sharing the same 4 KiB O_DIRECT page.
            if (next_start <= tzdb_align_up_u64(span_end, TZDB_BLOCK_ALIGN)) {
                if (next_end > span_end) {
                    span_end = next_end;
                }
                ++i;
            } else {
                break;
            }
        }
        const uint64_t aoff = span_start & ~static_cast<uint64_t>(TZDB_BLOCK_ALIGN - 1u);
        uint64_t aend = tzdb_align_up_u64(span_end, TZDB_BLOCK_ALIGN);
        if (aend > handle.file_size()) {
            aend = handle.file_size();
        }
        CoalescedSpan sp;
        sp.aligned_off = aoff;
        sp.aligned_len = aend - aoff;
        sp.item_begin = begin;
        sp.item_end = i;
        spans_out.push_back(sp);
    }
    return true;
}

} // namespace tzdb_detail
} // namespace tenzza
} // namespace duckdb
