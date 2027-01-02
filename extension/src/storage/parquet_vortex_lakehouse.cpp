// SPDX-License-Identifier: Apache-2.0
// Lakehouse storage I/O bridge:
//   - ReadStorageRangesToGpu(): strictly for GPU VRAM destinations via tenzza_lakehouse_io_read_batch
//   - LakehouseFileState::ReadAt(): zero-bounce host AsyncIoTransport (io_uring/pread) for DuckDB
//     host-buffer reads (zero GPU alloc, zero H2D, zero D2H bounce).
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/parquet_vortex_lakehouse.hpp"

#include "abi/engine_loader.hpp"
#include "storage/compressed_storage_source.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_primitives_api.h"
#include "duckdb/common/file_system.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace duckdb {
namespace tenzza {
namespace {

typedef uint32_t (*LakehouseAbiVersionFn)(void);
typedef decltype(&tenzza_lakehouse_io_read_batch) LakehouseReadBatchFn;

struct LakehouseEngineApi {
    bool loaded;
    LakehouseReadBatchFn read_batch;

    LakehouseEngineApi() : loaded(false), read_batch(nullptr) {}
};

void ResetFailedLakehouseEngineLoader();

struct LakehouseEngineLoaderState {
    std::mutex mu;
    bool initialized;
    bool loaded;
    bool abi_incompatible;
    LakehouseEngineApi api;

    LakehouseEngineLoaderState()
        : initialized(false), loaded(false), abi_incompatible(false), api() {
        RegisterEngineLoaderResetCallback(&ResetFailedLakehouseEngineLoader);
    }
};

LakehouseEngineLoaderState &GetLakehouseEngineLoaderState() {
    static LakehouseEngineLoaderState state;
    return state;
}

void ResetFailedLakehouseEngineLoader() {
    auto &state = GetLakehouseEngineLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.loaded) {
        state.initialized = false;
        state.abi_incompatible = false;
    }
}

void LoadLakehouseEngineApiLocked(LakehouseEngineLoaderState &state) {
    state.initialized = true;
    state.abi_incompatible = false;
    LakehouseAbiVersionFn version_fn =
        ResolveEngineSymbol<LakehouseAbiVersionFn>("tenzza_prim_abi_version");
    if (version_fn == nullptr) {
        if (GetEngineLoadDiagnostics().state == EngineLoadState::ENGINE_ABI_MISMATCH) {
            state.abi_incompatible = true;
        }
        return;
    }
    LakehouseReadBatchFn read_batch_fn =
        ResolveEngineSymbol<LakehouseReadBatchFn>("tenzza_lakehouse_io_read_batch");
    if (version_fn() != TENZZA_PRIMITIVES_ABI_VERSION || read_batch_fn == nullptr) {
        state.abi_incompatible = true;
        return;
    }
    LakehouseEngineApi tmp;
    tmp.loaded = true;
    tmp.read_batch = read_batch_fn;
    state.api = tmp;
    state.loaded = true;
}

const LakehouseEngineApi &GetLakehouseEngineApi(bool *abi_incompatible_out) {
    static const LakehouseEngineApi kEmptyApi;
    auto &state = GetLakehouseEngineLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadLakehouseEngineApiLocked(state);
    }
    if (abi_incompatible_out != nullptr) {
        *abi_incompatible_out = state.abi_incompatible;
    }
    return state.loaded ? state.api : kEmptyApi;
}

const char prefix[] = "tenzza-lakehouse://";

struct Registry {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<LakehouseFileState> > files;
};

Registry &Files() {
    static Registry registry;
    return registry;
}

std::shared_ptr<LakehouseFileState> Lookup(const std::string &path) {
    auto &registry = Files();
    std::lock_guard<std::mutex> guard(registry.mutex);
    auto entry = registry.files.find(path);
    return entry == registry.files.end() ? nullptr : entry->second;
}

} // namespace

const char *ReadStorageRangesToGpu(const TenzzaLakehouseIoReadReq *ranges, uint32_t count,
                                   TenzzaStream stream, int32_t device_id) {
    if (!count) {
        return nullptr;
    }
    if (!ranges || device_id < 0) {
        throw IOException("Invalid lakehouse GPU batch");
    }
    const uint64_t max_offset = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (uint32_t index = 0; index < count; ++index) {
        const auto &range = ranges[index];
        if (range.fd < 0 || range.flags || !range.d_dst_buf || !range.byte_length ||
            range.file_offset > max_offset || range.byte_length > max_offset - range.file_offset) {
            throw IOException("Invalid lakehouse GPU range %u", index);
        }
    }
    bool abi_incompatible = false;
    const LakehouseEngineApi &engine = GetLakehouseEngineApi(&abi_incompatible);
    if (!engine.loaded || engine.read_batch == nullptr) {
        if (abi_incompatible) {
            const EngineLoadDiagnostics diag = GetEngineLoadDiagnostics();
            const std::string detail =
                !diag.loaded_path.empty()
                    ? diag.loaded_path
                    : (!diag.error_message.empty() ? diag.error_message : std::string("<unknown>"));
            throw IOException("Incompatible lakehouse engine: %s", detail);
        }
        throw IOException("Unable to load the lakehouse GPU engine");
    }
    int32_t used = -1;
    const int32_t status = engine.read_batch(ranges, count, stream, &used, device_id);
    if (status != 0) {
        throw IOException("Lakehouse GPU batch read failed (status %d)", status);
    }
    const char *name;
    switch (used) {
    case TENZZA_IO_TRANSPORT_GDS_CUFILE:
        name = "gds";
        break;
    case TENZZA_IO_TRANSPORT_IO_URING:
        name = "io_uring";
        break;
    case TENZZA_IO_TRANSPORT_PREAD:
        name = "pread";
        break;
    default:
        throw IOException("Invalid lakehouse transport result %d", used);
    }
    SetStorageIoTransport(name);
    return name;
}

struct LakehouseFileState {
    int fd;
    idx_t size;
    time_t modified;
    std::shared_ptr<AsyncIoTransport> io;
    std::atomic<const char *> transport;

    explicit LakehouseFileState(const std::string &path)
        : fd(-1), size(0), modified(0), transport(nullptr) {
        if (path.empty() || path.find('\0') != std::string::npos ||
            path.find("://") != std::string::npos) {
            throw IOException("Lakehouse requires a local file path");
        }
        int open_flags = O_RDONLY;
#ifdef O_CLOEXEC
        open_flags |= O_CLOEXEC;
#endif
#ifdef O_NONBLOCK
        open_flags |= O_NONBLOCK;
#endif
        fd = ::open(path.c_str(), open_flags);
        if (fd < 0) {
            const int error = errno;
            throw IOException("Cannot open lakehouse file %s (errno %d)", path, error);
        }
        struct stat info;
        if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0) {
            ::close(fd);
            fd = -1;
            throw IOException("Expected a readable regular lakehouse file: %s", path);
        }
        size = static_cast<idx_t>(info.st_size);
        modified = info.st_mtime;
        io = CreateBestAsyncIoTransport(path);
        transport.store(io ? io->KindName() : "pread");
    }

    ~LakehouseFileState() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    // Host-destination read routed directly through AsyncIoTransport::ReadRange with zero GPU
    // allocation, zero H2D transfer, and zero D2H bounce.
    void ReadAt(void *buffer, idx_t length, idx_t offset) {
        if (offset > size || length > size - offset || (length && !buffer)) {
            throw IOException("Invalid lakehouse file read range");
        }
        if (!length) {
            return;
        }
        if (!io) {
            throw IOException("Missing AsyncIoTransport for lakehouse host read");
        }
        std::string io_err;
        if (!io->ReadRange(fd, static_cast<uint64_t>(offset), static_cast<uint64_t>(length),
                           buffer, false, &io_err)) {
            throw IOException("Lakehouse host async I/O read failed: %s", io_err);
        }
        const char *used = io->KindName();
        transport.store(used);
        SetStorageIoTransport(used);
    }
};

LakehouseParquetFile::LakehouseParquetFile(const std::string &path)
    : state(new LakehouseFileState(path)) {
    std::random_device random;
    token = prefix;
    for (unsigned index = 0; index < 4; ++index) {
        token += std::to_string(random()) + "-";
    }
    token += "data.parquet";
    auto &registry = Files();
    std::lock_guard<std::mutex> guard(registry.mutex);
    if (!registry.files.emplace(token, state).second) {
        throw IOException("Duplicate lakehouse file token");
    }
}

LakehouseParquetFile::~LakehouseParquetFile() {
    auto &registry = Files();
    std::lock_guard<std::mutex> guard(registry.mutex);
    registry.files.erase(token);
}

std::string LakehouseParquetFile::Path() const {
    return token;
}

const char *LakehouseParquetFile::Transport() const {
    return state->transport.load();
}

namespace {

struct LakehouseHandle final : FileHandle {
    std::shared_ptr<LakehouseFileState> state;
    std::mutex mutex;
    idx_t position;

    LakehouseHandle(FileSystem &owner, const string &name, FileOpenFlags mode,
                    const std::shared_ptr<LakehouseFileState> &source)
        : FileHandle(owner, name, mode), state(source), position(0) {}

    void Close() override {
        std::lock_guard<std::mutex> guard(mutex);
        state.reset();
    }

    LakehouseFileState &Source() {
        if (!state) {
            throw IOException("Lakehouse handle is closed");
        }
        return *state;
    }
};

class LakehouseFileSystem final : public FileSystem {
public:
    std::string GetName() const override {
        return "tenzza_lakehouse";
    }

    bool CanHandleFile(const string &path) override {
        return path.compare(0, sizeof(prefix) - 1, prefix) == 0;
    }

    bool FileExists(const string &path, optional_ptr<FileOpener>) override {
        return static_cast<bool>(Lookup(path));
    }

    vector<OpenFileInfo> Glob(const string &path, FileOpener *) override {
        vector<OpenFileInfo> matches;
        if (Lookup(path)) {
            matches.emplace_back(path);
        }
        return matches;
    }

    unique_ptr<FileHandle> OpenFile(const string &path, FileOpenFlags flags,
                                    optional_ptr<FileOpener>) override {
        if (!flags.OpenForReading() || flags.OpenForWriting() || flags.OpenForAppending() ||
            flags.CreateFileIfNotExists() || flags.OverwriteExistingFile() ||
            flags.ExclusiveCreate() || flags.CreatePrivateFile()) {
            throw IOException("Lakehouse filesystem is read-only");
        }
        auto source = Lookup(path);
        if (!source) {
            if (flags.ReturnNullIfNotExists()) {
                return nullptr;
            }
            throw IOException("Unknown or expired lakehouse file token");
        }
        return make_uniq<LakehouseHandle>(*this, path, flags, source);
    }

    void Read(FileHandle &handle, void *buffer, int64_t bytes, idx_t location) override {
        auto &file = static_cast<LakehouseHandle &>(handle);
        std::lock_guard<std::mutex> guard(file.mutex);
        if (bytes < 0) {
            throw IOException("Negative lakehouse read length");
        }
        file.Source().ReadAt(buffer, static_cast<idx_t>(bytes), location);
        file.position = location + static_cast<idx_t>(bytes);
    }

    int64_t Read(FileHandle &handle, void *buffer, int64_t bytes) override {
        auto &file = static_cast<LakehouseHandle &>(handle);
        std::lock_guard<std::mutex> guard(file.mutex);
        if (bytes < 0) {
            throw IOException("Negative lakehouse read length");
        }
        auto &source = file.Source();
        const idx_t amount =
            std::min<idx_t>(static_cast<idx_t>(bytes), source.size - file.position);
        source.ReadAt(buffer, amount, file.position);
        file.position += amount;
        return static_cast<int64_t>(amount);
    }

    int64_t GetFileSize(FileHandle &handle) override {
        auto &file = static_cast<LakehouseHandle &>(handle);
        std::lock_guard<std::mutex> guard(file.mutex);
        return static_cast<int64_t>(file.Source().size);
    }

    time_t GetLastModifiedTime(FileHandle &handle) override {
        auto &file = static_cast<LakehouseHandle &>(handle);
        std::lock_guard<std::mutex> guard(file.mutex);
        return file.Source().modified;
    }

    FileType GetFileType(FileHandle &) override {
        return FileType::FILE_TYPE_REGULAR;
    }

    bool CanSeek() override {
        return true;
    }

    bool OnDiskFile(FileHandle &) override {
        return true;
    }

    bool IsPipe(const string &, optional_ptr<FileOpener>) override {
        return false;
    }

    void Seek(FileHandle &handle, idx_t location) override {
        auto &file = static_cast<LakehouseHandle &>(handle);
        std::lock_guard<std::mutex> guard(file.mutex);
        if (location > file.Source().size) {
            throw IOException("Lakehouse seek past end of file");
        }
        file.position = location;
    }

    idx_t SeekPosition(FileHandle &handle) override {
        auto &file = static_cast<LakehouseHandle &>(handle);
        std::lock_guard<std::mutex> guard(file.mutex);
        file.Source();
        return file.position;
    }

    void Reset(FileHandle &handle) override {
        Seek(handle, 0);
    }
};

} // namespace

void RegisterLakehouseFileSystem(const Connection &con) {
    FileSystem::GetFileSystem(*con.context->db).RegisterSubSystem(make_uniq<LakehouseFileSystem>());
}

} // namespace tenzza
} // namespace duckdb
