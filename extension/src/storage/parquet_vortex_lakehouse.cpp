#include "storage/parquet_vortex_lakehouse.hpp"

#include "abi/engine_loader.hpp"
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
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace duckdb {
namespace tenzza {
namespace {

struct LakehouseEngine {
    decltype(&tenzza_lakehouse_io_read_batch) read_batch = nullptr;
    decltype(&tenzza_device_alloc) allocate = nullptr;
    decltype(&tenzza_device_free) release = nullptr;
    decltype(&tenzza_memcpy_d2h) download = nullptr;
    void *library = nullptr;

    LakehouseEngine() {
        static const int anchor = 0;
        for (const auto &candidate : BuildEngineLibraryCandidates(&anchor, true)) {
            library = dlopen(candidate.c_str(), RTLD_LOCAL | RTLD_NOW);
            if (!library) {
                continue;
            }
            auto version = reinterpret_cast<decltype(&tenzza_prim_abi_version)>(
                dlsym(library, "tenzza_prim_abi_version"));
            read_batch = reinterpret_cast<decltype(read_batch)>(dlsym(library, "tenzza_lakehouse_io_read_batch"));
            allocate = reinterpret_cast<decltype(allocate)>(dlsym(library, "tenzza_device_alloc"));
            release = reinterpret_cast<decltype(release)>(dlsym(library, "tenzza_device_free"));
            download = reinterpret_cast<decltype(download)>(dlsym(library, "tenzza_memcpy_d2h"));
            if (version && version() == TENZZA_PRIMITIVES_ABI_VERSION && read_batch && allocate && release && download) {
                return;
            }
            dlclose(library);
            throw IOException("Incompatible lakehouse engine: %s", candidate);
        }
        throw IOException("Unable to load the lakehouse GPU engine");
    }

    // Keep loaded native engine resident until process exit to avoid static
    // teardown ordering hazards with CUDA/HIP/cuFile runtime destructors.
    ~LakehouseEngine() = default;
};

const LakehouseEngine &Engine() {
    static const LakehouseEngine engine;
    return engine;
}

struct DeviceRelease {
    void operator()(void *ptr) const {
        Engine().release(ptr, 0);
    }
};

const char prefix[] = "tenzza-lakehouse://";

struct Registry {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<LakehouseFileState>> files;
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

}

const char *ReadStorageRangesToGpu(const TenzzaLakehouseIoReadReq *ranges, uint32_t count,
                                   TenzzaStream stream, int32_t device_id) {
    if (!count) {
        return nullptr;
    }
    if (!ranges || device_id < 0) {
        throw IOException("Invalid lakehouse GPU batch");
    }
    const uint64_t max_offset = std::numeric_limits<int64_t>::max();
    for (uint32_t index = 0; index < count; ++index) {
        const auto &range = ranges[index];
        if (range.fd < 0 || range.flags || !range.d_dst_buf || !range.byte_length ||
            range.file_offset > max_offset || range.byte_length > max_offset - range.file_offset) {
            throw IOException("Invalid lakehouse GPU range %u", index);
        }
    }
    int32_t used = -1;
    const int32_t status = Engine().read_batch(ranges, count, stream, &used, device_id);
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
    std::atomic<const char *> transport {nullptr};

    explicit LakehouseFileState(const std::string &path) {
        if (path.empty() || path.find('\0') != std::string::npos || path.find("://") != std::string::npos) {
            throw IOException("Lakehouse requires a local file path");
        }
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) {
            const int error = errno;
            throw IOException("Cannot open lakehouse file %s (errno %d)", path, error);
        }
        struct stat info;
        if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0) {
            ::close(fd);
            throw IOException("Expected a readable regular lakehouse file: %s", path);
        }
        size = static_cast<idx_t>(info.st_size);
        modified = info.st_mtime;
    }

    ~LakehouseFileState() {
        ::close(fd);
    }

    void ReadAt(void *buffer, idx_t length, idx_t offset) {
        if (offset > size || length > size - offset || (length && !buffer)) {
            throw IOException("Invalid lakehouse file read range");
        }
        if (!length) {
            return;
        }
        const idx_t capacity = std::min<idx_t>(length, 8ULL * 1024 * 1024);
        void *device = nullptr;
        const int32_t status = Engine().allocate(capacity, &device, 0);
        std::unique_ptr<void, DeviceRelease> allocation(device);
        if (status != 0 || !device) {
            throw IOException("Lakehouse GPU allocation failed (status %d)", status);
        }
        auto output = static_cast<unsigned char *>(buffer);
        while (length) {
            const idx_t bytes = std::min(capacity, length);
            const TenzzaLakehouseIoReadReq request = {fd, 0, offset, bytes, device};
            const char *used = ReadStorageRangesToGpu(&request, 1);
            const int32_t result = Engine().download(output, device, bytes, 0);
            if (result != 0) {
                throw IOException("Lakehouse GPU download failed (status %d)", result);
            }
            transport.store(used);
            output += bytes;
            offset += bytes;
            length -= bytes;
        }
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
    idx_t position = 0;

    LakehouseHandle(FileSystem &owner, const string &name, FileOpenFlags mode,
                    const std::shared_ptr<LakehouseFileState> &source)
        : FileHandle(owner, name, mode), state(source) {
    }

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

    unique_ptr<FileHandle> OpenFile(const string &path, FileOpenFlags flags, optional_ptr<FileOpener>) override {
        if (!flags.OpenForReading() || flags.OpenForWriting() || flags.OpenForAppending() ||
            flags.CreateFileIfNotExists() || flags.OverwriteExistingFile() || flags.ExclusiveCreate() ||
            flags.CreatePrivateFile()) {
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
        const idx_t amount = std::min<idx_t>(static_cast<idx_t>(bytes), source.size - file.position);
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

}

void RegisterLakehouseFileSystem(const Connection &con) {
    FileSystem::GetFileSystem(*con.context->db).RegisterSubSystem(make_uniq<LakehouseFileSystem>());
}

}
}
