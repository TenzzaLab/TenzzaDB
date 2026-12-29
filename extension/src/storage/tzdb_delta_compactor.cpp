#include "storage/tzdb_delta_compactor.hpp"
#include "storage/tzdb_store_internal.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/appender.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/parsed_expression.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <map>
#include <mutex>

namespace duckdb {
namespace tenzza {
namespace {
using namespace tzdb_detail;
typedef std::shared_ptr<TzdbTableHandle> Handle;
thread_local bool base_only = false;
thread_local bool materializing = false;

void Require(bool ok, const std::string &message) {
    if (!ok) throw IOException("tzdb delta: %s", message);
}

void Check(int result, const char *operation) {
    if (result < 0) throw IOException("tzdb delta %s: %s", operation, strerror(errno));
}

struct File {
    int fd;
    explicit File(int value = -1) : fd(value) {}
    File(const File &) = delete;
    File &operator=(const File &) = delete;
    ~File() { if (fd >= 0) ::close(fd); }
    void Open(const std::string &path, int flags = O_RDONLY) {
        fd = ::open(path.c_str(), flags | O_CLOEXEC | O_NOFOLLOW, 0600);
        Check(fd, path.c_str());
    }
    void Sync() const { Check(::fsync(fd), "fsync"); }
};

struct Mapping {
    const uint8_t *bytes;
    size_t size;
    explicit Mapping(int fd) {
        struct stat info;
        Check(::fstat(fd, &info), "stat");
        Require(S_ISREG(info.st_mode) && info.st_size > 0, "empty or invalid file");
        size = static_cast<size_t>(info.st_size);
        void *addr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) Check(-1, "map");
        bytes = static_cast<const uint8_t *>(addr);
    }
    ~Mapping() { ::munmap(const_cast<uint8_t *>(bytes), size); }
    const uint8_t *At(uint64_t pos, uint64_t length) const {
        Require(pos <= size && length <= size - pos, "out-of-bounds record");
        return bytes + pos;
    }
    template<class T> T Read(uint64_t pos) const {
        T result;
        memcpy(&result, At(pos, sizeof(T)), sizeof(T));
        return result;
    }
};

void Write(int fd, const void *bytes, size_t size, uint64_t pos) {
    std::string error;
    if (size && !PwriteAll(fd, bytes, size, pos, error)) throw IOException("%s", error);
}

std::string Parent(const std::string &path) {
    size_t slash = path.rfind('/');
    return slash == std::string::npos ? "." : path.substr(0, std::max<size_t>(slash, 1));
}

void Replace(const std::string &src, const std::string &dst) {
    File dir;
    dir.Open(Parent(dst), O_RDONLY | O_DIRECTORY);
    Check(::rename(src.c_str(), dst.c_str()), "rename");
    dir.Sync();
}

struct Scratch {
    std::string path;
    explicit Scratch(const std::string &prefix) {
        std::string name = prefix + ".XXXXXX";
        File file(::mkstemp(&name[0]));
        Check(file.fd, "mkstemp");
        path.swap(name);
    }
    ~Scratch() { ::unlink(path.c_str()); }
};

struct Identity {
    uint64_t dev, ino;
    bool operator==(const Identity &other) const { return dev == other.dev && ino == other.ino; }
};

Identity Id(int fd) {
    struct stat info;
    Check(::fstat(fd, &info), "identity");
    return Identity{static_cast<uint64_t>(info.st_dev), static_cast<uint64_t>(info.st_ino)};
}

bool Current(int fd, const std::string &path) {
    struct stat info;
    if (::stat(path.c_str(), &info) < 0) return false;
    return Id(fd) == Identity{static_cast<uint64_t>(info.st_dev), static_cast<uint64_t>(info.st_ino)};
}

struct Segment {
    uint64_t start, size, crc;
};

struct Record {
    Identity base;
    uint64_t base_crc, segments, metadata_crc;
};

struct TzdbSnapshotHandle {
    std::unique_ptr<Scratch> view_path;
    Handle base, view;
    File manifest, data;
    uint64_t trailer_pos = 0;
    TzdbDeltaManifestTrailer meta = {};
    std::vector<TzdbDeltaRgEntry> groups;
    std::vector<Segment> segments;
    std::vector<uint64_t> bits;
    uint64_t Deleted() const { return meta.total_logical_rows - meta.live_rows; }
    bool HasDelta() const { return !groups.empty() || Deleted(); }
};
typedef std::shared_ptr<TzdbSnapshotHandle> Snapshot;

struct PathState {
    std::mutex writer, cache;
    Snapshot active;
};

std::shared_ptr<PathState> TzdbEpochRegistry(const std::string &path) {
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<PathState> > paths;
    std::lock_guard<std::mutex> lock(mutex);
    if (paths.size() >= 64) {
        for (auto it = paths.begin(); it != paths.end(); ++it) {
            if (it->second.unique()) { paths.erase(it); break; }
        }
    }
    auto &entry = paths[path];
    if (!entry) entry = std::make_shared<PathState>();
    return entry;
}

struct WriterLock {
    std::shared_ptr<PathState> state;
    std::unique_lock<std::mutex> guard;
    File file;
    explicit WriterLock(const std::string &path) : state(TzdbEpochRegistry(path)), guard(state->writer) {
        for (;;) {
            File candidate(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
            if (candidate.fd < 0) {
                if (errno != ENOENT) Check(-1, "open base");
                candidate.Open(Parent(path), O_RDONLY | O_DIRECTORY);
                Check(::flock(candidate.fd, LOCK_EX), "lock directory");
                if (::access(path.c_str(), F_OK) == 0) continue;
            } else {
                Check(::flock(candidate.fd, LOCK_EX), "lock base");
                if (!Current(candidate.fd, path)) continue;
            }
            std::swap(file.fd, candidate.fd);
            break;
        }
    }
};

Handle Raw(const std::string &path) {
    std::string error;
    Handle handle = OpenDeltaBase(path, error);
    Require(bool(handle), error);
    return handle;
}

size_t Words(uint64_t rows) { return rows / 64 + (rows % 64 != 0); }
bool Marked(const std::vector<uint64_t> &bits, uint64_t row) {
    return !bits.empty() && (bits[row / 64] & (UINT64_C(1) << (row % 64)));
}

void LoadRecord(TzdbSnapshotHandle &snap) {
    Mapping map(snap.manifest.fd);
    auto &meta = snap.meta;
    uint64_t pos = map.size - sizeof(meta);
    for (;;) {
        meta = map.Read<TzdbDeltaManifestTrailer>(pos);
        Require(meta.magic == TZDB_DELTA_MAGIC && meta.version == 1 && !meta.flags &&
                meta.snapshot_epoch && meta.live_rows <= meta.total_logical_rows &&
                meta.crc64 == tzdb_crc64(&meta, offsetof(TzdbDeltaManifestTrailer, crc64)),
                "invalid manifest trailer");
        uint64_t record_pos = pos - sizeof(Record);
        Record record = map.Read<Record>(record_pos);
        uint64_t start = meta.prev_manifest_offset ? meta.prev_manifest_offset + sizeof(meta) : 0;
        Require(meta.prev_manifest_offset < pos && start <= record_pos &&
                record.metadata_crc == tzdb_crc64(map.At(start, pos - start), pos - start - sizeof(uint64_t)),
                "invalid manifest payload");
        if (!(record.base == Id(snap.base->fd_buffered()))) {
            Require(meta.prev_manifest_offset != 0, "manifest belongs to another base");
            pos = meta.prev_manifest_offset;
            continue;
        }
        snap.trailer_pos = pos;
        Require(record.base_crc == snap.base->superblock().superblock_crc64 &&
                meta.base_footer_offset == snap.base->superblock().footer_offset &&
                record.segments <= meta.num_delta_rgs && (record.segments || !meta.num_delta_rgs),
                "base or segment count mismatch");
        uint64_t cursor = start + sizeof(uint64_t);
        const size_t seg_bytes = record.segments * sizeof(Segment);
        const size_t rg_bytes = size_t(meta.num_delta_rgs) * sizeof(TzdbDeltaRgEntry);
        Require(cursor <= record_pos && seg_bytes <= record_pos - cursor &&
                rg_bytes <= record_pos - cursor - seg_bytes, "invalid manifest lengths");
        if (seg_bytes) {
            snap.segments.resize(record.segments);
            memcpy(snap.segments.data(), map.At(cursor, seg_bytes), seg_bytes);
            cursor += seg_bytes;
        }
        uint64_t rows = snap.base->total_rows();
        if (rg_bytes) {
            Require(meta.delta_rg_list_offset == cursor, "invalid group offset");
            snap.groups.resize(meta.num_delta_rgs);
            memcpy(snap.groups.data(), map.At(cursor, rg_bytes), rg_bytes);
            cursor += rg_bytes;
            for (const auto &group : snap.groups) {
                Require(group.row_start == rows && group.row_count && group.snapshot_epoch &&
                        group.snapshot_epoch <= meta.snapshot_epoch && rows <= meta.total_logical_rows &&
                        group.row_count <= meta.total_logical_rows - rows, "invalid row group");
                rows += group.row_count;
            }
        }
        Require(rows == meta.total_logical_rows, "row count mismatch");
        if (meta.delete_vec_offset) {
            Require(meta.delete_vec_offset == cursor, "invalid delete offset");
            auto header = map.Read<TzdbDeleteVecBlockHeader>(cursor);
            cursor += sizeof(header);
            Require(header.magic == TZDB_DELETE_VEC_MAGIC && header.version == 1 &&
                    header.snapshot_epoch == meta.snapshot_epoch && header.total_rows_scope == rows &&
                    header.deleted_count == snap.Deleted() && header.payload_bytes == Words(rows) * 8 &&
                    cursor <= record_pos && header.payload_bytes == record_pos - cursor &&
                    header.crc64 == tzdb_crc64(map.At(cursor, header.payload_bytes), header.payload_bytes),
                    "invalid delete vector");
            snap.bits.resize(Words(rows));
            if (rows) memcpy(snap.bits.data(), map.bytes + cursor, header.payload_bytes);
            cursor += header.payload_bytes;
            uint64_t count = 0;
            for (uint64_t word : snap.bits) count += __builtin_popcountll(word);
            Require(count == snap.Deleted() && (!(rows % 64) || !(snap.bits.back() >> (rows % 64))),
                    "invalid delete count or tail");
        } else Require(!snap.Deleted(), "missing delete vector");
        Require(cursor == record_pos, "unexpected metadata");
        return;
    }
}

Snapshot Pin(const std::string &path, Handle base = Handle()) {
    for (;;) {
        Snapshot snap = std::make_shared<TzdbSnapshotHandle>();
        snap->base = base ? base : Raw(path);
        base.reset();
        snap->manifest.fd = ::open((path + ".tzdl").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (snap->manifest.fd < 0 && errno != ENOENT) Check(-1, "manifest");
        if (!Current(snap->base->fd_buffered(), path)) continue;
        if (snap->manifest.fd < 0) {
            snap->meta.total_logical_rows = snap->meta.live_rows = snap->base->total_rows();
            return snap;
        }
        LoadRecord(*snap);
        if (!snap->groups.empty()) {
            snap->data.fd = ::open((path + ".tzdl.data").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
            int saved = errno;
            if (!Current(snap->manifest.fd, path + ".tzdl") || !Current(snap->base->fd_buffered(), path)) continue;
            if (snap->data.fd < 0) { errno = saved; Check(-1, "delta data"); }
        }
        return snap;
    }
}

template<class T> void Add(std::vector<uint8_t> &buffer, const T *items, size_t count) {
    if (!count) return;
    const uint8_t *src = reinterpret_cast<const uint8_t *>(items);
    buffer.insert(buffer.end(), src, src + sizeof(T) * count);
}

std::string ScratchPrefix(const std::string &path, const char *tag) {
    const char *tmpdir = std::getenv("TMPDIR");
    if (tmpdir && tmpdir[0]) return std::string(tmpdir) + "/" + tag;
    return Parent(path) + "/." + tag;
}

void Commit(const std::string &path, TzdbSnapshotHandle &snap, const Handle &target,
            bool reset = false, bool chain_prev = false) {
    Scratch temp(path + ".tzdl.tmp");
    File file;
    file.Open(temp.path, O_WRONLY);
    auto &meta = snap.meta;
    meta.prev_manifest_offset = (chain_prev && !reset) ? snap.trailer_pos : 0;
    uint64_t start = 0;
    if (meta.prev_manifest_offset) {
        Mapping old(snap.manifest.fd);
        start = snap.trailer_pos + sizeof(meta);
        Write(file.fd, old.At(0, start), start, 0);
    }
    Require(meta.snapshot_epoch < UINT64_MAX && snap.groups.size() <= UINT32_MAX, "epoch or group overflow");
    if (!reset) ++meta.snapshot_epoch;
    meta.magic = TZDB_DELTA_MAGIC;
    meta.version = 1;
    meta.base_footer_offset = target->superblock().footer_offset;
    meta.num_delta_rgs = static_cast<uint32_t>(snap.groups.size());
    std::vector<uint8_t> buffer;
    Add(buffer, &meta.snapshot_epoch, 1);
    Add(buffer, snap.segments.data(), snap.segments.size());
    meta.delta_rg_list_offset = snap.groups.empty() ? 0 : start + buffer.size();
    Add(buffer, snap.groups.data(), snap.groups.size());
    meta.delete_vec_offset = 0;
    if (snap.Deleted()) {
        meta.delete_vec_offset = start + buffer.size();
        snap.bits.resize(Words(meta.total_logical_rows));
        const size_t size = snap.bits.size() * 8;
        TzdbDeleteVecBlockHeader header = {TZDB_DELETE_VEC_MAGIC, 1, meta.snapshot_epoch,
            meta.total_logical_rows, snap.Deleted(), size, tzdb_crc64(snap.bits.data(), size)};
        Add(buffer, &header, 1);
        Add(buffer, snap.bits.data(), snap.bits.size());
    }
    Record record = {Id(target->fd_buffered()), target->superblock().superblock_crc64,
                     snap.segments.size(), 0};
    Add(buffer, &record, 1);
    buffer.resize(buffer.size() - sizeof(uint64_t));
    record.metadata_crc = tzdb_crc64(buffer.data(), buffer.size());
    Add(buffer, &record.metadata_crc, 1);
    meta.crc64 = tzdb_crc64(&meta, offsetof(TzdbDeltaManifestTrailer, crc64));
    Add(buffer, &meta, 1);
    Write(file.fd, buffer.data(), buffer.size(), start);
    file.Sync();
    Replace(temp.path, path + ".tzdl");
    {
        auto state = TzdbEpochRegistry(path);
        std::lock_guard<std::mutex> lock(state->cache);
        state->active.reset();
    }
    TzdbRegistry::Instance().Invalidate(path);
}

void SameSchema(const Handle &base, const Handle &other) {
    Require(base->col_names() == other->col_names() && base->duckdb_types() == other->duckdb_types(),
            "append schema changed");
}

void Visit(const Snapshot &snap, const std::function<void(DataChunk &)> &visit,
           const std::function<void()> &on_boundary = {}) {
    VisitDeltaRows(*snap->base, 0, snap->bits, visit);
    if (on_boundary) on_boundary();
    if (snap->segments.empty()) return;
    Mapping data(snap->data.fd);
    size_t index = 0;
    uint64_t offset = snap->base->total_rows();
    for (const auto &segment : snap->segments) {
        const auto bytes = data.At(segment.start, segment.size);
        Require(tzdb_crc64(bytes, segment.size) == segment.crc, "corrupt append segment");
        Scratch temp(ScratchPrefix(snap->base->path(), "tenzza-segment"));
        File file;
        file.Open(temp.path, O_WRONLY);
        Write(file.fd, bytes, segment.size, 0);
        Handle part = Raw(temp.path);
        SameSchema(snap->base, part);
        for (uint32_t rg = 0; rg < part->rg_count(); ++rg) {
            const auto &group = snap->groups.at(index++);
            const auto &stripe = part->stripes().at(part->stripe_of_rg(rg));
            Require(group.row_start == offset + part->row_start(rg) && group.row_count == part->row_count(rg) &&
                    group.rg_offset == segment.start + stripe.stripe_file_offset &&
                    group.rg_byte_length == stripe.stripe_bytes &&
                    group.crc64 == tzdb_crc64(data.At(group.rg_offset, stripe.stripe_bytes), stripe.stripe_bytes),
                    "invalid append stripe");
        }
        VisitDeltaRows(*part, offset, snap->bits, visit);
        if (on_boundary) on_boundary();
        offset += part->total_rows();
    }
    Require(index == snap->groups.size() && offset == snap->meta.total_logical_rows, "incomplete append");
}

Handle Materialize(const Snapshot &snap, const std::string &target, bool emit_subpage_index) {
    struct Restore {
        bool previous;
        ~Restore() { materializing = previous; }
    } restore = {materializing};
    materializing = true;
    TzdbParallelWriteOptions options;
    options.file_path = target;
    options.col_names = snap->base->col_names();
    options.col_types = snap->base->duckdb_types();
    options.emit_agg_stats = snap->base->has_agg_stats();
    options.emit_subpage_index = emit_subpage_index;
    if (snap->base->rg_count()) options.outer_codec_pref = snap->base->chunk(0, 0).outer_codec;
    TzdbParallelWriter writer;
    std::string error;
    Require(writer.Open(options, error), error);
    TzdbLocalRgBuffer buffer;
    buffer.Init(writer.col_schemas(), writer.rg_target_rows());
    Visit(
        snap,
        [&](DataChunk &chunk) {
            buffer.AppendChunk(chunk);
            if (buffer.ShouldFlush()) Require(writer.FlushLocalRg(buffer, error), error);
        },
        [&]() {
            if (buffer.buffered_rows() >= 65536ULL) {
                Require(writer.FlushLocalRg(buffer, error), error);
            }
        });
    if (buffer.buffered_rows()) Require(writer.FlushLocalRg(buffer, error), error);
    TzdbWriteStats stats;
    Require(writer.Finalize(stats, nullptr, error), error);
    Handle result = Raw(target);
    Require(result->total_rows() == snap->meta.live_rows, "live count mismatch");
    return result;
}

bool SameBase(const Snapshot &left, const Snapshot &right) {
    return Id(left->base->fd_buffered()) == Id(right->base->fd_buffered());
}

} // namespace

bool DeltaBaseOnly() { return base_only; }
bool DeltaMaterializing() { return materializing; }

TzdbWriteStats ReadDeltaWriteStats(const std::string &name) {
    Snapshot snap = Pin(tzdb_detail::CanonicalizePath(name));
    TzdbWriteStats stats;
    stats.total_rows = snap->meta.live_rows;
    stats.file_bytes = snap->base->file_size();
    for (const auto &segment : snap->segments) stats.file_bytes += segment.size;
    stats.num_rgs = snap->base->rg_count() + snap->meta.num_delta_rgs;
    stats.num_stripes = snap->base->num_stripes();
    uint64_t previous = UINT64_MAX;
    for (const auto &group : snap->groups) {
        if (previous != group.rg_offset) ++stats.num_stripes;
        previous = group.rg_offset;
    }
    return stats;
}

Handle OpenDeltaBase(const std::string &path, std::string &err) {
    struct Restore {
        bool previous;
        ~Restore() { base_only = previous; }
    } restore = {base_only};
    base_only = true;
    return TzdbTableHandle::Open(path, err);
}

bool HasDeltaManifest(const std::string &path) {
    struct stat info;
    return ::lstat((path + ".tzdl").c_str(), &info) == 0 || errno != ENOENT;
}

Handle PinDeltaView(Handle base, std::string &err) {
    try {
        const std::string path = base->path();
        Snapshot snap = Pin(path, base);
        auto state = TzdbEpochRegistry(path);
        if (!snap->HasDelta()) {
            std::lock_guard<std::mutex> lock(state->cache);
            state->active.reset();
            return snap->base;
        }
        {
            std::lock_guard<std::mutex> lock(state->cache);
            Snapshot cached = state->active;
            if (cached && SameBase(cached, snap) && Id(cached->manifest.fd) == Id(snap->manifest.fd)) {
                return Handle(cached, cached->view.get());
            }
        }
        snap->view_path.reset(new Scratch(ScratchPrefix(path, "tenzza-view")));
        snap->view = Materialize(snap, snap->view_path->path, snap->base->has_subpage_index());
        std::lock_guard<std::mutex> lock(state->cache);
        if (Current(snap->manifest.fd, path + ".tzdl")) state->active = snap;
        return Handle(snap, snap->view.get());
    } catch (const std::exception &ex) {
        err = ex.what();
        return Handle();
    }
}

void CommitDeltaAppend(const std::string &name, const std::string &staged, uint64_t &total_bytes) {
    const std::string path = tzdb_detail::CanonicalizePath(name);
    Handle part = Raw(staged);
    WriterLock lock(path);
    Snapshot snap = Pin(path);
    SameSchema(snap->base, part);
    total_bytes = snap->base->file_size();
    if (!part->total_rows()) return;
    Mapping map(part->fd_buffered());
    File data;
    data.Open(path + ".tzdl.data", O_WRONLY | O_CREAT);
    off_t end = ::lseek(data.fd, 0, SEEK_END);
    if (end < 0) Check(-1, "seek");
    const uint64_t start = static_cast<uint64_t>(end);
    Require(map.size <= uint64_t(INT64_MAX) - start &&
            part->total_rows() <= UINT64_MAX - snap->meta.total_logical_rows, "append overflow");
    Write(data.fd, map.bytes, map.size, start);
    data.Sync();
    snap->segments.push_back(Segment{start, map.size, tzdb_crc64(map.bytes, map.size)});
    for (uint32_t rg = 0; rg < part->rg_count(); ++rg) {
        const auto &stripe = part->stripes().at(part->stripe_of_rg(rg));
        const auto bytes = map.At(stripe.stripe_file_offset, stripe.stripe_bytes);
        snap->groups.push_back(TzdbDeltaRgEntry{start + stripe.stripe_file_offset, stripe.stripe_bytes,
            snap->meta.total_logical_rows + part->row_start(rg), part->row_count(rg),
            snap->meta.snapshot_epoch + 1, tzdb_crc64(bytes, stripe.stripe_bytes)});
    }
    snap->meta.total_logical_rows += part->total_rows();
    snap->meta.live_rows += part->total_rows();
    Commit(path, *snap, snap->base);
    total_bytes += start + map.size;
}

namespace {
void SwapBase(const std::string &path, const Handle &target, TzdbSnapshotHandle &next) {
    File incoming;
    incoming.Open(target->path());
    Check(::flock(incoming.fd, LOCK_EX), "lock replacement");
    Commit(path, next, target, false, true);
    Replace(target->path(), path);
    Commit(path, next, target, true, false);
    if (next.segments.empty() && ::unlink((path + ".tzdl.data").c_str()) && errno != ENOENT) {
        Check(-1, "remove compacted data");
    }
}
} // namespace

void PublishStaticTzdb(const std::string &name, const std::string &staged) {
    const std::string path = tzdb_detail::CanonicalizePath(name);
    WriterLock lock(path);
    if (!HasDeltaManifest(path)) {
        Replace(staged, path);
        return;
    }
    Snapshot next = Pin(path);
    Handle target = Raw(staged);
    next->groups.clear();
    next->segments.clear();
    next->bits.clear();
    next->meta.total_logical_rows = next->meta.live_rows = target->total_rows();
    SwapBase(path, target, *next);
}

namespace {
struct Mutation {
    uint64_t rows, count, epoch;
};

Mutation Compact(const std::string &path) {
    for (;;) {
        Snapshot pinned = Pin(path);
        if (!pinned->HasDelta()) return Mutation{pinned->meta.live_rows, 0, pinned->meta.snapshot_epoch};
        Scratch temp(path + ".compact.tmp");
        Handle target = Materialize(
            pinned, temp.path,
            pinned->base->has_subpage_index() || TzdbDefaultEmitSubPageIndex());
        WriterLock lock(path);
        Snapshot next = Pin(path);
        if (!SameBase(pinned, next)) continue;
        struct stat original;
        Check(::fstat(pinned->base->fd_buffered(), &original), "stat original");
        Check(::fchmod(target->fd_buffered(), original.st_mode & 0777), "restore permissions");
        Check(::fsync(target->fd_buffered()), "sync permissions");
        Require(next->segments.size() >= pinned->segments.size() && next->groups.size() >= pinned->groups.size() &&
                next->meta.total_logical_rows >= pinned->meta.total_logical_rows, "snapshot regression");
        next->segments.erase(next->segments.begin(), next->segments.begin() + pinned->segments.size());
        next->groups.erase(next->groups.begin(), next->groups.begin() + pinned->groups.size());
        const uint64_t reclaimed = pinned->Deleted();
        for (auto &group : next->groups) group.row_start -= reclaimed;
        const uint64_t rows = next->meta.total_logical_rows - reclaimed;
        std::vector<uint64_t> replay;
        if (next->Deleted() > reclaimed) {
            replay.resize(Words(rows));
            uint64_t dest = 0;
            for (uint64_t src = 0; src < next->meta.total_logical_rows; ++src) {
                if (src < pinned->meta.total_logical_rows && Marked(pinned->bits, src)) continue;
                if (Marked(next->bits, src)) replay[dest / 64] |= UINT64_C(1) << (dest % 64);
                ++dest;
            }
        }
        next->bits.swap(replay);
        next->meta.total_logical_rows = rows;
        SwapBase(path, target, *next);
        return Mutation{next->meta.live_rows, reclaimed, next->meta.snapshot_epoch};
    }
}

unique_ptr<MaterializedQueryResult> Query(Connection &connection, const std::string &sql) {
    auto result = connection.Query(sql);
    if (result->HasError()) result->ThrowError();
    return result;
}

Mutation DeleteRows(ClientContext &context, const std::string &path, const std::string &predicate) {
    auto expressions = Parser::ParseExpressionList(predicate);
    if (expressions.size() != 1) throw InvalidInputException("Expected one delete predicate");
    const std::string condition = expressions[0]->ToString();
    for (;;) {
        Snapshot snap = Pin(path);
        Connection connection(*context.db);
        Query(connection, "SET tenzza_execution_mode='duckdb'");
        std::string schema, projection;
        std::string ordinal = "__tenzza_ordinal";
        for (const auto &name : snap->base->col_names()) {
            if (name.size() >= ordinal.size()) ordinal.append(name.size() + 1 - ordinal.size(), '_');
        }
        for (uint32_t col = 0; col < snap->base->num_cols(); ++col) {
            std::string field = "field_" + std::to_string(col);
            if (col) schema += ", ";
            schema += field + " " + snap->base->duckdb_types()[col].ToString();
            projection += ", " + field + " AS " + KeywordHelper::WriteQuoted(snap->base->col_names()[col], '"');
        }
        Query(connection, "CREATE TEMP TABLE delta_input (" + schema + ")");
        Appender appender(connection, "temp", "main", "delta_input");
        Visit(snap, [&](DataChunk &chunk) { appender.AppendDataChunk(chunk); });
        appender.Close();
        auto matches = Query(connection, "SELECT " + ordinal + " FROM (SELECT rowid AS " + ordinal +
            projection + " FROM temp.main.delta_input) AS source WHERE (" + condition + ") ORDER BY 1");
        const uint64_t count = matches->RowCount();
        if (!count) return Mutation{0, snap->Deleted(), snap->meta.snapshot_epoch};
        snap->bits.resize(Words(snap->meta.total_logical_rows));
        uint64_t logical = 0, dense = 0;
        for (idx_t index = 0; index < count; ++index) {
            const uint64_t wanted = matches->GetValue(0, index).GetValue<uint64_t>();
            while (logical < snap->meta.total_logical_rows) {
                if (!Marked(snap->bits, logical) && dense++ == wanted) break;
                ++logical;
            }
            Require(logical < snap->meta.total_logical_rows, "invalid predicate ordinal");
            snap->bits[logical / 64] |= UINT64_C(1) << (logical % 64);
            ++logical;
        }
        WriterLock lock(path);
        Snapshot current = Pin(path);
        if (!SameBase(snap, current) || snap->meta.snapshot_epoch != current->meta.snapshot_epoch) continue;
        snap->meta.live_rows -= count;
        Commit(path, *snap, snap->base);
        return Mutation{count, snap->Deleted(), snap->meta.snapshot_epoch};
    }
}

struct DeltaBind : TableFunctionData {
    std::string path, predicate;
    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<DeltaBind>();
        copy->path = path;
        copy->predicate = predicate;
        return std::move(copy);
    }
    bool Equals(const FunctionData &data) const override {
        const auto &other = data.Cast<DeltaBind>();
        return path == other.path && predicate == other.predicate;
    }
};

enum class Operation { Info, Delete, Compact };

template<Operation op>
unique_ptr<FunctionData> Bind(ClientContext &context, TableFunctionBindInput &input,
                              vector<LogicalType> &types, vector<string> &names) {
    for (const auto &value : input.inputs) {
        if (value.IsNull()) throw InvalidInputException("NULL delta argument");
    }
    auto result = make_uniq<DeltaBind>();
    const auto name = input.inputs[0].GetValue<string>();
    if (name.empty() || name.find('\0') != string::npos) throw InvalidInputException("Invalid delta path");
    result->path = CanonicalizePath(FileSystem::GetFileSystem(context).ExpandPath(name));
    if (op == Operation::Info) {
        names = {"snapshot_epoch", "base_rows", "delta_rgs", "delta_rows", "deleted_rows", "live_rows", "has_delta"};
        types.assign(6, LogicalType::UBIGINT);
        types.push_back(LogicalType::BOOLEAN);
    } else {
        if (op == Operation::Delete) {
            result->predicate = input.inputs[1].GetValue<string>();
            names = {"deleted_rows", "total_deleted", "snapshot_epoch"};
        } else names = {"live_rows", "reclaimed_rows", "snapshot_epoch"};
        types = {LogicalType::BIGINT, LogicalType::BIGINT, LogicalType::UBIGINT};
    }
    return std::move(result);
}

struct DeltaState : GlobalTableFunctionState { bool done = false; };

unique_ptr<GlobalTableFunctionState> Init(ClientContext &, TableFunctionInitInput &) {
    return make_uniq<DeltaState>();
}

template<Operation op>
void Execute(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    auto &state = input.global_state->Cast<DeltaState>();
    if (state.done) { output.SetCardinality(0); return; }
    state.done = true;
    const auto &args = input.bind_data->Cast<DeltaBind>();
    output.SetCardinality(1);
    if (op == Operation::Info) {
        Snapshot snap = Pin(args.path);
        uint64_t base = snap->base->total_rows();
        uint64_t values[] = {snap->meta.snapshot_epoch, base, snap->groups.size(),
                             snap->meta.total_logical_rows - base, snap->Deleted(), snap->meta.live_rows};
        for (idx_t col = 0; col < 6; ++col) output.SetValue(col, 0, Value::UBIGINT(values[col]));
        output.SetValue(6, 0, Value::BOOLEAN(snap->HasDelta()));
    } else {
        Mutation result = op == Operation::Delete ? DeleteRows(context, args.path, args.predicate) : Compact(args.path);
        output.SetValue(0, 0, Value::BIGINT(static_cast<int64_t>(result.rows)));
        output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(result.count)));
        output.SetValue(2, 0, Value::UBIGINT(result.epoch));
    }
}

template<Operation op>
void Register(const Connection &con, const string &name) {
    vector<LogicalType> arguments(1, LogicalType::VARCHAR);
    if (op == Operation::Delete) arguments.push_back(LogicalType::VARCHAR);
    TableFunction function(name, arguments, Execute<op>, Bind<op>, Init);
    CreateTableFunctionInfo info(function);
    Catalog::GetSystemCatalog(*con.context).CreateTableFunction(*con.context, info);
}
} // namespace

void RegisterTzdbDeltaFunctions(const Connection &con) {
    Register<Operation::Info>(con, "tenzza_tzdb_delta_info");
    Register<Operation::Delete>(con, "tenzza_delete_tzdb");
    Register<Operation::Compact>(con, "tenzza_compact_tzdb");
}

} // namespace tenzza
} // namespace duckdb
