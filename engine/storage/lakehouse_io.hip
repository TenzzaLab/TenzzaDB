#include "runtime/gpu_compat.hpp"
#include "storage/lakehouse_io.hpp"

#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <unistd.h>
#include <vector>

#ifdef __linux__
#include <sys/syscall.h>
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/mman.h>
#define TENZZA_LAKEHOUSE_URING 1
#endif
#if !defined(TENZZA_GPU_BACKEND_ROCM) && __has_include(<cufile.h>)
#include <cufile.h>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <strings.h>
#define TENZZA_LAKEHOUSE_CUFILE 1
#endif
#endif

namespace tenzza::storage::lakehouse {
namespace {

class DirectReader {
public:
#ifdef TENZZA_LAKEHOUSE_CUFILE
    DirectReader() {
        std::ifstream version("/proc/version");
        std::string line;
        if (!std::getline(version, line) || ::strcasestr(line.c_str(), "microsoft") ||
            ::strcasestr(line.c_str(), "wsl")) return;
        library_ = ::dlopen("libcufile.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (!library_) return;
        if (!resolve(open_, "cuFileDriverOpen") ||
            (!resolve(close_, "cuFileDriverClose_v2") && !resolve(close_, "cuFileDriverClose")) ||
            !resolve(register_file_, "cuFileHandleRegister") ||
            !resolve(release_file_, "cuFileHandleDeregister") ||
            !resolve(register_buffer_, "cuFileBufRegister") ||
            !resolve(release_buffer_, "cuFileBufDeregister") || !resolve(read_, "cuFileRead")) return;
        ready_ = open_().err == CU_FILE_SUCCESS;
    }

    ~DirectReader() {
        if (ready_) (void)close_();
        if (library_) ::dlclose(library_);
    }

    bool available() const { return ready_; }

    bool read(const Request &req) const {
        CUfileDescr_t descriptor{};
        descriptor.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        descriptor.handle.fd = req.fd;
        CUfileHandle_t handle = nullptr;
        if (register_file_(&handle, &descriptor).err != CU_FILE_SUCCESS) return false;
        const bool registered = register_buffer_(req.d_dst_buf, req.byte_length, 0).err == CU_FILE_SUCCESS;
        const ssize_t result = read_(handle, req.d_dst_buf, req.byte_length, req.file_offset, 0);
        if (registered) (void)release_buffer_(req.d_dst_buf);
        release_file_(handle);
        return result == static_cast<ssize_t>(req.byte_length);
    }

private:
    template <typename Function>
    bool resolve(Function &function, const char *name) {
        function = reinterpret_cast<Function>(::dlsym(library_, name));
        return function != nullptr;
    }

    void *library_ = nullptr;
    bool ready_ = false;
    decltype(&cuFileDriverOpen) open_ = nullptr;
    decltype(&cuFileDriverClose) close_ = nullptr;
    decltype(&cuFileHandleRegister) register_file_ = nullptr;
    decltype(&cuFileHandleDeregister) release_file_ = nullptr;
    decltype(&cuFileBufRegister) register_buffer_ = nullptr;
    decltype(&cuFileBufDeregister) release_buffer_ = nullptr;
    decltype(&cuFileRead) read_ = nullptr;
#else
    bool available() const { return false; }
    bool read(const Request &) const { return false; }
#endif
};

const DirectReader &direct_reader() {
    static const DirectReader reader;
    return reader;
}

#ifdef TENZZA_LAKEHOUSE_URING
class Mapping {
public:
    Mapping() = default;
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    ~Mapping() {
        if (base_ != MAP_FAILED) ::munmap(base_, size_);
    }
    bool map(int fd, off_t offset, size_t size) {
        size_ = size;
        base_ = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
        return base_ != MAP_FAILED;
    }
    template <typename Value>
    Value *at(size_t offset) const {
        return reinterpret_cast<Value *>(static_cast<unsigned char *>(base_) + offset);
    }
private:
    void *base_ = MAP_FAILED;
    size_t size_ = 0;
};

class ReadQueue {
public:
    ~ReadQueue() {
        if (fd_ >= 0) ::close(fd_);
    }

    bool init() {
        io_uring_params params{};
        fd_ = static_cast<int>(::syscall(SYS_io_uring_setup, kDepth, &params));
        if (fd_ < 0 || params.sq_entries < kDepth) return false;
        const size_t sq_size = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        const size_t cq_size = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        const bool shared = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (!submission_.map(fd_, IORING_OFF_SQ_RING, shared ? std::max(sq_size, cq_size) : sq_size) ||
            (!shared && !completion_.map(fd_, IORING_OFF_CQ_RING, cq_size)) ||
            !entries_.map(fd_, IORING_OFF_SQES, params.sq_entries * sizeof(io_uring_sqe))) return false;
        const Mapping &cq = shared ? submission_ : completion_;
        sq_tail_ = submission_.at<unsigned>(params.sq_off.tail);
        sq_mask_ = *submission_.at<unsigned>(params.sq_off.ring_mask);
        indices_ = submission_.at<unsigned>(params.sq_off.array);
        cq_head_ = cq.at<unsigned>(params.cq_off.head);
        cq_tail_ = cq.at<unsigned>(params.cq_off.tail);
        cq_mask_ = *cq.at<unsigned>(params.cq_off.ring_mask);
        results_ = cq.at<io_uring_cqe>(params.cq_off.cqes);
        return enter(0, 0) == 0;
    }

    bool read(const Wave &wave) {
        unsigned tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
        for (unsigned index = 0; index < wave.count; ++index) {
            const auto &range = wave.ranges[index];
            const unsigned slot = tail++ & sq_mask_;
            indices_[slot] = slot;
            auto &entry = entries_.at<io_uring_sqe>(0)[slot];
            std::memset(&entry, 0, sizeof(entry));
            entry.opcode = IORING_OP_READ;
            entry.fd = range.fd;
            entry.off = range.offset;
            entry.addr = reinterpret_cast<uintptr_t>(range.host);
            entry.len = range.read_size;
            entry.user_data = index;
        }
        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
        unsigned submitted = 0;
        while (submitted < wave.count) {
            const int result = enter(wave.count - submitted, 0);
            if (result <= 0) break;
            submitted += static_cast<unsigned>(result);
        }
        bool complete = submitted == wave.count;
        unsigned head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
        for (unsigned received = 0; received < submitted; ++received) {
            unsigned enter_failures = 0;
            while (head == __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE)) {
                if (enter(0, 1) < 0) {
                    complete = false;
                    if (++enter_failures >= 50u) {
                        __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                        return false;
                    }
                    pollfd descriptor{fd_, POLLIN, 0};
                    (void)::poll(&descriptor, 1, 20);
                } else {
                    enter_failures = 0;
                }
            }
            const auto &result = results_[head++ & cq_mask_];
            const Range &range = wave.ranges[result.user_data];
            if (result.res < 0 || static_cast<size_t>(result.res) < range.prefix + range.bytes) complete = false;
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
        return complete;
    }

private:
    int enter(unsigned submit, unsigned wait) const {
        long result;
        do {
            result = ::syscall(SYS_io_uring_enter, fd_, submit, wait,
                               wait ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
        } while (result < 0 && errno == EINTR);
        return static_cast<int>(result);
    }

    int fd_ = -1;
    Mapping submission_, completion_, entries_;
    unsigned *sq_tail_ = nullptr;
    unsigned *indices_ = nullptr;
    unsigned *cq_head_ = nullptr;
    unsigned *cq_tail_ = nullptr;
    io_uring_cqe *results_ = nullptr;
    unsigned sq_mask_ = 0;
    unsigned cq_mask_ = 0;
};
#else
struct ReadQueue {
    bool init() { return false; }
    bool read(const Wave &) { return false; }
};
#endif

Transport host_transport() {
    static const Transport transport = ReadQueue{}.init() ? TENZZA_IO_TRANSPORT_IO_URING : TENZZA_IO_TRANSPORT_PREAD;
    return transport;
}

Transport select_transport() {
    const char *mode = std::getenv("TENZZA_IO_TRANSPORT");
    if (mode && std::strcmp(mode, "pread") == 0) return TENZZA_IO_TRANSPORT_PREAD;
    if (mode && std::strcmp(mode, "io_uring") == 0) return host_transport();
    static std::once_flag once;
    static Transport selected = TENZZA_IO_TRANSPORT_PREAD;
    std::call_once(once, [] {
        selected = direct_reader().available() ? TENZZA_IO_TRANSPORT_GDS_CUFILE : host_transport();
    });
    return selected;
}

TenzzaStatus read_exact(const Range &range) {
    size_t filled = 0;
    while (filled < range.prefix + range.bytes) {
        const ssize_t result = ::pread(range.fd, range.host + filled, range.read_size - filled,
                                       range.offset + static_cast<off_t>(filled));
        if (result < 0 && errno == EINTR) continue;
        if (result < 0) return errno == EBADF || errno == EINVAL ? TENZZA_ERR_INVALID_ARG : TENZZA_ERR_CORRUPT_INPUT;
        if (!result) return TENZZA_ERR_EMPTY_OR_BOUNDS;
        filled += static_cast<size_t>(result);
    }
    return TENZZA_OK;
}

unsigned worker_limit() {
    unsigned limit = std::max(1u, std::thread::hardware_concurrency());
    if (const char *setting = std::getenv("TENZZA_MAX_CPU_THREADS")) {
        char *end = nullptr;
        const long value = std::strtol(setting, &end, 10);
        if (*end == '\0' && value > 0 && value < static_cast<long>(limit)) limit = static_cast<unsigned>(value);
    }
    return std::min(kDepth, limit);
}

class PreadPool {
public:
    ~PreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        start_.notify_all();
        for (auto &worker : workers_) worker.join();
    }

    TenzzaStatus read(const Wave &wave) {
        const unsigned count = std::min(worker_limit(), wave.count);
        while (workers_.size() + 1 < count) workers_.emplace_back([this] { run(); });
        {
            std::lock_guard<std::mutex> lock(mutex_);
            wave_ = &wave;
            next_ = 0;
            remaining_ = wave.count;
        }
        start_.notify_all();
        std::unique_lock<std::mutex> lock(mutex_);
        process(lock);
        finished_.wait(lock, [this] { return remaining_ == 0; });
        wave_ = nullptr;
        for (unsigned index = 0; index < wave.count; ++index) {
            if (status_[index] != TENZZA_OK) return status_[index];
        }
        return TENZZA_OK;
    }

private:
    void process(std::unique_lock<std::mutex> &lock) {
        while (wave_ && next_ < wave_->count) {
            const unsigned index = next_++;
            const Range &range = wave_->ranges[index];
            lock.unlock();
            status_[index] = read_exact(range);
            lock.lock();
            if (--remaining_ == 0) finished_.notify_one();
        }
    }

    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            start_.wait(lock, [this] { return stopping_ || (wave_ && next_ < wave_->count); });
            if (stopping_) return;
            process(lock);
        }
    }

    std::mutex mutex_;
    std::condition_variable start_, finished_;
    std::vector<std::thread> workers_;
    std::array<TenzzaStatus, kDepth> status_{};
    const Wave *wave_ = nullptr;
    unsigned next_ = 0;
    unsigned remaining_ = 0;
    bool stopping_ = false;
};

class StreamRing {
public:
    explicit StreamRing(hipStream_t stream) : stream_(stream) {}
    ~StreamRing() {
        (void)drain();
        for (auto &slot : slots_) {
            if (slot.event) (void)hipEventDestroy(slot.event);
            if (slot.host) (void)hipHostFree(slot.host);
        }
    }

    TenzzaStatus acquire(unsigned char *&host) {
        auto &slot = slots_[current_];
        if (!slot.host) {
            if (hipHostMalloc(&slot.host, kSlabBytes, hipHostMallocDefault) != hipSuccess)
                return TENZZA_ERR_DEVICE_ALLOC;
            if (hipEventCreateWithFlags(&slot.event, hipEventDisableTiming) != hipSuccess)
                return TENZZA_ERR_DEVICE;
        } else if (hipEventSynchronize(slot.event) != hipSuccess) {
            return TENZZA_ERR_DEVICE;
        }
        host = slot.host;
        return TENZZA_OK;
    }

    TenzzaStatus upload(const Wave &wave) {
        for (unsigned index = 0; index < wave.count; ++index) {
            const auto &range = wave.ranges[index];
            if (hipMemcpyAsync(range.device, range.host + range.prefix, range.bytes,
                               hipMemcpyHostToDevice, stream_) != hipSuccess) return TENZZA_ERR_DEVICE;
            pending_ = true;
        }
        if (hipEventRecord(slots_[current_].event, stream_) != hipSuccess) return TENZZA_ERR_DEVICE;
        current_ = (current_ + 1) % slots_.size();
        return TENZZA_OK;
    }

    TenzzaStatus drain() {
        if (pending_ && hipStreamSynchronize(stream_) != hipSuccess) return TENZZA_ERR_DEVICE;
        pending_ = false;
        return TENZZA_OK;
    }

private:
    struct Slot {
        unsigned char *host = nullptr;
        hipEvent_t event = nullptr;
    };
    std::array<Slot, 2> slots_{};
    size_t current_ = 0;
    hipStream_t stream_;
    bool pending_ = false;
};

TenzzaStatus staged_read(Cursor cursor, hipStream_t stream, Transport &tier) {
    StreamRing buffers(stream);
    ReadQueue queue;
    PreadPool pool;
    if (tier == TENZZA_IO_TRANSPORT_IO_URING && !queue.init()) tier = TENZZA_IO_TRANSPORT_PREAD;
    while (!cursor.done()) {
        unsigned char *host = nullptr;
        auto status = buffers.acquire(host);
        if (status != TENZZA_OK) return status;
        const Wave wave = cursor.next(host, kSlabBytes);
        if (tier == TENZZA_IO_TRANSPORT_IO_URING && !queue.read(wave)) tier = TENZZA_IO_TRANSPORT_PREAD;
        if (tier == TENZZA_IO_TRANSPORT_PREAD) {
            status = pool.read(wave);
            if (status != TENZZA_OK) return status;
        }
        status = buffers.upload(wave);
        if (status != TENZZA_OK) return status;
    }
    return buffers.drain();
}

class DeviceScope {
public:
    bool select(int device) {
        if (hipGetDevice(&previous_) != hipSuccess) return false;
        if (previous_ == device) return true;
        changed_ = hipSetDevice(device) == hipSuccess;
        return changed_;
    }
    ~DeviceScope() {
        if (changed_) (void)hipSetDevice(previous_);
    }
private:
    int previous_ = 0;
    bool changed_ = false;
};

TenzzaStatus execute(const Request *requests, uint32_t count, hipStream_t stream, int device, Transport &tier) {
    if (device < 0 || (count && !requests)) return TENZZA_ERR_INVALID_ARG;
    constexpr uint64_t max_offset = std::numeric_limits<off_t>::max();
    for (uint32_t index = 0; index < count; ++index) {
        const auto &req = requests[index];
        if (req.flags || (req.byte_length && (req.fd < 0 || !req.d_dst_buf))) return TENZZA_ERR_INVALID_ARG;
        if (req.file_offset > max_offset || req.byte_length > max_offset - req.file_offset ||
            req.byte_length > UINTPTR_MAX - reinterpret_cast<uintptr_t>(req.d_dst_buf)) return TENZZA_ERR_OVERFLOW;
    }
    Cursor cursor(requests, count);
    if (cursor.done()) {
        tier = select_transport();
        return TENZZA_OK;
    }
    DeviceScope scope;
    if (!scope.select(device)) return TENZZA_ERR_DEVICE;
    hipStreamCaptureStatus capture{};
    if (stream && hipStreamIsCapturing(stream, &capture) != hipSuccess) return TENZZA_ERR_DEVICE;
    if (capture != hipStreamCaptureStatusNone) return TENZZA_ERR_UNSUPPORTED;
    tier = select_transport();
    if (tier == TENZZA_IO_TRANSPORT_GDS_CUFILE) {
        if (hipStreamSynchronize(stream) != hipSuccess) return TENZZA_ERR_DEVICE;
        for (uint32_t index = 0; index < count; ++index) {
            if (requests[index].byte_length && !direct_reader().read(requests[index])) {
                tier = host_transport();
                return staged_read(Cursor(requests + index, count - index), stream, tier);
            }
        }
        return TENZZA_OK;
    }
    return staged_read(cursor, stream, tier);
}

}
}

extern "C" int32_t tenzza_lakehouse_io_probe_transport(int32_t device_id) {
    if (device_id < 0) return TENZZA_ERR_INVALID_ARG;
    try {
        return tenzza::storage::lakehouse::select_transport();
    } catch (...) {
        return TENZZA_IO_TRANSPORT_PREAD;
    }
}

extern "C" int32_t tenzza_lakehouse_io_read_batch(const TenzzaLakehouseIoReadReq *reqs,
                                                   uint32_t num_reqs, TenzzaStream stream,
                                                   int32_t *transport_used_out, int32_t device_id) {
    try {
        auto tier = TENZZA_IO_TRANSPORT_PREAD;
        const auto status = tenzza::storage::lakehouse::execute(reqs, num_reqs, static_cast<hipStream_t>(stream),
                                                               device_id, tier);
        if (transport_used_out) *transport_used_out = tier;
        return status;
    } catch (const std::bad_alloc &) {
        return TENZZA_ERR_DEVICE_ALLOC;
    } catch (...) {
        return TENZZA_ERR_DEVICE;
    }
}
