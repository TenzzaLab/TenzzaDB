#include "rtc_loader.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <utility>
#include <vector>

namespace tenzza::jit {
namespace {

class Library {
public:
    explicit Library(const char *name, const char *fallback = nullptr,
                     const char *fallback2 = nullptr)
        : handle_(OpenNoDelete(name)) {
        if (!handle_ && fallback) handle_ = OpenNoDelete(fallback);
        if (!handle_ && fallback2) handle_ = OpenNoDelete(fallback2);
    }
    Library(const Library &) = delete;
    Library &operator=(const Library &) = delete;
    ~Library() {
        if (handle_) dlclose(handle_);
    }
    template <typename Function>
    bool Resolve(Function &fn, const char *name) const {
        if (!handle_) return false;
        fn = reinterpret_cast<Function>(dlsym(handle_, name));
        return fn != nullptr;
    }

private:
    static void *OpenNoDelete(const char *name) noexcept {
        constexpr int kFlags = RTLD_NOW | RTLD_LOCAL
#ifdef RTLD_NODELETE
                               | RTLD_NODELETE
#endif
            ;
        return dlopen(name, kFlags);
    }

    void *handle_;
};

struct Rtc {
    using Size = int (*)(void *, std::size_t *);
    using Read = int (*)(void *, char *);
    int (*create)(void **, const char *, const char *, int, const char **, const char **) = nullptr;
    int (*destroy)(void **) = nullptr;
    int (*compile)(void *, int, const char **) = nullptr;
    Size log_size = nullptr;
    Read log_data = nullptr;
    Size image_size = nullptr;
    Read image_data = nullptr;
    int (*lookup)(void **, void *, const char *) = nullptr;
    int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                  unsigned, void *, void **, void **) = nullptr;
    int (*unload)(void *) = nullptr;
    bool compiler_ready = false;
    bool driver_ready = false;

#ifndef TENZZA_GPU_BACKEND_ROCM
    Library compiler{"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"};
    Library driver{"libcuda.so.1", "libcuda.so"};
    Size ptx_size = nullptr;
    Read ptx_data = nullptr;
    int (*init)(unsigned) = nullptr;
    int (*get_device)(int *, int) = nullptr;
    int (*capability)(int *, int *, int) = nullptr;
    int (*retain)(void **, int) = nullptr;
    int (*release)(int) = nullptr;
    int (*push)(void *) = nullptr;
    int (*pop)(void **) = nullptr;
    int (*load)(void **, const void *, unsigned, int *, void **) = nullptr;
    int (*dev_attr)(int *, int, int) = nullptr;
    int (*func_get_attr)(int *, int, void *) = nullptr;
    int (*func_set_attr)(void *, int, int) = nullptr;

    void ResolveAll() {
        compiler_ready =
            compiler.Resolve(create, "nvrtcCreateProgram") &&
            compiler.Resolve(destroy, "nvrtcDestroyProgram") &&
            compiler.Resolve(compile, "nvrtcCompileProgram") &&
            compiler.Resolve(image_size, "nvrtcGetCUBINSize") &&
            compiler.Resolve(image_data, "nvrtcGetCUBIN") &&
            compiler.Resolve(ptx_size, "nvrtcGetPTXSize") &&
            compiler.Resolve(ptx_data, "nvrtcGetPTX");
        (void)compiler.Resolve(log_size, "nvrtcGetProgramLogSize");
        (void)compiler.Resolve(log_data, "nvrtcGetProgramLog");

        driver_ready =
            driver.Resolve(init, "cuInit") && driver.Resolve(get_device, "cuDeviceGet") &&
            driver.Resolve(capability, "cuDeviceComputeCapability") &&
            driver.Resolve(retain, "cuDevicePrimaryCtxRetain") &&
            (driver.Resolve(release, "cuDevicePrimaryCtxRelease_v2") ||
             driver.Resolve(release, "cuDevicePrimaryCtxRelease")) &&
            driver.Resolve(push, "cuCtxPushCurrent_v2") &&
            driver.Resolve(pop, "cuCtxPopCurrent_v2") &&
            driver.Resolve(load, "cuModuleLoadDataEx") &&
            driver.Resolve(lookup, "cuModuleGetFunction") &&
            driver.Resolve(launch, "cuLaunchKernel") && driver.Resolve(unload, "cuModuleUnload");
        (void)driver.Resolve(dev_attr, "cuDeviceGetAttribute");
        (void)driver.Resolve(func_get_attr, "cuFuncGetAttribute");
        (void)driver.Resolve(func_set_attr, "cuFuncSetAttribute");
    }
#else
    Library compiler{"libhiprtc.so.6", "libhiprtc.so.5", "libhiprtc.so"};
    Library driver{"libamdhip64.so.6", "libamdhip64.so.5", "libamdhip64.so"};
    int (*current)(int *) = nullptr;
    int (*set)(int) = nullptr;
    int (*load)(void **, const void *) = nullptr;
    int (*dev_attr)(int *, int, int) = nullptr;
    int (*func_set_attr)(const void *, int, int) = nullptr;

    void ResolveAll() {
        compiler_ready =
            compiler.Resolve(create, "hiprtcCreateProgram") &&
            compiler.Resolve(destroy, "hiprtcDestroyProgram") &&
            compiler.Resolve(compile, "hiprtcCompileProgram") &&
            compiler.Resolve(image_size, "hiprtcGetCodeSize") &&
            compiler.Resolve(image_data, "hiprtcGetCode");
        (void)compiler.Resolve(log_size, "hiprtcGetProgramLogSize");
        (void)compiler.Resolve(log_data, "hiprtcGetProgramLog");

        driver_ready =
            driver.Resolve(current, "hipGetDevice") && driver.Resolve(set, "hipSetDevice") &&
            driver.Resolve(load, "hipModuleLoadData") &&
            driver.Resolve(lookup, "hipModuleGetFunction") &&
            driver.Resolve(launch, "hipModuleLaunchKernel") &&
            driver.Resolve(unload, "hipModuleUnload");
        (void)driver.Resolve(dev_attr, "hipDeviceGetAttribute");
        (void)driver.Resolve(func_set_attr, "hipFuncSetAttribute");
    }
#endif
};

const Rtc *RawLoader() {
    static const Rtc *const process_lifetime_api = [] {
        auto rtc = std::make_unique<Rtc>();
        rtc->ResolveAll();
        return rtc.release();
    }();
    return process_lifetime_api;
}

const Rtc *Loader() {
    const Rtc *api = RawLoader();
    return (api && api->compiler_ready && api->driver_ready) ? api : nullptr;
}

struct Program {
    const Rtc &api;
    void *handle = nullptr;
    ~Program() {
        if (handle) api.destroy(&handle);
    }
};

void ReadLog(const Rtc &api, void *program, std::string *log_out) {
    if (!log_out || !api.log_size || !api.log_data) return;
    std::size_t bytes = 0u;
    if (api.log_size(program, &bytes) != 0 || bytes == 0u) return;
    log_out->resize(bytes);
    if (api.log_data(program, log_out->data()) != 0) {
        log_out->clear();
        return;
    }
    while (!log_out->empty() && log_out->back() == '\0') log_out->pop_back();
}

bool ReadImage(void *program, Rtc::Size size, Rtc::Read read, std::vector<uint8_t> &image) {
    std::size_t bytes = 0u;
    if (size(program, &bytes) != 0 || !bytes) return false;
    image.resize(bytes);
    return read(program, reinterpret_cast<char *>(image.data())) == 0;
}

#ifndef TENZZA_GPU_BACKEND_ROCM
bool CompileImage(const Rtc &api, int device, const std::string &arch_hint,
                  const std::string &source, std::vector<uint8_t> &image, std::string *log_out) {
    struct Candidate {
        std::string flag;
        bool ptx;
    };
    std::vector<Candidate> candidates;
    if (device >= 0 && api.driver_ready) {
        int cu_dev = 0;
        int major = 0, minor = 0;
        if (api.init(0) != 0 || api.get_device(&cu_dev, device) != 0 ||
            api.capability(&major, &minor, cu_dev) != 0) {
            return false;
        }
        const int cc = major * 10 + minor;
        candidates.push_back({"--gpu-architecture=sm_" + std::to_string(cc), false});
        candidates.push_back({"--gpu-architecture=compute_" + std::to_string(cc), true});
        for (int fallback_cc : {90, 80, 75}) {
            if (fallback_cc < cc) {
                candidates.push_back(
                    {"--gpu-architecture=compute_" + std::to_string(fallback_cc), true});
            }
        }
    } else if (!arch_hint.empty() && arch_hint.find('\0') == std::string::npos) {
        const bool is_ptx = (arch_hint.rfind("compute_", 0) == 0);
        candidates.push_back({"--gpu-architecture=" + arch_hint, is_ptx});
    } else {
        return false;
    }

    constexpr int invalid_option = 5;
    for (const auto &cand : candidates) {
        Program program{api};
        if (api.create(&program.handle, source.c_str(), "stage.cu", 0, nullptr, nullptr) != 0) {
            return false;
        }
        const char *options[] = {cand.flag.c_str(), "-default-device", "--fmad=false",
                                 "--std=c++17", "--device-int128"};
        const int result = api.compile(program.handle, 5, options);
        if (result == invalid_option) continue;
        ReadLog(api, program.handle, log_out);
        if (result != 0) return false;
        return cand.ptx ? ReadImage(program.handle, api.ptx_size, api.ptx_data, image)
                        : ReadImage(program.handle, api.image_size, api.image_data, image);
    }
    return false;
}
#else
bool CompileImage(const Rtc &api, const std::string &arch, const std::string &source,
                  std::vector<uint8_t> &image, std::string *log_out) {
    if (arch.empty() || arch.find('\0') != std::string::npos) return false;
    Program program{api};
    if (api.create(&program.handle, source.c_str(), "stage.hip", 0, nullptr, nullptr) != 0) {
        return false;
    }
    const std::string target = "--offload-arch=" + arch;
    const char *options[] = {target.c_str(), "-ffp-contract=off", "-std=c++17"};
    const int result = api.compile(program.handle, 3, options);
    ReadLog(api, program.handle, log_out);
    return result == 0 && ReadImage(program.handle, api.image_size, api.image_data, image);
}
#endif

} // namespace

struct CompiledJitModule::State {
    const Rtc *api = Loader();
    void *module = nullptr;
    void *function = nullptr;
    int device = -1;
    uint32_t default_dyn_smem = 49152u;
    uint32_t max_dyn_smem = 49152u;
    mutable std::atomic<uint32_t> configured_dyn_smem{49152u};
#ifndef TENZZA_GPU_BACKEND_ROCM
    void *context = nullptr;

    bool Load(const void *data, const char *entry) {
        if (api->retain(&context, device) != 0) return false;
        if (api->push(context) != 0) return false;
        const bool ready = api->load(&module, data, 0, nullptr, nullptr) == 0 &&
                           api->lookup(&function, module, entry) == 0;
        if (ready) {
            int st_b = 0, def_b = 49152, opt_b = 49152;
            if (api->func_get_attr) (void)api->func_get_attr(&st_b, 1, function);
            if (api->dev_attr) {
                if (api->dev_attr(&def_b, 8, device) != 0 || def_b <= 0) def_b = 49152;
                if (api->dev_attr(&opt_b, 97, device) != 0 || opt_b < def_b) opt_b = def_b;
            }
            const uint32_t sb = (st_b > 0) ? static_cast<uint32_t>(st_b) : 0u;
            default_dyn_smem = (static_cast<uint32_t>(def_b) > sb) ? (static_cast<uint32_t>(def_b) - sb) : 0u;
            max_dyn_smem = (api->func_set_attr && static_cast<uint32_t>(opt_b) > sb)
                               ? (static_cast<uint32_t>(opt_b) - sb) : default_dyn_smem;
            configured_dyn_smem.store(default_dyn_smem, std::memory_order_relaxed);
        }
        void *popped = nullptr;
        return api->pop(&popped) == 0 && ready;
    }

    bool ConfigureDynSmem(uint32_t bytes) const {
        uint32_t cur = configured_dyn_smem.load(std::memory_order_acquire);
        if (bytes <= cur) return true;
        if (bytes > max_dyn_smem || !api->func_set_attr || !context) return false;
        if (api->push(context) != 0) return false;
        const int rc = api->func_set_attr(function, 8, static_cast<int>(bytes));
        void *popped = nullptr;
        const int pop_rc = api->pop(&popped);
        if (rc != 0 || pop_rc != 0) return false;
        while (cur < bytes && !configured_dyn_smem.compare_exchange_weak(cur, bytes, std::memory_order_acq_rel)) {}
        return true;
    }

    ~State() {
        if (!context) return;
        if (module && api->push(context) == 0) {
            api->unload(module);
            void *popped = nullptr;
            api->pop(&popped);
        }
        api->release(device);
    }
#else
    bool Load(const void *data, const char *entry) {
        if (api->load(&module, data) != 0 || api->lookup(&function, module, entry) != 0) return false;
        int def_b = 65536;
        if (api->dev_attr && (api->dev_attr(&def_b, 66, device) != 0 || def_b <= 0)) def_b = 65536;
        default_dyn_smem = max_dyn_smem = static_cast<uint32_t>(def_b);
        configured_dyn_smem.store(default_dyn_smem, std::memory_order_relaxed);
        return true;
    }

    bool ConfigureDynSmem(uint32_t bytes) const {
        if (bytes <= configured_dyn_smem.load(std::memory_order_acquire)) return true;
        if (bytes > max_dyn_smem || !api->func_set_attr) return false;
        if (api->func_set_attr(function, 8, static_cast<int>(bytes)) != 0) return false;
        uint32_t cur = configured_dyn_smem.load(std::memory_order_acquire);
        while (cur < bytes && !configured_dyn_smem.compare_exchange_weak(cur, bytes, std::memory_order_acq_rel)) {}
        return true;
    }

    ~State() {
        if (!module) return;
        int previous = -1;
        if (api->current(&previous) != 0) return;
        if (previous != device && api->set(device) != 0) return;
        api->unload(module);
        if (previous != device) api->set(previous);
    }
#endif
};

CompiledJitModule::~CompiledJitModule() = default;

uint32_t CompiledJitModule::MaxDynamicSharedMemoryBytes() const noexcept {
    return state_ ? state_->max_dyn_smem : 0u;
}

bool CompiledJitModule::SetMaxDynamicSharedMemoryBytes(uint32_t bytes) const {
    return state_ && state_->ConfigureDynSmem(bytes);
}

bool CompiledJitModule::Launch(unsigned grid, unsigned block, void *stream, void **args,
                               unsigned shared_mem_bytes) const {
    if (!grid || !block || !args || !state_) return false;
    if (shared_mem_bytes > 0u && !state_->ConfigureDynSmem(shared_mem_bytes)) return false;
    return state_->api->launch(state_->function, grid, 1, 1, block, 1, 1, shared_mem_bytes, stream,
                               args, nullptr) == 0;
}

bool RtcAvailable() {
    return Loader() != nullptr;
}

std::string RtcTargetArchTag(int device, const std::string &arch_hint) {
#ifndef TENZZA_GPU_BACKEND_ROCM
    const Rtc *api = RawLoader();
    if (device >= 0 && api && api->driver_ready) {
        int cu_dev = 0;
        int major = 0, minor = 0;
        if (api->init(0) == 0 && api->get_device(&cu_dev, device) == 0 &&
            api->capability(&major, &minor, cu_dev) == 0 && major > 0) {
            return "sm_" + std::to_string(major * 10 + minor);
        }
    }
    return arch_hint;
#else
    if (!arch_hint.empty()) return arch_hint;
    if (device >= 0) return "rocm_dev" + std::to_string(device);
    return {};
#endif
}

bool CompileToBinaryBytes(int device, const std::string &arch, const std::string &source,
                          std::vector<uint8_t> &bytes_out, std::string *log_out) {
    bytes_out.clear();
    if (log_out) log_out->clear();
    if (source.empty() || source.find('\0') != std::string::npos) return false;
    const Rtc *api = RawLoader();
    if (!api || !api->compiler_ready) return false;
#ifndef TENZZA_GPU_BACKEND_ROCM
    if (device >= 0 && (!api->driver_ready || !BindDevice(device))) return false;
    return CompileImage(*api, device, arch, source, bytes_out, log_out);
#else
    if (device >= 0 && (!api->driver_ready || !BindDevice(device))) return false;
    return CompileImage(*api, arch, source, bytes_out, log_out);
#endif
}

std::shared_ptr<CompiledJitModule> LoadFromBinaryBytes(const std::vector<uint8_t> &bytes,
                                                       const std::string &kernel_name,
                                                       int device) {
    if (device < 0 || bytes.empty() || kernel_name.empty() ||
        kernel_name.find('\0') != std::string::npos || !RtcAvailable() || !BindDevice(device)) {
        return {};
    }
    auto state = std::make_unique<CompiledJitModule::State>();
#ifndef TENZZA_GPU_BACKEND_ROCM
    if (state->api->init(0) != 0 || state->api->get_device(&state->device, device) != 0) {
        return {};
    }
#else
    state->device = device;
#endif
    if (!state->Load(bytes.data(), kernel_name.c_str())) return {};
    auto result = std::shared_ptr<CompiledJitModule>(new CompiledJitModule());
    result->state_ = std::move(state);
    return result;
}

std::shared_ptr<CompiledJitModule> CompileModule(int device, const std::string &arch,
                                                 const std::string &source,
                                                 const std::string &entry) {
    if (device < 0 || source.empty() || entry.empty() || source.find('\0') != std::string::npos ||
        entry.find('\0') != std::string::npos || !RtcAvailable()) {
        return {};
    }
    std::vector<uint8_t> image;
    if (!CompileToBinaryBytes(device, arch, source, image)) return {};
    return LoadFromBinaryBytes(image, entry, device);
}

} // namespace tenzza::jit
