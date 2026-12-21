#include "rtc_loader.hpp"

#include <cstddef>
#include <dlfcn.h>
#include <utility>
#include <vector>

namespace tenzza::jit {
namespace {

class Library {
public:
    explicit Library(const char* name, const char* fallback = nullptr,
                     const char* fallback2 = nullptr)
        : handle_(dlopen(name, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle_ && fallback) handle_ = dlopen(fallback, RTLD_NOW | RTLD_LOCAL);
        if (!handle_ && fallback2) handle_ = dlopen(fallback2, RTLD_NOW | RTLD_LOCAL);
    }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    ~Library() {
        if (handle_) dlclose(handle_);
    }
    template <typename Function>
    bool Resolve(Function& fn, const char* name) const {
        if (!handle_) return false;
        fn = reinterpret_cast<Function>(dlsym(handle_, name));
        return fn != nullptr;
    }

private:
    void* handle_;
};

struct Rtc {
    using Size = int (*)(void*, std::size_t*);
    using Read = int (*)(void*, char*);
    int (*create)(void**, const char*, const char*, int, const char**, const char**) = nullptr;
    int (*destroy)(void**) = nullptr;
    int (*compile)(void*, int, const char**) = nullptr;
    Size image_size = nullptr;
    Read image_data = nullptr;
    int (*lookup)(void**, void*, const char*) = nullptr;
    int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                  unsigned, void*, void**, void**) = nullptr;
    int (*unload)(void*) = nullptr;

#ifndef TENZZA_GPU_BACKEND_ROCM
    Library compiler{"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"};
    Library driver{"libcuda.so.1", "libcuda.so"};
    Size ptx_size = nullptr;
    Read ptx_data = nullptr;
    int (*init)(unsigned) = nullptr;
    int (*get_device)(int*, int) = nullptr;
    int (*capability)(int*, int*, int) = nullptr;
    int (*retain)(void**, int) = nullptr;
    int (*release)(int) = nullptr;
    int (*push)(void*) = nullptr;
    int (*pop)(void**) = nullptr;
    int (*load)(void**, const void*, unsigned, int*, void**) = nullptr;

    bool Resolve() {
        return compiler.Resolve(create, "nvrtcCreateProgram") &&
               compiler.Resolve(destroy, "nvrtcDestroyProgram") &&
               compiler.Resolve(compile, "nvrtcCompileProgram") &&
               compiler.Resolve(image_size, "nvrtcGetCUBINSize") &&
               compiler.Resolve(image_data, "nvrtcGetCUBIN") &&
               compiler.Resolve(ptx_size, "nvrtcGetPTXSize") &&
               compiler.Resolve(ptx_data, "nvrtcGetPTX") &&
               driver.Resolve(init, "cuInit") && driver.Resolve(get_device, "cuDeviceGet") &&
               driver.Resolve(capability, "cuDeviceComputeCapability") &&
               driver.Resolve(retain, "cuDevicePrimaryCtxRetain") &&
               (driver.Resolve(release, "cuDevicePrimaryCtxRelease_v2") ||
                driver.Resolve(release, "cuDevicePrimaryCtxRelease")) &&
               driver.Resolve(push, "cuCtxPushCurrent_v2") && driver.Resolve(pop, "cuCtxPopCurrent_v2") &&
               driver.Resolve(load, "cuModuleLoadDataEx") && driver.Resolve(lookup, "cuModuleGetFunction") &&
               driver.Resolve(launch, "cuLaunchKernel") && driver.Resolve(unload, "cuModuleUnload");
    }
#else
    Library compiler{"libhiprtc.so.6", "libhiprtc.so.5", "libhiprtc.so"};
    Library driver{"libamdhip64.so.6", "libamdhip64.so.5", "libamdhip64.so"};
    int (*current)(int*) = nullptr;
    int (*set)(int) = nullptr;
    int (*load)(void**, const void*) = nullptr;

    bool Resolve() {
        return compiler.Resolve(create, "hiprtcCreateProgram") &&
               compiler.Resolve(destroy, "hiprtcDestroyProgram") &&
               compiler.Resolve(compile, "hiprtcCompileProgram") &&
               compiler.Resolve(image_size, "hiprtcGetCodeSize") &&
               compiler.Resolve(image_data, "hiprtcGetCode") &&
               driver.Resolve(current, "hipGetDevice") && driver.Resolve(set, "hipSetDevice") &&
               driver.Resolve(load, "hipModuleLoadData") && driver.Resolve(lookup, "hipModuleGetFunction") &&
               driver.Resolve(launch, "hipModuleLaunchKernel") && driver.Resolve(unload, "hipModuleUnload");
    }
#endif
};

const Rtc* Loader() {
    static const Rtc* const process_lifetime_api = [] {
        auto rtc = std::make_unique<Rtc>();
        return rtc->Resolve() ? rtc.release() : nullptr;
    }();
    return process_lifetime_api;
}

struct Program {
    const Rtc& api;
    void* handle = nullptr;
    ~Program() {
        if (handle) api.destroy(&handle);
    }
};

bool ReadImage(void* program, Rtc::Size size, Rtc::Read read, std::vector<char>& image) {
    std::size_t bytes = 0;
    if (size(program, &bytes) != 0 || !bytes) return false;
    image.resize(bytes);
    return read(program, image.data()) == 0;
}

#ifndef TENZZA_GPU_BACKEND_ROCM
bool CompileImage(const Rtc& api, int device, const std::string& source, std::vector<char>& image) {
    int major = 0, minor = 0;
    if (api.capability(&major, &minor, device) != 0) return false;
    const int cc = major * 10 + minor;
    struct Candidate {
        std::string flag;
        bool ptx;
    };
    std::vector<Candidate> candidates;
    candidates.push_back({"--gpu-architecture=sm_" + std::to_string(cc), false});
    candidates.push_back({"--gpu-architecture=compute_" + std::to_string(cc), true});
    for (int fallback_cc : {90, 80, 75}) {
        if (fallback_cc < cc) {
            candidates.push_back({"--gpu-architecture=compute_" + std::to_string(fallback_cc), true});
        }
    }
    constexpr int invalid_option = 5;
    for (const auto& cand : candidates) {
        Program program{api};
        if (api.create(&program.handle, source.c_str(), "stage.cu", 0, nullptr, nullptr) != 0)
            return false;
        const char* options[] = {cand.flag.c_str(), "-default-device", "--fmad=false", "--std=c++17",
                                 "--device-int128"};
        const int result = api.compile(program.handle, 5, options);
        if (result == invalid_option) continue;
        if (result != 0) return false;
        return cand.ptx ? ReadImage(program.handle, api.ptx_size, api.ptx_data, image)
                        : ReadImage(program.handle, api.image_size, api.image_data, image);
    }
    return false;
}
#else
bool CompileImage(const Rtc& api, const std::string& arch, const std::string& source,
                  std::vector<char>& image) {
    if (arch.empty() || arch.find('\0') != std::string::npos) return false;
    Program program{api};
    if (api.create(&program.handle, source.c_str(), "stage.hip", 0, nullptr, nullptr) != 0)
        return false;
    const std::string target = "--offload-arch=" + arch;
    const char* options[] = {target.c_str(), "-ffp-contract=off", "-std=c++17"};
    return api.compile(program.handle, 3, options) == 0 &&
           ReadImage(program.handle, api.image_size, api.image_data, image);
}
#endif

}

struct CompiledJitModule::State {
    const Rtc* api = Loader();
    void* module = nullptr;
    void* function = nullptr;
    int device = -1;
#ifndef TENZZA_GPU_BACKEND_ROCM
    void* context = nullptr;

    bool Load(const void* data, const char* entry) {
        if (api->retain(&context, device) != 0) return false;
        if (api->push(context) != 0) return false;
        const bool ready = api->load(&module, data, 0, nullptr, nullptr) == 0 &&
                           api->lookup(&function, module, entry) == 0;
        void* popped = nullptr;
        return api->pop(&popped) == 0 && ready;
    }

    ~State() {
        if (!context) return;
        if (module && api->push(context) == 0) {
            api->unload(module);
            void* popped = nullptr;
            api->pop(&popped);
        }
        api->release(device);
    }
#else
    bool Load(const void* data, const char* entry) {
        return api->load(&module, data) == 0 && api->lookup(&function, module, entry) == 0;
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

bool CompiledJitModule::Launch(unsigned grid, unsigned block, void* stream, void** args) const {
    return grid && block && args &&
           state_->api->launch(state_->function, grid, 1, 1, block, 1, 1, 0, stream, args, nullptr) == 0;
}

bool RtcAvailable() {
    return Loader() != nullptr;
}

std::shared_ptr<CompiledJitModule> CompileModule(int device, const std::string& arch,
                                                const std::string& source, const std::string& entry) {
    if (device < 0 || source.empty() || entry.empty() || source.find('\0') != std::string::npos ||
        entry.find('\0') != std::string::npos || !RtcAvailable() || !BindDevice(device)) return {};
    auto state = std::make_unique<CompiledJitModule::State>();
    std::vector<char> image;
#ifndef TENZZA_GPU_BACKEND_ROCM
    (void)arch;
    if (state->api->init(0) != 0 || state->api->get_device(&state->device, device) != 0 ||
        !CompileImage(*state->api, state->device, source, image)) return {};
#else
    state->device = device;
    if (!CompileImage(*state->api, arch, source, image)) return {};
#endif
    if (!state->Load(image.data(), entry.c_str())) return {};
    auto result = std::shared_ptr<CompiledJitModule>(new CompiledJitModule());
    result->state_ = std::move(state);
    return result;
}

}
