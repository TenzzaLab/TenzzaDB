#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tenzza::jit {

bool BindDevice(int device);
bool RtcAvailable();

// Returns canonical GPU architecture tag for disk-cache bucketing (e.g. "sm_89", "gfx90a").
std::string RtcTargetArchTag(int device, const std::string &arch_hint = {});

// Compiles CUDA/HIP source via libnvrtc/libhiprtc to raw cubin/ptx/hsaco bytes without loading.
// When device < 0 on CUDA and arch is explicit (e.g. "sm_89"), compiles offline via libnvrtc only.
bool CompileToBinaryBytes(int device, const std::string &arch, const std::string &source,
                          std::vector<uint8_t> &bytes_out, std::string *log_out = nullptr);

class CompiledJitModule;

// Loads a compiled cubin/ptx/hsaco byte buffer onto `device` and resolves `kernel_name`.
std::shared_ptr<CompiledJitModule> LoadFromBinaryBytes(const std::vector<uint8_t> &bytes,
                                                       const std::string &kernel_name,
                                                       int device);

std::shared_ptr<CompiledJitModule> CompileModule(int device, const std::string &arch,
                                                 const std::string &source,
                                                 const std::string &entry);

class CompiledJitModule final {
public:
    ~CompiledJitModule();
    CompiledJitModule(const CompiledJitModule &) = delete;
    CompiledJitModule &operator=(const CompiledJitModule &) = delete;
    bool Launch(unsigned grid, unsigned block, void *stream, void **args,
                unsigned shared_mem_bytes = 0u) const;
    uint32_t MaxDynamicSharedMemoryBytes() const noexcept;
    bool SetMaxDynamicSharedMemoryBytes(uint32_t bytes) const;

private:
    friend std::shared_ptr<CompiledJitModule> LoadFromBinaryBytes(const std::vector<uint8_t> &,
                                                                  const std::string &, int);
    friend std::shared_ptr<CompiledJitModule> CompileModule(int, const std::string &,
                                                            const std::string &,
                                                            const std::string &);
    CompiledJitModule() = default;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace tenzza::jit
