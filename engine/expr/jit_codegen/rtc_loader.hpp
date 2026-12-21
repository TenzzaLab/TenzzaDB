#pragma once

#include <memory>
#include <string>

namespace tenzza::jit {

bool BindDevice(int device);
bool RtcAvailable();

class CompiledJitModule;
std::shared_ptr<CompiledJitModule> CompileModule(int device, const std::string& arch,
                                                const std::string& source, const std::string& entry);

class CompiledJitModule final {
public:
    ~CompiledJitModule();
    CompiledJitModule(const CompiledJitModule&) = delete;
    CompiledJitModule& operator=(const CompiledJitModule&) = delete;
    bool Launch(unsigned grid, unsigned block, void* stream, void** args) const;

private:
    friend std::shared_ptr<CompiledJitModule> CompileModule(int, const std::string&,
                                                           const std::string&, const std::string&);
    CompiledJitModule() = default;
    struct State;
    std::unique_ptr<State> state_;
};

}
