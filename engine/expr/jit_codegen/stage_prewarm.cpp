// SPDX-License-Identifier: Apache-2.0
// Standalone offline StageIR seed-cache prewarm CLI (tenzza_jit_prewarm).
// Links purely host C++20/23 StageIR emitter + dlopen-only rtc_loader (zero libnvrtc/libhiprtc
// DT_NEEDED) and atomically writes validated TZJC v1 .bin files to <out-dir>/<arch>/<abi>/.

#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/jit_disk_cache.hpp"
#include "expr/jit_codegen/rtc_loader.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"
#include "expr/jit_codegen/stage_prewarm_catalog.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace tenzza::jit {

// Pure-host offline stub required by rtc_loader.cpp; offline compilation uses device = -1.
bool BindDevice(int) {
    return false;
}

} // namespace tenzza::jit

namespace {

using SteadyClock = std::chrono::steady_clock;

struct PrewarmOptions {
    std::string arch = "auto";
    std::string out_dir = "share/tenzza/jit_seed";
    unsigned jobs = 0u;
    bool dry_run = false;
    bool verbose = false;
    bool show_help = false;
};

struct PrewarmWorkItem {
    tenzza::jit::StageCanonicalSkeleton skel;
    std::string source;
};

struct PrewarmItemResult {
    bool ok = false;
    std::size_t binary_bytes = 0u;
    uint64_t elapsed_ms = 0ULL;
    std::string error;
};

void PrintUsage(const char *prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --arch <sm_XX|compute_XX|gfxXXX|auto>  Target GPU architecture (default: auto)\n"
              << "  --out-dir <path>                       Seed output root (default: share/tenzza/jit_seed)\n"
              << "  --jobs <N>                             Parallel compile threads (default: min(4, hw))\n"
              << "  --dry-run                              Validate & emit all StageIR skeletons without compiling\n"
              << "  --verbose                              Print per-skeleton diagnostics\n"
              << "  -h, --help                             Show this help message\n";
}

bool IsValidArchToken(const std::string &arch) {
    if (arch.empty() || arch.size() > 64u) return false;
    for (char ch : arch) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (!std::isalnum(u) && ch != '_' && ch != '-') return false;
    }
    return true;
}

#ifndef TENZZA_GPU_BACKEND_ROCM
std::string NormalizeCudaArchFromEnv(const std::string &raw) {
    std::string token;
    for (char ch : raw) {
        if (ch == ';' || ch == ',' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            if (!token.empty()) break;
            continue;
        }
        token.push_back(ch);
    }
    if (token.empty()) return {};
    if (token.rfind("sm_", 0) == 0 || token.rfind("compute_", 0) == 0) {
        return IsValidArchToken(token) ? token : std::string{};
    }
    const std::size_t plus_pos = token.find('+');
    if (plus_pos != std::string::npos) token.resize(plus_pos);
    const std::size_t dash_pos = token.find('-');
    if (dash_pos != std::string::npos) token.resize(dash_pos);
    std::string digits;
    for (char ch : token) {
        if (ch == '.') continue;
        if (!std::isdigit(static_cast<unsigned char>(ch))) return {};
        digits.push_back(ch);
    }
    if (digits.size() < 2u || digits.size() > 3u) return {};
    return "sm_" + digits;
}

#else
std::string FirstArchToken(const char *env_val) {
    if (!env_val || !*env_val) return {};
    std::string token;
    for (const char *p = env_val; *p; ++p) {
        const char ch = *p;
        if (ch == ';' || ch == ',' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            if (!token.empty()) break;
            continue;
        }
        token.push_back(ch);
    }
    return IsValidArchToken(token) ? token : std::string{};
}

#endif

std::string ResolveTargetArch(const std::string &requested) {
    if (!requested.empty() && requested != "auto") {
        return requested;
    }
#ifndef TENZZA_GPU_BACKEND_ROCM
    const std::string probed = tenzza::jit::RtcTargetArchTag(/*device=*/0, "");
    if (!probed.empty() && IsValidArchToken(probed)) {
        return probed;
    }
    if (const char *env_arch = std::getenv("CUDA_ARCH_LIST")) {
        const std::string norm = NormalizeCudaArchFromEnv(env_arch);
        if (!norm.empty()) return norm;
    }
    return "sm_89";
#else
    const std::string env_gfx = FirstArchToken(std::getenv("AMDGPU_TARGETS"));
    if (!env_gfx.empty()) return env_gfx;
    return "gfx90a";
#endif
}

bool ParseArgs(int argc, char **argv, PrewarmOptions &opts, std::string &err) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return true;
        }
        if (arg == "--dry-run") {
            opts.dry_run = true;
        } else if (arg == "-v" || arg == "--verbose") {
            opts.verbose = true;
        } else if (arg == "--arch") {
            if (i + 1 >= argc) {
                err = "--arch requires a value";
                return false;
            }
            opts.arch = argv[++i];
        } else if (arg == "--out-dir") {
            if (i + 1 >= argc) {
                err = "--out-dir requires a value";
                return false;
            }
            opts.out_dir = argv[++i];
        } else if (arg == "--jobs") {
            if (i + 1 >= argc) {
                err = "--jobs requires a positive integer";
                return false;
            }
            char *end = nullptr;
            const unsigned long parsed = std::strtoul(argv[++i], &end, 10);
            if (!end || *end != '\0' || parsed == 0UL) {
                err = "--jobs must be a positive integer";
                return false;
            }
            opts.jobs = static_cast<unsigned>(std::min<unsigned long>(parsed, 64UL));
        } else {
            err = "unknown option: " + arg;
            return false;
        }
    }
    if (opts.out_dir.empty()) {
        err = "--out-dir must not be empty";
        return false;
    }
    if (opts.jobs == 0u) {
        const unsigned hw = std::max<unsigned>(1u, std::thread::hardware_concurrency());
        opts.jobs = std::min<unsigned>(4u, hw);
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    PrewarmOptions opts{};
    std::string parse_err;
    if (!ParseArgs(argc, argv, opts, parse_err)) {
        std::cerr << "[tenzza_jit_prewarm] error: " << parse_err << "\n";
        PrintUsage(argv[0]);
        return 2;
    }
    if (opts.show_help) {
        PrintUsage(argv[0]);
        return 0;
    }

    const std::string arch = ResolveTargetArch(opts.arch);
    if (!IsValidArchToken(arch)) {
        std::cerr << "[tenzza_jit_prewarm] error: invalid target arch '" << arch << "'\n";
        return 2;
    }
    const std::string abi_ver = tenzza::jit::kStageJitDiskCacheAbiVer;

    std::vector<tenzza::jit::StageCanonicalSkeleton> catalog;
    std::string cat_err;
    if (!tenzza::jit::BuildCanonicalStagePrewarmCatalog(catalog, cat_err)) {
        std::cerr << "[tenzza_jit_prewarm] error: " << cat_err << "\n";
        return 1;
    }

    // Emit and validate CUDA/HIP kernel source for every catalog skeleton on host.
    tenzza::jit::CudaHipDialect dialect;
    tenzza::jit::StageEmitter emitter(dialect);

    std::vector<PrewarmWorkItem> items;
    items.reserve(catalog.size());
    for (auto &skel : catalog) {
        const tenzza::jit::StageEmitResult emitted = emitter.Emit(skel.canonical_ir, skel.signature);
        if (!emitted.ok || emitted.source.empty() || emitted.entry_name != skel.kernel_name) {
            std::cerr << "[tenzza_jit_prewarm] emit error for '" << skel.name
                      << "': " << emitted.error << "\n";
            return 1;
        }
        if (opts.verbose && opts.dry_run) {
            std::cout << "  [dry-run] " << skel.name << " ir_hash=" << skel.ir_hash
                      << " entry=" << skel.kernel_name
                      << " src_bytes=" << emitted.source.size() << "\n";
        }
        items.push_back(PrewarmWorkItem{std::move(skel), emitted.source});
    }

    if (opts.dry_run) {
        std::cout << "[tenzza_jit_prewarm] dry-run ok: " << items.size()
                  << " skeletons validated & emitted (arch=" << arch << ", abi=" << abi_ver
                  << ")\n";
        return 0;
    }

    const auto t_start = SteadyClock::now();
    std::vector<PrewarmItemResult> results(items.size());
    std::atomic<std::size_t> next_idx{0u};

    const unsigned worker_count =
        std::max<unsigned>(1u, std::min<unsigned>(opts.jobs, static_cast<unsigned>(items.size())));

    auto worker_fn = [&]() {
        for (;;) {
            const std::size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= items.size()) break;

            const auto &item = items[idx];
            auto &res = results[idx];
            const auto t0 = SteadyClock::now();

            std::vector<uint8_t> binary;
            std::string compile_log;
            const bool compiled = tenzza::jit::CompileToBinaryBytes(
                /*device=*/-1, arch, item.source, binary, &compile_log);
            const auto t1 = SteadyClock::now();
            res.elapsed_ms = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

            if (!compiled || binary.empty()) {
                res.ok = false;
                res.error = compile_log.empty() ? "RTC offline compile failed" : compile_log;
                continue;
            }
            if (!tenzza::jit::StoreJitBinaryToDir(opts.out_dir, arch, abi_ver, item.skel.ir_hash,
                                                  item.skel.kernel_name, binary)) {
                res.ok = false;
                res.error = "StoreJitBinaryToDir failed for " + item.skel.ir_hash;
                continue;
            }
            res.ok = true;
            res.binary_bytes = binary.size();
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(worker_count > 1u ? worker_count - 1u : 0u);
    for (unsigned w = 1u; w < worker_count; ++w) {
        workers.emplace_back(worker_fn);
    }
    worker_fn();
    for (auto &t : workers) {
        if (t.joinable()) t.join();
    }

    const auto t_end = SteadyClock::now();
    const uint64_t total_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count());

    std::size_t ok_count = 0u;
    std::size_t fail_count = 0u;
    std::size_t total_bytes = 0u;
    for (std::size_t i = 0u; i < items.size(); ++i) {
        const auto &item = items[i];
        const auto &res = results[i];
        if (res.ok) {
            ++ok_count;
            total_bytes += res.binary_bytes;
            if (opts.verbose) {
                std::cout << "  [ok] " << item.skel.name << " ir_hash=" << item.skel.ir_hash
                          << " bytes=" << res.binary_bytes << " ms=" << res.elapsed_ms << "\n";
            }
        } else {
            ++fail_count;
            std::cerr << "[tenzza_jit_prewarm] FAIL '" << item.skel.name
                      << "' (" << item.skel.ir_hash << "): " << res.error << "\n";
        }
    }

    std::cout << "[tenzza_jit_prewarm] arch=" << arch << " abi=" << abi_ver
              << " out=" << opts.out_dir << " compiled=" << ok_count << "/" << items.size()
              << " failed=" << fail_count << " total_bytes=" << total_bytes
              << " jobs=" << worker_count << " elapsed_ms=" << total_ms << "\n";

    return (fail_count == 0u && ok_count == items.size()) ? 0 : 1;
}
