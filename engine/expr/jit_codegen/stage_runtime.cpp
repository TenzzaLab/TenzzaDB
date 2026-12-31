// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 unified StageIR JIT runtime, canonical builders, IN-list/AND filter
// extraction, emit-eligibility validator, and process-lifetime StageModuleCache singleton.

#include "expr/jit_codegen/stage_runtime.hpp"

#include "expr/expr_cast_spec.hpp"
#include "expr/jit_codegen/cuda_hip_dialect.hpp"
#include "expr/jit_codegen/jit_disk_cache.hpp"
#include "expr/jit_codegen/rtc_loader.hpp"
#include "expr/jit_codegen/stage_bricks_topk_scatter_sink.hpp"
#include "expr/jit_codegen/stage_emitter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace tenzza::jit {
namespace {

using std::string;

constexpr bool IsSignedInt(int32_t dt) noexcept {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I64;
}

constexpr bool IsUnsignedInt(int32_t dt) noexcept {
    return dt >= TENZZA_DTYPE_U8 && dt <= TENZZA_DTYPE_U64;
}

constexpr bool IsFloat(int32_t dt) noexcept {
    return dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64;
}

constexpr bool IsScalarDType(int32_t dt) noexcept {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL) || dt == TENZZA_DTYPE_I128;
}

constexpr bool IsNumeric64(int32_t dt) noexcept {
    return IsSignedInt(dt) || IsUnsignedInt(dt) || IsFloat(dt);
}

string LowerTrimEnv(const char *raw) {
    if (!raw) return {};
    string out;
    for (const char *p = raw; *p && out.size() < 64u; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        if (!std::isspace(ch)) out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

bool IsTruthyEnv(const char *name) {
    const string low = LowerTrimEnv(std::getenv(name));
    return low == "1" || low == "true" || low == "yes" || low == "on";
}

uint32_t ParseBoundedComplexityEnv(const char *name,
                                   uint32_t default_val,
                                   uint32_t hard_cap) noexcept {
    const char *raw = std::getenv(name);
    if (!raw || !*raw) return default_val;
    while (*raw && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (!*raw || *raw == '-' || *raw == '+') return default_val;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(raw, &end, 10);
    if (end == raw) return default_val;
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0') return default_val;
    return (parsed > static_cast<unsigned long long>(hard_cap))
               ? hard_cap
               : static_cast<uint32_t>(parsed);
}

uint32_t EffectiveStageMaxActiveCols() noexcept {
    return ParseBoundedComplexityEnv("TENZZA_JIT_MAX_ACTIVE_COLS", kStageMaxActiveCols,
                                     kStageMaxActiveCols);
}

uint32_t EffectiveStageMaxInstrs() noexcept {
    return ParseBoundedComplexityEnv("TENZZA_JIT_MAX_INSTRS", kStageMaxInstrs, kStageMaxInstrs);
}

std::size_t ActiveStageColumnCount(const StageIR &ir) noexcept {
    return !ir.col_loads.entries.empty() ? ir.col_loads.entries.size() : ir.columns.size();
}

bool ExceedsStageComplexityCaps(const StageIR &ir, string *reason_out = nullptr) {
    const uint32_t max_cols = EffectiveStageMaxActiveCols();
    const uint32_t max_instrs = EffectiveStageMaxInstrs();
    if (ActiveStageColumnCount(ir) > static_cast<std::size_t>(max_cols)) {
        if (reason_out) *reason_out = "StageIR active column circuit breaker exceeded (cap <= 24)";
        return true;
    }
    if (ir.instrs.size() > static_cast<std::size_t>(max_instrs)) {
        if (reason_out) *reason_out = "StageIR instruction circuit breaker exceeded (cap <= 128)";
        return true;
    }
    if (ir.filters.size() > kStageMaxFilters) {
        if (reason_out) *reason_out = "StageIR filter clause budget exceeded";
        return true;
    }
    if (ir.probes.size() > kStageMaxProbes) {
        if (reason_out) *reason_out = "StageIR probe budget exceeded";
        return true;
    }
    return false;
}

struct StageCompilePayload {
    StageIR canonical_ir;
    StageSignature signature;
};

// Tracks explicit tenzza_expr_jit_clear_cache() invocations even before first compile
// so post-Clear() async lookups honor B5 cold-miss semantics (MISS_ENQUEUED) deterministically.
std::atomic<bool> g_clear_bypass_disk{false};
std::atomic<bool> g_stage_runtime_exiting{false};
std::atomic<StageModuleCache *> g_stage_cache_ptr{nullptr};
std::atomic<uint32_t> g_atexit_rearm_count{0u};
std::atomic<uint64_t> g_atexit_hint_calls{0u};
constexpr uint32_t kMaxAtExitRearms = 256u;
constexpr std::chrono::milliseconds kProcessExitWorkerJoinTimeout{15000};

void StopStageCacheWorkerAtExit() {
    if (g_stage_runtime_exiting.exchange(true, std::memory_order_acq_rel)) return;
    if (auto *inst = g_stage_cache_ptr.load(std::memory_order_acquire))
        inst->StopWorkerForExit(/*bounded_for_process_exit=*/true, kProcessExitWorkerJoinTimeout);
}

// Re-registers the idempotent exit handler on top of glibc's LIFO atexit stack so
// StopStageCacheWorkerAtExit() precedes lazy libnvrtc/libhiprtc/libcuda __cxa_atexit destructors.
void EnsureStopStageCacheAtExitOnTop(bool force = false) noexcept {
    if (g_stage_runtime_exiting.load(std::memory_order_acquire)) return;
    if (!force) {
        const uint64_t n = g_atexit_hint_calls.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (n > 8u && (n & (n - 1u)) != 0u) return;
    }
    if (g_atexit_rearm_count.fetch_add(1u, std::memory_order_relaxed) < kMaxAtExitRearms)
        (void)std::atexit(&StopStageCacheWorkerAtExit);
}

void WarmRtcOnceAndArmAtExit(int device_id, const std::string &gpu_arch) noexcept {
    try {
        static std::once_flag g_rtc_warm_once;
        std::call_once(g_rtc_warm_once, [&] {
            if (g_stage_runtime_exiting.load(std::memory_order_acquire)) return;
            // Per-process nonce ensures a guaranteed backend (ptxas/LLVM) compile miss in
            // ~/.nv/ComputeCache so ALL lazy libnvrtc/libhiprtc & cuModuleLoadDataEx __cxa_atexit
            // destructors register strictly before StopStageCacheWorkerAtExit on every run.
            const uint64_t nonce =
                (static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                 (reinterpret_cast<std::uintptr_t>(&g_rtc_warm_once) * 0x9E3779B97F4A7C15ULL)) | 1ULL;
            const std::string warm_src =
                "extern \"C\" __global__ void __tenzza_rtc_warm(unsigned long long *p, unsigned long long x) {"
                " if (p) p[0] = (x ^ " + std::to_string(nonce) + "ULL) / 3ULL; }\n";
            std::vector<uint8_t> wb;
            if (CompileToBinaryBytes(device_id, gpu_arch, warm_src, wb) &&
                !wb.empty() && device_id >= 0 && !g_stage_runtime_exiting.load(std::memory_order_acquire)) {
                auto warm_mod = LoadFromBinaryBytes(wb, "__tenzza_rtc_warm", device_id);
                if (warm_mod && g_stage_runtime_exiting.load(std::memory_order_acquire)) {
                    (void)new std::shared_ptr<CompiledJitModule>(std::move(warm_mod));
                } else {
                    warm_mod.reset();
                }
            }
            EnsureStopStageCacheAtExitOnTop(/*force=*/true);
        });
    } catch (...) {
        return;
    }
}

StageModuleCache &GlobalStageCache(int init_device_id = 0) {
    static StageModuleCache *const inst = [init_device_id] {
        // Initialize GPU runtime primary context and dlopen libnvrtc/libcuda strictly BEFORE
        // registering our LIFO std::atexit handler.
        if (init_device_id >= 0) (void)BindDevice(init_device_id);
        (void)RtcAvailable();
        StageCompileCallbacks cbs{};
        PopulateDefaultDiskCallbacks(cbs);

        // Wrap disk/seed load callback to respect B5 explicit Clear() cold-miss contract.
        auto base_load = std::move(cbs.load_disk_or_seed);
        cbs.load_disk_or_seed = [base_load = std::move(base_load)](
                                    const StageCacheKey &key, bool allow_seed,
                                    std::vector<uint8_t> &bytes_out, bool &from_seed_out) -> bool {
            from_seed_out = false;
            if (g_stage_runtime_exiting.load(std::memory_order_acquire) ||
                g_clear_bypass_disk.load(std::memory_order_acquire)) return false;
            if (auto *cache = g_stage_cache_ptr.load(std::memory_order_acquire);
                cache && cache->IsSeedBypassed()) return false;
            return base_load ? base_load(key, allow_seed, bytes_out, from_seed_out) : false;
        };

        cbs.compile_to_binary = [](const StageCompileRequest &req, std::vector<uint8_t> &bytes_out,
                                   const std::atomic<bool> &stopping) -> bool {
            auto is_stopping = [&] {
                return stopping.load(std::memory_order_acquire) ||
                       g_stage_runtime_exiting.load(std::memory_order_acquire);
            };
            bytes_out.clear();
            if (is_stopping()) return false;
            string source = req.source_code;
            if (source.empty()) {
                const auto *payload = static_cast<const StageCompilePayload *>(req.payload.get());
                if (!payload) return false;
                CudaHipDialect dialect;
                StageEmitter emitter(dialect);
                const StageEmitResult emitted = emitter.Emit(payload->canonical_ir, payload->signature);
                if (!emitted.ok || emitted.entry_name != req.key.kernel_name) return false;
                source = emitted.source;
            }
            if (is_stopping()) return false;
            WarmRtcOnceAndArmAtExit(req.key.device_id, req.key.gpu_arch);
            if (is_stopping()) return false;
            const bool compiled = CompileToBinaryBytes(req.key.device_id, req.key.gpu_arch, source, bytes_out);
            if (!stopping.load(std::memory_order_acquire)) {
                static std::atomic<bool> g_first_compile_armed{false};
                EnsureStopStageCacheAtExitOnTop(!g_first_compile_armed.exchange(true, std::memory_order_relaxed));
            }
            return compiled;
        };

        cbs.load_binary = [](const StageCacheKey &key, const std::vector<uint8_t> &bytes,
                             const std::atomic<bool> &stopping) -> StageModuleHandle {
            if (stopping.load(std::memory_order_acquire) ||
                g_stage_runtime_exiting.load(std::memory_order_acquire) || bytes.empty()) return {};
            auto mod = LoadFromBinaryBytes(bytes, key.kernel_name, key.device_id);
            if (!stopping.load(std::memory_order_acquire)) {
                static std::atomic<bool> g_first_load_armed{false};
                EnsureStopStageCacheAtExitOnTop(!g_first_load_armed.exchange(true, std::memory_order_relaxed));
            }
            return std::static_pointer_cast<void>(std::move(mod));
        };

        auto *cache = new StageModuleCache(/*capacity=*/1024u, /*max_pending=*/64u, std::move(cbs));
        if (g_clear_bypass_disk.load(std::memory_order_seq_cst)) {
            cache->Clear(/*clear_disk=*/false);
        }
        g_stage_cache_ptr.store(cache, std::memory_order_seq_cst);
        if (g_clear_bypass_disk.load(std::memory_order_seq_cst) && !cache->IsSeedBypassed()) {
            cache->Clear(/*clear_disk=*/false);
        }
        (void)std::atexit(&StopStageCacheWorkerAtExit);
        return cache;
    }();
    return *inst;
}

bool FailBuild(string &err, const string &msg) { err = msg; return false; }

// Appends a bytecode TenzzaExprProgramDesc into raw_ir.instrs in pure SSA form.
bool AppendBytecodeProgramToSSA(const TenzzaExprProgramDesc &prog, const std::vector<StageResolvedInput> &resolved_cols,
                                const std::vector<uint32_t> &col_map, bool allow_string_preds, StageIR &raw_ir,
                                uint8_t &next_ssa_reg, uint8_t &out_ssa_reg, int32_t &out_dtype, string &error_out,
                                const std::vector<uint8_t> *mark_reg_by_ridx = nullptr,
                                const std::vector<uint8_t> *is_mark_ridx = nullptr) {
    out_ssa_reg = kStageNoReg; out_dtype = -1;
    if (prog.collation_is_non_binary != 0u) return FailBuild(error_out, "non-binary collation unsupported in StageIR");
    if (prog.num_instructions == 0u || prog.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) return FailBuild(error_out, "program num_instructions out of range");
    if (prog.output_reg >= 64u || prog.max_live_regs > 64u) return FailBuild(error_out, "program register bounds exceed 64");
    if (!IsScalarDType(static_cast<int32_t>(prog.output_dtype)) || (prog.flags & 2u) != 0u) return FailBuild(error_out, "program output_dtype unsupported in StageIR");

    std::array<uint8_t, 64u> vreg_to_ssa{}; vreg_to_ssa.fill(kStageNoReg);
    std::array<int32_t, 64u> vreg_dtype{}; vreg_dtype.fill(-1);
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        const auto &op = prog.instructions[pc];
        if (op.dst_reg >= 64u || op.opcode == 0u || op.opcode > TENZZA_EOP_DECIMAL128_DIV ||
            op.opcode == TENZZA_EOP_STRING_SLICE_LIT || op.opcode == TENZZA_EOP_STRING_SUBSTR) return FailBuild(error_out, "unsupported bytecode opcode for StageIR");
        if (op.opcode == TENZZA_EOP_STRING_PRED_REF && !allow_string_preds) return FailBuild(error_out, "STRING_PRED_REF unsupported in this StageKind");
        if ((op.opcode == TENZZA_EOP_ADD || op.opcode == TENZZA_EOP_SUBTRACT) && op.aux_u8 != 0u) return FailBuild(error_out, "temporal aux_u8 ADD/SUBTRACT unsupported in StageIR");
        if (op.opcode == TENZZA_EOP_DECIMAL128_DIV && op.result_type == TENZZA_DTYPE_F64) return FailBuild(error_out, "DECIMAL128_DIV F64 mode unsupported in StageIR");
        if (op.opcode == TENZZA_EOP_TRY_CAST && op.aux_u8 != 0u) return FailBuild(error_out, "temporal TRY_CAST unsupported in StageIR");
        if (!IsScalarDType(static_cast<int32_t>(op.result_type))) return FailBuild(error_out, "non-scalar instruction result_dtype unsupported");

        StageExprInstr ins{};
        ins.opcode = op.opcode; ins.result_dtype = op.result_type; ins.flags = op.flags; ins.aux_u8 = op.aux_u8;
        ins.imm_i64 = op.imm_i64; ins.imm_u64 = op.imm_u64;
        if (op.opcode == TENZZA_EOP_COLUMN) {
            if (op.src0_reg >= col_map.size()) return FailBuild(error_out, "COLUMN input index out of range");
            const uint32_t ridx = col_map[op.src0_reg];
            if (ridx >= resolved_cols.size()) return FailBuild(error_out, "COLUMN resolved index out of range");
            if (is_mark_ridx && ridx < is_mark_ridx->size() && (*is_mark_ridx)[ridx] != 0u) {
                if (!mark_reg_by_ridx || ridx >= mark_reg_by_ridx->size() || (*mark_reg_by_ridx)[ridx] == kStageNoReg)
                    return FailBuild(error_out, "MARK column referenced before owning probe");
                if (op.result_type != TENZZA_DTYPE_BOOL) return FailBuild(error_out, "MARK column requires BOOL dtype");
                ins.opcode = TENZZA_EOP_REFERENCE; ins.src0_reg = (*mark_reg_by_ridx)[ridx];
            } else {
                const auto &col = resolved_cols[ridx].col;
                const StageSourceKind eff_kind = (col.source_kind == StageSourceKind::INDEXED_GATHER) ? static_cast<StageSourceKind>(col.gather_target_kind) : col.source_kind;
                const bool dict_as_u32 = (eff_kind == StageSourceKind::VARCHAR_DICT_REF || eff_kind == StageSourceKind::VARCHAR_DICT_TRANSIENT) && op.result_type == TENZZA_DTYPE_U32;
                if (col.dtype != static_cast<int32_t>(op.result_type) && !dict_as_u32) return FailBuild(error_out, "COLUMN dtype mismatch");
                ins.load_id = static_cast<uint16_t>(ridx);
            }
        } else if (op.opcode == TENZZA_EOP_STRING_PRED_REF) {
            if (op.src0_reg >= 255u) return FailBuild(error_out, "STRING_PRED_REF index out of range");
            ins.src0_reg = op.src0_reg;
            if (static_cast<unsigned>(op.src0_reg) + 1u > raw_ir.num_string_preds) raw_ir.num_string_preds = static_cast<uint8_t>(op.src0_reg + 1u);
        } else {
            const uint8_t mask = StageInstrRegOperandMask(op.opcode, op.src1_reg, op.aux_u8);
            if ((mask & 1u) != 0u) { if (op.src0_reg >= 64u || vreg_to_ssa[op.src0_reg] == kStageNoReg) return FailBuild(error_out, "bytecode src0_reg undefined"); ins.src0_reg = vreg_to_ssa[op.src0_reg]; }
            if ((mask & 2u) != 0u) { if (op.src1_reg >= 64u || vreg_to_ssa[op.src1_reg] == kStageNoReg) return FailBuild(error_out, "bytecode src1_reg undefined"); ins.src1_reg = vreg_to_ssa[op.src1_reg]; }
            if ((mask & 4u) != 0u) { if (op.src2_reg >= 64u || vreg_to_ssa[op.src2_reg] == kStageNoReg) return FailBuild(error_out, "bytecode src2_reg undefined"); ins.src2_reg = vreg_to_ssa[op.src2_reg]; }
        }
        if (next_ssa_reg >= kStageMaxRegs || raw_ir.instrs.size() >= kStageMaxRegs) return FailBuild(error_out, "StageIR SSA register or instruction budget exceeded");
        ins.dst_reg = next_ssa_reg++; vreg_to_ssa[op.dst_reg] = ins.dst_reg; vreg_dtype[op.dst_reg] = static_cast<int32_t>(op.result_type);
        raw_ir.instrs.push_back(ins);
    }
    if (vreg_to_ssa[prog.output_reg] == kStageNoReg || vreg_dtype[prog.output_reg] != static_cast<int32_t>(prog.output_dtype))
        return FailBuild(error_out, "program output_reg undefined or dtype mismatch");
    out_ssa_reg = vreg_to_ssa[prog.output_reg]; out_dtype = vreg_dtype[prog.output_reg];
    return true;
}

struct SsaDefLookup {
    std::array<int32_t, kStageMaxRegs> pc_by_reg{};
    explicit SsaDefLookup(const std::vector<StageExprInstr> &instrs) {
        pc_by_reg.fill(-1);
        for (std::size_t pc = 0u; pc < instrs.size(); ++pc) if (instrs[pc].dst_reg < kStageMaxRegs) pc_by_reg[instrs[pc].dst_reg] = static_cast<int32_t>(pc);
    }
    const StageExprInstr *Get(const std::vector<StageExprInstr> &instrs, uint8_t reg) const noexcept {
        if (reg >= kStageMaxRegs) return nullptr;
        const int32_t pc = pc_by_reg[reg]; return (pc >= 0) ? &instrs[static_cast<std::size_t>(pc)] : nullptr;
    }
};

uint8_t UnwrapRefReg(const std::vector<StageExprInstr> &instrs, const SsaDefLookup &lut, uint8_t reg) noexcept {
    for (int hops = 0; hops < 16; ++hops) {
        const StageExprInstr *ins = lut.Get(instrs, reg);
        if (!ins || ins->opcode != TENZZA_EOP_REFERENCE) break;
        reg = ins->src0_reg;
    }
    return reg;
}

// Matches `col == const` or `const == col` (or `!=` when want_op == TENZZA_EOP_NOT_EQUAL).
bool MatchColCmpConst(const std::vector<StageExprInstr> &instrs,
                      const SsaDefLookup &lut,
                      uint8_t reg,
                      uint8_t want_op,
                      uint16_t &load_id_out,
                      int32_t &dtype_out,
                      uint64_t &val_out,
                      bool &is_null_const_out) noexcept {
    reg = UnwrapRefReg(instrs, lut, reg);
    const StageExprInstr *ins = lut.Get(instrs, reg);
    if (!ins || ins->opcode != want_op) return false;

    const uint8_t r0 = UnwrapRefReg(instrs, lut, ins->src0_reg);
    const uint8_t r1 = UnwrapRefReg(instrs, lut, ins->src1_reg);
    const StageExprInstr *i0 = lut.Get(instrs, r0);
    const StageExprInstr *i1 = lut.Get(instrs, r1);
    if (!i0 || !i1) return false;

    const StageExprInstr *col_i = nullptr;
    const StageExprInstr *cst_i = nullptr;
    if (i0->opcode == TENZZA_EOP_COLUMN && i1->opcode == TENZZA_EOP_CONSTANT) {
        col_i = i0;
        cst_i = i1;
    } else if (i1->opcode == TENZZA_EOP_COLUMN && i0->opcode == TENZZA_EOP_CONSTANT) {
        col_i = i1;
        cst_i = i0;
    } else {
        return false;
    }

    if (col_i->result_dtype != cst_i->result_dtype) return false;
    const int32_t dt = static_cast<int32_t>(col_i->result_dtype);
    if (dt == TENZZA_DTYPE_I128 || !IsScalarDType(dt)) return false;

    load_id_out = col_i->load_id;
    dtype_out = dt;
    is_null_const_out = ((cst_i->flags & kStageInstrFlagConstNull) != 0u);
    val_out = static_cast<uint64_t>(cst_i->imm_i64);
    return true;
}

// Recursively collects an OR-tree of `col == const` leaves sharing the exact same load_id.
bool CollectOrEqualChain(const std::vector<StageExprInstr> &instrs,
                         const SsaDefLookup &lut,
                         uint8_t reg,
                         uint16_t &expected_load_id,
                         int32_t &expected_dtype,
                         std::vector<uint64_t> &vals_out,
                         bool &has_null_out) {
    reg = UnwrapRefReg(instrs, lut, reg);
    const StageExprInstr *ins = lut.Get(instrs, reg);
    if (!ins) return false;
    if (ins->opcode == TENZZA_EOP_OR) {
        return CollectOrEqualChain(instrs, lut, ins->src0_reg, expected_load_id, expected_dtype,
                                   vals_out, has_null_out) &&
               CollectOrEqualChain(instrs, lut, ins->src1_reg, expected_load_id, expected_dtype,
                                   vals_out, has_null_out);
    }
    uint16_t lid = kStageInvalidLoadId;
    int32_t dt = -1;
    uint64_t val = 0ULL;
    bool is_null = false;
    if (!MatchColCmpConst(instrs, lut, reg, TENZZA_EOP_EQUAL, lid, dt, val, is_null)) {
        return false;
    }
    if (expected_load_id == kStageInvalidLoadId) {
        expected_load_id = lid;
        expected_dtype = dt;
    } else if (lid != expected_load_id || dt != expected_dtype) {
        return false;
    }
    if (is_null) {
        has_null_out = true;
    } else {
        if (vals_out.size() >= kStageMaxInListValues) return false;
        vals_out.push_back(val);
    }
    return true;
}

// Splits a top-level AND tree into ALL left-to-right ordered conjunct SSA registers.
// Returns false if a shared-DAG AND tree exceeds kStageMaxInstrs (caller falls back safely to root).
bool SplitTopLevelAnd(const std::vector<StageExprInstr> &instrs,
                      const SsaDefLookup &lut,
                      uint8_t reg,
                      std::vector<uint8_t> &out) {
    if (out.size() >= kStageMaxInstrs) return false;
    const uint8_t u = UnwrapRefReg(instrs, lut, reg);
    const StageExprInstr *ins = lut.Get(instrs, u);
    if (ins && ins->opcode == TENZZA_EOP_AND) {
        return SplitTopLevelAnd(instrs, lut, ins->src0_reg, out) &&
               SplitTopLevelAnd(instrs, lut, ins->src1_reg, out);
    }
    out.push_back(u);
    return true;
}

bool TryEmitInListFromConjunct(const std::vector<StageExprInstr> &instrs,
                               const SsaDefLookup &lut,
                               uint8_t conj_reg,
                               StageIR &raw_ir) {
    if (raw_ir.in_lists.size() >= kStageMaxFilters) return false;

    uint8_t target = UnwrapRefReg(instrs, lut, conj_reg);
    bool negated = false;
    const StageExprInstr *top = lut.Get(instrs, target);
    if (top && top->opcode == TENZZA_EOP_NOT) {
        negated = true;
        target = UnwrapRefReg(instrs, lut, top->src0_reg);
        top = lut.Get(instrs, target);
    }
    if (!top || top->opcode != TENZZA_EOP_OR) return false;

    uint16_t lid = kStageInvalidLoadId;
    int32_t dt = -1;
    std::vector<uint64_t> vals;
    bool has_null = false;
    if (!CollectOrEqualChain(instrs, lut, target, lid, dt, vals, has_null)) return false;
    if (vals.size() < 2u || vals.size() > kStageMaxInListValues) return false;

    StageInListSpec spec{};
    spec.load_id = lid;
    spec.dtype = dt;
    spec.negated = negated ? 1u : 0u;
    spec.has_null_entry = has_null ? 1u : 0u;
    spec.use_bitset = (!negated || !has_null) && CanUseInListBitset(dt, vals) ? 1u : 0u;
    spec.num_values = static_cast<uint16_t>(vals.size());
    spec.raw_values = std::move(vals);

    const uint16_t il_idx = static_cast<uint16_t>(raw_ir.in_lists.size());
    raw_ir.in_lists.push_back(std::move(spec));

    StageFilterClause clause{};
    clause.kind = static_cast<uint8_t>(StageFilterKind::IN_LIST);
    clause.may_throw = 0u;
    clause.pred_reg = kStageNoReg;
    clause.in_list_idx = il_idx;
    raw_ir.filters.push_back(clause);
    return true;
}

bool SsaConeMayThrow(const StageIR &raw_ir, const SsaDefLookup &lut, uint8_t root_reg) noexcept {
    std::array<bool, kStageMaxRegs> seen{};
    std::vector<uint8_t> wl;
    auto push = [&](uint8_t r) { if (r < kStageMaxRegs && !seen[r]) { seen[r] = true; wl.push_back(r); } };
    push(root_reg);
    while (!wl.empty()) {
        const StageExprInstr *ins = lut.Get(raw_ir.instrs, wl.back()); wl.pop_back();
        if (!ins) continue;
        if (StageInstrMayThrow(*ins)) return true;
        const uint8_t m = StageInstrRegOperandMask(ins->opcode, ins->src1_reg, ins->aux_u8);
        const uint8_t s[3] = {ins->src0_reg, ins->src1_reg, ins->src2_reg};
        for (unsigned k = 0u; k < 3u; ++k) if ((m & (1u << k)) != 0u) push(s[k]);
        if (ins->opcode == TENZZA_EOP_COLUMN && ins->load_id < raw_ir.columns.size()) {
            const auto &col = raw_ir.columns[ins->load_id];
            if (col.source_kind == StageSourceKind::INDEXED_GATHER) push(col.index_reg);
        }
    }
    return false;
}

bool MatchNegatedColInConjunct(const std::vector<StageExprInstr> &instrs, const SsaDefLookup &lut, uint8_t conj_reg,
                               uint16_t &lid_out, int32_t &dt_out, std::vector<uint64_t> &vals_out,
                               bool &has_null_out, bool &from_not_or_out) {
    lid_out = kStageInvalidLoadId; dt_out = -1; vals_out.clear(); has_null_out = false; from_not_or_out = false;
    uint64_t v0 = 0ULL; bool n0 = false;
    if (MatchColCmpConst(instrs, lut, conj_reg, TENZZA_EOP_NOT_EQUAL, lid_out, dt_out, v0, n0)) {
        if (n0) has_null_out = true; else vals_out.push_back(v0);
        return true;
    }
    const StageExprInstr *top = lut.Get(instrs, UnwrapRefReg(instrs, lut, conj_reg));
    if (!top || top->opcode != TENZZA_EOP_NOT) return false;
    const uint8_t inner = UnwrapRefReg(instrs, lut, top->src0_reg);
    const StageExprInstr *in_i = lut.Get(instrs, inner);
    if (!in_i || in_i->opcode != TENZZA_EOP_OR || !CollectOrEqualChain(instrs, lut, inner, lid_out, dt_out, vals_out, has_null_out) || vals_out.size() < 2u) return false;
    from_not_or_out = true;
    return true;
}

uint32_t ClauseColCost(const StageColumnInput &c) noexcept {
    uint32_t cost = 16u;
    if (c.source_kind == StageSourceKind::FIXED_COMP_REF) {
        const uint8_t em = (c.comp_enc_mask == 0u) ? kStageCompEncAll : c.comp_enc_mask;
        if (em == kStageCompEncConst) cost = 4u;
        else if ((em & ~(kStageCompEncConst | kStageCompEncUncomp)) == 0u) cost = 16u;
        else if ((em & kStageCompEncRle) != 0u) cost = 60u;
        else if ((em & kStageCompEncDeltaFor) != 0u) cost = 18u;
        else cost = 24u;
    } else if (c.source_kind == StageSourceKind::FLAT) {
        const int32_t dt = c.dtype;
        cost = (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_BOOL) ? 10u
             : (dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16) ? 12u
             : (dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_F32) ? 16u
             : (dt == TENZZA_DTYPE_I128 ? 32u : 22u);
    }
    return cost + (c.has_nulls != 0u ? 2u : 0u);
}

void ReorderNonThrowingFilterSegment(StageIR &raw_ir, const SsaDefLookup &lut, std::size_t f_begin) {
    const std::size_t n = raw_ir.filters.size() - f_begin;
    if (n < 2u || raw_ir.columns.empty()) return;
    struct Info { std::vector<uint16_t> cols; uint32_t ecost = 0u; bool simple_range = false; };
    std::vector<Info> infos(n);
    std::vector<uint32_t> col_rng(raw_ir.columns.size(), 0u);
    for (std::size_t i = 0u; i < n; ++i) {
        const auto &fc = raw_ir.filters[f_begin + i];
        auto &inf = infos[i];
        if (static_cast<StageFilterKind>(fc.kind) == StageFilterKind::IN_LIST && fc.in_list_idx < raw_ir.in_lists.size()) {
            const uint16_t lid = raw_ir.in_lists[fc.in_list_idx].load_id;
            if (lid < raw_ir.columns.size()) inf.cols.push_back(lid);
            inf.ecost = 2u;
        } else if (static_cast<StageFilterKind>(fc.kind) == StageFilterKind::EXPR_PRED && fc.pred_reg < kStageMaxRegs) {
            std::array<bool, kStageMaxRegs> seen{}; std::vector<uint8_t> wl{static_cast<uint8_t>(fc.pred_reg)};
            seen[fc.pred_reg] = true;
            while (!wl.empty()) {
                const StageExprInstr *ins = lut.Get(raw_ir.instrs, wl.back()); wl.pop_back();
                if (!ins) continue;
                const uint8_t op = ins->opcode;
                if (op == TENZZA_EOP_COLUMN && ins->load_id < raw_ir.columns.size()) inf.cols.push_back(ins->load_id);
                else if (op == TENZZA_EOP_EQUAL || (op >= TENZZA_EOP_IS_NULL && op <= TENZZA_EOP_IS_NOT_FALSE) || op == TENZZA_EOP_CAST || op == TENZZA_EOP_TRY_CAST) inf.ecost += 2u;
                else if (op >= TENZZA_EOP_LESS_THAN && op <= TENZZA_EOP_GREATER_THAN_OR_EQUAL) inf.ecost += 4u;
                else if (op == TENZZA_EOP_NOT) inf.ecost += 5u;
                else if (op == TENZZA_EOP_OR) inf.ecost += 6u;
                else if (op != TENZZA_EOP_CONSTANT && op != TENZZA_EOP_REFERENCE) inf.ecost += 8u;
                const uint8_t m = StageInstrRegOperandMask(op, ins->src1_reg, ins->aux_u8);
                const uint8_t sr[3] = {ins->src0_reg, ins->src1_reg, ins->src2_reg};
                for (unsigned k = 0u; k < 3u; ++k) if ((m & (1u << k)) && sr[k] < kStageMaxRegs && !seen[sr[k]]) { seen[sr[k]] = true; wl.push_back(sr[k]); }
            }
            std::sort(inf.cols.begin(), inf.cols.end());
            inf.cols.erase(std::unique(inf.cols.begin(), inf.cols.end()), inf.cols.end());
            if (inf.cols.size() > 1u) inf.ecost += 50u * static_cast<uint32_t>(inf.cols.size() - 1u);
            if (const StageExprInstr *ri = lut.Get(raw_ir.instrs, static_cast<uint8_t>(fc.pred_reg));
                ri && inf.cols.size() == 1u && ri->opcode >= TENZZA_EOP_LESS_THAN && ri->opcode <= TENZZA_EOP_GREATER_THAN_OR_EQUAL) {
                inf.simple_range = true; ++col_rng[inf.cols[0]];
            }
        }
    }
    std::vector<uint8_t> loaded(raw_ir.columns.size(), 0u), picked(n, 0u);
    if (raw_ir.sip_bloom.enabled != 0u && raw_ir.sip_bloom.key_load_id < raw_ir.columns.size()) loaded[raw_ir.sip_bloom.key_load_id] = 1u;
    std::vector<StageFilterClause> ordered; ordered.reserve(n);
    for (std::size_t step = 0u; step < n; ++step) {
        std::size_t best = n; uint32_t best_tier = 2u, best_cost = ~0u;
        for (std::size_t k = 0u; k < n; ++k) {
            if (picked[k]) continue;
            uint32_t new_c = 0u, lcost = 0u;
            for (uint16_t cid : infos[k].cols) if (!loaded[cid]) { ++new_c; lcost += ClauseColCost(raw_ir.columns[cid]); }
            uint32_t cost = lcost + infos[k].ecost;
            if (new_c > 0u && infos[k].simple_range && col_rng[infos[k].cols[0]] >= 2u) cost = (cost > 10u) ? (cost - 10u) : 1u;
            const uint32_t tier = (new_c == 0u) ? 0u : 1u;
            if (tier < best_tier || (tier == best_tier && cost < best_cost)) { best_tier = tier; best_cost = cost; best = k; }
        }
        picked[best] = 1u; ordered.push_back(raw_ir.filters[f_begin + best]);
        for (uint16_t cid : infos[best].cols) loaded[cid] = 1u;
    }
    for (std::size_t i = 0u; i < n; ++i) raw_ir.filters[f_begin + i] = ordered[i];
}

bool ExtractWhereFilterClauses(StageIR &raw_ir, uint8_t root_pred_reg, std::string &error_out) {
    SsaDefLookup lut(raw_ir.instrs);
    const std::size_t orig_f = raw_ir.filters.size(), orig_il = raw_ir.in_lists.size();
    if (orig_f >= kStageMaxFilters) return FailBuild(error_out, "WHERE filter clause budget exhausted");
    std::vector<uint8_t> conjuncts;
    bool exceeded = !SplitTopLevelAnd(raw_ir.instrs, lut, root_pred_reg, conjuncts);
    std::vector<uint8_t> throws(conjuncts.size(), 0u);
    for (std::size_t i = 0u; i < conjuncts.size(); ++i) throws[i] = SsaConeMayThrow(raw_ir, lut, conjuncts[i]) ? 1u : 0u;

    for (std::size_t seg = 0u; !exceeded && seg < conjuncts.size();) {
        if (throws[seg]) {
            if (raw_ir.filters.size() >= kStageMaxFilters) { exceeded = true; break; }
            raw_ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 1u, conjuncts[seg++], kStageNoSlot, 0u, 0u});
            continue;
        }
        std::size_t end = seg + 1u;
        while (end < conjuncts.size() && !throws[end]) ++end;
        const std::size_t seg_f_start = raw_ir.filters.size();
        std::vector<uint8_t> used(end - seg, 0u);
        for (std::size_t i = seg; i < end && !exceeded; ++i) {
            if (used[i - seg]) continue;
            if (raw_ir.filters.size() >= kStageMaxFilters) { exceeded = true; break; }
            uint16_t lid0 = kStageInvalidLoadId; int32_t dt0 = -1;
            std::vector<uint64_t> ne_vals; bool ne_null = false, from_not_or = false;
            if (raw_ir.in_lists.size() < kStageMaxFilters &&
                MatchNegatedColInConjunct(raw_ir.instrs, lut, conjuncts[i], lid0, dt0, ne_vals, ne_null, from_not_or)) {
                std::size_t merged = 1u; std::vector<std::size_t> midx;
                for (std::size_t j = i + 1u; j < end; ++j) {
                    uint16_t lidj = kStageInvalidLoadId; int32_t dtj = -1; std::vector<uint64_t> vj; bool nj = false, fnj = false;
                    if (used[j - seg] || !MatchNegatedColInConjunct(raw_ir.instrs, lut, conjuncts[j], lidj, dtj, vj, nj, fnj) ||
                        lidj != lid0 || dtj != dt0 || ne_vals.size() + vj.size() > kStageMaxInListValues) continue;
                    ne_vals.insert(ne_vals.end(), vj.begin(), vj.end());
                    ne_null = ne_null || nj; midx.push_back(j); ++merged;
                }
                if ((merged >= 2u || from_not_or) && !ne_vals.empty()) {
                    for (std::size_t mj : midx) used[mj - seg] = 1u;
                    StageInListSpec spec{};
                    spec.load_id = lid0; spec.dtype = dt0; spec.negated = 1u; spec.has_null_entry = ne_null ? 1u : 0u;
                    spec.use_bitset = (!ne_null && CanUseInListBitset(dt0, ne_vals)) ? 1u : 0u;
                    spec.num_values = static_cast<uint16_t>(ne_vals.size()); spec.raw_values = std::move(ne_vals);
                    const uint16_t il_idx = static_cast<uint16_t>(raw_ir.in_lists.size());
                    raw_ir.in_lists.push_back(std::move(spec));
                    raw_ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::IN_LIST), 0u, kStageNoReg, il_idx, 0u, 0u});
                    continue;
                }
            }
            if (TryEmitInListFromConjunct(raw_ir.instrs, lut, conjuncts[i], raw_ir)) continue;
            raw_ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, conjuncts[i], kStageNoSlot, 0u, 0u});
        }
        if (!exceeded) ReorderNonThrowingFilterSegment(raw_ir, lut, seg_f_start);
        seg = end;
    }
    if (exceeded) {
        raw_ir.filters.resize(orig_f); raw_ir.in_lists.resize(orig_il);
        raw_ir.filters.push_back({static_cast<uint8_t>(StageFilterKind::EXPR_PRED), 0u, root_pred_reg, kStageNoSlot, 0u, 0u});
    }
    return true;
}

// Removes dead SSA instructions (e.g. OR/EQUAL/AND trees replaced by IN_LIST or conjunct splits)
// while preserving topological SSA ordering.
void PruneDeadStageInstrs(StageIR &raw_ir) {
    if (raw_ir.instrs.empty()) return;
    std::array<bool, kStageMaxRegs> live{};
    auto mark = [&](uint8_t r) { if (r < kStageMaxRegs) live[r] = true; };
    auto mark_col_idx = [&](uint16_t lid) {
        if (lid < raw_ir.columns.size() && raw_ir.columns[lid].source_kind == StageSourceKind::INDEXED_GATHER)
            mark(raw_ir.columns[lid].index_reg);
    };
    if (raw_ir.sip_bloom.enabled != 0u) mark_col_idx(raw_ir.sip_bloom.key_load_id);
    for (const auto &il : raw_ir.in_lists) mark_col_idx(il.load_id);
    for (const auto &f : raw_ir.filters)
        if (static_cast<StageFilterKind>(f.kind) == StageFilterKind::EXPR_PRED) mark(static_cast<uint8_t>(f.pred_reg));
    for (const auto &p : raw_ir.probes) {
        for (uint8_t k = 0u; k < p.num_keys; ++k) mark(p.key_regs[k]);
        if (p.residual_pred_reg < kStageMaxRegs) mark(p.residual_pred_reg);
    }
    const auto &s = raw_ir.sink;
    if (s.kind == StageKind::EXPR_PROJECT || (s.kind == StageKind::POST_AGG_FINALIZE && s.post_agg_topk == 0u))
        for (uint8_t p = 0u; p < s.num_project_cols; ++p) mark(s.project_regs[p]);
    else if (s.kind == StageKind::AGG_UNGROUPED || s.kind == StageKind::AGG_GROUPED || s.kind == StageKind::MULTI_SINK) {
        for (uint8_t k = 0u; k < s.num_keys; ++k) mark(s.key_regs[k]);
        for (uint8_t a = 0u; a < s.num_aggs; ++a) if (s.aggs[a].has_val != 0u) mark(s.aggs[a].val_reg);
    } else if (s.kind == StageKind::TOPN_BLOCK || (s.kind == StageKind::POST_AGG_FINALIZE && s.post_agg_topk != 0u))
        for (uint8_t k = 0u; k < s.num_order_keys; ++k) mark(s.order_keys[k].key_reg);
    else if (s.kind == StageKind::RADIX_SCATTER)
        for (uint8_t k = 0u; k < s.num_hash_keys; ++k) mark(s.hash_key_regs[k]);

    std::vector<uint8_t> keep(raw_ir.instrs.size(), 0u);
    for (std::size_t idx = raw_ir.instrs.size(); idx > 0u; --idx) {
        const auto &ins = raw_ir.instrs[idx - 1u];
        if (ins.dst_reg >= kStageMaxRegs || !live[ins.dst_reg]) continue;
        keep[idx - 1u] = 1u;
        const uint8_t mask = StageInstrRegOperandMask(ins.opcode, ins.src1_reg, ins.aux_u8);
        if ((mask & 1u) != 0u) mark(ins.src0_reg);
        if ((mask & 2u) != 0u) mark(ins.src1_reg);
        if ((mask & 4u) != 0u) mark(ins.src2_reg);
        if (ins.opcode == TENZZA_EOP_COLUMN) mark_col_idx(ins.load_id);
    }
    std::vector<StageExprInstr> pruned;
    pruned.reserve(raw_ir.instrs.size());
    for (std::size_t pc = 0u; pc < raw_ir.instrs.size(); ++pc) if (keep[pc] != 0u) pruned.push_back(raw_ir.instrs[pc]);
    raw_ir.instrs = std::move(pruned);
}

bool FinalizeBuiltPlan(StageIR &raw_ir, StageBuiltPlan &plan_out, string &error_out) {
    PruneDeadStageInstrs(raw_ir);
    if (raw_ir.instrs.size() > static_cast<std::size_t>(EffectiveStageMaxInstrs()))
        return FailBuild(error_out, "StageIR instruction circuit breaker exceeded (cap <= 128)");
    if (!CanonicalizeStageIR(raw_ir, plan_out.canonical_ir, plan_out.bindings, plan_out.signature, error_out))
        return false;
    if (!CanEmitStageIR(plan_out.canonical_ir, error_out)) return false;
    const std::size_t nloads = plan_out.canonical_ir.col_loads.Size();
    plan_out.load_to_resolved_idx.resize(nloads);
    for (std::size_t lid = 0u; lid < nloads; ++lid)
        plan_out.load_to_resolved_idx[lid] = plan_out.canonical_ir.col_loads.entries[lid].orig_col_idx;
    return true;
}

void PopulateRawColumns(const std::vector<StageResolvedInput> &resolved_cols, StageIR &raw_ir) {
    raw_ir.columns.clear();
    raw_ir.columns.reserve(resolved_cols.size());
    for (std::size_t i = 0u; i < resolved_cols.size(); ++i) {
        StageColumnInput c = resolved_cols[i].col;
        c.source_table_id = 0u; c.orig_col_idx = static_cast<uint16_t>(i); c.canonical_slot = 0u; c.index_reg = kStageNoReg;
        raw_ir.columns.push_back(c);
    }
}

} // namespace

uint64_t StageColdCompileMinRowsThreshold() noexcept {
    const char *v = std::getenv("TENZZA_E5_FUSED_AGG_MIN_ROWS");
    if (!v || !*v) return kStageColdCompileMinRows;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    return (end == v || *end != '\0') ? kStageColdCompileMinRows : static_cast<uint64_t>(parsed);
}

uint64_t StageMinRowsThreshold() noexcept {
    const uint64_t cold = StageColdCompileMinRowsThreshold();
    return (cold < kStageCacheHitMinRows) ? cold : kStageCacheHitMinRows;
}

bool ShouldBlockStageCompile() noexcept {
    if (IsTruthyEnv("TENZZA_JIT_SYNC_COMPILE") || IsTruthyEnv("TENZZA_E5_SYNC_COMPILE") ||
        IsTruthyEnv("TENZZA_JIT_SYNC")) {
        return true;
    }
    const string forced = LowerTrimEnv(std::getenv("TENZZA_FORCE_VARIANT"));
    return forced == "expr.e5_jit" || forced == "agg.e5_jit" || forced == "e5_jit";
}

bool IsStageExprTinyAluForced() noexcept {
    return LowerTrimEnv(std::getenv("TENZZA_FORCE_VARIANT")) == "expr.tiny_alu";
}

bool IsStageTopNForced() noexcept {
    return LowerTrimEnv(std::getenv("TENZZA_FORCE_VARIANT")) == "sort.tiny_alu_topn";
}

bool CanEmitStageIR(const StageIR &canonical_ir, std::string &error_out) {
    error_out.clear();
    if (!ValidateStageIR(canonical_ir, error_out)) return false;
    if (ExceedsStageComplexityCaps(canonical_ir, &error_out)) return false;

    std::array<int32_t, kStageMaxRegs> reg_dt{};
    reg_dt.fill(-1);
    bool any_multi_probe = false;
    for (const auto &p : canonical_ir.probes) {
        if (p.num_keys != 1u || p.null_eq_mask != 0u) return FailBuild(error_out, "ProbeBrick requires 1 equi key");
        if (p.key_dtypes[0] == TENZZA_DTYPE_I128) return FailBuild(error_out, "ProbeBrick I128 key unsupported");
        if ((p.kind == StageProbeKind::UNIQUE_INNER || p.kind == StageProbeKind::UNIQUE_LEFT) && p.is_build_key_unique == 0u)
            any_multi_probe = true;
        if (p.out_build_rid_reg < kStageMaxRegs)
            reg_dt[p.out_build_rid_reg] = (p.kind == StageProbeKind::MARK) ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_I32;
        if (p.cand_rid_reg < kStageMaxRegs) reg_dt[p.cand_rid_reg] = TENZZA_DTYPE_I32;
    }
    if (!canonical_ir.probes.empty() &&
        (canonical_ir.kind == StageKind::TOPN_BLOCK || canonical_ir.kind == StageKind::RADIX_SCATTER ||
         canonical_ir.kind == StageKind::POST_AGG_FINALIZE))
        return FailBuild(error_out, "ProbeBrick unsupported on TOPN_BLOCK/RADIX_SCATTER/POST_AGG_FINALIZE");
    if (any_multi_probe && canonical_ir.kind != StageKind::AGG_UNGROUPED &&
        canonical_ir.kind != StageKind::AGG_GROUPED && canonical_ir.kind != StageKind::MULTI_SINK)
        return FailBuild(error_out, "ProbeBrick bounded 1:N requires Agg/MultiSink stage");
    if (any_multi_probe && (canonical_ir.kind == StageKind::AGG_UNGROUPED ||
                            canonical_ir.kind == StageKind::AGG_GROUPED ||
                            canonical_ir.kind == StageKind::MULTI_SINK)) {
        for (uint32_t a = 0u; a < canonical_ir.sink.num_aggs; ++a) {
            const auto &ag = canonical_ir.sink.aggs[a];
            if (ag.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT || ag.checked_i128 != 0u ||
                ag.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || ag.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128)
                return FailBuild(error_out, "ProbeBrick bounded 1:N unsupported with COUNT_DISTINCT or checked I128");
        }
    }
    for (const auto &ins : canonical_ir.instrs) {
        const uint8_t op = ins.opcode;
        const int32_t dt = static_cast<int32_t>(ins.result_dtype);
        const bool is_wide = (dt == TENZZA_DTYPE_I128);
        const bool is_flt = IsFloat(dt);
        const uint8_t use = StageInstrRegOperandMask(op, ins.src1_reg, ins.aux_u8);
        const int32_t sd0 = ((use & 1u) != 0u) ? reg_dt[ins.src0_reg] : -1;
        const int32_t sd1 = ((use & 2u) != 0u) ? reg_dt[ins.src1_reg] : -1;
        const int32_t sd2 = ((use & 4u) != 0u) ? reg_dt[ins.src2_reg] : -1;
        switch (op) {
        case TENZZA_EOP_COLUMN: case TENZZA_EOP_CONSTANT: case TENZZA_EOP_STRING_PRED_REF: case TENZZA_EOP_REFERENCE: break;
        case TENZZA_EOP_CASE_WHEN: if (sd0 != TENZZA_DTYPE_BOOL || sd1 != dt || sd2 != dt) { return FailBuild(error_out, "CASE_WHEN operand dtype mismatch"); } break;
        case TENZZA_EOP_COALESCE: case TENZZA_EOP_NULLIF: case TENZZA_EOP_GREATEST: case TENZZA_EOP_LEAST:
            if (sd0 != dt || sd1 != dt) { return FailBuild(error_out, "binary op operand dtype mismatch"); } break;
        case TENZZA_EOP_AND: case TENZZA_EOP_OR:
            if (dt != TENZZA_DTYPE_BOOL || sd0 != TENZZA_DTYPE_BOOL || sd1 != TENZZA_DTYPE_BOOL) { return FailBuild(error_out, "AND/OR dtype mismatch"); } break;
        case TENZZA_EOP_NOT: case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE: case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
            if (dt != TENZZA_DTYPE_BOOL || sd0 != TENZZA_DTYPE_BOOL) { return FailBuild(error_out, "unary bool op dtype mismatch"); } break;
        case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL:
            if (dt != TENZZA_DTYPE_BOOL) { return FailBuild(error_out, "IS_NULL requires BOOL dst"); } break;
        case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM: case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL:
        case TENZZA_EOP_LESS_THAN: case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
            if (dt != TENZZA_DTYPE_BOOL || sd0 != sd1) { return FailBuild(error_out, "comparison operand dtype mismatch"); } break;
        case TENZZA_EOP_ADD:
        case TENZZA_EOP_SUBTRACT:
        case TENZZA_EOP_MULTIPLY:
        case TENZZA_EOP_DIVIDE:
        case TENZZA_EOP_INT_DIV:
        case TENZZA_EOP_MOD:
            if (op == TENZZA_EOP_INT_DIV && is_flt) {
                return FailBuild(error_out, "INT_DIV unsupported on float");
            }
            if (!(is_flt && op == TENZZA_EOP_DIVIDE) && (sd0 != dt || sd1 != dt)) {
                return FailBuild(error_out, "arithmetic operand dtype mismatch");
            }
            break;
        case TENZZA_EOP_DECIMAL_ADD:
        case TENZZA_EOP_DECIMAL_SUBTRACT:
        case TENZZA_EOP_DECIMAL_MULTIPLY:
        case TENZZA_EOP_DECIMAL_DIV:
            if ((dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64 && dt != TENZZA_DTYPE_I128) ||
                sd0 != dt || sd1 != dt || ins.aux_u8 > 38u) {
                return FailBuild(error_out, "DECIMAL op dtype/width invalid");
            }
            break;
        case TENZZA_EOP_DECIMAL128_ADD:
        case TENZZA_EOP_DECIMAL128_SUB:
        case TENZZA_EOP_DECIMAL128_MUL:
        case TENZZA_EOP_DECIMAL128_DIV:
            if (dt != TENZZA_DTYPE_I128 ||
                (sd0 != TENZZA_DTYPE_I64 && sd0 != TENZZA_DTYPE_I128) ||
                (sd1 != TENZZA_DTYPE_I64 && sd1 != TENZZA_DTYPE_I128) || ins.aux_u8 > 38u) {
                return FailBuild(error_out, "DECIMAL128 op dtype/width invalid");
            }
            break;
        case TENZZA_EOP_DECIMAL_ROUND:
        case TENZZA_EOP_DECIMAL_TRUNC:
            if (sd0 != dt ||
                (dt != TENZZA_DTYPE_I16 && dt != TENZZA_DTYPE_I32 && dt != TENZZA_DTYPE_I64 &&
                 dt != TENZZA_DTYPE_I128)) {
                return FailBuild(error_out, "DECIMAL_ROUND/TRUNC dtype invalid");
            }
            break;
        case TENZZA_EOP_CAST:
        case TENZZA_EOP_TRY_CAST:
            if (op == TENZZA_EOP_TRY_CAST && ins.aux_u8 != 0u) {
                return FailBuild(error_out, "temporal TRY_CAST unsupported");
            }
            if ((ins.flags & expr::cast::kLogicalCast) != 0u) {
                if (is_wide || sd0 == TENZZA_DTYPE_I128 ||
                    !expr::cast::ValidSpec(ins.imm_u64, static_cast<uint8_t>(sd0),
                                           static_cast<uint8_t>(dt))) {
                    return FailBuild(error_out, "invalid logical cast");
                }
                const auto sp = expr::cast::Decode(ins.imm_u64);
                if (sp.src == expr::cast::INTERVAL_KEY || sp.dst == expr::cast::INTERVAL_KEY) {
                    return FailBuild(error_out, "INTERVAL_KEY logical cast unsupported");
                }
            } else if (is_wide && IsFloat(sd0)) {
                return FailBuild(error_out, "float -> I128 cast unsupported");
            }
            break;
        case TENZZA_EOP_NEG:
            if (sd0 != dt || IsUnsignedInt(dt)) return FailBuild(error_out, "NEG dtype invalid");
            break;
        case TENZZA_EOP_ABS:
            if (sd0 != dt) return FailBuild(error_out, "ABS dtype mismatch");
            break;
        case TENZZA_EOP_FLOOR:
        case TENZZA_EOP_CEIL:
        case TENZZA_EOP_TRUNC:
            if (!IsNumeric64(dt) || sd0 != dt) {
                return FailBuild(error_out, "FLOOR/CEIL/TRUNC dtype invalid");
            }
            break;
        case TENZZA_EOP_SQRT:
        case TENZZA_EOP_POW:
        case TENZZA_EOP_LN:
        case TENZZA_EOP_LOG10:
        case TENZZA_EOP_EXP:
            if (!is_flt || sd0 != dt || (op == TENZZA_EOP_POW && sd1 != dt)) {
                return FailBuild(error_out, "float math op dtype invalid");
            }
            break;
        case TENZZA_EOP_ROUND:
            if (is_wide || sd0 == TENZZA_DTYPE_I128) return FailBuild(error_out, "ROUND I128 unsupported");
            break;
        case TENZZA_EOP_BIT_AND:
        case TENZZA_EOP_BIT_OR:
        case TENZZA_EOP_BIT_XOR:
        case TENZZA_EOP_BIT_NOT:
        case TENZZA_EOP_BIT_SHL:
        case TENZZA_EOP_BIT_SHR:
            if (is_wide || sd0 == TENZZA_DTYPE_I128 || sd1 == TENZZA_DTYPE_I128) {
                return FailBuild(error_out, "bitwise op I128 unsupported");
            }
            break;
        case TENZZA_EOP_SIGN:
        case TENZZA_EOP_EPOCH_MS:
        case TENZZA_EOP_MAKE_DATE:
        case TENZZA_EOP_ADD_MONTHS_INTERVAL:
            break;
        default:
            if (!(op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) &&
                !(op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE)) {
                return FailBuild(error_out, "unsupported opcode in ComputeBrick");
            }
            break;
        }
        reg_dt[ins.dst_reg] = dt;
    }

    if (canonical_ir.kind == StageKind::AGG_GROUPED) {
        if (canonical_ir.sink.num_aggs > kStageMaxGroupedAggs) {
            return FailBuild(error_out, "AGG_GROUPED num_aggs exceeds 16");
        }
        bool any_distinct = false;
        for (uint32_t a = 0u; a < canonical_ir.sink.num_aggs; ++a) {
            if (canonical_ir.sink.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) any_distinct = true;
        }
        if (canonical_ir.sink.agg_mode == StageAggMode::SMEM_HASH ||
            canonical_ir.sink.agg_mode == StageAggMode::GLOBAL_HASH) {
            StageKeyPackPlan kp{};
            if (!ComputeStageKeyPackPlan(canonical_ir.sink, kp, error_out)) return false;
            if (canonical_ir.sink.agg_mode == StageAggMode::SMEM_HASH) {
                if (any_distinct) return FailBuild(error_out, "SMEM_HASH unsupported with COUNT_DISTINCT");
                CudaHipDialect dummy_dialect;
                BrickEmitContext smem_ctx(canonical_ir, dummy_dialect);
                uint32_t fixed_smem = 4u + EstimateStageCompCacheSmemBytes(smem_ctx.flags.comp_cfg);
                for (const auto &il : canonical_ir.in_lists) {
                    if (il.use_bitset != 0u && !(il.negated != 0u && il.has_null_entry != 0u)) fixed_smem += 16u;
                }
                const uint32_t dyn_budget = (98304u > fixed_smem) ? (98304u - fixed_smem) : 0u;
                if (PlanStageSmemHash(canonical_ir.sink, kp, 16u, dyn_budget).replicas == 0u) {
                    return FailBuild(error_out, "SMEM_HASH budget exceeded");
                }
            }
        }
    } else if (canonical_ir.kind == StageKind::TOPN_BLOCK ||
               (canonical_ir.kind == StageKind::POST_AGG_FINALIZE && canonical_ir.sink.post_agg_topk != 0u)) {
        for (uint8_t k = 0u; k < canonical_ir.sink.num_order_keys; ++k) {
            const int32_t kdt = canonical_ir.sink.order_keys[k].dtype;
            if (!IsNumeric64(kdt) && kdt != TENZZA_DTYPE_BOOL) {
                return FailBuild(error_out, "TOPN_BLOCK order key dtype unsupported");
            }
        }
    } else if (canonical_ir.kind == StageKind::POST_AGG_FINALIZE) {
        for (uint8_t p = 0u; p < canonical_ir.sink.num_project_cols; ++p)
            if (!IsScalarDType(canonical_ir.sink.project_dtypes[p])) return FailBuild(error_out, "POST_AGG_FINALIZE project dtype unsupported");
    } else if (canonical_ir.kind == StageKind::MULTI_SINK) {
        const auto &s = canonical_ir.sink;
        for (uint32_t a = 0u; a < s.num_aggs; ++a) {
            const auto &ag = s.aggs[a]; const int32_t op = ag.agg_op, dt = ag.val_dtype;
            const bool il = IsSignedInt(dt) || IsUnsignedInt(dt) || dt == TENZZA_DTYPE_BOOL;
            const bool chk = ag.checked_i128 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 || op == TENZZA_AGG_OP_AVG_CHECKED_I128;
            if (ag.val_transform != TENZZA_AGG_VAL_IDENTITY) return FailBuild(error_out, "MULTI_SINK unsupported val_transform");
            if (op == TENZZA_AGG_OP_COUNT_DISTINCT) return FailBuild(error_out, "MULTI_SINK COUNT_DISTINCT unsupported");
            if (chk && (dt != TENZZA_DTYPE_I128 || (op != TENZZA_AGG_OP_SUM_I128 && op != TENZZA_AGG_OP_SUM_CHECKED_I128 && op != TENZZA_AGG_OP_AVG && op != TENZZA_AGG_OP_AVG_CHECKED_I128)))
                return FailBuild(error_out, "MULTI_SINK checked I128 requires SUM/AVG on I128");
            if (op == TENZZA_AGG_OP_COUNT_STAR) continue;
            if (op == TENZZA_AGG_OP_COUNT) { if (!IsScalarDType(dt) && dt != TENZZA_DTYPE_VARCHAR) return FailBuild(error_out, "MULTI_SINK bad COUNT dtype"); }
            else if (op == TENZZA_AGG_OP_SUM_I128 || op == TENZZA_AGG_OP_SUM_CHECKED_I128 || op == TENZZA_AGG_OP_AVG_CHECKED_I128) { if (!il && dt != TENZZA_DTYPE_I128) return FailBuild(error_out, "MULTI_SINK int/I128 agg dtype required"); }
            else if (op == TENZZA_AGG_OP_SUM_F64 || op == TENZZA_AGG_OP_AVG || op == TENZZA_AGG_OP_MIN || op == TENZZA_AGG_OP_MAX) { if (!IsScalarDType(dt)) return FailBuild(error_out, "MULTI_SINK bad agg dtype"); }
            else return FailBuild(error_out, "MULTI_SINK unsupported agg_op");
        }
        for (uint8_t si = 0u; si < s.num_sub_sinks; ++si) {
            const auto &sub = s.sub_sinks[si];
            if (sub.agg_mode == StageAggMode::SMEM_HASH) return FailBuild(error_out, "MULTI_SINK SMEM_HASH sub-sink unsupported");
            if (!sub.key_mask) continue;
            StageSinkSpec ss{}; ss.kind = StageKind::AGG_GROUPED; ss.agg_mode = sub.agg_mode;
            for (uint8_t k = 0u; k < s.num_keys; ++k) if (sub.key_mask & (1u << k)) {
                const uint8_t dk = ss.num_keys++; ss.key_regs[dk] = s.key_regs[k]; ss.key_dtypes[dk] = s.key_dtypes[k];
                ss.key_is_dict_u32[dk] = s.key_is_dict_u32[k]; ss.key_is_short_str128[dk] = s.key_is_short_str128[k];
            }
            if (sub.agg_mode == StageAggMode::DIRECT_ARRAY) {
                const int32_t kdt = ss.key_dtypes[0]; const bool il = IsSignedInt(kdt) || IsUnsignedInt(kdt) || kdt == TENZZA_DTYPE_BOOL;
                if (ss.num_keys != 1u || ss.key_is_short_str128[0] || (ss.key_is_dict_u32[0] ? (kdt != TENZZA_DTYPE_U32 && kdt != TENZZA_DTYPE_VARCHAR) : !il))
                    return FailBuild(error_out, "MULTI_SINK DIRECT_ARRAY sub-sink requires 1 int/DictCodeU32 key");
            } else if (sub.agg_mode == StageAggMode::GLOBAL_HASH) {
                StageKeyPackPlan kp{}; if (!ComputeStageKeyPackPlan(ss, kp, error_out)) return false;
            } else return FailBuild(error_out, "MULTI_SINK unsupported sub-sink agg_mode");
        }
    }
    return true;
}

// Defined in stage_cache.cpp without altering stage_cache.hpp.
void ReadStageCacheTelemetrySnapshot(const StageModuleCache &cache,
                                     StageCacheStats &stats_out,
                                     uint32_t &current_gen_pending_out) noexcept;
bool TryStageCacheMemLookup(StageModuleCache &cache,
                            const StageCacheKey &key,
                            StageModuleHandle &module_out) noexcept;
StageCacheStatus TryStageCacheHitOnlyLookup(StageModuleCache &cache,
                                            const StageCacheKey &key,
                                            bool allow_seed,
                                            StageModuleHandle &module_out) noexcept;

StageCacheStatus AcquireStageModule(const StageIR &canonical_ir,
                                    const StageSignature &sig,
                                    int device_id,
                                    const std::string &arch_hint,
                                    bool block,
                                    std::shared_ptr<CompiledJitModule> &module_out,
                                    bool allow_seed,
                                    bool allow_async_enqueue) {
    module_out.reset();
    if (g_stage_runtime_exiting.load(std::memory_order_acquire) || !RtcAvailable()) {
        return StageCacheStatus::STOPPED;
    }
    if (ExceedsStageComplexityCaps(canonical_ir)) {
        return StageCacheStatus::STOPPED;
    }

    const string hex = sig.FormatHex();
    const string arch_tag = RtcTargetArchTag(device_id, arch_hint);

    StageCompileRequest req{};
    req.key = {arch_tag, kStageJitDiskCacheAbiVer,
               string(StageCachePrefix(canonical_ir.kind)) + hex,
               "tenzza_stage_k_" + hex, device_id};
    StageModuleHandle raw_handle;
    auto &cache = GlobalStageCache(device_id);
    // 1. Hot-path RAM-only probe: zero disk I/O and zero StageIR copies on resident hits.
    if (TryStageCacheMemLookup(cache, req.key, raw_handle) && raw_handle) {
        module_out = std::static_pointer_cast<CompiledJitModule>(std::move(raw_handle));
        return StageCacheStatus::HIT_MEM;
    }
    req.payload = std::make_shared<StageCompilePayload>(StageCompilePayload{canonical_ir, sig});

    // 2. Cold seed compatibility: prewarmed FIXED_COMP_REF skeletons use generic comp_enc_mask == 0
    //    (which enables parallel O(log 256) SMEM DELTA_FOR + FOR_BP). Probe RAM first (0 disk I/O),
    //    then serve a validated read-only generic seed when no specialized user-disk binary exists yet.
    const bool bypass_disk = g_clear_bypass_disk.load(std::memory_order_acquire) || cache.IsSeedBypassed();
    if (allow_seed && !bypass_disk && IsJitSeedCacheEnabled() && !GetJitSeedCacheRootDir().empty()) {
        bool has_spec = false, has_dfor = false;
        for (const auto &e : canonical_ir.col_loads.entries)
            if (e.source_kind == StageSourceKind::FIXED_COMP_REF && e.comp_enc_mask != 0u) {
                has_spec = true; has_dfor |= ((e.comp_enc_mask & kStageCompEncDeltaFor) != 0u);
            }
        if (has_spec && (!has_dfor || !block)) {
            StageIR gen = canonical_ir;
            for (auto &e : gen.col_loads.entries) if (e.source_kind == StageSourceKind::FIXED_COMP_REF) e.comp_enc_mask = 0u;
            for (auto &c : gen.columns) if (c.source_kind == StageSourceKind::FIXED_COMP_REF) c.comp_enc_mask = 0u;
            const StageSignature gsig = ComputeStageIRSignature(gen);
            const string ghex = gsig.FormatHex(), ghash = string(StageCachePrefix(gen.kind)) + ghex, gk = "tenzza_stage_k_" + ghex;
            StageCacheKey gkey{arch_tag, kStageJitDiskCacheAbiVer, ghash, gk, device_id};
            if (TryStageCacheMemLookup(cache, gkey, raw_handle) && raw_handle) {
                module_out = std::static_pointer_cast<CompiledJitModule>(std::move(raw_handle));
                return StageCacheStatus::HIT_MEM;
            }
            std::vector<uint8_t> tmp; bool from_seed = false;
            if (!LoadJitBinaryFromDisk(arch_tag, kStageJitDiskCacheAbiVer, req.key.ir_hash, req.key.kernel_name, tmp) &&
                LoadJitBinaryFromDiskOrSeed(arch_tag, kStageJitDiskCacheAbiVer, ghash, gk, tmp, &from_seed) && from_seed) {
                req.key = std::move(gkey);
                req.payload = std::make_shared<StageCompilePayload>(StageCompilePayload{std::move(gen), gsig});
            }
        }
    }
    // 3. Single-read cache-hit-only mode (!block && !allow_async_enqueue): serves RAM/disk/seed
    //    hits at >= 4K rows with at most one disk/seed read and zero async compile enqueue.
    if (!block && !allow_async_enqueue) {
        if (bypass_disk) return StageCacheStatus::STOPPED;
        const StageCacheStatus hst = TryStageCacheHitOnlyLookup(cache, req.key, allow_seed, raw_handle);
        if (StageCacheStatusHasModule(hst) && raw_handle) {
            module_out = std::static_pointer_cast<CompiledJitModule>(std::move(raw_handle));
        }
        return hst;
    }
    // 4. On RAM miss, warm libnvrtc/libhiprtc once before first genuine compile miss so
    //    StopStageCacheWorkerAtExit() sits above lazy RTC __cxa_atexit destructors (0 ms on seed/disk hits).
    static std::atomic<bool> g_rtc_prewarmed{false};
    if (!g_rtc_prewarmed.load(std::memory_order_acquire)) {
        std::vector<uint8_t> pb; bool ps = false;
        const bool hit = !bypass_disk && (allow_seed ? LoadJitBinaryFromDiskOrSeed(arch_tag, kStageJitDiskCacheAbiVer, req.key.ir_hash, req.key.kernel_name, pb, &ps)
                                                     : LoadJitBinaryFromDisk(arch_tag, kStageJitDiskCacheAbiVer, req.key.ir_hash, req.key.kernel_name, pb));
        if (!hit) { WarmRtcOnceAndArmAtExit(device_id, arch_tag); g_rtc_prewarmed.store(true, std::memory_order_release); }
    }
    const StageCacheStatus st =
        block ? cache.LookupOrCompileSync(req, raw_handle, allow_seed)
              : cache.LookupOrEnqueueAsync(req, raw_handle, allow_seed);
    if (StageCacheStatusHasModule(st) && raw_handle) {
        module_out = std::static_pointer_cast<CompiledJitModule>(std::move(raw_handle));
    }
    return st;
}

void GetStageJitStats(TenzzaExprJitStats &stats_out) noexcept {
    stats_out = {};
    try {
        if (!RtcAvailable()) return;
        if (auto *cache = g_stage_cache_ptr.load(std::memory_order_acquire)) {
            StageCacheStats st{};
            uint32_t current_gen_pending = 0u;
            ReadStageCacheTelemetrySnapshot(*cache, st, current_gen_pending);
            stats_out.cache_hits = st.hits + st.disk_hits + st.seed_hits;
            stats_out.cache_misses = st.misses;
            // Preserve frozen TenzzaExprJitStats contract: async_enqueued tracks all
            // completed + current-generation in-flight compiles so callers waiting for
            // quiescence via (compile_succeeded + compile_failed) >= async_enqueued observe
            // exact quiescence without transient dips on sync-steal or stale pre-Clear jobs.
            stats_out.async_enqueued = st.compile_ok + st.compile_errors +
                                       static_cast<uint64_t>(current_gen_pending);
            stats_out.compile_succeeded = st.compile_ok;
            stats_out.compile_failed = st.compile_errors;
            stats_out.evictions = st.evictions;
            stats_out.resident_modules = st.resident_modules;
            stats_out.total_compile_us = st.total_compile_us;
        }
        stats_out.rtc_available = 1u;
    } catch (...) {
        stats_out = {};
    }
}

void ClearStageRuntimeCache(bool clear_disk) noexcept {
    try {
        if (g_stage_runtime_exiting.load(std::memory_order_acquire)) return;
        g_clear_bypass_disk.store(true, std::memory_order_seq_cst);
        if (auto *cache = g_stage_cache_ptr.load(std::memory_order_seq_cst)) {
            cache->Clear(clear_disk);
        } else if (clear_disk) {
            ClearDiskCache();
        }
    } catch (...) {
        return;
    }
}

bool BuildExprProjectStage(const TenzzaExprProgramDesc &program, const std::vector<StageResolvedInput> &resolved_cols,
                           const std::vector<uint32_t> &input_col_map, int32_t output_dtype,
                           bool has_input_filter_bitmask, StageBuiltPlan &plan_out, std::string &error_out) {
    plan_out = StageBuiltPlan{}; error_out.clear();
    StageIR raw{}; raw.kind = StageKind::EXPR_PROJECT; raw.has_input_filter_bitmask = has_input_filter_bitmask ? 1u : 0u;
    PopulateRawColumns(resolved_cols, raw);
    uint8_t next_reg = 0u, out_reg = kStageNoReg; int32_t actual_dt = -1;
    if (!AppendBytecodeProgramToSSA(program, resolved_cols, input_col_map, true, raw, next_reg, out_reg, actual_dt, error_out)) return false;
    if (actual_dt != output_dtype) return FailBuild(error_out, "EXPR_PROJECT output dtype mismatch");
    raw.sink.kind = StageKind::EXPR_PROJECT; raw.sink.num_project_cols = 1u;
    raw.sink.project_regs[0] = out_reg; raw.sink.project_dtypes[0] = output_dtype;
    return FinalizeBuiltPlan(raw, plan_out, error_out);
}

bool BuildFilterBitmaskStage(const TenzzaExprProgramDesc &filter_prog, const std::vector<StageResolvedInput> &resolved_cols,
                             const std::vector<uint32_t> &filter_col_map, bool has_input_filter_bitmask,
                             bool has_sip_bloom, uint32_t sip_resolved_idx, bool sip_has_zonemap,
                             StageBuiltPlan &plan_out, std::string &error_out) {
    plan_out = StageBuiltPlan{}; error_out.clear();
    if (filter_prog.output_dtype != TENZZA_DTYPE_BOOL) return FailBuild(error_out, "FILTER_BITMASK program must produce BOOL");
    StageIR raw{}; raw.kind = StageKind::FILTER_BITMASK; raw.has_input_filter_bitmask = has_input_filter_bitmask ? 1u : 0u;
    PopulateRawColumns(resolved_cols, raw);
    if (has_sip_bloom) {
        if (sip_resolved_idx >= resolved_cols.size()) return FailBuild(error_out, "SIP bloom resolved index out of range");
        raw.sip_bloom = {1u, static_cast<uint8_t>(sip_has_zonemap ? 1u : 0u), static_cast<uint16_t>(sip_resolved_idx)};
        raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u});
    }
    uint8_t next_reg = 0u, pred_reg = kStageNoReg; int32_t pred_dt = -1;
    if (!AppendBytecodeProgramToSSA(filter_prog, resolved_cols, filter_col_map, true, raw, next_reg, pred_reg, pred_dt, error_out)) return false;
    if (pred_dt != TENZZA_DTYPE_BOOL) return FailBuild(error_out, "FILTER_BITMASK root register must be BOOL");
    if (!ExtractWhereFilterClauses(raw, pred_reg, error_out)) return false;
    raw.sink.kind = StageKind::FILTER_BITMASK;
    return FinalizeBuiltPlan(raw, plan_out, error_out);
}

bool BuildAggStageCommon(const StageAggBuildInput &spec, const StageProbeBuildInput *pspec,
                         const std::vector<StageResolvedInput> &resolved_cols,
                         StageBuiltPlan &plan_out, std::string &error_out) {
    plan_out = StageBuiltPlan{}; error_out.clear();
    StageIR raw{}; raw.kind = spec.kind; raw.has_input_filter_bitmask = spec.has_global_filter_bitmask ? 1u : 0u;
    std::vector<uint8_t> mark_reg_by_ridx(resolved_cols.size(), kStageNoReg), is_mark_ridx(resolved_cols.size(), 0u);
    if (!pspec) {
        PopulateRawColumns(resolved_cols, raw);
    } else {
        if (pspec->probes.empty() || pspec->probes.size() > kStageMaxProbes)
            return FailBuild(error_out, "BuildProbeAggStage: probes count must be in 1..6");
        raw.columns.reserve(resolved_cols.size());
        for (std::size_t i = 0u; i < resolved_cols.size(); ++i) {
            StageColumnInput c = resolved_cols[i].col; c.orig_col_idx = static_cast<uint16_t>(i); c.canonical_slot = 0u; c.index_reg = kStageNoReg;
            raw.columns.push_back(c);
        }
        for (uint32_t pi = 0u; pi < kStageMaxProbes; ++pi) {
            const uint32_t mr = pspec->mark_col_resolved_idx[pi];
            if (mr == UINT32_MAX) continue;
            if (pi >= pspec->probes.size() || pspec->probes[pi].kind != StageProbeKind::MARK || mr >= raw.columns.size())
                return FailBuild(error_out, "BuildProbeAggStage: invalid mark_col_resolved_idx");
            is_mark_ridx[mr] = 1u;
            raw.columns[mr] = {TENZZA_DTYPE_BOOL, StageSourceKind::FLAT, 1u, 0u, static_cast<uint16_t>(mr), 0u, kStageNoReg, 0u, 0u, 0u};
        }
    }
    if (spec.has_sip_bloom) {
        if (spec.sip_resolved_idx >= resolved_cols.size()) return FailBuild(error_out, "Agg SIP bloom resolved index out of range");
        raw.sip_bloom = {1u, static_cast<uint8_t>(spec.sip_has_zonemap ? 1u : 0u), static_cast<uint16_t>(spec.sip_resolved_idx)};
        raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u});
    }
    uint8_t next_reg = 0u;
    auto emit_col = [&](uint32_t ridx, int32_t want_dt, uint8_t &reg_out) -> bool {
        if (ridx >= resolved_cols.size()) return FailBuild(error_out, "plain column resolved index out of range");
        if (is_mark_ridx[ridx] != 0u) {
            if (mark_reg_by_ridx[ridx] == kStageNoReg) return FailBuild(error_out, "MARK column referenced before owning probe");
            if (want_dt != TENZZA_DTYPE_BOOL) return FailBuild(error_out, "MARK column requires BOOL dtype");
            reg_out = mark_reg_by_ridx[ridx]; return true;
        }
        if (next_reg >= kStageMaxRegs || raw.instrs.size() >= kStageMaxInstrs) return FailBuild(error_out, "StageIR SSA budget exceeded");
        StageExprInstr ins{}; ins.opcode = TENZZA_EOP_COLUMN; ins.dst_reg = next_reg++;
        ins.result_dtype = static_cast<uint8_t>(want_dt); ins.load_id = static_cast<uint16_t>(ridx);
        raw.instrs.push_back(ins); reg_out = ins.dst_reg; return true;
    };
    auto bind_table_gather = [&](uint8_t tid, uint8_t reg) {
        for (auto &c : raw.columns) if (c.source_table_id == tid && c.source_kind == StageSourceKind::INDEXED_GATHER) c.index_reg = reg;
    };
    if (pspec) {
        for (std::size_t pi = 0u; pi < pspec->probes.size(); ++pi) {
            const auto &pin = pspec->probes[pi];
            uint8_t kreg = kStageNoReg; int32_t kdt = pin.key_dtype;
            if (pin.key_prog) {
                if (!AppendBytecodeProgramToSSA(*pin.key_prog, resolved_cols, pin.key_col_map, true, raw, next_reg, kreg, kdt, error_out, &mark_reg_by_ridx, &is_mark_ridx)) return false;
            } else {
                kdt = (pin.is_dict_preprobe != 0u) ? TENZZA_DTYPE_U32 : kdt;
                if (!emit_col(pin.key_resolved_idx, kdt, kreg)) return false;
            }
            StageProbeStep step{};
            step.kind = pin.kind; step.build_table_id = pin.build_table_id; step.num_keys = 1u;
            step.key_regs[0] = kreg; step.key_dtypes[0] = kdt;
            step.is_build_key_unique = pin.is_build_key_unique; step.is_dict_preprobe = pin.is_dict_preprobe;
            step.is_signed_key = pin.is_signed_key; step.max_chain_inline = pin.max_chain_inline; step.null_aware_anti = pin.null_aware_anti;
            if (pin.kind == StageProbeKind::UNIQUE_INNER || pin.kind == StageProbeKind::UNIQUE_LEFT || pin.kind == StageProbeKind::MARK) {
                if (next_reg >= kStageMaxRegs) return FailBuild(error_out, "StageIR SSA budget exceeded");
                step.out_build_rid_reg = next_reg++;
                if (pin.kind != StageProbeKind::MARK) bind_table_gather(pin.build_table_id, step.out_build_rid_reg);
            }
            if ((pin.kind == StageProbeKind::SEMI || pin.kind == StageProbeKind::ANTI || pin.kind == StageProbeKind::MARK) && pin.residual_prog) {
                bool uses_b = false;
                for (uint16_t rpc = 0u; rpc < pin.residual_prog->num_instructions && !uses_b; ++rpc) {
                    const auto &ri = pin.residual_prog->instructions[rpc];
                    if (ri.opcode == TENZZA_EOP_COLUMN && ri.src0_reg < pin.residual_col_map.size()) {
                        const uint32_t ridx = pin.residual_col_map[ri.src0_reg];
                        if (ridx < raw.columns.size() && raw.columns[ridx].source_table_id == pin.build_table_id) uses_b = true;
                    }
                }
                if (uses_b) {
                    if (next_reg >= kStageMaxRegs) return FailBuild(error_out, "StageIR SSA budget exceeded");
                    step.cand_rid_reg = next_reg++; bind_table_gather(pin.build_table_id, step.cand_rid_reg);
                }
            }
            raw.probes.push_back(step);
            if (pin.residual_prog) {
                uint8_t rreg = kStageNoReg; int32_t rdt = -1;
                if (!AppendBytecodeProgramToSSA(*pin.residual_prog, resolved_cols, pin.residual_col_map, true, raw, next_reg, rreg, rdt, error_out, &mark_reg_by_ridx, &is_mark_ridx)) return false;
                if (rdt != TENZZA_DTYPE_BOOL) return FailBuild(error_out, "probe residual_prog must output BOOL");
                raw.probes.back().residual_pred_reg = rreg;
            }
            if (pin.kind == StageProbeKind::MARK) {
                if (const uint32_t mr = pspec->mark_col_resolved_idx[pi]; mr < mark_reg_by_ridx.size())
                    mark_reg_by_ridx[mr] = step.out_build_rid_reg;
            }
        }
    }
    if (spec.filter_prog) {
        uint8_t pred_reg = kStageNoReg; int32_t pred_dt = -1;
        if (!AppendBytecodeProgramToSSA(*spec.filter_prog, resolved_cols, spec.filter_col_map, true, raw, next_reg, pred_reg, pred_dt, error_out, &mark_reg_by_ridx, &is_mark_ridx)) return false;
        if (pred_dt != TENZZA_DTYPE_BOOL) return FailBuild(error_out, "Agg filter program must output BOOL");
        if (!ExtractWhereFilterClauses(raw, pred_reg, error_out)) return false;
    }
    raw.sink.kind = spec.kind; raw.sink.agg_mode = spec.agg_mode;
    raw.sink.num_keys = static_cast<uint8_t>(spec.num_keys); raw.sink.num_aggs = static_cast<uint8_t>(spec.num_aggs);
    raw.sink.has_global_filter_bitmask = spec.has_global_filter_bitmask ? 1u : 0u; raw.sink.track_overflow_flag = 1u;
    for (uint32_t k = 0u; k < spec.num_keys; ++k) {
        uint8_t kreg = kStageNoReg; int32_t kdt = spec.key_dtypes[k];
        if (spec.key_progs[k]) {
            if (!AppendBytecodeProgramToSSA(*spec.key_progs[k], resolved_cols, spec.key_col_maps[k], true, raw, next_reg, kreg, kdt, error_out, &mark_reg_by_ridx, &is_mark_ridx)) return false;
        } else {
            kdt = (spec.key_is_dict_u32[k] != 0u) ? TENZZA_DTYPE_U32 : kdt;
            if (!emit_col(spec.key_resolved_idx[k], kdt, kreg)) return false;
        }
        raw.sink.key_regs[k] = kreg; raw.sink.key_dtypes[k] = kdt;
        raw.sink.key_is_dict_u32[k] = spec.key_is_dict_u32[k]; raw.sink.key_is_short_str128[k] = spec.key_is_short_str128[k];
    }
    for (uint32_t a = 0u; a < spec.num_aggs; ++a) {
        StageAggItemSpec item{}; item.agg_op = spec.agg_ops[a]; item.out_dtype = spec.agg_out_dtypes[a];
        item.has_filter_mask = spec.agg_has_filter[a]; item.filter_mask_idx = static_cast<uint8_t>(a);
        item.checked_i128 = spec.agg_checked_i128[a]; item.val_transform = TENZZA_AGG_VAL_IDENTITY;
        if (item.agg_op == TENZZA_AGG_OP_COUNT_STAR) { item.has_val = 0u; item.val_reg = kStageNoReg; item.val_dtype = TENZZA_DTYPE_I64; }
        else {
            uint8_t vreg = kStageNoReg; int32_t vdt = spec.agg_val_dtypes[a];
            if (spec.agg_progs[a]) {
                if (!AppendBytecodeProgramToSSA(*spec.agg_progs[a], resolved_cols, spec.agg_col_maps[a], true, raw, next_reg, vreg, vdt, error_out, &mark_reg_by_ridx, &is_mark_ridx)) return false;
            } else {
                const auto &rc = resolved_cols[spec.agg_resolved_idx[a]].col;
                const auto ek = (rc.source_kind == StageSourceKind::INDEXED_GATHER) ? static_cast<StageSourceKind>(rc.gather_target_kind) : rc.source_kind;
                vdt = (ek == StageSourceKind::VARCHAR_DICT_REF || ek == StageSourceKind::VARCHAR_DICT_TRANSIENT) ? TENZZA_DTYPE_U32 : vdt;
                if (!emit_col(spec.agg_resolved_idx[a], vdt, vreg)) return false;
            }
            item.has_val = 1u; item.val_reg = vreg; item.val_dtype = vdt;
        }
        raw.sink.aggs[a] = item;
    }
    return FinalizeBuiltPlan(raw, plan_out, error_out);
}

bool BuildAggStage(const StageAggBuildInput &spec, const std::vector<StageResolvedInput> &resolved_cols,
                   StageBuiltPlan &plan_out, std::string &error_out) {
    return BuildAggStageCommon(spec, nullptr, resolved_cols, plan_out, error_out);
}

bool BuildProbeAggStage(const StageProbeBuildInput &spec, const std::vector<StageResolvedInput> &resolved_cols,
                        StageBuiltPlan &plan_out, std::string &error_out) {
    return BuildAggStageCommon(spec.agg, &spec, resolved_cols, plan_out, error_out);
}

bool BuildTopKStage(const StageTopKBuildInput &spec, const std::vector<StageResolvedInput> &resolved_cols,
                    StageBuiltPlan &plan_out, std::string &error_out) {
    plan_out = StageBuiltPlan{}; error_out.clear();
    if (spec.limit_k == 0u || static_cast<uint64_t>(spec.limit_k) + static_cast<uint64_t>(spec.offset_m) > kStageMaxTopKBound ||
        spec.num_keys == 0u || spec.num_keys > kStageMaxTopKKeys) return FailBuild(error_out, "TOPN_BLOCK bounds exceeded");
    StageIR raw{}; raw.kind = StageKind::TOPN_BLOCK; raw.has_input_filter_bitmask = spec.has_input_filter_bitmask ? 1u : 0u;
    PopulateRawColumns(resolved_cols, raw);
    if (spec.has_sip_bloom) {
        if (spec.sip_resolved_idx >= resolved_cols.size()) return FailBuild(error_out, "TopK SIP bloom resolved index out of range");
        raw.sip_bloom = {1u, static_cast<uint8_t>(spec.sip_has_zonemap ? 1u : 0u), static_cast<uint16_t>(spec.sip_resolved_idx)};
        raw.filters.push_back({static_cast<uint8_t>(StageFilterKind::SIP_BLOOM), 0u, kStageNoReg, kStageNoSlot, 0u, 0u});
    }
    uint8_t next_reg = 0u;
    if (spec.filter_prog) {
        uint8_t pred_reg = kStageNoReg; int32_t pred_dt = -1;
        if (!AppendBytecodeProgramToSSA(*spec.filter_prog, resolved_cols, spec.filter_col_map, false, raw, next_reg, pred_reg, pred_dt, error_out)) return false;
        if (pred_dt != TENZZA_DTYPE_BOOL) return FailBuild(error_out, "TopK filter program must output BOOL");
        if (!ExtractWhereFilterClauses(raw, pred_reg, error_out)) return false;
    }
    raw.sink.kind = StageKind::TOPN_BLOCK; raw.sink.limit_k = spec.limit_k; raw.sink.offset_m = spec.offset_m;
    raw.sink.num_order_keys = static_cast<uint8_t>(spec.num_keys); raw.sink.stable_tiebreak = spec.stable_tiebreak;
    for (uint32_t k = 0u; k < spec.num_keys; ++k) {
        uint8_t kreg = kStageNoReg; int32_t kdt = spec.key_dtypes[k];
        if (spec.key_progs[k]) {
            if (!AppendBytecodeProgramToSSA(*spec.key_progs[k], resolved_cols, spec.key_col_maps[k], false, raw, next_reg, kreg, kdt, error_out)) return false;
        } else {
            if (spec.key_resolved_idx[k] >= resolved_cols.size()) return FailBuild(error_out, "TOPN_BLOCK key resolved index out of range");
            if (next_reg >= kStageMaxRegs || raw.instrs.size() >= kStageMaxInstrs) return FailBuild(error_out, "StageIR SSA budget exceeded");
            StageExprInstr ins{}; ins.opcode = TENZZA_EOP_COLUMN; ins.dst_reg = next_reg++;
            ins.result_dtype = static_cast<uint8_t>(kdt); ins.load_id = static_cast<uint16_t>(spec.key_resolved_idx[k]);
            raw.instrs.push_back(ins); kreg = ins.dst_reg;
        }
        raw.sink.order_keys[k] = {kreg, spec.key_desc[k], spec.key_nulls_first[k], 0u, kdt};
    }
    return FinalizeBuiltPlan(raw, plan_out, error_out);
}

bool BuildRadixScatterStage(const StageRadixScatterBuildInput &spec,
                            const std::vector<StageResolvedInput> &resolved_cols,
                            StageBuiltPlan &plan_out, std::string &error_out) {
    plan_out = StageBuiltPlan{}; error_out.clear();
    if (spec.num_radix_bits == 0u || spec.num_radix_bits > kStageMaxRadixBits ||
        spec.num_hash_keys == 0u || spec.num_hash_keys > kStageMaxKeys) {
        return FailBuild(error_out, "RADIX_SCATTER bounds exceeded");
    }
    StageIR raw{}; raw.kind = StageKind::RADIX_SCATTER;
    raw.has_input_filter_bitmask = spec.has_input_filter_bitmask ? 1u : 0u;
    PopulateRawColumns(resolved_cols, raw);
    uint8_t next_reg = 0u;
    raw.sink.kind = StageKind::RADIX_SCATTER;
    raw.sink.num_radix_bits = static_cast<uint8_t>(spec.num_radix_bits);
    raw.sink.num_hash_keys = static_cast<uint8_t>(spec.num_hash_keys);
    raw.sink.has_global_filter_bitmask = spec.has_input_filter_bitmask ? 1u : 0u;
    for (uint32_t k = 0u; k < spec.num_hash_keys; ++k) {
        if (spec.key_resolved_idx[k] >= resolved_cols.size()) return FailBuild(error_out, "RADIX_SCATTER key index out of range");
        StageExprInstr ins{}; ins.opcode = TENZZA_EOP_COLUMN; ins.dst_reg = next_reg++;
        ins.result_dtype = static_cast<uint8_t>(spec.key_dtypes[k]);
        ins.load_id = static_cast<uint16_t>(spec.key_resolved_idx[k]);
        raw.instrs.push_back(ins);
        raw.sink.hash_key_regs[k] = ins.dst_reg;
    }
    return FinalizeBuiltPlan(raw, plan_out, error_out);
}

} // namespace tenzza::jit
