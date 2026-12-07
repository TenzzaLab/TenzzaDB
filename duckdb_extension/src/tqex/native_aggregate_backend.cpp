// SPDX-License-Identifier: Apache-2.0
// Thin facade for NativeAggregateBackend; modular implementations live under src/runtime/c_abi_bridge*.cpp.
#include "../runtime/c_abi_bridge_internal.hpp"

#include "duckdb/common/dl.hpp"
#include "duckdb/common/string_util.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace duckdb {
namespace tqex {

NativeSelectedVarcharByteBudget::NativeSelectedVarcharByteBudget(
    int64_t byte_limit_p)
    : byte_limit(byte_limit_p), remaining_bytes(byte_limit_p) {
    if (byte_limit_p < 0 || byte_limit_p > MAX_BYTES) {
        throw InvalidInputException(
            "TQEX selected VARCHAR output byte budget must be between 0 and 64 MiB");
    }
}

void NativeSelectedVarcharByteBudget::PreflightAndReserve(
    int64_t byte_count, const string &payload_name) {
    if (byte_count < 0) {
        throw ExecutorException(
            "TQEX selected VARCHAR output byte budget received a negative payload size for " +
            payload_name);
    }
    if (byte_count > remaining_bytes) {
        throw ExecutorException(
            "TQEX selected VARCHAR output exceeds the shared 64 MiB byte budget while exporting " +
            payload_name);
    }
    remaining_bytes -= byte_count;
}

int64_t NativeSelectedVarcharByteBudget::RemainingBytes() const {
    return remaining_bytes;
}

int64_t NativeSelectedVarcharByteBudget::ReservedBytes() const {
    return byte_limit - remaining_bytes;
}

NativeAggregateBackend::NativeAggregateBackend()
    : handle(nullptr), owns_handle(true), batch_row_count(nullptr),
      batch_device_index(nullptr), filter_destroy(nullptr),
      string_dictionary_destroy(nullptr), syms(new CAbiBridgeSymbols()),
      device_index(-1) {
}

NativeAggregateBackend::NativeAggregateBackend(
    void *handle_p, bool owns_handle_p, std::unique_ptr<CAbiBridgeSymbols> syms_p,
    BatchRowCountFunction batch_row_count_p,
    BatchDeviceIndexFunction batch_device_index_p,
    FilterDestroyFunction filter_destroy_p,
    StringDictionaryDestroyFunction string_dictionary_destroy_p,
    int32_t device_index_p, string path_p)
    : handle(handle_p), owns_handle(owns_handle_p),
      batch_row_count(batch_row_count_p), batch_device_index(batch_device_index_p),
      filter_destroy(filter_destroy_p),
      string_dictionary_destroy(string_dictionary_destroy_p),
      syms(syms_p ? std::move(syms_p)
                  : std::unique_ptr<CAbiBridgeSymbols>(new CAbiBridgeSymbols())),
      device_index(device_index_p), path(std::move(path_p)) {
}

NativeAggregateBackend::~NativeAggregateBackend() {
    if (handle && owns_handle) {
        dlclose(handle);
    }
}

shared_ptr<NativeAggregateBackend> NativeAggregateBackend::Open(int32_t device_index,
                                                                string &error) {
    NativeAggregateBackendRequirements requirements;
    requirements.standard_aggregate = true;
    requirements.grouped_aggregate = true;
    requirements.grouped_ordered_topn = true;
    requirements.grouped_string_min = true;
    requirements.group_key = true;
    requirements.string_group_key = true;
    requirements.composite_group_key = true;
    requirements.bounded_composite_group_key = true;
    requirements.representative_payload = true;
    requirements.linear_aggregate = true;
    requirements.decimal_product_sum = true;
    requirements.decimal_affine_product_sum = true;
    requirements.filter = true;
    requirements.expression = true;
    requirements.string_filter = true;
    requirements.string_distinct = true;
    requirements.string_dictionary = true;
    requirements.string_append_bool = true;
    requirements.string_case = true;
    requirements.string_case_dictionary_result = true;
    requirements.string_transform = true;
    requirements.string_transform_dictionary_result = true;
    requirements.hash_join_batch_project = true;
    requirements.persistent_hash_join = true;
    requirements.persistent_hash_join_build_output = true;
    requirements.sort = true;
    requirements.batch_selection_export = true;
    requirements.grouped_topn_pipeline = true;
    return Open(device_index, requirements, error);
}

int32_t NativeAggregateBackend::DeviceIndex() const {
    return device_index;
}

uintptr_t NativeAggregateBackend::ModuleIdentity() const {
    return reinterpret_cast<uintptr_t>(handle);
}

const string &NativeAggregateBackend::Path() const {
    return path;
}

int32_t ResolveNativeAggregateDevice(const string &device_p, string &error) {
    const string device = StringUtil::Lower(device_p);
    if (device == "cpu") {
        return -1;
    }
    if (device == "auto") {
        error = "auto device must be resolved by the whole-query planner";
        return -2;
    }
    if (!StringUtil::StartsWith(device, "cuda:")) {
        error = "tqex_device must be auto, cpu, or cuda:N";
        return -2;
    }
    try {
        const auto parsed = std::stoll(device.substr(5));
        if (parsed < 0 || parsed > NumericLimits<int32_t>::Maximum()) {
            throw std::out_of_range("CUDA device index out of range");
        }
        return NumericCast<int32_t>(parsed);
    } catch (const std::exception &exception) {
        error = "invalid tqex_device '" + device + "': " + exception.what();
        return -2;
    }
}

} // namespace tqex
} // namespace duckdb
