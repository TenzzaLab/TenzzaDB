// SPDX-License-Identifier: Apache-2.0
// Lazy runtime bridge for JSON, TZDB zone, and vector/IVF-PQ C ABI symbols
// via the central engine_loader manager (strict -std=c++11).

#include "abi/m6_longtail_loader.hpp"
#include "abi/engine_loader.hpp"

#include <cstring>
#include <mutex>

namespace duckdb {
namespace tenzza {
namespace {

void ResetFailedM6LongTailLoader();

struct M6LongTailLoaderState {
    std::mutex mu;
    bool initialized;
    bool loaded;
    M6LongTailApi table;

    M6LongTailLoaderState() : initialized(false), loaded(false), table() {
        RegisterEngineLoaderResetCallback(&ResetFailedM6LongTailLoader);
    }
};

M6LongTailLoaderState &GetM6LongTailLoaderState() {
    static M6LongTailLoaderState state;
    return state;
}

void ResetFailedM6LongTailLoader() {
    M6LongTailLoaderState &state = GetM6LongTailLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.loaded) {
        state.initialized = false;
    }
}

void LoadLongTailApiLocked(M6LongTailLoaderState &state) {
    state.initialized = true;
    if (ResolveEngineSymbolRaw("tenzza_device_available") == nullptr) {
        return;
    }

    M6LongTailApi tmp;
    std::memset(&tmp, 0, sizeof(tmp));
    tmp.eval_json = ResolveEngineSymbol<decltype(tmp.eval_json)>("tenzza_expr_eval_json");
    tmp.eval_tzdb_zone =
        ResolveEngineSymbol<decltype(tmp.eval_tzdb_zone)>("tenzza_expr_eval_tzdb_zone");
    tmp.vector_distance_eval =
        ResolveEngineSymbol<decltype(tmp.vector_distance_eval)>("tenzza_vector_distance_eval");
    tmp.vector_topk_eval =
        ResolveEngineSymbol<decltype(tmp.vector_topk_eval)>("tenzza_vector_topk_eval");
    tmp.vector_ivfpq_build =
        ResolveEngineSymbol<decltype(tmp.vector_ivfpq_build)>("tenzza_vector_ivfpq_build");
    tmp.vector_ivfpq_search =
        ResolveEngineSymbol<decltype(tmp.vector_ivfpq_search)>("tenzza_vector_ivfpq_search");
    tmp.vector_ivfpq_destroy =
        ResolveEngineSymbol<decltype(tmp.vector_ivfpq_destroy)>("tenzza_vector_ivfpq_destroy");

    state.table = tmp;
    state.loaded = true;
}

} // namespace

const M6LongTailApi &GetM6LongTailApi() {
    static const M6LongTailApi kEmptyTable = {};
    M6LongTailLoaderState &state = GetM6LongTailLoaderState();
    std::lock_guard<std::mutex> guard(state.mu);
    if (!state.initialized) {
        LoadLongTailApiLocked(state);
    }
    return state.loaded ? state.table : kEmptyTable;
}

} // namespace tenzza
} // namespace duckdb
