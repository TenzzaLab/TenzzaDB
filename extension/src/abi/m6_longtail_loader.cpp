#include "abi/m6_longtail_loader.hpp"
#include "abi/engine_loader.hpp"

#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {
namespace {

#ifndef _WIN32
template <typename Function>
void Resolve(void *handle, const char *name, Function &target) {
    target = reinterpret_cast<Function>(dlsym(handle, name));
}
#endif

M6LongTailApi LoadLongTailApi() {
    M6LongTailApi api = {};
#ifndef _WIN32
    const auto candidates = BuildEngineLibraryCandidates(
        reinterpret_cast<const void *>(&GetM6LongTailApi), true);
    for (const auto &path : candidates) {
        void *handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!handle) {
            continue;
        }
        Resolve(handle, "tenzza_expr_eval_json", api.eval_json);
        Resolve(handle, "tenzza_expr_eval_tzdb_zone", api.eval_tzdb_zone);
        Resolve(handle, "tenzza_vector_distance_eval", api.vector_distance_eval);
        Resolve(handle, "tenzza_vector_topk_eval", api.vector_topk_eval);
        Resolve(handle, "tenzza_vector_ivfpq_build", api.vector_ivfpq_build);
        Resolve(handle, "tenzza_vector_ivfpq_search", api.vector_ivfpq_search);
        Resolve(handle, "tenzza_vector_ivfpq_destroy", api.vector_ivfpq_destroy);
        break;
    }
#endif
    return api;
}

}

const M6LongTailApi &GetM6LongTailApi() {
    static const M6LongTailApi api = LoadLongTailApi();
    return api;
}

}
}
