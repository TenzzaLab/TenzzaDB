#pragma once

#include "tenzza_expr_api.h"
#include "tenzza_setop_api.h"

namespace duckdb {
namespace tenzza {

struct M6LongTailApi {
    decltype(&tenzza_expr_eval_json) eval_json;
    decltype(&tenzza_expr_eval_tzdb_zone) eval_tzdb_zone;
    decltype(&tenzza_vector_distance_eval) vector_distance_eval;
    decltype(&tenzza_vector_topk_eval) vector_topk_eval;
    decltype(&tenzza_vector_ivfpq_build) vector_ivfpq_build;
    decltype(&tenzza_vector_ivfpq_search) vector_ivfpq_search;
    decltype(&tenzza_vector_ivfpq_destroy) vector_ivfpq_destroy;

    bool HasIvfPq() const {
        return vector_ivfpq_build && vector_ivfpq_search && vector_ivfpq_destroy;
    }
};

const M6LongTailApi &GetM6LongTailApi();

}
}
