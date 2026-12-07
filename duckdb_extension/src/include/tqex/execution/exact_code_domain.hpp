// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "duckdb/common/shared_ptr.hpp"
#include "tqex_exact_code_domain_c_api.h"
#include <utility>

namespace duckdb {
namespace tqex {
class NativeAggregateBackend;

// Query-local producer authority, never a resident-cache entry. Native tensor
// aliases are already charged to the live CASE output; no extra tensor payload.
class NativeExactCodeDomain {
public:
    NativeExactCodeDomain(shared_ptr<const NativeAggregateBackend> backend_p,
                         tqex_exact_code_domain *state_p,
                         decltype(&tqex_exact_code_domain_destroy) destroy_p)
        : backend(std::move(backend_p)), state(state_p), destroy(destroy_p) {
    }
    ~NativeExactCodeDomain() {
        if (state) {
            destroy(state);
        }
    }
    NativeExactCodeDomain(const NativeExactCodeDomain &) = delete;
    NativeExactCodeDomain &operator=(const NativeExactCodeDomain &) = delete;

private:
    friend class NativeAggregateBackend;
    shared_ptr<const NativeAggregateBackend> backend;
    tqex_exact_code_domain *state;
    decltype(&tqex_exact_code_domain_destroy) destroy;
};
} // namespace tqex
} // namespace duckdb
