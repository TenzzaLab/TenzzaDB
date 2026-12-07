// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(_WIN32)
#define TQEX_EXACT_CODE_DOMAIN_C_API __declspec(dllexport)
#else
#define TQEX_EXACT_CODE_DOMAIN_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Producer-only authority for an exact ascending dictionary-code tensor pair.
// No public constructor accepts codes, cardinality, or host-provided metadata.
// The handle retains the producer's values/validity and dictionary scope. It
// owns no additional tensor payload and is intended for one execution only.
typedef struct tqex_exact_code_domain tqex_exact_code_domain;

TQEX_EXACT_CODE_DOMAIN_C_API void
tqex_exact_code_domain_destroy(tqex_exact_code_domain *domain);

#ifdef __cplusplus
}
#endif
