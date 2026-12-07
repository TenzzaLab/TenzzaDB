# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for zero-LibTorch TCR primitives, device helpers, and GPU codec dlsym API.
list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/tcr_primitives_api.cpp)
