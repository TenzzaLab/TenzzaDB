# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for native GPU primitives, device helpers, and GPU codec dlsym API.
list(
  APPEND
  EXTENSION_SOURCES
  src/abi/primitives_loader.cpp)
