# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for the decomposed C ABI bridge translation units.

set(TQEX_C_ABI_BRIDGE_SOURCES
  src/runtime/c_abi_bridge.cpp
  src/runtime/c_abi_bridge_fast.cpp
  src/runtime/c_abi_bridge_libtorch.cpp
  src/runtime/c_abi_bridge_agg.cpp
  src/runtime/c_abi_bridge_agg_b.cpp
  src/runtime/c_abi_bridge_agg_c.cpp
  src/runtime/c_abi_bridge_join.cpp
  src/runtime/c_abi_bridge_string.cpp
  src/runtime/c_abi_bridge_expr.cpp
)
list(APPEND EXTENSION_SOURCES ${TQEX_C_ABI_BRIDGE_SOURCES})
