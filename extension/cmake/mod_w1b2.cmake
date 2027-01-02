# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for the slim native engine C ABI loader bridge.

set(TENZZA_ENGINE_LOADER_SOURCES
  src/abi/engine_loader.cpp
  src/abi/engine_installer.cpp
  src/abi/embedded_symbol_table.cpp
  src/abi/local_dict_weights_bridge.cpp
)
list(APPEND EXTENSION_SOURCES ${TENZZA_ENGINE_LOADER_SOURCES})
