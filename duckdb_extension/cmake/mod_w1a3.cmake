# SPDX-License-Identifier: Apache-2.0
# W1A-3 module: Vortex direct storage adapter and read_vortex() SQL table function.
list(APPEND EXTENSION_SOURCES
    src/storage/vortex_direct_adapter.cpp
    src/storage/vortex_table_function.cpp)
