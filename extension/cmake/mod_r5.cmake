# SPDX-License-Identifier: Apache-2.0
# Explicit GPU VRAM residency pinning SQL functions (`tenzza_pin`, `tenzza_unpin`).

list(APPEND EXTENSION_SOURCES
    src/executor/tenzza_pin_functions.cpp
)
