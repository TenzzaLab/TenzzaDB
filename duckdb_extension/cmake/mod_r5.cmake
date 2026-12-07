# SPDX-License-Identifier: Apache-2.0
# Run 5 (Public OSS Launch Kit):
# Explicit GPU VRAM residency pinning SQL functions (`tenzza_pin`, `tenzza_unpin`).

list(APPEND EXTENSION_SOURCES
    src/runtime/tenzza_pin_functions.cpp
)
