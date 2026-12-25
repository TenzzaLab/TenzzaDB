# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for the zero-bounce direct storage GPU resident scan pipeline
# and lazy lakehouse GPU I/O + Parquet inner page decoder C ABI loader.
# ZERO libcufile link dependency (pure dlopen inside libtenzza_engine).

list(
  APPEND
  EXTENSION_SOURCES
  src/abi/lakehouse_gpu_loader.cpp
  src/storage/parquet_gpu_page_decoder.cpp
  src/executor/direct_storage_gpu_resident_scan.cpp)
