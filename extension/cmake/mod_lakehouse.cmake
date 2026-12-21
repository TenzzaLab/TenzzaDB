include_directories(${_tenzza_duckdb_root}/third_party/yyjson/include
                    ${_tenzza_duckdb_root}/third_party/miniz)
list(APPEND TENZZA_EXTENSION_SOURCES
    src/storage/iceberg_reader.cpp
    src/storage/parquet_vortex_lakehouse.cpp)
list(APPEND EXTENSION_SOURCES ${TENZZA_EXTENSION_SOURCES})
