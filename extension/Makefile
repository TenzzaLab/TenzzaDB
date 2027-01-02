PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

all: release

EXT_NAME=tenzza
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

CORE_EXTENSIONS=
DUCKDB_SRCDIR ?= ${PROJ_DIR}../third_party/duckdb

# Skip DuckDB's own unittest runner, CLI shell, and SQLite API wrapper while
# keeping libduckdb.so, tenzza.duckdb_extension, tpch.duckdb_extension, and
# all 12 tenzza_*_test CTest targets.
# On Linux, build tenzza.duckdb_extension self-contained (EXTENSION_STATIC_BUILD=ON)
# so plain stock DuckDB CLI and Python load it without RTLD_GLOBAL symbol export.
ifeq ($(shell uname -s),Linux)
EXT_FLAGS ?= -DEXTENSION_STATIC_BUILD=ON -DBUILD_UNITTESTS=FALSE -DBUILD_SHELL=FALSE -DTENZZA_BUILD_TESTS=ON
else
EXT_FLAGS ?= -DBUILD_UNITTESTS=FALSE -DBUILD_SHELL=FALSE -DTENZZA_BUILD_TESTS=ON
endif

include ${PROJ_DIR}../third_party/extension-ci-tools/makefiles/duckdb_extension.Makefile
