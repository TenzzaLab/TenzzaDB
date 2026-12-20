PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

all: release

EXT_NAME=tenzza
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

CORE_EXTENSIONS=
DUCKDB_SRCDIR ?= ${PROJ_DIR}../third_party/duckdb

# Skip DuckDB's own unittest runner, CLI shell, and SQLite API wrapper while
# keeping libduckdb.so, tenzza.duckdb_extension, tpch.duckdb_extension, and
# all 9 tenzza_*_test CTest targets.
# On Linux, the Python wheel supplies the DuckDB runtime; a private static copy
# gives builtin scalar callbacks a second identity and defeats exact provider checks.
ifeq ($(shell uname -s),Linux)
EXT_FLAGS ?= -DEXTENSION_STATIC_BUILD=OFF -DBUILD_UNITTESTS=FALSE -DBUILD_SHELL=FALSE
else
EXT_FLAGS ?= -DBUILD_UNITTESTS=FALSE -DBUILD_SHELL=FALSE
endif

include ${PROJ_DIR}../third_party/extension-ci-tools/makefiles/duckdb_extension.Makefile
