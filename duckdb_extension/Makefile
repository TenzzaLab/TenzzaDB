PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

all: release

EXT_NAME=tqex_planner
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

CORE_EXTENSIONS='json'
DUCKDB_SRCDIR ?= ${PROJ_DIR}../third_party/duckdb

# The Python wheel supplies the DuckDB runtime. A private static copy gives
# builtin scalar callbacks a second identity and defeats exact provider checks.
ifeq ($(shell uname -s),Linux)
EXT_FLAGS ?= -DEXTENSION_STATIC_BUILD=OFF
endif

include ${PROJ_DIR}../third_party/extension-ci-tools/makefiles/duckdb_extension.Makefile
