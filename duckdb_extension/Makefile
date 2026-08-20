PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

all: release

EXT_NAME=tqex_planner
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

CORE_EXTENSIONS='json'
DUCKDB_SRCDIR ?= ${PROJ_DIR}../third_party/duckdb

include ${PROJ_DIR}../third_party/extension-ci-tools/makefiles/duckdb_extension.Makefile
