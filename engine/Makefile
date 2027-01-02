# SPDX-License-Identifier: Apache-2.0
REPO_ROOT := $(abspath $(CURDIR)/..)
PYTHON ?= $(REPO_ROOT)/.venv/bin/python
CMAKE ?= $(if $(wildcard $(REPO_ROOT)/.venv/bin/cmake),$(REPO_ROOT)/.venv/bin/cmake,cmake)
NINJA ?= $(if $(wildcard $(REPO_ROOT)/.venv/bin/ninja),$(REPO_ROOT)/.venv/bin/ninja,ninja)
CXX ?= c++
CC ?= cc

# Native GPU toolchain detection (zero ML-framework dependency).
CUDA_HOME ?= $(if $(wildcard /usr/local/cuda/bin/nvcc),/usr/local/cuda,)
ROCM_PATH ?= $(if $(wildcard /opt/rocm/bin/hipconfig),/opt/rocm,)
ifeq ($(origin GPU_BACKEND),undefined)
ifeq ($(shell uname -s),Darwin)
GPU_BACKEND := METAL
else ifneq ($(strip $(CUDA_HOME)),)
GPU_BACKEND := CUDA
else ifneq ($(strip $(shell command -v nvcc 2>/dev/null)),)
GPU_BACKEND := CUDA
else ifneq ($(strip $(ROCM_PATH)),)
GPU_BACKEND := HIP
else ifneq ($(strip $(shell command -v hipconfig 2>/dev/null)),)
GPU_BACKEND := HIP
else
GPU_BACKEND := CUDA
endif
endif

ifeq ($(GPU_BACKEND),CUDA)
ifeq ($(origin CUDA_ARCH_LIST),undefined)
CUDA_ARCH_LIST := $(strip $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '\r'))
endif
# Normalize CUDA_ARCH_LIST (e.g. "8.9" -> "89", "8.9,9.0" -> "89;90") for CMake.
CUDA_ARCH_NORMALIZED := $(strip $(shell printf '%s' '$(CUDA_ARCH_LIST)' | sed -E 's/\+PTX//g; s/\.//g; s/[, ]+/;/g; s/;+/;/g; s/^;//; s/;$$//'))
ifneq ($(strip $(CUDA_HOME)),)
ifneq ($(wildcard $(CUDA_HOME)/bin/nvcc),)
CUDA_ENV := CUDA_HOME="$(CUDA_HOME)" CUDA_PATH="$(CUDA_HOME)" PATH="$(CUDA_HOME)/bin:$$PATH"
CUDA_CMAKE_OPTIONS := -DCMAKE_CUDA_COMPILER=$(CUDA_HOME)/bin/nvcc -DCUDAToolkit_ROOT=$(CUDA_HOME) -DCUDA_TOOLKIT_ROOT_DIR=$(CUDA_HOME)
endif
endif
ifneq ($(strip $(CUDA_ARCH_NORMALIZED)),)
CUDA_ARCH_CMAKE_OPTION := -DCMAKE_CUDA_ARCHITECTURES="$(CUDA_ARCH_NORMALIZED)"
endif
GPU_BACKEND_CMAKE_OPTION := -DTENZZA_GPU_BACKEND=CUDA
else ifeq ($(GPU_BACKEND),METAL)
GPU_BACKEND_CMAKE_OPTION := -DTENZZA_GPU_BACKEND=METAL
else
GPU_BACKEND_CMAKE_OPTION := -DTENZZA_GPU_BACKEND=ROCM
endif

TENZZA_CXX_STANDARD ?= 20
TENZZA_RELEASE_FATBIN ?= OFF
BUILD_NINJA := $(CURDIR)/build/build.ninja
CANARY_BUILD_DIR := $(CURDIR)/build-cxx23
FATBIN_BUILD_DIR := $(CURDIR)/build-fatbin
DUCKDB_INCLUDE_DIR := $(REPO_ROOT)/third_party/duckdb/src/include
BUILD_JOBS := $(if $(strip $(CMAKE_BUILD_PARALLEL_LEVEL)),$(CMAKE_BUILD_PARALLEL_LEVEL),$(shell nproc 2>/dev/null || echo 8))
MOD_CMAKES := $(wildcard cmake/mod_*.cmake)
ABI_HEADERS := $(sort $(wildcard include/tenzza_*.h))

JIT_SEED_DIR ?= $(REPO_ROOT)/share/tenzza/jit_seed
JIT_PREWARM_ARCH ?= auto
JIT_PREWARM_JOBS ?= 4

.PHONY: all configure build build-static build-release-fatbin prewarm-jit test canary-cxx23 clean

all: build

configure: $(BUILD_NINJA)

$(BUILD_NINJA): CMakeLists.txt cmake/gpu_sources.cmake $(MOD_CMAKES)
	$(CUDA_ENV) CUDA_ARCH_LIST="$(CUDA_ARCH_LIST)" $(CMAKE) -S $(CURDIR) -B $(CURDIR)/build -G Ninja \
		-DCMAKE_MAKE_PROGRAM=$(NINJA) \
		-DCMAKE_CXX_COMPILER=$(CXX) \
		$(GPU_BACKEND_CMAKE_OPTION) \
		$(CUDA_CMAKE_OPTIONS) \
		$(if $(filter ON,$(TENZZA_RELEASE_FATBIN)),,$(CUDA_ARCH_CMAKE_OPTION)) \
		-DTENZZA_CXX_STANDARD=$(TENZZA_CXX_STANDARD) \
		-DTENZZA_RELEASE_FATBIN=$(TENZZA_RELEASE_FATBIN) \
		-DCMAKE_BUILD_TYPE=Release

build: configure
ifeq ($(GPU_BACKEND),METAL)
	$(CMAKE) --build $(CURDIR)/build --target tenzza_engine --config Release --parallel $(BUILD_JOBS)
	test -f $(CURDIR)/build/libtenzza_engine.dylib
else
	$(CMAKE) --build $(CURDIR)/build --target tenzza_engine tenzza_jit_prewarm --config Release --parallel $(BUILD_JOBS)
endif

build-static: configure
	$(CMAKE) --build $(CURDIR)/build --target tenzza_engine_static --config Release --parallel $(BUILD_JOBS)
	test -f $(CURDIR)/build/libtenzza_engine_static.a

prewarm-jit: configure
ifeq ($(GPU_BACKEND),METAL)
	@echo "Skipping tenzza_jit_prewarm on Metal backend."
else
	$(CMAKE) --build $(CURDIR)/build --target tenzza_jit_prewarm --config Release --parallel $(BUILD_JOBS)
	$(CURDIR)/build/tenzza_jit_prewarm --arch "$(JIT_PREWARM_ARCH)" --out-dir "$(JIT_SEED_DIR)" --jobs "$(JIT_PREWARM_JOBS)"
endif

build-release-fatbin:
	$(CUDA_ENV) $(CMAKE) -S $(CURDIR) -B $(FATBIN_BUILD_DIR) -G Ninja \
		-DCMAKE_MAKE_PROGRAM=$(NINJA) \
		-DCMAKE_CXX_COMPILER=$(CXX) \
		$(GPU_BACKEND_CMAKE_OPTION) \
		$(CUDA_CMAKE_OPTIONS) \
		-DTENZZA_CXX_STANDARD=$(TENZZA_CXX_STANDARD) \
		-DTENZZA_RELEASE_FATBIN=ON \
		-DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build $(FATBIN_BUILD_DIR) --target tenzza_engine --config Release --parallel $(BUILD_JOBS)

test: build
	cd $(REPO_ROOT) && $(PYTHON) -m pytest -q tests/test_gpu_concurrency_pool.py

# Pure host C++23 + C11 strict ABI header & server canary (0 warnings, -Werror).
canary-cxx23:
	@mkdir -p $(CANARY_BUILD_DIR)
	@for hdr in $(ABI_HEADERS); do \
		$(CC) -std=c11 -Wall -Wextra -Werror -Wstrict-prototypes -Wpedantic -I$(CURDIR)/include -x c -fsyntax-only "$$hdr" || exit 1; \
		$(CXX) -std=c++23 -Wall -Wextra -Werror -I$(CURDIR)/include -x c++ -fsyntax-only "$$hdr" || exit 1; \
	done
	$(CXX) -std=c++23 -Wall -Wextra -Werror -I$(CURDIR)/include -c $(CURDIR)/tests/canary_cxx23.cpp -o $(CANARY_BUILD_DIR)/canary_cxx23.o
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -I$(CURDIR)/include -I$(CURDIR) $(CURDIR)/tests/stage_ir_test.cpp $(CURDIR)/expr/jit_codegen/stage_ir.cpp $(CURDIR)/expr/jit_codegen/stage_cache.cpp $(CURDIR)/expr/jit_codegen/jit_disk_cache.cpp $(CURDIR)/expr/jit_codegen/cuda_hip_dialect.cpp $(CURDIR)/expr/jit_codegen/metal_dialect.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_core.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_string_pred.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_probe.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_agg_sink.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_topk_scatter_sink.cpp $(CURDIR)/expr/jit_codegen/stage_emitter.cpp -o $(CANARY_BUILD_DIR)/stage_ir_test -ldl
	$(CANARY_BUILD_DIR)/stage_ir_test
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -I$(CURDIR)/include -I$(CURDIR) $(CURDIR)/tests/stage_sink_test.cpp $(CURDIR)/expr/jit_codegen/stage_ir.cpp $(CURDIR)/expr/jit_codegen/cuda_hip_dialect.cpp $(CURDIR)/expr/jit_codegen/metal_dialect.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_core.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_string_pred.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_probe.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_agg_sink.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_topk_scatter_sink.cpp $(CURDIR)/expr/jit_codegen/stage_emitter.cpp -o $(CANARY_BUILD_DIR)/stage_sink_test
	$(CANARY_BUILD_DIR)/stage_sink_test
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -I$(CURDIR)/include -I$(CURDIR) $(CURDIR)/tests/stage_bricks_op1_test.cpp $(CURDIR)/expr/jit_codegen/stage_ir.cpp $(CURDIR)/expr/jit_codegen/stage_cache.cpp $(CURDIR)/expr/jit_codegen/jit_disk_cache.cpp $(CURDIR)/expr/jit_codegen/rtc_loader.cpp $(CURDIR)/expr/jit_codegen/cuda_hip_dialect.cpp $(CURDIR)/expr/jit_codegen/metal_dialect.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_core.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_string_pred.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_probe.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_agg_sink.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_topk_scatter_sink.cpp $(CURDIR)/expr/jit_codegen/stage_emitter.cpp $(CURDIR)/expr/jit_codegen/stage_runtime.cpp -o $(CANARY_BUILD_DIR)/stage_bricks_op1_test -ldl
	$(CANARY_BUILD_DIR)/stage_bricks_op1_test
	$(CXX) -std=c++20 -O2 -Wall -Wextra -Werror -pthread -I$(CURDIR)/include -I$(CURDIR) $(CURDIR)/tests/stage_probe_test.cpp $(CURDIR)/expr/jit_codegen/stage_ir.cpp $(CURDIR)/expr/jit_codegen/stage_cache.cpp $(CURDIR)/expr/jit_codegen/jit_disk_cache.cpp $(CURDIR)/expr/jit_codegen/rtc_loader.cpp $(CURDIR)/expr/jit_codegen/cuda_hip_dialect.cpp $(CURDIR)/expr/jit_codegen/metal_dialect.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_core.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_string_pred.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_probe.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_agg_sink.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_topk_scatter_sink.cpp $(CURDIR)/expr/jit_codegen/stage_emitter.cpp $(CURDIR)/expr/jit_codegen/stage_runtime.cpp -o $(CANARY_BUILD_DIR)/stage_probe_test -ldl
	$(CANARY_BUILD_DIR)/stage_probe_test
	$(CXX) -std=c++23 -O2 -Wall -Wextra -Werror -pthread -I$(CURDIR)/include -I$(CURDIR) $(CURDIR)/tests/metal_dialect_codegen_test.cpp $(CURDIR)/expr/jit_codegen/stage_ir.cpp $(CURDIR)/expr/jit_codegen/cuda_hip_dialect.cpp $(CURDIR)/expr/jit_codegen/metal_dialect.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_core.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_string_pred.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_probe.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_agg_sink.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_topk_scatter_sink.cpp $(CURDIR)/expr/jit_codegen/stage_emitter.cpp -o $(CANARY_BUILD_DIR)/metal_dialect_codegen_test
	$(CANARY_BUILD_DIR)/metal_dialect_codegen_test
	$(CXX) -std=c++23 -O2 -Wall -Wextra -Werror -pthread -I$(CURDIR)/include -I$(CURDIR) $(CURDIR)/expr/jit_codegen/rtc_loader.cpp $(CURDIR)/expr/jit_codegen/jit_disk_cache.cpp $(CURDIR)/expr/jit_codegen/stage_ir.cpp $(CURDIR)/expr/jit_codegen/cuda_hip_dialect.cpp $(CURDIR)/expr/jit_codegen/metal_dialect.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_core.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_string_pred.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_probe.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_agg_sink.cpp $(CURDIR)/expr/jit_codegen/stage_bricks_topk_scatter_sink.cpp $(CURDIR)/expr/jit_codegen/stage_emitter.cpp $(CURDIR)/expr/jit_codegen/stage_prewarm_catalog.cpp $(CURDIR)/expr/jit_codegen/stage_prewarm.cpp -o $(CANARY_BUILD_DIR)/tenzza_jit_prewarm_cxx23 -ldl
	$(CANARY_BUILD_DIR)/tenzza_jit_prewarm_cxx23 --dry-run
	@if [ -f "$(DUCKDB_INCLUDE_DIR)/duckdb.hpp" ]; then \
		$(CXX) -std=c++23 -Wall -Wextra -Werror -isystem $(DUCKDB_INCLUDE_DIR) -c $(CURDIR)/server/tenzza_server.cpp -o $(CANARY_BUILD_DIR)/tenzza_server.o; \
	else \
		echo "Skipping tenzza_server.cpp C++23 canary (DuckDB headers not found at $(DUCKDB_INCLUDE_DIR))"; \
	fi

clean:
	rm -rf $(CURDIR)/build $(CANARY_BUILD_DIR) $(FATBIN_BUILD_DIR)
