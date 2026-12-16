REPO_ROOT := $(abspath $(CURDIR)/..)
PYTHON ?= $(REPO_ROOT)/.venv/bin/python
CMAKE ?= $(REPO_ROOT)/.venv/bin/cmake
NINJA ?= $(REPO_ROOT)/.venv/bin/ninja
ifeq ($(origin CUDA_ARCH_LIST),undefined)
CUDA_ARCH_LIST := $(strip $(shell $(PYTHON) -c "import torch; print('%d.%d' % torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else ''" 2>/dev/null))
ifeq ($(CUDA_ARCH_LIST),)
CUDA_ARCH_LIST := $(strip $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '\r'))
endif
endif
TQEX_CXX_STANDARD ?= 20
TQEX_RELEASE_FATBIN ?= OFF
TORCH_CONFIG := $(shell $(PYTHON) -c 'import sys,torch; print(torch.utils.cmake_prefix_path, "ON" if sys.platform == "linux" and (torch.version.hip or torch.version.cuda) else "OFF", "CUDA" if torch.version.cuda else ("HIP" if torch.version.hip else "CPU"))')
TORCH_CMAKE_PREFIX := $(firstword $(TORCH_CONFIG))
TORCH_GPU_DEFAULT := $(word 2,$(TORCH_CONFIG))
TORCH_GPU_BACKEND := $(word 3,$(TORCH_CONFIG))
TQEX_ROCM_STRING_KERNELS ?= $(if $(filter ON,$(TORCH_GPU_DEFAULT)),ON,)
ROCM_OPTION := $(if $(TQEX_ROCM_STRING_KERNELS),-DTQEX_ROCM_STRING_KERNELS:BOOL=$(TQEX_ROCM_STRING_KERNELS))
ifeq ($(TORCH_GPU_BACKEND),CUDA)
CUDA_HOME ?= $(if $(wildcard /usr/local/cuda/bin/nvcc),/usr/local/cuda,)
ifneq ($(strip $(CUDA_HOME)),)
ifneq ($(wildcard $(CUDA_HOME)/bin/nvcc),)
CUDA_ENV := CUDA_HOME="$(CUDA_HOME)" CUDA_PATH="$(CUDA_HOME)" PATH="$(CUDA_HOME)/bin:$$PATH"
CUDA_CMAKE_OPTIONS := -DCMAKE_CUDA_COMPILER=$(CUDA_HOME)/bin/nvcc -DCUDAToolkit_ROOT=$(CUDA_HOME) -DCUDA_TOOLKIT_ROOT_DIR=$(CUDA_HOME)
endif
endif
endif
BUILD_NINJA := $(CURDIR)/build/build.ninja
CANARY_BUILD_DIR := $(CURDIR)/build-cxx23
FATBIN_BUILD_DIR := $(CURDIR)/build-fatbin
BUILD_JOBS := $(if $(strip $(CMAKE_BUILD_PARALLEL_LEVEL)),$(CMAKE_BUILD_PARALLEL_LEVEL),$(shell nproc 2>/dev/null || echo 8))

.PHONY: all configure build build-release-fatbin test canary-cxx23

all: build

configure: $(BUILD_NINJA)
ifneq ($(ROCM_OPTION),)
	@if ! grep -Fxq 'TQEX_ROCM_STRING_KERNELS:BOOL=$(TQEX_ROCM_STRING_KERNELS)' build/CMakeCache.txt || \
	    { test '$(TQEX_ROCM_STRING_KERNELS)' = ON && ! test -f build/libtqex_rocm_fast.so; }; then \
	    $(CUDA_ENV) TORCH_CUDA_ARCH_LIST="$(CUDA_ARCH_LIST)" $(CMAKE) -S . -B build $(CUDA_CMAKE_OPTIONS) $(ROCM_OPTION); \
	fi
endif
	@# An OFF build must not discover a sibling left behind by a previous ON build.
	@if grep -Fxq 'TQEX_ROCM_STRING_KERNELS:BOOL=OFF' build/CMakeCache.txt && test -e build/libtqex_rocm_fast.so; then \
	    mv build/libtqex_rocm_fast.so "$$(mktemp -d build/disabled-fast.XXXXXX)/"; \
	fi

$(BUILD_NINJA): CMakeLists.txt cmake/gpu_sources.cmake
	$(CUDA_ENV) TORCH_CUDA_ARCH_LIST="$(CUDA_ARCH_LIST)" $(CMAKE) -S $(CURDIR) -B $(CURDIR)/build -G Ninja \
		-DCMAKE_MAKE_PROGRAM=$(NINJA) \
		-DCMAKE_CXX_COMPILER=/usr/bin/c++ \
		-DCMAKE_PREFIX_PATH=$(TORCH_CMAKE_PREFIX) \
		$(CUDA_CMAKE_OPTIONS) \
		$(ROCM_OPTION) \
		-DTQEX_CXX_STANDARD=$(TQEX_CXX_STANDARD) \
		-DTQEX_RELEASE_FATBIN=$(TQEX_RELEASE_FATBIN) \
		-DCMAKE_BUILD_TYPE=Release

build: configure
	$(CMAKE) --build $(CURDIR)/build --config Release --parallel $(BUILD_JOBS)

build-release-fatbin:
	$(CUDA_ENV) $(CMAKE) -S $(CURDIR) -B $(FATBIN_BUILD_DIR) -G Ninja \
		-DCMAKE_MAKE_PROGRAM=$(NINJA) \
		-DCMAKE_CXX_COMPILER=/usr/bin/c++ \
		-DCMAKE_PREFIX_PATH=$(TORCH_CMAKE_PREFIX) \
		$(CUDA_CMAKE_OPTIONS) \
		$(ROCM_OPTION) \
		-DTQEX_CXX_STANDARD=$(TQEX_CXX_STANDARD) \
		-DTQEX_RELEASE_FATBIN=ON \
		-DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build $(FATBIN_BUILD_DIR) --target tqex_rocm_fast --config Release --parallel $(BUILD_JOBS)

test: build
	cd $(REPO_ROOT) && TQEX_TEST_LIBTORCH_REQUIRED=1 $(PYTHON) -m unittest -v \
		test_workloads.clickbench.test_libtorch_decimal_c_api \
		test_workloads.clickbench.test_libtorch_dense_dictionary_grouped_window_c_api \
		test_workloads.clickbench.test_libtorch_dictionary_count_once_c_api \
		test_workloads.clickbench.test_libtorch_filter_c_api \
		test_workloads.clickbench.test_libtorch_expression_c_api \
		test_workloads.clickbench.test_libtorch_fused_expression_c_api \
		test_workloads.clickbench.test_libtorch_grouped_aggregate_c_api \
		test_workloads.clickbench.test_libtorch_grouped_topn_pipeline_c_api \
		test_workloads.clickbench.test_libtorch_dense_dictionary_grouped_distinct_c_api \
		test_workloads.clickbench.test_libtorch_hash_join_c_api \
		test_workloads.clickbench.test_libtorch_sort_c_api \
		test_workloads.clickbench.test_libtorch_string_c_api \
		test_workloads.clickbench.test_libtorch_string_case_c_api \
		test_workloads.clickbench.test_libtorch_string_case_dictionary_c_api \
		test_workloads.clickbench.test_libtorch_string_distinct_c_api \
		test_workloads.clickbench.test_libtorch_string_dictionary_c_api \
		test_workloads.clickbench.test_libtorch_string_transform_c_api \
		test_workloads.clickbench.test_libtorch_c_api \
		test_workloads.clickbench.test_libtorch_batch_c_api \
		test_workloads.clickbench.test_libtorch_aggregate_c_api \
		test_workloads.clickbench.test_libtorch_linear_aggregate_c_api \
		test_workloads.clickbench.test_libtorch_multi_key_count_once_c_api \
		test_workloads.clickbench.test_libtorch_grouped_window_c_api \
		test_workloads.clickbench.test_libtorch_small_grouped_window_c_api \
		test_workloads.clickbench.test_libtorch_numeric_pair_count_window_c_api \
		test_workloads.clickbench.test_libtorch_numeric_order_rank_c_api \
		test_workloads.clickbench.test_libtorch_row_topn_pipeline_c_api \
		test_workloads.clickbench.test_libtorch_filter_graph_c_api \
		test_workloads.clickbench.test_libtorch_temporal_count_once_c_api \
		test_workloads.clickbench.test_libtorch_prepared_temporal_count_window_c_api
	cd $(REPO_ROOT) && TQEX_TEST_LIBTORCH_REQUIRED=1 $(PYTHON) -m pytest -q \
		test/test_native_library_smoke.py \
		test_workloads/clickbench/test_libtorch_grouped_topn_v2_c_api.py \
		test_workloads/clickbench/test_libtorch_prepared_count_window_c_api.py \
		test_workloads/clickbench/test_libtorch_prepared_multi_count_window_c_api.py \
		test_workloads/clickbench/test_libtorch_prepared_multi_distinct_window_c_api.py \
		test_workloads/clickbench/test_libtorch_prepared_avg_window_c_api.py \
		test_workloads/clickbench/test_libtorch_prepared_ungrouped_aggregate_c_api.py

canary-cxx23:
	$(CUDA_ENV) TORCH_CUDA_ARCH_LIST="$(CUDA_ARCH_LIST)" $(CMAKE) -S $(CURDIR) -B $(CANARY_BUILD_DIR) -G Ninja \
		-DCMAKE_MAKE_PROGRAM=$(NINJA) \
		-DCMAKE_CXX_COMPILER=/usr/bin/c++ \
		-DCMAKE_PREFIX_PATH=$(TORCH_CMAKE_PREFIX) \
		$(CUDA_CMAKE_OPTIONS) \
		-DTQEX_CXX_STANDARD=23 \
		-DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build $(CANARY_BUILD_DIR) --config Release --parallel $(BUILD_JOBS)
