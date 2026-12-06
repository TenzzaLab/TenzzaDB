REPO_ROOT := $(abspath $(CURDIR)/..)
PYTHON ?= $(REPO_ROOT)/.venv/bin/python
CMAKE ?= $(REPO_ROOT)/.venv/bin/cmake
NINJA ?= $(REPO_ROOT)/.venv/bin/ninja
CUDA_ARCH_LIST ?= 8.9
TQEX_CXX_STANDARD ?= 20
TORCH_CONFIG := $(shell $(PYTHON) -c 'import sys,torch; print(torch.utils.cmake_prefix_path, "ON" if sys.platform == "linux" and (torch.version.hip or torch.version.cuda) else "")')
TORCH_CMAKE_PREFIX := $(firstword $(TORCH_CONFIG))
TQEX_ROCM_STRING_KERNELS ?= $(word 2,$(TORCH_CONFIG))
ROCM_OPTION := $(if $(TQEX_ROCM_STRING_KERNELS),-DTQEX_ROCM_STRING_KERNELS:BOOL=$(TQEX_ROCM_STRING_KERNELS))
BUILD_NINJA := $(CURDIR)/build/build.ninja
CANARY_BUILD_DIR := $(CURDIR)/build-cxx23

.PHONY: all configure build test canary-cxx23

all: build

configure: $(BUILD_NINJA)
ifneq ($(ROCM_OPTION),)
	@if ! grep -Fxq 'TQEX_ROCM_STRING_KERNELS:BOOL=$(TQEX_ROCM_STRING_KERNELS)' build/CMakeCache.txt || \
	    { test '$(TQEX_ROCM_STRING_KERNELS)' = ON && ! test -f build/libtqex_rocm_fast.so; }; then \
	    $(CMAKE) -S . -B build $(ROCM_OPTION); \
	fi
endif
	@# An OFF build must not discover a sibling left behind by a previous ON build.
	@if grep -Fxq 'TQEX_ROCM_STRING_KERNELS:BOOL=OFF' build/CMakeCache.txt && test -e build/libtqex_rocm_fast.so; then \
	    mv build/libtqex_rocm_fast.so "$$(mktemp -d build/disabled-fast.XXXXXX)/"; \
	fi

$(BUILD_NINJA): CMakeLists.txt
	TORCH_CUDA_ARCH_LIST=$(CUDA_ARCH_LIST) $(CMAKE) -S $(CURDIR) -B $(CURDIR)/build -G Ninja \
		-DCMAKE_MAKE_PROGRAM=$(NINJA) \
		-DCMAKE_CXX_COMPILER=/usr/bin/c++ \
		-DCMAKE_PREFIX_PATH=$(TORCH_CMAKE_PREFIX) \
		$(ROCM_OPTION) \
		-DTQEX_CXX_STANDARD=$(TQEX_CXX_STANDARD) \
		-DCMAKE_BUILD_TYPE=Release

build: configure
	$(CMAKE) --build $(CURDIR)/build --config Release --parallel 2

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
	TORCH_CUDA_ARCH_LIST=$(CUDA_ARCH_LIST) $(CMAKE) -S $(CURDIR) -B $(CANARY_BUILD_DIR) -G Ninja \
		-DCMAKE_MAKE_PROGRAM=$(NINJA) \
		-DCMAKE_CXX_COMPILER=/usr/bin/c++ \
		-DCMAKE_PREFIX_PATH=$(TORCH_CMAKE_PREFIX) \
		-DTQEX_CXX_STANDARD=23 \
		-DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build $(CANARY_BUILD_DIR) --config Release --parallel 2
