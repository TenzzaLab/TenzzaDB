REPO_ROOT := $(abspath $(CURDIR)/..)
PYTHON ?= $(REPO_ROOT)/.venv/bin/python
CMAKE ?= $(REPO_ROOT)/.venv/bin/cmake
NINJA ?= $(REPO_ROOT)/.venv/bin/ninja
CUDA_ARCH_LIST ?= 8.9
TORCH_CMAKE_PREFIX := $(shell $(PYTHON) -c 'import torch; print(torch.utils.cmake_prefix_path)')
BUILD_NINJA := $(CURDIR)/build/build.ninja

.PHONY: all configure build test

all: build

configure: $(BUILD_NINJA)

$(BUILD_NINJA): CMakeLists.txt
	TORCH_CUDA_ARCH_LIST=$(CUDA_ARCH_LIST) $(CMAKE) -S $(CURDIR) -B $(CURDIR)/build -G Ninja \
		-DCMAKE_MAKE_PROGRAM=$(NINJA) \
		-DCMAKE_CXX_COMPILER=/usr/bin/c++ \
		-DCMAKE_PREFIX_PATH=$(TORCH_CMAKE_PREFIX) \
		-DCMAKE_BUILD_TYPE=Release

build: configure
	$(CMAKE) --build $(CURDIR)/build --config Release --parallel 2

test: build
	cd $(REPO_ROOT) && TQEX_TEST_LIBTORCH_REQUIRED=1 $(PYTHON) -m unittest -v \
		test_workloads.TPCH.test_libtorch_backend \
		test_workloads.TPCH.test_libtorch_decimal_c_api \
		test_workloads.TPCH.test_libtorch_filter_c_api \
		test_workloads.TPCH.test_libtorch_expression_c_api \
		test_workloads.TPCH.test_libtorch_fused_expression_c_api \
		test_workloads.TPCH.test_libtorch_grouped_aggregate_c_api \
		test_workloads.TPCH.test_libtorch_hash_join_c_api \
		test_workloads.TPCH.test_libtorch_sort_c_api \
		test_workloads.TPCH.test_libtorch_string_c_api \
		test_workloads.TPCH.test_libtorch_string_distinct_c_api \
		test_workloads.TPCH.test_libtorch_c_api \
		test_workloads.TPCH.test_libtorch_batch_c_api \
		test_workloads.TPCH.test_libtorch_aggregate_c_api \
		test_workloads.TPCH.test_libtorch_linear_aggregate_c_api
