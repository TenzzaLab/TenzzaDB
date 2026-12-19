.DEFAULT_GOAL := help

VENV ?= $(CURDIR)/.venv
PYTHON ?= $(VENV)/bin/python
PIP ?= $(VENV)/bin/pip
CMAKE ?= $(VENV)/bin/cmake
NINJA ?= $(VENV)/bin/ninja
SYS_PYTHON ?= python3

CPU ?= 0
FORCE_PIP ?= 0
REQUIRE_CODEGEN ?= 0

DUCKDB_VERSION ?= v1.3.0
EXTENSION_CI_TOOLS_VERSION ?= v1.3.0
THIRD_PARTY_DIR ?= $(CURDIR)/third_party

DB ?=
MODE ?= tqex-gpu
DEVICE ?= $(if $(filter duckdb,$(MODE)),cpu,cuda:0)
QUERIES ?= all
CPU_THREADS ?= 8
REQUIRE_NATIVE ?= $(if $(filter tqex-gpu tqex-hybrid,$(MODE)),1,0)
RESULTS_JSON ?=
CLICKBENCH_SUITE ?= 0

PYTEST_CORE_TESTS := \
	test/test_gpu_sql*.py \
	test/test_documentation.py \
	test/test_cpu_thread_contract.py \
	test/test_native_library_smoke.py \
	test/test_ci_guards.py \
	test/test_ci_workflow.py \
	test/test_sql_cli.py \
	test/test_tenzza_public_api.py \
	test/test_production_hardening.py \
	test/test_random_sql_fuzz.py \
	test/test_clickbench_suite.py \
	test_workloads/tpch/test_tpch_harness.py

.PHONY: verify-gpu-sql help setup build build-release-fatbin build-server verify-packaging test lint bench-clickbench clean

help:
	@printf '%s\n' \
		'TQEX top-level build, verification, and benchmark targets:' \
		'  make verify-gpu-sql   Run generated SQL coverage (SQL_ARGS overrides the default profile).' \
		'  make setup            Idempotently create/reuse .venv, install deps + editable tqex CLI,' \
		'                        and clone pinned third_party/duckdb ($(DUCKDB_VERSION)) & extension-ci-tools ($(EXTENSION_CI_TOOLS_VERSION)).' \
		'                        Options: CPU=1 (CPU-only PyTorch wheel), FORCE_PIP=1 (force pip reinstall)' \
		'  make build            Build native GPU/CPU library (native/), DuckDB extension (duckdb_extension/), and C++ HTTP server.' \
		'                        Options: CUDA_ARCH_LIST=8.0 (override GPU SM detection), GEN=ninja, TQEX_RELEASE_FATBIN=ON' \
		'  make build-release-fatbin Build multi-SM/multi-GFX release fatbin libtqex_rocm_fast.so (native/build-fatbin/).' \
		'  make build-server     Build the C++ HTTP/1.1 server (native/server/build/tenzza_http_server).' \
		'  make verify-packaging Verify portable $$ORIGIN RPATH, zero-LibTorch isolation, and exported C ABI symbols.' \
		'  make lint             Run anti-hack, ROCm portability, and TileLang codegen sync guards.' \
		'                        Options: REQUIRE_CODEGEN=1 (fail if tilelang is not installed)' \
		'  make test             Run native C ABI tests and core Python contract/fuzz/ClickBench/TPC-H suites.' \
		'  make bench-clickbench Run bounded ClickBench suite verification, or full DB/official suite.' \
		'                        Options: DB=<path.duckdb> MODE=tqex-gpu DEVICE=cuda:0 QUERIES=all' \
		'                                 CLICKBENCH_SUITE=1 (invoke benchmarks/clickbench/benchmark.sh)' \
		'  make clean            Remove build artifacts (native/build*, native/server/build, duckdb_extension/build, .pytest_cache)' \
		'                        without touching .venv/, third_party/, website/, or datasets.'

setup:
	@if [ ! -x "$(PYTHON)" ]; then \
		$(SYS_PYTHON) -m venv "$(VENV)"; \
	fi
ifeq ($(CPU),1)
	@if [ "$(FORCE_PIP)" = "1" ] || ! $(PYTHON) -c "import duckdb, numpy, pandas, pytest, setuptools, torch; assert duckdb.__version__ == '1.3.0' and torch.version.cuda is None and torch.version.hip is None" >/dev/null 2>&1 || [ ! -x "$(CMAKE)" ] || [ ! -x "$(NINJA)" ]; then \
		$(PYTHON) -m pip install --upgrade pip && \
		$(PIP) install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 && \
		$(PIP) install duckdb==1.3.0 numpy==1.26.4 pandas==2.3.3 setuptools cmake ninja pytest; \
	fi
else
	@if [ "$(FORCE_PIP)" = "1" ] || ! $(PYTHON) -c "import duckdb, numpy, pandas, pytest, setuptools, torch; assert duckdb.__version__ == '1.3.0'" >/dev/null 2>&1 || [ ! -x "$(CMAKE)" ] || [ ! -x "$(NINJA)" ]; then \
		$(PYTHON) -m pip install --upgrade pip && \
		$(PIP) install -r requirements.txt setuptools cmake ninja pytest; \
	fi
endif
	$(PIP) install --no-deps --no-build-isolation -e .
	@mkdir -p "$(THIRD_PARTY_DIR)"
	@if [ ! -d "$(THIRD_PARTY_DIR)/duckdb" ]; then \
		git clone --depth 1 --branch "$(DUCKDB_VERSION)" https://github.com/duckdb/duckdb.git "$(THIRD_PARTY_DIR)/duckdb"; \
	fi
	@if [ ! -d "$(THIRD_PARTY_DIR)/extension-ci-tools" ]; then \
		git clone --depth 1 --branch "$(EXTENSION_CI_TOOLS_VERSION)" https://github.com/duckdb/extension-ci-tools.git "$(THIRD_PARTY_DIR)/extension-ci-tools"; \
	fi

BUILD_JOBS ?= $(shell nproc 2>/dev/null || echo 8)
export CMAKE_BUILD_PARALLEL_LEVEL ?= $(BUILD_JOBS)

build:
	$(MAKE) -C native PYTHON="$(PYTHON)" CMAKE="$(CMAKE)" NINJA="$(NINJA)"
	env PATH="$(VENV)/bin:$$PATH" CMAKE_BUILD_PARALLEL_LEVEL="$(CMAKE_BUILD_PARALLEL_LEVEL)" $(MAKE) -C duckdb_extension
	$(MAKE) build-server

build-release-fatbin:
	$(MAKE) -C native build-release-fatbin PYTHON="$(PYTHON)" CMAKE="$(CMAKE)" NINJA="$(NINJA)"

verify-packaging:
	$(PYTHON) scripts/build/verify_packaging.py --require-server

build-server:
	env PATH="$(VENV)/bin:$$PATH" $(CMAKE) -S "$(CURDIR)/native/server" -B "$(CURDIR)/native/server/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$(NINJA)" -DCMAKE_BUILD_TYPE=Release
	env PATH="$(VENV)/bin:$$PATH" $(CMAKE) --build "$(CURDIR)/native/server/build" --parallel "$(CMAKE_BUILD_PARALLEL_LEVEL)"
	@if command -v strip >/dev/null 2>&1; then \
		if [ -f "$(CURDIR)/duckdb_extension/build/release/src/libduckdb.so" ]; then \
			strip --strip-unneeded "$(CURDIR)/duckdb_extension/build/release/src/libduckdb.so" || true; \
		fi; \
		if [ -f "$(CURDIR)/native/server/build/tenzza_http_server" ]; then \
			strip --strip-unneeded "$(CURDIR)/native/server/build/tenzza_http_server" || true; \
		fi; \
	fi

lint:
	$(PYTHON) scripts/ci/check_anti_hack.py
	$(PYTHON) scripts/ci/check_rocm_portability.py
	@if [ "$(REQUIRE_CODEGEN)" = "1" ] || $(PYTHON) -c "import tilelang" >/dev/null 2>&1; then \
		echo "$(PYTHON) scripts/ci/check_tilelang_codegen.py --verify-codegen"; \
		$(PYTHON) scripts/ci/check_tilelang_codegen.py --verify-codegen; \
	else \
		echo "$(PYTHON) scripts/ci/check_tilelang_codegen.py"; \
		$(PYTHON) scripts/ci/check_tilelang_codegen.py; \
	fi

SQL_DEVICE ?= cuda:0
SQL_SEED ?= $(shell date -u +%Y%m%d)
.PHONY: verify-sql-nightly verify-sql-weekly
verify-sql-nightly:
	$(MAKE) verify-gpu-sql SQL_ARGS="--device $(SQL_DEVICE) --suite full --sqlglot --mutations 32 --guided 8 --profiles uniform,skew,nulls --seeds $(SQL_SEED) --cover-strength 3 --budgets 0,256 --reduce 2"

verify-sql-weekly:
	$(MAKE) verify-gpu-sql SQL_ARGS="--device $(SQL_DEVICE) --families throughput,targeted --suite fixed --rows 1048576 --threads 1,2,4,8 --budgets 0,256 --physical --repeat 4 --seeds $(SQL_SEED)"

SQL_ARGS ?= --suite full --profiles uniform,skew,nulls --rows 257 --seeds 71747 --rounds 24

verify-gpu-sql:
	@dest="$(SQL_OUT)"; test -n "$$dest" || dest=$$(mktemp -d -t tqex-sql-report.XXXXXXXX); \
	echo "Report directory $$dest"; \
	$(PYTHON) -m verification.gpu_sql $(SQL_ARGS) --out "$$dest"

test:
	$(MAKE) -C native test PYTHON="$(PYTHON)" CMAKE="$(CMAKE)" NINJA="$(NINJA)"
	$(PYTHON) -m pytest -q $(PYTEST_CORE_TESTS)

bench-clickbench:
ifneq ($(strip $(DB)),)
	$(PYTHON) test_workloads/clickbench/verify_clickbench.py \
		--database "$(DB)" \
		--mode "$(MODE)" \
		--device "$(DEVICE)" \
		--queries "$(QUERIES)" \
		--cpu-threads "$(CPU_THREADS)"$(if $(filter 1 true yes,$(REQUIRE_NATIVE)), --require-native)$(if $(strip $(RESULTS_JSON)), --results-json "$(RESULTS_JSON)")
else ifeq ($(CLICKBENCH_SUITE),1)
	cd benchmarks/clickbench && bash ./benchmark.sh
else
	$(PYTHON) -m pytest -q test/test_clickbench_suite.py
	@printf '%s\n' \
		'Bounded ClickBench suite verification completed.' \
		'For full DuckDB verification, pass DB=<path.duckdb> [MODE=tqex-gpu] [DEVICE=cuda:0] [QUERIES=all].' \
		'For the drop-in ClickHouse/ClickBench runner, pass CLICKBENCH_SUITE=1.'
endif

clean:
	rm -rf \
		$(CURDIR)/native/build \
		$(CURDIR)/native/build-cxx23 \
		$(CURDIR)/native/server/build \
		$(CURDIR)/duckdb_extension/build \
		$(CURDIR)/.pytest_cache
