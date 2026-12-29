.DEFAULT_GOAL := help

VENV ?= $(CURDIR)/.venv
PYTHON ?= $(VENV)/bin/python
CODEGEN_PYTHON ?= $(PYTHON)
PIP ?= $(VENV)/bin/pip
CMAKE ?= $(VENV)/bin/cmake
CTEST ?= $(shell if [ -x "$(VENV)/bin/ctest" ]; then echo "$(VENV)/bin/ctest"; else command -v ctest; fi)
NINJA ?= $(VENV)/bin/ninja
SYS_PYTHON ?= python3

CPU ?= 0
FORCE_PIP ?= 0
REQUIRE_CODEGEN ?= 0

DUCKDB_VERSION ?= v1.3.0
EXTENSION_CI_TOOLS_VERSION ?= v1.3.0
THIRD_PARTY_DIR ?= $(CURDIR)/third_party

BUILD_JOBS ?= $(shell nproc 2>/dev/null || echo 4)
export CMAKE_BUILD_PARALLEL_LEVEL ?= $(BUILD_JOBS)

SQL_DEVICE ?= auto
SQL_SEED ?= $(shell date -u +%Y%m%d)
SQL_OUT ?=
SQL_ARGS ?= --device $(SQL_DEVICE) --suite full --profiles uniform,skew,nulls --rows 257 --seeds 71747 --rounds 24

DB ?=
MODE ?= gpu
DEVICE ?= $(if $(filter duckdb,$(MODE)),cpu,auto)
QUERIES ?= all
CPU_THREADS ?= $(shell nproc 2>/dev/null || echo 4)
REQUIRE_NATIVE ?= $(if $(filter gpu,$(MODE)),1,0)
RESULTS_JSON ?=
CLICKBENCH_SUITE ?= 0

PYTEST_QUICK_TESTS ?= tests/

TENZZA_PREWARM_JIT ?= 0
JIT_SEED_DIR ?= $(CURDIR)/share/tenzza/jit_seed
JIT_PREWARM_ARCH ?= auto
JIT_PREWARM_JOBS ?= 4

.PHONY: help setup build build-release-fatbin build-server prewarm-jit verify-packaging lint 	verify-differential verify-quick verify-full verify-nightly verify-weekly 	verify-gpu-safety verify-general-bank verify-storage-truth 	test bench-clickbench clean

help:
	@printf '%s\n' \
		'TenzzaDB top-level build, verification, and benchmark targets:' \
		'  make setup               Idempotently create/reuse .venv (zero heavy ML deps; installs sqlglot==30.41.0' \
		'                           + editable tenzza CLI) and clone pinned third_party/duckdb ($(DUCKDB_VERSION))' \
		'                           & extension-ci-tools ($(EXTENSION_CI_TOOLS_VERSION)). Options: FORCE_PIP=1' \
		'  make build               Build pure-native engine (engine/), DuckDB extension (extension/, GEN=ninja),' \
		'                           and minimal C++ HTTP server (engine/server/build/tenzza_server).' \
		'                           Options: CUDA_ARCH_LIST=8.9, TENZZA_RELEASE_FATBIN=ON' \
		'  make build-release-fatbin Build multi-SM/multi-GFX release fatbin libtenzza_engine.so (engine/build-fatbin/).' \
		'  make build-server        Build minimal C++ HTTP/1.1 server (engine/server/build/tenzza_server).' \
		'  make prewarm-jit         Build & run offline StageIR seed prewarmer into share/tenzza/jit_seed/<arch>/.' \
		'  make verify-packaging    Verify portable $$ORIGIN RPATH, zero heavy DT_NEEDED, and >=100 tenzza_* exports.' \
		'  make lint                Run anti-hack, ROCm portability, code hygiene, TileLang sync, and static arch invariants.' \
		'                           Options: REQUIRE_CODEGEN=1 CODEGEN_PYTHON=.venv-codegen/bin/python' \
		'  make verify-quick        Tier 1 (~1-2m): core tests/ + runtime arch invariants, smoke differential, plan_fuzz, variants.' \
		'  make verify-full         Tier 2 (~10m): extension ctest, tests/, full 6-profile differential, plan_fuzz,' \
		'                           variants, chaos, generalization, and TPC-H workloads.' \
		'  make verify-nightly      Tier 3 (~30-45m): verify-full + SQLGlot mutations, guided fuzz, 3-way cover, ddmin.' \
		'  make verify-weekly       Tier 4 (~60m): 1M-row multi-thread (1,4,8,16) throughput/physical + 100M perf_gate.' \
		'  make verify-gpu-safety   Run isolated compute-sanitizer (memcheck/synccheck/racecheck) hazard sentinels.' \
		'  make verify-general-bank Run graduated general-workload regression bank (verification/workloads/general_bank/).' \
		'  make verify-storage-truth Run four-store snapshot truth and SIP/empty-string metamorphic suites.' \
		'  make test                Alias for make verify-quick.' \
		'  make bench-clickbench    Run ClickBench verification (DB=<path.duckdb>, CLICKBENCH_SUITE=1, or bounded suite).' \
		'  make clean               Remove engine/build*, engine/server/build, extension/build, and .pytest_cache.'

setup:
	@if [ ! -x "$(PYTHON)" ]; then \
		$(SYS_PYTHON) -m venv "$(VENV)"; \
	fi
	@if [ "$(FORCE_PIP)" = "1" ] || ! $(PYTHON) -c "import duckdb, numpy, pandas, sqlglot, pytest, setuptools; assert duckdb.__version__ == '1.3.0' and sqlglot.__version__ == '30.41.0'" >/dev/null 2>&1 || [ ! -x "$(CMAKE)" ] || [ ! -x "$(NINJA)" ]; then \
		$(PYTHON) -m pip install --upgrade pip && \
		$(PIP) install -r requirements.txt setuptools cmake ninja pytest pyyaml; \
	fi
	$(PIP) install --no-deps --no-build-isolation -e .
	@mkdir -p "$(THIRD_PARTY_DIR)"
	@if [ ! -d "$(THIRD_PARTY_DIR)/duckdb" ]; then \
		git clone --depth 1 --branch "$(DUCKDB_VERSION)" https://github.com/duckdb/duckdb.git "$(THIRD_PARTY_DIR)/duckdb"; \
	fi
	@if [ ! -d "$(THIRD_PARTY_DIR)/extension-ci-tools" ]; then \
		git clone --depth 1 --branch "$(EXTENSION_CI_TOOLS_VERSION)" https://github.com/duckdb/extension-ci-tools.git "$(THIRD_PARTY_DIR)/extension-ci-tools"; \
	fi

build:
	$(MAKE) -C engine PYTHON="$(PYTHON)" CMAKE="$(CMAKE)" NINJA="$(NINJA)"
	env PATH="$(VENV)/bin:$$PATH" CMAKE_BUILD_PARALLEL_LEVEL="$(CMAKE_BUILD_PARALLEL_LEVEL)" GEN=ninja $(MAKE) -C extension
	$(MAKE) build-server
	@if [ "$(TENZZA_PREWARM_JIT)" = "1" ]; then \
		$(MAKE) prewarm-jit; \
	fi

prewarm-jit:
	$(MAKE) -C engine prewarm-jit PYTHON="$(PYTHON)" CMAKE="$(CMAKE)" NINJA="$(NINJA)" JIT_SEED_DIR="$(JIT_SEED_DIR)" JIT_PREWARM_ARCH="$(JIT_PREWARM_ARCH)" JIT_PREWARM_JOBS="$(JIT_PREWARM_JOBS)"

build-release-fatbin:
	$(MAKE) -C engine build-release-fatbin PYTHON="$(PYTHON)" CMAKE="$(CMAKE)" NINJA="$(NINJA)"

build-server:
	env PATH="$(VENV)/bin:$$PATH" $(CMAKE) -S "$(CURDIR)/engine/server" -B "$(CURDIR)/engine/server/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$(NINJA)" -DCMAKE_BUILD_TYPE=Release
	env PATH="$(VENV)/bin:$$PATH" $(CMAKE) --build "$(CURDIR)/engine/server/build" --parallel "$(CMAKE_BUILD_PARALLEL_LEVEL)"
	@if command -v strip >/dev/null 2>&1; then \
		if [ -f "$(CURDIR)/extension/build/release/src/libduckdb.so" ]; then \
			strip --strip-unneeded "$(CURDIR)/extension/build/release/src/libduckdb.so" || true; \
		fi; \
		if [ -f "$(CURDIR)/engine/server/build/tenzza_server" ]; then \
			strip --strip-unneeded "$(CURDIR)/engine/server/build/tenzza_server" || true; \
		fi; \
	fi

verify-packaging:
	$(PYTHON) scripts/build/verify_packaging.py --require-server

lint:
	$(PYTHON) scripts/ci/check_anti_hack.py
	$(PYTHON) scripts/ci/check_rocm_portability.py
	$(PYTHON) scripts/ci/check_code_hygiene.py
	@if [ "$(REQUIRE_CODEGEN)" = "1" ]; then \
		echo "$(CODEGEN_PYTHON) scripts/ci/check_tilelang_codegen.py --verify-codegen"; \
		$(CODEGEN_PYTHON) scripts/ci/check_tilelang_codegen.py --verify-codegen; \
	else \
		echo "$(PYTHON) scripts/ci/check_tilelang_codegen.py"; \
		$(PYTHON) scripts/ci/check_tilelang_codegen.py; \
	fi
	PYTHONPATH=python:. $(PYTHON) -m pytest -q tests/test_arch_invariants.py

verify-differential:
	@dest="$(SQL_OUT)"; test -n "$$dest" || dest=$$(mktemp -d -t tenzza-sql-report.XXXXXXXX); \
	echo "Report directory $$dest"; \
	$(PYTHON) -m verification.differential $(SQL_ARGS) --out "$$dest"

verify-quick:
	PYTHONPATH=python:. $(PYTHON) -m pytest -q $(PYTEST_QUICK_TESTS)
	@case " $(PYTEST_QUICK_TESTS) " in \
		*" tests/ "*|*" tests "*|*" tests/test_arch_runtime_invariants.py "*) ;; \
		*) PYTHONPATH=python:. $(PYTHON) -m pytest -q tests/test_arch_runtime_invariants.py ;; \
	esac
	$(MAKE) verify-differential SQL_ARGS="--device $(SQL_DEVICE) --suite smoke --profiles uniform,nulls --rows 257 --seeds 71747 --rounds 8"
	$(PYTHON) -m verification.plan_fuzz.plan_fuzzer --device $(SQL_DEVICE) --seed 71747 --rows 2048 --queries 8
	$(PYTHON) -m pytest -q verification/variants/

verify-full:
	$(CTEST) --test-dir extension/build/release/extension/tenzza --output-on-failure --no-tests=error
	$(PYTHON) -m pytest -q tests/
	$(PYTHON) -m pytest -q verification/tests/
	$(MAKE) verify-differential SQL_ARGS="--device $(SQL_DEVICE) --suite full --profiles uniform,skew,nulls,empty,wide,nonfinite --rows 257 --seeds $(SQL_SEED) --rounds 24"
	$(PYTHON) -m verification.plan_fuzz.plan_fuzzer --device $(SQL_DEVICE) --seed $(SQL_SEED) --rows 4096 --queries 16
	$(PYTHON) -m verification.plan_fuzz.subplan_equiv --device $(SQL_DEVICE) --seed $(SQL_SEED)
	$(PYTHON) -m pytest -q verification/variants/ verification/chaos/ verification/generalization/ verification/storage/ verification/workloads/tpch/

verify-nightly:
	$(MAKE) verify-full SQL_DEVICE="$(SQL_DEVICE)" SQL_SEED="$(SQL_SEED)"
	$(MAKE) verify-differential SQL_ARGS="--device $(SQL_DEVICE) --suite full --sqlglot --mutations 32 --guided 8 --profiles uniform,skew,nulls --seeds $(SQL_SEED) --cover-strength 3 --budgets 0,256 --reduce 2 --require-coverage"

# NOTE: verify-weekly enables --physical, whose compare_pairs() marks structurally
# identical pairs (e.g. strict vs auto when native succeeds, natural == forced variant,
# fusion auto vs on) as NOT_TRIGGERED; passing --require-coverage here would fail closed
# on runner.py:302 until physical pair expectations distinguish identical-path pairs.
verify-weekly:
	$(MAKE) verify-differential SQL_ARGS="--device $(SQL_DEVICE) --families throughput,targeted --suite fixed --rows 1048576 --threads 1,4,8,16 --budgets 0,256 --physical --repeat 4 --seeds $(SQL_SEED)"
	@if [ -n "$(PERF_GATE_ARGS)" ]; then \
		$(PYTHON) -m verification.perf_gate.gate_check $(PERF_GATE_ARGS); \
	else \
		echo "NOTE: pass PERF_GATE_ARGS='--report-43q ... --report-39q ... --report-random-30q ...' to run 100M gate_check."; \
	fi

verify-gpu-safety:
	$(PYTHON) -m verification.safety.run --device $(SQL_DEVICE)

verify-general-bank:
	$(PYTHON) -m verification.workloads.general_bank.run --device $(SQL_DEVICE)

verify-storage-truth:
	$(PYTHON) -m pytest -q verification/storage/test_four_store_truth.py verification/generalization/test_sip_and_empty_string_metamorphic.py

test: verify-quick

bench-clickbench:
ifneq ($(strip $(DB)),)
	$(PYTHON) verification/workloads/clickbench/verify_clickbench.py \
		--database "$(DB)" \
		--mode "$(MODE)" \
		--device "$(DEVICE)" \
		--queries "$(QUERIES)" \
		--cpu-threads "$(CPU_THREADS)"$(if $(filter 1 true yes,$(REQUIRE_NATIVE)), --require-native)$(if $(strip $(RESULTS_JSON)), --results-json "$(RESULTS_JSON)")
else ifeq ($(CLICKBENCH_SUITE),1)
	cd benchmarks/clickbench && bash ./benchmark.sh
else
	$(PYTHON) -m pytest -q tests/test_clickbench_suite.py
	@printf '%s\n' \
		'Bounded ClickBench suite verification completed.' \
		'For full DuckDB verification, pass DB=<path.duckdb> [MODE=gpu] [DEVICE=auto] [QUERIES=all].' \
		'For the drop-in ClickHouse/ClickBench runner, pass CLICKBENCH_SUITE=1.'
endif

clean:
	rm -rf \
		$(CURDIR)/engine/build \
		$(CURDIR)/engine/build-cxx23 \
		$(CURDIR)/engine/build-fatbin \
		$(CURDIR)/engine/server/build \
		$(CURDIR)/extension/build \
		$(CURDIR)/.pytest_cache
