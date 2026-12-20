# SPDX-License-Identifier: Apache-2.0
"""CPU-only SQL, manifest and evidence contracts for physical execution pairs."""
from __future__ import annotations

from collections import Counter
import ctypes
import hashlib
import json

import duckdb
import pytest

from verification.differential import physical as ph
from verification.differential.compare import digest
from verification.differential.data import build_database
from verification.differential.oracle import answer, one_select


def _profile(name):
    return next(p for p in ph.profiles() if p["name"] == name)


def _row(p, rep=0, client=0, **kwargs):
    """Minimal simulated worker record. Does not load an extension or a GPU."""
    case = next(c for c in ph.fixed() if c.name == p["case"])
    status = ph.telemetry(dict(
        execution_mode="auto" if p["mode"] == "auto" else "gpu", support_code="SUPPORTED",
                expression_fusion_policy=p["settings"].get("tenzza_expression_fusion", "auto"),
        expression_fusion_selected=False, last_plan_json="should not be retained",
    ))
    return dict(dict(case=case.name, sql_sha=hashlib.sha256(case.sql.encode()).hexdigest(),
                     data="fixture-a", observed="exact-answer", rep=rep, client=client,
                     env=p["env"], settings=p["settings"], status=status, host_rows={},
                     result="PASS", native=1, fallback=0, children=0, engine="tenzza",
                     variant=p["env"].get(ph.FORCE, "agg.a4_global_hash"), tier="primitive",
                     count=3, resident_before=0, resident=0, evictions=0), **kwargs)


def _rows(p):
    return [_row(p, r, i) for i in range(p["clients"]) for r in range(p["repeat"])]


def _score(p, rows):
    return ph.score(ph.batches([p])[0], rows)[0]


@pytest.mark.parametrize("profile", ["empty", "singleton", "skew", "wide", "nonfinite"])
def test_physical_sql_is_deterministic_and_exact(tmp_path, profile):
    db = tmp_path / "fixture.db"
    build_database(db, 311, profile, 1025)
    with duckdb.connect(str(db), read_only=True, config={"threads": "4"}) as cpu:
        for case in ph.fixed():
            one_select(cpu, case.sql)
            first = answer(cpu, case.sql)
            assert "error" not in first, (case.name, first)
            for row in first["rows"]:
                for v in row:
                    if type(v) not in (str, int, type(None)):
                        assert len(v) == 2 and v[0] in ("date", "datetime") and isinstance(v[1], str)
            assert digest(first, case.ordered) == digest(answer(cpu, case.sql), case.ordered)
            if profile not in ("empty", "singleton"):
                assert first["rows"], (profile, case.name)


def test_manifest_reuses_queries_and_serializes_for_fresh_processes():
    plans = ph.profiles()
    batches = ph.batches(plans)
    assert batches == json.loads(json.dumps(ph.batches()))
    assert len({p["name"] for p in plans}) == len(plans)
    assert {p["case"] for p in plans} == {c.name for c in ph.fixed()}
    assert min(Counter(p["pair"] for p in plans).values()) >= 2
    assert len(batches) < len(plans)
    assert len({b["name"] for b in batches}) == len(batches)
    assert Counter(p["name"] for p in plans) == Counter(
        p["name"] for b in batches for p in b["profiles"])
    for batch in batches:
        assert set(batch["env"]) <= {ph.SLOTS, ph.FORCE, ph.BUDGET, ph.STORE}
        assert len(batch["cases"]) == len(set(batch["cases"]))
        if batch["clients"] > 1:
            assert len(batch["cases"]) == 1
            assert 4 <= int(batch["env"][ph.SLOTS]) <= 8
        if ph.BUDGET in batch["env"]:
            assert int(batch["env"][ph.BUDGET]) >= 256 << 20
        for p in batch["profiles"]:
            assert all(batch[k] == p[k] for k in ("mode", "env", "settings", "repeat", "clients"))


def test_oracle_parity_does_not_imply_physical_coverage():
    a, b = _profile("grouped_variant_natural"), _profile("grouped_variant_a4_global_hash")
    sa, sb = _score(a, _rows(a)), _score(b, _rows(b))
    assert sa["status"] == sb["status"] == "HIT"
    assert ph.compare_pair(sa, sb)["status"] == "NOT_TRIGGERED"
    c = _profile("grouped_variant_a1_smem_direct")
    sc = _score(c, _rows(c))
    assert ph.compare_pair(sa, sc)["status"] == "HIT"
    assert len(ph.compare_pairs([sa, sb, sc])) == 3
    for change in (dict(sql_sha="different"), dict(data="other"), dict(observed="wrong")):
        assert ph.compare_pair(sa, dict(sc, **change))["failed"]
    assert ph.compare_pairs([sa])[0]["failed"]


@pytest.mark.parametrize("change", [
    dict(result="MISMATCH"), dict(native=0), dict(fallback=1), dict(children=1),
    dict(engine="duckdb"), dict(variant="agg.a4_global_hash"), dict(settings={}),
    dict(env={}), dict(result="NOT_RUN"), dict(status={"execution_mode": "duckdb"}),
])
def test_silent_fallback_and_false_label_are_failures(change):
    p = _profile("grouped_variant_a1_smem_direct")
    assert ph.observe(p, _row(p, **change))["failed"]


def test_expected_declines_do_not_hide_unknown_variants_or_host_oom():
    p = _profile("grouped_variant_a1_smem_direct")
    row = _row(p, result="ERROR", error="NotImplementedException", native=0,
               message="INELIGIBLE_FORCED_VARIANT: agg.a1_smem_direct")
    assert ph.observe(p, row)["status"] == "REJECTED"
    for reason in ("INELIGIBLE_FORCED_VARIANT: other", "UNKNOWN_PHYSICAL_VARIANT", "unrelated"):
        assert ph.observe(p, dict(row, message=reason))["failed"]
    p = _profile("storage_budget_tight")
    row = _row(p, result="ERROR", error="OutOfMemoryException", native=0,
               message="GPU_VRAM_OOM: allocation failed")
    assert ph.observe(p, row)["status"] == "OOM"
    assert ph.observe(p, dict(row, message="Failed to allocate buffer"))["failed"]
    assert ph.observe(p, _row(p))["status"] == "NOT_TRIGGERED"
    assert ph.observe(p, _row(p, evictions=2))["status"] == "HIT"


def test_a_late_oom_is_visible_and_flaky_rejections_fail():
    p = _profile("storage_budget_tight")
    a, b = _rows(p)
    b.update(result="ERROR", error="OutOfMemoryException", native=0,
             message="GPU_VRAM_OOM: allocation failed")
    result = _score(p, [a, b])
    assert result["status"] == "OOM"
    assert result["outcomes"] == {"OOM": 1, "NOT_TRIGGERED": 1}
    p = _profile("grouped_variant_a1_smem_direct")
    a, b = _rows(p)
    b.update(result="ERROR", error="NotImplementedException", native=0,
             message="INELIGIBLE_FORCED_VARIANT: agg.a1_smem_direct")
    assert _score(p, [a, b])["failed"]


def test_complete_repetitions_and_independent_path_evidence_are_required():
    p = _profile("grouped_variant_natural")
    a, b = _rows(p)
    for rows in ([], [a], [a, a], [a, b, b], [a, dict(b, observed="other")],
                 [a, dict(b, sql_sha="different")], [a, dict(b, data=None)]):
        assert _score(p, rows)["failed"]
    assert ph.observe(p, dict(a, variant=None))["status"] == "UNOBSERVABLE"
    assert ph.observe(p, dict(a, count=0))["status"] == "NOT_TRIGGERED"
    assert ph.observe(p, dict(a, host_rows={"sort": 3}))["status"] == "NOT_TRIGGERED"
    auto = _profile("grouped_mode_auto")
    fallback = _row(auto, result="AUTO_FALLBACK", engine="duckdb", native=0, fallback=1)
    assert ph.observe(auto, fallback)["status"] == "AUTO_FALLBACK"


def test_cache_store_and_fusion_need_runtime_signals():
    p = _profile("storage_store_on")
    cold, warm = _rows(p)
    assert "last_plan_json" not in cold["status"]
    assert ph.observe(p, _row(p, resident_before=42, resident=42))["status"] == "NOT_TRIGGERED"
    assert ph.observe(p, _row(p, resident=42))["status"] == "HIT"
    assert ph.observe(p, _row(p, resident=None))["status"] == "UNOBSERVABLE"
    assert _score(p, [dict(cold, resident=42), dict(warm, resident_before=42, resident=84)])["status"] == "HIT"
    assert _score(p, [dict(cold, host_rows={"scalar": 1}, resident=42), dict(warm, resident=84)])["status"] == "NOT_TRIGGERED"

    off = _profile("storage_store_off")
    assert ph.observe(off, _row(off, resident_before=0, resident=0))["status"] == "HIT"
    assert ph.observe(off, _row(off, resident_before=0, resident=42))["status"] == "NOT_TRIGGERED"

    p = _profile("reduce_fusion_on")
    r = _row(p)
    assert ph.observe(p, r)["status"] == "NOT_TRIGGERED"
    r["status"]["expression_fusion_selected"] = True
    assert ph.observe(p, r)["status"] == "UNOBSERVABLE"
    assert ph.observe(p, dict(r, tier="fused"))["status"] == "HIT"

    f_off = _profile("reduce_fusion_off")
    r_off = _row(f_off)
    assert ph.observe(f_off, r_off)["status"] == "HIT"
    assert ph.observe(f_off, _row(f_off, status=r["status"]))["failed"]
    assert ph.observe(f_off, _row(f_off, status={}))["status"] == "UNOBSERVABLE"

    auto = _profile("grouped_mode_auto")
    assert ph.observe(auto, _row(auto, variant=None))["status"] == "UNOBSERVABLE"


def test_pool_requires_measured_concurrency_and_use_of_extra_capacity(tmp_path):
    assert ctypes.sizeof(ph._ArenaStats) == 80
    assert ph.pool_stats(tmp_path / "absent-library") is None

    def sample(slots, peak):
        p = _profile(f"concurrent_pool_{slots}")
        before = dict(total_slots=slots, heavy_slots=slots - max(2, (slots + 1) // 3),
                      max_concurrent_active=0, fast_acquires=0, heavy_acquires=0)
        middle = dict(before, max_concurrent_active=peak, heavy_acquires=5)
        after = dict(before, max_concurrent_active=peak, heavy_acquires=10)
        return _score(p, [dict(r, pool_before=middle if r["rep"] else before,
                               pool_after=after if r["rep"] else middle) for r in _rows(p)])

    assert sample(4, 1)["status"] == "NOT_TRIGGERED"
    assert ph.compare_pair(sample(4, 2), sample(8, 2))["status"] == "NOT_TRIGGERED"
    assert ph.compare_pair(sample(4, 2), sample(8, 4))["status"] == "HIT"
    p = _profile("concurrent_pool_8")
    assert ph.observe(p, _row(p))["status"] == "UNOBSERVABLE"


def test_optional_compute_sanitizer_is_fail_closed(monkeypatch, tmp_path):
    log = tmp_path / "worker.log"
    monkeypatch.setattr(ph.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError):
        ph.sanitizer_prefix("memcheck", log)
    with pytest.raises(ValueError):
        ph.sanitizer_prefix("invalid", log)
    monkeypatch.setattr(ph.shutil, "which", lambda name: "/bin/compute-sanitizer")
    for tool in ph.SANITIZERS:
        argv = ph.sanitizer_prefix(tool, log)
        assert argv[argv.index("--tool") + 1] == tool
        assert int(argv[argv.index("--error-exitcode") + 1]) != 0
    assert ph.sanitizer_result("memcheck", log, 0)["status"] == "UNOBSERVABLE"
    log.write_text("========= ERROR SUMMARY: 0 errors\n", encoding="utf8")
    assert ph.sanitizer_result("memcheck", log, 0)["status"] == "CLEAN"
    assert ph.sanitizer_result("memcheck", log, 86)["failed"]
    with pytest.raises(FileExistsError):
        ph.sanitizer_prefix("memcheck", log)
    log.write_text("========= RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)\n")
    assert ph.sanitizer_result("racecheck", log, 0)["failed"]
