# SPDX-License-Identifier: Apache-2.0
"""Deterministic enumeration independent of test order and process count."""
from __future__ import annotations

from dataclasses import asdict
from importlib import import_module
import hashlib
import random
import re

from .model import Case

FAMILIES = ("type_matrix", "joins", "aggregates", "windows", "expressions", "metamorphic", "pipelines",
            "numeric", "covering", "targeted", "variance", "adversarial")
FIXED_ONLY = ("throughput", "variance")
OPTIONAL = ("open_source", "throughput")
SUITES = ("fixed", "smoke", "full", "random")


def enumerate_cases(seed: int, suite: str, rounds: int, families=FAMILIES, only: str = ""):
    if suite not in SUITES or rounds < 0:
        raise ValueError((suite, rounds))
    seen = set()
    for family in families:
        if family not in FAMILIES + OPTIONAL:
            raise ValueError(f"Unknown generator {family!r}")
        module = import_module("." + family, __package__)
        if family == "open_source" and not module.probe()["available"]:
            raise RuntimeError(module.probe()["reason"])
        batches = []
        if suite != "random":
            panel = module.exhaustive if suite == "full" and family in ("type_matrix", "covering") else module.fixed
            batches.append(("fixed", panel()))
        if suite != "fixed" and family not in FIXED_ONLY:
            for i in range(rounds):
                rng = random.Random(f"gpu-sql/query/v1/{family}/{seed}/{i}")
                batches.append((f"r{i:05d}", module.generate(rng, i)))
        for group, batch in batches:
            for j, c in enumerate(batch):
                if not isinstance(c, Case) or not c.name or not c.sql.strip():
                    raise ValueError(f"Invalid case {family}/{group}/{j}")
                uid = f"{family}.{group}.{j:04d}.{c.name}"
                if uid in seen:
                    raise ValueError(f"Duplicate {uid}")
                seen.add(uid)
                if only and not re.search(only, uid):
                    continue
                yield {"id": uid, "family": family, "group": group,
                       "sql_sha": hashlib.sha256(c.sql.encode()).hexdigest(), **asdict(c)}
