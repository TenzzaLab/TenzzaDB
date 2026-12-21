#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TileLang AOT codegen synchronization guard for TenzzaDB.

Two modes:
1. Default / CPU CI mode (ZERO ``tilelang`` import at module load or runtime):
   - AST-parses ``ALL_KERNELS`` in both fused_ops.py and vector_ops.py.
   - Validates exact 1-to-1 kernel name parity, ``kSmem_<name>`` value parity,
     parameter signature parity, cross-backend signature parity, and
     auto-generated banners across each bundle's header and CUDA/HIP sources.
2. ``--verify-codegen`` mode:
   - Requires ``tilelang`` (exits with code 2 and a clear stderr message if
     unavailable; never skips silently).
   - Runs ``engine/tilelang/generate_kernels.py`` in an isolated temporary
     directory and asserts byte-exact equality against all six committed
     generated files.
"""

from __future__ import annotations

import argparse
import ast
import difflib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import os
from typing import Sequence

BUNDLES = (
    ("engine/tilelang/fused_ops.py", "engine/tilelang/generated_kernels"),
    ("engine/tilelang/vector_ops.py", "engine/tilelang/generated_vector_kernels"),
)
GEN_REL = "engine/tilelang/generate_kernels.py"
RT_REL = "engine/tilelang/tl_runtime.hpp"

_KSMEM_RE = re.compile(
    r"^\s*constexpr\s+size_t\s+kSmem_([A-Za-z0-9_]+)\s*=\s*(\d+)\s*;\s*$",
    re.MULTILINE,
)

_DECL_RE = re.compile(
    r'extern\s+"C"\s+__global__\s+void(?:\s+__launch_bounds__\([^)]*\))?\s+'
    r"([A-Za-z0-9_]+)\s*\(([^)]*)\)\s*;",
    re.MULTILINE,
)

_DEF_RE = re.compile(
    r'extern\s+"C"\s+__global__\s+void(?:\s+__launch_bounds__\([^)]*\))?\s+'
    r"([A-Za-z0-9_]+)\s*\(([^)]*)\)\s*\{",
    re.MULTILINE,
)

_HPP_BACKEND_BLOCK_RE = re.compile(
    r"^\s*#ifdef\s+TENZZA_GPU_BACKEND_ROCM\b(?P<hip>.*?)^\s*#else\b(?P<cuda>.*?)^\s*#endif\b",
    re.MULTILINE | re.DOTALL,
)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def normalize_params(params: str) -> str:
    text = re.sub(r"\s+", " ", params.strip())
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"\s*\*\s*", "* ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_const_qualifiers(normalized_params: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\bconst\b", "", normalized_params)).strip()


def parse_all_kernels_ast(ops_path: Path) -> tuple[dict[str, int], list[str]]:
    """AST-parse a bundle's registry without importing it."""
    OPS_REL = f"engine/tilelang/{ops_path.name}"
    errors: list[str] = []
    source = ops_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(ops_path))
    except SyntaxError as exc:
        return {}, [f"{OPS_REL}: failed to AST-parse: {exc}"]

    defined_funcs = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }

    all_kernels_value: ast.AST | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ALL_KERNELS":
                    all_kernels_value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "ALL_KERNELS":
                all_kernels_value = node.value

    if all_kernels_value is None:
        return {}, [f"{OPS_REL}: missing top-level ALL_KERNELS definition"]

    if not isinstance(all_kernels_value, (ast.List, ast.Tuple)):
        return {}, [f"{OPS_REL}: ALL_KERNELS must be a list or tuple literal"]

    kernels: dict[str, int] = {}
    for idx, elt in enumerate(all_kernels_value.elts):
        if not isinstance(elt, (ast.Tuple, ast.List)) or len(elt.elts) != 3:
            errors.append(
                f"{OPS_REL}:{getattr(elt, 'lineno', 0)}: ALL_KERNELS[{idx}] must be a 3-tuple (name, builder, smem_bytes)"
            )
            continue
        name_node, builder_node, smem_node = elt.elts
        if not (isinstance(name_node, ast.Constant) and isinstance(name_node.value, str) and name_node.value):
            errors.append(
                f"{OPS_REL}:{getattr(name_node, 'lineno', 0)}: ALL_KERNELS[{idx}] name must be a non-empty string literal"
            )
            continue
        name = name_node.value
        if name in kernels:
            errors.append(
                f"{OPS_REL}:{name_node.lineno}: duplicate kernel '{name}' in ALL_KERNELS"
            )
            continue

        if not isinstance(builder_node, ast.Name):
            errors.append(
                f"{OPS_REL}:{getattr(builder_node, 'lineno', 0)}: ALL_KERNELS['{name}'] builder must be a function name"
            )
        elif builder_node.id not in defined_funcs:
            errors.append(
                f"{OPS_REL}:{builder_node.lineno}: ALL_KERNELS['{name}'] references undefined builder '{builder_node.id}'"
            )

        try:
            smem_val = ast.literal_eval(smem_node)
        except Exception as exc:  # noqa: BLE001
            errors.append(
                f"{OPS_REL}:{getattr(smem_node, 'lineno', 0)}: ALL_KERNELS['{name}'] smem_bytes is not a literal int: {exc}"
            )
            continue
        if isinstance(smem_val, bool) or not isinstance(smem_val, int) or smem_val < 0:
            errors.append(
                f"{OPS_REL}:{getattr(smem_node, 'lineno', 0)}: ALL_KERNELS['{name}'] smem_bytes must be a non-negative int"
            )
            continue

        kernels[name] = smem_val

    if not kernels and not errors:
        errors.append(f"{OPS_REL}: ALL_KERNELS is empty")

    return kernels, errors


def _check_banner(rel_path: str, text: str, require_generator_ref: bool) -> list[str]:
    head = "\n".join(text.splitlines()[:10])
    errors: list[str] = []
    if "AUTO-GENERATED" not in head:
        errors.append(
            f"{rel_path}: missing 'AUTO-GENERATED' banner comment in header"
        )
    if require_generator_ref and "generate_kernels.py" not in head:
        errors.append(
            f"{rel_path}: missing 'generate_kernels.py' generator banner reference in header"
        )
    return errors


def _extract_signatures(
    rel_path: str, text: str, pattern: re.Pattern[str], kind: str
) -> tuple[dict[str, str], list[str]]:
    sigs: dict[str, str] = {}
    errors: list[str] = []
    for m in pattern.finditer(text):
        name = m.group(1)
        params = normalize_params(m.group(2))
        if name in sigs:
            lineno = text.count("\n", 0, m.start()) + 1
            errors.append(f"{rel_path}:{lineno}: duplicate {kind} for '{name}'")
            continue
        sigs[name] = params
    return sigs, errors


def _check_name_set_parity(
    expected: set[str], actual: set[str], label: str
) -> list[str]:
    errors: list[str] = []
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        errors.append(f"{label}: missing kernel(s): {', '.join(missing)}")
    if extra:
        errors.append(f"{label}: orphan/extra kernel(s): {', '.join(extra)}")
    return errors


def check_structural_sync(root: Path) -> tuple[int, list[str]]:
    """Run CPU-only AST + generated file structural verification (zero tilelang import)."""
    total = 0
    errors = []
    for ops, stem in BUNDLES:
        count, problems = check_bundle(root, ops, stem)
        total += count
        errors.extend(problems)
    return total, errors


def check_bundle(root: Path, OPS_REL: str, stem: str) -> tuple[int, list[str]]:
    HPP_REL, CU_REL, HIP_REL = (f"{stem}.{ext}" for ext in ("hpp", "cu", "hip"))
    errors: list[str] = []
    required_paths = {
        OPS_REL: root / OPS_REL,
        HPP_REL: root / HPP_REL,
        CU_REL: root / CU_REL,
        HIP_REL: root / HIP_REL,
    }
    for rel, path in required_paths.items():
        if not path.is_file():
            errors.append(f"{rel}: required file does not exist")
    if errors:
        return 0, errors

    all_kernels, ast_errors = parse_all_kernels_ast(required_paths[OPS_REL])
    errors.extend(ast_errors)
    if not all_kernels:
        return 0, errors

    hpp_text = required_paths[HPP_REL].read_text(encoding="utf-8")
    cu_text = required_paths[CU_REL].read_text(encoding="utf-8")
    hip_text = required_paths[HIP_REL].read_text(encoding="utf-8")

    # 1. Auto-generated banner checks.
    errors.extend(_check_banner(HPP_REL, hpp_text, require_generator_ref=False))
    errors.extend(_check_banner(CU_REL, cu_text, require_generator_ref=True))
    errors.extend(_check_banner(HIP_REL, hip_text, require_generator_ref=True))

    # 2. kSmem_<name> constants in .hpp.
    hpp_smem: dict[str, int] = {}
    for m in _KSMEM_RE.finditer(hpp_text):
        op_name = m.group(1)
        val = int(m.group(2))
        if op_name in hpp_smem:
            lineno = hpp_text.count("\n", 0, m.start()) + 1
            errors.append(f"{HPP_REL}:{lineno}: duplicate kSmem_{op_name} constant")
            continue
        hpp_smem[op_name] = val

    errors.extend(
        _check_name_set_parity(
            set(all_kernels.keys()), set(hpp_smem.keys()), f"{HPP_REL} (kSmem_*)"
        )
    )
    for op_name in sorted(set(all_kernels.keys()) & set(hpp_smem.keys())):
        if all_kernels[op_name] != hpp_smem[op_name]:
            errors.append(
                f"{HPP_REL}: kSmem_{op_name} = {hpp_smem[op_name]} != "
                f"ALL_KERNELS smem_bytes {all_kernels[op_name]}"
            )

    # 3. #ifdef TENZZA_GPU_BACKEND_ROCM / #else declarations in .hpp.
    expected_symbols = {f"{name}_kernel" for name in all_kernels}
    backend_match = _HPP_BACKEND_BLOCK_RE.search(hpp_text)
    hpp_hip_decls: dict[str, str] = {}
    hpp_cuda_decls: dict[str, str] = {}
    if not backend_match:
        errors.append(
            f"{HPP_REL}: missing '#ifdef TENZZA_GPU_BACKEND_ROCM ... #else ... #endif' declaration block"
        )
    else:
        hpp_hip_decls, hip_decl_errs = _extract_signatures(
            f"{HPP_REL} (ROCm branch)", backend_match.group("hip"), _DECL_RE, "declaration"
        )
        hpp_cuda_decls, cuda_decl_errs = _extract_signatures(
            f"{HPP_REL} (CUDA branch)", backend_match.group("cuda"), _DECL_RE, "declaration"
        )
        errors.extend(hip_decl_errs)
        errors.extend(cuda_decl_errs)

        outside = hpp_text[: backend_match.start()] + hpp_text[backend_match.end() :]
        for stray in _DECL_RE.finditer(outside):
            errors.append(
                f"{HPP_REL}: stray declaration '{stray.group(1)}' outside TENZZA_GPU_BACKEND_ROCM guard"
            )

        errors.extend(
            _check_name_set_parity(
                expected_symbols, set(hpp_hip_decls), f"{HPP_REL} (ROCm decls)"
            )
        )
        errors.extend(
            _check_name_set_parity(
                expected_symbols, set(hpp_cuda_decls), f"{HPP_REL} (CUDA decls)"
            )
        )

    # 4. __global__ definitions in .cu and .hip.
    cu_defs, cu_def_errs = _extract_signatures(CU_REL, cu_text, _DEF_RE, "definition")
    hip_defs, hip_def_errs = _extract_signatures(HIP_REL, hip_text, _DEF_RE, "definition")
    errors.extend(cu_def_errs)
    errors.extend(hip_def_errs)

    errors.extend(_check_name_set_parity(expected_symbols, set(cu_defs), f"{CU_REL} (__global__ defs)"))
    errors.extend(_check_name_set_parity(expected_symbols, set(hip_defs), f"{HIP_REL} (__global__ defs)"))

    cu_fwd_decls, cu_fwd_errs = _extract_signatures(CU_REL, cu_text, _DECL_RE, "forward declaration")
    errors.extend(cu_fwd_errs)
    for kname, fwd_sig in sorted(cu_fwd_decls.items()):
        if kname not in cu_defs:
            errors.append(f"{CU_REL}: forward declaration '{kname}' has no matching definition")
        elif fwd_sig != cu_defs[kname]:
            errors.append(
                f"{CU_REL}: forward declaration signature mismatch for '{kname}':\n"
                f"  decl: ({fwd_sig})\n"
                f"  def : ({cu_defs[kname]})"
            )

    # 5. Exact parameter signature parity between .hpp declarations and .cu/.hip definitions.
    for kname in sorted(expected_symbols):
        if kname in hpp_cuda_decls and kname in cu_defs:
            if hpp_cuda_decls[kname] != cu_defs[kname]:
                errors.append(
                    f"signature mismatch for '{kname}' between {HPP_REL} (CUDA) and {CU_REL}:\n"
                    f"  hpp: ({hpp_cuda_decls[kname]})\n"
                    f"  cu : ({cu_defs[kname]})"
                )
        if kname in hpp_hip_decls and kname in hip_defs:
            if hpp_hip_decls[kname] != hip_defs[kname]:
                errors.append(
                    f"signature mismatch for '{kname}' between {HPP_REL} (ROCm) and {HIP_REL}:\n"
                    f"  hpp: ({hpp_hip_decls[kname]})\n"
                    f"  hip: ({hip_defs[kname]})"
                )
        if kname in cu_defs and kname in hip_defs:
            if strip_const_qualifiers(cu_defs[kname]) != strip_const_qualifiers(hip_defs[kname]):
                errors.append(
                    f"cross-backend signature mismatch for '{kname}' between {CU_REL} and {HIP_REL}:\n"
                    f"  cu : ({cu_defs[kname]})\n"
                    f"  hip: ({hip_defs[kname]})"
                )

    return len(all_kernels), errors


def verify_live_codegen(root: Path) -> tuple[int, list[str]]:
    """Lower all TileLang kernels into a temp directory and assert byte-exact match."""
    try:
        import tilelang  # noqa: F401
        from tilelang.engine import lower  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return (
            2,
            [
                f"ERROR: --verify-codegen requires the 'tilelang' package, "
                f"which is not installed or unavailable ({type(exc).__name__}: {exc})."
            ],
        )

    gen_src = root / GEN_REL
    if not gen_src.is_file():
        return 1, [f"{GEN_REL}: generator script does not exist"]

    tl_dir = root / "engine" / "tilelang"
    with tempfile.TemporaryDirectory(prefix="tenzza_tl_verify_") as tmp:
        tmp_root = Path(tmp)
        tmp_tl = tmp_root / "engine" / "tilelang"
        tmp_tl.mkdir(parents=True)

        for py_file in sorted(tl_dir.glob("*.py")):
            if py_file.name.startswith("test_"):
                continue
            shutil.copy2(py_file, tmp_tl / py_file.name)
        rt_src = root / RT_REL
        if rt_src.is_file():
            shutil.copy2(rt_src, tmp_tl / rt_src.name)

        proc = subprocess.run(
            [sys.executable, str(tmp_tl / "generate_kernels.py")],
            cwd=str(tmp_root),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            msg = [f"ERROR: generate_kernels.py failed with exit code {proc.returncode}"]
            if proc.stdout.strip():
                msg.append(f"stdout:\n{proc.stdout.strip()}")
            if proc.stderr.strip():
                msg.append(f"stderr:\n{proc.stderr.strip()}")
            return 1, msg

        diffs: list[str] = []
        for rel in (f"{stem}.{ext}" for _, stem in BUNDLES for ext in ("hpp", "cu", "hip")):
            committed_path = root / rel
            generated_path = tmp_root / rel
            if not generated_path.is_file():
                diffs.append(f"{rel}: generator did not emit expected output file")
                continue
            committed_bytes = committed_path.read_bytes()
            generated_bytes = generated_path.read_bytes()
            if committed_bytes != generated_bytes:
                diff_lines = list(
                    difflib.unified_diff(
                        committed_bytes.decode("utf-8", errors="replace").splitlines(keepends=True),
                        generated_bytes.decode("utf-8", errors="replace").splitlines(keepends=True),
                        fromfile=f"committed/{rel}",
                        tofile=f"generated/{rel}",
                        n=2,
                    )
                )
                preview = "".join(diff_lines[:40])
                if len(diff_lines) > 40:
                    preview += f"... ({len(diff_lines) - 40} more diff lines)\n"
                diffs.append(
                    f"{rel}: committed file differs from live TileLang codegen "
                    f"(committed={len(committed_bytes)}B, generated={len(generated_bytes)}B)\n{preview}"
                )

        if diffs:
            return 1, diffs
    return 0, []


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify TileLang AOT generated CUDA/HIP/header synchronization."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_repo_root(),
        help="Repository root directory (default: auto-resolved from scripts/ci/).",
    )
    parser.add_argument(
        "--verify-codegen",
        action="store_true",
        help="Run live TileLang lowering into a temp dir and assert byte-exact equality (exits 2 if tilelang is unavailable).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        print(f"ERROR: repository root does not exist: {root}", file=sys.stderr)
        return 2

    if args.verify_codegen:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        sys.dont_write_bytecode = True
        try:
            import tilelang  # noqa: F401
            from tilelang.engine import lower  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            print(
                f"ERROR: --verify-codegen requires the 'tilelang' package, "
                f"which is not installed or unavailable ({type(exc).__name__}: {exc}).",
                file=sys.stderr,
            )
            return 2

    kernel_count, struct_errors = check_structural_sync(root)
    if struct_errors:
        for err in struct_errors:
            print(err)
        print(
            f"FAIL: TileLang structural sync check failed with {len(struct_errors)} error(s).",
            file=sys.stderr,
        )
        return 1

    if args.verify_codegen:
        code, messages = verify_live_codegen(root)
        if code != 0:
            stream = sys.stderr if code == 2 else sys.stdout
            for msg in messages:
                print(msg, file=stream)
            if code == 1:
                print(
                    "FAIL: committed TileLang generated files are out of sync with live lowering.",
                    file=sys.stderr,
                )
            return code
        print(
            f"OK: {kernel_count} TileLang kernels passed structural sync AND byte-exact --verify-codegen."
        )
        return 0

    print(
        f"OK: {kernel_count} TileLang kernels passed CPU AST & generated-file structural sync."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
