#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests for TenzzaDB custom extension repository signing, metadata, engine publishing,
and manylinux_2_28 builder recipe (Slice S6)."""

from __future__ import annotations

import base64
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SIGN_SCRIPT = REPO_ROOT / "scripts" / "build" / "sign_and_publish_repo.py"
DOCKERFILE_PATH = REPO_ROOT / "docker" / "Dockerfile.manylinux_2_28"
DUCKDB_V201_CLI = Path(
    os.environ.get("DUCKDB_V201_CLI", "/home/hzhang/.cache/tenzza/duckdb-v2.0.1/duckdb")
)


def _load_sign_module() -> Any:
    spec = importlib.util.spec_from_file_location("sign_and_publish_repo", SIGN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SIGN_MOD = _load_sign_module()


def _find_openssl() -> str:
    preferred = Path("/usr/bin/openssl")
    if preferred.is_file():
        return str(preferred)
    return SIGN_MOD.find_openssl()


def _generate_rsa_keypair(tmp_dir: Path, name: str, bits: int = 2048) -> tuple[Path, Path]:
    openssl = _find_openssl()
    priv = tmp_dir / f"{name}_priv.pem"
    pub = tmp_dir / f"{name}_pub.pem"
    proc_gen = subprocess.run(
        [openssl, "genrsa", "-out", str(priv), str(bits)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_gen.returncode == 0, f"openssl genrsa failed: {proc_gen.stderr}"
    proc_pub = subprocess.run(
        [openssl, "pkey", "-in", str(priv), "-pubout", "-out", str(pub)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_pub.returncode == 0, f"openssl pkey -pubout failed: {proc_pub.stderr}"
    return priv, pub


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SIGN_SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _reference_two_level_hash(data: bytes) -> bytes:
    """Independent reference implementation of DuckDB's 2-level 1 MiB chunked SHA-256."""
    payload = data[:-256]
    chunk_size = 1024 * 1024
    chunks = [
        hashlib.sha256(payload[offset : offset + chunk_size]).digest()
        for offset in range(0, len(payload), chunk_size)
    ]
    return hashlib.sha256(b"".join(chunks)).digest()


def _openssl_verify_raw(digest_32: bytes, sig_256: bytes, pub_pem_path: Path, tmp_dir: Path) -> bool:
    digest_file = tmp_dir / "ref_digest.bin"
    sig_file = tmp_dir / "ref_sig.bin"
    digest_file.write_bytes(digest_32)
    sig_file.write_bytes(sig_256)
    proc = subprocess.run(
        [
            _find_openssl(),
            "pkeyutl",
            "-verify",
            "-pubin",
            "-inkey",
            str(pub_pem_path),
            "-pkeyopt",
            "digest:sha256",
            "-in",
            str(digest_file),
            "-sigfile",
            str(sig_file),
        ],
        check=False,
        capture_output=True,
    )
    return proc.returncode == 0


def _make_synthetic_extension(
    dest: Path,
    *,
    body_size: int,
    platform: str = "linux_amd64",
    duckdb_version: str = "v2.0.1",
    extension_version: str = "0.2.0",
    abi_type: str = "CPP",
) -> Path:
    pattern = b"ELF_SYNTHETIC_TENZZA_PAYLOAD_0123456789ABCDEF"
    repeats = (body_size // len(pattern)) + 1
    body = (pattern * repeats)[:body_size]
    footer = SIGN_MOD.build_extension_footer(
        platform=platform,
        duckdb_version=duckdb_version,
        extension_version=extension_version,
        abi_type=abi_type,
    )
    dest.write_bytes(body + footer)
    return dest


@pytest.fixture()
def rsa_keypair(tmp_path: Path) -> tuple[Path, Path]:
    return _generate_rsa_keypair(tmp_path, "primary", bits=2048)


@pytest.fixture()
def rsa_keypair_secondary(tmp_path: Path) -> tuple[Path, Path]:
    return _generate_rsa_keypair(tmp_path, "secondary", bits=2048)


def test_cli_help_and_subcommands() -> None:
    proc = _run_cli("--help")
    assert proc.returncode == 0, proc.stderr
    for subcmd in ("sign-extension", "publish-extension", "publish-engine", "generate-metadata", "verify"):
        assert subcmd in proc.stdout
        sub_proc = _run_cli(subcmd, "--help")
        assert sub_proc.returncode == 0, sub_proc.stderr


def test_footer_format_exact_534_bytes_and_validation(tmp_path: Path) -> None:
    footer = SIGN_MOD.build_extension_footer(
        platform="linux_amd64",
        duckdb_version="v2.0.1",
        extension_version="0.2.0",
        abi_type="CPP",
    )
    assert len(footer) == 534
    # Exact 22-byte WebAssembly custom-section header carrying 531-byte payload length.
    assert footer[:22] == b"\x00\x93\x04\x10duckdb_signature\x80\x04"
    # FIELD1 at [534 - 288, 534 - 256) == "4" + 31 null bytes.
    assert footer[534 - 288 : 534 - 256] == b"4" + (b"\x00" * 31)
    # Trailing 256-byte signature slot starts zero-initialized.
    assert footer[534 - 256 :] == b"\x00" * 256

    ext = _make_synthetic_extension(tmp_path / "ok.duckdb_extension", body_size=1024)
    meta = SIGN_MOD.parse_extension_footer(ext)
    assert meta.magic_value == "4"
    assert meta.platform == "linux_amd64"
    assert meta.duckdb_version == "v2.0.1"
    assert meta.extension_version == "0.2.0"
    assert meta.abi_type == "CPP"
    assert meta.has_custom_section_header is True

    # Truncated file fails closed.
    too_small = tmp_path / "small.duckdb_extension"
    too_small.write_bytes(b"short")
    with pytest.raises(SIGN_MOD.SigningError):
        SIGN_MOD.parse_extension_footer(too_small)

    # Corrupted custom-section header fails closed.
    bad_hdr = bytearray(ext.read_bytes())
    bad_hdr[-534] = 0xFF
    bad_hdr_path = tmp_path / "bad_hdr.duckdb_extension"
    bad_hdr_path.write_bytes(bytes(bad_hdr))
    with pytest.raises(SIGN_MOD.SigningError):
        SIGN_MOD.parse_extension_footer(bad_hdr_path)

    # Wrong FIELD1 magic fails closed.
    bad_magic = bytearray(ext.read_bytes())
    bad_magic[-288] = ord("3")
    bad_magic_path = tmp_path / "bad_magic.duckdb_extension"
    bad_magic_path.write_bytes(bytes(bad_magic))
    with pytest.raises(SIGN_MOD.SigningError):
        SIGN_MOD.parse_extension_footer(bad_magic_path)


@pytest.mark.parametrize(
    "body_size",
    [
        4096,  # < 1 MiB (single chunk)
        (1024 * 1024) - 278,  # exact 1 MiB payload_len == 1,048,576 (single chunk boundary)
        (2 * 1024 * 1024) + 512 * 1024,  # > 2 MiB (3 chunks)
    ],
)
def test_two_level_chunked_hash_matches_reference(tmp_path: Path, body_size: int) -> None:
    ext = _make_synthetic_extension(tmp_path / f"chunk_{body_size}.duckdb_extension", body_size=body_size)
    actual = SIGN_MOD.compute_extension_two_level_hash(ext)
    expected = _reference_two_level_hash(ext.read_bytes())
    assert len(actual) == 32
    assert actual == expected


@pytest.mark.parametrize("body_size", [8192, (2 * 1024 * 1024) + 300_000])
def test_in_place_sign_and_tamper_detection(
    tmp_path: Path,
    rsa_keypair: tuple[Path, Path],
    rsa_keypair_secondary: tuple[Path, Path],
    body_size: int,
) -> None:
    priv_pem, pub_pem = rsa_keypair
    _, wrong_pub_pem = rsa_keypair_secondary
    ext = _make_synthetic_extension(tmp_path / f"signed_{body_size}.duckdb_extension", body_size=body_size)
    before_bytes = ext.read_bytes()
    orig_size = len(before_bytes)

    proc = _run_cli(
        "sign-extension",
        "--extension",
        str(ext),
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["ok"] is True
    assert res["in_place"] is True
    assert res["file_size"] == orig_size

    after_bytes = ext.read_bytes()
    # Strictly overwritten in place: identical total length, unchanged prefix, non-zero 256-byte sig.
    assert len(after_bytes) == orig_size
    assert after_bytes[:-256] == before_bytes[:-256]
    sig_bytes = after_bytes[-256:]
    assert len(sig_bytes) == 256
    assert any(sig_bytes)

    # Independent openssl verification against reference two-level hash.
    ref_digest = _reference_two_level_hash(after_bytes)
    assert res["two_level_sha256"] == ref_digest.hex()
    assert _openssl_verify_raw(ref_digest, sig_bytes, pub_pem, tmp_path)

    # CLI verify passes with matching key, fails with mismatched key.
    ver_ok = _run_cli("verify", "--extension", str(ext), "--public-key", str(pub_pem), "--json")
    assert ver_ok.returncode == 0, ver_ok.stderr
    assert json.loads(ver_ok.stdout)["ok"] is True

    ver_wrong = _run_cli("verify", "--extension", str(ext), "--public-key", str(wrong_pub_pem), "--json")
    assert ver_wrong.returncode == 1
    assert json.loads(ver_wrong.stdout)["ok"] is False

    # Tamper detection: body byte (chunk 0), trailing chunk byte (when multi-chunk), metadata byte, sig byte.
    tamper_offsets = [16, orig_size - 300, orig_size - 1]
    if body_size > 2 * 1024 * 1024:
        tamper_offsets.append(2 * 1024 * 1024 + 42)
    for idx, offset in enumerate(tamper_offsets):
        tampered = bytearray(after_bytes)
        tampered[offset] ^= 0x01
        t_path = tmp_path / f"tampered_{body_size}_{idx}.duckdb_extension"
        t_path.write_bytes(bytes(tampered))
        ver_bad = _run_cli("verify", "--extension", str(t_path), "--public-key", str(pub_pem), "--json")
        assert ver_bad.returncode == 1
        assert json.loads(ver_bad.stdout)["ok"] is False


def test_rejects_non_2048_bit_rsa_key(tmp_path: Path) -> None:
    priv_1024, pub_1024 = _generate_rsa_keypair(tmp_path, "weak1024", bits=1024)
    ext = _make_synthetic_extension(tmp_path / "ext.duckdb_extension", body_size=4096)

    proc_sign = _run_cli("sign-extension", "--extension", str(ext), "--private-key", str(priv_1024), "--json")
    assert proc_sign.returncode == 1
    assert "2048-bit RSA" in json.loads(proc_sign.stdout)["error"]

    proc_meta = _run_cli(
        "generate-metadata",
        "--repo-root",
        str(tmp_path / "repo"),
        "--repository-url",
        "https://extensions.tenzza.io",
        "--public-key",
        str(pub_1024),
        "--json",
    )
    assert proc_meta.returncode == 1
    assert "2048-bit RSA" in json.loads(proc_meta.stdout)["error"]


def test_generate_metadata_schema_and_key_rotation(
    tmp_path: Path,
    rsa_keypair: tuple[Path, Path],
    rsa_keypair_secondary: tuple[Path, Path],
) -> None:
    priv1, pub1 = rsa_keypair
    _, pub2 = rsa_keypair_secondary
    repo_root = tmp_path / "repo"

    # Non-HTTPS rejected unless --allow-http is passed.
    proc_http = _run_cli(
        "generate-metadata",
        "--repo-root",
        str(repo_root),
        "--repository-url",
        "http://localhost:8080",
        "--public-key",
        str(pub1),
        "--json",
    )
    assert proc_http.returncode == 1

    # Valid HTTPS with 2 keys (rotation) and trailing slash normalization.
    proc = _run_cli(
        "generate-metadata",
        "--repo-root",
        str(repo_root),
        "--repository-url",
        "https://extensions.tenzza.io/",
        "--private-key",
        str(priv1),
        "--public-key",
        str(pub2),
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["ok"] is True

    meta_file = repo_root / ".well-known" / "duckdb-extension-repo.json"
    assert meta_file.is_file()
    raw = meta_file.read_bytes()
    assert b"\r" not in raw
    assert len(raw) <= 65536

    doc = json.loads(raw.decode("utf-8"))
    assert list(doc.keys()) == ["version", "repository_url", "signature_keys"]
    assert type(doc["version"]) is int and doc["version"] == 1
    assert doc["repository_url"] == "https://extensions.tenzza.io"
    assert len(doc["signature_keys"]) == 2
    for key_pem in doc["signature_keys"]:
        assert key_pem.startswith("-----BEGIN PUBLIC KEY-----\n")
        assert key_pem.endswith("-----END PUBLIC KEY-----\n")

    # Verify fingerprints match independent DER SHA-256 (public_key_paths followed by private_key_paths).
    def _der_fp(pub_file: Path) -> str:
        compact = "".join(
            line.strip()
            for line in pub_file.read_text(encoding="ascii").splitlines()
            if not line.startswith("-----")
        )
        return "sha256:" + hashlib.sha256(base64.b64decode(compact)).hexdigest()

    assert out["key_fingerprints"] == [_der_fp(pub2), _der_fp(pub1)]


def test_publish_extension_layout_and_mismatch_guards(
    tmp_path: Path,
    rsa_keypair: tuple[Path, Path],
) -> None:
    priv_pem, pub_pem = rsa_keypair
    repo_root = tmp_path / "repo"

    ext_cuda = _make_synthetic_extension(
        tmp_path / "tenzza.duckdb_extension",
        body_size=16384,
        platform="linux_amd64",
        duckdb_version="v2.0.1",
        extension_version="0.2.0",
    )
    ext_rocm = _make_synthetic_extension(
        tmp_path / "tenzza_rocm.duckdb_extension",
        body_size=12288,
        platform="linux_amd64",
        duckdb_version="v2.0.1",
        extension_version="0.2.0",
    )

    # Publish with unprefixed "2.0.1" -> normalized to "v2.0.1" + versioned copy + metadata.
    proc_cuda = _run_cli(
        "publish-extension",
        "--extension",
        str(ext_cuda),
        "--repo-root",
        str(repo_root),
        "--duckdb-version",
        "2.0.1",
        "--platform",
        "linux_amd64",
        "--extension-name",
        "tenzza",
        "--private-key",
        str(priv_pem),
        "--publish-versioned",
        "--repository-url",
        "https://extensions.tenzza.io",
        "--json",
    )
    assert proc_cuda.returncode == 0, proc_cuda.stderr
    res_cuda = json.loads(proc_cuda.stdout)
    assert res_cuda["latest_rel_url"] == "/v2.0.1/linux_amd64/tenzza.duckdb_extension.gz"
    assert (repo_root / "v2.0.1" / "linux_amd64" / "tenzza.duckdb_extension.gz").is_file()
    assert (repo_root / "tenzza" / "0.2.0" / "v2.0.1" / "linux_amd64" / "tenzza.duckdb_extension.gz").is_file()
    assert (repo_root / ".well-known" / "duckdb-extension-repo.json").is_file()

    # Source extension file was NOT mutated by publish-extension.
    assert ext_cuda.read_bytes()[-256:] == b"\x00" * 256

    # sign-extension --output writes signed copy without mutating source, and --already-signed accepts it.
    presigned_copy = tmp_path / "presigned.duckdb_extension"
    proc_sign_copy = _run_cli(
        "sign-extension",
        "--extension",
        str(ext_cuda),
        "--private-key",
        str(priv_pem),
        "--output",
        str(presigned_copy),
        "--json",
    )
    assert proc_sign_copy.returncode == 0, proc_sign_copy.stderr
    assert ext_cuda.read_bytes()[-256:] == b"\x00" * 256
    assert presigned_copy.stat().st_size == ext_cuda.stat().st_size

    repo_presigned = tmp_path / "repo_presigned"
    proc_already = _run_cli(
        "publish-extension",
        "--extension",
        str(presigned_copy),
        "--repo-root",
        str(repo_presigned),
        "--duckdb-version",
        "v2.0.1",
        "--platform",
        "linux_amd64",
        "--extension-name",
        "tenzza",
        "--public-key",
        str(pub_pem),
        "--already-signed",
        "--json",
    )
    assert proc_already.returncode == 0, proc_already.stderr

    # Tampered pre-signed binary is rejected by --already-signed.
    bad_presigned = bytearray(presigned_copy.read_bytes())
    bad_presigned[32] ^= 0xFF
    bad_presigned_path = tmp_path / "bad_presigned.duckdb_extension"
    bad_presigned_path.write_bytes(bytes(bad_presigned))
    proc_already_bad = _run_cli(
        "publish-extension",
        "--extension",
        str(bad_presigned_path),
        "--repo-root",
        str(repo_presigned),
        "--duckdb-version",
        "v2.0.1",
        "--platform",
        "linux_amd64",
        "--extension-name",
        "tenzza",
        "--public-key",
        str(pub_pem),
        "--already-signed",
        "--json",
    )
    assert proc_already_bad.returncode == 1

    # Publish parameterized tenzza_rocm.
    proc_rocm = _run_cli(
        "publish-extension",
        "--extension",
        str(ext_rocm),
        "--repo-root",
        str(repo_root),
        "--duckdb-version",
        "v2.0.1",
        "--platform",
        "linux_amd64",
        "--extension-name",
        "tenzza_rocm",
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert proc_rocm.returncode == 0, proc_rocm.stderr
    assert (repo_root / "v2.0.1" / "linux_amd64" / "tenzza_rocm.duckdb_extension.gz").is_file()

    # Mismatched --duckdb-version or --platform fails closed without --allow-metadata-mismatch.
    proc_mismatch_ver = _run_cli(
        "publish-extension",
        "--extension",
        str(ext_cuda),
        "--repo-root",
        str(repo_root),
        "--duckdb-version",
        "v1.3.0",
        "--platform",
        "linux_amd64",
        "--extension-name",
        "tenzza",
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert proc_mismatch_ver.returncode == 1
    assert "does not match" in json.loads(proc_mismatch_ver.stdout)["error"]

    proc_mismatch_plat = _run_cli(
        "publish-extension",
        "--extension",
        str(ext_cuda),
        "--repo-root",
        str(repo_root),
        "--duckdb-version",
        "v2.0.1",
        "--platform",
        "osx_arm64",
        "--extension-name",
        "tenzza",
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert proc_mismatch_plat.returncode == 1
    assert "does not match" in json.loads(proc_mismatch_plat.stdout)["error"]

    # Full repo verification passes.
    ver_repo = _run_cli("verify", "--repo-root", str(repo_root), "--json")
    assert ver_repo.returncode == 0, ver_repo.stderr
    ver_doc = json.loads(ver_repo.stdout)
    assert ver_doc["ok"] is True
    assert len(ver_doc["extensions"]) == 3


def test_publish_engine_artifacts_and_tamper_detection(
    tmp_path: Path,
    rsa_keypair: tuple[Path, Path],
) -> None:
    priv_pem, pub_pem = rsa_keypair
    repo_root = tmp_path / "repo"

    meta_proc = _run_cli(
        "generate-metadata",
        "--repo-root",
        str(repo_root),
        "--repository-url",
        "https://extensions.tenzza.io",
        "--public-key",
        str(pub_pem),
        "--json",
    )
    assert meta_proc.returncode == 0, meta_proc.stderr

    fake_so = tmp_path / "libtenzza_engine.so"
    fake_so.write_bytes(b"\x7fELF" + os.urandom(65536))
    fake_dylib = tmp_path / "libtenzza_engine.dylib"
    fake_dylib.write_bytes(b"\xcf\xfa\xed\xfe" + os.urandom(32768))

    proc_cuda = _run_cli(
        "publish-engine",
        "--engine",
        str(fake_so),
        "--repo-root",
        str(repo_root),
        "--release",
        "0.2.0",
        "--abi",
        "1.6",
        "--platform",
        "linux_amd64",
        "--backend",
        "cuda12-sm_89",
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert proc_cuda.returncode == 0, proc_cuda.stderr
    res_cuda = json.loads(proc_cuda.stdout)
    assert res_cuda["rel_url"] == "/engines/v0.2.0/v1.6/linux_amd64/cuda12-sm_89/libtenzza_engine.so.gz"

    proc_metal = _run_cli(
        "publish-engine",
        "--engine",
        str(fake_dylib),
        "--repo-root",
        str(repo_root),
        "--release",
        "v0.2.0",
        "--abi",
        "v1.6",
        "--platform",
        "osx_arm64",
        "--backend",
        "metal",
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert proc_metal.returncode == 0, proc_metal.stderr
    res_metal = json.loads(proc_metal.stdout)
    assert res_metal["rel_url"] == "/engines/v0.2.0/v1.6/osx_arm64/metal/libtenzza_engine.dylib.gz"

    # Verify exact files, 0o644 permissions, and compressed-wire RSA-2048 signature convention.
    cuda_dir = repo_root / "engines" / "v0.2.0" / "v1.6" / "linux_amd64" / "cuda12-sm_89"
    gz_path = cuda_dir / "libtenzza_engine.so.gz"
    sha_path = cuda_dir / "libtenzza_engine.so.gz.sha256"
    sig_path = cuda_dir / "libtenzza_engine.so.gz.sig"
    manifest_path = cuda_dir / "manifest.json"
    index_manifest_path = repo_root / "engines" / "v0.2.0" / "v1.6" / "manifest.json"
    meta_file_path = repo_root / ".well-known" / "duckdb-extension-repo.json"
    for p in (gz_path, sha_path, sig_path, manifest_path, index_manifest_path, meta_file_path):
        assert p.is_file(), f"Missing {p}"
        assert stat.S_IMODE(p.stat().st_mode) == 0o644, f"Expected 0o644 on {p}, got {oct(stat.S_IMODE(p.stat().st_mode))}"

    gz_bytes = gz_path.read_bytes()
    gz_digest = hashlib.sha256(gz_bytes).digest()
    sig_bytes = sig_path.read_bytes()
    assert len(sig_bytes) == 256
    assert sha_path.read_text(encoding="utf-8") == f"{gz_digest.hex()}  libtenzza_engine.so.gz\n"
    assert _openssl_verify_raw(gz_digest, sig_bytes, pub_pem, tmp_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["signed_target"] == "compressed_gz"
    assert manifest["signature_algorithm"] == "rsa-2048-pkcs1v15-sha256"
    assert manifest["sha256_gz"] == gz_digest.hex()
    assert manifest["sha256_uncompressed"] == hashlib.sha256(fake_so.read_bytes()).hexdigest()
    assert manifest["size_gz"] == len(gz_bytes)
    assert manifest["size_uncompressed"] == fake_so.stat().st_size

    # Release/ABI index manifest aggregates both artifacts.
    index_manifest = json.loads(index_manifest_path.read_text(encoding="utf-8"))
    assert set(index_manifest["artifacts"].keys()) == {"linux_amd64/cuda12-sm_89", "osx_arm64/metal"}

    # Repository-wide verification passes without leaving any unpacked files on disk.
    ver_ok = _run_cli("verify", "--repo-root", str(repo_root), "--json")
    assert ver_ok.returncode == 0, ver_ok.stderr
    assert len(json.loads(ver_ok.stdout)["engines"]) == 2
    assert not (cuda_dir / "libtenzza_engine.so").exists()

    # Tampering a single byte of .gz fails verify BEFORE decompression.
    orig_gz = gz_bytes
    tampered_gz = bytearray(orig_gz)
    tampered_gz[len(tampered_gz) // 2] ^= 0x80
    gz_path.write_bytes(bytes(tampered_gz))
    ver_bad_gz = _run_cli("verify", "--engine-dir", str(cuda_dir), "--public-key", str(pub_pem), "--json")
    assert ver_bad_gz.returncode == 1
    assert json.loads(ver_bad_gz.stdout)["ok"] is False

    # Restore .gz, tamper .sig -> fails closed.
    gz_path.write_bytes(orig_gz)
    bad_sig = bytearray(sig_bytes)
    bad_sig[0] ^= 0x01
    sig_path.write_bytes(bytes(bad_sig))
    ver_bad_sig = _run_cli("verify", "--repo-root", str(repo_root), "--json")
    assert ver_bad_sig.returncode == 1
    assert json.loads(ver_bad_sig.stdout)["ok"] is False


def test_verify_engine_rejects_library_filename_traversal_without_writing(
    tmp_path: Path,
    rsa_keypair: tuple[Path, Path],
) -> None:
    """P1-1 regression: malicious manifest library_filename must fail closed without writing outside tmpdir."""
    priv_pem, pub_pem = rsa_keypair
    repo_root = tmp_path / "repo"
    fake_so = tmp_path / "libtenzza_engine.so"
    fake_so.write_bytes(b"\x7fELF" + b"X" * 4096)

    proc = _run_cli(
        "publish-engine",
        "--engine",
        str(fake_so),
        "--repo-root",
        str(repo_root),
        "--release",
        "0.2.0",
        "--abi",
        "1.6",
        "--platform",
        "linux_amd64",
        "--backend",
        "cuda12-sm_89",
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert proc.returncode == 0, proc.stderr

    cuda_dir = repo_root / "engines" / "v0.2.0" / "v1.6" / "linux_amd64" / "cuda12-sm_89"
    manifest_path = cuda_dir / "manifest.json"
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    abs_escape_target = tmp_path / "abs_escape.so"
    for bad_name in ("../escape", "../escape.so", str(abs_escape_target), "/tmp/tenzza_escape_probe.so"):
        tampered = dict(orig_manifest)
        tampered["library_filename"] = bad_name
        manifest_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
        ver = _run_cli("verify", "--engine-dir", str(cuda_dir), "--public-key", str(pub_pem), "--json")
        assert ver.returncode == 1
        out = json.loads(ver.stdout)
        assert out["ok"] is False
        assert "library_filename" in out["error"]
    assert not abs_escape_target.exists()
    assert not Path("/tmp/tenzza_escape_probe.so").exists()
    assert not (cuda_dir.parent / "escape").exists()
    assert not (cuda_dir.parent / "escape.so").exists()


def test_fail_closed_atomicity_and_output_permissions(
    tmp_path: Path,
    rsa_keypair: tuple[Path, Path],
    rsa_keypair_secondary: tuple[Path, Path],
) -> None:
    """P1-3 & P1-4 regressions: mismatched keypair leaves destination untouched; output modes are readable/preserved."""
    priv1, pub1 = rsa_keypair
    _, pub2 = rsa_keypair_secondary

    ext = _make_synthetic_extension(tmp_path / "ext_atomic.duckdb_extension", body_size=4096)
    os.chmod(ext, 0o755)
    before_bytes = ext.read_bytes()

    # In-place sign with mismatched --public-key MUST fail BEFORE mutating ext.
    proc_inplace_bad = _run_cli(
        "sign-extension",
        "--extension",
        str(ext),
        "--private-key",
        str(priv1),
        "--public-key",
        str(pub2),
        "--json",
    )
    assert proc_inplace_bad.returncode == 1
    assert ext.read_bytes() == before_bytes
    assert ext.read_bytes()[-256:] == b"\x00" * 256

    # --output with mismatched --public-key MUST fail without creating output file.
    out_bad = tmp_path / "never_created.duckdb_extension"
    proc_out_bad = _run_cli(
        "sign-extension",
        "--extension",
        str(ext),
        "--private-key",
        str(priv1),
        "--public-key",
        str(pub2),
        "--output",
        str(out_bad),
        "--json",
    )
    assert proc_out_bad.returncode == 1
    assert not out_bad.exists()

    # --output with matching key preserves source file permissions (0o755).
    out_ok = tmp_path / "signed_copy.duckdb_extension"
    proc_out_ok = _run_cli(
        "sign-extension",
        "--extension",
        str(ext),
        "--private-key",
        str(priv1),
        "--public-key",
        str(pub1),
        "--output",
        str(out_ok),
        "--json",
    )
    assert proc_out_ok.returncode == 0, proc_out_ok.stderr
    assert stat.S_IMODE(out_ok.stat().st_mode) == 0o755

    # publish-extension outputs world-readable 0o644 .gz artifacts.
    repo_ext = tmp_path / "repo_ext_perms"
    proc_pub_ext = _run_cli(
        "publish-extension",
        "--extension",
        str(ext),
        "--repo-root",
        str(repo_ext),
        "--duckdb-version",
        "v2.0.1",
        "--platform",
        "linux_amd64",
        "--extension-name",
        "tenzza",
        "--private-key",
        str(priv1),
        "--publish-versioned",
        "--repository-url",
        "https://extensions.tenzza.io",
        "--json",
    )
    assert proc_pub_ext.returncode == 0, proc_pub_ext.stderr
    for rel in (
        "v2.0.1/linux_amd64/tenzza.duckdb_extension.gz",
        "tenzza/0.2.0/v2.0.1/linux_amd64/tenzza.duckdb_extension.gz",
        ".well-known/duckdb-extension-repo.json",
    ):
        p = repo_ext / rel
        assert stat.S_IMODE(p.stat().st_mode) == 0o644

    # publish-engine with mismatched --public-key MUST fail BEFORE creating any files under engines/.
    repo_eng = tmp_path / "repo_eng_atomic"
    fake_so = tmp_path / "libtenzza_engine.so"
    fake_so.write_bytes(b"\x7fELF" + b"Z" * 2048)
    proc_eng_bad = _run_cli(
        "publish-engine",
        "--engine",
        str(fake_so),
        "--repo-root",
        str(repo_eng),
        "--release",
        "0.2.0",
        "--abi",
        "1.6",
        "--platform",
        "linux_amd64",
        "--backend",
        "cuda12-sm_89",
        "--private-key",
        str(priv1),
        "--public-key",
        str(pub2),
        "--json",
    )
    assert proc_eng_bad.returncode == 1
    assert not (repo_eng / "engines").exists()


def test_malformed_keys_and_manifests_raise_clean_signing_errors(
    tmp_path: Path,
    rsa_keypair: tuple[Path, Path],
) -> None:
    """P2-1 regression: non-UTF-8 keys, truncated PEMs, corrupt JSON, and unrecognized manifests fail cleanly."""
    priv_pem, pub_pem = rsa_keypair

    # Binary/non-UTF-8 key file -> clean JSON error, exit 1 (no traceback).
    bin_key = tmp_path / "binary.pem"
    bin_key.write_bytes(b"\x80\x81\xfe\xffnot-utf8")
    proc_bin = _run_cli(
        "generate-metadata",
        "--repo-root",
        str(tmp_path / "repo_bin"),
        "--repository-url",
        "https://extensions.tenzza.io",
        "--public-key",
        str(bin_key),
        "--json",
    )
    assert proc_bin.returncode == 1
    assert json.loads(proc_bin.stdout)["ok"] is False

    # Truncated PEM missing END PUBLIC KEY footer -> clean SigningError.
    with pytest.raises(SIGN_MOD.SigningError):
        SIGN_MOD.pem_to_compact_public_key("-----BEGIN PUBLIC KEY-----\nMIIBIjANBgkqhkiG9w0BAQEF")

    # Corrupt existing index manifest.json in publish-engine -> clean JSON error, exit 1.
    repo_corrupt = tmp_path / "repo_corrupt"
    abi_dir = repo_corrupt / "engines" / "v0.2.0" / "v1.6"
    abi_dir.mkdir(parents=True)
    (abi_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
    fake_so = tmp_path / "libtenzza_engine.so"
    fake_so.write_bytes(b"\x7fELF" + b"A" * 1024)
    proc_corrupt = _run_cli(
        "publish-engine",
        "--engine",
        str(fake_so),
        "--repo-root",
        str(repo_corrupt),
        "--release",
        "0.2.0",
        "--abi",
        "1.6",
        "--platform",
        "linux_amd64",
        "--backend",
        "cuda12-sm_89",
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert proc_corrupt.returncode == 1
    assert json.loads(proc_corrupt.stdout)["ok"] is False

    # Unrecognized manifest.json object under engines/ fails verify --repo-root cleanly.
    repo_rogue = tmp_path / "repo_rogue"
    assert _run_cli(
        "generate-metadata",
        "--repo-root",
        str(repo_rogue),
        "--repository-url",
        "https://extensions.tenzza.io",
        "--public-key",
        str(pub_pem),
        "--json",
    ).returncode == 0
    rogue_dir = repo_rogue / "engines" / "v0.2.0" / "v1.6" / "rogue"
    rogue_dir.mkdir(parents=True)
    (rogue_dir / "manifest.json").write_text('{"unexpected": true}\n', encoding="utf-8")
    ver_rogue = _run_cli("verify", "--repo-root", str(repo_rogue), "--json")
    assert ver_rogue.returncode == 1
    ver_doc = json.loads(ver_rogue.stdout)
    assert ver_doc["ok"] is False
    assert any("Unrecognized manifest.json" in err for err in ver_doc["errors"])


def test_real_duckdb_v201_cli_verifies_signed_repo_and_rejects_tamper(
    tmp_path: Path,
    rsa_keypair: tuple[Path, Path],
) -> None:
    """End-to-end cryptographic & layout proof against the real stock DuckDB v2.0.1 CLI
    (zero allow_unsigned_extensions): exercises ExtensionRepositoryManager::FetchPublicKeys,
    ExtensionUrlTemplate (/v2.0.1/linux_amd64/<ext>.duckdb_extension.gz), ParseExtensionMetaData,
    and MbedTlsWrapper::IsValidSha256Signature on both > 2 MiB multi-chunk and exact 1 MiB
    boundary signed extensions."""
    if not (DUCKDB_V201_CLI.is_file() and os.access(DUCKDB_V201_CLI, os.X_OK)):
        pytest.skip(f"Stock DuckDB v2.0.1 CLI not present at {DUCKDB_V201_CLI}")

    priv_pem, _ = rsa_keypair
    repo_root = tmp_path / "duckdb_repo"
    fake_home = tmp_path / "home"
    fake_home.mkdir()

    # 1. > 2 MiB multi-chunk synthetic extension targeting stock DuckDB v2.0.1 linux_amd64.
    synth_ext = _make_synthetic_extension(
        tmp_path / "synth_tenzza.duckdb_extension",
        body_size=(2 * 1024 * 1024) + 123_456,
        platform="linux_amd64",
        duckdb_version="v2.0.1",
        extension_version="0.2.0",
        abi_type="CPP",
    )
    pub_proc = _run_cli(
        "publish-extension",
        "--extension",
        str(synth_ext),
        "--repo-root",
        str(repo_root),
        "--duckdb-version",
        "v2.0.1",
        "--platform",
        "linux_amd64",
        "--extension-name",
        "synth_tenzza",
        "--private-key",
        str(priv_pem),
        "--publish-versioned",
        "--repository-url",
        "https://extensions.tenzza.io",
        "--json",
    )
    assert pub_proc.returncode == 0, pub_proc.stderr
    pub_info = json.loads(pub_proc.stdout)

    # 2. Exact 1 MiB boundary extension (payload_len == 1,048,576 == 1 MiB exactly).
    boundary_ext = _make_synthetic_extension(
        tmp_path / "synth_1mib.duckdb_extension",
        body_size=(1024 * 1024) - 278,
        platform="linux_amd64",
        duckdb_version="v2.0.1",
        extension_version="0.2.0",
        abi_type="CPP",
    )
    assert boundary_ext.stat().st_size - 256 == 1024 * 1024
    pub_1mib = _run_cli(
        "publish-extension",
        "--extension",
        str(boundary_ext),
        "--repo-root",
        str(repo_root),
        "--duckdb-version",
        "v2.0.1",
        "--platform",
        "linux_amd64",
        "--extension-name",
        "synth_1mib",
        "--private-key",
        str(priv_pem),
        "--json",
    )
    assert pub_1mib.returncode == 0, pub_1mib.stderr

    isolated_env = dict(os.environ)
    isolated_env["HOME"] = str(fake_home)

    # Note: NO -unsigned flag and NO allow_unsigned_extensions!
    install_sql = (
        "SET allow_extension_repositories = 'allowed';"
        f"CREATE EXTENSION REPOSITORY tenzza_test WITH PREFIX '{repo_root}';"
        "INSTALL synth_tenzza FROM tenzza_test;"
        "FORCE INSTALL synth_tenzza FROM tenzza_test VERSION '0.2.0';"
        "INSTALL synth_1mib FROM tenzza_test;"
        "SELECT extension_name, installed, installed_from, extension_version FROM duckdb_extensions() "
        "WHERE extension_name IN ('synth_tenzza', 'synth_1mib') ORDER BY extension_name;"
    )
    proc_ok = subprocess.run(
        [str(DUCKDB_V201_CLI), "-csv", "-noheader", "-c", install_sql],
        check=False,
        capture_output=True,
        text=True,
        env=isolated_env,
    )
    assert proc_ok.returncode == 0, f"DuckDB v2.0.1 signed INSTALL failed:\nstdout={proc_ok.stdout}\nstderr={proc_ok.stderr}"
    assert pub_info["public_key_fingerprint"] in proc_ok.stdout
    assert "synth_tenzza,true,tenzza_test,0.2.0" in proc_ok.stdout
    assert "synth_1mib,true,tenzza_test,0.2.0" in proc_ok.stdout
    # Also confirm the fingerprint DuckDB pinned matches our DER SHA-256 fingerprint.
    repo_json = fake_home / ".duckdb" / "extension_repositories" / "tenzza_test.duckdb_extension.repo.json"
    assert repo_json.is_file()
    stored_repo = json.loads(repo_json.read_text(encoding="utf-8"))
    assert len(stored_repo["public_keys"]) == 1
    assert SIGN_MOD.public_key_fingerprint(stored_repo["public_keys"][0]) == pub_info["public_key_fingerprint"]

    # Now flip 1 bit in chunk 2 of the published extension and re-gzip; stock DuckDB v2.0.1 MUST reject it!
    published_gz = repo_root / "v2.0.1" / "linux_amd64" / "synth_tenzza.duckdb_extension.gz"
    raw_signed = bytearray(gzip.decompress(published_gz.read_bytes()))
    raw_signed[(2 * 1024 * 1024) + 17] ^= 0x01
    published_gz.write_bytes(gzip.compress(bytes(raw_signed), mtime=0))

    tamper_sql = (
        "SET allow_extension_repositories = 'allowed';"
        "FORCE INSTALL synth_tenzza FROM tenzza_test;"
    )
    proc_bad = subprocess.run(
        [str(DUCKDB_V201_CLI), "-c", tamper_sql],
        check=False,
        capture_output=True,
        text=True,
        env=isolated_env,
    )
    assert proc_bad.returncode != 0
    combined = (proc_bad.stdout + proc_bad.stderr).lower()
    assert "signature" in combined


def test_dockerfile_manylinux_2_28_structure(tmp_path: Path) -> None:
    assert DOCKERFILE_PATH.is_file(), f"Missing {DOCKERFILE_PATH}"
    raw = DOCKERFILE_PATH.read_bytes()
    assert b"\r" not in raw, "Dockerfile.manylinux_2_28 must use pure LF line endings"
    text = raw.decode("utf-8")

    # AlmaLinux 8 base + gcc-toolset + aligned CUDAHOSTCXX + nonshared libstdc++.
    assert re.search(r"^FROM\s+almalinux:8\b", text, re.MULTILINE)
    assert "gcc-toolset-" in text
    assert "CUDAHOSTCXX" in text
    assert "libstdc++_nonshared.a" in text
    assert "python3.12" in text
    assert "cmake" in text and "ninja" in text
    assert "cuda-nvcc-" in text

    # P1-2 C++ ABI guard: NEVER pass -static-libgcc on shared libs and NEVER pass -static-libstdc++ to extension/.
    ext_flags_match = re.search(r'TENZZA_EXTENSION_LINK_FLAGS="([^"]+)"', text)
    eng_flags_match = re.search(r'TENZZA_ENGINE_LINK_FLAGS="([^"]+)"', text)
    assert ext_flags_match is not None and eng_flags_match is not None
    ext_flags = ext_flags_match.group(1)
    eng_flags = eng_flags_match.group(1)
    assert "-static-libgcc" not in ext_flags
    assert "-static-libstdc++" not in ext_flags
    assert "-Wl,--exclude-libs,libstdc++_nonshared.a" in ext_flags
    assert "-static-libgcc" not in eng_flags
    assert "libstdc++_nonshared.a" in eng_flags

    # Builds BOTH engine/ and extension/ with the same gcc-toolset and verifies portability floor.
    assert 'cmake -S "${REPO_ROOT}/engine"' in text
    assert 'cmake -S "${DUCKDB_SRCDIR}"' in text
    assert "ENGINE_EXTRA_ARGS=()" in text
    assert "verify_packaging.py" in text
    assert "--max-glibc" in text and "2.28" in text
    assert "--max-glibcxx" in text and "3.4.25" in text

    # P1-5 & P2-3: extract embedded build script, verify bash -n syntax, bidirectional mode sync, and unknown mode fail-fast.
    marker = "RUN cat <<'EOF' > /usr/local/bin/tenzza-manylinux-build\n"
    script_text = text.split(marker, 1)[1].split("\nEOF\n", 1)[0]
    syntax_proc = subprocess.run(["bash", "-n"], input=script_text, text=True, check=False, capture_output=True)
    assert syntax_proc.returncode == 0, syntax_proc.stderr

    script_file = tmp_path / "tenzza-manylinux-build"
    script_file.write_text(script_text, encoding="utf-8", newline="\n")
    os.chmod(script_file, 0o755)

    env_base = dict(os.environ)
    env_base.update(
        {
            "CC": "/usr/bin/gcc",
            "CXX": "/usr/bin/g++",
            "CUDAHOSTCXX": "/usr/bin/g++",
            "TENZZA_ENGINE_LINK_FLAGS": eng_flags,
            "TENZZA_EXTENSION_LINK_FLAGS": ext_flags,
            "TENZZA_SKIP_ENGINE_BUILD": "1",
            "TENZZA_SKIP_EXTENSION_BUILD": "1",
            "TENZZA_SKIP_VERIFY": "1",
        }
    )

    # Unknown TENZZA_BUILD_MODE must fail fast.
    bad_env = dict(env_base, TENZZA_BUILD_MODE="invalid_mode")
    proc_bad_mode = subprocess.run(["bash", str(script_file)], env=bad_env, text=True, check=False, capture_output=True)
    assert proc_bad_mode.returncode != 0
    assert "unknown TENZZA_BUILD_MODE" in proc_bad_mode.stderr

    # TENZZA_EMBED_ENGINE=ON with default TENZZA_BUILD_MODE=split must synchronize BUILD_MODE -> embedded.
    sync_env = dict(env_base, TENZZA_BUILD_MODE="split", TENZZA_EMBED_ENGINE="ON")
    proc_sync = subprocess.run(["bash", str(script_file)], env=sync_env, text=True, check=False, capture_output=True)
    assert proc_sync.returncode == 0, proc_sync.stderr
    assert "Mode=embedded TENZZA_EMBED_ENGINE=ON" in proc_sync.stdout
