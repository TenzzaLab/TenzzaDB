#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sign DuckDB loadable extensions and publish a TenzzaDB custom extension repository.

Implements the DuckDB v1.3.0 / v2.0.1 extension signing and custom repository
contracts using pure Python stdlib plus ``/usr/bin/openssl`` (zero third-party
Python crypto or YAML packages required):

  1. Exact 534-byte DuckDB custom section (22-byte WASM custom-section header
     carrying 531-byte payload length + 256-byte metadata fields FIELD8..FIELD1
     with magic FIELD1 == "4" + 256-byte RSA-2048 signature slot).
  2. Exact two-level 1 MiB chunked SHA-256 digest over ``[0, file_size - 256)``:
     each 1,048,576-byte chunk is hashed to 32 raw bytes, all chunk digests are
     concatenated, and a final raw 32-byte SHA-256 is computed over that buffer.
  3. In-place RSA-2048 PKCS#1 v1.5 signing via
     ``openssl pkeyutl -sign -inkey <priv.pem> -pkeyopt digest:sha256``,
     overwriting ``[file_size - 256, file_size)`` strictly in place (never
     appending), followed by built-in post-sign verification.
  4. DuckDB v2.0+ repository metadata at
     ``/.well-known/duckdb-extension-repo.json``::

       {
         "version": 1,
         "repository_url": "https://extensions.tenzza.io",
         "signature_keys": ["-----BEGIN PUBLIC KEY-----\\n...\\n-----END PUBLIC KEY-----\\n"]
       }

  5. Extension repository layout matching DuckDB ``ExtensionHelper::ExtensionUrlTemplate``:
       - Latest:    ``/<duckdb_version>/<platform>/<ext_name>.duckdb_extension.gz``
       - Versioned: ``/<ext_name>/<ext_version>/<duckdb_version>/<platform>/<ext_name>.duckdb_extension.gz``
     where release versions carry a leading ``v`` (e.g. ``v2.0.1``, ``v1.3.0``).
  6. Engine sidecar layout:
       ``/engines/v<release>/v<abi>/<platform>/<backend>/libtenzza_engine.{so,dylib}.gz``
       plus ``.gz.sha256``, raw 256-byte ``.gz.sig``, and ``manifest.json``.
     Engine checksums and RSA-2048 signatures are computed over the compressed
     ``.gz`` bytes so clients verify integrity and authenticity during download
     BEFORE decompression.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence


# Exact DuckDB WebAssembly custom-section header preceding the 512-byte footer:
#   0x00            custom section id (1 byte)
#   0x93 0x04       LEB128(531) payload length = 1 + 16 + 2 + 256 + 256 (2 bytes)
#   0x10            name length = 16 (1 byte)
#   "duckdb_signature"  section name (16 bytes)
#   0x80 0x04       LEB128(512) footer size (2 bytes)
CUSTOM_SECTION_HEADER = b"\x00\x93\x04\x10duckdb_signature\x80\x04"
CUSTOM_SECTION_HEADER_SIZE = len(CUSTOM_SECTION_HEADER)  # 22 bytes
CUSTOM_SECTION_PAYLOAD_LEN = 531
FOOTER_SIZE = 512
METADATA_SIZE = 256
SIGNATURE_SIZE = 256
CUSTOM_SECTION_TOTAL_SIZE = CUSTOM_SECTION_HEADER_SIZE + FOOTER_SIZE  # 534 bytes
FIELD_SIZE = 32
FIELD_COUNT = 8
MAGIC_VALUE = "4"
CHUNK_SIZE = 1024 * 1024  # 1 MiB

METADATA_REL_PATH = Path(".well-known") / "duckdb-extension-repo.json"
METADATA_FORMAT_VERSION = 1
MAX_METADATA_FILE_SIZE = 65536
ENGINE_MANIFEST_SCHEMA_VERSION = 1
SIGNED_ENGINE_TARGET = "compressed_gz"
SIGNATURE_ALGORITHM = "rsa-2048-pkcs1v15-sha256"

PEM_HEADER = "-----BEGIN PUBLIC KEY-----"
PEM_FOOTER = "-----END PUBLIC KEY-----"

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SEMVER_RE = re.compile(r"^v?(\d+\.\d+\.\d+)$")
_ABI_VERSION_RE = re.compile(r"^v?(\d+\.\d+(?:\.\d+)?)$")


class SigningError(RuntimeError):
    """Raised when extension/engine signing, packaging, or verification fails."""


@dataclass(frozen=True)
class ExtensionMetadata:
    """Parsed metadata fields from a DuckDB loadable extension footer."""

    magic_value: str
    platform: str
    duckdb_version: str
    extension_version: str
    abi_type: str
    extra_fields: tuple[str, str, str]
    signature: bytes
    file_size: int
    has_custom_section_header: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "magic_value": self.magic_value,
            "platform": self.platform,
            "duckdb_version": self.duckdb_version,
            "extension_version": self.extension_version,
            "abi_type": self.abi_type,
            "file_size": self.file_size,
            "has_custom_section_header": self.has_custom_section_header,
            "signature_nonzero": any(self.signature),
        }


def find_openssl() -> str:
    """Locate the OpenSSL CLI binary."""
    preferred = Path("/usr/bin/openssl")
    if preferred.is_file() and os.access(preferred, os.X_OK):
        return str(preferred)
    resolved = shutil.which("openssl")
    if not resolved:
        raise SigningError("openssl binary not found on PATH or at /usr/bin/openssl")
    return resolved


def _run_openssl(args: Sequence[str], *, input_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    cmd = [find_openssl(), *args]
    return subprocess.run(cmd, input=input_bytes, check=False, capture_output=True)


def _validate_path_segment(value: str, label: str) -> str:
    if not value or not _SAFE_SEGMENT_RE.match(value) or ".." in value:
        raise SigningError(
            f"Invalid {label} '{value}': must match {_SAFE_SEGMENT_RE.pattern} with no '..'"
        )
    return value


def normalize_duckdb_version(version: str) -> str:
    """Normalize DuckDB release versions to leading 'v' (matches ExtensionHelper::NormalizeVersionTag)."""
    cleaned = version.strip()
    if not cleaned:
        raise SigningError("DuckDB version must not be empty")
    if _SEMVER_RE.match(cleaned) and not cleaned.startswith("v"):
        cleaned = "v" + cleaned
    return _validate_path_segment(cleaned, "duckdb_version")


def normalize_v_tag(value: str, label: str) -> str:
    """Ensure release/ABI directory segments carry a single leading 'v' (e.g. 'v1.6')."""
    cleaned = value.strip()
    if not cleaned:
        raise SigningError(f"{label} must not be empty")
    if not cleaned.startswith("v"):
        cleaned = "v" + cleaned
    return _validate_path_segment(cleaned, label)


def _encode_metadata_field(value: str, field_name: str) -> bytes:
    encoded = value.encode("ascii")
    if len(encoded) > FIELD_SIZE:
        raise SigningError(
            f"Metadata {field_name} '{value}' exceeds {FIELD_SIZE} ASCII bytes ({len(encoded)})"
        )
    return encoded + (b"\x00" * (FIELD_SIZE - len(encoded)))


def build_extension_footer(
    *,
    platform: str,
    duckdb_version: str,
    extension_version: str,
    abi_type: str = "CPP",
    signature: bytes | None = None,
    meta6: str = "",
    meta7: str = "",
    meta8: str = "",
) -> bytes:
    """Build an exact 534-byte DuckDB extension footer matching append_metadata.cmake."""
    if signature is None:
        sig_bytes = b"\x00" * SIGNATURE_SIZE
    else:
        if len(signature) != SIGNATURE_SIZE:
            raise SigningError(f"Signature must be exactly {SIGNATURE_SIZE} bytes, got {len(signature)}")
        sig_bytes = signature

    fields_reversed = (
        _encode_metadata_field(meta8, "FIELD8"),
        _encode_metadata_field(meta7, "FIELD7"),
        _encode_metadata_field(meta6, "FIELD6"),
        _encode_metadata_field(abi_type, "FIELD5 (abi_type)"),
        _encode_metadata_field(extension_version, "FIELD4 (extension_version)"),
        _encode_metadata_field(duckdb_version, "FIELD3 (duckdb_version)"),
        _encode_metadata_field(platform, "FIELD2 (platform)"),
        _encode_metadata_field(MAGIC_VALUE, "FIELD1 (magic)"),
    )
    footer = CUSTOM_SECTION_HEADER + b"".join(fields_reversed) + sig_bytes
    assert len(footer) == CUSTOM_SECTION_TOTAL_SIZE
    return footer


def parse_extension_footer_bytes(
    data: bytes,
    *,
    require_custom_section_header: bool = True,
    total_file_size: int | None = None,
) -> ExtensionMetadata:
    """Parse and validate the trailing DuckDB extension footer from raw bytes."""
    buf_len = len(data)
    file_size = buf_len if total_file_size is None else total_file_size
    min_size = CUSTOM_SECTION_TOTAL_SIZE if require_custom_section_header else FOOTER_SIZE
    if buf_len < min_size or file_size < min_size:
        raise SigningError(
            f"Extension binary too small ({file_size} bytes); expected at least {min_size} bytes"
        )

    has_header = (
        buf_len >= CUSTOM_SECTION_TOTAL_SIZE
        and data[buf_len - CUSTOM_SECTION_TOTAL_SIZE : buf_len - FOOTER_SIZE] == CUSTOM_SECTION_HEADER
    )
    if require_custom_section_header and not has_header:
        actual = data[buf_len - CUSTOM_SECTION_TOTAL_SIZE : buf_len - FOOTER_SIZE]
        raise SigningError(
            "Missing or invalid 22-byte DuckDB duckdb_signature custom-section header "
            f"(expected {CUSTOM_SECTION_HEADER!r}, got {actual!r})"
        )

    metadata_block = data[buf_len - FOOTER_SIZE : buf_len - SIGNATURE_SIZE]
    signature = data[buf_len - SIGNATURE_SIZE : buf_len]
    raw_fields = [metadata_block[i * FIELD_SIZE : (i + 1) * FIELD_SIZE] for i in range(FIELD_COUNT)]
    raw_fields.reverse()
    fields = [f.rstrip(b"\x00").decode("ascii", errors="replace") for f in raw_fields]
    if fields[0] != MAGIC_VALUE:
        raise SigningError(
            f"Invalid DuckDB extension footer magic in FIELD1: expected {MAGIC_VALUE!r}, got {fields[0]!r}"
        )

    return ExtensionMetadata(
        magic_value=fields[0],
        platform=fields[1],
        duckdb_version=fields[2],
        extension_version=fields[3],
        abi_type=fields[4],
        extra_fields=(fields[5], fields[6], fields[7]),
        signature=signature,
        file_size=file_size,
        has_custom_section_header=has_header,
    )


def parse_extension_footer(
    path: Path,
    *,
    require_custom_section_header: bool = True,
) -> ExtensionMetadata:
    """Read and validate the trailing 534-byte DuckDB extension footer from disk."""
    if not path.is_file():
        raise SigningError(f"Extension file does not exist: {path}")
    file_size = path.stat().st_size
    min_size = CUSTOM_SECTION_TOTAL_SIZE if require_custom_section_header else FOOTER_SIZE
    if file_size < min_size:
        raise SigningError(
            f"Extension file '{path}' too small ({file_size} bytes); expected at least {min_size} bytes"
        )
    read_len = min(file_size, CUSTOM_SECTION_TOTAL_SIZE)
    with path.open("rb") as fh:
        fh.seek(file_size - read_len)
        tail = fh.read(read_len)
    return parse_extension_footer_bytes(
        tail,
        require_custom_section_header=require_custom_section_header,
        total_file_size=file_size,
    )


def compute_extension_two_level_hash(
    path: Path,
    *,
    require_custom_section_header: bool = True,
) -> bytes:
    """Compute DuckDB's exact 32-byte two-level 1 MiB chunked SHA-256 over [0, file_size - 256)."""
    meta = parse_extension_footer(
        path,
        require_custom_section_header=require_custom_section_header,
    )
    payload_len = meta.file_size - SIGNATURE_SIZE
    chunk_digests: list[bytes] = []
    remaining = payload_len
    with path.open("rb") as fh:
        while remaining > 0:
            to_read = min(CHUNK_SIZE, remaining)
            chunk = fh.read(to_read)
            if len(chunk) != to_read:
                raise SigningError(
                    f"Short read while hashing '{path}': expected {to_read} bytes, got {len(chunk)}"
                )
            chunk_digests.append(hashlib.sha256(chunk).digest())
            remaining -= to_read
    return hashlib.sha256(b"".join(chunk_digests)).digest()


def compute_file_sha256(path: Path) -> bytes:
    """Stream-compute the raw 32-byte SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(CHUNK_SIZE)
            if not block:
                break
            hasher.update(block)
    return hasher.digest()


def _validate_rsa2048_public_pem(pem_text: str, source_label: str) -> str:
    """Validate that PEM text is a 2048-bit RSA SubjectPublicKeyInfo key and canonicalize it."""
    try:
        pem_bytes = pem_text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise SigningError(f"Non-ASCII public key content in {source_label}: {exc}") from exc
    proc = _run_openssl(["pkey", "-pubin", "-text", "-noout"], input_bytes=pem_bytes)
    if proc.returncode != 0:
        raise SigningError(
            f"Invalid public key from {source_label}: {proc.stderr.decode('utf-8', errors='replace').strip()}"
        )
    desc = proc.stdout.decode("utf-8", errors="replace")
    if not re.search(r"Public-Key:\s*\(\s*2048\s+bit\s*\)", desc) or "Modulus:" not in desc:
        raise SigningError(
            f"Unsupported key in {source_label}: DuckDB requires a 2048-bit RSA public key"
        )
    canon = _run_openssl(["pkey", "-pubin", "-pubout"], input_bytes=pem_bytes)
    if canon.returncode != 0:
        raise SigningError(
            f"Failed to canonicalize public key from {source_label}: "
            f"{canon.stderr.decode('utf-8', errors='replace').strip()}"
        )
    normalized = canon.stdout.decode("ascii").replace("\r\n", "\n").strip() + "\n"
    if not normalized.startswith(PEM_HEADER) or PEM_FOOTER not in normalized:
        raise SigningError(f"Canonical key from {source_label} is not SubjectPublicKeyInfo PEM")
    return normalized


def extract_public_key_pem(key_path: Path) -> str:
    """Extract and validate a canonical 2048-bit RSA public key PEM from a public or private key file."""
    if not key_path.is_file():
        raise SigningError(f"Key file does not exist: {key_path}")
    try:
        text = key_path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SigningError(f"Key file '{key_path}' is not valid UTF-8 PEM text: {exc}") from exc
    if PEM_HEADER in text:
        return _validate_rsa2048_public_pem(text, str(key_path))
    proc = _run_openssl(["pkey", "-in", str(key_path), "-pubout"])
    if proc.returncode != 0:
        raise SigningError(
            f"Failed to derive public key from '{key_path}': "
            f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return _validate_rsa2048_public_pem(proc.stdout.decode("ascii"), str(key_path))


def pem_to_compact_public_key(pem_text: str) -> str:
    """Convert SubjectPublicKeyInfo PEM (or compact base64) into DuckDB's compact single-line base64."""
    stripped = pem_text.strip()
    if PEM_HEADER in stripped:
        start = stripped.index(PEM_HEADER) + len(PEM_HEADER)
        try:
            end = stripped.index(PEM_FOOTER, start)
        except ValueError as exc:
            raise SigningError(
                f"Malformed PEM public key: found '{PEM_HEADER}' without matching '{PEM_FOOTER}'"
            ) from exc
        body = stripped[start:end]
    elif PEM_FOOTER in stripped:
        raise SigningError(f"Malformed PEM public key: found '{PEM_FOOTER}' without '{PEM_HEADER}'")
    else:
        body = stripped
    compact = re.sub(r"\s+", "", body)
    if not compact:
        raise SigningError("Public key body is empty")
    return compact


def compact_to_pem_public_key(compact_key: str) -> str:
    """Convert compact base64 public key into canonical 64-char-wrapped PEM."""
    compact = pem_to_compact_public_key(compact_key)
    lines = [PEM_HEADER]
    for idx in range(0, len(compact), 64):
        lines.append(compact[idx : idx + 64])
    lines.append(PEM_FOOTER)
    return "\n".join(lines) + "\n"


def public_key_fingerprint(pem_or_compact: str) -> str:
    """Compute DuckDB-compatible ``sha256:<hex>`` fingerprint over DER SubjectPublicKeyInfo bytes."""
    compact = pem_to_compact_public_key(pem_or_compact)
    try:
        der = base64.b64decode(compact, validate=True)
    except Exception as exc:
        raise SigningError(f"Invalid base64 in public key: {exc}") from exc
    return "sha256:" + hashlib.sha256(der).hexdigest()


def sign_digest_rsa2048(digest_32: bytes, private_key_path: Path) -> bytes:
    """Sign a raw 32-byte SHA-256 digest with RSA-2048 PKCS#1 v1.5 (256-byte raw signature)."""
    if len(digest_32) != 32:
        raise SigningError(f"Expected 32-byte SHA-256 digest, got {len(digest_32)} bytes")
    # Validate private key is RSA-2048 before signing.
    extract_public_key_pem(private_key_path)
    with tempfile.TemporaryDirectory(prefix="tenzza-sign-") as tmpdir:
        tmp = Path(tmpdir)
        digest_path = tmp / "digest.sha256"
        sig_path = tmp / "signature.bin"
        digest_path.write_bytes(digest_32)
        proc = _run_openssl(
            [
                "pkeyutl",
                "-sign",
                "-inkey",
                str(private_key_path),
                "-pkeyopt",
                "digest:sha256",
                "-in",
                str(digest_path),
                "-out",
                str(sig_path),
            ]
        )
        if proc.returncode != 0:
            raise SigningError(
                f"openssl pkeyutl -sign failed: {proc.stderr.decode('utf-8', errors='replace').strip()}"
            )
        signature = sig_path.read_bytes()
    if len(signature) != SIGNATURE_SIZE:
        raise SigningError(
            f"Expected {SIGNATURE_SIZE}-byte RSA-2048 signature, got {len(signature)} bytes"
        )
    return signature


def verify_digest_rsa2048(digest_32: bytes, signature_256: bytes, public_key_pem: str) -> bool:
    """Verify a raw 256-byte RSA-2048 signature against a raw 32-byte SHA-256 digest."""
    if len(digest_32) != 32 or len(signature_256) != SIGNATURE_SIZE:
        return False
    canonical_pem = _validate_rsa2048_public_pem(public_key_pem, "public_key")
    with tempfile.TemporaryDirectory(prefix="tenzza-verify-") as tmpdir:
        tmp = Path(tmpdir)
        pub_path = tmp / "public.pem"
        digest_path = tmp / "digest.sha256"
        sig_path = tmp / "signature.bin"
        pub_path.write_text(canonical_pem, encoding="ascii", newline="\n")
        digest_path.write_bytes(digest_32)
        sig_path.write_bytes(signature_256)
        proc = _run_openssl(
            [
                "pkeyutl",
                "-verify",
                "-pubin",
                "-inkey",
                str(pub_path),
                "-pkeyopt",
                "digest:sha256",
                "-in",
                str(digest_path),
                "-sigfile",
                str(sig_path),
            ]
        )
        return proc.returncode == 0


def _atomic_write_bytes(dest: Path, data: bytes, *, mode: int = 0o644) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp-", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy_file(src: Path, dest: Path, *, mode: int = 0o644) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp-", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh_out, src.open("rb") as fh_in:
            shutil.copyfileobj(fh_in, fh_out, CHUNK_SIZE)
            fh_out.flush()
            os.fsync(fh_out.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(dest: Path, text: str, *, mode: int = 0o644) -> None:
    normalized = text.replace("\r\n", "\n")
    _atomic_write_bytes(dest, normalized.encode("utf-8"), mode=mode)


def _compress_file_deterministic_gzip(src: Path, dst: Path, *, mode: int = 0o644) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp-", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as raw_out:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=0) as gz_out:
                with src.open("rb") as fh_in:
                    while True:
                        chunk = fh_in.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        gz_out.write(chunk)
            raw_out.flush()
            os.fsync(raw_out.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _decompress_gzip_to_path(src_gz: Path, dst: Path) -> tuple[bytes, int]:
    """Stream-decompress gzip file to dst, returning (raw_sha256_32, uncompressed_size)."""
    hasher = hashlib.sha256()
    total = 0
    with gzip.open(src_gz, "rb") as gz_in, dst.open("wb") as fh_out:
        while True:
            chunk = gz_in.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            fh_out.write(chunk)
            total += len(chunk)
    return hasher.digest(), total


def _hash_decompressed_gzip(src_gz: Path) -> tuple[bytes, int]:
    """Stream-hash decompressed gzip bytes purely in memory without writing to disk."""
    hasher = hashlib.sha256()
    total = 0
    with gzip.open(src_gz, "rb") as gz_in:
        while True:
            chunk = gz_in.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return hasher.digest(), total


def sign_extension_file(
    extension_path: Path,
    private_key_path: Path,
    *,
    output_path: Path | None = None,
    public_key_path: Path | None = None,
) -> dict[str, Any]:
    """Sign a DuckDB extension binary in place by overwriting [file_size - 256, file_size)."""
    meta = parse_extension_footer(extension_path, require_custom_section_header=True)
    original_size = meta.file_size
    digest = compute_extension_two_level_hash(extension_path, require_custom_section_header=True)
    signature = sign_digest_rsa2048(digest, private_key_path)

    pub_pem = (
        extract_public_key_pem(public_key_path)
        if public_key_path is not None
        else extract_public_key_pem(private_key_path)
    )

    # Verify signature BEFORE mutating any destination file (fail closed atomically).
    if not verify_digest_rsa2048(digest, signature, pub_pem):
        raise SigningError(
            "Pre-write signature verification failed: public key does not match private key "
            "(destination left untouched)"
        )

    target = output_path if output_path is not None else extension_path
    in_place = target.resolve() == extension_path.resolve()

    if in_place:
        with target.open("r+b") as fh:
            fh.seek(original_size - SIGNATURE_SIZE)
            written = fh.write(signature)
            fh.flush()
            os.fsync(fh.fileno())
        if written != SIGNATURE_SIZE:
            raise SigningError(f"Short signature write: expected {SIGNATURE_SIZE}, wrote {written}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=str(target.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            shutil.copyfile(extension_path, tmp_path)
            with tmp_path.open("r+b") as fh:
                fh.seek(original_size - SIGNATURE_SIZE)
                fh.write(signature)
                fh.flush()
                os.fsync(fh.fileno())
            shutil.copymode(extension_path, tmp_path)
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    final_size = target.stat().st_size
    if final_size != original_size:
        raise SigningError(
            f"In-place signing invariant violated: size changed from {original_size} to {final_size}"
        )

    # Built-in post-sign self-check.
    verification = verify_extension_file(target, [pub_pem])
    if not verification["ok"]:
        raise SigningError(f"Post-sign self-verification failed for '{target}': {verification['error']}")

    return {
        "ok": True,
        "path": str(target),
        "file_size": final_size,
        "in_place": in_place,
        "two_level_sha256": digest.hex(),
        "public_key_fingerprint": public_key_fingerprint(pub_pem),
        "metadata": meta.to_dict(),
    }


def verify_extension_file(
    path: Path,
    public_key_pems: Sequence[str],
    *,
    require_custom_section_header: bool = True,
) -> dict[str, Any]:
    """Verify a .duckdb_extension or .duckdb_extension.gz file against one or more RSA-2048 public keys."""
    if not path.is_file():
        return {"ok": False, "path": str(path), "error": f"File not found: {path}"}
    if not public_key_pems:
        return {"ok": False, "path": str(path), "error": "No public keys provided for verification"}

    is_gz = path.name.endswith(".gz")
    try:
        with tempfile.TemporaryDirectory(prefix="tenzza-ext-verify-") as tmpdir:
            if is_gz:
                raw_ext = Path(tmpdir) / path.name[:-3]
                _decompress_gzip_to_path(path, raw_ext)
            else:
                raw_ext = path

            meta = parse_extension_footer(
                raw_ext,
                require_custom_section_header=require_custom_section_header,
            )
            digest = compute_extension_two_level_hash(
                raw_ext,
                require_custom_section_header=require_custom_section_header,
            )
            matched_fp: str | None = None
            for pub_pem in public_key_pems:
                if verify_digest_rsa2048(digest, meta.signature, pub_pem):
                    matched_fp = public_key_fingerprint(pub_pem)
                    break

            if matched_fp is None:
                return {
                    "ok": False,
                    "path": str(path),
                    "two_level_sha256": digest.hex(),
                    "metadata": meta.to_dict(),
                    "error": "RSA-2048 signature verification failed against all provided public keys",
                }
            return {
                "ok": True,
                "path": str(path),
                "compressed": is_gz,
                "two_level_sha256": digest.hex(),
                "matched_key_fingerprint": matched_fp,
                "metadata": meta.to_dict(),
            }
    except Exception as exc:
        return {"ok": False, "path": str(path), "error": str(exc)}


def generate_repo_metadata(
    repo_root: Path,
    repository_url: str,
    *,
    public_key_paths: Sequence[Path] = (),
    private_key_paths: Sequence[Path] = (),
    allow_http: bool = False,
) -> dict[str, Any]:
    """Generate ``<repo_root>/.well-known/duckdb-extension-repo.json`` per DuckDB v2.0.1 spec."""
    url = repository_url.strip().rstrip("/")
    if not url:
        raise SigningError("repository_url must not be empty")
    if not allow_http and not url.startswith("https://"):
        raise SigningError(
            f"repository_url must start with 'https://' for DuckDB host resolution (got '{url}'; "
            "pass --allow-http only for local test fixtures)"
        )

    keys: list[str] = []
    seen_compact: set[str] = set()
    for path in list(public_key_paths) + list(private_key_paths):
        pem = extract_public_key_pem(path)
        compact = pem_to_compact_public_key(pem)
        if compact not in seen_compact:
            seen_compact.add(compact)
            keys.append(pem)

    if not keys:
        raise SigningError("At least one --public-key or --private-key is required")

    payload = {
        "version": METADATA_FORMAT_VERSION,
        "repository_url": url,
        "signature_keys": keys,
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    if len(encoded.encode("utf-8")) > MAX_METADATA_FILE_SIZE:
        raise SigningError(
            f"Repository metadata exceeds DuckDB MAX_METADATA_FILE_SIZE ({MAX_METADATA_FILE_SIZE} bytes)"
        )

    dest = repo_root / METADATA_REL_PATH
    _atomic_write_text(dest, encoded)
    return {
        "ok": True,
        "metadata_path": str(dest),
        "version": METADATA_FORMAT_VERSION,
        "repository_url": url,
        "key_fingerprints": [public_key_fingerprint(k) for k in keys],
    }


def load_repo_metadata(repo_root: Path) -> tuple[dict[str, Any], list[str]]:
    """Read and validate ``/.well-known/duckdb-extension-repo.json``, returning (doc, canonical_pems)."""
    meta_path = repo_root / METADATA_REL_PATH
    if not meta_path.is_file():
        raise SigningError(f"Missing repository metadata file: {meta_path}")
    raw = meta_path.read_bytes()
    if len(raw) > MAX_METADATA_FILE_SIZE:
        raise SigningError(
            f"Repository metadata '{meta_path}' exceeds {MAX_METADATA_FILE_SIZE} bytes ({len(raw)})"
        )
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise SigningError(f"Invalid JSON in '{meta_path}': {exc}") from exc
    if not isinstance(doc, dict):
        raise SigningError(f"Expected JSON object in '{meta_path}'")
    version = doc.get("version")
    if type(version) is not int or version != METADATA_FORMAT_VERSION:
        raise SigningError(
            f"Unsupported repository metadata version in '{meta_path}': expected {METADATA_FORMAT_VERSION}, got {version!r}"
        )
    repo_url = doc.get("repository_url")
    if not isinstance(repo_url, str) or not repo_url.strip():
        raise SigningError(f"Missing or invalid 'repository_url' in '{meta_path}'")
    raw_keys = doc.get("signature_keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise SigningError(f"Missing or empty 'signature_keys' list in '{meta_path}'")

    canonical_pems: list[str] = []
    for idx, entry in enumerate(raw_keys):
        if not isinstance(entry, str) or not entry.strip():
            raise SigningError(f"Invalid key at signature_keys[{idx}] in '{meta_path}'")
        pem = entry if PEM_HEADER in entry else compact_to_pem_public_key(entry)
        canonical_pems.append(_validate_rsa2048_public_pem(pem, f"{meta_path}#signature_keys[{idx}]"))
    return doc, canonical_pems


def publish_extension(
    *,
    extension_path: Path,
    repo_root: Path,
    duckdb_version: str,
    platform: str,
    extension_name: str,
    private_key_path: Path | None = None,
    public_key_path: Path | None = None,
    already_signed: bool = False,
    extension_version: str | None = None,
    publish_versioned: bool = False,
    allow_metadata_mismatch: bool = False,
    repository_url: str | None = None,
    allow_http: bool = False,
) -> dict[str, Any]:
    """Sign (unless --already-signed) and publish an extension .gz into DuckDB's exact repo layout."""
    norm_version = normalize_duckdb_version(duckdb_version)
    norm_platform = _validate_path_segment(platform.strip(), "platform")
    norm_name = _validate_path_segment(extension_name.strip(), "extension_name")

    meta = parse_extension_footer(extension_path, require_custom_section_header=True)
    if not allow_metadata_mismatch:
        if meta.platform and meta.platform != norm_platform:
            raise SigningError(
                f"Extension footer platform '{meta.platform}' does not match --platform '{norm_platform}' "
                "(pass --allow-metadata-mismatch to override)"
            )
        if meta.abi_type in ("", "CPP", "C_STRUCT_UNSTABLE") and meta.duckdb_version:
            if meta.duckdb_version != norm_version:
                raise SigningError(
                    f"Extension footer duckdb_version '{meta.duckdb_version}' does not match "
                    f"--duckdb-version '{norm_version}' (pass --allow-metadata-mismatch to override)"
                )

    if already_signed:
        if public_key_path is not None:
            pub_pem = extract_public_key_pem(public_key_path)
        elif private_key_path is not None:
            pub_pem = extract_public_key_pem(private_key_path)
        else:
            raise SigningError("--already-signed requires --public-key or --private-key for verification")
    else:
        if private_key_path is None:
            raise SigningError("--private-key is required unless --already-signed is specified")
        pub_pem = (
            extract_public_key_pem(public_key_path)
            if public_key_path is not None
            else extract_public_key_pem(private_key_path)
        )

    latest_rel = Path(norm_version) / norm_platform / f"{norm_name}.duckdb_extension.gz"
    latest_dest = repo_root / latest_rel
    published_paths: list[str] = []

    with tempfile.TemporaryDirectory(prefix="tenzza-pub-ext-") as tmpdir:
        staged_ext = Path(tmpdir) / f"{norm_name}.duckdb_extension"
        if already_signed:
            shutil.copyfile(extension_path, staged_ext)
            check = verify_extension_file(staged_ext, [pub_pem])
            if not check["ok"]:
                raise SigningError(f"Pre-signed extension failed verification: {check['error']}")
            sign_info = {
                "two_level_sha256": check["two_level_sha256"],
                "public_key_fingerprint": check["matched_key_fingerprint"],
            }
        else:
            assert private_key_path is not None
            sign_info = sign_extension_file(
                extension_path,
                private_key_path,
                output_path=staged_ext,
                public_key_path=public_key_path,
            )

        _compress_file_deterministic_gzip(staged_ext, latest_dest)
        published_paths.append(str(latest_dest))

        # Verify published compressed artifact round-trips cleanly.
        gz_check = verify_extension_file(latest_dest, [pub_pem])
        if not gz_check["ok"]:
            raise SigningError(f"Published gzip artifact failed verification: {gz_check['error']}")

        versioned_dest: Path | None = None
        if publish_versioned:
            ext_ver = (extension_version or meta.extension_version).strip()
            if not ext_ver:
                raise SigningError(
                    "--publish-versioned requires --extension-version or non-empty FIELD4 extension_version"
                )
            norm_ext_ver = _validate_path_segment(ext_ver, "extension_version")
            versioned_rel = (
                Path(norm_name) / norm_ext_ver / norm_version / norm_platform / f"{norm_name}.duckdb_extension.gz"
            )
            versioned_dest = repo_root / versioned_rel
            _atomic_copy_file(latest_dest, versioned_dest)
            published_paths.append(str(versioned_dest))

    meta_result: dict[str, Any] | None = None
    if repository_url is not None:
        meta_result = generate_repo_metadata(
            repo_root,
            repository_url,
            public_key_paths=(public_key_path,) if public_key_path else (),
            private_key_paths=(private_key_path,) if private_key_path else (),
            allow_http=allow_http,
        )

    return {
        "ok": True,
        "extension_name": norm_name,
        "duckdb_version": norm_version,
        "platform": norm_platform,
        "latest_path": str(latest_dest),
        "latest_rel_url": "/" + latest_rel.as_posix(),
        "published_paths": published_paths,
        "gz_size_bytes": latest_dest.stat().st_size,
        "uncompressed_size_bytes": meta.file_size,
        "two_level_sha256": sign_info["two_level_sha256"],
        "public_key_fingerprint": sign_info["public_key_fingerprint"],
        "repository_metadata": meta_result,
    }


def _default_engine_lib_name(platform: str, input_path: Path) -> str:
    if input_path.name.endswith(".dylib") or platform.startswith("osx_") or "darwin" in platform:
        return "libtenzza_engine.dylib"
    return "libtenzza_engine.so"


def publish_engine(
    *,
    engine_path: Path,
    repo_root: Path,
    release: str,
    abi: str,
    platform: str,
    backend: str,
    private_key_path: Path,
    public_key_path: Path | None = None,
    library_filename: str | None = None,
) -> dict[str, Any]:
    """Compress, hash, and RSA-2048 sign a sidecar libtenzza_engine artifact.

    Signing convention (shared with S5 runtime auto-fetcher):
      - Compute SHA-256 over the compressed ``.gz`` bytes as streamed on the wire.
      - Sign the raw 32-byte SHA-256 of ``.gz`` with ``openssl pkeyutl -sign -pkeyopt digest:sha256``
        to produce an exact 256-byte raw ``.gz.sig`` file.
      - Emit ``.gz.sha256`` (``<hex>  <filename>.gz``), per-backend ``manifest.json``,
        and an aggregated release/ABI index at ``engines/v<release>/v<abi>/manifest.json``.
    """
    if not engine_path.is_file():
        raise SigningError(f"Engine library does not exist: {engine_path}")

    norm_release = normalize_v_tag(release, "release")
    if not _ABI_VERSION_RE.match(abi.strip()):
        raise SigningError(f"Invalid ABI version '{abi}': expected e.g. '1.6' or 'v1.6'")
    norm_abi = normalize_v_tag(abi, "abi")
    norm_platform = _validate_path_segment(platform.strip(), "platform")
    norm_backend = _validate_path_segment(backend.strip(), "backend")

    lib_name = library_filename or _default_engine_lib_name(norm_platform, engine_path)
    _validate_path_segment(lib_name, "library_filename")
    if not (lib_name.endswith(".so") or lib_name.endswith(".dylib")):
        raise SigningError(f"Engine library filename must end with .so or .dylib (got '{lib_name}')")

    abi_root = repo_root / "engines" / norm_release / norm_abi
    artifact_dir = abi_root / norm_platform / norm_backend
    index_path = abi_root / "manifest.json"

    gz_name = f"{lib_name}.gz"
    sha_name = f"{gz_name}.sha256"
    sig_name = f"{gz_name}.sig"

    gz_path = artifact_dir / gz_name
    sha_path = artifact_dir / sha_name
    sig_path = artifact_dir / sig_name
    manifest_path = artifact_dir / "manifest.json"

    # Validate existing index manifest and keys/signature BEFORE mutating destination files.
    if index_path.is_file():
        try:
            index_doc = json.loads(index_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SigningError(f"Corrupt existing release manifest index '{index_path}': {exc}") from exc
        if not isinstance(index_doc, dict) or not isinstance(index_doc.get("artifacts"), dict):
            raise SigningError(f"Corrupt existing release manifest index: {index_path}")
    else:
        index_doc = {
            "schema_version": ENGINE_MANIFEST_SCHEMA_VERSION,
            "release": norm_release,
            "abi": norm_abi,
            "signed_target": SIGNED_ENGINE_TARGET,
            "signature_algorithm": SIGNATURE_ALGORITHM,
            "artifacts": {},
        }

    pub_pem = (
        extract_public_key_pem(public_key_path)
        if public_key_path is not None
        else extract_public_key_pem(private_key_path)
    )
    key_fp = public_key_fingerprint(pub_pem)

    uncompressed_sha_raw = compute_file_sha256(engine_path)
    uncompressed_size = engine_path.stat().st_size

    with tempfile.TemporaryDirectory(prefix="tenzza-pub-eng-") as tmpdir:
        staged_gz = Path(tmpdir) / gz_name
        _compress_file_deterministic_gzip(engine_path, staged_gz)
        gz_sha_raw = compute_file_sha256(staged_gz)
        gz_sha_hex = gz_sha_raw.hex()
        gz_size = staged_gz.stat().st_size

        signature = sign_digest_rsa2048(gz_sha_raw, private_key_path)
        if not verify_digest_rsa2048(gz_sha_raw, signature, pub_pem):
            raise SigningError(
                "Pre-write engine signature verification failed: public key does not match private key "
                "(destination left untouched)"
            )

        artifact_dir.mkdir(parents=True, exist_ok=True)
        _atomic_copy_file(staged_gz, gz_path)

    _atomic_write_text(sha_path, f"{gz_sha_hex}  {gz_name}\n")
    _atomic_write_bytes(sig_path, signature)

    artifact_manifest = {
        "schema_version": ENGINE_MANIFEST_SCHEMA_VERSION,
        "release": norm_release,
        "abi": norm_abi,
        "platform": norm_platform,
        "backend": norm_backend,
        "library_filename": lib_name,
        "artifact": gz_name,
        "sha256_file": sha_name,
        "sig_file": sig_name,
        "signed_target": SIGNED_ENGINE_TARGET,
        "signature_algorithm": SIGNATURE_ALGORITHM,
        "sha256_gz": gz_sha_hex,
        "sha256_uncompressed": uncompressed_sha_raw.hex(),
        "size_gz": gz_size,
        "size_uncompressed": uncompressed_size,
        "public_key_fingerprint": key_fp,
    }
    _atomic_write_text(manifest_path, json.dumps(artifact_manifest, indent=2, sort_keys=True) + "\n")

    artifact_key = f"{norm_platform}/{norm_backend}"
    rel_prefix = f"{norm_platform}/{norm_backend}"
    index_doc["artifacts"][artifact_key] = {
        "platform": norm_platform,
        "backend": norm_backend,
        "library_filename": lib_name,
        "path": f"{rel_prefix}/{gz_name}",
        "sha256_path": f"{rel_prefix}/{sha_name}",
        "sig_path": f"{rel_prefix}/{sig_name}",
        "manifest_path": f"{rel_prefix}/manifest.json",
        "sha256_gz": gz_sha_hex,
        "sha256_uncompressed": uncompressed_sha_raw.hex(),
        "size_gz": gz_size,
        "size_uncompressed": uncompressed_size,
        "public_key_fingerprint": key_fp,
    }
    _atomic_write_text(index_path, json.dumps(index_doc, indent=2, sort_keys=True) + "\n")

    # Built-in post-publish verification.
    check = verify_engine_artifact(artifact_dir, [pub_pem])
    if not check["ok"]:
        raise SigningError(f"Post-publish engine artifact verification failed: {check['error']}")

    return {
        "ok": True,
        "artifact_dir": str(artifact_dir),
        "gz_path": str(gz_path),
        "sha256_path": str(sha_path),
        "sig_path": str(sig_path),
        "manifest_path": str(manifest_path),
        "index_manifest_path": str(index_path),
        "rel_url": f"/engines/{norm_release}/{norm_abi}/{norm_platform}/{norm_backend}/{gz_name}",
        "manifest": artifact_manifest,
    }


def verify_engine_artifact(
    artifact_dir: Path,
    public_key_pems: Sequence[str],
) -> dict[str, Any]:
    """Verify a published engine artifact directory (.gz, .gz.sha256, .gz.sig, manifest.json)."""
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "path": str(artifact_dir), "error": f"Missing manifest.json in {artifact_dir}"}
    if not public_key_pems:
        return {"ok": False, "path": str(artifact_dir), "error": "No public keys provided for verification"}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise SigningError("manifest.json must be a JSON object")
        if manifest.get("schema_version") != ENGINE_MANIFEST_SCHEMA_VERSION:
            raise SigningError(f"Unsupported engine manifest schema_version: {manifest.get('schema_version')!r}")
        if manifest.get("signed_target") != SIGNED_ENGINE_TARGET:
            raise SigningError(f"Unsupported signed_target: {manifest.get('signed_target')!r}")

        lib_name = _validate_path_segment(str(manifest["library_filename"]), "manifest.library_filename")
        if not (lib_name.endswith(".so") or lib_name.endswith(".dylib")):
            raise SigningError(f"Invalid manifest.library_filename '{lib_name}': must end with .so or .dylib")
        gz_name = _validate_path_segment(str(manifest["artifact"]), "manifest.artifact")
        sha_name = _validate_path_segment(str(manifest["sha256_file"]), "manifest.sha256_file")
        sig_name = _validate_path_segment(str(manifest["sig_file"]), "manifest.sig_file")

        gz_path = artifact_dir / gz_name
        sha_path = artifact_dir / sha_name
        sig_path = artifact_dir / sig_name
        for required in (gz_path, sha_path, sig_path):
            if not required.is_file():
                raise SigningError(f"Missing required engine artifact file: {required}")

        actual_gz_size = gz_path.stat().st_size
        if actual_gz_size != manifest.get("size_gz"):
            raise SigningError(
                f"Compressed size mismatch for '{gz_path}': expected {manifest.get('size_gz')}, got {actual_gz_size}"
            )

        gz_sha_raw = compute_file_sha256(gz_path)
        gz_sha_hex = gz_sha_raw.hex()
        if gz_sha_hex != manifest.get("sha256_gz"):
            raise SigningError(
                f"Compressed SHA-256 mismatch for '{gz_path}': manifest={manifest.get('sha256_gz')}, actual={gz_sha_hex}"
            )

        sha_line = sha_path.read_text(encoding="utf-8").strip()
        sha_parts = sha_line.split()
        if len(sha_parts) < 2 or sha_parts[0] != gz_sha_hex or sha_parts[-1] != gz_name:
            raise SigningError(
                f"Checksum sidecar '{sha_path}' does not match '{gz_name}' digest {gz_sha_hex}"
            )

        sig_bytes = sig_path.read_bytes()
        if len(sig_bytes) != SIGNATURE_SIZE:
            raise SigningError(
                f"Signature '{sig_path}' must be exactly {SIGNATURE_SIZE} bytes, got {len(sig_bytes)}"
            )

        matched_fp: str | None = None
        for pub_pem in public_key_pems:
            if verify_digest_rsa2048(gz_sha_raw, sig_bytes, pub_pem):
                matched_fp = public_key_fingerprint(pub_pem)
                break
        if matched_fp is None:
            raise SigningError(f"RSA-2048 signature verification failed for '{gz_path}'")

        expected_fp = manifest.get("public_key_fingerprint")
        if expected_fp and expected_fp != matched_fp:
            raise SigningError(
                f"Manifest public_key_fingerprint mismatch: manifest={expected_fp}, verified={matched_fp}"
            )

        uncomp_sha_raw, uncomp_size = _hash_decompressed_gzip(gz_path)
        if uncomp_size != manifest.get("size_uncompressed"):
            raise SigningError(
                f"Uncompressed size mismatch: expected {manifest.get('size_uncompressed')}, got {uncomp_size}"
            )
        if uncomp_sha_raw.hex() != manifest.get("sha256_uncompressed"):
            raise SigningError(
                "Uncompressed SHA-256 mismatch: "
                f"expected {manifest.get('sha256_uncompressed')}, got {uncomp_sha_raw.hex()}"
            )

        return {
            "ok": True,
            "path": str(artifact_dir),
            "gz_path": str(gz_path),
            "sha256_gz": gz_sha_hex,
            "matched_key_fingerprint": matched_fp,
        }
    except Exception as exc:
        return {"ok": False, "path": str(artifact_dir), "error": str(exc)}


def verify_repository(
    repo_root: Path,
    *,
    public_key_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Verify repository metadata, every published extension .gz, and every engine artifact."""
    errors: list[str] = []
    report: dict[str, Any] = {
        "repo_root": str(repo_root),
        "metadata": None,
        "extensions": [],
        "engines": [],
        "errors": errors,
    }

    try:
        meta_doc, meta_pems = load_repo_metadata(repo_root)
        report["metadata"] = {
            "ok": True,
            "version": meta_doc["version"],
            "repository_url": meta_doc["repository_url"],
            "key_fingerprints": [public_key_fingerprint(p) for p in meta_pems],
        }
    except Exception as exc:
        meta_pems = []
        errors.append(str(exc))

    trusted_pems = (
        [extract_public_key_pem(p) for p in public_key_paths] if public_key_paths else meta_pems
    )
    if not trusted_pems:
        errors.append("No trusted RSA-2048 public keys available for repository verification")
        report["ok"] = False
        return report

    for ext_file in sorted(repo_root.rglob("*.duckdb_extension.gz")):
        res = verify_extension_file(ext_file, trusted_pems)
        report["extensions"].append(res)
        if not res["ok"]:
            errors.append(f"Extension verification failed ({ext_file}): {res.get('error')}")

    engines_root = repo_root / "engines"
    if engines_root.is_dir():
        for manifest_file in sorted(engines_root.rglob("manifest.json")):
            try:
                doc = json.loads(manifest_file.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Invalid engine manifest JSON ({manifest_file}): {exc}")
                continue
            if isinstance(doc, dict) and "artifact" in doc:
                res = verify_engine_artifact(manifest_file.parent, trusted_pems)
                report["engines"].append(res)
                if not res["ok"]:
                    errors.append(f"Engine artifact verification failed ({manifest_file.parent}): {res.get('error')}")
            elif isinstance(doc, dict) and isinstance(doc.get("artifacts"), dict):
                abi_dir = manifest_file.parent
                for key, entry in sorted(doc["artifacts"].items()):
                    if not isinstance(entry, dict) or not isinstance(entry.get("manifest_path"), str):
                        errors.append(f"Invalid engine index entry '{key}' in {manifest_file}")
                        continue
                    target_manifest = (abi_dir / entry["manifest_path"]).resolve()
                    try:
                        target_manifest.relative_to(abi_dir.resolve())
                    except ValueError:
                        errors.append(f"Engine index entry '{key}' escapes {abi_dir}: {entry['manifest_path']}")
                        continue
                    if not target_manifest.is_file():
                        errors.append(f"Engine index entry '{key}' missing manifest: {target_manifest}")
                        continue
                    try:
                        child_doc = json.loads(target_manifest.read_text(encoding="utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        errors.append(f"Invalid child manifest JSON ({target_manifest}): {exc}")
                        continue
                    if not isinstance(child_doc, dict):
                        errors.append(f"Expected JSON object in child manifest: {target_manifest}")
                        continue
                    if entry.get("sha256_gz") != child_doc.get("sha256_gz") or entry.get("size_gz") != child_doc.get("size_gz"):
                        errors.append(
                            f"Engine index entry '{key}' in {manifest_file} disagrees with {target_manifest}"
                        )
            else:
                errors.append(f"Unrecognized manifest.json schema under engines/: {manifest_file}")

    report["ok"] = len(errors) == 0
    return report


def _emit_output(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        status = "OK" if payload.get("ok") else "FAIL"
        summary_parts = [f"[sign_and_publish_repo] {status}"]
        for key in (
            "path",
            "latest_path",
            "gz_path",
            "metadata_path",
            "repo_root",
            "public_key_fingerprint",
            "matched_key_fingerprint",
        ):
            if key in payload and payload[key]:
                summary_parts.append(f"{key}={payload[key]}")
        print(" ".join(summary_parts))
        if payload.get("error"):
            print(f"  ERROR: {payload['error']}", file=sys.stderr)
        for err in payload.get("errors", ()):
            print(f"  ERROR: {err}", file=sys.stderr)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sign DuckDB extensions in place (RSA-2048 over two-level 1 MiB chunked SHA-256), "
            "generate /.well-known/duckdb-extension-repo.json, and publish signed extension & "
            "engine artifacts for custom DuckDB repositories."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sign = sub.add_parser(
        "sign-extension",
        help="Sign a .duckdb_extension binary in place (overwriting the final 256-byte signature slot).",
    )
    p_sign.add_argument("--extension", type=Path, required=True, help="Path to .duckdb_extension binary")
    p_sign.add_argument("--private-key", type=Path, required=True, help="RSA-2048 private key PEM file")
    p_sign.add_argument("--public-key", type=Path, default=None, help="Optional RSA-2048 public key PEM for self-check")
    p_sign.add_argument("--output", type=Path, default=None, help="Optional output path (defaults to in-place)")
    p_sign.add_argument("--json", action="store_true", help="Emit JSON output")

    p_pub_ext = sub.add_parser(
        "publish-extension",
        help="Sign and gzip-publish a .duckdb_extension into /<duckdb_version>/<platform>/<name>.duckdb_extension.gz.",
    )
    p_pub_ext.add_argument("--extension", type=Path, required=True, help="Path to .duckdb_extension binary")
    p_pub_ext.add_argument("--repo-root", type=Path, required=True, help="Local output root of repository tree")
    p_pub_ext.add_argument("--duckdb-version", required=True, help="DuckDB version tag (e.g. v2.0.1 or v1.3.0)")
    p_pub_ext.add_argument("--platform", required=True, help="DuckDB platform (e.g. linux_amd64, osx_arm64)")
    p_pub_ext.add_argument("--extension-name", default="tenzza", help="Extension name (default: tenzza)")
    p_pub_ext.add_argument("--private-key", type=Path, default=None, help="RSA-2048 private key PEM file")
    p_pub_ext.add_argument("--public-key", type=Path, default=None, help="RSA-2048 public key PEM file")
    p_pub_ext.add_argument("--already-signed", action="store_true", help="Verify pre-signed binary instead of re-signing")
    p_pub_ext.add_argument("--extension-version", default=None, help="Extension version tag for --publish-versioned")
    p_pub_ext.add_argument(
        "--publish-versioned",
        action="store_true",
        help="Also publish /<name>/<ext_version>/<duckdb_version>/<platform>/<name>.duckdb_extension.gz",
    )
    p_pub_ext.add_argument(
        "--allow-metadata-mismatch",
        action="store_true",
        help="Skip cross-checking --platform / --duckdb-version against footer metadata",
    )
    p_pub_ext.add_argument(
        "--repository-url",
        default=None,
        help="Optionally write/update /.well-known/duckdb-extension-repo.json",
    )
    p_pub_ext.add_argument("--allow-http", action="store_true", help="Allow http:// repository URL (local tests only)")
    p_pub_ext.add_argument("--json", action="store_true", help="Emit JSON output")

    p_pub_eng = sub.add_parser(
        "publish-engine",
        help="Compress, checksum, and RSA-2048 sign a libtenzza_engine.{so,dylib} artifact + manifest.json.",
    )
    p_pub_eng.add_argument("--engine", type=Path, required=True, help="Path to libtenzza_engine.{so,dylib}")
    p_pub_eng.add_argument("--repo-root", type=Path, required=True, help="Local output root of repository tree")
    p_pub_eng.add_argument("--release", required=True, help="TenzzaDB release version (e.g. 0.1.0 or v0.1.0)")
    p_pub_eng.add_argument("--abi", default="1.6", help="TenzzaDB C ABI version (default: 1.6)")
    p_pub_eng.add_argument("--platform", required=True, help="Platform (e.g. linux_amd64, osx_arm64)")
    p_pub_eng.add_argument(
        "--backend",
        required=True,
        help="Backend variant (e.g. cuda12-sm_89, cuda12-fatbin, rocm, metal)",
    )
    p_pub_eng.add_argument("--private-key", type=Path, required=True, help="RSA-2048 private key PEM file")
    p_pub_eng.add_argument("--public-key", type=Path, default=None, help="Optional RSA-2048 public key PEM file")
    p_pub_eng.add_argument(
        "--library-filename",
        default=None,
        help="Override target library filename (defaults to libtenzza_engine.so or .dylib)",
    )
    p_pub_eng.add_argument("--json", action="store_true", help="Emit JSON output")

    p_meta = sub.add_parser(
        "generate-metadata",
        help="Generate /.well-known/duckdb-extension-repo.json for DuckDB v2.0+ custom repositories.",
    )
    p_meta.add_argument("--repo-root", type=Path, required=True, help="Local output root of repository tree")
    p_meta.add_argument(
        "--repository-url",
        required=True,
        help="Canonical HTTPS repository URL (e.g. https://extensions.tenzza.io)",
    )
    p_meta.add_argument(
        "--public-key",
        type=Path,
        action="append",
        default=[],
        help="RSA-2048 public key PEM file (repeatable for key rotation)",
    )
    p_meta.add_argument(
        "--private-key",
        type=Path,
        action="append",
        default=[],
        help="RSA-2048 private key PEM file from which to extract the public key (repeatable)",
    )
    p_meta.add_argument("--allow-http", action="store_true", help="Allow http:// repository URL (local tests only)")
    p_meta.add_argument("--json", action="store_true", help="Emit JSON output")

    p_ver = sub.add_parser(
        "verify",
        help="Verify a signed extension, a signed engine artifact directory, or an entire repository tree.",
    )
    group = p_ver.add_mutually_exclusive_group(required=True)
    group.add_argument("--extension", type=Path, help="Verify a .duckdb_extension or .duckdb_extension.gz file")
    group.add_argument("--engine-dir", type=Path, help="Verify an engine artifact directory containing manifest.json")
    group.add_argument("--repo-root", type=Path, help="Verify metadata, all extensions, and all engines under repo root")
    p_ver.add_argument(
        "--public-key",
        type=Path,
        action="append",
        default=[],
        help="RSA-2048 public key PEM file (repeatable; optional when --repo-root has metadata)",
    )
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "sign-extension":
            result = sign_extension_file(
                args.extension,
                args.private_key,
                output_path=args.output,
                public_key_path=args.public_key,
            )
        elif args.command == "publish-extension":
            result = publish_extension(
                extension_path=args.extension,
                repo_root=args.repo_root,
                duckdb_version=args.duckdb_version,
                platform=args.platform,
                extension_name=args.extension_name,
                private_key_path=args.private_key,
                public_key_path=args.public_key,
                already_signed=args.already_signed,
                extension_version=args.extension_version,
                publish_versioned=args.publish_versioned,
                allow_metadata_mismatch=args.allow_metadata_mismatch,
                repository_url=args.repository_url,
                allow_http=args.allow_http,
            )
        elif args.command == "publish-engine":
            result = publish_engine(
                engine_path=args.engine,
                repo_root=args.repo_root,
                release=args.release,
                abi=args.abi,
                platform=args.platform,
                backend=args.backend,
                private_key_path=args.private_key,
                public_key_path=args.public_key,
                library_filename=args.library_filename,
            )
        elif args.command == "generate-metadata":
            result = generate_repo_metadata(
                args.repo_root,
                args.repository_url,
                public_key_paths=args.public_key,
                private_key_paths=args.private_key,
                allow_http=args.allow_http,
            )
        elif args.command == "verify":
            if args.repo_root is not None:
                result = verify_repository(args.repo_root, public_key_paths=args.public_key)
            else:
                if not args.public_key:
                    raise SigningError("--public-key is required when verifying --extension or --engine-dir")
                pems = [extract_public_key_pem(p) for p in args.public_key]
                if args.extension is not None:
                    result = verify_extension_file(args.extension, pems)
                else:
                    result = verify_engine_artifact(args.engine_dir, pems)
        else:
            raise SigningError(f"Unknown command: {args.command}")
    except SigningError as exc:
        result = {"ok": False, "error": str(exc)}
        _emit_output(result, getattr(args, "json", False))
        return 1

    _emit_output(result, getattr(args, "json", False))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
