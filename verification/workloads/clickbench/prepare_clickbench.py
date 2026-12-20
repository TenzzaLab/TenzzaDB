from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import tempfile
import urllib.parse
import urllib.request
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Sequence

DEFAULT_SOURCE_URL = "https://datasets.clickhouse.com/hits_compatible/hits.csv.gz"
HTTP_USER_AGENT = "Mozilla/5.0 (compatible; TenzzaDB ClickBench sample preparer)"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "generate_data" / "hits-small-100000.csv"
DEFAULT_SAMPLE_ROWS = 100_000
MAX_SAMPLE_ROWS = 10_000_000
DEFAULT_EXPECTED_COLUMNS = 105


def _source_text(source: os.PathLike[str] | str) -> str:
    return os.fspath(source)


def _is_http_source(source: str) -> bool:
    return urllib.parse.urlparse(source).scheme in {"http", "https"}


def _is_gzip_source(source: str) -> bool:
    parsed = urllib.parse.urlparse(source)
    path = parsed.path if parsed.scheme in {"http", "https"} else source
    return path.lower().endswith(".gz")


@contextmanager
def _open_binary_source(source: os.PathLike[str] | str):
    source_text = _source_text(source)
    if _is_http_source(source_text):
        request = urllib.request.Request(
            source_text,
            headers={"User-Agent": HTTP_USER_AGENT},
        )
        with urllib.request.urlopen(request) as handle:
            yield handle
    else:
        with open(source_text, "rb") as handle:
            yield handle


@contextmanager
def _open_text_source(source: os.PathLike[str] | str):
    source_text = _source_text(source)
    with _open_binary_source(source_text) as binary_handle:
        if _is_gzip_source(source_text):
            with gzip.GzipFile(fileobj=binary_handle) as gzip_handle:
                with io.TextIOWrapper(gzip_handle, encoding="utf-8", newline="") as text_handle:
                    yield text_handle
        else:
            with io.TextIOWrapper(binary_handle, encoding="utf-8", newline="") as text_handle:
                yield text_handle


def iter_csv_rows(source: os.PathLike[str] | str) -> Iterator[list[str]]:
    with _open_text_source(source) as text_handle:
        yield from csv.reader(text_handle)


def iter_csv_prefix_rows(
    source: os.PathLike[str] | str,
    sample_rows: int,
    expected_columns: int = DEFAULT_EXPECTED_COLUMNS,
) -> Iterator[list[str]]:
    if sample_rows < 1:
        raise ValueError("--sample-rows must be >= 1")
    if sample_rows > MAX_SAMPLE_ROWS:
        raise ValueError(
            f"--sample-rows must be <= {MAX_SAMPLE_ROWS}; current acceptance is at 1M"
        )
    if expected_columns < 1:
        raise ValueError("--expected-columns must be >= 1")

    emitted_rows = 0
    with closing(iter_csv_rows(source)) as rows_iter:
        for row_number, row in enumerate(rows_iter, start=1):
            if len(row) != expected_columns:
                raise ValueError(
                    f"expected {expected_columns} columns, got {len(row)} on row {row_number}"
                )
            emitted_rows = row_number
            yield row
            if row_number >= sample_rows:
                break
    if emitted_rows < sample_rows:
        raise ValueError(
            f"source ended before requested {sample_rows} records; found {emitted_rows}"
        )


def sample_csv_rows(
    source: os.PathLike[str] | str,
    sample_rows: int,
    expected_columns: int = DEFAULT_EXPECTED_COLUMNS,
) -> list[list[str]]:
    return list(
        iter_csv_prefix_rows(
            source=source,
            sample_rows=sample_rows,
            expected_columns=expected_columns,
        )
    )


def write_csv_atomic(
    rows: Iterable[Sequence[str]],
    output_path: os.PathLike[str] | str,
    force: bool = False,
) -> int:
    destination = Path(output_path)
    if destination.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing file: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    written_rows = 0

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            delete=False,
            dir=str(destination.parent),
            prefix=f".{destination.name}.",
            suffix=".tmp",
        ) as temp_handle:
            temp_path = Path(temp_handle.name)
            # The writer quotes characters in its line terminator. Include CR
            # so a bare CR inside a field cannot split an output record.
            writer = csv.writer(temp_handle)
            for row in rows:
                writer.writerow(row)
                written_rows += 1
            temp_handle.flush()
            os.fsync(temp_handle.fileno())
        os.replace(temp_path, destination)
    except Exception:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass
        raise
    return written_rows


def prepare_clickbench(
    source: os.PathLike[str] | str = DEFAULT_SOURCE_URL,
    output_path: os.PathLike[str] | str = DEFAULT_OUTPUT_PATH,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    force: bool = False,
    expected_columns: int = DEFAULT_EXPECTED_COLUMNS,
) -> int:
    destination = Path(output_path)
    if destination.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing file: {destination}")

    rows = iter_csv_prefix_rows(
        source=source,
        sample_rows=sample_rows,
        expected_columns=expected_columns,
    )
    return write_csv_atomic(rows, destination, force=force)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream a bounded ClickBench CSV prefix from the official source."
    )
    parser.add_argument(
        "--source",
        default=DEFAULT_SOURCE_URL,
        help="Input CSV or CSV.GZ path/URL. Defaults to the official ClickBench dataset URL.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Destination path for the sampled hits.csv file.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=DEFAULT_SAMPLE_ROWS,
        help="Number of leading rows to copy from the source stream.",
    )
    parser.add_argument(
        "--expected-columns",
        type=int,
        default=DEFAULT_EXPECTED_COLUMNS,
        help="Expected number of columns per ClickBench row.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the destination file if it already exists.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    written_rows = prepare_clickbench(
        source=args.source,
        output_path=args.output,
        sample_rows=args.sample_rows,
        force=args.force,
        expected_columns=args.expected_columns,
    )
    print(
        f"Prepared {written_rows} leading rows from {args.source} -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
