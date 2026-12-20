# SPDX-License-Identifier: Apache-2.0
"""Synthetic ClickBench schema generator & 4-layer companion .tzdb generalization tests."""

from __future__ import annotations

import os
import pathlib
import sys

import duckdb

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.generalization.generalization_harness import run_perturbation_suite  # noqa: E402
from verification.generalization.perturbation_queries import (  # noqa: E402
    generate_random_analytical_queries,
    generate_random_perturbations,
    get_all_fixed_queries,
)


# Synthetic ClickBench-Schema Fallback Generator (for CI / no-1M environments)
# ---------------------------------------------------------------------------


def build_synthetic_clickbench_hits_db(
    ref_db: pathlib.Path,
    shell_db: pathlib.Path | None = None,
    tzdb_path: pathlib.Path | None = None,
    n_rows: int = 24_000,
) -> None:
    """Create a realistic ClickBench-schema ``hits`` table (and optional companion ``.tzdb``).

    Populates all columns referenced across all 43 ClickBench queries and all 4 perturbation
    layers so every query returns meaningful non-empty results on synthetic CI runs.
    """
    con = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE hits (
                WatchID BIGINT NOT NULL,
                JavaEnable SMALLINT NOT NULL,
                Title VARCHAR,
                GoodEvent SMALLINT NOT NULL,
                EventTime TIMESTAMP NOT NULL,
                EventDate DATE NOT NULL,
                CounterID INTEGER NOT NULL,
                ClientIP INTEGER NOT NULL,
                RegionID INTEGER NOT NULL,
                UserID BIGINT NOT NULL,
                CounterClass SMALLINT NOT NULL,
                OS SMALLINT NOT NULL,
                UserAgent SMALLINT NOT NULL,
                URL VARCHAR,
                Referer VARCHAR,
                IsRefresh SMALLINT NOT NULL,
                RefererCategoryID SMALLINT NOT NULL,
                RefererRegionID INTEGER NOT NULL,
                URLCategoryID SMALLINT NOT NULL,
                URLRegionID INTEGER NOT NULL,
                ResolutionWidth SMALLINT NOT NULL,
                ResolutionHeight SMALLINT NOT NULL,
                ResolutionDepth SMALLINT NOT NULL,
                FlashMajor SMALLINT NOT NULL,
                FlashMinor SMALLINT NOT NULL,
                FlashMinor2 VARCHAR,
                NetMajor SMALLINT NOT NULL,
                NetMinor SMALLINT NOT NULL,
                UserAgentMajor SMALLINT NOT NULL,
                UserAgentMinor VARCHAR NOT NULL,
                CookieEnable SMALLINT NOT NULL,
                JavascriptEnable SMALLINT NOT NULL,
                IsMobile SMALLINT NOT NULL,
                MobilePhone SMALLINT NOT NULL,
                MobilePhoneModel VARCHAR,
                Params VARCHAR,
                IPNetworkID INTEGER NOT NULL,
                TraficSourceID SMALLINT NOT NULL,
                SearchEngineID SMALLINT NOT NULL,
                SearchPhrase VARCHAR,
                AdvEngineID SMALLINT NOT NULL,
                IsArtifical SMALLINT NOT NULL,
                WindowClientWidth SMALLINT NOT NULL,
                WindowClientHeight SMALLINT NOT NULL,
                ClientTimeZone SMALLINT NOT NULL,
                ClientEventTime TIMESTAMP NOT NULL,
                SilverlightVersion1 SMALLINT NOT NULL,
                SilverlightVersion2 SMALLINT NOT NULL,
                SilverlightVersion3 INTEGER NOT NULL,
                SilverlightVersion4 SMALLINT NOT NULL,
                PageCharset VARCHAR,
                CodeVersion INTEGER NOT NULL,
                IsLink SMALLINT NOT NULL,
                IsDownload SMALLINT NOT NULL,
                IsNotBounce SMALLINT NOT NULL,
                FUniqID BIGINT NOT NULL,
                OriginalURL VARCHAR,
                HID INTEGER NOT NULL,
                IsOldCounter SMALLINT NOT NULL,
                IsEvent SMALLINT NOT NULL,
                IsParameter SMALLINT NOT NULL,
                DontCountHits SMALLINT NOT NULL,
                WithHash SMALLINT NOT NULL,
                HitColor VARCHAR NOT NULL,
                LocalEventTime TIMESTAMP NOT NULL,
                Age SMALLINT NOT NULL,
                Sex SMALLINT NOT NULL,
                Income SMALLINT NOT NULL,
                Interests SMALLINT NOT NULL,
                Robotness SMALLINT NOT NULL,
                RemoteIP INTEGER NOT NULL,
                WindowName INTEGER NOT NULL,
                OpenerName INTEGER NOT NULL,
                HistoryLength SMALLINT NOT NULL,
                BrowserLanguage VARCHAR,
                BrowserCountry VARCHAR,
                SocialNetwork VARCHAR,
                SocialAction VARCHAR,
                HTTPError SMALLINT NOT NULL,
                SendTiming INTEGER NOT NULL,
                DNSTiming INTEGER NOT NULL,
                ConnectTiming INTEGER NOT NULL,
                ResponseStartTiming INTEGER NOT NULL,
                ResponseEndTiming INTEGER NOT NULL,
                FetchTiming INTEGER NOT NULL,
                SocialSourceNetworkID SMALLINT NOT NULL,
                SocialSourcePage VARCHAR,
                ParamPrice BIGINT NOT NULL,
                ParamOrderID VARCHAR,
                ParamCurrency VARCHAR,
                ParamCurrencyID SMALLINT NOT NULL,
                OpenstatServiceName VARCHAR,
                OpenstatCampaignID VARCHAR,
                OpenstatAdID VARCHAR,
                OpenstatSourceID VARCHAR,
                UTMSource VARCHAR,
                UTMMedium VARCHAR,
                UTMCampaign VARCHAR,
                UTMContent VARCHAR,
                UTMTerm VARCHAR,
                FromTag VARCHAR,
                HasGCLID SMALLINT NOT NULL,
                RefererHash BIGINT NOT NULL,
                URLHash BIGINT NOT NULL,
                CLID INTEGER NOT NULL
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO hits
            SELECT
                CASE WHEN i % 40 = 0 THEN CAST((i // 40) % 200 AS BIGINT) ELSE CAST(100000 + i AS BIGINT) END AS WatchID,
                CAST(i % 2 AS SMALLINT) AS JavaEnable,
                CASE
                    WHEN i % 7 = 0 THEN 'Google Daily News ' || CAST(i % 40 AS VARCHAR)
                    WHEN i % 5 = 0 THEN 'Breaking NEWS Update ' || CAST(i % 35 AS VARCHAR)
                    WHEN i % 11 = 0 THEN ''
                    ELSE 'Portal Page ' || CAST(i % 80 AS VARCHAR)
                END AS Title,
                CAST(1 AS SMALLINT) AS GoodEvent,
                TIMESTAMP '2013-07-01 00:00:00' + INTERVAL ((i * 113) % 2592000) SECOND AS EventTime,
                CAST(DATE '2013-07-01' + CAST((i % 30) AS INTEGER) AS DATE) AS EventDate,
                CAST(CASE WHEN i % 3 = 0 THEN 62 ELSE 10 + (i % 45) END AS INTEGER) AS CounterID,
                CAST((i * 131) % 4000 AS INTEGER) AS ClientIP,
                CAST(1 + (i % 120) AS INTEGER) AS RegionID,
                CASE WHEN i = 42 THEN 435090932899640449::BIGINT ELSE CAST(1000000 + (i % 2500) AS BIGINT) END AS UserID,
                CAST(i % 4 AS SMALLINT) AS CounterClass,
                CAST(i % 24 AS SMALLINT) AS OS,
                CAST(i % 20 AS SMALLINT) AS UserAgent,
                CASE
                    WHEN i % 13 = 0 THEN ''
                    WHEN i % 6 = 0 THEN 'https://www.google.com/search?q=item_' || CAST(i % 120 AS VARCHAR)
                    WHEN i % 6 = 1 THEN 'https://yandex.ru/yandsearch?text=q_' || CAST(i % 120 AS VARCHAR)
                    WHEN i % 6 = 2 THEN 'https://m.example.org/news/article_' || CAST(i % 150 AS VARCHAR)
                    WHEN i % 6 = 3 THEN 'https://sub.mail.ru/inbox/msg_' || CAST(i % 100 AS VARCHAR)
                    ELSE 'http://site' || CAST(i % 30 AS VARCHAR) || '.example.net/p/' || CAST(i % 200 AS VARCHAR)
                END AS URL,
                CASE
                    WHEN i % 9 = 0 THEN ''
                    WHEN i % 5 = 0 THEN 'https://www.ref' || CAST(i % 15 AS VARCHAR) || '.com/path/' || CAST(i % 90 AS VARCHAR)
                    WHEN i % 5 = 1 THEN 'https://m.ref' || CAST(i % 15 AS VARCHAR) || '.org/mobile/' || CAST(i % 90 AS VARCHAR)
                    WHEN i % 5 = 2 THEN 'https://sub.ref' || CAST(i % 15 AS VARCHAR) || '.net/s/' || CAST(i % 90 AS VARCHAR)
                    WHEN i % 5 = 3 THEN 'https://cdn.ref' || CAST(i % 15 AS VARCHAR) || '.io/c/' || CAST(i % 90 AS VARCHAR)
                    ELSE 'http://shop.ref' || CAST(i % 15 AS VARCHAR) || '.ru/item?id=' || CAST(i % 90 AS VARCHAR)
                END AS Referer,
                CAST(CASE WHEN i % 8 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS IsRefresh,
                CAST(i % 10 AS SMALLINT) AS RefererCategoryID,
                CAST(i % 50 AS INTEGER) AS RefererRegionID,
                CAST(i % 10 AS SMALLINT) AS URLCategoryID,
                CAST(i % 50 AS INTEGER) AS URLRegionID,
                CAST(640 + (i % 16) * 100 AS SMALLINT) AS ResolutionWidth,
                CAST(480 + (i % 12) * 80 AS SMALLINT) AS ResolutionHeight,
                CAST(24 AS SMALLINT) AS ResolutionDepth,
                CAST(11 AS SMALLINT) AS FlashMajor,
                CAST(i % 9 AS SMALLINT) AS FlashMinor,
                '' AS FlashMinor2,
                CAST(0 AS SMALLINT) AS NetMajor,
                CAST(0 AS SMALLINT) AS NetMinor,
                CAST(10 AS SMALLINT) AS UserAgentMajor,
                '00' AS UserAgentMinor,
                CAST(1 AS SMALLINT) AS CookieEnable,
                CAST(1 AS SMALLINT) AS JavascriptEnable,
                CAST(CASE WHEN i % 5 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS IsMobile,
                CAST(i % 15 AS SMALLINT) AS MobilePhone,
                CASE WHEN i % 4 = 0 THEN '' ELSE 'Model_' || CAST(i % 35 AS VARCHAR) END AS MobilePhoneModel,
                '' AS Params,
                CAST(i % 100 AS INTEGER) AS IPNetworkID,
                CAST(CASE WHEN i % 4 = 0 THEN -1 WHEN i % 4 = 1 THEN 6 ELSE (i % 5) END AS SMALLINT) AS TraficSourceID,
                CAST(CASE WHEN i % 3 = 0 THEN 0 ELSE (i % 25) END AS SMALLINT) AS SearchEngineID,
                CASE WHEN i % 3 = 0 THEN '' ELSE 'phrase_' || CAST(i % 180 AS VARCHAR) END AS SearchPhrase,
                CAST(CASE WHEN i % 4 = 0 THEN 0 ELSE (1 + (i % 12)) END AS SMALLINT) AS AdvEngineID,
                CAST(0 AS SMALLINT) AS IsArtifical,
                CAST(600 + (i % 14) * 100 AS SMALLINT) AS WindowClientWidth,
                CAST(400 + (i % 10) * 80 AS SMALLINT) AS WindowClientHeight,
                CAST(180 AS SMALLINT) AS ClientTimeZone,
                TIMESTAMP '2013-07-01 00:00:00' + INTERVAL ((i * 113) % 2592000) SECOND AS ClientEventTime,
                CAST(0 AS SMALLINT) AS SilverlightVersion1,
                CAST(0 AS SMALLINT) AS SilverlightVersion2,
                CAST(0 AS INTEGER) AS SilverlightVersion3,
                CAST(0 AS SMALLINT) AS SilverlightVersion4,
                'utf-8' AS PageCharset,
                CAST(100 AS INTEGER) AS CodeVersion,
                CAST(CASE WHEN i % 3 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS IsLink,
                CAST(CASE WHEN i % 9 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS IsDownload,
                CAST(1 AS SMALLINT) AS IsNotBounce,
                CAST(i AS BIGINT) AS FUniqID,
                '' AS OriginalURL,
                CAST(i % 1000 AS INTEGER) AS HID,
                CAST(0 AS SMALLINT) AS IsOldCounter,
                CAST(0 AS SMALLINT) AS IsEvent,
                CAST(0 AS SMALLINT) AS IsParameter,
                CAST(CASE WHEN i % 10 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS DontCountHits,
                CAST(0 AS SMALLINT) AS WithHash,
                '0' AS HitColor,
                TIMESTAMP '2013-07-01 00:00:00' + INTERVAL ((i * 113) % 2592000) SECOND AS LocalEventTime,
                CAST(20 + (i % 40) AS SMALLINT) AS Age,
                CAST(i % 2 AS SMALLINT) AS Sex,
                CAST(i % 5 AS SMALLINT) AS Income,
                CAST(i % 16 AS SMALLINT) AS Interests,
                CAST(0 AS SMALLINT) AS Robotness,
                CAST(i % 500 AS INTEGER) AS RemoteIP,
                CAST(0 AS INTEGER) AS WindowName,
                CAST(0 AS INTEGER) AS OpenerName,
                CAST(i % 20 AS SMALLINT) AS HistoryLength,
                CASE WHEN i % 3 = 0 THEN 'en' WHEN i % 3 = 1 THEN 'ru' ELSE 'de' END AS BrowserLanguage,
                CASE WHEN i % 3 = 0 THEN 'US' WHEN i % 3 = 1 THEN 'RU' ELSE 'DE' END AS BrowserCountry,
                '' AS SocialNetwork,
                '' AS SocialAction,
                CAST(200 AS SMALLINT) AS HTTPError,
                CAST(10 AS INTEGER) AS SendTiming,
                CAST(5 AS INTEGER) AS DNSTiming,
                CAST(15 AS INTEGER) AS ConnectTiming,
                CAST(20 AS INTEGER) AS ResponseStartTiming,
                CAST(30 AS INTEGER) AS ResponseEndTiming,
                CAST(40 AS INTEGER) AS FetchTiming,
                CAST(0 AS SMALLINT) AS SocialSourceNetworkID,
                '' AS SocialSourcePage,
                CAST(0 AS BIGINT) AS ParamPrice,
                '' AS ParamOrderID,
                '' AS ParamCurrency,
                CAST(0 AS SMALLINT) AS ParamCurrencyID,
                '' AS OpenstatServiceName,
                '' AS OpenstatCampaignID,
                '' AS OpenstatAdID,
                '' AS OpenstatSourceID,
                '' AS UTMSource,
                '' AS UTMMedium,
                '' AS UTMCampaign,
                '' AS UTMContent,
                '' AS UTMTerm,
                '' AS FromTag,
                CAST(0 AS SMALLINT) AS HasGCLID,
                CASE WHEN i % 20 = 0 THEN 3594120000172545465::BIGINT ELSE CAST(i % 500 AS BIGINT) END AS RefererHash,
                CASE WHEN i % 20 = 0 THEN 2868770270353813622::BIGINT ELSE CAST(i % 500 AS BIGINT) END AS URLHash,
                CAST(i % 100 AS INTEGER) AS CLID
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
        cols = con.execute("DESCRIBE hits").fetchall()
    finally:
        con.close()

    if shell_db is not None and tzdb_path is not None:
        import tenzza

        col_defs = ", ".join(
            f'"{c[0]}" {c[1]}' + (" NOT NULL" if str(c[2]).upper() == "NO" else "") for c in cols
        )
        sh = duckdb.connect(str(shell_db), config={"threads": "2"})
        try:
            sh.execute(f"CREATE TABLE hits ({col_defs})")
            sh.execute("CHECKPOINT")
        finally:
            sh.close()

        os.environ.pop("TENZZA_TZDB_EMIT_AGG_STATS", None)
        dev = detect_gpu_device() or "cpu"
        wcon = tenzza.connect(str(ref_db), mode="auto", device=dev)
        try:
            tz_sql = str(tzdb_path).replace("'", "''")
            wcon.execute(
                f"COPY (SELECT * FROM hits) TO '{tz_sql}' "
                "(FORMAT TENZZA, CODEC 'auto', AGG_STATS false, TABLE_NAME 'hits')"
            )
        finally:
            wcon.close()


# ---------------------------------------------------------------------------


def test_all_four_layers_synthetic_fallback_tzdb_oracle(tmp_path: pathlib.Path) -> None:
    """Always-run CI fallback: verify all 4 layers (59 queries) on synthetic companion .tzdb."""
    ref_db = tmp_path / "hits_ref.duckdb"
    shell_db = tmp_path / "hits.db"
    tzdb_path = tmp_path / "hits.tzdb"
    n_rows = 24_000
    build_synthetic_clickbench_hits_db(ref_db, shell_db=shell_db, tzdb_path=tzdb_path, n_rows=n_rows)

    queries = (
        get_all_fixed_queries(row_count=n_rows)
        + generate_random_perturbations(seed=42, count=10, row_count=n_rows)
        + generate_random_analytical_queries(seed=42, count=10, row_count=n_rows)
    )
    assert len(queries) == 59

    results = run_perturbation_suite(
        queries=queries,
        tenzza_db=shell_db,
        ref_db=ref_db,
        runs=2,
        mode="auto",
        device=detect_gpu_device() or "cpu",
        duckdb_threads=4,
    )
    failures = [f"{r.variant_name}: {r.oracle_reason} | SQL={r.sql}" for r in results if not r.oracle_ok]
    assert not failures, "Synthetic .tzdb oracle mismatches:\n  " + "\n  ".join(failures)
