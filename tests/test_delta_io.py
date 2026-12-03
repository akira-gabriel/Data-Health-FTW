import uuid

import pytest

from data_health_ftw.common.delta_io import overwrite_snapshot, overwrite_table


@pytest.fixture
def local_delta(spark):
    if not str(spark.conf.get("spark.master", "")).startswith("local"):
        pytest.skip("writes tables: only runs on the local Spark session")
    tables = []

    def new_table():
        name = f"t_{uuid.uuid4().hex[:8]}"
        tables.append(name)
        return name

    yield new_table
    for name in tables:
        spark.sql(f"DROP TABLE IF EXISTS {name}")


def _rows(spark, table):
    return sorted((r["d"], r["v"]) for r in spark.table(table).collect())


def test_overwrite_snapshot_creates_the_table_on_first_run(spark, local_delta):
    table = local_delta()
    df = spark.createDataFrame([("2026-01-01", 1)], ["d", "v"])
    overwrite_snapshot(spark, df, table, "d", "2026-01-01")
    assert _rows(spark, table) == [("2026-01-01", 1)]


def test_overwrite_snapshot_rerun_replaces_only_that_day(spark, local_delta):
    table = local_delta()
    day1 = spark.createDataFrame([("2026-01-01", 1)], ["d", "v"])
    day2 = spark.createDataFrame([("2026-01-02", 2)], ["d", "v"])
    overwrite_snapshot(spark, day1, table, "d", "2026-01-01")
    overwrite_snapshot(spark, day2, table, "d", "2026-01-02")

    rerun = spark.createDataFrame([("2026-01-02", 3)], ["d", "v"])
    overwrite_snapshot(spark, rerun, table, "d", "2026-01-02")

    assert _rows(spark, table) == [("2026-01-01", 1), ("2026-01-02", 3)]


def test_overwrite_table_replaces_data_and_schema(spark, local_delta):
    table = local_delta()
    overwrite_table(spark.createDataFrame([("a", 1)], ["d", "v"]), table)
    overwrite_table(spark.createDataFrame([("b",)], ["x"]), table)
    result = spark.table(table)
    assert result.columns == ["x"]
    assert [r["x"] for r in result.collect()] == ["b"]
