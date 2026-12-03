import os
import tempfile

import pytest


def _databricks_session():
    from databricks.connect import DatabricksSession

    return DatabricksSession.builder.profile("data-health").serverless(True).getOrCreate()


def _local_session():
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.master("local[1]")
        .appName("data-health-ftw-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.sql.warehouse.dir", tempfile.mkdtemp(prefix="spark-warehouse-"))
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    from delta import configure_spark_with_delta_pip

    return configure_spark_with_delta_pip(builder).getOrCreate()


@pytest.fixture(scope="session")
def spark():
    """Databricks Connect when available; otherwise a local Spark session.

    Set DATA_HEALTH_TEST_SPARK=local to force local, or =databricks to force Databricks.
    """
    mode = os.environ.get("DATA_HEALTH_TEST_SPARK", "auto")
    if mode == "databricks":
        session = _databricks_session()
    elif mode == "local":
        session = _local_session()
    else:
        try:
            session = _databricks_session()
        except Exception:
            session = _local_session()
    yield session
