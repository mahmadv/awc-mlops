#****************************************************************************
# (C) Cloudera, Inc. 2020-2024
#  All rights reserved.
#
#  Applicable Open Source License: GNU Affero General Public License v3.0
#
#  NOTE: Cloudera open source products are modular software products
#  made up of hundreds of individual components, each of which was
#  individually copyrighted.  Each Cloudera open source product is a
#  collective work under U.S. Copyright Law. Your license to use the
#  collective work is as provided in your written agreement with
#  Cloudera.  Used apart from the collective work, this file is
#  licensed for your use pursuant to the open source license
#  identified above.
#
#  This code is provided to you pursuant a written agreement with
#  (i) Cloudera, Inc. or (ii) a third-party authorized to distribute
#  this code. If you do not have a written agreement with Cloudera nor
#  with an authorized and properly licensed third party, you do not
#  have any rights to access nor to use this code.
#
#  Absent a written agreement with Cloudera, Inc. ("Cloudera") to the
#  contrary, A) CLOUDERA PROVIDES THIS CODE TO YOU WITHOUT WARRANTIES OF ANY
#  KIND; (B) CLOUDERA DISCLAIMS ANY AND ALL EXPRESS AND IMPLIED
#  WARRANTIES WITH RESPECT TO THIS CODE, INCLUDING BUT NOT LIMITED TO
#  IMPLIED WARRANTIES OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY AND
#  FITNESS FOR A PARTICULAR PURPOSE; (C) CLOUDERA IS NOT LIABLE TO YOU,
#  AND WILL NOT DEFEND, INDEMNIFY, NOR HOLD YOU HARMLESS FOR ANY CLAIMS
#  ARISING FROM OR RELATED TO THE CODE; AND (D)WITH RESPECT TO YOUR EXERCISE
#  OF ANY RIGHTS GRANTED TO YOU FOR THE CODE, CLOUDERA IS NOT LIABLE FOR ANY
#  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, PUNITIVE OR
#  CONSEQUENTIAL DAMAGES INCLUDING, BUT NOT LIMITED TO, DAMAGES
#  RELATED TO LOST REVENUE, LOST PROFITS, LOSS OF INCOME, LOSS OF
#  BUSINESS ADVANTAGE OR UNAVAILABILITY, OR LOSS OR CORRUPTION OF
#  DATA.
#
#  Original author(s): Paul de Fusco
#  (https://github.com/pdefusco/CML_MLOps_Logistics_Mlflow)
#  Adapted for Cloudera Anywhere Cloud (AWC) on GCP, Python 3.11.
#***************************************************************************/

"""Shared configuration and data-generation helpers for the AWC MLOps HOL."""

import os
import re
from dataclasses import dataclass

import dbldatagen as dg
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LabConfig:
    """Per-participant names, derived from project environment variables."""

    username: str
    connection_name: str

    @property
    def dbname(self) -> str:
        return f"logistics_mlops_{self.username}"

    @property
    def table_name(self) -> str:
        return f"iot_fleet_{self.username}"

    @property
    def table_fqn(self) -> str:
        return f"{self.dbname}.{self.table_name}"


def _sanitize(value: str) -> str:
    """Lowercase, and replace anything outside [a-z0-9_] so names are valid."""
    return re.sub(r"[^0-9a-z_]", "_", value.strip().lower())


def get_config() -> LabConfig:
    """
    Build the lab config from environment variables.

    PROJECT_USER    (optional) user id used to isolate your database/table/model.
    PROJECT_OWNER   (set by the platform) fallback when PROJECT_USER is not set.
    CONNECTION_NAME (required) name of the Spark Data Connection.
    """
    raw_user = os.environ.get("PROJECT_USER") or os.environ.get("PROJECT_OWNER")
    if not raw_user:
        raise EnvironmentError(
            "No user id found. Set the PROJECT_USER project environment variable "
            "(Project Settings > Advanced)."
        )

    connection_name = os.environ.get("CONNECTION_NAME")
    if not connection_name:
        raise EnvironmentError(
            "CONNECTION_NAME is not set. Add it as a project environment variable "
            "(Project Settings > Advanced) using the Data Connection name from "
            "your workshop lead."
        )

    return LabConfig(username=_sanitize(raw_user), connection_name=connection_name)


# ---------------------------------------------------------------------------
# IoT fleet data generation
# ---------------------------------------------------------------------------

class IotDataGen:
    """Generate synthetic IoT fleet data and persist it as an Iceberg table."""

    MANUFACTURERS = ["New World Corp", "AI Inc.", "Hot Data Ltd"]
    EVENT_TYPES = ["system ok", "system malfunction", "gas below 5%", "tires low"]

    def __init__(self, config: LabConfig):
        self.config = config

    def createSparkConnection(self) -> SparkSession:
        """Create a Spark session through the AI Workbench Data Connection."""
        from pyspark import SparkContext
        SparkContext.setSystemProperty("spark.executor.cores", "2")
        SparkContext.setSystemProperty("spark.executor.memory", "4g")

        import cml.data_v1 as cmldata  # available inside AI Workbench runtimes
        conn = cmldata.get_connection(self.config.connection_name)
        return conn.get_spark_session()

    def dataGen(self, spark: SparkSession, data_rows: int = 1440,
                partitions_requested: int = 1, with_label: bool = True) -> DataFrame:
        """
        Build a Spark DataFrame of IoT events: one row per minute for one day,
        spread across data_rows/36 devices.

        with_label=True adds the iot_failure target (~10% positive).
        """
        spec = (
            dg.DataGenerator(spark, name="device_data_set", rows=data_rows,
                             partitions=partitions_requested)
            .withIdOutput()
            .withColumn("internal_device_id", "long", minValue=0x1000000000000,
                        uniqueValues=int(data_rows / 36), omit=True, baseColumnType="hash")
            .withColumn("device_id", "string", format="0x%013x", baseColumn="internal_device_id")
            .withColumn("manufacturer", "string", values=self.MANUFACTURERS,
                        baseColumn="internal_device_id")
            .withColumn("model_ser", "integer", minValue=1, maxValue=11, baseColumn="device_id",
                        baseColumnType="hash", omit=True)
            .withColumn("event_type", "string", values=self.EVENT_TYPES, random=True)
            .withColumn("event_ts", "timestamp", begin="2023-12-01 01:00:00",
                        end="2023-12-01 23:59:00", interval="1 minute", random=False)
            .withColumn("longitude", "float", expr="rand() + -93.6295")
            .withColumn("latitude", "float", expr="rand() + 41.5949")
            .withColumn("iot_signal_1", "integer", minValue=1, maxValue=10, random=True)
            .withColumn("iot_signal_3", "integer", minValue=50, maxValue=55, random=True)
            .withColumn("iot_signal_4", "integer", minValue=100, maxValue=107, random=True)
        )
        if with_label:
            spec = spec.withColumn("iot_failure", "string", values=["0", "1"],
                                   weights=[9, 1], random=True)

        df = spec.build()
        if with_label:
            df = df.withColumn("iot_failure", F.col("iot_failure").cast(IntegerType()))
        return df

    def addCorrelatedColumn(self, df: DataFrame) -> DataFrame:
        """Add iot_signal_2 = iot_signal_1 + random integer in [0, 2]."""
        return df.withColumn(
            "iot_signal_2",
            (F.col("iot_signal_1") + F.floor(F.rand() * 3)).cast(IntegerType()),
        )

    def dropDatabase(self, spark: SparkSession) -> None:
        """Drop this participant's database (and its tables) from a previous run."""
        print(f"Dropping database (if exists): {self.config.dbname}")
        spark.sql(f"DROP DATABASE IF EXISTS {self.config.dbname} CASCADE")

    def createDatabase(self, spark: SparkSession) -> None:
        """Create this participant's database."""
        spark.sql(f"CREATE DATABASE IF NOT EXISTS {self.config.dbname}")
        spark.sql(f"SHOW DATABASES LIKE '{self.config.dbname}'").show(truncate=False)

    def createOrAppend(self, spark: SparkSession, df: DataFrame) -> None:
        """Append to the Iceberg table if it exists, otherwise create it."""
        table = self.config.table_fqn
        if spark.catalog.tableExists(table):
            print(f"Appending {df.count()} rows to existing table {table}")
            df.writeTo(table).append()
        else:
            print(f"Creating Iceberg table {table}")
            (df.writeTo(table)
               .using("iceberg")
               .tableProperty("write.format.default", "parquet")
               .create())

    def validateTable(self, spark: SparkSession) -> None:
        """Print table listing, schema, row count, sample rows and label balance."""
        table = self.config.table_fqn
        spark.sql(f"SHOW TABLES FROM {self.config.dbname}").show(truncate=False)

        df = spark.table(table)
        df.printSchema()
        print(f"Row count: {df.count()}")
        df.show(5, truncate=False)
        if "iot_failure" in df.columns:
            df.groupBy("iot_failure").count().orderBy("iot_failure").show()
