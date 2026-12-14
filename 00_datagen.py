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

"""
Step 1 (Spark / data lake version): generate IoT data with Spark and save it
as an Iceberg table in the data lake. Same logic as the original baseline.

Needs a session with the Spark add-on enabled (Spark 3.4+ for Python 3.11).
Spark session:
  - if SPARK_CONNECTION_NAME is set, uses that Spark Data Connection
  - otherwise uses the session's default Spark configuration

WARNING: each run drops and recreates your own database.
"""

import dbldatagen as dg
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType

import os
from utils import EVENT_TYPES, MANUFACTURERS, get_username

USERNAME = get_username()
DBNAME = f"logistics_mlops_{USERNAME}"
TABLE = f"{DBNAME}.iot_fleet_{USERNAME}"


def create_spark_session() -> SparkSession:
    conn_name = os.environ.get("SPARK_CONNECTION_NAME")
    if conn_name:
        import cml.data_v1 as cmldata
        print(f"Using Spark Data Connection: {conn_name}")
        return cmldata.get_connection(conn_name).get_spark_session()

    print("Using the session's default Spark configuration")
    return (SparkSession.builder
            .appName(f"iot-datagen-{USERNAME}")
            .config("spark.executor.cores", "2")
            .config("spark.executor.memory", "4g")
            .getOrCreate())


def generate_data(spark: SparkSession, data_rows: int = 1440):
    spec = (
        dg.DataGenerator(spark, name="device_data_set", rows=data_rows, partitions=1)
        .withIdOutput()
        .withColumn("internal_device_id", "long", minValue=0x1000000000000,
                    uniqueValues=int(data_rows / 36), omit=True, baseColumnType="hash")
        .withColumn("device_id", "string", format="0x%013x", baseColumn="internal_device_id")
        .withColumn("manufacturer", "string", values=MANUFACTURERS, baseColumn="internal_device_id")
        .withColumn("event_type", "string", values=EVENT_TYPES, random=True)
        .withColumn("event_ts", "timestamp", begin="2023-12-01 01:00:00",
                    end="2023-12-01 23:59:00", interval="1 minute", random=False)
        .withColumn("longitude", "float", expr="rand() + -93.6295")
        .withColumn("latitude", "float", expr="rand() + 41.5949")
        .withColumn("iot_signal_1", "integer", minValue=1, maxValue=10, random=True)
        .withColumn("iot_signal_3", "integer", minValue=50, maxValue=55, random=True)
        .withColumn("iot_signal_4", "integer", minValue=100, maxValue=107, random=True)
        .withColumn("iot_failure", "integer", values=[0, 1], weights=[9, 1], random=True)
    )
    df = spec.build()
    # iot_signal_2 = iot_signal_1 + random integer in [0, 2]
    return df.withColumn("iot_signal_2",
                         (F.col("iot_signal_1") + F.floor(F.rand() * 3)).cast(IntegerType()))


def main():
    print(f"Target table: {TABLE}\n")
    spark = create_spark_session()

    df = generate_data(spark)
    print(f"Generated {df.count()} rows\n")

    print(f"Dropping and recreating database {DBNAME}")
    spark.sql(f"DROP DATABASE IF EXISTS {DBNAME} CASCADE")
    spark.sql(f"CREATE DATABASE {DBNAME}")

    print(f"Writing Iceberg table {TABLE}")
    (df.writeTo(TABLE)
       .using("iceberg")
       .tableProperty("write.format.default", "parquet")
       .createOrReplace())

    result = spark.table(TABLE)
    print(f"Row count: {result.count()}")
    result.show(5, truncate=False)


if __name__ == "__main__":
    main()
