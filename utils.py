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
Shared helpers for the AWC MLOps HOL.

- get_config():  reads your user id and Data Connection name from
                 project environment variables.
- IotDataGen:    generates the synthetic IoT data (pandas) and reads/writes
                 it as an Iceberg table through the Impala Data Connection.
"""

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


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
    CONNECTION_NAME (required) name of the Impala Data Connection.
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
            "(Project Settings > Advanced), e.g. 'Base Cluster - Impala'."
        )

    return LabConfig(username=_sanitize(raw_user), connection_name=connection_name)


# ---------------------------------------------------------------------------
# IoT fleet data
# ---------------------------------------------------------------------------

# Column name -> Impala type. Order defines the table layout.
IOT_SCHEMA = {
    "id": "BIGINT",
    "device_id": "STRING",
    "manufacturer": "STRING",
    "event_type": "STRING",
    "event_ts": "TIMESTAMP",
    "longitude": "DOUBLE",
    "latitude": "DOUBLE",
    "iot_signal_1": "INT",
    "iot_signal_2": "INT",
    "iot_signal_3": "INT",
    "iot_signal_4": "INT",
    "iot_failure": "INT",
}


class IotDataGen:
    """Generate synthetic IoT fleet data and persist it as an Iceberg table."""

    MANUFACTURERS = ["New World Corp", "AI Inc.", "Hot Data Ltd"]
    EVENT_TYPES = ["system ok", "system malfunction", "gas below 5%", "tires low"]
    DEVICE_SEED = 42          # fixed so the same fleet of devices is used in every batch
    INSERT_BATCH_SIZE = 500   # rows per INSERT statement

    def __init__(self, config: LabConfig):
        self.config = config
        self._conn = None

    # -- Connection ---------------------------------------------------------

    def connection(self):
        """Return (and cache) the AI Workbench Impala Data Connection."""
        if self._conn is None:
            import cml.data_v1 as cmldata  # available inside AI Workbench runtimes
            self._conn = cmldata.get_connection(self.config.connection_name)
        return self._conn

    def execute(self, sql: str) -> None:
        """Run a SQL statement (DDL/DML) on Impala."""
        cursor = self.connection().get_cursor()
        try:
            cursor.execute(sql)
        finally:
            cursor.close()

    def query(self, sql: str) -> pd.DataFrame:
        """Run a SELECT on Impala and return a pandas DataFrame."""
        return self.connection().get_pandas_dataframe(sql)

    # -- Data generation ----------------------------------------------------

    def dataGen(self, data_rows: int = 1440, start_id: int = 0) -> pd.DataFrame:
        """
        Build a DataFrame of IoT events: one row per minute starting
        2023-12-01 01:00, spread across data_rows/36 devices (40 by default).
        iot_failure is the target (~10% positive).
        """
        rng = np.random.default_rng()

        # Fleet of devices: stable ids and manufacturer per device
        n_devices = max(1, data_rows // 36)
        device_rng = np.random.default_rng(self.DEVICE_SEED)
        device_ids = [f"0x{v:013x}" for v in
                      device_rng.integers(0x1000000000000, 0xFFFFFFFFFFFFF, size=n_devices)]
        device_mfr = [self.MANUFACTURERS[i % len(self.MANUFACTURERS)] for i in range(n_devices)]
        device_idx = rng.integers(0, n_devices, size=data_rows)

        # One event per minute between 01:00 and 23:59, wrapping if rows exceed a day
        minutes_in_window = 23 * 60
        offsets = pd.to_timedelta(np.arange(data_rows) % minutes_in_window, unit="min")

        df = pd.DataFrame({
            "id": np.arange(start_id, start_id + data_rows, dtype="int64"),
            "device_id": [device_ids[i] for i in device_idx],
            "manufacturer": [device_mfr[i] for i in device_idx],
            "event_type": rng.choice(self.EVENT_TYPES, size=data_rows),
            "event_ts": pd.Timestamp("2023-12-01 01:00:00") + offsets,
            "longitude": rng.random(data_rows) - 93.6295,
            "latitude": rng.random(data_rows) + 41.5949,
            "iot_signal_1": rng.integers(1, 11, size=data_rows),      # 1..10
            "iot_signal_3": rng.integers(50, 56, size=data_rows),     # 50..55
            "iot_signal_4": rng.integers(100, 108, size=data_rows),   # 100..107
            "iot_failure": rng.choice([0, 1], p=[0.9, 0.1], size=data_rows),
        })
        return df

    def addCorrelatedColumn(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add iot_signal_2 = iot_signal_1 + random integer in [0, 2]."""
        rng = np.random.default_rng()
        df = df.copy()
        df["iot_signal_2"] = df["iot_signal_1"] + rng.integers(0, 3, size=len(df))
        return df[list(IOT_SCHEMA)]  # enforce column order

    # -- Database / table ---------------------------------------------------

    def dropDatabase(self) -> None:
        """Drop this participant's database (and its tables) from a previous run."""
        print(f"Dropping database (if exists): {self.config.dbname}")
        self.execute(f"DROP DATABASE IF EXISTS {self.config.dbname} CASCADE")

    def createDatabase(self) -> None:
        """Create this participant's database."""
        print(f"Creating database: {self.config.dbname}")
        self.execute(f"CREATE DATABASE IF NOT EXISTS {self.config.dbname}")

    def createTable(self) -> None:
        """Create the Iceberg table if it does not exist."""
        columns = ",\n  ".join(f"{name} {dtype}" for name, dtype in IOT_SCHEMA.items())
        print(f"Creating Iceberg table (if not exists): {self.config.table_fqn}")
        self.execute(
            f"CREATE TABLE IF NOT EXISTS {self.config.table_fqn} (\n  {columns}\n) "
            f"STORED AS ICEBERG"
        )

    def insertRows(self, df: pd.DataFrame) -> None:
        """Append the DataFrame to the Iceberg table in batches of INSERT ... VALUES."""
        total = len(df)
        for start in range(0, total, self.INSERT_BATCH_SIZE):
            chunk = df.iloc[start:start + self.INSERT_BATCH_SIZE]
            values = ",\n".join(self._row_to_sql(row) for row in chunk.itertuples(index=False))
            self.execute(f"INSERT INTO {self.config.table_fqn} VALUES\n{values}")
            print(f"  inserted rows {start + 1}-{start + len(chunk)} of {total}")

    @staticmethod
    def _row_to_sql(row) -> str:
        r = row._asdict()
        return (
            f"({int(r['id'])}, '{r['device_id']}', '{r['manufacturer']}', "
            f"'{r['event_type']}', CAST('{r['event_ts']:%Y-%m-%d %H:%M:%S}' AS TIMESTAMP), "
            f"{float(r['longitude'])}, {float(r['latitude'])}, "
            f"{int(r['iot_signal_1'])}, {int(r['iot_signal_2'])}, "
            f"{int(r['iot_signal_3'])}, {int(r['iot_signal_4'])}, {int(r['iot_failure'])})"
        )

    def validateTable(self) -> None:
        """Print row count, sample rows and label balance."""
        table = self.config.table_fqn
        print(f"\nValidating {table}")
        count = self.query(f"SELECT COUNT(*) AS row_count FROM {table}")
        print(f"Row count: {int(count.iloc[0, 0])}\n")
        print(self.query(f"SELECT * FROM {table} ORDER BY id LIMIT 5").to_string(index=False))
        print()
        print(self.query(
            f"SELECT iot_failure, COUNT(*) AS n FROM {table} "
            f"GROUP BY iot_failure ORDER BY iot_failure"
        ).to_string(index=False))
