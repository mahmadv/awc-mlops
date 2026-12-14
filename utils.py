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
Shared helpers for the AWC MLOps HOL (no Spark needed).

- get_username():      your user id, used to name things.
- generate_iot_data(): creates the synthetic IoT data as a pandas DataFrame.
- save_data() / load_data(): write / read the data file in data/.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Data file inside the project (used by 00_datagen_file.py and later steps)
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_FILE = DATA_DIR / "iot_fleet.csv"

MANUFACTURERS = ["New World Corp", "AI Inc.", "Hot Data Ltd"]
EVENT_TYPES = ["system ok", "system malfunction", "gas below 5%", "tires low"]
DEVICE_SEED = 42  # fixed so the same fleet of devices is used in every batch


def get_username() -> str:
    """
    Your user id: PROJECT_USER if set, otherwise the platform's PROJECT_OWNER.
    Lowercased; anything outside [a-z0-9_] becomes '_'.
    """
    raw = os.environ.get("PROJECT_USER") or os.environ.get("PROJECT_OWNER") or "user"
    return re.sub(r"[^0-9a-z_]", "_", raw.strip().lower())


def generate_iot_data(data_rows: int = 1440, start_id: int = 0) -> pd.DataFrame:
    """
    IoT events: one row per minute starting 2023-12-01 01:00,
    spread across data_rows/36 devices (40 by default).
    iot_failure is the target (~10% positive).
    """
    rng = np.random.default_rng()

    # Fleet of devices: stable ids and one manufacturer per device
    n_devices = max(1, data_rows // 36)
    device_rng = np.random.default_rng(DEVICE_SEED)
    device_ids = [f"0x{v:013x}" for v in
                  device_rng.integers(0x1000000000000, 0xFFFFFFFFFFFFF, size=n_devices)]
    device_mfr = [MANUFACTURERS[i % len(MANUFACTURERS)] for i in range(n_devices)]
    device_idx = rng.integers(0, n_devices, size=data_rows)

    # One event per minute between 01:00 and 23:59
    offsets = pd.to_timedelta(np.arange(data_rows) % (23 * 60), unit="min")

    signal_1 = rng.integers(1, 11, size=data_rows)                  # 1..10
    return pd.DataFrame({
        "id": np.arange(start_id, start_id + data_rows),
        "device_id": [device_ids[i] for i in device_idx],
        "manufacturer": [device_mfr[i] for i in device_idx],
        "event_type": rng.choice(EVENT_TYPES, size=data_rows),
        "event_ts": pd.Timestamp("2023-12-01 01:00:00") + offsets,
        "longitude": rng.random(data_rows) - 93.6295,
        "latitude": rng.random(data_rows) + 41.5949,
        "iot_signal_1": signal_1,
        "iot_signal_2": signal_1 + rng.integers(0, 3, size=data_rows),  # correlated with signal 1
        "iot_signal_3": rng.integers(50, 56, size=data_rows),          # 50..55
        "iot_signal_4": rng.integers(100, 108, size=data_rows),        # 100..107
        "iot_failure": rng.choice([0, 1], p=[0.9, 0.1], size=data_rows),
    })


def save_data(df: pd.DataFrame, append: bool = False) -> Path:
    """Write the data to data/iot_fleet.csv (overwrite by default)."""
    DATA_DIR.mkdir(exist_ok=True)
    if append and DATA_FILE.exists():
        df = pd.concat([load_data(), df], ignore_index=True)
    df.to_csv(DATA_FILE, index=False)
    return DATA_FILE


def load_data() -> pd.DataFrame:
    """Read data/iot_fleet.csv."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found. Run 00_datagen_file.py first.")
    return pd.read_csv(DATA_FILE, parse_dates=["event_ts"])
