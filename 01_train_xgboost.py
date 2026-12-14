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
Step 2: train an XGBoost model on data/iot_fleet.csv and track it with MLflow.

Each run is recorded in the project's Experiments page under
"xgb-iot-fail-<user>" with its settings, scores and the saved model.
"""

import hashlib

import mlflow
import mlflow.xgboost
import numpy as np
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from utils import DATA_FILE, get_username, load_data

FEATURES = ["iot_signal_1", "iot_signal_2", "iot_signal_3", "iot_signal_4"]
TARGET = "iot_failure"

EXPERIMENT_NAME = f"xgb-iot-fail-{get_username()}"

# Model settings (change these and re-run to compare runs in MLflow)
PARAMS = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "eval_metric": "logloss",
}


def file_md5(path) -> str:
    """Fingerprint of the data file, so each run records exactly which data it used."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    # 1. Load data
    df = load_data()
    # Plain grid of numbers (rows x 4 signals), not a table with column names.
    # The AI Inference service needs this to know the input size.
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[TARGET].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    print(f"Loaded {len(df)} rows from {DATA_FILE}")

    # 2. Train and log to MLflow
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run() as run:
        model = XGBClassifier(**PARAMS)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        y_pred = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
        }

        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({
            "data_file": DATA_FILE.name,
            "data_md5": file_md5(DATA_FILE),
            "row_count": len(df),
        })
        mlflow.xgboost.log_model(
            model,
            artifact_path="artifacts",
            signature=infer_signature(X_test, y_pred),
            input_example=X_test[:3],
        )

    # 3. Summary
    print(f"\nExperiment: {EXPERIMENT_NAME}")
    print(f"Run ID:     {run.info.run_id}\n")
    for name, value in metrics.items():
        print(f"{name:>9}: {value:.2%}")
    print("\nOpen the project's Experiments page to see this run.")


if __name__ == "__main__":
    main()
