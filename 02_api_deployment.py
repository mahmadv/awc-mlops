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
Step 3 (part 1): register the latest trained model in the Model Registry.

Finds the latest run in "xgb-iot-fail-<user>" and registers its model as
"IOTFailureClf-<user>". Each time you run this, a new version is added
(v1, v2, ...).

In AWC, Workbench no longer deploys models. After this script, deploy the
model by hand in the Cloudera AI Inference service (see the README).
"""

import mlflow

from utils import get_username

USERNAME = get_username()
EXPERIMENT_NAME = f"xgb-iot-fail-{USERNAME}"
MODEL_NAME = f"IOTFailureClf-{USERNAME}"
MODEL_PATH = "artifacts"  # where 01_train_xgboost.py saved the model in the run


def latest_run_id(experiment_name: str) -> str:
    """Id of the most recent run in the experiment."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise SystemExit(f"Experiment '{experiment_name}' not found. Run 01_train_xgboost.py first.")

    runs = mlflow.search_runs([experiment.experiment_id],
                              order_by=["start_time DESC"], max_results=1)
    if runs.empty:
        raise SystemExit(f"No runs in '{experiment_name}'. Run 01_train_xgboost.py first.")
    return runs.iloc[0]["run_id"]


def main():
    run_id = latest_run_id(EXPERIMENT_NAME)
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Latest run: {run_id}\n")

    # Registers a new model, or adds a new version if the name already exists
    version = mlflow.register_model(f"runs:/{run_id}/{MODEL_PATH}", MODEL_NAME)

    print(f"\nRegistered model: {version.name}")
    print(f"Version:          {version.version}")
    print("\nNext: deploy it in Cloudera AI Inference (see README, Step 3).")


if __name__ == "__main__":
    main()
