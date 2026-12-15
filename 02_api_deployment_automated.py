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
Step 3 (by script): register the latest model AND deploy it to Cloudera AI
Inference, with no clicking.

NOT WORKING YET: the deploy step fails with a 401 because no key AWC gives
users is accepted for deploying. See "Notes for instructors" in the README.
Use 02_api_deployment_manual.py instead.
"""

import json
import time

import cmlapi
import httpx
import mlflow

from utils import get_username

USERNAME = get_username()
EXPERIMENT_NAME = f"xgb-iot-fail-{USERNAME}"
MODEL_NAME = f"IOTFailureClf-{USERNAME}"
DEPLOYMENT_NAME = f"iot-failure-{USERNAME}-script"

# AI Inference address (the start of your deployment's URL)
INFERENCE_URL = "https://goes02-inference-caii.goes02-inference.demos.cloudera-labs.com"

# Paste your API key from the deployment page (testing only, don't commit it).
API_KEY = "<paste your API key here>"

headers = {"Authorization": "Bearer " + API_KEY, "Content-Type": "application/json"}

# 1. Register the latest run's model (adds a new version)
experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
run = mlflow.search_runs([experiment.experiment_id],
                         order_by=["start_time DESC"], max_results=1).iloc[0]
version = mlflow.register_model(f"runs:/{run['run_id']}/artifacts", MODEL_NAME)
print(f"\nRegistered {MODEL_NAME}, version {version.version}")

# 2. Find the model's registry id (AI Inference needs the id, not the name)
client = cmlapi.default_client()
response = client.list_registered_models(search_filter=json.dumps({"model_name": MODEL_NAME}))
models = getattr(response, "models", None) or getattr(response, "registered_models", None) or []
model_id = next((m.model_id for m in models if m.name == MODEL_NAME), None)
if model_id is None:
    raise SystemExit(f"Couldn't find the id for {MODEL_NAME}. Registry response:\n{response}")
print(f"Registry id: {model_id}")

# 3. Deploy (same settings as the hand-made deployment)
spec = {
    "namespace": "serving-default",
    "name": DEPLOYMENT_NAME,
    "source": {"registry_source": {"model_id": model_id, "version": int(version.version)}},
    "resources": {"req_cpu": "2", "req_memory": "4Gi"},
    "autoscaling": {"min_replicas": "1", "max_replicas": "1"},
}
r = httpx.post(f"{INFERENCE_URL}/api/v1alpha1/deployEndpoint", headers=headers, json=spec, timeout=60)
print(f"\nDeploy request: {r.status_code} {r.text}")
r.raise_for_status()

# 4. Wait until it's running (checks every 30 seconds, up to 15 minutes)
for _ in range(30):
    time.sleep(30)
    r = httpx.post(f"{INFERENCE_URL}/api/v1alpha1/describeEndpoint", headers=headers,
                   json={"namespace": "serving-default", "name": DEPLOYMENT_NAME}, timeout=60)
    endpoint = r.json()
    print(f"State: {endpoint.get('state')}")
    if endpoint.get("state") in ("Running", "Error", "Failed"):
        break

print(f"\nURL for 03_api_test.py:\n{endpoint.get('url')}")
