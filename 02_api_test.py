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
Step 3 (part 3): test the deployed model in Cloudera AI Inference.

Sends a few rows of sensor readings from data/iot_fleet.csv to your
deployment and prints the model's prediction next to the real answer.

Needs two values (Project Settings -> Advanced -> Environment Variables,
or set them in the session before running):
  INFERENCE_URL  the URL from your deployment's code sample, ending in /infer
  CDP_TOKEN      your API key (if not set, the script asks for it)
"""

import json
import os
import re
from getpass import getpass

import httpx
import numpy as np
from open_inference.openapi.client import ApiError, InferenceRequest, OpenInferenceClient

from utils import load_data

FEATURES = ["iot_signal_1", "iot_signal_2", "iot_signal_3", "iot_signal_4"]
TARGET = "iot_failure"
SAMPLE_ROWS = 5


def read_settings():
    """Split INFERENCE_URL into the endpoint address and the model id, and get the token."""
    url = os.environ.get("INFERENCE_URL", "").strip()
    match = re.match(r"^(https?://.+)/v2/models/([^/]+)(/infer)?/?$", url)
    if not match:
        raise SystemExit(
            "Set INFERENCE_URL to the URL in your deployment's code sample. It looks like\n"
            "  https://.../endpoints/<deployment-name>/v2/models/<model-id>/infer"
        )
    base_url, model_id = match.group(1), match.group(2)

    token = os.environ.get("CDP_TOKEN") or getpass("Paste your API key (hidden): ")
    return base_url, model_id, token.strip()


def main():
    base_url, model_id, token = read_settings()
    client = OpenInferenceClient(
        base_url=base_url,
        httpx_client=httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=60),
    )

    try:
        # 1. Is the model up, and what input does it expect?
        client.check_server_readiness()
        metadata = client.read_model_metadata(model_id)
        model_input = metadata.inputs[0]
        print(f"Model is ready: {model_id}")
        print(f"It expects input '{model_input.name}', type {model_input.datatype}, "
              f"shape {model_input.shape}\n")

        # 2. Take a few real rows and send them
        rows = load_data().sample(SAMPLE_ROWS, random_state=1)
        numbers = rows[FEATURES].to_numpy(dtype=np.float32)
        if not model_input.datatype.startswith("FP"):
            numbers = numbers.astype(np.int64)

        response = client.model_infer(
            model_id,
            request=InferenceRequest(inputs=[{
                "name": model_input.name,
                "shape": list(numbers.shape),
                "datatype": model_input.datatype,
                "data": numbers.flatten().tolist(),
            }]),
        )
    except ApiError as e:
        hint = {401: "Your API key is wrong or expired. Generate a new one.",
                403: "Your API key isn't allowed to call this deployment.",
                404: "Check INFERENCE_URL. The deployment or model id wasn't found."}
        raise SystemExit(f"Request failed ({e.status_code}): {e.body}\n"
                         f"{hint.get(e.status_code, '')}")

    # 3. Show the results
    result = json.loads(response.json())
    rows["predicted"] = [int(p) for p in result["outputs"][0]["data"]]
    print(rows[FEATURES + [TARGET, "predicted"]].to_string(index=False))
    print("\nFull response:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
