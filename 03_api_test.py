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
Step 3: test the deployed model in Cloudera AI Inference.

Fill in BASE_URL and MODEL_NAME from your deployment's code sample,
paste your API key into API_KEY, then run.
"""

import json

import httpx
from open_inference.openapi.client import InferenceRequest, OpenInferenceClient

# From your deployment's code sample:
#   https://.../endpoints/<deployment-name>/v2/models/<MODEL_NAME>/infer
# Replace these two with the values from YOUR deployment.
BASE_URL = "https://goes02-inference-caii.goes02-inference.demos.cloudera-labs.com/namespaces/c00k-goes02-infer-859422-serving-default/endpoints/iot-failure-mvaliji"
MODEL_NAME = "90nb-gqtm-fdnw-zoks"

# Paste your API key from the deployment page (testing only, don't commit it).
API_KEY = "<paste your API key here>"

headers = {
    "Authorization": "Bearer " + API_KEY,
    "Content-Type": "application/json",
}
client = OpenInferenceClient(base_url=BASE_URL, httpx_client=httpx.Client(headers=headers))

# Check the model is ready and see what input it expects
client.check_server_readiness()
metadata = client.read_model_metadata(MODEL_NAME)
print(json.dumps(json.loads(metadata.json()), indent=2))

# Send two devices' sensor readings: iot_signal_1 to iot_signal_4
pred = client.model_infer(
    MODEL_NAME,
    request=InferenceRequest(
        inputs=[
            {
                "name": metadata.inputs[0].name,
                "shape": [2, 4],
                "datatype": "FP32",
                "data": [5, 7, 54, 107,
                         9, 11, 53, 104],
            }
        ]
    ),
)

# 0 = healthy, 1 = failure (one per device)
print(json.dumps(json.loads(pred.json()), indent=2))
