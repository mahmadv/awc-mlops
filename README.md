# MLOps with MLflow on Cloudera Anywhere Cloud

Train a model that predicts IoT device failures, track it with MLflow, and deploy it as an API
on **Cloudera Anywhere Cloud (AWC)**.

> Adapted from Paul de Fusco's
> [CML MLOps Logistics HOL](https://github.com/pdefusco/CML_MLOps_Logistics_HOL) for AWC and
> Python 3.11.

| Step | Script | What you do |
|---|---|---|
| 0 | n/a | Set up the project |
| 1 | `00_datagen_file.py` | Create the data |
| 2 | `01_train_xgboost.py` | Train a model and track it in MLflow |
| 3 | `02_api_deployment_manual.py`, `03_api_test.py` | Register, deploy and test the model |
| 4–7 | *coming soon* | New data, retrain, redeploy, test traffic |

---

## Step 0: Set up

1. In AI Workbench, click **Projects → New Project**.
2. Choose **Git** and paste `https://github.com/mahmadv/awc-mlops.git`.
3. Pick the runtime **Workbench, Python 3.11, Hardened**, then click **Create Project**.
4. Click **New Session** (Spark **off**, 2 vCPU / 4 GiB).
5. Open the **Terminal** (`>_` button) and run:
   ```bash
   pip3 install -r requirements.txt
   ```

## Step 1: Create the data

Open `00_datagen_file.py` and click **Run → Run All**.

You should see `Saved 1440 rows to /home/cdsw/data/iot_fleet.csv`. That's one reading per minute
for 40 devices. The column `iot_failure` (0 = healthy, 1 = failure) is what we predict.

## Step 2: Train the model

Open `01_train_xgboost.py` and click **Run → Run All**.

You'll see the run's scores. They're low because the data is random, and that's fine: this lab
is about the workflow.

**See it in MLflow:** go to **Experiments → `xgb-iot-fail-<user>`** and open the latest run.
You'll find its settings, scores and the saved model.

## Step 3: Register, deploy and test

**3.1 Register.** Open `02_api_deployment_manual.py` and click **Run → Run All**.
It prints `Registered model: IOTFailureClf-<user>` and a version number.

**3.2 Deploy.**
1. Go to **AWC Console → Apps → Cloudera AI Inference → Model Deployments → Deploy model**.
2. Pick **`IOTFailureClf-<user>`**, latest version.
3. Name it `iot-failure-<user>`, with no GPU, the smallest CPU option and 1 replica.
4. Click **Deploy** and wait for **Ready**.

**3.3 Test.**
1. On your deployment page, open the **code sample** and generate an **API key**.
2. In `03_api_test.py`, fill in `BASE_URL`, `MODEL_NAME` and `API_KEY` from the code sample.
3. Click **Run → Run All**.

At the end you should see `"data": [0.0, 0.0]`, one answer per device (0 = healthy, 1 = failure).

> Don't commit the file with your key in it. Keys expire, so if you get a `401`, generate a new
> one.

---

## Notes for instructors

- **The data is a file, not the data lake.** The data lake needs a Kerberos login, which
  participants don't have. `00_datagen.py` is the original Spark version, kept for when that's
  set up.
- **Workbench no longer deploys models in AWC.** Deployment happens in the separate
  **Cloudera AI Inference** app.
- **AI Inference needs the model input as a grid of numbers** (float32, 4 columns), not a table.
  `01_train_xgboost.py` saves it that way. Otherwise the deploy fails with
  `No shape found in MLflow input`.
- **Deploying by script doesn't work yet.** `02_api_deployment_automated.py` registers the model
  and finds its ID, but the deploy request fails with
  `401 ... not accepted for the model registry`. Deploying needs a login token, and none of the
  keys AWC gives users is accepted:
  - the deployment API key, a Workbench API key and an AWC API key were all rejected
  - the `cdp` tool, which Cloudera's docs use to get a token, can't read AWC access/secret keys

  Until AWC supports this, deploy by hand (Step 3.2).
- `utils.py` is shared helper code. Participants don't need to open it.

## Credits

Based on the original work by Paul de Fusco at Cloudera, licensed under the
GNU Affero General Public License v3.0. See the source file headers.
