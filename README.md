# MLOps with MLflow on Cloudera Anywhere Cloud

A hands-on lab (HOL) that walks through an end-to-end MLOps workflow on
**Cloudera Anywhere Cloud (AWC)** using AI Workbench and MLflow.

You will generate IoT device data and train a model that predicts device failures. You'll track
experiments with MLflow, deploy the model as an API, then retrain and redeploy it.

> Adapted from Paul de Fusco's
> [CML MLOps Logistics HOL](https://github.com/pdefusco/CML_MLOps_Logistics_HOL)
> ([MLflow project](https://github.com/pdefusco/CML_MLOps_Logistics_Mlflow)),
> rebuilt step by step for AWC and Python 3.11.

## Lab steps

| Step | Script | What you'll do |
|---|---|---|
| 0 | n/a | [Set up your project](#step-0-project-setup) |
| 1 | `00_datagen_file.py` | [Generate the IoT data](#step-1-generate-iot-data) |
| 2 | `01_train_xgboost.py` | [Train a model and track it with MLflow](#step-2-train-a-model-with-mlflow) |
| 3 | `02_api_deployment.py` | [Register and deploy the model](#step-3-register-and-deploy-the-model) |
| 4 | `03_newbatch.py` | Add a new batch of data *(coming soon)* |
| 5 | `04_train_xgboost.py` | Retrain and compare *(coming soon)* |
| 6 | `05_api_redeployment.py` | Redeploy the model *(coming soon)* |
| 7 | `06_model_simulation.py` | Send test traffic to the API *(coming soon)* |

## Files

| File | What it is |
|---|---|
| `00_datagen_file.py` | **Step 1.** Creates the data and saves it to `data/iot_fleet.csv` |
| `00_datagen.py` | Optional Step 1 with Spark. Saves to the data lake and needs a cluster login (see below) |
| `01_train_xgboost.py` | **Step 2.** Trains the model and records it in MLflow |
| `02_api_deployment.py` | **Step 3.** Registers the latest model so it can be deployed |
| `02_api_test.py` | **Step 3.** Sends test data to your deployed model |
| `utils.py` | Helper code used by the scripts. You don't run or edit it |
| `data/iot_fleet.csv` | The generated data |
| `requirements.txt` | Python packages to install |

---

## Step 0: Project setup

### 0.1 Create the project

1. In AI Workbench, click **Projects → New Project**.
2. Name it, e.g. `awc-mlops-<yourname>`.
3. **Initial Setup:** choose **Git** and paste:
   ```
   https://github.com/mahmadv/awc-mlops.git
   ```
4. **Runtimes:** add **Workbench, Python 3.11, Hardened**.
5. Click **Create Project**.

### 0.2 Start a session and install packages

1. Click **New Session**:

   | Setting | Value |
   |---|---|
   | Editor | Workbench |
   | Kernel | Python 3.11 |
   | Edition | Hardened |
   | Spark | Off |
   | Resource profile | 2 vCPU / 4 GiB |

2. Open the session **Terminal** (the **Terminal Access** `>_` button) and run:
   ```bash
   pip3 install -r requirements.txt
   ```

---

## Step 1: Generate IoT data

**Script:** `00_datagen_file.py`

This creates data for 40 IoT devices: one reading per minute for a day, 1,440 rows in total.
It saves the data to `data/iot_fleet.csv` in your project.

1. In your session, open `00_datagen_file.py`.
2. Click **Run → Run All**.

**Expected output:**

```
Saved 1440 rows to /home/cdsw/data/iot_fleet.csv

 id       device_id   manufacturer   event_type   event_ts   ...   iot_failure
  0 0xc2be2fd5fd681 New World Corp    system ok   2023-12-01 01:00:00  ...  0
...

Failures (iot_failure):
0    ~1300
1    ~140
```

**What's in the data:**

| Column | Description |
|---|---|
| `id` | Row number |
| `device_id` | Device id (40 devices) |
| `manufacturer` | Device maker (3 makers) |
| `event_type` | `system ok`, `system malfunction`, `gas below 5%`, `tires low` |
| `event_ts` | Time of the reading |
| `longitude`, `latitude` | Device location |
| `iot_signal_1` to `iot_signal_4` | Sensor readings (`iot_signal_2` follows `iot_signal_1`) |
| `iot_failure` | **What we predict:** 1 = failure, 0 = healthy (about 10% failures) |

### Optional: Spark / data lake version (`00_datagen.py`)

This is the original Spark approach. It saves the data as a table in the data lake.

> On the current AWC workspace, this needs a **Kerberos login** to the Base Cluster. Without it,
> you get `No Kerberos credentials available`. Use `00_datagen_file.py` instead until your admin
> sets this up.

To try it, start a session with **Spark enabled** and run `00_datagen.py`.

---

## Step 2: Train a model with MLflow

**Script:** `01_train_xgboost.py`

This trains an XGBoost model to predict `iot_failure` from the four sensor signals.
**MLflow** records each run: the settings used, the scores, and the saved model.

1. In your session, open `01_train_xgboost.py`.
2. Click **Run → Run All**.

**Expected output:**

```
Loaded 1440 rows from /home/cdsw/data/iot_fleet.csv

Experiment: xgb-iot-fail-<user>
Run ID:     <a long id>

 accuracy: ~89%
precision: ...
   recall: ...
       f1: ...
```

> The scores are low because the data is random, so there's no real pattern to learn. That's
> expected. This lab is about the MLOps workflow, not the model's accuracy.

**See it in MLflow:**

1. Go to your project's **Experiments** page.
2. Open **`xgb-iot-fail-<user>`** and click the latest run.
3. You'll see:
   - **Parameters:** the model settings (`n_estimators`, `max_depth`, ...)
   - **Metrics:** `accuracy`, `precision`, `recall`, `f1`
   - **Tags:** which data file was used (`data_md5`) and `row_count`
   - **Artifacts:** the saved model in the `artifacts` folder

**Try it:** change a value in `PARAMS` at the top of the script, e.g. `max_depth: 6`, and run it
again. Then compare the two runs on the Experiments page.

---

## Step 3: Register and deploy the model

**Script:** `02_api_deployment.py`

> **AWC change:** Workbench no longer runs model APIs. You register the model in Workbench,
> then deploy it in a separate app, **Cloudera AI Inference**.

### 3.1 Register the model

The script takes your **latest** training run and saves its model in the registry as
**`IOTFailureClf-<user>`**. Each time you run it, a new version is added (v1, v2, ...).

1. In your session, open `02_api_deployment.py`.
2. Click **Run → Run All**.

**Expected output:**

```
Experiment: xgb-iot-fail-<user>
Latest run: <a long id>

Registered model: IOTFailureClf-<user>
Version:          1

Next: deploy it in Cloudera AI Inference (see README, Step 3).
```

> If you already registered the model by hand, you'll see version 2. That's fine.

**Check it:** go to the **AWC Console → Apps → Cloudera AI Inference → Model Deployments →
Deploy model**. `IOTFailureClf-<user>` should be in the list. Don't deploy yet.

### 3.2 Deploy the model

1. Go to **AWC Console → Apps → Cloudera AI Inference → Model Deployments**.
2. Click **Deploy model** and pick **`IOTFailureClf-<user>`**, latest version.
3. Fill in the form:

   | Field | Value |
   |---|---|
   | Name | `iot-failure-<user>` |
   | GPU | None (this small model only needs CPU) |
   | CPU / memory | The smallest option |
   | Replicas | 1 |

4. Click **Deploy** and wait until the status is **Ready**.

### 3.3 Test the model

**Script:** `02_api_test.py`

The script sends 5 rows of sensor readings to your model and shows its predictions.

**First, get two things from your deployment page:**

| What | Where |
|---|---|
| **URL** | In the code sample, the long `https://...` address ending in `/infer` |
| **API key** | Click the button to generate an API key. It's copied to your clipboard |

**Then:**

1. Go to **Project Settings → Advanced → Environment Variables** and add
   `INFERENCE_URL` = the URL. Restart your session afterwards.
2. In your session, run `02_api_test.py`.
3. When asked, paste your API key. It stays hidden as you type.

> To avoid pasting the key each time, you can also add it as an environment variable named
> `CDP_TOKEN`. Keys expire, so generate a new one if you get a `401` error.

**Expected output:**

```
Model is ready: <model-id>
It expects input '...', type FP32, shape [-1, 4]

 iot_signal_1  iot_signal_2  iot_signal_3  iot_signal_4  iot_failure  predicted
            6             7            55           101            0          0
...
```

`iot_failure` is the real answer and `predicted` is what the model said.

---

## Credits

Based on the original work by Paul de Fusco at Cloudera, licensed under the
GNU Affero General Public License v3.0. See the source file headers.
