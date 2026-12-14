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
| 2 | `01_train_xgboost.py` | Train a model and track it with MLflow *(coming soon)* |
| 3 | `02_api_deployment.py` | Deploy the model as an API *(coming soon)* |
| 4 | `03_newbatch.py` | Add a new batch of data *(coming soon)* |
| 5 | `04_train_xgboost.py` | Retrain and compare *(coming soon)* |
| 6 | `05_api_redeployment.py` | Redeploy the model *(coming soon)* |
| 7 | `06_model_simulation.py` | Send test traffic to the API *(coming soon)* |

## Files

| File | What it is |
|---|---|
| `00_datagen_file.py` | **Step 1.** Creates the data and saves it to `data/iot_fleet.csv` |
| `00_datagen.py` | Optional Step 1 with Spark. Saves to the data lake and needs a cluster login (see below) |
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
4. **Runtimes:** add **Workbench, Python 3.11, Standard**.
5. Click **Create Project**.

### 0.2 Start a session and install packages

1. Click **New Session**:

   | Setting | Value |
   |---|---|
   | Editor | Workbench |
   | Kernel | Python 3.11 |
   | Edition | Standard |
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

## Credits

Based on the original work by Paul de Fusco at Cloudera, licensed under the
GNU Affero General Public License v3.0. See the source file headers.
