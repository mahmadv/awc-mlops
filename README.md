# MLOps with MLflow on Cloudera Anywhere Cloud

A hands-on lab (HOL) that walks through an end-to-end MLOps workflow on
**Cloudera Anywhere Cloud (AWC)** using AI Workbench and MLflow on **GCP**.

You will generate synthetic IoT fleet data and train an XGBoost classifier that predicts
device failures. You'll track experiments with MLflow, register and deploy the model as a
REST endpoint, then retrain and redeploy it as new data arrives.

> Adapted from Paul de Fusco's
> [CML MLOps Logistics HOL](https://github.com/pdefusco/CML_MLOps_Logistics_HOL)
> ([MLflow project](https://github.com/pdefusco/CML_MLOps_Logistics_Mlflow)),
> rebuilt step by step for AWC, GCP and Python 3.11.

## Lab steps

| Step | Script | What you'll do |
|---|---|---|
| 0 | n/a | [Set up your project](#step-0-project-setup) |
| 1 | `00_datagen.py` | [Generate IoT data into an Iceberg table](#step-1-generate-iot-data) |
| 2 | `01_train_xgboost.py` | Train XGBoost and track it with MLflow *(coming soon)* |
| 3 | `02_api_deployment.py` | Register and deploy the model as an API *(coming soon)* |
| 4 | `03_newbatch.py` | Ingest a new batch of data *(coming soon)* |
| 5 | `04_train_xgboost.py` | Retrain and compare experiments *(coming soon)* |
| 6 | `05_api_redeployment.py` | Redeploy the model endpoint *(coming soon)* |
| 7 | `06_model_simulation.py` | Simulate traffic against the endpoint *(coming soon)* |

## Prerequisites

- An AWC environment on GCP with an **AI Workbench** workspace.
- A **Spark Data Connection** to the environment's data lake. Your workshop lead will give you its name.
- Internet access from the workspace, so `pip` can reach PyPI.
- Basic familiarity with Python, git and a Unix terminal.

## Repository layout

```
.
├── README.md          # Lab instructions (this file)
├── requirements.txt   # Python dependencies (Python 3.11)
├── utils.py           # Shared config + IoT data generator
└── 00_datagen.py      # Step 1: generate data into an Iceberg table
```

---

## Step 0: Project setup

### 0.1 Create the project

1. In AI Workbench, click **Projects → New Project**.
2. Give it a unique name that includes your username, for example `mlops-hol-jdoe`.
3. Under **Initial Setup**, choose **Git** and paste this repository's URL:
   ```
   <REPO_GIT_URL>
   ```
4. Under **Runtimes**, remove the defaults and add:

   | Editor | Kernel | Edition |
   |---|---|---|
   | Workbench | Python 3.11 | Standard |
   | JupyterLab | Python 3.11 | Standard |

5. Click **Create Project**.

### 0.2 Set project environment variables

Go to **Project Settings → Advanced** and add:

| Name | Value | Required |
|---|---|---|
| `CONNECTION_NAME` | The Spark Data Connection name from your workshop lead | Yes |
| `PROJECT_USER` | A unique id for yourself, e.g. `jdoe` | Optional |

The scripts use `PROJECT_USER` to name your database, table and (later) model, so several
participants can share one workspace without collisions. If you don't set it, your platform
username (`PROJECT_OWNER`) is used. Names are lowercased, and any character other than
letters, digits and `_` becomes `_`.

Click **Submit**. New sessions pick up the variables; restart any session that's already running.

### 0.3 Install dependencies

1. Start a new **Session** with these settings:

   | Setting | Value |
   |---|---|
   | Editor | Workbench |
   | Kernel | Python 3.11 |
   | Edition | Standard |
   | Spark add-on | Spark 3.5 (3.4 minimum) |
   | Resource profile | 2 vCPU / 4 GiB memory / 0 GPU |

   > Python 3.11 needs Spark **3.4 or later**. Older Spark add-ons don't support it.

2. Open the session **Terminal** and run:
   ```bash
   pip3 install -r requirements.txt
   ```
   This takes a few minutes. You only need to do it once per project.

> Don't `pip install pyspark` or `mlflow`. Both come with the runtime and the Spark add-on.

---

## Step 1: Generate IoT data

**Script:** `00_datagen.py`

This step generates a synthetic dataset of IoT events from a fleet of 40 devices: one
reading per minute for a day, 1,440 rows in total. It saves the data as an **Apache Iceberg**
table in your own database.

| Column | Description |
|---|---|
| `id` | Row id |
| `device_id` | Device identifier (40 unique devices) |
| `manufacturer` | One of 3 manufacturers |
| `event_type` | `system ok`, `system malfunction`, `gas below 5%` or `tires low` |
| `event_ts` | Event timestamp (1-minute interval) |
| `longitude`, `latitude` | Device location (around Des Moines, IA) |
| `iot_signal_1` | Sensor reading, 1 to 10 |
| `iot_signal_2` | Sensor reading correlated with `iot_signal_1` |
| `iot_signal_3` | Sensor reading, 50 to 55 |
| `iot_signal_4` | Sensor reading, 100 to 107 |
| `iot_failure` | **Label**: 1 = device failure (about 10%), 0 = healthy |

The data is written to:

| Object | Name |
|---|---|
| Database | `logistics_mlops_<user>` |
| Table | `logistics_mlops_<user>.iot_fleet_<user>` |

> ⚠️ Each run **drops and recreates your own database**, so you always start from a clean table.

### Option A: Run in a session (quickest)

1. In your Workbench session, open `00_datagen.py`.
2. Click **Run → Run All**.

### Option B: Run as a Job (recommended)

1. Go to **Jobs → New Job** and fill in:

   | Field | Value |
   |---|---|
   | Name | `Data Gen - <your user>` |
   | Script | `00_datagen.py` |
   | Editor / Kernel / Edition | Workbench / Python 3.11 / Standard |
   | Spark add-on | Spark 3.5 |
   | Schedule | Manual |
   | Resource profile | 2 vCPU / 4 GiB |

2. Click **Create Job**, then **Run**. Open the job run to see its logs.

### Expected output

The output ends with your table listing, schema, row count and label balance, similar to:

```
Row count: 1440
+---+---------------+--------------+------------+-------------------+...
| id|      device_id|  manufacturer|  event_type|           event_ts|...
...
+-----------+-----+
|iot_failure|count|
+-----------+-----+
|          0| ~1300|
|          1| ~140|
+-----------+-----+
```

### Troubleshooting

| Error | Fix |
|---|---|
| `CONNECTION_NAME is not set` | Add the variable in Project Settings → Advanced, then start a **new** session |
| `ModuleNotFoundError: dbldatagen` | Run `pip3 install -r requirements.txt` (Step 0.3) |
| `ModuleNotFoundError: pyspark` | The session or job has no Spark add-on. Restart it with Spark 3.5 enabled |
| Connection not found / permission denied | Check the Data Connection name with your workshop lead, and confirm you have access to it |

---

## Credits

Based on the original work by Paul de Fusco at Cloudera, licensed under the
GNU Affero General Public License v3.0. See the source file headers.
