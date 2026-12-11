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
- An **Impala Data Connection** available to your project, e.g. `Base Cluster - Impala`.
- Internet access from the workspace, so `pip` can reach PyPI.
- Basic familiarity with Python, git and a Unix terminal.

## Repository layout

```
.
├── README.md          # Lab instructions (this file)
├── requirements.txt   # Python dependencies (Python 3.11)
├── utils.py           # Helper code used by the scripts (you don't edit or run it)
└── 00_datagen.py      # Step 1: generate data into an Iceberg table
```

`utils.py` holds shared code:
- Reading your settings from project environment variables.
- Generating the IoT data.
- Talking to Impala.

The numbered scripts import it. You only run the numbered scripts.

---

## Step 0: Project setup

### 0.1 Create the project

1. In AI Workbench, click **Projects → New Project**.
2. Give it a unique name that includes your username, for example `awc-mlops-jdoe`.
3. Under **Initial Setup**, choose **Git** and paste:
   ```
   https://github.com/mahmadv/awc-mlops.git
   ```
4. Under **Runtimes**, add **Workbench, Python 3.11, Standard**.
5. Click **Create Project**.

### 0.2 Set project environment variables

1. Find your connection name in **Project Settings → Data Connections**. Use the connection of type **Impala**, e.g. `Base Cluster - Impala`.
2. Go to **Project Settings → Advanced → Environment Variables** and add:

   | Name | Value | Required |
   |---|---|---|
   | `CONNECTION_NAME` | Your Impala connection name, e.g. `Base Cluster - Impala` | Yes |
   | `PROJECT_USER` | A unique id for yourself, e.g. `jdoe` | Optional |

3. Click **Submit**. New sessions pick up the variables; restart any session that's already running.

The scripts use `PROJECT_USER` to name your database, table and (later) model, so several
participants can share one workspace without collisions. If you don't set it, your platform
username (`PROJECT_OWNER`) is used. Names are lowercased, and any character other than
letters, digits and `_` becomes `_`.

### 0.3 Install dependencies

1. Start a new **Session** with these settings:

   | Setting | Value |
   |---|---|
   | Editor | Workbench |
   | Kernel | Python 3.11 |
   | Edition | Standard |
   | Spark | Off (not needed) |
   | Resource profile | 2 vCPU / 4 GiB memory / 0 GPU |

2. Open the session **Terminal** and run:
   ```bash
   pip3 install -r requirements.txt
   ```
   This takes a few minutes. You only need to do it once per project.

> Don't `pip install mlflow`. It comes with the runtime.

---

## Step 1: Generate IoT data

**Script:** `00_datagen.py`

This step generates a synthetic dataset of IoT events from a fleet of 40 devices: one
reading per minute for a day, 1,440 rows in total. It saves the data as an **Apache Iceberg**
table in your own database through the Impala connection.

| Column | Description |
|---|---|
| `id` | Row id |
| `device_id` | Device identifier (40 unique devices) |
| `manufacturer` | One of 3 manufacturers (fixed per device) |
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

### Option B: Run as a Job

1. Go to **Jobs → New Job** and fill in:

   | Field | Value |
   |---|---|
   | Name | `Data Gen - <your user>` |
   | Script | `00_datagen.py` |
   | Editor / Kernel / Edition | Workbench / Python 3.11 / Standard |
   | Schedule | Manual |
   | Resource profile | 2 vCPU / 4 GiB |

2. Click **Create Job**, then **Run**. Open the job run to see its logs.

### Expected output

```
User id:         jdoe
Data Connection: Base Cluster - Impala
Target table:    logistics_mlops_jdoe.iot_fleet_jdoe

Generated 1440 rows

Dropping database (if exists): logistics_mlops_jdoe
Creating database: logistics_mlops_jdoe
Creating Iceberg table (if not exists): logistics_mlops_jdoe.iot_fleet_jdoe
  inserted rows 1-500 of 1440
  inserted rows 501-1000 of 1440
  inserted rows 1001-1440 of 1440

Validating logistics_mlops_jdoe.iot_fleet_jdoe
Row count: 1440
...                    <- 5 sample rows
 iot_failure     n
           0  ~1300
           1  ~140
```

### Troubleshooting

| Error | Fix |
|---|---|
| `CONNECTION_NAME is not set` | Add the variable in Project Settings → Advanced, then start a **new** session |
| `ModuleNotFoundError: pandas` / `numpy` | Run `pip3 install -r requirements.txt` (Step 0.3) |
| `ModuleNotFoundError: impala` | Run `pip3 install impyla` |
| Connection not found | Check `CONNECTION_NAME` exactly matches the name in Project Settings → Data Connections, including spaces and capitals |
| Permission / authorization error on `CREATE DATABASE` | Your user needs create rights on the data lake. Ask your AWC admin |

---

## Credits

Based on the original work by Paul de Fusco at Cloudera, licensed under the
GNU Affero General Public License v3.0. See the source file headers.
