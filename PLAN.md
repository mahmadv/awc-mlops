# AWC MLOps HOL: Build Plan

Working plan for rebuilding the MLflow part of the Cloudera Logistics MLOps Hands-On Lab
for **Cloudera Anywhere Cloud (AWC)** on **GCP**, one step at a time.

## Goal

A self-contained repo that someone else can import into AWC as a project and follow
end-to-end using only the `README.md`.

## Baseline

| Repo | Role |
|---|---|
| [pdefusco/CML_MLOps_Logistics_HOL](https://github.com/pdefusco/CML_MLOps_Logistics_HOL?tab=readme-ov-file#part-2-mlops-with-mlflow) | Lab instructions (Part 2: MLOps with MLflow) |
| [pdefusco/CML_MLOps_Logistics_Mlflow](https://github.com/pdefusco/CML_MLOps_Logistics_Mlflow) | Code we are porting |

## Decisions

| Topic | Decision |
|---|---|
| Platform | Cloudera Anywhere Cloud (AWC), AI Workbench, on GCP |
| Scope | MLflow-centric rebuild of Part 2 only, implemented step by step |
| Use case and data | Same as the baseline: synthetic IoT fleet data, XGBoost classifier predicting `iot_failure` |
| Repo layout | Same file names as the baseline repo |
| Python | 3.11 runtime (baseline was 3.9) |
| Data access | **Main path: a project file** (`data/iot_fleet.csv`, made with pandas by `00_datagen_file.py`), with no login needed. **Optional:** `00_datagen.py` keeps the Spark + Iceberg data lake version |
| Why the file path | The data lake (Base Cluster) needs Kerberos. Both the Impala connection and Cloudera's own sample failed with `No Kerberos credentials available`. There's no keytab yet, and the user rejected a password-based login |
| Config | No hardcoded environment values. Participants set project environment variables instead of editing code |
| Platform APIs | `cmlapi` (APIv2) replaces the legacy `cmlbootstrap` (APIv1) |
| MLflow | Use the runtime's preinstalled `mlflow`. Do not pin it in `requirements.txt` |
| Licensing | Keep the original Cloudera AGPL-3.0 header and attribution to Paul de Fusco in ported files |

## Conventions

**Project environment variables** (Project Settings → Advanced):

| Variable | Required | Purpose |
|---|---|---|
| `CONNECTION_NAME` | Yes | Name of the Impala Data Connection, e.g. `Base Cluster - Impala` |
| `PROJECT_USER` | No | Overrides the user id used to name your database, table, experiment and model. Defaults to the platform-provided `PROJECT_OWNER` |

**Per-user naming** (the user id is lowercased, and any character other than `[a-z0-9_]` becomes `_`):

| Object | Name |
|---|---|
| Database | `logistics_mlops_<user>` |
| Table | `iot_fleet_<user>` |

Shared helpers and config live in `utils.py`. Numbered scripts are thin entry points that can
run in a Workbench session or as a Job.

## Roadmap

| Step | File(s) | Content | Status |
|---|---|---|---|
| 0 | `README.md`, `requirements.txt` | Project setup: create project from git, Python 3.11 runtime, environment variables, `pip install` | In progress |
| 1 | `00_datagen_file.py`, `utils.py` (+ optional `00_datagen.py` Spark) | Generate synthetic IoT data into `data/iot_fleet.csv` | File version tested locally; Spark version to run on AWC to confirm the Kerberos error |
| 2 | `01_train_xgboost.py` | Train XGBoost on `data/iot_fleet.csv` and log params, metrics, tags (data md5, row count) and the model (with signature) to MLflow | Built; logic tested locally with a stand-in model (no libomp on the Mac). To run on AWC |
| 3 | `02_api_deployment.py` | Register the model, then deploy it. **AWC change:** Workbench no longer deploys models. Deployment moves to a **Cloudera AI Inference service** app (AWC Console → Apps → Model Deployments) | **Plan:** first the script registers (`mlflow.register_model`) and you deploy by clicking. Then try a script-only deploy (needs an access key). Registration is built and tested locally (v1 then v2); not yet run on AWC |
| 4 | `03_newbatch.py` | Append a new batch of data to the Iceberg table | Not started |
| 5 | `04_train_xgboost.py` | Retrain on the new data and compare runs in MLflow | Not started |
| 6 | `05_api_redeployment.py` | Redeploy the endpoint with the new model version | Not started |
| 7 | `06_model_simulation.py` | Send simulated requests to the endpoint | Not started |
| 8 | `07_cml_prds.py` | Review baseline purpose first | Not started |

Each step follows the same loop: build it, run it on AWC, fix what breaks, write the exact
instructions into the README, then move on.

## Step 1: data generation

**Baseline behaviour (kept):**
- 1,440 rows (one per minute for a day) for 40 devices.
- Columns: `id`, `device_id`, `manufacturer`, `event_type`, `event_ts`, `longitude`, `latitude`, `iot_signal_1` to `iot_signal_4`, and the label `iot_failure` (about 10% positive).
- `iot_signal_2` = `iot_signal_1` + a random 0, 1 or 2.
- Each run drops and recreates the user's database, then writes an Iceberg table.

**Changes from the baseline:**
1. **Main path: pandas/numpy writing `data/iot_fleet.csv`** (`00_datagen_file.py`), with the same value ranges and distributions as the baseline. The Spark + `dbldatagen` + Iceberg version is kept as `00_datagen.py` (optional; needs Kerberos). An Impala-SQL version was tried (commit `d24838d`) and failed on Kerberos.
2. Device ids use a fixed seed, so later batches (`03_newbatch.py`) reuse the same fleet.
3. Python 3.11 compatible pins in `requirements.txt`. Unused packages are dropped.
4. `CONNECTION_NAME` comes from an environment variable instead of being hardcoded. The unused `STORAGE` is removed.
5. The `IotDataGen` class lives once in `utils.py` instead of being duplicated across files.
6. User ids are sanitised so database and table names are always valid.
7. A validation step prints the row count, sample rows and label balance.
8. `longitude` and `latitude` are `DOUBLE` instead of `FLOAT`, which avoids implicit-cast issues on Impala inserts.

**Tested locally** against a mocked Impala connection. Not yet run on AWC.

## Open questions

- [ ] Exact AWC console names and paths (Projects, Runtimes, Data Connections, Model Deployments). Verify against the UI and update the README.
- [x] Data Connection name in the AWC GCP environment: `Base Cluster - Impala` (Impala only, no Spark).
- [ ] Does the AWC workspace have internet access for `pip install` (PyPI)?
- [x] `impyla` is preinstalled in the Python 3.11 runtime.
- [ ] Data lake access: get a Kerberos keytab for `mvaliji@OLYMPUS.CLOUDERA.COM` (upload in User Settings → Hadoop Authentication), or ask the admin to enable JWT on the Impala connection. The workspace krb5.conf is at `/var/lib/cdsw/client-config/kerberos/krb5.conf`.
- [x] Git remote URL: https://github.com/mahmadv/awc-mlops
- [ ] What `07_cml_prds.py` does in the baseline, and whether to keep it.
- [x] Cloudera AI Inference instance exists and is running (`goes02-inference`). It has two tabs: **Model Deployments** (running models) and **Endpoints** (a stable URL through the AI gateway that routes to a deployment).
- [x] Where Inference gets models from: its **Deploy model** list is the model registry. Registering a run's model in Workbench (Experiments → run → Artifacts → Register Model) makes it show up there. Verified by hand with `IOTFailureClf-mvaliji`.
- [x] The AI Inference deploy failed with `No shape found in MLflow input`: it converts MLflow models to Triton and needs a **tensor** signature, not a column one. Fix: `01_train_xgboost.py` trains on a float32 numpy array, so the signature is `float32 [-1, 4]`.
- [x] Deployment v3 is Ready. Calls use the Open Inference Protocol v2 (`.../endpoints/<name>/v2/models/<model-id>/infer`) with a Bearer API key generated on the deployment page. `02_api_test.py` follows the Inference service's own code sample (the user wants it kept that simple): you paste in BASE_URL and MODEL_NAME, it asks for the key, and it sends 2 fixed rows. Tested locally against a fake server.
- [ ] Deploying by script: the Inference service API needs a login token. Check whether the Workbench session provides one (e.g. `/tmp/jwt`).
