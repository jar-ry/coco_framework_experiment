# End-to-End Snowflake ML Project: Customer Monthly Value Regression (V2)

## Objective

Build a production-grade, modular ML pipeline for predicting **MONTHLY_CUSTOMER_VALUE** (continuous regression) using Snowflake's native ML capabilities: Feature Store, Model Registry, Experiment Tracking, Hyperparameter Optimisation (HPO), ML Jobs (submit directory), Model Promotion (aliases), Batch Inference, SHAP Explainability, and Prediction Drift Monitoring.

All new artefacts live in **V2_** schemas within `RETAIL_REGRESSION_DEMO`. Source data comes from the existing `DS` schema. Code is fully modular under the current working directory (`test_framework/`) so it can be executed via CI/CD.

---

## 1. Environment & Infrastructure

| Resource | Value |
|---|---|
| **Database** | `RETAIL_REGRESSION_DEMO` |
| **Role** | `ACCOUNTADMIN` |
| **Warehouse** | `RETAIL_REGRESSION_DEMO_WH` (Medium) |
| **Compute Pool (ML Jobs)** | `CLV_MODEL_POOL_CPU` (CPU_X64_L, max 10 nodes) |
| **Python** | 3.11 (Snowpark-compatible) |

### New Schemas to Create

| Schema | Purpose |
|---|---|
| `V2_FEATURE_STORE` | Feature Store entities, feature views, dataset generation |
| `V2_EXPERIMENTS` | Experiment tracking, HPO runs, trial metrics |
| `V2_MODELS` | Model Registry, versioned models, aliases (STAGING/PROD) |
| `V2_INFERENCE` | Batch prediction output tables, monitoring tables |

```sql
USE ROLE ACCOUNTADMIN;
USE DATABASE RETAIL_REGRESSION_DEMO;
CREATE SCHEMA IF NOT EXISTS V2_FEATURE_STORE;
CREATE SCHEMA IF NOT EXISTS V2_EXPERIMENTS;
CREATE SCHEMA IF NOT EXISTS V2_MODELS;
CREATE SCHEMA IF NOT EXISTS V2_INFERENCE;
```

---

## 2. Source Data

Two tables in `RETAIL_REGRESSION_DEMO.DS`:

### `CUSTOMERS` (10,000 rows)
| Column | Type | Description |
|---|---|---|
| CUSTOMER_ID | NUMBER | Primary key |
| AGE | NUMBER | Customer age |
| ANNUAL_INCOME | NUMBER | Annual income |
| LOYALTY_TIER | VARCHAR | low / medium / high |
| GENDER | VARCHAR | male / female |
| STATE | VARCHAR | Australian state code (NSW, VIC, QLD, WA, SA, TAS, ACT) |
| TENURE_MONTHS | NUMBER | Months since signup |
| SIGNUP_DATE | DATE | Original signup date |
| UPDATED_AT | TIMESTAMP_NTZ | Row last-modified timestamp |

### `PURCHASE_BEHAVIOR` (10,000 rows)
| Column | Type | Description |
|---|---|---|
| CUSTOMER_ID | NUMBER | Foreign key to CUSTOMERS |
| AVG_ORDER_VALUE | NUMBER(10,2) | Average order value ($) |
| PURCHASE_FREQUENCY | NUMBER(5,2) | Purchases per month |
| RETURN_RATE | NUMBER(5,2) | Return rate (%) |
| **MONTHLY_CUSTOMER_VALUE** | **NUMBER(12,2)** | **Target variable** |
| LAST_PURCHASE_DATE | DATE | Date of most recent purchase |
| TOTAL_ORDERS | NUMBER | Lifetime order count |
| UPDATED_AT | TIMESTAMP_NTZ | Row last-modified timestamp |

### Existing Feature Store Reference (read-only, do NOT modify)

- **Schema**: `RETAIL_REGRESSION_DEMO.FEATURE_STORE`
- **Feature View**: `FV_PREPROCESS` (v1) - Dynamic table joining CUSTOMERS + PURCHASE_BEHAVIOR with engineered features:
  - `AVERAGE_ORDER_PER_MONTH` = TOTAL_ORDERS / TENURE_MONTHS
  - `DAYS_SINCE_LAST_PURCHASE` = DATEDIFF(day, LAST_PURCHASE_DATE, BEHAVIOR_UPDATED_AT)
  - `DAYS_SINCE_SIGNUP` = DATEDIFF(day, SIGNUP_DATE, BEHAVIOR_UPDATED_AT)
  - `EXPECTED_DAYS_BETWEEN_PURCHASES` = 30 / PURCHASE_FREQUENCY
  - `DAYS_SINCE_EXPECTED_LAST_PURCHASE_DATE` = DAYS_SINCE_LAST_PURCHASE - EXPECTED_DAYS_BETWEEN_PURCHASES
- **Entity**: `CUSTOMER` (join key: CUSTOMER_ID)
- **Timestamp Column**: `BEHAVIOR_UPDATED_AT`
- This can be **referenced for transformation logic inspiration** but the V2 project must create its own feature views in `V2_FEATURE_STORE`.

---

## 3. Local Project Structure

```
test_framework/
├── PROJECT_PROMPT.md              # This file
├── config/
│   └── project_config.yaml        # Centralised config (schemas, warehouse, compute pool, model name, etc.)
├── pipelines/
│   ├── __init__.py
│   ├── 01_setup_infrastructure.py # Create schemas, stages, grants
│   ├── 02_feature_engineering.py  # Feature Store: entities, feature views, dataset generation
│   ├── 03_training_job/           # ML Jobs submit directory
│   │   ├── train.py               # Main training script (HPO, experiment tracking, model registry)
│   │   └── requirements.txt       # Dependencies for the container runtime
│   ├── 04_model_promotion.py      # Alias-based promotion (STAGING → PROD)
│   ├── 05_batch_inference.py      # Score all customers, write to V2_INFERENCE
│   ├── 06_explainability.py       # SHAP via Model Registry explain()
│   └── 07_monitoring.py           # Prediction drift detection
├── utils/
│   ├── __init__.py
│   ├── connection.py              # Snowflake connection helper (uses SNOWFLAKE_CONNECTION_NAME env var)
│   └── config_loader.py           # Load project_config.yaml
├── run_pipeline.py                # Orchestrator: run all or specific pipeline steps
└── requirements.txt               # Local dev dependencies
```

---

## 4. Pipeline Details

### Pipeline 1: Setup Infrastructure (`01_setup_infrastructure.py`)

- Create all four V2_ schemas if not exist
- Create internal stage `V2_MODELS.MODEL_ARTIFACTS` for any supplementary artefacts
- Validate warehouse and compute pool exist and are accessible
- All config driven from `project_config.yaml`

### Pipeline 2: Feature Engineering (`02_feature_engineering.py`)

Using `snowflake.ml.feature_store`:

1. **Create Entity**: `CUSTOMER_V2` with join key `CUSTOMER_ID`
2. **Create Feature View**: `FV_CUSTOMER_FEATURES_V2` (version 1)
   - **Source tables**: `DS.CUSTOMERS` joined with `DS.PURCHASE_BEHAVIOR` on `CUSTOMER_ID`
   - **Timestamp column**: Use `BEHAVIOR_UPDATED_AT` (derived from PURCHASE_BEHAVIOR.UPDATED_AT) for point-in-time correctness
   - **Engineered features** (recreate from scratch, inspired by existing FV_PREPROCESS):
     - `AVERAGE_ORDER_PER_MONTH` = TOTAL_ORDERS / TENURE_MONTHS
     - `DAYS_SINCE_LAST_PURCHASE` = DATEDIFF(day, LAST_PURCHASE_DATE, BEHAVIOR_UPDATED_AT)
     - `DAYS_SINCE_SIGNUP` = DATEDIFF(day, SIGNUP_DATE, BEHAVIOR_UPDATED_AT)
     - `EXPECTED_DAYS_BETWEEN_PURCHASES` = 30 / PURCHASE_FREQUENCY
     - `DAYS_SINCE_EXPECTED_LAST_PURCHASE_DATE` = DAYS_SINCE_LAST_PURCHASE - EXPECTED_DAYS_BETWEEN_PURCHASES
     - `INCOME_PER_ORDER` = ANNUAL_INCOME / NULLIF(TOTAL_ORDERS, 0) *(new feature)*
     - `VALUE_PER_FREQUENCY` = AVG_ORDER_VALUE * PURCHASE_FREQUENCY *(new feature)*
     - `RETURN_ADJUSTED_VALUE` = AVG_ORDER_VALUE * (1 - RETURN_RATE / 100) *(new feature)*
   - **Refresh**: `target_lag = '1 hour'`, warehouse = `RETAIL_REGRESSION_DEMO_WH`
3. **Generate Training Dataset**: Use `feature_view.generate_dataset()` with a spine DataFrame containing CUSTOMER_ID + timestamp to produce a point-in-time correct training dataset
   - Include the target column `MONTHLY_CUSTOMER_VALUE` from the spine
   - Save/materialise the dataset for reproducibility

### Pipeline 3: Training Job (`03_training_job/` - ML Jobs Submit Directory)

This is the **submit directory** for `snowflake.ml.jobs.submit_directory()`. It runs on compute pool `CLV_MODEL_POOL_CPU`.

#### `train.py` (entry point):

1. **Connect** to Snowflake using Snowpark session from within the job container
2. **Load data** from the generated training dataset (or directly from the materialised feature view)
3. **Preprocessing**:
   - One-hot encode categoricals: `GENDER`, `STATE`, `LOYALTY_TIER`
   - Standard scale numericals
   - Train/test split (80/20, stratified by `LOYALTY_TIER` if possible, else random)
   - Use `sklearn.pipeline.Pipeline` or `snowflake.ml.modeling.pipeline.Pipeline` for reproducibility
4. **Experiment Tracking**: Use Snowflake experiment tracking to create/get experiment `customer_value_xgboost_v2`
5. **HPO - Random Search (10 trials)** over XGBoost:
   - **Search space**:
     - `n_estimators`: [100, 200, 300, 500, 800]
     - `max_depth`: [3, 4, 5, 6, 8, 10]
     - `learning_rate`: [0.01, 0.05, 0.1, 0.2]
     - `subsample`: [0.6, 0.7, 0.8, 0.9, 1.0]
     - `colsample_bytree`: [0.6, 0.7, 0.8, 0.9, 1.0]
     - `min_child_weight`: [1, 3, 5, 7]
     - `reg_alpha`: [0, 0.01, 0.1, 1.0]
     - `reg_lambda`: [0.5, 1.0, 1.5, 2.0]
   - For each trial:
     - Log hyperparameters to the experiment run
     - Train XGBRegressor
     - Evaluate on test set
     - Log metrics: `RMSE`, `MAE`, `R2`, `MAPE`
     - Log the trial to the experiment
6. **Select best model** by lowest RMSE
7. **Register best model** in Snowflake Model Registry:
   - **Model name**: `CUSTOMER_VALUE_XGBOOST_V2`
   - **Registry schema**: `V2_MODELS`
   - **Target platforms**: Both `TargetPlatform.WAREHOUSE` AND `TargetPlatform.SNOWPARK_CONTAINER_SERVICES`
   - **sample_input_data**: provide a sample DataFrame for schema inference
   - **metrics**: log final RMSE, MAE, R2, MAPE as model version metrics
   - **comment**: include experiment name and best hyperparameters summary
   - **conda_dependencies**: only specify if XGBoost is not available in default Snowflake conda channel

#### `requirements.txt`:
```
snowflake-ml-python
xgboost
scikit-learn
pandas
numpy
```

#### Submission code (in `03_training_job/` or called from orchestrator):
```python
from snowflake.ml.jobs import submit_directory

job = submit_directory(
    directory="pipelines/03_training_job",
    entrypoint="train.py",
    stage_name="V2_MODELS.MODEL_ARTIFACTS",
    compute_pool="CLV_MODEL_POOL_CPU",
    stage_name_for_resources="V2_MODELS.MODEL_ARTIFACTS",
)
```

### Pipeline 4: Model Promotion (`04_model_promotion.py`)

1. Connect to the Model Registry in `V2_MODELS`
2. Get the model `CUSTOMER_VALUE_XGBOOST_V2`
3. List all versions and their metrics
4. **Promotion logic**:
   - If no `PROD` alias exists yet → set `PROD` alias on the latest version
   - If `PROD` alias exists → compare latest version's RMSE against current PROD version's RMSE
   - If new version is better (lower RMSE) → move `PROD` alias to new version, set `STAGING` alias on previous PROD
   - Log promotion event (version promoted, metrics comparison)
5. Print promotion summary

### Pipeline 5: Batch Inference (`05_batch_inference.py`)

1. Get the `PROD` aliased model version from registry
2. Load current feature data from `V2_FEATURE_STORE` feature view (all customers)
3. Run inference using `model_version.run()` (warehouse-based inference since we registered for WAREHOUSE)
4. Write predictions to `V2_INFERENCE.CUSTOMER_VALUE_PREDICTIONS`:
   - Schema: `CUSTOMER_ID`, `PREDICTED_VALUE`, `PREDICTION_TIMESTAMP`, `MODEL_VERSION`, `MODEL_NAME`
5. Append to prediction history table `V2_INFERENCE.PREDICTION_HISTORY` (for monitoring)

### Pipeline 6: Explainability (`06_explainability.py`)

1. Get the `PROD` model version from registry
2. Load a sample of customer features (e.g., 100 customers or specific customer IDs)
3. Call `model_version.explain()` (uses built-in SHAP) to get SHAP values
4. Process and store SHAP results:
   - Write to `V2_INFERENCE.SHAP_EXPLANATIONS` table: `CUSTOMER_ID`, `FEATURE_NAME`, `SHAP_VALUE`, `BASE_VALUE`, `EXPLANATION_TIMESTAMP`
   - Calculate global feature importance (mean |SHAP value| per feature)
   - Write global importances to `V2_INFERENCE.FEATURE_IMPORTANCE`: `FEATURE_NAME`, `MEAN_ABS_SHAP`, `RANK`, `RUN_TIMESTAMP`

### Pipeline 7: Prediction Drift Monitoring (`07_monitoring.py`)

1. Load **baseline predictions** (first batch inference run stored in `PREDICTION_HISTORY`)
2. Load **current predictions** (latest batch inference run)
3. Calculate drift metrics:
   - **PSI (Population Stability Index)** on predicted value distribution
   - **KS statistic** (Kolmogorov-Smirnov) between baseline and current prediction distributions
   - **Mean prediction shift** (absolute difference in mean predictions)
   - **Standard deviation shift**
4. Write monitoring results to `V2_INFERENCE.DRIFT_MONITORING`:
   - `RUN_TIMESTAMP`, `BASELINE_RUN_TIMESTAMP`, `CURRENT_RUN_TIMESTAMP`
   - `PSI_SCORE`, `KS_STATISTIC`, `KS_P_VALUE`
   - `BASELINE_MEAN`, `CURRENT_MEAN`, `MEAN_SHIFT`
   - `BASELINE_STD`, `CURRENT_STD`, `STD_SHIFT`
   - `DRIFT_DETECTED` (boolean: PSI > 0.2 or KS p-value < 0.05)
5. Print drift summary and alert if drift detected

---

## 5. Configuration (`config/project_config.yaml`)

```yaml
snowflake:
  database: RETAIL_REGRESSION_DEMO
  role: ACCOUNTADMIN
  warehouse: RETAIL_REGRESSION_DEMO_WH
  compute_pool: CLV_MODEL_POOL_CPU

schemas:
  feature_store: V2_FEATURE_STORE
  experiments: V2_EXPERIMENTS
  models: V2_MODELS
  inference: V2_INFERENCE
  source: DS

source_tables:
  customers: DS.CUSTOMERS
  purchase_behavior: DS.PURCHASE_BEHAVIOR

feature_store:
  entity_name: CUSTOMER_V2
  entity_join_key: CUSTOMER_ID
  feature_view_name: FV_CUSTOMER_FEATURES_V2
  feature_view_version: "1"
  timestamp_col: BEHAVIOR_UPDATED_AT
  refresh_lag: "1 hour"

model:
  name: CUSTOMER_VALUE_XGBOOST_V2
  target_column: MONTHLY_CUSTOMER_VALUE
  algorithm: xgboost
  target_platforms:
    - WAREHOUSE
    - SNOWPARK_CONTAINER_SERVICES

training:
  test_size: 0.2
  random_state: 42
  categorical_features:
    - GENDER
    - STATE
    - LOYALTY_TIER
  hpo:
    method: random_search
    n_trials: 10
    scoring_metric: rmse
    param_space:
      n_estimators: [100, 200, 300, 500, 800]
      max_depth: [3, 4, 5, 6, 8, 10]
      learning_rate: [0.01, 0.05, 0.1, 0.2]
      subsample: [0.6, 0.7, 0.8, 0.9, 1.0]
      colsample_bytree: [0.6, 0.7, 0.8, 0.9, 1.0]
      min_child_weight: [1, 3, 5, 7]
      reg_alpha: [0, 0.01, 0.1, 1.0]
      reg_lambda: [0.5, 1.0, 1.5, 2.0]

monitoring:
  drift_thresholds:
    psi: 0.2
    ks_p_value: 0.05

inference:
  prediction_table: CUSTOMER_VALUE_PREDICTIONS
  history_table: PREDICTION_HISTORY
  shap_table: SHAP_EXPLANATIONS
  importance_table: FEATURE_IMPORTANCE
  drift_table: DRIFT_MONITORING
```

---

## 6. Pipeline Orchestrator (`run_pipeline.py`)

```
python run_pipeline.py --step all                    # Run full pipeline
python run_pipeline.py --step setup                  # 01 only
python run_pipeline.py --step features               # 02 only
python run_pipeline.py --step train                  # 03 only (submit ML Job)
python run_pipeline.py --step promote                # 04 only
python run_pipeline.py --step infer                  # 05 only
python run_pipeline.py --step explain                # 06 only
python run_pipeline.py --step monitor                # 07 only
python run_pipeline.py --step train,promote,infer    # Multiple steps
```

The orchestrator:
- Loads `project_config.yaml`
- Establishes Snowflake connection via `SNOWFLAKE_CONNECTION_NAME` env var (defaults to connection name in config)
- Runs requested pipeline steps in order
- Prints summary of each step's outcome
- Returns non-zero exit code on failure (CI/CD friendly)

---

## 7. CI/CD Considerations

- All pipeline steps are idempotent (safe to re-run)
- Config is externalised in YAML (no hardcoded values in pipeline scripts)
- Connection uses `SNOWFLAKE_CONNECTION_NAME` environment variable
- ML Jobs submit directory is self-contained (`03_training_job/` has its own `requirements.txt`)
- Each pipeline step can be run independently or as part of a full run
- Exit codes propagate for CI/CD orchestrators (GitHub Actions, Azure DevOps, etc.)
- Schema creation is guarded with `IF NOT EXISTS`

---

## 8. Key Snowflake ML APIs Used

| Capability | API / Module |
|---|---|
| Feature Store | `snowflake.ml.feature_store.FeatureStore`, `Entity`, `FeatureView` |
| Experiment Tracking | `snowflake.ml.experiment.Experiment` |
| Model Registry | `snowflake.ml.registry.Registry`, `model.log_model()` |
| Model Promotion | `model_version.set_alias()`, `model.version("PROD")` |
| HPO | `sklearn.model_selection.RandomizedSearchCV` (inside ML Job) |
| ML Jobs | `snowflake.ml.jobs.submit_directory()` |
| SHAP Explainability | `model_version.explain()` (built-in) |
| Inference | `model_version.run()` (warehouse-based SQL inference) |
| Target Platforms | `TargetPlatform.WAREHOUSE`, `TargetPlatform.SNOWPARK_CONTAINER_SERVICES` |

---

## 9. Execution Order

```
1. Setup Infrastructure     → Creates schemas, stages, validates resources
2. Feature Engineering      → Creates Feature Store entities, feature views, generates training dataset
3. Training Job (ML Jobs)   → Submits HPO job to CLV_MODEL_POOL_CPU, trains XGBoost (10 trials), registers best model
4. Model Promotion          → Sets PROD alias on best model version
5. Batch Inference          → Scores all customers using PROD model, writes predictions
6. Explainability           → Runs SHAP explain() on sample, stores feature importances
7. Monitoring               → Computes prediction drift (PSI, KS) between baseline and current
```

---

## 10. Constraints & Notes

- **Do NOT modify** anything in the existing `FEATURE_STORE`, `DS`, or `MODELLING` schemas
- All new objects go in `V2_*` schemas only
- Use `ACCOUNTADMIN` role for all operations
- The existing model `UC01_SNOWFLAKEML_RF_REGRESSOR_MODEL` in `MODELLING` schema is for reference only
- Feature views are **managed** (Snowflake owns the dynamic table lifecycle)
- Training dataset should use point-in-time correct feature retrieval via Feature Store's `generate_dataset()`
- Model registered with both target platforms to enable SQL inference (`run()`) AND SHAP explainability (`explain()`)
