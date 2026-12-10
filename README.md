# Machine Maintenance Classification

**EGT309 — AI Solution Development | Group: Hello**

This project uses machine sensor readings to classify whether maintenance is required (`maintenance_required`: 0 = No, 1 = Yes). It combines exploratory data analysis, SQLite ingestion, preprocessing, model tuning and evaluation in a Docker-based workflow.

The models classify maintenance needs at the time of a reading. The current evaluation does not establish how long before a future failure an alert can be raised.

## 1. Team and responsibilities

| Member | Assigned Python files | Main responsibilities |
|---|---|---|
| Seth | `src/logistic_regression.py`, `src/evaluate.py` | Logistic Regression training and tuning; evaluation metrics, confusion matrices, precision–recall curves and feature importance |
| Julius | `src/gradient_boost.py`, `src/ingestion.py` | Histogram Gradient Boosting training and tuning; CSV ingestion into SQLite and data loading |
| Ernst | `src/random_forest.py`, `src/leakage.py`, `src/preprocessing.py` | Random Forest training and tuning; leakage diagnostics, cleaning and feature engineering |

The filenames above match the repository. Configuration, pipeline entry point, utilities, notebooks and the optional assistant support the combined workflow.

## 2. Repository guide

| Location | Contents |
|---|---|
| `data/proj_machine_readings.csv` | Fixed source dataset supplied for the project |
| `data/machine_readings.db` | SQLite database containing raw readings and the generated cleaned table |
| `eda.ipynb` | Data-quality checks, relationships, target analysis and feature decisions |
| `src/` | Ingestion, preprocessing, leakage diagnostics, three model trainers, evaluation and utilities |
| `config.yaml` | Paths, input features, cleaning options, tuning grids and evaluation settings |
| `saved_models/` | Fitted `.joblib` model pipelines |
| `saved_models/results/` | Comparison table, leakage report, precision–recall plot and per-model results |
| `Dockerfile`, `docker-compose.yml` | Shared container image and services for training and JupyterLab |
| `run.sh`, `requirements.txt` | Pipeline launcher and Python dependencies |
| `src/code_assistant.py` | Optional API-powered coding assistant |
| `code_assistant.ipynb` | Separate notebook for coding chat and code suggestions |
| `assistant_config.example.yaml` | Shareable assistant configuration template |

Each model's results folder contains `best_params.json`, `metrics.csv`, `confusion_matrix.png`, `feature_importance.csv` and `feature_importance.png`.

## 3. Running the project

### Docker pipeline

Install Docker Desktop and make sure it is running. Open a terminal in the repository root, where `docker-compose.yml` is located.

```bash
docker compose run --rm --build pipeline
```

This runs the complete workflow:

1. Load the supplied CSV into SQLite when the raw table needs to be created.
2. Read the table, clean readings and create sensor features.
3. Create the training/test split and run training-only leakage diagnostics.
4. Tune and fit each enabled model.
5. Save fitted pipelines and evaluation outputs under `saved_models/`.

The `data/`, `saved_models/` and configuration mounts keep the relevant files available on your computer. Rebuild after changing Python source or dependencies. The raw SQLite table is reused by default; set `ingestion.rebuild_db: true` in `config.yaml` if it needs refreshing from the CSV.

### JupyterLab development environment

```bash
docker compose up --build eda
```

Open **http://localhost:8888/lab** and select `eda.ipynb` or `code_assistant.ipynb`. The project folder is mounted into the container, so saved notebook changes remain on your computer.

To shut down the Compose services:

```bash
docker compose down
```

### Without Docker

Use a compatible Python environment; the Docker image uses Python 3.12.

```bash
python -m pip install -r requirements.txt
python -m src.main --config config.yaml
```

The equivalent launcher, when Bash is available, is `bash run.sh`. Use `python -m src.main --config another_config.yaml` to run a separate configuration.

## 4. Dataset and EDA findings

The supplied CSV contains **100,000 readings from 50 machines**, covering approximately 69 days. The dataset is fixed; this project does not require additional data collection.

| Finding | Implication for the pipeline |
|---|---|
| No duplicate rows were found | Preserve the observations; retain duplicate checking in preprocessing |
| Temperature is missing in 14,000 rows (14%) | Keep these rows and record missingness; handle missing values within the training pipeline |
| Vibration has 6,703 negative values | Apply `abs()` based on the distribution and anomaly-pattern evidence supporting a sign error |
| Approximately 19.7% of readings require maintenance | Report precision, recall and F1 alongside accuracy |
| High temperature and vibration are associated with maintenance | Retain extreme readings and add threshold-based features |
| Humidity, pressure and energy showed little predictive signal in the analyses | Keep them in the baseline and examine their contribution through feature importance |
| Tested machine/time patterns provided little evidence of useful signal | Exclude identifiers from model inputs; use a reproducible stratified split |

Missing-temperature checks were consistent with approximately random missingness across the examined variables; they do not prove a missing-completely-at-random mechanism. Likewise, weak correlations do not prove independence or a fixed limit on predictive performance.

## 5. Cleaning, features and leakage precautions

The five original sensor inputs are `temperature`, `vibration`, `humidity`, `pressure` and `energy_consumption`.

| Engineered feature | Definition | Purpose |
|---|---|---|
| `temperature_missing` | 1 when the original temperature is missing | Preserve information about missing readings |
| `temp_over_90` | Temperature > 90 | Represent the observed temperature threshold |
| `vib_over_80` | Corrected vibration > 80 | Represent the observed vibration threshold |
| `temp_dist_to_limit` | Temperature − 90 | Measure distance from the temperature threshold |
| `vib_dist_to_limit` | Corrected vibration − 80 | Measure distance from the vibration threshold |

Flags are created before imputation. A missing temperature has a zero temperature-threshold flag and a missing distance value. The missingness indicator identifies this situation.

Logistic Regression and Random Forest use median imputation inside their sklearn pipelines. Logistic Regression also uses `StandardScaler`. These learned preprocessing steps are fitted within each CV training fold. Histogram Gradient Boosting handles missing values natively. The cleaned SQLite table retains missing temperatures rather than storing a median learned from the full dataset.

### Target-related columns

The following relationship matches the labels in the supplied dataset:

```text
maintenance_required =
    (machine_status == 2)
    OR (anomaly_flag == 1)
    OR (predicted_remaining_life < 20)
```

The sensor-based baseline excludes `machine_status`, `anomaly_flag`, `predicted_remaining_life`, `downtime_risk` and `failure_type`. These provide direct target-rule inputs, duplicate diagnostic information or describe recorded failures. Whether an upstream diagnostic feature is appropriate in a different application depends on how it was generated and when it becomes available.

All machine-status groups remain in the dataset. Excluding a column does not mean removing readings from failed machines.

`src/leakage.py` checks feature purity and cross-validated score improvements on training data only. It produces a report and warnings; it does not automatically remove features. Strong predictive power alone is not proof of leakage. The actual input list is controlled by `features.model_columns` in `config.yaml`.

## 6. Models and hyperparameter tuning

All models use the same **80% training / 20% test split**, stratified by the target with random seed 42. Five-fold stratified cross-validation runs within the training portion, and `GridSearchCV` selects hyperparameters using mean validation **F1**.

| Model | Reason for inclusion | Tuned parameters | Combinations |
|---|---|---|---:|
| Logistic Regression | Simple baseline; threshold flags allow it to represent abrupt sensor effects | Regularisation strength `C`, class weight | 8 |
| Random Forest | Ensemble of trees that captures nonlinear relationships | Number of trees, maximum depth, minimum leaf size | 18 |
| Histogram Gradient Boosting | Sequential tree ensemble with native missing-value handling | Learning rate, leaf count, minimum leaf size, L2 regularisation, class weight | 32 |

Grid search is practical for these small search spaces and checks every listed combination. Each model has its own grid; using one search method does not mean using identical model settings.

After tuning, the selected configuration for each model is refitted on the full training portion. Test classification uses a probability threshold of **0.5**. Changing this threshold can trade precision for recall; any threshold selection should use validation predictions rather than the test curve.

## 7. Evaluation and saved results

| Metric | Why it is reported |
|---|---|
| Recall | Measures the proportion of maintenance-required readings detected |
| Precision | Measures the proportion of maintenance alerts that are correct |
| F1 | Balances precision and recall; used for CV hyperparameter selection |
| Average precision (AP) | Summarises the precision–recall performance across probability thresholds |
| ROC-AUC | Measures ranking discrimination across the two classes |
| Accuracy | Provides an overall measure, interpreted alongside minority-class performance |
| Confusion matrix | Shows correct predictions, false alarms and missed maintenance cases |

The saved sensor-only results use **20,000 test readings**, including **3,939 maintenance-positive readings**:

| Model | Precision | Recall | F1 | ROC-AUC | AP | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 99.56% | 40.06% | 0.5713 | 0.7219 | 0.6103 | 88.16% |
| Logistic Regression | 100.00% | 39.98% | 0.5713 | 0.7193 | 0.6094 | 88.18% |
| Histogram Gradient Boosting | 100.00% | 39.98% | 0.5713 | 0.7201 | 0.6075 | 88.18% |

Source: [`saved_models/results/model_comparison.csv`](saved_models/results/model_comparison.csv). These are recorded outputs, not a guarantee for future data. Precision of 100% here means no false positives in this test evaluation; recall shows that many maintenance cases were still missed.

Permutation importance uses average precision as its scoring metric. Correlated sensor features and their engineered copies can substitute for one another, so individual importance values should not be interpreted as independent contributions.

## 8. Coding assistant

The assistant offers coding chat and explicit code-completion suggestions in a separate notebook. It uses an external compatible language-model API; it is not one of the maintenance classifiers and does not improve their scores.

1. Copy `assistant_config.example.yaml` to `assistant_config.yaml` in the project root.
2. Set the provider's full chat-completions endpoint and model ID.
3. Open `code_assistant.ipynb` in JupyterLab and run its cells in order.
4. Enter the API key in the hidden prompt, then use the chat or code-suggestion tab.

The `ipywidgets` dependency supplies the interface. The assistant sends submitted text and limited chat history; it does not automatically inspect the repository or dataset. Suggestions are displayed for review and manual copying, not executed automatically.

Keep `assistant_config.yaml` and API credentials out of GitHub. The example configuration is safe to share. A compatible API account and any required credits must be configured separately. Clear private notebook outputs before sharing.