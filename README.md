# AI4I 2020 Predictive Maintenance System

An end-to-end industrial predictive maintenance web application built on the **AI4I 2020 Predictive Maintenance Dataset** (`10,000` operational cycles, `339` machine failures, `3.39%` failure base rate). It trains a leakage-safe **2-layer stacked ensemble**, generates Matplotlib evaluation plots, and serves live diagnostics, batch fleet CSV scoring, and benchmark reports through a Waitress + Flask backend.

---

## System Architecture

### Full System & Data-Flow Architecture

![System Architecture Diagram](docs/system-architecture.jpg)

### End-to-End Pipeline Flow

![Stacked Ensemble Pipeline Flow](docs/pipeline-architecture.png)

---

## 2-Layer Stacked Ensemble Strategy

To avoid target leakage, identifiers (`UDI`, `Product ID`) and post-failure diagnostic indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are strictly excluded from all training and inference inputs.

- **Pre-Failure Inputs (6 features)**:
  - `Type` (`L`, `M`, `H` — one-hot encoded)
  - `Air temperature [K]`
  - `Process temperature [K]`
  - `Rotational speed [rpm]`
  - `Torque [Nm]`
  - `Tool wear [min]`
- **Layer 1 (`BaseStackLayer` — 5-fold stratified out-of-fold)**:
  - `XGBoost` (`scale_pos_weight`)
  - `Logistic Regression` (`class_weight="balanced"`)
  - `Gradient Boosting` (balanced `sample_weight`)
  - `AdaBoost` (balanced `sample_weight`)
  - `Isolation Forest` (fitted on nominal `y == 0` samples; mapped via sigmoid of `-decision_function`)
- **Layer 2 (Final Decision Layer — `DecisionLayerConsensus`)**:
  - `Decision Tree` (`max_depth=4`)
  - `Random Forest` (`n_estimators=300`, `max_depth=6`)
  - `Extra Trees` (`n_estimators=300`, `max_depth=6`)
  - Combined via soft-voting into a unified **`Stacked Decision Layer Ensemble`** (`stack_ensemble`).

### Held-Out Test Performance (`80/20` stratified split, `n = 2,000`)

| Metric | Stacked Decision Layer Ensemble |
| --- | ---: |
| **Accuracy** | `98.40%` (`0.9840`) |
| **Precision** | `79.03%` (`0.7903`) |
| **Recall (Failure Class)** | `72.06%` (`0.7206`) |
| **F1-Score** | `75.38%` (`0.7538`) |
| **ROC-AUC** | `0.9642` |
| **PR-AUC** | `0.7986` |
| **Confusion Matrix** | `TN=1,919` · `FP=13` · `FN=19` · `TP=49` |

---

## Web Application Pages & API

### UI Pages
- **`/benchmarks.html`** (default `/`): Ensemble strategy KPIs, evaluation metric breakdown, confusion matrix, classification report, CSV export, and Matplotlib benchmark charts (`model_comparison.png`, `roc_pr_curves.png`, `confusion_matrices.png`).
- **`/live.html`**: Interactive single-unit sensor sliders, product quality type selector (`L`/`M`/`H`), failure-mode presets, and real-time risk gauge.
- **`/Batch.html`**: Drag-and-drop / CSV fleet scoring, risk tier filtering (`Critical`, `At-Risk`, `Healthy`), search, and maintenance report CSV export.
- **`/dataset.html`**: Target leakage prevention rules, class imbalance overview, and Matplotlib sensor distribution chart (`dataset_distributions.png`).
- **`/architecture.html`**: 2-layer stacked architecture and operator workflow SOPs.
- **`/about.html`**: 14-column AI4I 2020 schema dictionary.

### REST API Endpoints
- `GET /api/health` — Service health, dataset configuration, and trained-model status
- `GET /api/dataset` · `PUT /api/dataset/path` — Dataset summary and path configuration (`app_config.json`)
- `GET /api/benchmarks` · `POST /api/train` — Ensemble evaluation metrics and thread-locked training
- `POST /api/predict` · `POST /api/predict-csv` — JSON and CSV batch inference using the cached `stack_ensemble` model
- `GET /api/charts` · `POST /api/charts/refresh` · `GET /charts/<chart_name>` — Headless Matplotlib PNG generation and serving

---

## Project Structure

```text
teamD/
├── app.py                          # Waitress WSGI + Flask API server & model cache
├── model_training.py               # Dataset validation, 2-layer stacked training & pruning
├── charts.py                       # Headless Matplotlib (Agg) visualization generator
├── test_app.py                     # Automated pytest suite
├── ai4i2020.csv                    # AI4I 2020 dataset (10,000 rows, 14 columns)
├── app_config.json                 # Configured dataset path
├── requirements.txt                # Python dependencies
├── docs/                           # Architecture diagrams for README
│   ├── system-architecture.jpg
│   └── pipeline-architecture.png
├── benchmarks.html / benchmarks.js # Ensemble performance dashboard
├── live.html / live.js             # Live telemetry diagnostics
├── Batch.html / batch.js           # Batch fleet CSV scoring
├── dataset.html / dataset.js       # Dataset exploration & leakage guard
├── architecture.html               # Architecture & SOPs documentation
└── about.html                      # Dataset schema dictionary
```

---

## Quick Start

1. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run the production server**:
   ```powershell
   python app.py
   ```
   Open **http://127.0.0.1:5000** in your browser.
3. **Run automated tests**:
   ```powershell
   python -m pytest -v
   ```
