import hashlib
import json
import logging
import os
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, request, send_from_directory
from werkzeug.utils import secure_filename

from charts import CHART_FILES
from model_training import (
    FEATURE_COLUMNS,
    MODEL_NAMES,
    generate_charts_from_artifacts,
    load_dataset,
    train_models,
)


logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "app_config.json"
ARTIFACTS_DIR = ROOT / "model_artifacts"
CHARTS_DIR = ARTIFACTS_DIR / "charts"
RESULTS_PATH = ARTIFACTS_DIR / "benchmark_results.json"
PAGE_ALIASES = {
    "LiveMachineDiagnostics.html": "live.html",
    "ModelBenchmarksReports.html": "benchmarks.html",
    "BatchFleetPrediction.html": "Batch.html",
    "DatasetLeakageAnalysis.html": "dataset.html",
    "ArchitectureGuidance.html": "architecture.html",
    "AboutDataset.html": "about.html",
}
ALLOWED_PAGES = {
    "live.html",
    "benchmarks.html",
    "Batch.html",
    "dataset.html",
    "architecture.html",
    "about.html",
}
ALLOWED_ASSETS = {"benchmarks.js", "batch.js", "dataset.js", "live.js", "styles.css"}

_TRAIN_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_MODEL_CACHE = {}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


def _configured_dataset_path():
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Dataset configuration was not found: {CONFIG_PATH}")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    configured_path = Path(config["dataset_path"]).expanduser()
    if not configured_path.is_absolute():
        configured_path = ROOT / configured_path
    return configured_path.resolve()


def _save_dataset_path(path):
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = ROOT / resolved
    resolved = resolved.resolve()
    if resolved.suffix.lower() != ".csv" or not resolved.is_file():
        raise ValueError("Select an existing CSV dataset.")
    try:
        stored_path = str(resolved.relative_to(ROOT))
    except ValueError:
        stored_path = str(resolved)
    CONFIG_PATH.write_text(
        json.dumps({"dataset_path": stored_path}, indent=2) + "\n",
        encoding="utf-8",
    )
    return resolved


def _read_results():
    if not RESULTS_PATH.is_file():
        return {"trained": False, "models": []}
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def _models_match_configured_dataset():
    if not RESULTS_PATH.is_file():
        return False
    try:
        results = _read_results()
        dataset_path = _configured_dataset_path()
        digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
        return (
            Path(results["dataset"]["path"]).resolve() == dataset_path
            and results["dataset"]["sha256"] == digest
            and bool(results["artifactVersion"])
        )
    except (FileNotFoundError, KeyError, json.JSONDecodeError, OSError):
        return False


def _load_model(artifact_version, model_id):
    cache_key = (artifact_version, model_id)
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

    model_path = ARTIFACTS_DIR / artifact_version / f"{model_id}.joblib"
    if not model_path.is_file():
        raise FileNotFoundError("Train the models before requesting predictions.")
    loaded = joblib.load(model_path)

    with _CACHE_LOCK:
        stale_keys = [key for key in _MODEL_CACHE if key[0] != artifact_version]
        for key in stale_keys:
            _MODEL_CACHE.pop(key, None)
        _MODEL_CACHE[cache_key] = loaded
    return loaded


def _clean_optional_field(value, fallback=""):
    if value is None or pd.isna(value):
        return fallback
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return int(value) if value.is_integer() else float(value)
    return str(value)


def _predict_records(model_id, records):
    model_id = model_id or "stack_ensemble"
    if model_id not in MODEL_NAMES:
        raise ValueError("Unsupported model; only the stacked ensemble strategy is enabled.")
    if not isinstance(records, list) or not records:
        raise ValueError("Provide at least one telemetry record.")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Each telemetry record must be a JSON object.")
    if not _models_match_configured_dataset():
        raise FileNotFoundError("The saved models do not match the configured dataset. Train the models again.")

    frame = pd.DataFrame(records)
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Missing prediction columns: " + ", ".join(missing))

    features = frame[FEATURE_COLUMNS].copy()
    if features.isnull().any().any():
        raise ValueError("Prediction inputs contain missing values.")
    features["Type"] = features["Type"].astype(str).str.strip().str.upper()
    if not set(features["Type"].unique()).issubset({"L", "M", "H"}):
        raise ValueError("Type values must be L, M, or H.")
    for column in FEATURE_COLUMNS[1:]:
        features[column] = pd.to_numeric(features[column], errors="raise")
        if not np.isfinite(features[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Prediction input {column} contains non-finite values.")

    results = _read_results()
    model = _load_model(results["artifactVersion"], model_id)
    if model_id == "isolation_forest":
        predictions = (model.predict(features) == -1).astype(int)
        scores = -model.decision_function(features)
        score_type = "anomaly_score"
    else:
        predictions = model.predict(features).astype(int)
        scores = model.predict_proba(features)[:, 1]
        score_type = "failure_probability"

    output = []
    for index, prediction in enumerate(predictions):
        record = records[index]
        output.append(
            {
                "udi": _clean_optional_field(record.get("UDI"), index + 1),
                "productId": _clean_optional_field(record.get("Product ID"), ""),
                "type": features.iloc[index]["Type"],
                "prediction": int(prediction),
                "label": "Failure risk" if prediction else "Nominal",
                "score": float(scores[index]),
                "scoreType": score_type,
                "sensors": {
                    column: float(features.iloc[index][column])
                    for column in FEATURE_COLUMNS[1:]
                },
            }
        )
    return output


@app.after_request
def add_response_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(404)
def handle_not_found(_error):
    return jsonify({"error": "Resource not found."}), 404


@app.errorhandler(405)
def handle_method_not_allowed(_error):
    return jsonify({"error": "Method not allowed."}), 405


@app.errorhandler(413)
def handle_payload_too_large(_error):
    return jsonify({"error": "Uploaded file exceeds the 16 MB limit."}), 413


@app.errorhandler(500)
def handle_internal_error(error):
    logger.exception("Unhandled server error: %s", error)
    return jsonify({"error": "Internal server error."}), 500


@app.get("/")
def home():
    return redirect("/benchmarks.html")


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/charts/<path:chart_name>")
def serve_chart(chart_name):
    filename = Path(chart_name).name
    if filename not in CHART_FILES.values():
        return jsonify({"error": "Chart not found."}), 404
    chart_path = CHARTS_DIR / filename
    if not chart_path.is_file():
        return jsonify({"error": "Chart has not been generated yet."}), 404
    return send_from_directory(CHARTS_DIR, filename)


@app.get("/api/charts")
def list_charts():
    available = {
        key: f"/charts/{filename}"
        for key, filename in CHART_FILES.items()
        if (CHARTS_DIR / filename).is_file()
    }
    return jsonify({"ready": len(available) == len(CHART_FILES), "charts": available})


@app.post("/api/charts/refresh")
def refresh_charts():
    try:
        results = generate_charts_from_artifacts(_configured_dataset_path(), ARTIFACTS_DIR)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"ready": True, "charts": results.get("charts", {}), "trainedAt": results.get("trainedAt")})


@app.get("/<path:requested_page>")
def serve_page(requested_page):
    filename = PAGE_ALIASES.get(Path(requested_page).name, Path(requested_page).name)
    if filename not in ALLOWED_PAGES and filename not in ALLOWED_ASSETS:
        return jsonify({"error": "Page not found."}), 404
    return send_from_directory(ROOT, filename)


@app.get("/api/health")
def health():
    try:
        dataset_path = _configured_dataset_path()
        dataset_exists = dataset_path.is_file()
    except (FileNotFoundError, KeyError, json.JSONDecodeError, OSError):
        dataset_exists = False
    return jsonify(
        {
            "status": "ok",
            "dataset_configured": dataset_exists,
            "trained": _models_match_configured_dataset(),
        }
    )


@app.get("/api/dataset")
def dataset_status():
    try:
        dataset_path = _configured_dataset_path()
        frame = load_dataset(dataset_path)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as error:
        return jsonify({"error": str(error)}), 400
    failure_count = int(frame["Machine failure"].sum())
    return jsonify(
        {
            "dataset_path": str(dataset_path),
            "rows": int(len(frame)),
            "failures": failure_count,
            "failure_rate": failure_count / len(frame),
            "trained": _models_match_configured_dataset(),
        }
    )


@app.put("/api/dataset/path")
def update_dataset_path():
    payload = request.get_json(silent=True) or {}
    dataset_path = payload.get("dataset_path")
    if not isinstance(dataset_path, str) or not dataset_path.strip():
        return jsonify({"error": "Provide a dataset_path."}), 400
    try:
        resolved = Path(dataset_path.strip()).expanduser()
        if not resolved.is_absolute():
            resolved = ROOT / resolved
        resolved = resolved.resolve()
        frame = load_dataset(resolved)
        resolved = _save_dataset_path(resolved)
    except (OSError, ValueError) as error:
        return jsonify({"error": str(error)}), 400
    failure_count = int(frame["Machine failure"].sum())
    return jsonify(
        {
            "dataset_path": str(resolved),
            "rows": int(len(frame)),
            "failures": failure_count,
            "failure_rate": failure_count / len(frame),
            "trained": _models_match_configured_dataset(),
        }
    )


@app.get("/api/benchmarks")
def benchmarks():
    results = _read_results()
    if results.get("trained") and not _models_match_configured_dataset():
        try:
            configured_path = str(_configured_dataset_path())
        except (FileNotFoundError, KeyError, json.JSONDecodeError, OSError):
            configured_path = ""
        return jsonify(
            {
                "trained": False,
                "stale": True,
                "models": [],
                "dataset_path": configured_path,
            }
        )
    return jsonify(results)


@app.post("/api/train")
def train():
    if not _TRAIN_LOCK.acquire(blocking=False):
        return jsonify({"error": "Model training is already in progress."}), 409
    try:
        results = train_models(_configured_dataset_path(), ARTIFACTS_DIR)
        with _CACHE_LOCK:
            _MODEL_CACHE.clear()
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as error:
        return jsonify({"error": str(error)}), 400
    finally:
        _TRAIN_LOCK.release()
    return jsonify(results)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        output = _predict_records(payload.get("model"), payload.get("records"))
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 409
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"predictions": output})


@app.post("/api/predict-csv")
def predict_csv():
    uploaded_file = request.files.get("file")
    if not uploaded_file or not secure_filename(uploaded_file.filename or "").lower().endswith(".csv"):
        return jsonify({"error": "Upload a CSV file."}), 400
    try:
        frame = pd.read_csv(uploaded_file)
        records = frame.to_dict(orient="records")
        output = _predict_records(request.form.get("model"), records)
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 409
    except (ValueError, TypeError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"predictions": output, "count": len(output)})


def run_server():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    threads = int(os.environ.get("WAITRESS_THREADS", "8"))
    try:
        from waitress import serve
    except ImportError:
        logger.warning("Waitress is not installed; falling back to Flask development server.")
        app.run(host=host, port=port, debug=False, threaded=True)
        return
    logger.info("Serving AI4I Predictive Maintenance app via Waitress on http://%s:%d", host, port)
    serve(app, host=host, port=port, threads=threads)


if __name__ == "__main__":
    run_server()
