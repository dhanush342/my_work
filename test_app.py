import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import pytest

import app as flask_app
from model_training import FEATURE_COLUMNS, MODEL_NAMES, TARGET_COLUMN, load_dataset, train_models


ROOT = Path(__file__).resolve().parent


class _DomInspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.scripts = []
        self.ids = set()
        self.plain_scripts = 0

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if "id" in attr_map:
            self.ids.add(attr_map["id"])
        if tag == "a" and "href" in attr_map:
            self.links.append(attr_map["href"])
        if tag == "script":
            if "src" in attr_map:
                self.scripts.append(attr_map["src"])
            elif attr_map.get("type") == "text/plain":
                self.plain_scripts += 1


def test_leakage_columns_excluded():
    leakage_columns = {"UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", TARGET_COLUMN}
    assert set(FEATURE_COLUMNS).isdisjoint(leakage_columns)
    assert len(FEATURE_COLUMNS) == 6


def test_load_dataset_validates_and_rejects_bad_inputs(tmp_path):
    frame = load_dataset(ROOT / "ai4i2020.csv")
    assert len(frame) == 10000
    assert list(frame.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("Type,Air temperature [K]\nM,298.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(bad_csv)

    not_csv = tmp_path / "data.txt"
    not_csv.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a CSV file"):
        load_dataset(not_csv)


def test_html_links_scripts_and_dom_ids_are_connected():
    expected_nav_targets = {
        "/live.html",
        "/benchmarks.html",
        "/Batch.html",
        "/dataset.html",
        "/architecture.html",
        "/about.html",
    }
    page_scripts = {
        "live.html": "live.js",
        "benchmarks.html": "benchmarks.js",
        "Batch.html": "batch.js",
        "dataset.html": "dataset.js",
        "architecture.html": None,
        "about.html": None,
    }

    for page_name, js_name in page_scripts.items():
        html_path = ROOT / page_name
        assert html_path.is_file()
        html_text = html_path.read_text(encoding="utf-8")
        assert "PING_CONTENT_PUSH_NOTIFICATION" not in html_text
        assert "fdprocessedid" not in html_text
        assert "<select" not in html_text, f"{page_name} should not expose individual model selectors"

        inspector = _DomInspector()
        inspector.feed(html_text)
        assert inspector.plain_scripts == 0, f"{page_name} still has leftover text/plain script"
        assert expected_nav_targets.issubset(set(inspector.links)), f"{page_name} missing nav links"
        for link in inspector.links:
            assert "../" not in link, f"{page_name} contains broken relative link {link}"

        if js_name:
            assert js_name in inspector.scripts
            js_text = (ROOT / js_name).read_text(encoding="utf-8")
            referenced_ids = set(re.findall(r"getElementById\(['\"]([^'\"]+)['\"]\)", js_text))
            missing = referenced_ids - inspector.ids
            assert not missing, f"{page_name} missing DOM IDs required by {js_name}: {missing}"


def test_flask_pages_and_api_end_to_end():
    client = flask_app.app.test_client()

    root_resp = client.get("/")
    assert root_resp.status_code == 302
    assert root_resp.headers["Location"].endswith("/benchmarks.html")

    for page in ["live.html", "benchmarks.html", "Batch.html", "dataset.html", "architecture.html", "about.html"]:
        resp = client.get(f"/{page}")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"

    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers.get("Content-Type", "")

    for alias in [
        "/live-machine-diagnostics/LiveMachineDiagnostics.html",
        "/model-benchmarks-reports/ModelBenchmarksReports.html",
        "/batch-fleet-prediction/BatchFleetPrediction.html",
        "/dataset-leakage-analysis/DatasetLeakageAnalysis.html",
        "/architecture-guidance/ArchitectureGuidance.html",
        "/about-dataset/AboutDataset.html",
    ]:
        assert client.get(alias).status_code == 200

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.get_json()
    assert health_data == {"status": "ok", "dataset_configured": True, "trained": True}

    ds_resp = client.get("/api/dataset")
    assert ds_resp.status_code == 200
    ds_data = ds_resp.get_json()
    assert ds_data["rows"] == 10000
    assert ds_data["failures"] == 339
    assert ds_data["trained"] is True

    bm_resp = client.get("/api/benchmarks")
    assert bm_resp.status_code == 200
    bm_data = bm_resp.get_json()
    assert bm_data["trained"] is True
    assert bm_data["architecture"]["type"] == "two_layer_stack"
    assert bm_data["architecture"]["decisionLayer"] == ["Decision Tree", "Random Forest", "Extra Trees"]
    assert [m["id"] for m in bm_data["models"]] == ["stack_ensemble"]

    charts_resp = client.get("/api/charts")
    assert charts_resp.status_code == 200
    charts_data = charts_resp.get_json()
    assert charts_data["ready"] is True
    for chart_url in charts_data["charts"].values():
        img_resp = client.get(chart_url)
        assert img_resp.status_code == 200
        assert img_resp.data[:8] == b"\x89PNG\r\n\x1a\n"

    # Live prediction using the unified stacked ensemble (explicit or default)
    sample_record = {
        "Type": "M",
        "Air temperature [K]": 298.9,
        "Process temperature [K]": 309.4,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 98,
    }
    for payload in [{"model": "stack_ensemble", "records": [sample_record]}, {"records": [sample_record]}]:
        pred_resp = client.post("/api/predict", json=payload)
        assert pred_resp.status_code == 200
        pred_item = pred_resp.get_json()["predictions"][0]
        assert pred_item["prediction"] in (0, 1)
        assert pred_item["scoreType"] == "failure_probability"

    # Batch CSV upload including empty optional UDI/Product ID cells (NaN sanitization)
    csv_payload = (
        "UDI,Product ID,Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min]\n"
        ",,M,298.9,309.4,1551,42.8,98\n"
        "2,L47181,L,299.4,309.8,1295,68.4,214\n"
    )
    csv_resp = client.post(
        "/api/predict-csv",
        data={"model": "stack_ensemble", "file": (io.BytesIO(csv_payload.encode("utf-8")), "batch.csv")},
        content_type="multipart/form-data",
    )
    assert csv_resp.status_code == 200
    csv_json = csv_resp.get_json()
    assert csv_json["count"] == 2
    assert csv_json["predictions"][0]["udi"] == 1
    assert csv_json["predictions"][0]["productId"] == ""

    # Error handling returns JSON, not HTML
    assert client.get("/nonexistent-page.html").status_code == 404
    assert client.get("/nonexistent-page.html").is_json
    assert client.post("/api/predict", json={"model": "invalid", "records": [sample_record]}).status_code == 400
    assert client.post("/api/predict", json={"model": "stack_ensemble", "records": ["bad"]}).status_code == 400


def test_training_pipeline_on_isolated_artifacts(tmp_path):
    # Train on a small balanced subset in tmp_path to verify artifact creation & pruning
    source = pd.read_csv(ROOT / "ai4i2020.csv")
    subset = pd.concat(
        [source[source[TARGET_COLUMN] == 0].head(60), source[source[TARGET_COLUMN] == 1].head(20)],
        ignore_index=True,
    )
    dataset_copy = tmp_path / "subset.csv"
    subset.to_csv(dataset_copy, index=False)
    artifacts_dir = tmp_path / "artifacts"

    res1 = train_models(dataset_copy, artifacts_dir)
    res2 = train_models(dataset_copy, artifacts_dir)
    res3 = train_models(dataset_copy, artifacts_dir)

    assert len(res3["models"]) == 1
    assert res3["models"][0]["id"] == "stack_ensemble"
    saved_results = json.loads((artifacts_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    assert saved_results["artifactVersion"] == res3["artifactVersion"]
    assert saved_results["architecture"]["type"] == "two_layer_stack"
    version_dirs = [p.name for p in artifacts_dir.iterdir() if p.is_dir() and p.name != "charts"]
    # Active version + keep_previous=1 => at most 2 directories retained, and charts/ is preserved
    assert len(version_dirs) <= 2
    assert res3["artifactVersion"] in version_dirs
    assert res1["artifactVersion"] not in version_dirs
    assert (artifacts_dir / res2["artifactVersion"]).exists() or len(version_dirs) == 2
    assert (artifacts_dir / "charts" / "model_comparison.png").is_file()
    assert (artifacts_dir / "charts" / "roc_pr_curves.png").is_file()
    assert (artifacts_dir / "charts" / "confusion_matrices.png").is_file()
    assert (artifacts_dir / "charts" / "dataset_distributions.png").is_file()
