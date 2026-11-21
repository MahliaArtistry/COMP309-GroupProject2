"""Independently check this extracted contribution without training models.

Run: python verify_package.py
All inputs are relative to this file. The only output is package_validation.json.
Browser rendering is separate from these data, metric, image and link checks.
"""

import hashlib
import json
import platform
import re
from collections import Counter
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "Bicycle_Thefts_Open_Data.csv"
DATA_SHA256 = "0f3f225bf9407b23063bf4e59a11389e82b3809c3626f999f16a3fe623e7f988"
MODELS = ["Majority Baseline", "Logistic Regression", "Decision Tree", "Random Forest"]
FIGURES = [
    "class_distribution.png", "missing_values.png",
    "confusion_matrix_majority_baseline.png", "confusion_matrix_logistic_regression.png",
    "confusion_matrix_decision_tree.png", "confusion_matrix_random_forest.png",
    "roc_curves.png", "precision_recall_curves.png", "model_comparison.png",
    "feature_importance_decision_tree.png", "feature_importance_random_forest.png",
]


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_csv(name):
    return pd.read_csv(HERE / name, float_precision="round_trip", low_memory=False)


def read_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def close(actual, expected, label):
    assert np.isclose(actual, expected, rtol=1e-9, atol=1e-12), (
        f"{label}: recomputed {actual!r}, saved {expected!r}"
    )


def safe_json(text):
    # Folium's JavaScript object formatting permits trailing commas.
    return json.loads(re.sub(r",\s*([}\]])", r"\1", text))


class LinkCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        for attribute in ["href", "src"]:
            if attribute in values and values[attribute]:
                self.links.append(values[attribute])


def measured_metrics(y, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, predicted),
        "Precision": precision_score(y, predicted, zero_division=0),
        "Recall": recall_score(y, predicted, zero_division=0),
        "F1": f1_score(y, predicted, zero_division=0),
        "ROC_AUC": roc_auc_score(y, scores),
        "Average_Precision": average_precision_score(y, scores),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def main():
    checks, state = [], {}

    def check(name, function):
        try:
            details = function()
            checks.append({"name": name, "passed": True, "details": details})
            print("PASS:", name)
        except Exception as error:
            message = str(error).replace(str(HERE), "[package]")
            checks.append({"name": name, "passed": False,
                           "error": f"{type(error).__name__}: {message}"})
            print("FAIL:", name, "-", message)

    def dataset_snapshot():
        assert DATA.is_file(), "The included source dataset is missing"
        assert sha256(DATA) == DATA_SHA256, "The source dataset hash differs"
        raw = pd.read_csv(DATA, low_memory=False)
        assert raw.shape == (41411, 35), f"Unexpected dataset shape {raw.shape}"
        assert raw.STATUS.value_counts().to_dict() == {
            "STOLEN": 40350, "UNKNOWN": 654, "RECOVERED": 407,
        }
        state["raw"] = raw
        return {"dataset": "data/Bicycle_Thefts_Open_Data.csv",
                "rows": len(raw), "columns": raw.shape[1], "sha256": DATA_SHA256}

    def required_files():
        required = [
            "README.md", "requirements.txt", "Reinaldo_ML_Analysis.py",
            "Reinaldo_Folium_Maps.py", "Reinaldo_Model_Report.md",
            "Reinaldo_Presentation_Summary.md", "model_comparison.csv",
            "default_threshold_comparison.csv", "selection_frozen.json",
            "split_assignments.csv", "split_summary.csv", "test_predictions.csv",
            "validation_candidates.csv", "maps/index.html",
            "maps/bicycle_theft_heatmap.html", "maps/recovery_status_map.html",
            "maps/Map_Methodology.md",
        ]
        for name in required:
            assert (HERE / name).is_file(), f"Missing required file: {name}"
        assert len(list((HERE / "exploration").glob("*.csv"))) >= 8
        assert len(list((HERE / "classification_reports").glob("*.txt"))) == 4
        assert len(list((HERE / "classification_reports").glob("*.json"))) == 4
        return {"required_files_checked": len(required), "exploration_tables": 8,
                "classification_reports": 4}

    def partitions():
        raw = state["raw"]
        status = raw.STATUS.astype(str).str.strip().str.upper()
        eligible = raw.index[status.isin(["STOLEN", "RECOVERED"])]
        assignments = read_csv("split_assignments.csv")
        rows = assignments.source_row_0_based
        assert rows.is_unique
        assert set(rows) == set(eligible), "Binary source rows lost or duplicated"
        assert len(assignments) == 40757
        assert np.array_equal(assignments.EVENT_UNIQUE_ID.astype(str).values,
                              raw.loc[rows, "EVENT_UNIQUE_ID"].astype(str).values)
        expected_y = (status.loc[rows] == "RECOVERED").astype(int).values
        assert np.array_equal(assignments.target.values, expected_y)
        assert set(assignments.partition) == {"train", "validation", "test"}
        assert assignments.groupby("EVENT_UNIQUE_ID").partition.nunique().max() == 1
        saved = read_csv("split_summary.csv").set_index("partition")
        summaries = {}
        for part, frame in assignments.groupby("partition"):
            assert set(frame.target.unique()) == {0, 1}
            actual = {"rows": len(frame), "events": frame.EVENT_UNIQUE_ID.nunique(),
                      "recovered": int(frame.target.sum()),
                      "not_recovered": int((frame.target == 0).sum()),
                      "prevalence": float(frame.target.mean())}
            for key, value in actual.items():
                close(value, saved.loc[part, key], f"{part}/{key}")
            summaries[part] = actual
        assert summaries["test"]["rows"] == 8123
        assert summaries["test"]["recovered"] == 75
        state["assignments"] = assignments
        return {"binary_rows": len(assignments), "event_overlap": 0,
                "partitions": summaries}

    def model_metrics():
        raw, assignments = state["raw"], state["assignments"]
        predictions = read_csv("test_predictions.csv")
        comparison = read_csv("model_comparison.csv").set_index("Model")
        defaults = read_csv("default_threshold_comparison.csv").set_index("Model")
        frozen = read_json("selection_frozen.json")
        test = assignments[assignments.partition == "test"].set_index("source_row_0_based")
        rows = predictions.source_row_0_based
        assert rows.is_unique and set(rows) == set(test.index)
        assert np.array_equal(predictions.actual.values, test.loc[rows, "target"].values)
        assert np.array_equal(predictions.EVENT_UNIQUE_ID.astype(str).values,
                              raw.loc[rows, "EVENT_UNIQUE_ID"].astype(str).values)
        y = predictions.actual.values
        details = {}
        assert set(comparison.index) == set(defaults.index) == set(MODELS)
        for name in MODELS:
            slug = name.lower().replace(" ", "_")
            scores = predictions[slug + "_score"].values
            assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
            threshold = frozen["models"][name]["threshold"]
            close(comparison.loc[name, "Threshold"], threshold, name + "/threshold")
            assert np.array_equal(predictions[slug + "_prediction"].values,
                                  (scores >= threshold).astype(int))
            tuned, fixed = measured_metrics(y, scores, threshold), measured_metrics(y, scores, .5)
            for key in tuned:
                close(tuned[key], comparison.loc[name, key], name + "/" + key)
                close(fixed[key], defaults.loc[name, key], name + "/default/" + key)
            details[name] = tuned
        assert frozen["recommended"] == "Random Forest"
        return {"test_rows": len(predictions), "metrics": details,
                "recommended_on_validation": frozen["recommended"]}

    def geographic_counts():
        raw = state["raw"]
        lat = pd.to_numeric(raw.LAT_WGS84, errors="coerce")
        lon = pd.to_numeric(raw.LONG_WGS84, errors="coerce")
        keep = np.isfinite(lat) & np.isfinite(lon)
        keep &= lat.between(43.55, 43.90) & lon.between(-79.65, -79.10)
        valid = raw.loc[keep].copy()
        assert len(valid) == 41042 and (~keep).sum() == 369
        assert valid.STATUS.value_counts().to_dict() == {
            "STOLEN": 40002, "UNKNOWN": 638, "RECOVERED": 402,
        }
        expected_locations = valid.groupby(["LAT_WGS84", "LONG_WGS84"]).size().rename("records").reset_index()
        locations = read_csv("maps/heatmap_locations.csv")
        pd.testing.assert_frame_equal(expected_locations, locations,
                                      check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-10)
        assert len(locations) == 7489 and locations.records.sum() == 41042
        valid["lat_cell"] = np.floor((valid.LAT_WGS84 - 43.55) / .005).astype(int).clip(0, 69)
        valid["lon_cell"] = np.floor((valid.LONG_WGS84 + 79.65) / .005).astype(int).clip(0, 109)
        expected_all = valid.groupby(["lat_cell", "lon_cell"]).size().rename("records").reset_index()
        all_grid = read_csv("maps/all_status_grid_counts.csv")
        pd.testing.assert_frame_equal(expected_all, all_grid[expected_all.columns], check_dtype=False)
        known = valid[valid.STATUS.isin(["STOLEN", "RECOVERED"])]
        expected_status = known.groupby(["STATUS", "lat_cell", "lon_cell"]).size().rename("records").reset_index()
        grid = read_csv("maps/status_grid_counts.csv")
        pd.testing.assert_frame_equal(expected_status, grid[expected_status.columns], check_dtype=False)
        assert len(grid) == 2124 and grid.records.sum() == 40404
        assert len(all_grid) == 1927 and all_grid.records.sum() == 41042
        state["locations"], state["status_grid"] = locations, grid
        return {"valid_records": len(valid), "excluded_coordinates": 369,
                "weighted_heat_locations": len(locations),
                "status_markers": len(grid), "status_records": int(grid.records.sum())}

    def html_maps_and_links():
        heat = (HERE / "maps/bicycle_theft_heatmap.html").read_text(encoding="utf-8")
        status = (HERE / "maps/recovery_status_map.html").read_text(encoding="utf-8")
        for html in [heat, status]:
            assert "https://tiles.openfreemap.org/styles/positron" in html
            assert "L.maplibreGL(" in html and "OpenMapTiles" in html
            assert not re.search(r"https?://(?:[abc]\.)?tile\.openstreetmap\.org/", html)
            assert re.search(r'"maxZoom"\s*:\s*16', html)
            assert re.search(r'"minZoom"\s*:\s*9', html)
            assert "privacy-protected" in html and "recovery probability" in html
            meta = re.search(r'<script[^>]*id="map-data-summary"[^>]*>(.*?)</script>', html, re.S)
            assert meta and json.loads(meta.group(1))["valid_rows"] == 41042
        match = re.search(r"L\.heatLayer\(\s*(\[\[.*?\]\])\s*,", heat, re.S)
        assert match, "Heat layer data missing"
        points = np.asarray(json.loads(match.group(1)))
        expected = state["locations"][["LAT_WGS84", "LONG_WGS84", "records"]].to_numpy()
        assert np.allclose(points, expected, rtol=1e-10, atol=1e-10)
        assert points[:, 2].sum() == 41042
        markers = re.findall(r"L\.marker\(\s*(\[[^\]]+\])\s*,\s*(\{.*?\})\s*\)", status, re.S)
        actual_markers = []
        for position, options in markers:
            lat, lon = json.loads(position)
            count = safe_json(options)["recordCount"]
            actual_markers.append((round(lat, 10), round(lon, 10), int(count)))
        grid = state["status_grid"]
        expected_markers = [(round(r.latitude, 10), round(r.longitude, 10), int(r.records))
                            for r in grid.itertuples(index=False)]
        assert Counter(actual_markers) == Counter(expected_markers)
        assert status.count("L.markerClusterGroup(") == 2
        assert "getAllChildMarkers" in status and "marker.options.recordCount" in status
        assert "#b34434" in status and "#007c91" in status
        links_checked = 0
        for path in sorted(HERE.rglob("*.html")):
            parser = LinkCollector()
            parser.feed(path.read_text(encoding="utf-8"))
            for link in parser.links:
                parts = urlsplit(link)
                if parts.scheme or parts.netloc or not parts.path:
                    continue
                assert not parts.path.startswith("/"), f"Absolute local link: {link}"
                target = (path.parent / unquote(parts.path)).resolve()
                assert target.is_relative_to(HERE), f"Link escapes package: {link}"
                assert target.is_file(), f"Broken relative link: {path.relative_to(HERE)} -> {link}"
                links_checked += 1
        return {"html_files": len(list(HERE.rglob("*.html"))),
                "relative_links_checked": links_checked,
                "heat_weight_sum": 41042, "status_marker_weight_sum": 40404,
                "provider": "OpenFreeMap Positron",
                "scope": "Data and link checks; does not claim a new browser-rendering test."}

    def image_files():
        required = ["figures/" + name for name in FIGURES]
        required += ["maps/bicycle_theft_heatmap_presentation.png", "maps/recovery_status_presentation.png"]
        for name in required:
            pixels = mpimg.imread(HERE / name)
            assert pixels.shape[1] >= 1000 and pixels.shape[0] >= 800, f"Small chart: {name}"
            assert float(pixels[..., :3].std()) > .01, f"Blank chart: {name}"
        screenshots = []
        for path in (HERE / "maps").glob("edge_*.png"):
            pixels = mpimg.imread(path)
            assert pixels.shape[0] > 100 and pixels.shape[1] > 100
            screenshots.append(path.relative_to(HERE).as_posix())
        return {"ml_charts_checked": 11, "map_presentation_pngs_checked": 2,
                "optional_existing_screenshots": screenshots}

    def portable_text():
        extensions = {".py", ".md", ".txt", ".json", ".csv", ".html", ".css", ".js", ".yaml", ".yml", ".toml"}
        # A catalogue route after a website host is not a local filesystem path.
        pattern = re.compile(r"(?i)(?:\b[A-Z]:[\\/]|(?<![A-Za-z0-9])/(?:Users|home)/[A-Za-z0-9_.-]+)")
        file_prefix = "file:" + "/" * 3
        checked = 0
        for path in HERE.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            if path.name == "package_validation.json":
                continue  # This check's previous run is replaced at completion.
            text = path.read_text(encoding="utf-8-sig")
            assert not pattern.search(text), f"Machine-specific absolute path in {path.relative_to(HERE)}"
            assert file_prefix not in text, f"Local file URL in {path.relative_to(HERE)}"
            checked += 1
        assert not any(HERE.rglob("__pycache__")), "Cache directories should not be packaged"
        assert not any(HERE.rglob("*.pyc")), "Compiled caches should not be packaged"
        return {"text_files_scanned": checked, "machine_specific_paths_found": 0}

    def optional_manifest():
        manifest = HERE / "package_manifest.json"
        if manifest.is_file():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            files = data.get("files", data)
            checked = 0
            for name, value in files.items():
                if name == "package_validation.json":
                    continue
                expected = value.get("sha256") if isinstance(value, dict) else value
                assert sha256(HERE / name) == expected, f"Manifest hash differs: {name}"
                checked += 1
            return {"manifest": manifest.name, "files_checked": checked}
        for filename in ["SHA256SUMS.txt", "SHA256SUMS", "MANIFEST.sha256"]:
            manifest = HERE / filename
            if manifest.is_file():
                checked = 0
                for line in manifest.read_text(encoding="utf-8").splitlines():
                    if not line.strip() or line.startswith("#"):
                        continue
                    expected, name = line.split(maxsplit=1)
                    name = name.lstrip(" *")
                    if name == "package_validation.json":
                        continue
                    assert sha256(HERE / name) == expected, f"Manifest hash differs: {name}"
                    checked += 1
                return {"manifest": filename, "files_checked": checked}
        return {"manifest": None, "note": "Optional checksum manifest was not provided."}

    check("included dataset snapshot", dataset_snapshot)
    check("necessary source code, reports and results", required_files)
    check("binary row coverage and event-separated partitions", partitions)
    check("independent tuned and default-threshold model metrics", model_metrics)
    check("independent geographic counts and aggregation", geographic_counts)
    check("fixed map data, zoom limits and relative links", html_maps_and_links)
    check("eleven model charts and two presentation map PNGs", image_files)
    check("portable text and absence of caches", portable_text)
    check("optional package checksum manifest", optional_manifest)

    result = {"passed": all(check["passed"] for check in checks), "check_count": len(checks),
              "completed_at": datetime.now().astimezone().isoformat(),
              "python_version": platform.python_version(), "models_refitted": False,
              "existing_results_modified": False, "checks": checks}
    (HERE / "package_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
