"""Compare crop-pattern models with district and future-year holdouts."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.crop.model import MLPClassifier
from ml.eval.metrics import classification_metrics

SOURCE_COMMIT = "50bcbc77cf0f0a47ab7c71d4398d33527c8d3fc6"
SOIL_FEATURES = [
    "soil_total_n_g_kg_0_30cm", "soil_ph_h2o_0_30cm", "soil_soc_g_kg_0_30cm",
    "soil_cec_cmol_kg_0_30cm", "soil_clay_pct_0_30cm", "soil_sand_pct_0_30cm",
]
CLIMATE_FEATURES = ["temp_mean_c", "humidity_pct", "rainfall_mm"]
SEASONS = ["Autumn", "Kharif", "Rabi", "Summer", "Whole Year", "Winter"]
FEATURES = SOIL_FEATURES + CLIMATE_FEATURES + [f"season_{season}" for season in SEASONS]


def summarize(y_true, y_pred, classes):
    raw = classification_metrics(y_true, y_pred, len(classes))
    per_class = raw.pop("classes")
    raw.pop("confusion_matrix", None)
    raw["macro_f1"] = float(np.mean([entry["f1"] for entry in per_class]))
    raw["balanced_accuracy"] = float(np.mean([entry["recall"] for entry in per_class]))
    raw["per_class"] = {name: per_class[i] for i, name in enumerate(classes)}
    return raw


def grouped_split(groups: np.ndarray, seed: int):
    """Assign districts once by seeded shuffle; labels do not influence the test partition."""
    districts = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(districts))
    a, b = int(.70 * len(order)), int(.85 * len(order))
    return [np.flatnonzero(np.isin(groups, districts[p])) for p in (order[:a], order[a:b], order[b:])]


def estimator_specs(seed, epochs):
    return {
        "mlp_64": ("mlp", {"hidden_units": 64, "epochs": epochs}),
        "random_forest_300": ("random_forest", {"n_estimators": 300, "min_samples_leaf": 1, "max_depth": None}),
        "random_forest_leaf3": ("random_forest", {"n_estimators": 300, "min_samples_leaf": 3, "max_depth": None}),
        "random_forest_compact": ("random_forest", {"n_estimators": 300, "min_samples_leaf": 5, "max_depth": 20}),
        "random_forest_compact_150": ("random_forest", {"n_estimators": 150, "min_samples_leaf": 5, "max_depth": 20}),
        "random_forest_compact_100": ("random_forest", {"n_estimators": 100, "min_samples_leaf": 5, "max_depth": 20}),
        "random_forest_small": ("random_forest", {"n_estimators": 300, "min_samples_leaf": 8, "max_depth": 16}),
        "extra_trees_compact": ("extra_trees", {"n_estimators": 300, "min_samples_leaf": 5, "max_depth": 20}),
    }


def fit_model(name, kind, params, x_train, y_train, x_val, y_val, classes, seed, epochs):
    weights = np.bincount(y_train, minlength=len(classes))
    sample_weight = len(y_train) / np.maximum(weights[y_train], 1)
    if kind == "mlp":
        model = MLPClassifier(x_train.shape[1], params["hidden_units"], classes, seed=seed)
        class_weights = len(y_train) / np.maximum(weights, 1)
        model.fit(x_train, y_train, epochs=epochs, class_weights=class_weights,
                  validation_data=(x_val, y_val), patience=15)
    else:
        cls = RandomForestClassifier if kind == "random_forest" else ExtraTreesClassifier
        model = cls(n_estimators=params["n_estimators"], min_samples_leaf=params["min_samples_leaf"], max_depth=params["max_depth"],
                    max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1,
                    random_state=seed)
        model.fit(x_train, y_train)
    return model


def estimate_model_bytes(model):
    """Approximate uncompressed model size to compare deployment costs on validation candidates."""
    if hasattr(model, "estimators_"):
        trees = np.asarray(model.estimators_, dtype=object).ravel()
        return int(sum(tree.tree_.node_count * 64 for tree in trees))
    return int(sum(parameter.nbytes for layer in model.layers for parameter, _ in layer.parameters()))


def prepare_partition(frame, feature_values, train_ids, val_ids, test_ids, min_count, classes_all):
    train_counts = frame.iloc[train_ids]["dominant_crop"].value_counts()
    classes = sorted(train_counts[train_counts >= min_count].index.astype(str))
    if len(classes) < 2:
        raise ValueError("Fewer than two classes meet the training-only minimum count.")
    class_index = {name: i for i, name in enumerate(classes)}
    ids = [part[frame.iloc[part]["dominant_crop"].isin(classes).to_numpy()] for part in (train_ids, val_ids, test_ids)]
    y_parts = [np.array([class_index[name] for name in frame.iloc[part]["dominant_crop"].astype(str)], dtype=np.int64) for part in ids]
    train, val, test = ids
    mean, std = feature_values[train].mean(0), feature_values[train].std(0)
    std[std == 0] = 1
    x_parts = [(feature_values[part] - mean) / (std + 1e-8) for part in ids]
    ignored_test = int(frame.iloc[test_ids]["dominant_crop"].isin(set(classes_all) - set(classes)).sum())
    return classes, ids, y_parts, x_parts, mean, std, ignored_test


def evaluate_partition(name, frame, feature_values, train_ids, val_ids, test_ids, args, specs):
    classes, ids, ys, xs, mean, std, ignored = prepare_partition(
        frame, feature_values, train_ids, val_ids, test_ids, args.min_class_count,
        sorted(frame["dominant_crop"].astype(str).unique()))
    train, val, test = ids
    fitted, validation, candidates = {}, {}, {}
    for model_name, (kind, params) in specs.items():
        model = fit_model(model_name, kind, params, xs[0], ys[0], xs[1], ys[1], classes, args.seed, args.epochs)
        fitted[model_name] = model
        pred = model.predict_proba(xs[1]).argmax(axis=1)
        validation[model_name] = summarize(ys[1], pred, classes)
        candidates[model_name] = {"kind": kind, "parameters": params}
    best_score = max(value["macro_f1"] for value in validation.values())
    size_estimates = {key: estimate_model_bytes(model) for key, model in fitted.items()}
    within_tolerance = [key for key, value in validation.items() if value["macro_f1"] >= best_score - .01]
    winner = min(within_tolerance, key=lambda key: size_estimates[key])
    test_results = {}
    # Test partitions are opened only after candidate configurations and winner are fixed by validation.
    for model_name, model in fitted.items():
        test_results[model_name] = summarize(ys[2], model.predict_proba(xs[2]).argmax(axis=1), classes)
    majority = int(np.bincount(ys[0]).argmax())
    majority_result = summarize(ys[2], np.full(len(ys[2]), majority), classes)
    return {
        "name": name, "classes": classes, "ids": ids, "ys": ys, "xs": xs, "mean": mean, "std": std,
        "fitted": fitted, "winner": winner,
        "result": {
            "model_candidates": candidates, "validation_metrics": validation,
            "estimated_model_bytes": size_estimates,
            "test_metrics": test_results, "selected_by_validation_macro_f1_and_size_tolerance": winner,
            "best_validation_macro_f1": best_score, "validation_macro_f1_size_tolerance": .01,
            "majority_class_baseline": {"class": classes[majority], **majority_result},
            "train_rows": int(len(train)), "validation_rows": int(len(val)), "test_rows": int(len(test)),
            "train_districts": int(frame.iloc[train]["district_key"].nunique()),
            "validation_districts": int(frame.iloc[val]["district_key"].nunique()),
            "test_districts": int(frame.iloc[test]["district_key"].nunique()),
            "test_labels_omitted_unseen_or_rare_in_training": ignored,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/raw/india_district_crop_observed/india_district_crop_dataset_compact.csv")
    parser.add_argument("--min-class-count", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="models/district_crop_latest.joblib")
    args = parser.parse_args()
    path = ROOT / args.csv
    frame = pd.read_csv(path)
    required = set(SOIL_FEATURES + CLIMATE_FEATURES + ["dominant_crop", "district_key", "season", "crop_year"])
    missing = sorted(required - set(frame.columns))
    if missing: raise SystemExit("Dataset is missing required columns: " + ", ".join(missing))
    if frame.duplicated(["district_key", "crop_year", "season"]).any():
        raise SystemExit("Duplicate district/year/season rows found; inspect source before training.")
    frame = frame.copy().reset_index(drop=True)
    season_features = pd.DataFrame({f"season_{s}": (frame["season"] == s).astype(float) for s in SEASONS})
    feature_values = np.column_stack([frame[SOIL_FEATURES + CLIMATE_FEATURES].astype(float).to_numpy(), season_features.to_numpy()])
    if not np.isfinite(feature_values).all(): raise SystemExit("Non-finite model inputs found.")
    labels = frame["dominant_crop"].astype(str).to_numpy()
    groups = frame["district_key"].astype(str).to_numpy()
    grouped_ids = grouped_split(groups, args.seed)
    grouped = evaluate_partition("district_disjoint", frame, feature_values, *grouped_ids, args, estimator_specs(args.seed, args.epochs))

    # Chronological holdout: no future crop labels are used to select classes, tune models, or fit scalers.
    years = pd.to_numeric(frame["crop_year"], errors="coerce").to_numpy()
    if not np.isfinite(years).all(): raise SystemExit("Invalid crop_year values.")
    train_years = np.flatnonzero(years <= 2011)
    val_years = np.flatnonzero((years >= 2012) & (years <= 2013))
    test_years = np.flatnonzero((years >= 2014) & (years <= 2015))
    if min(len(train_years), len(val_years), len(test_years)) == 0:
        raise SystemExit("Temporal evaluation requires records in training <=2011, validation 2012-13, and test 2014-15.")
    temporal = evaluate_partition("future_year", frame, feature_values, train_years, val_years, test_years, args, estimator_specs(args.seed, args.epochs))

    # The product artifact is selected only with the district validation split.
    selected_name = grouped["winner"]
    selected_kind = grouped["result"]["model_candidates"][selected_name]["kind"]
    grouped_train_val = np.concatenate(grouped["ids"][:2])
    final_mean = feature_values[grouped_train_val].mean(0)
    final_std = feature_values[grouped_train_val].std(0); final_std[final_std == 0] = 1
    x_fit = (feature_values[grouped_train_val] - final_mean) / (final_std + 1e-8)
    class_names = grouped["classes"]
    class_idx = {name: i for i, name in enumerate(class_names)}
    fit_ids = grouped_train_val[frame.iloc[grouped_train_val]["dominant_crop"].isin(class_names).to_numpy()]
    y_fit = np.array([class_idx[name] for name in frame.iloc[fit_ids]["dominant_crop"].astype(str)], dtype=np.int64)
    x_fit = (feature_values[fit_ids] - final_mean) / (final_std + 1e-8)
    kind, params = grouped["result"]["model_candidates"][selected_name]["kind"], grouped["result"]["model_candidates"][selected_name]["parameters"]
    if kind == "mlp":
        selected_candidate = grouped["fitted"][selected_name]
        selected_epochs = selected_candidate.best_validation_epoch or len(selected_candidate.history)
        train_counts = np.bincount(y_fit, minlength=len(class_names))
        selected_model = MLPClassifier(x_fit.shape[1], params["hidden_units"], class_names, seed=args.seed)
        selected_model.fit(x_fit, y_fit, epochs=selected_epochs,
                           class_weights=len(y_fit) / np.maximum(train_counts, 1))
    else:
        selected_model = fit_model(selected_name, kind, params, x_fit, y_fit, x_fit[:1], y_fit[:1], class_names, args.seed, args.epochs)
    artifact = ROOT / args.output
    artifact.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"estimator": selected_model, "kind": kind, "classes": class_names, "features": FEATURES,
              "mean": final_mean, "std": final_std, "sklearn_version": sklearn.__version__}
    joblib.dump(bundle, artifact, compress=3)

    card = {
        "name": "india_district_observed_crop_model_comparison",
        "task": "historical dominant-crop classification; not agronomic suitability",
        "source": "India District Crop Dataset compact file",
        "source_url": "https://github.com/priyanshupriyank04/india-district-crop-dataset",
        "source_commit": SOURCE_COMMIT,
        "source_license": "CC BY 4.0 per upstream data card; preserve attribution to Government of India, SoilGrids, and NASA POWER",
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_rows": int(len(frame)), "training_feature_count": len(FEATURES), "features": FEATURES,
        "district_split_classes": grouped["classes"],
        "district_split_training_class_counts": {
            name: int((frame.iloc[grouped["ids"][0]]["dominant_crop"].astype(str) == name).sum())
            for name in grouped["classes"]
        },
        "excluded_inputs": ["district_key", "state", "district", "crop_year", "dominant_share", "dominant_yield"],
        "minimum_class_count_is_applied_to_training_partitions_only": args.min_class_count,
        "candidate_selection": "Candidates are ranked by validation macro-F1; among candidates within 0.01 of the best, the smallest estimated model is selected. Test sets are evaluated only after candidate specifications are fixed.",
        "selected_deployment_model": selected_name, "selected_model_kind": kind,
        "selected_model_parameters": params,
        "selection_metric": "validation macro-F1; among models within 0.01 of best, select the smallest estimated artifact",
        "selected_model_refit_on": "district-disjoint training plus validation rows; test remains excluded",
        "scikit_learn_version": sklearn.__version__, "seed": args.seed,
        "district_disjoint_split": {**grouped["result"], "method": "single seeded random assignment of district groups to 70/15/15; no label-based balancing or district overlap"},
        "chronological_split": {**temporal["result"], "method": "training <=2011; validation 2012-2013; future test 2014-2015; districts may recur across years", "test_years": [2014, 2015]},
        "data_freshness": "The crop labels currently end in 2015. Newer official crop statistics require an accessible export/API snapshot before they can be incorporated and evaluated.",
        "additional_recent_soil_data_note": "A 2026 Soil Health Card-derived nutrient archive was identified, but no matched crop outcomes are supplied; it was not merged into this label table.",
        "expert_label_status": "No expert-reviewed suitability labels or farm-level outcomes were present in the available sources. This model predicts historical adoption only.",
        "limitations": [
            "The target is the largest observed sown-area crop, not the best agronomic choice.",
            "District aggregates do not describe individual farms; observed planting also reflects irrigation, prices, markets, and policy.",
            "The source lacks available phosphorus/potassium labels and total nitrogen is not available nitrogen.",
            "The chronological holdout tests future years only through 2015, and an MLP/forest score is not a farm validation.",
            "Rare classes below the training-only minimum and classes absent from training are omitted from that split's metrics; counts are reported.",
        ],
    }
    card_path = artifact.with_name("district_crop_latest_card.json")
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    runs = artifact.parent / "runs"; runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    shutil.copy2(artifact, runs / f"district_crop_{stamp}.joblib")
    shutil.copy2(card_path, runs / f"district_crop_{stamp}_card.json")
    print(json.dumps({"artifact": str(artifact), "selected_model": selected_name,
                      "district_validation": {n: {k: grouped["result"]["validation_metrics"][n][k] for k in ("accuracy", "macro_f1", "balanced_accuracy")} for n in grouped["result"]["validation_metrics"]},
                      "district_test": {n: {k: grouped["result"]["test_metrics"][n][k] for k in ("accuracy", "macro_f1", "balanced_accuracy")} for n in grouped["result"]["test_metrics"]},
                      "temporal_validation": {n: {k: temporal["result"]["validation_metrics"][n][k] for k in ("accuracy", "macro_f1", "balanced_accuracy")} for n in temporal["result"]["validation_metrics"]},
                      "temporal_test": {n: {k: temporal["result"]["test_metrics"][n][k] for k in ("accuracy", "macro_f1", "balanced_accuracy")} for n in temporal["result"]["test_metrics"]}}, indent=2))


if __name__ == "__main__":
    main()
