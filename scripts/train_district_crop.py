"""Train a district-held-out model of historically dominant Indian crops."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.crop.model import MLPClassifier
from ml.eval.metrics import classification_metrics

SOURCE_COMMIT = "50bcbc77cf0f0a47ab7c71d4398d33527c8d3fc6"
SOIL_FEATURES = [
    "soil_total_n_g_kg_0_30cm",
    "soil_ph_h2o_0_30cm",
    "soil_soc_g_kg_0_30cm",
    "soil_cec_cmol_kg_0_30cm",
    "soil_clay_pct_0_30cm",
    "soil_sand_pct_0_30cm",
]
CLIMATE_FEATURES = ["temp_mean_c", "humidity_pct", "rainfall_mm"]
SEASONS = ["Autumn", "Kharif", "Rabi", "Summer", "Whole Year", "Winter"]
FEATURES = SOIL_FEATURES + CLIMATE_FEATURES + [f"season_{season}" for season in SEASONS]


def grouped_split(labels: np.ndarray, groups: np.ndarray, seed: int, trials: int = 512):
    """Choose a seeded 70/15/15 district split by size and label balance only."""
    classes = np.unique(labels)
    districts = np.unique(groups)
    class_index = {label: i for i, label in enumerate(classes)}
    district_index = {district: i for i, district in enumerate(districts)}
    group_counts = np.zeros((len(districts), len(classes)), dtype=np.int32)
    np.add.at(
        group_counts,
        (np.fromiter((district_index[g] for g in groups), dtype=np.int32),
         np.fromiter((class_index[y] for y in labels), dtype=np.int32)),
        1,
    )
    overall = group_counts.sum(axis=0)
    overall_share = overall / overall.sum()
    rng = np.random.default_rng(seed)
    best = None
    best_score = float("inf")

    for trial in range(trials):
        order = rng.permutation(len(districts))
        a, b = int(.70 * len(order)), int(.85 * len(order))
        group_ids = (order[:a], order[a:b], order[b:])
        counts = [group_counts[ids].sum(axis=0) for ids in group_ids]
        sizes = np.asarray([row.sum() for row in counts], dtype=float)
        shares = np.asarray([row / max(1.0, size) for row, size in zip(counts, sizes)])
        fractions = sizes / sizes.sum()
        size_error = np.sum(((fractions - np.array([.70, .15, .15])) ** 2) / np.array([.70, .15, .15]))
        divergence = sum(np.abs(share - overall_share).sum() for share in shares)
        missing_train = np.count_nonzero(counts[0] == 0)
        missing_holdout = np.count_nonzero(counts[1] == 0) + np.count_nonzero(counts[2] == 0)
        score = 2.0 * size_error + divergence + 2.0 * missing_train + .5 * missing_holdout
        if score < best_score:
            best_score = score
            best = (group_ids, counts, trial + 1, float(score))

    assert best is not None
    group_ids, counts, trial, score = best
    split_groups = [set(districts[ids]) for ids in group_ids]
    row_ids = [np.flatnonzero(np.isin(groups, list(district_set))) for district_set in split_groups]
    return row_ids, counts, trial, score


def summarize(y_true, y_pred, classes):
    raw = classification_metrics(y_true, y_pred, len(classes))
    per_class = raw.pop("classes")
    raw["macro_f1"] = float(np.mean([entry["f1"] for entry in per_class]))
    raw["balanced_accuracy"] = float(np.mean([entry["recall"] for entry in per_class]))
    raw["per_class"] = {name: per_class[i] for i, name in enumerate(classes)}
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default="data/raw/india_district_crop_observed/india_district_crop_dataset_compact.csv",
    )
    parser.add_argument("--min-class-count", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="models/district_crop_latest.npz")
    args = parser.parse_args()

    data_path = ROOT / args.csv
    frame = pd.read_csv(data_path)
    source_rows = len(frame)
    required = set(SOIL_FEATURES + CLIMATE_FEATURES + ["dominant_crop", "district_key", "season"])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit("Dataset is missing required columns: " + ", ".join(missing))
    if frame.duplicated(["district_key", "crop_year", "season"]).any():
        raise SystemExit("Duplicate district/year/season rows found; review source data before training.")

    class_counts = frame["dominant_crop"].value_counts()
    selected_classes = sorted(class_counts[class_counts >= args.min_class_count].index.astype(str))
    frame = frame[frame["dominant_crop"].isin(selected_classes)].reset_index(drop=True)
    if len(selected_classes) < 2:
        raise SystemExit("At least two crop classes meet --min-class-count.")

    season_features = pd.DataFrame(
        {f"season_{season}": (frame["season"] == season).astype(float) for season in SEASONS}
    )
    feature_frame = pd.concat([frame[SOIL_FEATURES + CLIMATE_FEATURES].astype(float), season_features], axis=1)
    if feature_frame.isna().any().any() or not np.isfinite(feature_frame.to_numpy()).all():
        raise SystemExit("Non-finite model inputs found; clean the data before training.")

    labels = frame["dominant_crop"].astype(str).to_numpy()
    groups = frame["district_key"].astype(str).to_numpy()
    (train_ids, val_ids, test_ids), group_counts, selected_trial, split_score = grouped_split(
        labels, groups, args.seed
    )
    if set(groups[train_ids]) & set(groups[val_ids]) or set(groups[train_ids]) & set(groups[test_ids]) or set(groups[val_ids]) & set(groups[test_ids]):
        raise RuntimeError("District group overlap detected between partitions.")

    classes = selected_classes
    class_to_id = {name: i for i, name in enumerate(classes)}
    y = np.asarray([class_to_id[value] for value in labels], dtype=np.int64)
    X = feature_frame.to_numpy(dtype=np.float64)
    mean, std = X[train_ids].mean(axis=0), X[train_ids].std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / (std + 1e-8)

    train_counts = np.bincount(y[train_ids], minlength=len(classes))
    class_weights = train_counts.sum() / np.maximum(train_counts, 1)
    model = MLPClassifier(len(FEATURES), 64, classes, seed=args.seed)
    model.fit(
        X[train_ids], y[train_ids], epochs=args.epochs, class_weights=class_weights,
        validation_data=(X[val_ids], y[val_ids]), patience=15,
    )

    val_pred = model.predict_proba(X[val_ids]).argmax(axis=1)
    test_pred = model.predict_proba(X[test_ids]).argmax(axis=1)
    validation_metrics = summarize(y[val_ids], val_pred, classes)
    test_metrics = summarize(y[test_ids], test_pred, classes)
    majority_label = int(np.bincount(y[train_ids]).argmax())
    majority_baseline = summarize(y[test_ids], np.full(len(test_ids), majority_label), classes)

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out, mean, std, FEATURES)
    district_sets = [set(groups[ids]) for ids in (train_ids, val_ids, test_ids)]
    card = {
        "name": "india_district_observed_crop_mlp",
        "task": "historical dominant-crop classification; not agronomic suitability",
        "source": "India District Crop Dataset, compact file",
        "source_url": "https://github.com/priyanshupriyank04/india-district-crop-dataset",
        "source_commit": SOURCE_COMMIT,
        "source_license": "CC BY 4.0 per upstream data card; preserve attribution to Government of India, SoilGrids, and NASA POWER",
        "source_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "source_rows": int(source_rows),
        "rows_used": int(len(frame)),
        "excluded_rare_classes": sorted(set(class_counts.index.astype(str)) - set(classes)),
        "minimum_class_count": args.min_class_count,
        "features": FEATURES,
        "excluded_inputs": ["district_key", "state", "district", "crop_year", "dominant_share", "dominant_yield"],
        "classes": classes,
        "class_balance": {name: int(class_counts[name]) for name in classes},
        "model": "single-hidden-layer NumPy MLP; 64 hidden units; inverse-frequency training weights",
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "epochs_trained": len(model.history),
        "best_validation_epoch": model.best_validation_epoch,
        "split": {
            "method": "district-grouped randomized 70/15/15; no district appears in more than one partition",
            "randomized_allocations_searched_for_size_and_label_balance": 512,
            "selected_allocation": selected_trial,
            "balance_objective": split_score,
            "train_rows": int(len(train_ids)),
            "validation_rows": int(len(val_ids)),
            "test_rows": int(len(test_ids)),
            "train_districts": len(district_sets[0]),
            "validation_districts": len(district_sets[1]),
            "test_districts": len(district_sets[2]),
            "temporal_note": "Years overlap across district partitions; this evaluates unseen districts, not future-year performance.",
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "majority_class_test_baseline": {"class": classes[majority_label], **majority_baseline},
        "training_loss": model.history,
        "validation_loss": model.validation_history,
        "limitations": [
            "The target is the crop with the largest observed sown area, not the best agronomic choice.",
            "Labels reflect irrigation, markets, policy, and farmer decisions in addition to soil and climate.",
            "Soil and climate measurements are district-level aggregates; they do not describe an individual farm.",
            "The source has no phosphorus or potassium, and SoilGrids total nitrogen is not available nitrogen.",
            "The district split avoids repeated-district leakage, but the years overlap between partitions.",
            "This model is an experimental reference and must not replace the current crop-suitability model without an input-compatible live-data pipeline and external evaluation.",
        ],
    }
    card_path = out.with_name(out.stem + "_card.json")
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    runs = out.parent / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    versioned = runs / f"district_crop_{stamp}.npz"
    shutil.copy2(out, versioned)
    shutil.copy2(card_path, versioned.with_name(versioned.stem + "_card.json"))
    print(json.dumps({
        "artifact": str(out),
        "card": str(card_path),
        "districts": card["split"],
        "best_validation_epoch": model.best_validation_epoch,
        "validation": {key: validation_metrics[key] for key in ("accuracy", "macro_f1", "balanced_accuracy")},
        "test": {key: test_metrics[key] for key in ("accuracy", "macro_f1", "balanced_accuracy")},
        "majority_baseline": {key: majority_baseline[key] for key in ("accuracy", "macro_f1", "balanced_accuracy")},
    }, indent=2))


if __name__ == "__main__":
    main()
