from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample


RANDOM_SEED = 42
N_SAMPLES = 8000
FEATURE_COLUMNS = ["co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"]
SHAP_COMPATIBLE_MODELS = {"random_forest_regularized", "extra_trees_regularized"}
AQI_COMPONENT_WEIGHTS = {
    "pm2_5": 1.2,
    "pm10": 1.0,
    "o3": 1.2,
    "no2": 1.0,
    "so2": 0.9,
    "co": 0.8,
}
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "aqi_random_forest_classifier.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.joblib"
BACKGROUND_DATA_PATH = ARTIFACTS_DIR / "shap_background.csv"


def clamp(values: np.ndarray, minimum: float, maximum: float) -> np.ndarray:
    return np.clip(values, minimum, maximum)


def ow_aqi_bucket(value: pd.Series, thresholds: list[float]) -> pd.Series:
    bins = [-np.inf, *thresholds, np.inf]
    labels = [1, 2, 3, 4, 5]
    return pd.cut(value, bins=bins, labels=labels).astype(int)


def derive_openweather_style_aqi(dataset: pd.DataFrame) -> pd.Series:
    pollutant_subindices = pd.DataFrame(
        {
            "pm2_5": ow_aqi_bucket(dataset["pm2_5"], [10, 25, 50, 75]),
            "pm10": ow_aqi_bucket(dataset["pm10"], [20, 50, 100, 200]),
            "o3": ow_aqi_bucket(dataset["o3"], [60, 100, 140, 180]),
            "no2": ow_aqi_bucket(dataset["no2"], [40, 70, 150, 200]),
            "so2": ow_aqi_bucket(dataset["so2"], [20, 80, 250, 350]),
            "co": ow_aqi_bucket(dataset["co"], [4400, 9400, 12400, 15400]),
        }
    )
    weighted_subindices = pollutant_subindices.mul(pd.Series(AQI_COMPONENT_WEIGHTS), axis=1)
    dominant_component = weighted_subindices.max(axis=1)
    mean_component = weighted_subindices.mean(axis=1)
    blended_aqi = dominant_component + 0.2 * mean_component

    # Controlled label noise for more realistic classification boundaries.
    rng = np.random.default_rng(RANDOM_SEED + 101)
    blended_aqi = blended_aqi + rng.normal(0, 0.28, size=len(blended_aqi))
    final_aqi = np.clip(np.rint(blended_aqi), 1, 5).astype(int)

    # Random edge-case labels (small percentage) to avoid deterministic perfection.
    flip_mask = rng.random(len(final_aqi)) < 0.025
    if np.any(flip_mask):
        final_aqi[flip_mask] = rng.choice([1, 2, 3, 4, 5], size=int(flip_mask.sum()))
    return pd.Series(final_aqi, index=dataset.index)


def add_class_anchor_samples(
    dataset: pd.DataFrame, rng: np.random.Generator, per_class: int = 180
) -> pd.DataFrame:
    anchors = {
        1: {"pm2_5": 8, "pm10": 18, "o3": 45, "no2": 20, "so2": 10, "co": 350},
        2: {"pm2_5": 18, "pm10": 35, "o3": 80, "no2": 55, "so2": 45, "co": 3000},
        3: {"pm2_5": 38, "pm10": 75, "o3": 120, "no2": 110, "so2": 140, "co": 10000},
        4: {"pm2_5": 62, "pm10": 150, "o3": 160, "no2": 175, "so2": 300, "co": 13200},
        5: {"pm2_5": 95, "pm10": 230, "o3": 210, "no2": 250, "so2": 420, "co": 17000},
    }
    rows: list[dict[str, float]] = []
    for _, anchor in anchors.items():
        for _ in range(per_class):
            rows.append(
                {
                    "co": float(anchor["co"] + rng.normal(0, 700)),
                    "no": float(np.clip(rng.normal(26, 10), 0.1, 150)),
                    "no2": float(anchor["no2"] + rng.normal(0, 14)),
                    "o3": float(anchor["o3"] + rng.normal(0, 12)),
                    "so2": float(anchor["so2"] + rng.normal(0, 20)),
                    "pm2_5": float(anchor["pm2_5"] + rng.normal(0, 6)),
                    "pm10": float(anchor["pm10"] + rng.normal(0, 15)),
                    "nh3": float(np.clip(rng.normal(20, 8), 0.5, 80)),
                }
            )
    anchor_df = pd.DataFrame(rows)
    for col, low, high in [
        ("co", 120, 18000),
        ("no", 0.1, 150),
        ("no2", 1, 300),
        ("o3", 5, 260),
        ("so2", 1, 500),
        ("pm2_5", 2, 200),
        ("pm10", 5, 260),
        ("nh3", 0.5, 80),
    ]:
        anchor_df[col] = anchor_df[col].clip(low, high)
    augmented = pd.concat([dataset, anchor_df], ignore_index=True)
    return augmented


def build_synthetic_dataset(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    seasons = rng.choice(
        ["winter", "summer", "monsoon", "post_monsoon"],
        size=n_samples,
        p=[0.24, 0.28, 0.26, 0.22],
    )
    traffic_index = rng.uniform(0.15, 1.0, n_samples)
    industrial_index = rng.uniform(0.1, 1.0, n_samples)
    dust_index = rng.uniform(0.05, 1.0, n_samples)
    wind_speed = clamp(rng.normal(3.0, 1.6, n_samples), 0.1, 10.0)
    humidity = clamp(rng.normal(58, 18, n_samples), 15, 98)
    temperature = clamp(rng.normal(26, 9, n_samples), 4, 46)

    winter_mask = seasons == "winter"
    summer_mask = seasons == "summer"
    monsoon_mask = seasons == "monsoon"
    post_monsoon_mask = seasons == "post_monsoon"

    temperature += winter_mask * rng.normal(-8, 2, n_samples)
    temperature += summer_mask * rng.normal(7, 2, n_samples)
    temperature += monsoon_mask * rng.normal(-1.5, 1.5, n_samples)
    humidity += monsoon_mask * rng.normal(24, 5, n_samples)
    humidity += summer_mask * rng.normal(-10, 4, n_samples)
    humidity += winter_mask * rng.normal(4, 2, n_samples)

    stagnation = clamp((5.5 - wind_speed) / 5.5, 0, 1.3)
    combustion_index = 0.55 * traffic_index + 0.45 * industrial_index

    pm2_5 = (
        7
        + 48 * stagnation
        + 18 * traffic_index
        + 16 * industrial_index
        + 25 * winter_mask
        + 11 * post_monsoon_mask
        + 0.10 * humidity
        + rng.normal(0, 7, n_samples)
    )
    pm10 = (
        14
        + 0.95 * pm2_5
        + 38 * dust_index
        + 11 * summer_mask
        + 14 * stagnation
        + rng.normal(0, 12, n_samples)
    )
    no = (
        2
        + 28 * traffic_index
        + 7 * stagnation
        + 3 * winter_mask
        + rng.normal(0, 3.5, n_samples)
    )
    no2 = (
        5
        + 26 * traffic_index
        + 14 * industrial_index
        + 12 * stagnation
        + 4 * winter_mask
        + rng.normal(0, 5, n_samples)
    )
    so2 = (
        2
        + 11 * industrial_index
        + 3 * stagnation
        + 2 * winter_mask
        + rng.normal(0, 2, n_samples)
    )
    nh3 = (
        1.5
        + 6 * humidity / 100
        + 3.2 * temperature / 35
        + 1.8 * monsoon_mask
        + rng.normal(0, 1.5, n_samples)
    )
    co = (
        180
        + 460 * combustion_index
        + 220 * stagnation
        + 100 * winter_mask
        + rng.normal(0, 70, n_samples)
    )
    o3 = (
        18
        + 1.9 * temperature
        + 34 * summer_mask
        + 14 * (1 - humidity / 100)
        - 0.20 * no
        + rng.normal(0, 12, n_samples)
    )

    dataset = pd.DataFrame(
        {
            "temperature": clamp(temperature, 4, 46),
            "humidity": clamp(humidity, 15, 99),
            "wind_speed": clamp(wind_speed, 0.1, 10),
            "co": clamp(co, 120, 18000),
            "no": clamp(no, 0.1, 150),
            "no2": clamp(no2, 1, 300),
            "o3": clamp(o3, 5, 260),
            "so2": clamp(so2, 1, 500),
            "pm2_5": clamp(pm2_5, 2, 200),
            "pm10": clamp(pm10, 5, 260),
            "nh3": clamp(nh3, 0.5, 80),
        }
    )

    # Controlled feature noise to mimic measurement variability in sensors.
    dataset["pm2_5"] = dataset["pm2_5"] + rng.normal(0, 5, size=len(dataset))
    dataset["pm10"] = dataset["pm10"] + rng.normal(0, 8, size=len(dataset))
    dataset["o3"] = dataset["o3"] + rng.normal(0, 6, size=len(dataset))
    dataset["no2"] = dataset["no2"] + rng.normal(0, 4, size=len(dataset))

    # Re-clip after noise so values stay in physical ranges.
    dataset["pm2_5"] = dataset["pm2_5"].clip(2, 200)
    dataset["pm10"] = dataset["pm10"].clip(5, 260)
    dataset["o3"] = dataset["o3"].clip(5, 260)
    dataset["no2"] = dataset["no2"].clip(1, 300)

    dataset = add_class_anchor_samples(dataset, rng=rng, per_class=180)
    dataset["aqi_index"] = derive_openweather_style_aqi(dataset)
    return dataset


def balance_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    class_counts = dataset["aqi_index"].value_counts()
    target_count = int(class_counts.max())
    balanced_frames: list[pd.DataFrame] = []

    for class_label in sorted(class_counts.index):
        class_frame = dataset[dataset["aqi_index"] == class_label]
        if len(class_frame) < target_count:
            class_frame = resample(
                class_frame,
                replace=True,
                n_samples=target_count,
                random_state=RANDOM_SEED,
            )
        balanced_frames.append(class_frame)

    balanced_dataset = pd.concat(balanced_frames, ignore_index=True)
    balanced_dataset = balanced_dataset.sample(
        frac=1.0, random_state=RANDOM_SEED
    ).reset_index(drop=True)
    return balanced_dataset


def build_candidate_models() -> dict[str, object]:
    return {
        "random_forest_regularized": RandomForestClassifier(
            n_estimators=450,
            max_depth=8,
            min_samples_split=12,
            min_samples_leaf=10,
            random_state=RANDOM_SEED,
            n_jobs=1,
            class_weight="balanced",
        ),
        "extra_trees_regularized": ExtraTreesClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=4,
            random_state=RANDOM_SEED,
            n_jobs=1,
            class_weight="balanced",
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_SEED,
        ),
    }


def evaluate_model(
    model: object,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[object, dict]:
    model.fit(x_train, y_train)
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    train_acc = float(accuracy_score(y_train, train_pred))
    test_acc = float(accuracy_score(y_test, test_pred))
    train_macro_f1 = float(f1_score(y_train, train_pred, average="macro"))
    test_macro_f1 = float(f1_score(y_test, test_pred, average="macro"))
    overfit_gap = train_macro_f1 - test_macro_f1
    selection_score = test_macro_f1 - max(overfit_gap, 0) * 0.30

    metrics = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_macro_f1": train_macro_f1,
        "test_macro_f1": test_macro_f1,
        "overfit_gap_macro_f1": float(overfit_gap),
        "selection_score": float(selection_score),
    }
    return model, metrics


def train_model(dataset: pd.DataFrame) -> tuple[object, dict]:
    x = dataset[FEATURE_COLUMNS]
    y = dataset["aqi_index"]

    class_counts = y.value_counts()
    can_stratify = bool((class_counts >= 2).all())
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y if can_stratify else None,
    )

    candidates = build_candidate_models()
    candidate_results: dict[str, dict] = {}
    best_model_name = ""
    best_model = None
    best_score = -np.inf
    best_shap_model_name = ""
    best_shap_model = None
    best_shap_score = -np.inf

    for model_name, model in candidates.items():
        trained_model, model_metrics = evaluate_model(model, x_train, y_train, x_test, y_test)
        candidate_results[model_name] = model_metrics
        if model_metrics["selection_score"] > best_score:
            best_score = model_metrics["selection_score"]
            best_model_name = model_name
            best_model = trained_model
        if (
            model_name in SHAP_COMPATIBLE_MODELS
            and model_metrics["selection_score"] > best_shap_score
        ):
            best_shap_score = model_metrics["selection_score"]
            best_shap_model_name = model_name
            best_shap_model = trained_model

    if best_model is None:
        raise RuntimeError("No model candidate was trained successfully.")
    if best_shap_model is None:
        raise RuntimeError("No SHAP-compatible model candidate was trained successfully.")

    predictions = best_shap_model.predict(x_test)
    label_match_pct = float((predictions == y_test).mean() * 100.0)
    if hasattr(best_shap_model, "feature_importances_"):
        raw_importances = pd.Series(
            np.asarray(best_shap_model.feature_importances_, dtype=float),
            index=FEATURE_COLUMNS,
        )
        feature_importance_distribution = (
            raw_importances / max(raw_importances.sum(), 1e-12)
        ).to_dict()
    else:
        feature_importance_distribution = {feature: 0.0 for feature in FEATURE_COLUMNS}

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "label_match_pct": label_match_pct,
        "feature_columns": FEATURE_COLUMNS,
        "classes": best_shap_model.classes_.tolist(),
        "model_name": best_shap_model_name,
        "best_overall_model_name": best_model_name,
        "candidate_results": candidate_results,
        "train_size": len(x_train),
        "test_size": len(x_test),
        "uses_scaling": False,
        "feature_min": x_train.min().to_dict(),
        "feature_max": x_train.max().to_dict(),
        "feature_importance_distribution": feature_importance_distribution,
        "classification_report": classification_report(y_test, predictions, zero_division=0),
    }
    return best_shap_model, metrics


def save_artifacts(
    model: object, metrics: dict, dataset: pd.DataFrame
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(metrics, METADATA_PATH)

    background_frame = dataset[FEATURE_COLUMNS].sample(
        n=min(300, len(dataset)), random_state=RANDOM_SEED
    )
    background_frame.to_csv(BACKGROUND_DATA_PATH, index=False)


def main() -> None:
    dataset = build_synthetic_dataset()
    dataset = balance_dataset(dataset)
    print("Balanced dataset distribution:")
    print(dataset["aqi_index"].value_counts().sort_index())
    model, metrics = train_model(dataset)
    save_artifacts(model, metrics, dataset)

    print("OpenWeather-style synthetic dataset generated and classifier artifacts saved.")
    print(f"Model path: {MODEL_PATH.resolve()}")
    print(f"Metadata path: {METADATA_PATH.resolve()}")
    print(f"SHAP background data path: {BACKGROUND_DATA_PATH.resolve()}")
    print(
        "Validation metrics -> "
        f"Accuracy: {metrics['accuracy']:.3%}, "
        f"Macro F1: {metrics['macro_f1']:.3f}"
    )
    print("Class labels:", metrics["classes"])
    print("Selected SHAP-compatible model:", metrics["model_name"])
    print("Best overall model (may be non-SHAP-compatible):", metrics["best_overall_model_name"])
    print("Candidate benchmark:")
    for model_name, model_metrics in metrics["candidate_results"].items():
        print(
            f"  - {model_name}: "
            f"test_macro_f1={model_metrics['test_macro_f1']:.3f}, "
            f"overfit_gap={model_metrics['overfit_gap_macro_f1']:.3f}, "
            f"selection_score={model_metrics['selection_score']:.3f}"
        )
    print("Classification report:")
    print(metrics["classification_report"])
    print(f"Label match (%): {metrics['label_match_pct']:.2f}%")
    print("Feature importance distribution:")
    for feature, importance in sorted(
        metrics["feature_importance_distribution"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"  - {feature}: {importance:.4f}")


if __name__ == "__main__":
    main()
