from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import shap
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "aqi_random_forest_classifier.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.joblib"
BACKGROUND_DATA_PATH = ARTIFACTS_DIR / "shap_background.csv"
DEFAULT_CITY = "Delhi"
DEFAULT_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
FEATURE_COLUMNS = ["co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"]


AQI_LABELS = {
    1: "Good",
    2: "Fair",
    3: "Moderate",
    4: "Poor",
    5: "Very Poor",
}

AQI_HEALTH_GUIDANCE = {
    1: "Air quality looks healthy for outdoor activity. Regular exercise and commuting are generally fine.",
    2: "Air quality is acceptable, though very sensitive people may notice mild irritation during extended outdoor exposure.",
    3: "Sensitive groups should reduce prolonged outdoor exertion. Consider a mask during peak traffic hours.",
    4: "Unhealthy for sensitive groups and uncomfortable for many others. Limit strenuous outdoor activity and keep indoor air clean.",
    5: "Air pollution is at a hazardous level. Reduce outdoor exposure, use a well-fitted mask, and prefer filtered indoor spaces.",
}


def ensure_model_artifacts() -> None:
    required_paths = [MODEL_PATH, METADATA_PATH, BACKGROUND_DATA_PATH]
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        missing_names = ", ".join(path.name for path in missing)
        raise FileNotFoundError(
            f"Missing model artifacts: {missing_names}. Run `python model_trainer.py` first."
        )


@st.cache_resource
def load_model_bundle() -> tuple[Any, dict, pd.DataFrame]:
    ensure_model_artifacts()
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(METADATA_PATH)
    background = pd.read_csv(BACKGROUND_DATA_PATH)
    return model, metadata, background


def get_coordinates(city: str, api_key: str) -> dict[str, Any]:
    response = requests.get(
        "http://api.openweathermap.org/geo/1.0/direct",
        params={"q": city, "limit": 1, "appid": api_key},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload:
        raise ValueError(f"City '{city}' was not found.")
    return payload[0]


def get_air_pollution(lat: float, lon: float, api_key: str) -> dict[str, Any]:
    response = requests.get(
        "http://api.openweathermap.org/data/2.5/air_pollution",
        params={"lat": lat, "lon": lon, "appid": api_key},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    return payload["list"][0]


def get_weather(lat: float, lon: float, api_key: str) -> dict[str, Any]:
    response = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


def build_feature_frame(
    components: dict[str, float], feature_columns: list[str], metadata: dict[str, Any]
) -> pd.DataFrame:
    feature_map = {
        "co": float(components.get("co", 0.0)),
        "no": float(components.get("no", 0.0)),
        "no2": float(components.get("no2", 0.0)),
        "o3": float(components.get("o3", 0.0)),
        "so2": float(components.get("so2", 0.0)),
        "pm2_5": float(components.get("pm2_5", 0.0)),
        "pm10": float(components.get("pm10", 0.0)),
        "nh3": float(components.get("nh3", 0.0)),
    }
    frame = pd.DataFrame([feature_map]).reindex(columns=feature_columns)

    feature_min = metadata.get("feature_min")
    feature_max = metadata.get("feature_max")
    if isinstance(feature_min, dict) and isinstance(feature_max, dict):
        for feature in feature_columns:
            if feature in feature_min and feature in feature_max:
                frame[feature] = frame[feature].clip(
                    lower=float(feature_min[feature]),
                    upper=float(feature_max[feature]),
                )
    return frame


def explain_prediction(
    model: Any, background: pd.DataFrame, features: pd.DataFrame, predicted_class: int
) -> pd.DataFrame:
    class_index = list(model.classes_).index(predicted_class)
    try:
        explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
        shap_values = explainer.shap_values(features)
        shap_array = np.asarray(shap_values)
        if isinstance(shap_values, list):
            class_impacts = np.asarray(shap_values[class_index])[0]
        elif shap_array.ndim == 3:
            if shap_array.shape[0] == len(model.classes_):
                class_impacts = shap_array[class_index, 0, :]
            else:
                class_impacts = shap_array[0, :, class_index]
        elif shap_array.ndim == 2:
            class_impacts = shap_array[0]
        else:
            raise ValueError("Unexpected SHAP output format for classifier.")
    except Exception:
        generic_explainer = shap.Explainer(model.predict_proba, background)
        generic_values = generic_explainer(features).values
        generic_array = np.asarray(generic_values)
        if generic_array.ndim == 3:
            class_impacts = generic_array[0, :, class_index]
        elif generic_array.ndim == 2:
            class_impacts = generic_array[0]
        else:
            raise ValueError("Unexpected SHAP fallback output format.")

    explanation = pd.DataFrame(
        {
            "feature": list(features.columns),
            "impact": class_impacts,
            "value": features.iloc[0].values,
        }
    ).sort_values("impact", key=lambda col: col.abs(), ascending=False)
    return explanation


def create_gauge(predicted_aqi: int) -> go.Figure:
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=predicted_aqi,
            title={"text": "Model AQI Approximation"},
            gauge={
                "axis": {"range": [1, 5], "tickvals": [1, 2, 3, 4, 5]},
                "bar": {"color": "#111827"},
                "steps": [
                    {"range": [1, 2], "color": "#22c55e"},
                    {"range": [2, 3], "color": "#84cc16"},
                    {"range": [3, 4], "color": "#f59e0b"},
                    {"range": [4, 5], "color": "#ef4444"},
                ],
                "threshold": {
                    "line": {"color": "#1f2937", "width": 5},
                    "thickness": 0.75,
                    "value": predicted_aqi,
                },
            },
        )
    )
    gauge.update_layout(height=320, margin=dict(l=30, r=30, t=60, b=20))
    return gauge


def create_shap_bar_chart(explanation: pd.DataFrame, predicted_class: int) -> go.Figure:
    colors = ["#ef4444" if impact > 0 else "#22c55e" for impact in explanation["impact"]]
    figure = go.Figure(
        go.Bar(
            x=explanation["impact"],
            y=explanation["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{impact:+.3f}" for impact in explanation["impact"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"SHAP Explanation for Predicted AQI Class {predicted_class}",
        xaxis_title="Contribution Toward Predicted AQI Class",
        yaxis_title="Pollutant",
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    figure.update_yaxes(autorange="reversed")
    return figure


def render_metric_cards(components: dict[str, float]) -> None:
    ordered_metrics = [
        ("CO", f"{components['co']:.1f} ug/m3"),
        ("NO", f"{components['no']:.1f} ug/m3"),
        ("NO2", f"{components['no2']:.1f} ug/m3"),
        ("O3", f"{components['o3']:.1f} ug/m3"),
        ("SO2", f"{components['so2']:.1f} ug/m3"),
        ("PM2.5", f"{components['pm2_5']:.1f} ug/m3"),
        ("PM10", f"{components['pm10']:.1f} ug/m3"),
        ("NH3", f"{components['nh3']:.1f} ug/m3"),
    ]

    for row_start in range(0, len(ordered_metrics), 4):
        columns = st.columns(4)
        for column, (label, value) in zip(columns, ordered_metrics[row_start : row_start + 4]):
            column.metric(label, value)


def describe_driver_text(top_driver: pd.Series, predicted_class: int) -> str:
    feature = str(top_driver["feature"]).upper()
    impact = float(top_driver["impact"])
    value = float(top_driver["value"])
    if impact >= 0:
        return (
            f"{feature} increased AQI because current value is {value:.1f} ug/m3 "
            f"and SHAP impact for class {predicted_class} is {impact:+.3f}."
        )
    return (
        f"{feature} had less contribution compared to the dominant pollutant drivers "
        f"for AQI class {predicted_class}. Current value is {value:.1f} ug/m3 and SHAP impact is {impact:+.3f}."
    )


def main() -> None:
    st.set_page_config(
        page_title="Real-Time Air Quality Predictor & Analyzer",
        page_icon="AQI",
        layout="wide",
    )

    st.title("Real-Time Air Quality Predictor & Analyzer")
    st.caption(
        "Portfolio-ready ML dashboard using OpenWeatherMap, Random Forest, SHAP, and Plotly."
    )

    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input("OpenWeatherMap API Key", value=DEFAULT_API_KEY, type="password")
        city = st.text_input("City", value=DEFAULT_CITY)
        fetch_data = st.button("Analyze Air Quality", use_container_width=True)

        st.markdown("### Project Highlights")
        st.markdown("- Live pollutant ingestion from OpenWeatherMap")
        st.markdown("- Classifier trained to approximate OpenWeather AQI")
        st.markdown("- SHAP analysis by predicted AQI class")
        st.markdown("- Health guidance mapped to predicted AQI")

    try:
        model, metadata, background = load_model_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    if not fetch_data:
        st.info("Enter a city and click `Analyze Air Quality` to fetch live readings.")
        st.stop()

    if not api_key.strip():
        st.warning("Please provide your OpenWeatherMap API key.")
        st.stop()

    try:
        location = get_coordinates(city.strip(), api_key.strip())
        air_payload = get_air_pollution(location["lat"], location["lon"], api_key.strip())
        weather_payload = get_weather(location["lat"], location["lon"], api_key.strip())
    except Exception as exc:
        st.error(f"Unable to fetch air-quality data: {exc}")
        st.stop()

    feature_columns = metadata.get("feature_columns", FEATURE_COLUMNS)
    components = air_payload["components"]
    features = build_feature_frame(components, feature_columns, metadata)

    predicted_aqi = int(model.predict(features)[0])
    openweather_aqi = int(air_payload["main"]["aqi"])

    prediction_probs = model.predict_proba(features)[0]
    prob_frame = pd.DataFrame({"aqi_class": model.classes_, "probability": prediction_probs})

    explanation = explain_prediction(model, background, features, predicted_aqi)
    top_driver = explanation.iloc[0]

    st.caption("Model is trained to approximate AQI and may slightly differ.")

    header_left, header_mid, header_right = st.columns([1.2, 1, 1])
    header_left.metric(
        "Model Predicted AQI (Approximation)",
        f"{predicted_aqi} / 5",
        AQI_LABELS[predicted_aqi],
    )
    header_mid.metric(
        "OpenWeather AQI (Ground Truth)",
        f"{openweather_aqi} / 5",
        AQI_LABELS.get(openweather_aqi, "Unknown"),
    )
    header_right.metric(
        "Validation Accuracy",
        f"{metadata.get('accuracy', 0.0):.1%}",
        f"Macro F1: {metadata.get('macro_f1', 0.0):.2f}",
    )
    st.caption(f"Selected model: {metadata.get('model_name', 'unknown')}")

    match_status = "Matched" if predicted_aqi == openweather_aqi else "Different"
    st.write(
        f"Prediction check: model={predicted_aqi}, OpenWeather={openweather_aqi}, status={match_status}."
    )

    st.markdown("## Current Pollutant Snapshot")
    render_metric_cards(components)

    weather_col, location_col = st.columns(2)
    weather_col.markdown("### Weather Context")
    weather_col.write(
        f"Temperature: **{weather_payload['main']['temp']:.1f} C**  \n"
        f"Humidity: **{weather_payload['main']['humidity']}%**  \n"
        f"Wind Speed: **{weather_payload['wind']['speed']:.1f} m/s**"
    )
    location_col.markdown("### Location")
    location_col.write(
        f"**{location.get('name', city.title())}, {location.get('country', '')}**  \n"
        f"Latitude: **{location['lat']:.4f}**  \n"
        f"Longitude: **{location['lon']:.4f}**"
    )

    chart_col, guidance_col = st.columns([1.25, 1])
    chart_col.plotly_chart(create_gauge(predicted_aqi), use_container_width=True)
    guidance_col.markdown("### Health Recommendation")
    guidance_col.info(AQI_HEALTH_GUIDANCE[predicted_aqi])
    guidance_col.markdown("### Interpretation Summary")
    guidance_col.write(describe_driver_text(top_driver, predicted_aqi))

    st.markdown("## AQI Class Confidence")
    st.dataframe(
        prob_frame.assign(probability=lambda frame: frame["probability"].map(lambda x: f"{x:.2%}")),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("## Why the Model Predicted This AQI")
    st.plotly_chart(create_shap_bar_chart(explanation, predicted_aqi), use_container_width=True)

    


if __name__ == "__main__":
    main()
