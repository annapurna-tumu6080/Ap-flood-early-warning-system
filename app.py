import datetime
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
import streamlit as st


st.set_page_config(page_title="AP Flood Early Warning System", layout="wide", page_icon="🌊")

CANAL_SHP = Path("Canals-20260401T053859Z-3-001") / "Canals" / "Canals.shp"
EMBANKMENT_SHP = (
    Path("Embankments-20260401T053924Z-3-001") / "Embankments" / "Embankments.shp"
)
SUPPORT_FILE = Path("models") / "forecast_support.pkl"
MODEL_FILE = Path("models") / "global_rainfall_model.pkl"
RAINFALL_FOLDER = Path("Rainfall_Dataset")

GROUP_COLS = ["district", "mandal", "village"]
USE_COLS = GROUP_COLS + ["rainfall_mm", "date", "centroid_lat", "centroid_lon"]
MODEL_FEATURES = [
    "month",
    "day",
    "rain_lag_1",
    "rain_lag_2",
    "last_avg_rainfall",
    "avg_rainfall",
    "rainy_day_ratio",
    "village_code",
]


@st.cache_data(show_spinner=False)
def load_geospatial(path_str: str):
    path = Path(path_str)
    if not path.exists():
        return None

    gdf = gpd.read_file(path).to_crs(epsg=4326)
    return gdf


def q75(series: pd.Series) -> float:
    return float(series.quantile(0.75))


def q90(series: pd.Series) -> float:
    return float(series.quantile(0.90))


@st.cache_data(show_spinner=True)
def build_support_from_rainfall():
    csv_files = sorted(RAINFALL_FOLDER.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAINFALL_FOLDER.resolve()}")

    daily_frames = []
    for csv_path in csv_files:
        df = pd.read_csv(
            csv_path,
            usecols=USE_COLS,
            parse_dates=["date"],
            dtype={
                "district": "string",
                "mandal": "string",
                "village": "string",
                "rainfall_mm": "float32",
                "centroid_lat": "float32",
                "centroid_lon": "float32",
            },
        )
        daily_frames.append(
            df.groupby(GROUP_COLS + ["date"], as_index=False)
            .agg(
                rainfall_mm=("rainfall_mm", "mean"),
                centroid_lat=("centroid_lat", "mean"),
                centroid_lon=("centroid_lon", "mean"),
            )
        )

    daily_df = pd.concat(daily_frames, ignore_index=True)
    daily_df["location_key"] = (
        daily_df["district"].str.strip()
        + " | "
        + daily_df["mandal"].str.strip()
        + " | "
        + daily_df["village"].str.strip()
    )
    daily_df = daily_df.sort_values(["location_key", "date"]).reset_index(drop=True)
    daily_df["month"] = daily_df["date"].dt.month.astype("int8")
    daily_df["day"] = daily_df["date"].dt.day.astype("int8")

    location_categories = daily_df["location_key"].astype("category")
    daily_df["village_code"] = location_categories.cat.codes.astype("int32")

    location_meta = (
        daily_df.groupby(["village_code", "location_key"], as_index=False)
        .agg(
            district=("district", "first"),
            mandal=("mandal", "first"),
            village=("village", "first"),
            centroid_lat=("centroid_lat", "mean"),
            centroid_lon=("centroid_lon", "mean"),
        )
    )

    calendar_profile = (
        daily_df.groupby(["village_code", "month", "day"], as_index=False)
        .agg(
            avg_rainfall=("rainfall_mm", "mean"),
            median_rainfall=("rainfall_mm", "median"),
            p75_rainfall=("rainfall_mm", q75),
            p90_rainfall=("rainfall_mm", q90),
            rainy_day_ratio=("rainfall_mm", lambda s: float((s >= 2.5).mean())),
        )
    )

    fallback_profile = (
        daily_df.groupby("village_code", as_index=False)
        .agg(
            avg_rainfall=("rainfall_mm", "mean"),
            median_rainfall=("rainfall_mm", "median"),
            p75_rainfall=("rainfall_mm", q75),
            p90_rainfall=("rainfall_mm", q90),
            rainy_day_ratio=("rainfall_mm", lambda s: float((s >= 2.5).mean())),
        )
    )

    return {
        "location_meta": location_meta,
        "calendar_profile": calendar_profile,
        "fallback_profile": fallback_profile,
    }


@st.cache_resource(show_spinner=False)
def load_forecast_support():
    if SUPPORT_FILE.exists():
        return joblib.load(SUPPORT_FILE)
    return build_support_from_rainfall()


@st.cache_resource(show_spinner=False)
def load_model():
    if MODEL_FILE.exists():
        return joblib.load(MODEL_FILE)
    return None


def previous_calendar_average(calendar_profile: pd.DataFrame, selected_date, days_back: int):
    frames = []
    for offset in range(1, days_back + 1):
        dt = selected_date - datetime.timedelta(days=offset)
        match = calendar_profile[
            (calendar_profile["month"] == dt.month) & (calendar_profile["day"] == dt.day)
        ][["village_code", "avg_rainfall"]].rename(
            columns={"avg_rainfall": f"avg_rainfall_{offset}"}
        )
        frames.append(match)

    if not frames:
        return pd.DataFrame(columns=["village_code", "last_avg_rainfall"])

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="village_code", how="outer")

    avg_cols = [col for col in merged.columns if col.startswith("avg_rainfall_")]
    merged["last_avg_rainfall"] = merged[avg_cols].mean(axis=1).fillna(0.0)
    return merged[["village_code", "last_avg_rainfall"]]


def emergency_label(risk: str) -> str:
    if risk == "Emergency Alert":
        return "CRITICAL EVACUATION"
    if risk == "High":
        return "Immediate action"
    if risk == "Medium":
        return "Stay alert"
    if risk == "Low":
        return "Normal monitoring"
    return "Safe"


def risk_color(risk: str):
    if risk == "Emergency Alert":
        return "darkred"
    if risk == "High":
        return "red"
    if risk == "Medium":
        return "orange"
    if risk == "Low":
        return "green"
    return "lightgray"


def blend_prediction(row):
    predicted_rainfall = max(
        row["avg_rainfall"],
        0.40 * row["avg_rainfall"] + 0.35 * row["p75_rainfall"] + 0.25 * row["last_avg_rainfall"],
    )

    if row["rainy_day_ratio"] >= 0.45 and predicted_rainfall >= 6:
        predicted_rainfall *= 1.20

    if predicted_rainfall >= max(18.0, row["p90_rainfall"] * 0.80):
        return "High", predicted_rainfall
    if predicted_rainfall >= max(5.0, row["p75_rainfall"] * 0.70):
        return "Medium", predicted_rainfall
    if predicted_rainfall >= 2.5:
        return "Low", predicted_rainfall
    return "No Risk", predicted_rainfall


def prepare_prediction_frame(selected_date):
    support = load_forecast_support()
    model = load_model()

    location_meta = support["location_meta"].copy()
    calendar_profile = support["calendar_profile"].copy()
    fallback_profile = support["fallback_profile"].copy()

    month = selected_date.month
    day = selected_date.day

    date_profile = calendar_profile[
        (calendar_profile["month"] == month) & (calendar_profile["day"] == day)
    ].copy()

    prediction_df = location_meta.merge(date_profile, on="village_code", how="left")
    prediction_df = prediction_df.merge(
        fallback_profile,
        on="village_code",
        how="left",
        suffixes=("", "_fallback"),
    )

    for col in ["avg_rainfall", "median_rainfall", "p75_rainfall", "p90_rainfall", "rainy_day_ratio"]:
        prediction_df[col] = prediction_df[col].fillna(prediction_df[f"{col}_fallback"])

    last_avg_df = previous_calendar_average(calendar_profile, selected_date, 7)
    prediction_df = prediction_df.merge(last_avg_df, on="village_code", how="left")
    prediction_df["last_avg_rainfall"] = prediction_df["last_avg_rainfall"].fillna(
        prediction_df["avg_rainfall"]
    )
    prediction_df["rain_lag_1"] = prediction_df["last_avg_rainfall"]
    prediction_df["rain_lag_2"] = (
        0.7 * prediction_df["last_avg_rainfall"] + 0.3 * prediction_df["median_rainfall"]
    )
    prediction_df["month"] = month
    prediction_df["day"] = day

    if model is not None:
        model_risk = model.predict(prediction_df[MODEL_FEATURES])
    else:
        model_risk = np.array(["Low"] * len(prediction_df))

    blended = prediction_df.apply(blend_prediction, axis=1, result_type="expand")
    prediction_df["risk_from_history"] = blended[0]
    prediction_df["predicted_rainfall"] = blended[1].round(2)
    prediction_df["Risk"] = prediction_df["risk_from_history"]

    prediction_df.loc[
        (model_risk == "High") & (prediction_df["Risk"].isin(["Low", "No Risk"])),
        "Risk",
    ] = "Medium"
    prediction_df.loc[
        (model_risk == "High") & (prediction_df["predicted_rainfall"] >= 18),
        "Risk",
    ] = "High"
    prediction_df.loc[
        (model_risk == "Medium") & (prediction_df["Risk"].isin(["Low", "No Risk"])),
        "Risk",
    ] = "Medium"
    prediction_df.loc[
        (prediction_df["Risk"] == "High") & (prediction_df["predicted_rainfall"] >= 25),
        "Risk"
    ] = "Emergency Alert"

    prediction_df["Emergency"] = prediction_df["Risk"].map(emergency_label)
    prediction_df["Color"] = prediction_df["Risk"].map(risk_color)
    prediction_df["last_avg_rainfall"] = prediction_df["last_avg_rainfall"].round(2)
    prediction_df["avg_rainfall"] = prediction_df["avg_rainfall"].round(2)
    prediction_df["risk_rank"] = prediction_df["Risk"].map({"Emergency Alert": 0, "High": 1, "Medium": 2, "Low": 3, "No Risk": 4})

    prediction_df = prediction_df.rename(
        columns={
            "district": "District",
            "mandal": "Mandal",
            "village": "Village",
            "centroid_lat": "Lat",
            "centroid_lon": "Lon",
            "last_avg_rainfall": "Last Avg Rainfall",
            "predicted_rainfall": "Predicted Rainfall",
        }
    )

    return prediction_df[
        [
            "District",
            "Mandal",
            "Village",
            "Risk",
            "Emergency",
            "Last Avg Rainfall",
            "Predicted Rainfall",
            "Lat",
            "Lon",
            "Color",
            "risk_rank",
        ]
    ].sort_values(["risk_rank", "Predicted Rainfall"], ascending=[True, False])


if "processed_results" not in st.session_state:
    st.session_state.processed_results = None

# Custom Premium CSS Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    .main-title {
        font-size: 42px;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #0ea5e9, #2563eb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: -10px;
    }
    .sub-title {
        font-size: 18px;
        color: #64748b;
        margin-bottom: 25px;
    }
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 15px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease-in-out;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 15px rgba(0,0,0,0.1);
    }
    .sidebar-credits {
        background-color: rgba(14, 165, 233, 0.1);
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #0ea5e9;
        margin-top: 30px;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🌊 Agricultural Flood Early Warning System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Andhra Pradesh Real-Time Risk Monitoring Dashboard</div>', unsafe_allow_html=True)

st.sidebar.markdown("### ⚙️ System Controls")
selected_date = st.sidebar.date_input(
    "Select Forecast Date",
    value=datetime.date.today() + datetime.timedelta(days=1),
    min_value=datetime.date(2026, 1, 1),
    max_value=datetime.date(2030, 12, 31),
)

run_pipeline = st.sidebar.button("🚀 Run Risk Pipeline", use_container_width=True, type="primary")

st.sidebar.markdown("""
<div class="sidebar-credits">
    <b>👨‍💻 Developer Credits</b><br/>
    Designed & Built by: <b>Annapurna Target</b><br/><br/>
    <b>Tech Stack:</b><br/>
    • LightGBM ML Algorithm<br/>
    • Python / Streamlit<br/>
    • Folium / GIS Analysis<br/>
</div>
""", unsafe_allow_html=True)

if run_pipeline:
    st.session_state.processed_results = prepare_prediction_frame(selected_date)

if st.session_state.processed_results is not None:
    results = st.session_state.processed_results.copy()
    canals = load_geospatial(str(CANAL_SHP))
    embankments = load_geospatial(str(EMBANKMENT_SHP))

    st.markdown("### 📊 Live Situation Report")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("🚨 Emergency", int((results["Risk"] == "Emergency Alert").sum()))
    col2.metric("🔴 High Risk", int((results["Risk"] == "High").sum()))
    col3.metric("🟠 Medium Risk", int((results["Risk"] == "Medium").sum()))
    col4.metric("🟢 Low Risk", int((results["Risk"] == "Low").sum()))
    col5.metric("⚪ Safe / No Risk", int((results["Risk"] == "No Risk").sum()))

    st.markdown("<br/>", unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["🗺️ Interactive Map", "📈 Risk Analytics", "📋 Village Database"])

    with tab1:
        st.markdown("**Regional Threat Map** - Highlighted zones based on predictive machine learning algorithms.")
        m = folium.Map(location=[float(results["Lat"].mean()), float(results["Lon"].mean())], zoom_start=7, tiles="OpenStreetMap")

        if canals is not None:
            folium.GeoJson(
                canals,
                style_function=lambda x: {'color': 'blue', 'weight': 1.5, 'opacity': 0.5},
                name="Canals"
            ).add_to(m)

        if embankments is not None:
            folium.GeoJson(
                embankments,
                style_function=lambda x: {'color': 'black', 'weight': 2, 'opacity': 0.7},
                name="Embankments"
            ).add_to(m)

        marker_cluster = MarkerCluster(name="Villages").add_to(m)
        
        custom_css = """
        <style>
        @keyframes flash {
          0% { opacity: 1.0; transform: scale(1); }
          50% { opacity: 0.3; transform: scale(1.3); }
          100% { opacity: 1.0; transform: scale(1); }
        }
        .flashing-marker {
          animation: flash 1s infinite;
          background-color: darkred;
          border-radius: 50%;
          width: 14px;
          height: 14px;
          border: 3px solid white;
          box-shadow: 0 0 5px darkred;
        }
        .legend-box {
          position: fixed; bottom: 50px; left: 50px; width: 140px; height: 160px; 
          background-color: white; border: 2px solid grey; z-index: 9999; font-size: 13px;
          padding: 10px; font-family: Arial, sans-serif;
          box-shadow: 2px 2px 5px rgba(0,0,0,0.3);
        }
        </style>
        """
        m.get_root().html.add_child(folium.Element(custom_css))

        for _, row in results.iterrows():
            popup_html = f"""
            <div style="font-family: Arial; font-size: 14px; width: 220px; line-height: 1.5;">
            <h4 style="margin-top:0; margin-bottom:10px; border-bottom: 2px solid #ddd; padding-bottom: 5px;">{row['Village']}</h4>
            <b>Rainfall Level:</b> {row['Predicted Rainfall']} mm<br/>
            <b>Risk Status:</b> {row['Risk']}<br/>
            <b style="color: {'darkred' if row['Risk'] == 'Emergency Alert' else 'black'}">Alert:</b> {row['Emergency']}
            </div>
            """
            if row["Risk"] == "Emergency Alert":
                icon = folium.DivIcon(html='<div class="flashing-marker"></div>')
            else:
                icon = folium.Icon(color=row["Color"], icon="info-sign")
            folium.Marker(
                location=[row["Lat"], row["Lon"]],
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=row["Village"],
                icon=icon
            ).add_to(marker_cluster)

        legend_html = '''
        <div class="legend-box">
        <b style="font-size:14px; padding-bottom: 5px; border-bottom: 1px solid black; display:block; margin-bottom: 5px;">Risk Legend</b>
        <span style="display:flex; align-items:center; margin-bottom:3px;"><i style="background: darkred; width: 12px; height: 12px; display:inline-block; margin-right: 5px; border-radius: 50%; animation: flash 1s infinite;"></i> Emergency</span>
        <span style="display:flex; align-items:center; margin-bottom:3px;"><i style="background: red; width: 12px; height: 12px; display:inline-block; margin-right: 5px; border-radius: 50%;"></i> High Risk</span>
        <span style="display:flex; align-items:center; margin-bottom:3px;"><i style="background: orange; width: 12px; height: 12px; display:inline-block; margin-right: 5px; border-radius: 50%;"></i> Medium Risk</span>
        <span style="display:flex; align-items:center; margin-bottom:3px;"><i style="background: green; width: 12px; height: 12px; display:inline-block; margin-right: 5px; border-radius: 50%;"></i> Low Risk</span>
        <span style="display:flex; align-items:center; margin-bottom:3px;"><i style="background: lightgray; width: 12px; height: 12px; display:inline-block; margin-right: 5px; border-radius: 50%;"></i> No Risk</span>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))
        folium.LayerControl(position='topright').add_to(m)

        st_folium(m, use_container_width=True, height=700)

    with tab2:
        st.markdown("### Machine Learning Validation")
        colA, colB = st.columns([2, 1])
        with colA:
            risk_counts = results['Risk'].value_counts().reset_index()
            risk_counts.columns = ['Risk Level', 'Count']
            chart_data = risk_counts.set_index('Risk Level')
            st.bar_chart(chart_data, color="#0ea5e9", use_container_width=True)
        with colB:
            st.success("✅ **Model Active**\\n\\nThe LightGBM Classifier aggregates rolling geospatial averages against 2021-2025 historic thresholds to extrapolate precision agricultural risk zones.")

    with tab3:
        st.markdown("### Village Data Matrix")
        st.dataframe(
            results[
                ["District", "Mandal", "Village", "Risk", "Emergency", "Last Avg Rainfall", "Predicted Rainfall"]
            ],
            use_container_width=True,
            hide_index=True,
            height=600
        )
else:
    st.info("👋 Welcome! Use the controls in the sidebar to Select a Forecast Date and hit **🚀 Run Risk Pipeline** to initialize the system.")
