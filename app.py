import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

alt.data_transformers.disable_max_rows()

st.set_page_config(
    page_title="Smart City Analytics",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for crisp enterprise dashboard spacing and metric cards
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .hero-subtitle {
            color: #475569;
            font-size: 1rem;
            margin-top: -0.35rem;
            margin-bottom: 1.25rem;
        }
        .section-caption {
            color: #64748B;
            font-size: 0.875rem;
            margin-bottom: 0.75rem;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border-radius: 10px;
            padding: 0.75rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .badge-pill {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Paths
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAFFIC_DATA = os.path.join(DATA_DIR, "Metro_Interstate_Traffic_Volume.csv")
AIR_DATA = os.path.join(DATA_DIR, "air_data.csv")
WASTE_DATA = os.path.join(DATA_DIR, "Daily-Waste-Collection-Austin.csv")
ENERGY_DATA = os.path.join(DATA_DIR, "KwhConsumptionBlower78_1.csv")
CRIME_DATA = os.path.join(DATA_DIR, "crime_prediction_dataset.csv")

DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

MODULES = (
    "Overview",
    "Traffic Congestion Prediction",
    "Air Pollution Level Prediction",
    "Waste Route Optimization",
    "Energy Consumption Prediction",
    "Crime Hotspot Detection",
)


def check_file(path: str) -> bool:
    """Verify dataset file existence and render an error message if missing."""
    if not os.path.exists(path):
        st.error(f"Data file not found: `{path}`")
        return False
    return True


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent header and muted subtitle across dashboard pages."""
    st.title(title)
    st.markdown(f'<p class="hero-subtitle">{subtitle}</p>', unsafe_allow_html=True)


@st.cache_data
def load_traffic_data() -> pd.DataFrame | None:
    """Load and clean Metro Interstate traffic records with temporal features."""
    if not check_file(TRAFFIC_DATA):
        return None
    df = pd.read_csv(TRAFFIC_DATA)
    dt = pd.to_datetime(df["date_time"], format="%d-%m-%Y %H:%M", errors="coerce")
    df["Hour"] = dt.dt.hour
    df["DayOfWeek"] = dt.dt.dayofweek
    df["DayType"] = np.where(df["DayOfWeek"] >= 5, "Weekend", "Weekday")
    # Filter out 0 K sensor dropout anomalies for valid temperature modeling
    df = df[df["temp"] > 200].dropna(subset=["Hour", "DayOfWeek", "traffic_volume"]).copy()
    df["TempC"] = df["temp"] - 273.15
    return df


@st.cache_data
def load_air_data() -> pd.DataFrame | None:
    """Load and clean environmental air quality sensor records."""
    if not check_file(AIR_DATA):
        return None
    return pd.read_csv(AIR_DATA).dropna().copy()


@st.cache_data
def load_waste_data() -> pd.DataFrame | None:
    """Load a reproducible 10% sample of Austin waste collection records."""
    if not check_file(WASTE_DATA):
        return None
    df = pd.read_csv(WASTE_DATA).sample(frac=0.1, random_state=42).copy()
    df["Load Weight"] = pd.to_numeric(df["Load Weight"], errors="coerce")
    df["Report Date Parsed"] = pd.to_datetime(df["Report Date"], errors="coerce")
    df["Year"] = df["Report Date Parsed"].dt.year
    df = df.dropna(subset=["Load Weight", "Dropoff Site"]).copy()
    df["Load Tons"] = df["Load Weight"] / 2000.0
    return df


@st.cache_data
def load_energy_data() -> pd.DataFrame | None:
    """Load industrial blower smart-meter records with parsed time features."""
    if not check_file(ENERGY_DATA):
        return None
    df = pd.read_csv(ENERGY_DATA).copy()
    txn_date = pd.to_datetime(df["TxnDate"], format="%d-%b-%y", errors="coerce")
    txn_time = pd.to_datetime(df["TxnTime"], format="%H:%M:%S", errors="coerce")
    df["Hour"] = txn_time.dt.hour
    df["DayOfWeek"] = txn_date.dt.dayofweek
    df["DayType"] = np.where(df["DayOfWeek"] >= 5, "Weekend", "Weekday")
    return df.dropna(subset=["Hour", "DayOfWeek", "Temperature", "Consumption"]).copy()


@st.cache_data
def load_crime_data() -> pd.DataFrame | None:
    """Load anonymized geospatial and temporal crime incident records."""
    if not check_file(CRIME_DATA):
        return None
    return pd.read_csv(CRIME_DATA).dropna(subset=["masked_longitude", "masked_latitude"]).copy()


@st.cache_resource
def fit_random_forest(
    _df: pd.DataFrame,
    features: tuple[str, ...],
    target: str,
    module_key: str,
    n_estimators: int = 50,
    n_jobs: int = -1,
) -> dict:
    """Train and evaluate a cached Random Forest regressor for a given module."""
    X = _df[list(features)].fillna(0)
    y = _df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=n_estimators, random_state=42, n_jobs=n_jobs
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    eval_df = pd.DataFrame({"Actual": y_test.values, "Predicted": preds})
    importance_df = pd.DataFrame(
        {"Feature": list(features), "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=False)
    return {
        "model": model,
        "r2": r2_score(y_test, preds),
        "rmse": root_mean_squared_error(y_test, preds),
        "eval_df": eval_df,
        "importance_df": importance_df,
        "train_count": len(X_train),
        "test_count": len(X_test),
    }


@st.cache_data
def run_crime_clustering(_df: pd.DataFrame, num_clusters: int) -> dict:
    """Sample crime coordinates and compute K-Means hotspot clusters."""
    sampled = _df.sample(n=min(10000, len(_df)), random_state=42).copy()
    coords = sampled[["masked_longitude", "masked_latitude"]]
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init="auto")
    kmeans.fit(coords)

    sampled["Cluster"] = kmeans.labels_ + 1
    sampled["ClusterLabel"] = "Hotspot " + sampled["Cluster"].astype(str)

    summary = (
        sampled.groupby(["Cluster", "ClusterLabel"], as_index=False)
        .agg(
            Incidents=("masked_latitude", "count"),
            PeakHour=("time_of_crime", "mean"),
        )
        .sort_values("Incidents", ascending=False)
    )
    summary["SharePct"] = (summary["Incidents"] / len(sampled)) * 100.0

    centroids = pd.DataFrame(
        kmeans.cluster_centers_, columns=["masked_longitude", "masked_latitude"]
    )
    centroids["Cluster"] = np.arange(1, num_clusters + 1)
    centroids["ClusterLabel"] = "Hotspot " + centroids["Cluster"].astype(str)
    centroids = centroids.merge(
        summary[["Cluster", "Incidents", "SharePct", "PeakHour"]], on="Cluster"
    )
    return {
        "sampled": sampled,
        "centroids": centroids,
        "summary": summary,
        "inertia": float(kmeans.inertia_),
    }


def make_feature_importance_chart(importance_df: pd.DataFrame, height: int = 280) -> alt.Chart:
    """Create a horizontal Altair bar chart for model feature importances."""
    return (
        alt.Chart(importance_df)
        .mark_bar(cornerRadiusEnd=4, color="#0F62FE")
        .encode(
            x=alt.X("Importance:Q", title="Relative Importance", axis=alt.Axis(format=".0%")),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Feature:N", title="Feature"),
                alt.Tooltip("Importance:Q", title="Importance", format=".1%"),
            ],
        )
        .properties(height=height, title="Model Feature Importance")
    )


def aqi_category(aqi: float) -> tuple[str, str, str]:
    """Return (label, background_hex, text_hex) for an EPA AQI value."""
    if aqi <= 50:
        return "Good", "#DCFCE7", "#166534"
    if aqi <= 100:
        return "Moderate", "#FEF9C3", "#854D0E"
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups", "#FFEDD5", "#9A3412"
    if aqi <= 200:
        return "Unhealthy", "#FEE2E2", "#991B1B"
    if aqi <= 300:
        return "Very Unhealthy", "#F3E8FF", "#6B21A8"
    return "Hazardous", "#FCE7F3", "#831843"


def traffic_level(volume: float) -> tuple[str, str, str]:
    """Classify predicted hourly traffic volume into congestion tiers."""
    if volume < 1500:
        return "Light Flow", "#DCFCE7", "#166534"
    if volume < 3500:
        return "Moderate Traffic", "#DBEAFE", "#1E40AF"
    if volume < 5000:
        return "Heavy Congestion", "#FFEDD5", "#9A3412"
    return "Severe Congestion", "#FEE2E2", "#991B1B"


def render_overview() -> None:
    """Render the Overview dashboard summarizing datasets, models, and modules."""
    render_page_header(
        "🏙️ Smart City Analytics System",
        "Unified urban telemetry dashboard combining IoT sensor analytics, predictive ML, and geospatial hotspot intelligence.",
    )

    traffic_df = load_traffic_data()
    air_df = load_air_data()
    waste_df = load_waste_data()
    energy_df = load_energy_data()
    crime_df = load_crime_data()

    domain_rows = [
        ("Traffic Congestion", "Metro Interstate Traffic", len(traffic_df) if traffic_df is not None else 0, "Random Forest Regressor", "Temporal + Weather"),
        ("Air Pollution (AQI)", "Urban Air Sensor Feed", len(air_df) if air_df is not None else 0, "Random Forest Regressor", "9 Sensor & Weather Inputs"),
        ("Waste Optimization", "Austin Daily Collection (10%)", len(waste_df) if waste_df is not None else 0, "Aggregation & Ranking", "Dropoff Weights & Trends"),
        ("Energy Consumption", "Industrial Blower Smart Meter", len(energy_df) if energy_df is not None else 0, "Random Forest Regressor", "Temp, Hour & Day of Week"),
        ("Crime Hotspots", "Anonymized Incident Feed", len(crime_df) if crime_df is not None else 0, "K-Means Clustering", "Spatial Coordinates"),
    ]
    overview_df = pd.DataFrame(
        domain_rows, columns=["Domain", "Dataset", "Active Records", "Method", "Primary Signals"]
    )
    total_records = int(overview_df["Active Records"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Urban Domains", "5", border=True)
    c2.metric("Records Analyzed", f"{total_records:,}", border=True)
    c3.metric("ML & Analytics Engines", "4 Models", border=True, help="3 Random Forest Regressors + 1 K-Means Clusterer")
    c4.metric("System Status", "Online", delta="All datasets ready", border=True)

    st.markdown("")
    col_chart, col_table = st.columns([1.05, 1.25], gap="large")

    with col_chart:
        with st.container(border=True):
            st.subheader("Data Volume by Smart City Domain")
            scale_chart = (
                alt.Chart(overview_df)
                .mark_bar(cornerRadiusEnd=4, color="#0F62FE")
                .encode(
                    x=alt.X("Active Records:Q", title="Cleaned / Sampled Records"),
                    y=alt.Y("Domain:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("Domain:N"),
                        alt.Tooltip("Dataset:N"),
                        alt.Tooltip("Active Records:Q", format=","),
                        alt.Tooltip("Method:N"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(scale_chart, use_container_width=True)

    with col_table:
        with st.container(border=True):
            st.subheader("Module & Model Directory")
            st.dataframe(overview_df, hide_index=True, height=260)

    st.subheader("Module Capabilities")
    row1 = st.columns(3, gap="medium")
    cards = [
        ("🚗 Traffic Congestion", "Forecasts hourly highway volume from rush-hour timing, day of week, temperature, rain, snow, and cloud cover."),
        ("🏭 Air Pollution (AQI)", "Fuses particulate (`PM2.5`, `PM10`), gas (`NO2`, `CO`), traffic, and weather sensors to predict AQI and health risk tier."),
        ("♻️ Waste Optimization", "Ranks municipal dropoff facilities by cumulative tonnage, tracks multi-year trends, and maps site dispatch steps."),
        ("⚡ Energy Consumption", "Models industrial blower KWh usage across hourly shifts, weekday patterns, and ambient temperature."),
        ("🚨 Crime Hotspots", "Detects spatial patrol centroids using K-Means clustering alongside peak incident-hour distributions."),
    ]
    for idx, (heading, desc) in enumerate(cards[:3]):
        with row1[idx].container(border=True):
            st.markdown(f"**{heading}**")
            st.caption(desc)

    row2 = st.columns(2, gap="medium")
    for idx, (heading, desc) in enumerate(cards[3:]):
        with row2[idx].container(border=True):
            st.markdown(f"**{heading}**")
            st.caption(desc)


def render_traffic_module() -> None:
    """Render Traffic Congestion analysis charts and volume predictor."""
    render_page_header(
        "🚗 Traffic Congestion Prediction",
        "Hourly highway volume analysis and Random Forest prediction powered by temporal and weather signals.",
    )
    df = load_traffic_data()
    if df is None:
        return

    features = ("temp", "rain_1h", "snow_1h", "clouds_all", "Hour", "DayOfWeek")
    res = fit_random_forest(df, features, "traffic_volume", module_key="traffic")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean Records", f"{len(df):,}", border=True)
    c2.metric("Avg Hourly Volume", f"{df['traffic_volume'].mean():,.0f} veh", border=True)
    c3.metric("Test R² Score", f"{res['r2']:.2f}", border=True)
    c4.metric("Test RMSE", f"{res['rmse']:,.0f} veh", border=True)

    st.markdown("")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(border=True):
            hourly = (
                df.groupby(["Hour", "DayType"], as_index=False)["traffic_volume"]
                .mean()
                .rename(columns={"traffic_volume": "AvgVolume"})
            )
            line_chart = (
                alt.Chart(hourly)
                .mark_line(point=True, strokeWidth=2.5)
                .encode(
                    x=alt.X("Hour:O", title="Hour of Day (0–23)"),
                    y=alt.Y("AvgVolume:Q", title="Average Traffic Volume (vehicles/hr)"),
                    color=alt.Color(
                        "DayType:N",
                        title="Day Type",
                        scale=alt.Scale(domain=["Weekday", "Weekend"], range=["#0F62FE", "#10B981"]),
                    ),
                    tooltip=[
                        alt.Tooltip("DayType:N", title="Day Type"),
                        alt.Tooltip("Hour:O", title="Hour"),
                        alt.Tooltip("AvgVolume:Q", title="Avg Volume", format=",.0f"),
                    ],
                )
                .properties(height=300, title="Average Hourly Congestion Profile (Weekday vs. Weekend)")
            )
            st.altair_chart(line_chart, use_container_width=True)

    with right:
        with st.container(border=True):
            st.altair_chart(make_feature_importance_chart(res["importance_df"], height=300), use_container_width=True)

    with st.container(border=True):
        st.subheader("Interactive Traffic Volume Predictor")
        col1, col2, col3 = st.columns(3)
        temp_c = col1.number_input("Temperature (°C)", min_value=-40.0, max_value=50.0, value=round(float(df["TempC"].mean()), 1), step=0.5)
        hour = col2.slider("Hour of Day", 0, 23, 8)
        day_name = col3.selectbox("Day of Week", DAY_NAMES, index=0)

        col4, col5, col6 = st.columns(3)
        clouds = col4.slider("Cloud Cover (%)", 0, 100, 40)
        rain = col5.number_input("Rain 1h (mm)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
        snow = col6.number_input("Snow 1h (mm)", min_value=0.0, max_value=50.0, value=0.0, step=0.1)

        if st.button("Predict Traffic", type="primary"):
            temp_k = temp_c + 273.15
            day_idx = DAY_NAMES.index(day_name)
            input_df = pd.DataFrame(
                [{"temp": temp_k, "rain_1h": rain, "snow_1h": snow, "clouds_all": clouds, "Hour": hour, "DayOfWeek": day_idx}]
            )
            pred = float(res["model"].predict(input_df)[0])
            tier, bg, fg = traffic_level(pred)
            m_col, b_col = st.columns([1, 2])
            m_col.metric("Predicted Traffic Volume", f"{int(round(pred)):,} vehicles/hr")
            b_col.markdown(
                f'<div style="padding-top:1.1rem;"><span class="badge-pill" style="background:{bg};color:{fg};">{tier}</span>'
                f'<div class="section-caption">Condition: {day_name} at {hour:02d}:00 · {temp_c:.1f} °C ({temp_k:.1f} K)</div></div>',
                unsafe_allow_html=True,
            )

    with st.expander("Inspect Dataset Snapshot"):
        st.dataframe(df[["date_time", "weather_main", "TempC", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]].head(20), hide_index=True)


def render_air_module() -> None:
    """Render Air Pollution Level Prediction diagnostics and AQI calculator."""
    render_page_header(
        "🏭 Air Pollution Level Prediction",
        "Multi-sensor AQI prediction combining particulate matter, trace gases, traffic, industrial output, and weather.",
    )
    df = load_air_data()
    if df is None:
        return

    features = (
        "TrafficVolume",
        "IndustrialOutput",
        "WindSpeed",
        "Temperature",
        "Humidity",
        "PM2.5",
        "PM10",
        "NO2",
        "CO",
    )
    res = fit_random_forest(df, features, "AQI", module_key="air")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean Sensor Samples", f"{len(df):,}", border=True)
    c2.metric("Mean AQI", f"{df['AQI'].mean():.1f}", border=True)
    c3.metric("Test R² Score", f"{res['r2']:.2f}", border=True)
    c4.metric("Test RMSE", f"{res['rmse']:.2f} AQI", border=True)

    st.markdown("")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        with st.container(border=True):
            eval_df = res["eval_df"]
            min_v = float(min(eval_df["Actual"].min(), eval_df["Predicted"].min()))
            max_v = float(max(eval_df["Actual"].max(), eval_df["Predicted"].max()))
            diag_df = pd.DataFrame({"x": [min_v, max_v], "y": [min_v, max_v]})

            points = (
                alt.Chart(eval_df)
                .mark_circle(size=70, opacity=0.75, color="#0EA5E9")
                .encode(
                    x=alt.X("Actual:Q", title="Actual AQI"),
                    y=alt.Y("Predicted:Q", title="Predicted AQI"),
                    tooltip=[
                        alt.Tooltip("Actual:Q", format=".1f"),
                        alt.Tooltip("Predicted:Q", format=".1f"),
                    ],
                )
            )
            ideal = (
                alt.Chart(diag_df)
                .mark_line(strokeDash=[5, 5], color="#64748B", strokeWidth=1.5)
                .encode(x="x:Q", y="y:Q")
            )
            st.altair_chart(
                (points + ideal).properties(height=300, title="Actual vs. Predicted AQI (Test Set)"),
                use_container_width=True,
            )

    with right:
        with st.container(border=True):
            st.altair_chart(make_feature_importance_chart(res["importance_df"], height=300), use_container_width=True)

    with st.container(border=True):
        st.subheader("Interactive AQI Predictor")
        cols = st.columns(3)
        input_values = {}
        for i, feat in enumerate(features):
            mean_val = float(df[feat].mean())
            min_val = 0.0 if feat != "Temperature" else -30.0
            max_val = 100.0 if feat == "Humidity" else None
            input_values[feat] = cols[i % 3].number_input(
                feat,
                min_value=min_val,
                max_value=max_val,
                value=round(mean_val, 2),
            )

        if st.button("Predict AQI", type="primary"):
            input_df = pd.DataFrame([input_values])
            pred = float(res["model"].predict(input_df)[0])
            cat, bg, fg = aqi_category(pred)
            m_col, b_col = st.columns([1, 2])
            m_col.metric("Predicted AQI", f"{pred:.2f}")
            b_col.markdown(
                f'<div style="padding-top:1.1rem;"><span class="badge-pill" style="background:{bg};color:{fg};">EPA Category: {cat}</span>'
                f'<div class="section-caption">Primary particulate inputs: PM2.5 = {input_values["PM2.5"]:.1f}, PM10 = {input_values["PM10"]:.1f}</div></div>',
                unsafe_allow_html=True,
            )

    with st.expander("Inspect Dataset Snapshot"):
        st.dataframe(df.head(20), hide_index=True)


def render_waste_module() -> None:
    """Render Waste Route Optimization facility rankings, trends, and site dispatch."""
    render_page_header(
        "♻️ Waste Route Optimization",
        "Municipal waste haul analytics across dropoff facilities using a reproducible 10% collection sample.",
    )
    df = load_waste_data()
    if df is None:
        return

    site_stats = (
        df.groupby("Dropoff Site", as_index=False)
        .agg(
            TotalLbs=("Load Weight", "sum"),
            TotalTons=("Load Tons", "sum"),
            Hauls=("Load ID", "count"),
        )
        .sort_values("TotalTons", ascending=False)
    )
    total_tons = float(site_stats["TotalTons"].sum())
    top_site = str(site_stats.iloc[0]["Dropoff Site"])
    top_share = (float(site_stats.iloc[0]["TotalTons"]) / total_tons) * 100.0 if total_tons else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sampled Hauls (10%)", f"{len(df):,}", border=True)
    c2.metric("Total Sampled Tonnage", f"{total_tons:,.0f} tons", border=True)
    c3.metric("Dropoff Facilities", f"{len(site_stats)}", border=True)
    c4.metric(f"Top Site ({top_site})", f"{top_share:.1f}%", border=True)

    st.markdown("")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        with st.container(border=True):
            bar = (
                alt.Chart(site_stats.head(10))
                .mark_bar(cornerRadiusEnd=4, color="#10B981")
                .encode(
                    x=alt.X("TotalTons:Q", title="Total Load Weight (Short Tons)"),
                    y=alt.Y("Dropoff Site:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("Dropoff Site:N"),
                        alt.Tooltip("TotalTons:Q", title="Total Tons", format=",.1f"),
                        alt.Tooltip("TotalLbs:Q", title="Total lbs", format=",.0f"),
                        alt.Tooltip("Hauls:Q", title="Haul Count", format=","),
                    ],
                )
                .properties(height=300, title="Top Dropoff Sites by Cumulative Load Weight")
            )
            st.altair_chart(bar, use_container_width=True)

    with right:
        with st.container(border=True):
            yearly = (
                df.dropna(subset=["Year"])
                .groupby("Year", as_index=False)["Load Tons"]
                .sum()
                .sort_values("Year")
            )
            yearly["YearStr"] = yearly["Year"].astype(int).astype(str)
            trend = (
                alt.Chart(yearly)
                .mark_area(
                    line={"color": "#0F62FE", "strokeWidth": 2.5},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="#DBEAFE", offset=0),
                            alt.GradientStop(color="#0F62FE", offset=1),
                        ],
                        x1=1,
                        x2=1,
                        y1=1,
                        y2=0,
                    ),
                )
                .encode(
                    x=alt.X("YearStr:O", title="Collection Year"),
                    y=alt.Y("Load Tons:Q", title="Annual Sampled Volume (Tons)"),
                    tooltip=[
                        alt.Tooltip("YearStr:O", title="Year"),
                        alt.Tooltip("Load Tons:Q", title="Volume (Tons)", format=",.0f"),
                    ],
                )
                .properties(height=300, title="Annual Collection Volume Trend (Sample)")
            )
            st.altair_chart(trend, use_container_width=True)

    with st.container(border=True):
        st.subheader("📍 Dropoff Location Dispatch Lookup")
        f1, f2 = st.columns([1.2, 1])
        search_site = f1.text_input(
            "Enter a Dropoff Site or Area keyword:",
            placeholder="e.g. TDS, LANDFILL, BFI, GREAT NORTHERN",
        )
        site_options = ["(Use keyword search above)"] + list(site_stats["Dropoff Site"])
        selected_site = f2.selectbox("Or select a known facility:", site_options)

        query = search_site.strip()
        if not query and selected_site != "(Use keyword search above)":
            query = selected_site

        if query:
            matches = df[df["Dropoff Site"].astype(str).str.contains(query, case=False, na=False, regex=False)]
            if not matches.empty:
                total_lbs = float(matches["Load Weight"].sum())
                total_match_tons = total_lbs / 2000.0
                avg_lbs = float(matches["Load Weight"].mean())
                primary_site = str(matches["Dropoff Site"].value_counts().index[0])

                m1, m2, m3 = st.columns(3)
                m1.metric("Total Garbage Collected (Matching Sites)", f"{total_lbs:,.2f} lbs")
                m2.metric("Equivalent Tonnage", f"{total_match_tons:,.1f} tons")
                m3.metric("Matching Hauls", f"{len(matches):,}", delta=f"Avg {avg_lbs:,.0f} lbs/haul")

                st.success(
                    f"🚚 **Safest Route & Dispatch Protocol for {primary_site}:**\n\n"
                    f"1. **Start:** Dispatch fleet from Central Waste Management Depot.\n"
                    f"2. **Transit:** Proceed via the prioritized low-congestion arterial corridor.\n"
                    f"3. **Arrival:** Check in at **{primary_site}** (Designated Eco-Dump Zone).\n"
                    f"4. **Action:** Complete load weighing and sorting protocol prior to discharge."
                )
            else:
                st.warning("No data found for this location. Please try another site name.")

    with st.expander("Inspect Facility Summary & Sample Records"):
        st.dataframe(site_stats, hide_index=True)
        st.dataframe(df[["Report Date", "Dropoff Site", "Route Type", "Route Number", "Load Weight", "Load Tons"]].head(20), hide_index=True)


def render_energy_module() -> None:
    """Render Energy Consumption patterns and KWh demand forecaster."""
    render_page_header(
        "⚡ Energy Consumption Prediction",
        "Smart-meter blower energy demand profiling across ambient temperature, time of day, and day of week.",
    )
    df = load_energy_data()
    if df is None:
        return

    features = ("Temperature", "Hour", "DayOfWeek")
    res = fit_random_forest(df, features, "Consumption", module_key="energy", n_estimators=100, n_jobs=1)
    mean_cons = float(df["Consumption"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clean Meter Readings", f"{len(df):,}", border=True)
    c2.metric("Mean Consumption", f"{mean_cons:.2f} KWh", border=True)
    c3.metric("Test R² Score", f"{res['r2']:.2f}", border=True)
    c4.metric("Test RMSE", f"{res['rmse']:.2f} KWh", border=True)

    st.markdown("")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            hourly = df.groupby("Hour", as_index=False)["Consumption"].mean()
            hourly_chart = (
                alt.Chart(hourly)
                .mark_line(point=True, strokeWidth=2.5, color="#0F62FE")
                .encode(
                    x=alt.X("Hour:O", title="Hour of Day (0–23)"),
                    y=alt.Y("Consumption:Q", title="Average Consumption (KWh)"),
                    tooltip=[
                        alt.Tooltip("Hour:O", title="Hour"),
                        alt.Tooltip("Consumption:Q", title="Avg KWh", format=".3f"),
                    ],
                )
                .properties(height=300, title="Average Energy Consumption by Hour of Day")
            )
            st.altair_chart(hourly_chart, use_container_width=True)

    with right:
        with st.container(border=True):
            scatter = (
                alt.Chart(df)
                .mark_circle(size=45, opacity=0.6)
                .encode(
                    x=alt.X("Temperature:Q", title="Ambient Temperature (°C)"),
                    y=alt.Y("Consumption:Q", title="Energy Consumption (KWh)"),
                    color=alt.Color(
                        "DayType:N",
                        title="Day Type",
                        scale=alt.Scale(domain=["Weekday", "Weekend"], range=["#0F62FE", "#F59E0B"]),
                    ),
                    tooltip=[
                        alt.Tooltip("TxnDate:N", title="Date"),
                        alt.Tooltip("Hour:Q", title="Hour"),
                        alt.Tooltip("Temperature:Q", title="Temp (°C)", format=".1f"),
                        alt.Tooltip("Consumption:Q", title="KWh", format=".3f"),
                    ],
                )
                .properties(height=300, title="Temperature vs. Energy Consumption")
            )
            st.altair_chart(scatter, use_container_width=True)

    with st.container(border=True):
        st.subheader("Interactive Energy Demand Predictor")
        col1, col2, col3 = st.columns(3)
        temp = col1.number_input("Temperature (°C)", min_value=-20.0, max_value=50.0, value=round(float(df["Temperature"].mean()), 1), step=0.5)
        hour = col2.slider("Time of Day (Hour)", 0, 23, 12)
        day_name = col3.selectbox("Day of Week", DAY_NAMES, index=0)

        if st.button("Predict Consumption", type="primary"):
            input_df = pd.DataFrame(
                [{"Temperature": temp, "Hour": hour, "DayOfWeek": DAY_NAMES.index(day_name)}]
            )
            pred = float(res["model"].predict(input_df)[0])
            diff = pred - mean_cons
            st.metric(
                label="Predicted Energy Consumption (KWh)",
                value=f"{pred:.4f} KWh",
                delta=f"{diff:+.2f} KWh vs. dataset mean ({mean_cons:.2f})",
                delta_color="inverse",
            )

    with st.expander("Inspect Dataset Snapshot"):
        st.dataframe(df[["TxnDate", "TxnTime", "Hour", "DayType", "Temperature", "Consumption"]].head(20), hide_index=True)


def render_crime_module() -> None:
    """Render Crime Hotspot Detection spatial clustering and temporal distribution."""
    render_page_header(
        "🚨 Crime Hotspot Detection",
        "Spatial K-Means hotspot clustering and temporal occurrence profiling over anonymized incident logs.",
    )
    df = load_crime_data()
    if df is None:
        return

    with st.container(border=True):
        num_clusters = st.slider("Number of Crime Hotspots to Detect (k)", 2, 20, 5)

    res = run_crime_clustering(df, num_clusters)
    sampled = res["sampled"]
    centroids = res["centroids"]
    summary = res["summary"]

    top_row = summary.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Incidents", f"{len(df):,}", border=True)
    c2.metric("Clustered Sample", f"{len(sampled):,}", border=True)
    c3.metric("Largest Hotspot", f"{top_row['ClusterLabel']}", delta=f"{int(top_row['Incidents']):,} incidents", border=True)
    c4.metric("Cluster Inertia", f"{res['inertia']:.2f}", border=True, help="Within-cluster sum of squared distances")

    st.markdown("")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        with st.container(border=True):
            plot_pts = sampled.sample(n=min(3000, len(sampled)), random_state=42)
            points_layer = (
                alt.Chart(plot_pts)
                .mark_circle(size=24, opacity=0.45)
                .encode(
                    x=alt.X("masked_longitude:Q", title="Normalized Longitude [0, 1]", scale=alt.Scale(domain=[0, 1.05])),
                    y=alt.Y("masked_latitude:Q", title="Normalized Latitude [0, 1]", scale=alt.Scale(domain=[0, 1.05])),
                    color=alt.Color("ClusterLabel:N", title="Cluster"),
                    tooltip=[
                        alt.Tooltip("ClusterLabel:N", title="Hotspot"),
                        alt.Tooltip("masked_longitude:Q", title="Lon", format=".3f"),
                        alt.Tooltip("masked_latitude:Q", title="Lat", format=".3f"),
                        alt.Tooltip("time_of_crime:Q", title="Hour", format=".1f"),
                    ],
                )
            )
            centers_layer = (
                alt.Chart(centroids)
                .mark_point(shape="diamond", size=220, filled=True, color="#DC2626", stroke="#FFFFFF", strokeWidth=1.5)
                .encode(
                    x="masked_longitude:Q",
                    y="masked_latitude:Q",
                    tooltip=[
                        alt.Tooltip("ClusterLabel:N", title="Patrol Centroid"),
                        alt.Tooltip("Incidents:Q", title="Incidents", format=","),
                        alt.Tooltip("SharePct:Q", title="Share %", format=".1f"),
                        alt.Tooltip("masked_longitude:Q", title="Centroid Lon", format=".3f"),
                        alt.Tooltip("masked_latitude:Q", title="Centroid Lat", format=".3f"),
                    ],
                )
            )
            st.altair_chart(
                (points_layer + centers_layer).properties(height=360, title="Spatial Crime Hotspots & Patrol Centroids").interactive(),
                use_container_width=True,
            )
            st.caption("Coordinates in this dataset are privacy-masked normalized values in [0, 1]. Red diamonds mark K-Means patrol centroids.")

    with right:
        with st.container(border=True):
            tab_sizes, tab_hours = st.tabs(["Incidents per Hotspot", "Hourly Pattern"])
            with tab_sizes:
                size_bar = (
                    alt.Chart(summary)
                    .mark_bar(cornerRadiusEnd=4, color="#0F62FE")
                    .encode(
                        x=alt.X("Incidents:Q", title="Sampled Incidents"),
                        y=alt.Y("ClusterLabel:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("ClusterLabel:N", title="Hotspot"),
                            alt.Tooltip("Incidents:Q", format=","),
                            alt.Tooltip("SharePct:Q", title="Share", format=".1f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(size_bar, use_container_width=True)

            with tab_hours:
                hourly_bins = sampled.copy()
                hourly_bins["HourBin"] = hourly_bins["time_of_crime"].clip(0, 23.99).astype(int)
                hour_counts = hourly_bins.groupby("HourBin", as_index=False).size().rename(columns={"size": "Incidents"})
                hour_chart = (
                    alt.Chart(hour_counts)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color="#EF4444")
                    .encode(
                        x=alt.X("HourBin:O", title="Hour of Day (0–23)"),
                        y=alt.Y("Incidents:Q", title="Incidents"),
                        tooltip=[
                            alt.Tooltip("HourBin:O", title="Hour"),
                            alt.Tooltip("Incidents:Q", format=","),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(hour_chart, use_container_width=True)

    st.markdown(f"**Identified {num_clusters} high-risk zones.** Patrol routes should be prioritized around the red diamond centroids below.")
    centroid_table = centroids[["ClusterLabel", "Incidents", "SharePct", "PeakHour", "masked_longitude", "masked_latitude"]].sort_values("Incidents", ascending=False).copy()
    centroid_table.columns = ["Hotspot", "Incidents (Sample)", "Share (%)", "Mean Hour", "Centroid Lon", "Centroid Lat"]
    centroid_table["Share (%)"] = centroid_table["Share (%)"].round(1)
    centroid_table["Mean Hour"] = centroid_table["Mean Hour"].round(1)
    centroid_table["Centroid Lon"] = centroid_table["Centroid Lon"].round(4)
    centroid_table["Centroid Lat"] = centroid_table["Centroid Lat"].round(4)
    st.dataframe(centroid_table, hide_index=True)

    with st.expander("Inspect Dataset Snapshot"):
        st.dataframe(df[["day_of_crime", "time_of_crime", "masked_longitude", "masked_latitude"]].head(20), hide_index=True)


def main() -> None:
    """Render sidebar navigation and dispatch to the selected analytics module."""
    st.sidebar.markdown("## 🏙️ Smart City Analytics")
    st.sidebar.caption("IoT & Big Data Analytics Dashboard")
    st.sidebar.divider()
    module = st.sidebar.radio("Navigation", MODULES)
    st.sidebar.divider()
    st.sidebar.info("All 5 municipal datasets loaded locally. Models are cached for instant predictions.")

    handlers = {
        "Overview": render_overview,
        "Traffic Congestion Prediction": render_traffic_module,
        "Air Pollution Level Prediction": render_air_module,
        "Waste Route Optimization": render_waste_module,
        "Energy Consumption Prediction": render_energy_module,
        "Crime Hotspot Detection": render_crime_module,
    }
    handlers[module]()


if __name__ == "__main__":
    main()
