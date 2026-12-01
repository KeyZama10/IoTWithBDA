# Smart City Analytics System (IoT & Big Data Analytics) — Technical Documentation

This document explains **how each feature works**, **what tools and libraries implement it**, and **the underlying data science and engineering logic** in [`app.py`](app.py) and [`.streamlit/config.toml`](.streamlit/config.toml), structured for academic review and faculty viva presentations.

---

## 1. System Architecture & Tech Stack

### High-Level Architecture

```mermaid
flowchart LR
    CSV["CSV Datasets (data/)"] --> Loader["Cached Data Loaders (@st.cache_data)"]
    Loader --> Prep["Preprocessing & Feature Engineering (Pandas / NumPy)"]
    Prep --> Models["Cached ML Models (@st.cache_resource) & Clustering"]
    Models --> Viz["Interactive Altair Charts & KPI Cards"]
    UI["Streamlit Sidebar & Inputs (.streamlit/config.toml)"] --> Prep
    UI --> Models
```

### Technology Stack Used in `app.py`

| Layer | Library / Tool | Purpose in Implementation |
| :--- | :--- | :--- |
| **Web Dashboard & Theme** | `streamlit` (`1.50.0`) + `.streamlit/config.toml` | Light theme (`#0F62FE` primary, `#F8FAFC` background), wide layout, bordered KPI metric cards (`st.metric(..., border=True)`), sidebar radio navigation, tabs, and dataset expanders. |
| **Data Processing** | `pandas` (`2.3.3`), `numpy` (`2.0.2`) | CSV ingestion, anomaly filtering, datetime parsing (`Hour`, `DayOfWeek`, `Year`), numeric coercion, deterministic sampling, grouping, and keyword filtering. |
| **Machine Learning** | `scikit-learn` (`1.6.1`) | Train/test splitting (`train_test_split`), supervised regression (`RandomForestRegressor`), unsupervised clustering (`KMeans`), and evaluation (`r2_score`, `root_mean_squared_error`). |
| **Interactive Visualization** | `altair` (`5.5.0`) | Vega-Lite interactive line, area, bar, scatter, and multi-layer centroid charts with hover tooltips and responsive sizing (`use_container_width=True`). |
| **Runtime Environment** | Python `3.12.13` + `.venv` | Isolated virtual environment matching pinned binary dependencies in `requirements.txt`. |

> **Note on `requirements.txt`:** Additional libraries in `requirements.txt` (`matplotlib`, `seaborn`, `pydeck`, `pyarrow`, `folium`, `streamlit-folium`, `psycopg2-binary`) come from Streamlit's transitive/environment freeze; the upgraded frontend renders all charts natively with `altair` (`5.5.0`) for crisp interactive tooltips and zero Matplotlib font-cache overhead.

---

## 2. Core Application Mechanics (`app.py`)

### 2.1 Two-Level Caching (`@st.cache_data` & `@st.cache_resource`)
- **Why caching matters in Streamlit:** Every widget change (clicking a button, moving a slider, typing a search query) triggers a full top-to-bottom rerun of `app.py`.
- **`@st.cache_data` (Data & Clustering Outputs):** All five dataset loaders (`load_traffic_data`, `load_air_data`, `load_waste_data`, `load_energy_data`, `load_crime_data`) and `run_crime_clustering` cache transformed DataFrames so CSV files (such as the 25.8 MB Austin waste dataset) are read and cleaned once.
- **`@st.cache_resource` (Trained ML Models):** The shared helper `fit_random_forest(...)` trains and caches each Random Forest model in memory keyed by `module_key`, making interactive predictions instantaneous without retraining on every button click.

### 2.2 Path Resolution, Defensive Checks & Warning-Free Inference
- `DATA_DIR` resolves relative to `os.path.abspath(__file__)`, ensuring the app runs from any working directory.
- `check_file(path)` checks `os.path.exists(path)` and renders a clean `st.error(...)` banner if a file is missing.
- All prediction calls pass a named `pd.DataFrame` matching the training columns so `scikit-learn` runs with zero feature-name warnings.
- `alt.data_transformers.disable_max_rows()` avoids Vega-Lite's 5,000-row cap while spatial scatter plots subsample to 3,000 points for smooth browser rendering.

### 2.3 Navigation Structure
`main()` dispatches across **6 modules** via `st.sidebar.radio("Navigation", MODULES)`:
1. `Overview`
2. `Traffic Congestion Prediction`
3. `Air Pollution Level Prediction`
4. `Waste Route Optimization`
5. `Energy Consumption Prediction`
6. `Crime Hotspot Detection`

---

## 3. Dataset Summary (`118,311` Active Records Analyzed)

| Module | CSV File | Raw Shape | Cleaned / Sampled Records | Model / Analytics Output |
| :--- | :--- | :--- | :--- | :--- |
| Traffic Congestion | `data/Metro_Interstate_Traffic_Volume.csv` | `48,204 × 9` | `48,194` (`38,555` train / `9,639` test) | `traffic_volume` (`R² = 0.9447`, `RMSE = 468.16`) |
| Air Pollution (AQI) | `data/air_data.csv` | `500 × 10` | `401` (`320` train / `81` test) | `AQI` (`R² = 0.9917`, `RMSE = 9.48`) |
| Waste Optimization | `data/Daily-Waste-Collection-Austin.csv` | `229,365 × 8` | `22,933` (from 10% sample `22,936`) | Facility Tonnage (`194,862.4` tons) & Yearly Trend |
| Energy Consumption | `data/KwhConsumptionBlower78_1.csv` | `1,228 × 5` | `1,182` (`945` train / `237` test) | `Consumption` (`R² = 0.2443`, `RMSE = 3.50`) |
| Crime Hotspots | `data/crime_prediction_dataset.csv` | `45,601 × 5` | `45,601` valid → `10,000` clustered | K-Means Centroids & Hourly Crime Curve |

---

## 4. Feature-by-Feature Explanation

### Feature 0: Overview (`render_overview`)
- **How It Works:** Aggregates live record counts across all 5 loaders (`118,311` active records), renders 4 top-level KPI cards, plots a horizontal Altair bar chart comparing dataset scale per domain, displays a **Module & Model Directory** table, and shows capability cards for each module.
- **Logic:** Gives stakeholders an immediate operational summary of data coverage, active models (`3` Random Forest Regressors + `1` K-Means Clusterer), and system readiness before drilling down.

---

### Feature 1: Traffic Congestion Prediction (`render_traffic_module`)

#### How It Works
1. `load_traffic_data()` reads `Metro_Interstate_Traffic_Volume.csv`, parses `date_time` (`%d-%m-%Y %H:%M`) into `Hour` (`0–23`), `DayOfWeek` (`0–6`), and `DayType` (`Weekday` vs. `Weekend`), and filters out `10` sensor dropout rows where `temp <= 200` Kelvin (`0.0 K`), leaving `48,194` valid records. It also converts Kelvin to Celsius (`TempC = temp - 273.15`) for user-friendly inputs.
2. `fit_random_forest(...)` trains `RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)` on 6 features:
   `('temp', 'rain_1h', 'snow_1h', 'clouds_all', 'Hour', 'DayOfWeek')`.
3. Displays 4 KPIs (`48,194` clean records, `3,260 veh` average hourly volume, `Test R² = 0.94`, `Test RMSE = 468 veh`).
4. Renders two interactive Altair charts:
   - **Average Hourly Congestion Profile (`Weekday` vs. `Weekend`):** Shows rush-hour commuter peaks on weekdays versus single midday peaks on weekends.
   - **Model Feature Importance:** Visualizes how `Hour` and `DayOfWeek` dominate weather features.
5. Provides an interactive predictor (`Temperature (°C)`, `Hour of Day`, `Day of Week`, `Cloud Cover %`, `Rain 1h`, `Snow 1h`), converting °C to Kelvin internally and classifying output into **Light Flow**, **Moderate Traffic**, **Heavy Congestion**, or **Severe Congestion**.

#### Logic Behind Implementation
- **Why Temporal Feature Engineering Was Critical:** Predicting traffic from weather alone yields near-zero predictive power ($R^2 \approx -0.01$) because weather cannot separate 8 AM rush hour from 3 AM. Extracting `Hour` and `DayOfWeek` from `date_time` lifts test $R^2$ to **`0.9447`** (`RMSE = 468.16` vehicles/hr).
- **Why Random Forest?** Captures sharp non-linear rush-hour spikes and weekday/weekend interactions across 50 bagged decision trees:
  $$\hat{y}(x) = \frac{1}{B} \sum_{b=1}^{B} T_b(x), \quad B = 50$$

---

### Feature 2: Air Pollution Level Prediction (`render_air_module`)

#### How It Works
1. `load_air_data()` reads `air_data.csv` (`500` records) and drops incomplete rows (`dropna()`), keeping `401` clean multi-sensor records.
2. Trains a cached `RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)` (`320` train / `81` test) using 9 features:
   `TrafficVolume`, `IndustrialOutput`, `WindSpeed`, `Temperature`, `Humidity`, `PM2.5`, `PM10`, `NO2`, `CO`.
3. Displays 4 KPIs (`401` clean samples, `225.6` mean AQI, `Test R² = 0.99`, `Test RMSE = 9.48 AQI`).
4. Renders two interactive Altair charts:
   - **Actual vs. Predicted AQI (Test Set):** Scatter plot layered with a dashed $y = x$ reference line illustrating tight alignment around actual AQI.
   - **Model Feature Importance:** Ranks the relative contribution of each pollutant and meteorological variable.
5. Renders a 3-column bounded predictor (`Humidity` capped `0–100%`, non-negative concentrations) and classifies the predicted AQI into standard **EPA Health Categories** (`Good`, `Moderate`, `Unhealthy for Sensitive Groups`, `Unhealthy`, `Very Unhealthy`, `Hazardous`).

#### Logic Behind Implementation
- **Multi-Sensor Fusion & Piecewise Thresholds:** Standard AQI combines pollutant breakpoints (`PM2.5`, `PM10`, `NO2`, `CO`) with atmospheric dispersion (`WindSpeed`, `Temperature`, `Humidity`) and emission drivers (`TrafficVolume`, `IndustrialOutput`). Tree ensembles approximate these non-linear breakpoint rules accurately, achieving **`R² = 0.9917`**.

---

### Feature 3: Waste Route Optimization (`render_waste_module`)

#### How It Works
1. `load_waste_data()` loads a reproducible **10% random sample** (`22,936` of `229,365` rows, `random_state=42`) from `Daily-Waste-Collection-Austin.csv`, coerces `Load Weight` to numeric (`22,933` valid rows), parses `Report Date` into `Year` (`2005–2019`), and converts pounds to US short tons (`Load Tons = Load Weight / 2000.0`).
2. Aggregates facility totals across the `6` dropoff sites (`TotalLbs`, `TotalTons`, `Hauls`) and shows 4 KPIs (`22,933` sampled hauls, `194,862` tons, `6` facilities, and top site share for `TDS LANDFILL`).
3. Renders two interactive Altair charts:
   - **Top Dropoff Sites by Cumulative Load Weight (Short Tons)** with hover tooltips for Tons, lbs, and Haul Count.
   - **Annual Collection Volume Trend (`2005–2019`)** as a gradient area chart.
4. Provides both a **keyword search box** (`str.contains(..., case=False, na=False, regex=False)`) and a **facility dropdown selector**, returning matching `lbs`, equivalent `Tons`, haul count, average load per haul, and a structured dispatch checklist for the top matching site.

#### Logic Behind Implementation
- **Big Data Sampling & Aggregation:** Sampling 10% keeps dashboard latency sub-second while preserving facility volume proportions (`TDS LANDFILL` dominates municipal tonnage). Converting raw `lbs` to Short Tons prevents unreadable scientific notation (`3.88e8`) on chart axes.
- **Descriptive Ranking vs. VRP:** Ranks high-demand facilities and surfaces dispatch guidance; future integration with road-graph solvers (e.g., OR-Tools/OSRM) can build dynamic vehicle routes on top of these demand weights.

---

### Feature 4: Energy Consumption Prediction (`render_energy_module`)

#### How It Works
1. `load_energy_data()` reads `KwhConsumptionBlower78_1.csv` (`1,228` rows), parses `TxnDate` (`%d-%b-%y`) and `TxnTime` (`%H:%M:%S`), derives `Hour`, `DayOfWeek`, and `DayType` (`Weekday` vs. `Weekend`), and drops `46` rows missing `Temperature`, leaving `1,182` clean smart-meter readings (`2022-01-01` to `2022-01-20`).
2. Trains a cached `RandomForestRegressor(n_estimators=100, random_state=42)` on `('Temperature', 'Hour', 'DayOfWeek')` (`945` train / `237` test).
3. Displays 4 KPIs (`1,182` readings, `3.43 KWh` mean consumption, `Test R² = 0.24`, `Test RMSE = 3.50 KWh`).
4. Renders two interactive Altair charts:
   - **Average Energy Consumption by Hour of Day (`0–23h`)** showing diurnal load shifts.
   - **Temperature vs. Energy Consumption** scatter plot colored by `Weekday` vs. `Weekend`.
5. Lets users adjust `Temperature (°C)`, `Hour`, and `Day of Week`, displaying predicted `KWh` alongside the signed delta relative to the `3.43 KWh` dataset mean.

#### Logic Behind Implementation
- **Adding `DayOfWeek` Signal:** Incorporating `DayOfWeek` from `TxnDate` raised test $R^2$ from `0.0436` (hour + temperature only) to **`0.2443`**. Remaining unexplained variance reflects industrial equipment duty cycles and lagged load inertia not present in instantaneous ambient readings alone.

---

### Feature 5: Crime Hotspot Detection (`render_crime_module`)

#### How It Works
1. `load_crime_data()` loads `crime_prediction_dataset.csv` (`45,601` valid records).
2. A slider lets users adjust $k$ (`2` to `20`, default `5`). `run_crime_clustering(...)` samples `10,000` records (`random_state=42`) and runs `KMeans(n_clusters=k, random_state=42, n_init='auto')` over `(masked_longitude, masked_latitude)`.
3. Displays 4 KPIs (`45,601` total incidents, `10,000` clustered sample, Largest Hotspot count, and Cluster Inertia `106.66` at `k = 5`).
4. Renders:
   - **Interactive Spatial Cluster & Patrol Centroid Plot (Altair):** Plots up to `3,000` sampled incidents colored by cluster layered with bold red diamond markers (`Hotspot 1..k`) at K-Means centroids, supporting pan/zoom and hover tooltips.
   - **Two Interactive Tabs:** **Incidents per Hotspot** bar chart and **Hourly Pattern (`0–24h`)** histogram binned from `time_of_crime`.
   - **Patrol Centroid Summary Table:** Hotspot ID, Sampled Incidents, Share (%), Mean Hour of Occurrence, and Normalized Centroid `(Lon, Lat)`.

#### Logic Behind Implementation
- **Unsupervised Spatial Partitioning:** K-Means minimizes within-cluster sum of squared Euclidean distances (inertia):
  $$\min_{\{C_1, \dots, C_k\}} \sum_{j=1}^{k} \sum_{x \in C_j} \| x - \mu_j \|_2^2$$
- **Why Normalized Grid Plotting Replaces a World Map:** Source coordinates (`masked_longitude`, `masked_latitude`) are privacy-anonymized values in `[0, 1]`. Plotting them in normalized `[0, 1]` grid space with interactive zoom and explicit centroid coordinates accurately represents spatial density rather than placing markers at `(0°N, 0°E)` in the Atlantic Ocean.

---

## 5. Faculty Viva Quick-Reference Q&A

| Likely Faculty Question | Concise Technical Answer |
| :--- | :--- |
| **How does this align with IoT and Big Data Analytics (BDA)?** | It unifies heterogeneous urban telemetry—air sensors (`PM2.5`, `NO2`, `CO`), industrial smart meters (`KWh`), hourly highway counters (`48k+`), municipal collection logs (`229k+`), and geospatial incident feeds (`45k+`)—using reproducible sampling, temporal feature extraction, supervised Random Forests, and unsupervised K-Means clustering. |
| **Why did Traffic $R^2$ jump from `-0.01` to `0.94`?** | Weather alone cannot distinguish rush hour from midnight. Parsing `Hour` and `DayOfWeek` from `date_time` and filtering `10` faulty `0 K` sensor readings enabled Random Forest to learn commuter peak patterns (`R² = 0.9447`). |
| **Why are Air Quality ($0.99$) and Energy ($0.24$) different in $R^2$?** | AQI is physically derived from pollutant readings (`PM2.5`, `PM10`, `NO2`, `CO`) included as inputs, whereas industrial blower kWh depends on operational process load/lagged states beyond ambient temperature, hour, and weekday. |
| **Why use `@st.cache_data` and `@st.cache_resource`?** | Streamlit reruns the script on every widget interaction. `@st.cache_data` caches cleaned DataFrames/clusters while `@st.cache_resource` keeps trained Random Forests in memory, eliminating retraining delays and keeping interactions instantaneous. |
| **Why plot Crime hotspots on a normalized `[0, 1]` grid instead of a geographic map?** | The dataset masks coordinates into `[0, 1]` for privacy; rendering them on a geographic tile map places points in the ocean at `(0°, 0°)`, whereas an interactive Altair `[0, 1]` coordinate plot with red centroid diamonds preserves true spatial cluster geometry. |

---

## 6. Local Setup & Running Instructions

```bash
# 1. Create and activate virtual environment (Python 3.12 recommended for pinned wheels)
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit dashboard
streamlit run app.py
```

The application opens locally at `http://localhost:8501`.
