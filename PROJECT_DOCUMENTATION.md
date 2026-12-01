# Smart City Analytics System (IoT & Big Data Analytics) — Technical Documentation

This document explains **how each feature works**, **what tools and libraries implement it**, and **the underlying data science and engineering logic** in [`app.py`](app.py), designed for academic review and faculty viva presentations.

---

## 1. System Architecture & Tech Stack

### High-Level Architecture

```mermaid
flowchart LR
    CSV["CSV Datasets (data/)"] --> Loader["Cached Data Loaders (@st.cache_data)"]
    Loader --> Prep["Preprocessing & Feature Engineering (Pandas / NumPy)"]
    Prep --> ML["ML Models & Analytics (Scikit-Learn / Pandas)"]
    ML --> Viz["Visualizations & Metrics (Matplotlib / Seaborn / Streamlit)"]
    UI["Streamlit Sidebar & Inputs"] --> Prep
    UI --> ML
```

### Technology Stack Used in `app.py`

| Layer | Library / Tool | Purpose in Implementation |
| :--- | :--- | :--- |
| **Web Dashboard & UI** | `streamlit` (`1.50.0`) | Builds the interactive web interface, sidebar navigation, forms/sliders/buttons, metric cards, interactive map (`st.map`), and `@st.cache_data` caching. |
| **Data Processing** | `pandas` (`2.3.3`), `numpy` (`2.0.2`) | CSV ingestion, missing-value cleanup, datetime parsing, type coercion, random sampling, grouping, and substring filtering. |
| **Machine Learning** | `scikit-learn` (`1.6.1`) | Train/test splitting (`train_test_split`), supervised regression (`RandomForestRegressor`), unsupervised clustering (`KMeans`), and evaluation (`r2_score`). |
| **Visualization** | `matplotlib` (`3.9.4`), `seaborn` (`0.13.2`) | Generates horizontal bar charts for waste dropoff analysis and cluster scatter plots with centroid markers for crime hotspots. |
| **Runtime Environment** | Python `3.12.13` + `.venv` | Isolated virtual environment matching pinned binary dependencies in `requirements.txt`. |

> **Note on imports & requirements:** `app.py` also imports `RandomForestClassifier`, `LabelEncoder`, and `mean_squared_error` (available for future classification/error-metric extensions), while the active pipeline uses `RandomForestRegressor`, `KMeans`, `train_test_split`, and `r2_score`. `requirements.txt` additionally includes supporting/environment packages (such as `pydeck`, `altair`, `pyarrow`, `folium`, `streamlit-folium`, `psycopg2-binary`) used internally by Streamlit or bundled in the original freeze.

---

## 2. Core Application Mechanics (`app.py`)

### 2.1 Execution & Caching Logic (`@st.cache_data`)
- **How Streamlit works:** Every time a user interacts with any widget (changing a module, moving a slider, clicking a button, typing in a text box), Streamlit re-executes `app.py` from top to bottom.
- **Why caching is critical:** Datasets like `Daily-Waste-Collection-Austin.csv` (~25.8 MB, 229,365 rows) and `Metro_Interstate_Traffic_Volume.csv` (~2.9 MB, 48,204 rows) would be slow to reload from disk on every click.
- **Implementation:** All five loader functions (`load_traffic_data`, `load_air_data`, `load_waste_data`, `load_energy_data`, `load_crime_data`) are decorated with `@st.cache_data`. On first call, the processed DataFrame is serialized and stored in memory; subsequent calls return the cached copy immediately.

### 2.2 Path Resolution & Validation
- `DATA_DIR` is resolved dynamically relative to `app.py` using `os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")`, ensuring the app runs regardless of the working directory from which `streamlit run` is invoked.
- Each loader calls `check_file(path)` (`os.path.exists(path)`) before reading the CSV and displays a `st.error(...)` banner if a dataset is missing rather than crashing with an unhandled `FileNotFoundError`.

### 2.3 Navigation Structure
- `st.set_page_config(page_title="Smart City Analytics", layout="wide")` configures a wide dashboard layout.
- `st.sidebar.radio("Select a module:", ...)` routes execution across **6 views**:
  1. `Overview`
  2. `Traffic Congestion Prediction`
  3. `Air Pollution Level Prediction`
  4. `Waste Route Optimization`
  5. `Energy Consumption Prediction`
  6. `Crime Hotspot Detection`

---

## 3. Dataset Summary

| Module | CSV File | Raw Shape | Cleaned / Used Shape | Target / Output |
| :--- | :--- | :--- | :--- | :--- |
| Traffic Congestion | `data/Metro_Interstate_Traffic_Volume.csv` | `48,204 × 9` | `48,204` rows (`38,563` train / `9,641` test) | `traffic_volume` (vehicles) |
| Air Pollution (AQI) | `data/air_data.csv` | `500 × 10` | `401` rows after `dropna()` (`320` train / `81` test) | `AQI` |
| Waste Optimization | `data/Daily-Waste-Collection-Austin.csv` | `229,365 × 8` | `22,936` (10% sample) → `22,933` valid rows | Top Dropoff Sites & Load Weight (lbs) |
| Energy Consumption | `data/KwhConsumptionBlower78_1.csv` | `1,228 × 5` | `1,182` rows after time parsing & `dropna()` (`945` train / `237` test) | `Consumption` (KWh) |
| Crime Hotspots | `data/crime_prediction_dataset.csv` | `45,601 × 5` | `10,000` sampled coordinates | Spatial cluster assignments & centroids |

---

## 4. Feature-by-Feature Explanation

### Feature 0: Overview
- **What it does:** Serves as the landing page (`module == "Overview"`), summarizing the five analytical modules so stakeholders can quickly understand what each dashboard view solves before selecting one from the sidebar.
- **Implementation:** Static Markdown rendered via `st.markdown(...)`.

---

### Feature 1: Traffic Congestion Prediction (`app.py` lines 91–122)

#### How It Works
1. Loads `Metro_Interstate_Traffic_Volume.csv` (`48,204` hourly records) via `load_traffic_data()` and shows the first 5 rows (`df.head()`).
2. Selects four meteorological input features:
   - `temp`: Temperature in Kelvin (`K`)
   - `rain_1h`: Rainfall in the last hour (`mm`)
   - `snow_1h`: Snowfall in the last hour (`mm`)
   - `clouds_all`: Cloud cover percentage (`0–100%`)
3. Replaces any missing feature values with `0` (`df[features].fillna(0)`).
4. Splits data into **80% training (`38,563` rows)** and **20% testing (`9,641` rows)** using `train_test_split(..., test_size=0.2, random_state=42)`.
5. Trains a `RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)` on `(X_train, y_train)` to predict `traffic_volume`.
6. Evaluates generalization on `X_test` using `r2_score` and displays the test $R^2$ score.
7. Provides 4 interactive controls (`st.number_input` for temperature, rain, snow; `st.slider` for cloud %) and predicts integer vehicle volume when the user clicks **"Predict Traffic"**.

#### Logic Behind Implementation
- **Why Random Forest Regression?** Traffic flow vs. weather is non-linear (e.g., extreme cold or heavy rain impacts commuters differently than mild weather). Random Forest builds 50 independent decision trees on bootstrap samples (bagging) and averages their continuous predictions:
  $$\hat{y}(x) = \frac{1}{B} \sum_{b=1}^{B} T_b(x), \quad B = 50$$
  Each tree splits nodes to minimize Mean Squared Error (MSE), capturing threshold effects and feature interactions without requiring manual feature scaling.
- **Parallel Execution (`n_jobs=-1`):** Distributes tree construction across all available CPU cores for faster training on 38k+ rows.
- **Observed Performance & Technical Limitation (Important for Viva):**
  - Observed Test $R^2 = -0.01$ (`-0.0102`), RMSE $= 1,998.49$ vehicles.
  - **Why is $R^2$ slightly negative?** Weather alone cannot distinguish **rush hour (8 AM / 5 PM)** from **3 AM**, or **weekdays** from **weekends/holidays**. Although `date_time` and `holiday` columns exist in the CSV, they are not included in `features`. Adding extracted `hour`, `day_of_week`, and `is_holiday` features would substantially improve accuracy—a key real-world takeaway about feature selection.

---

### Feature 2: Air Pollution Level Prediction (`app.py` lines 124–153)

#### How It Works
1. Loads `air_data.csv` (`500` records) and drops rows containing missing values (`df.dropna()`), yielding `401` complete rows.
2. Uses 9 environmental and sensor features to predict `AQI` (Air Quality Index):
   - Emission/activity drivers: `TrafficVolume`, `IndustrialOutput`
   - Meteorological factors: `WindSpeed`, `Temperature`, `Humidity`
   - Pollutant sensors: `PM2.5`, `PM10`, `NO2`, `CO`
3. Splits into **80% training (`320` rows)** and **20% testing (`81` rows)** (`random_state=42`).
4. Trains `RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)` and reports Test $R^2$.
5. Dynamically renders 9 `st.number_input` fields arranged in a 3-column grid (`cols[i % 3]`), pre-populated with each feature's dataset mean (`float(X[f].mean())`).
6. On **"Predict AQI"**, computes and displays the predicted AQI to 2 decimal places (`st.metric`).

#### Logic Behind Implementation
- **Multi-Sensor Fusion:** Combines physical pollutant measurements (`PM2.5`, `PM10`, `NO2`, `CO`) with dispersion factors (`WindSpeed`, `Temperature`, `Humidity`) and urban activity proxies (`TrafficVolume`, `IndustrialOutput`).
- **Why Random Forest works well here:** Standard AQI formulas use piecewise-linear breakpoints across dominant pollutants (`max` over pollutant sub-indices). Decision tree ensembles naturally approximate piecewise thresholds and non-linear interactions (e.g., high industrial output + low wind speed trapping particulates).
- **Observed Performance:**
  - Observed Test $R^2 = 0.99$ (`0.9917`), RMSE $= 9.48$ AQI units—demonstrating high predictive fidelity because the underlying pollutant concentrations directly determine AQI.

---

### Feature 3: Waste Route Optimization (`app.py` lines 155–198)

#### How It Works
1. Loads `Daily-Waste-Collection-Austin.csv` using `df.sample(frac=0.1, random_state=42)`:
   - Raw dataset has `229,365` rows; taking a deterministic 10% sample (`22,936` rows) prevents memory overhead and keeps chart rendering responsive.
2. Cleans load weights with `pd.to_numeric(df['Load Weight'], errors='coerce')` (converting invalid non-numeric entries to `NaN`) and drops rows missing `Load Weight` or `Dropoff Site`, leaving `22,933` valid records across `6` distinct dropoff sites.
3. Aggregates total collected waste weight per facility:
   `df_clean.groupby('Dropoff Site')['Load Weight'].sum().sort_values(ascending=False).head(10)`
4. Plots a horizontal Seaborn bar chart (`sns.barplot(..., palette='viridis')`) ranking the top dropoff sites by cumulative load weight.
5. Provides a live search input (`st.text_input`) where operators enter a site/area keyword:
   - Performs case-insensitive substring matching (`str.contains(search_site, case=False, na=False)`).
   - If matched (e.g., searching `"TDS"` yields `389,440,524.00 lbs` across matching TDS facilities), displays total weight via `st.metric` and presents a structured dispatch/dumping protocol for the top matching site.
   - If unmatched, renders a `st.warning` alert.

#### Logic Behind Implementation
- **Big Data Aggregation & Sampling:** Demonstrates how large municipal logs (`229k+` events) can be summarized using split-apply-combine (`groupby` + `sum`) and representative random sampling (`random_state=42` for reproducibility) to identify heavy-load bottlenecks (`TDS LANDFILL` accounts for ~388.2M lbs in the 10% sample alone).
- **Design Note (Descriptive vs. Algorithmic Routing):** This module performs **demand-prioritized analytical ranking and rule-based dispatch guidance** rather than a graph shortest-path / Vehicle Routing Problem (VRP) solver. In production, these high-demand site totals would feed into a geospatial routing engine (e.g., OSRM or OR-Tools) to assign truck capacities dynamically.

---

### Feature 4: Energy Consumption Prediction (`app.py` lines 200–228)

#### How It Works
1. Loads `KwhConsumptionBlower78_1.csv` (`1,228` IoT smart-meter readings from an industrial blower).
2. **Feature Engineering (`load_energy_data()`):**
   - Parses `TxnTime` strings (`HH:MM:SS`) with `pd.to_datetime(..., format='%H:%M:%S', errors='coerce')`.
   - Extracts integer hour of day (`df['Hour'] = df['TxnTime'].dt.hour`, `0–23`).
   - Drops malformed/missing rows (`dropna(subset=['TxnTime', 'Temperature', 'Consumption'])`), keeping `1,182` clean records.
3. Uses `['Temperature', 'Hour']` as inputs and `Consumption` (KWh) as the target.
4. Splits 80/20 (`945` train / `237` test, `random_state=42`) and trains `RandomForestRegressor(n_estimators=50, random_state=42)`.
5. Lets the user adjust `Temperature (°C)` and `Time of Day (Hour)` (`0–23` slider) and click **"Predict Consumption"** to forecast energy demand in KWh (`4` decimal places).

#### Logic Behind Implementation
- **Temporal Feature Extraction:** Raw timestamps (`16:55:52`) cannot be consumed directly by tree models. Extracting `Hour` converts time strings into an ordinal feature capturing diurnal operational cycles (shift changes, daytime vs. nighttime ambient conditions).
- **Observed Performance & Technical Limitation:**
  - Observed Test $R^2 = 0.04$ (`0.0436`), RMSE $= 3.9378$ KWh.
  - **Why is $R^2$ low?** Industrial blower electricity usage is heavily governed by **operational duty cycle, batch/process load, day of week (`TxnDate`), and previous-hour consumption (autocorrelation)** rather than temperature and hour alone. `TxnDate` is present in the CSV and could be leveraged to extract weekday/seasonality or time-series lag features in future iterations.

---

### Feature 5: Crime Hotspot Detection (`app.py` lines 230–264)

#### How It Works
1. Loads `crime_prediction_dataset.csv` (`45,601` incident records).
2. Extracts `['masked_longitude', 'masked_latitude']` and drops missing coordinates (`45,601` valid rows).
3. Takes up to `10,000` points (`coords.sample(n=min(10000, len(coords)), random_state=42)`) to keep clustering and map rendering smooth.
4. Lets the user choose $k$ (`num_clusters`, slider from `2` to `20`, default `5`).
5. Runs unsupervised **K-Means clustering**:
   `KMeans(n_clusters=num_clusters, random_state=42, n_init='auto')`
6. Assigns each sampled incident to a cluster (`df_sampled['Cluster'] = kmeans.labels_`) and extracts cluster centroids (`kmeans.cluster_centers_`).
7. Renders two visualizations:
   - **Cluster Scatter Plot (`Matplotlib` + `Seaborn`):** Colors incidents by cluster (`palette='tab10'`) and overlays red `'X'` markers (`s=200`) at centroid locations representing patrol hotspot centers.
   - **Interactive Map (`st.map`):** Renames `masked_latitude` → `latitude` and `masked_longitude` → `longitude` so Streamlit's Deck.gl map component plots spatial density interactively.

#### Logic Behind Implementation
- **Unsupervised Learning (No Target Labels Needed):** Unlike the regression modules, hotspot detection has no predefined "hotspot" label. K-Means partitions spatial coordinates into $k$ Voronoi regions by minimizing **within-cluster sum of squared Euclidean distances (inertia)**:
  $$\min_{\{C_1, \dots, C_k\}} \sum_{j=1}^{k} \sum_{x \in C_j} \| x - \mu_j \|_2^2$$
  At default $k = 5$, observed inertia is `106.6614`.
- **Initialization (`n_init='auto'`):** Uses Scikit-Learn's `k-means++` smart centroid initialization to avoid poor local minima and converge faster.
- **Privacy-Preserving Coordinate Masking (Important Observation):** In `crime_prediction_dataset.csv`, `masked_longitude` and `masked_latitude` are normalized/anonymized values in `[0, 1]` (e.g., `(0.4389, 0.4593)`). Consequently, `st.map` plots them near `(0°, 0°)` rather than real street coordinates. In a real municipal deployment, unmasked GPS coordinates or an inverse projection would align hotspots directly with city neighborhoods, and `day_of_crime` / `time_of_crime` (already in the dataset) could enable spatio-temporal patrol scheduling.

---

## 5. Faculty Viva Quick-Reference Q&A

| Likely Faculty Question | Concise Technical Answer |
| :--- | :--- |
| **How does this relate to IoT and Big Data Analytics (BDA)?** | It ingests multi-domain urban telemetry—air quality sensors (`PM2.5`, `NO2`, `CO`), industrial smart meters (`KwhConsumptionBlower78_1`), traffic counters, municipal fleet logs (`229k+` rows), and geospatial incident logs (`45k+` rows)—and applies scalable preprocessing, sampling, supervised ML, and unsupervised clustering in one unified decision dashboard. |
| **Why did you use Random Forest instead of Linear Regression?** | Sensor and urban data exhibit non-linear thresholds and variable interactions (e.g., wind dispersion vs. pollutant buildup). Random Forest handles non-linearity, mixed feature scales (Kelvin vs. percentages vs. ppm), and outliers without requiring normalization. |
| **Why are the Traffic ($R^2 = -0.01$) and Energy ($R^2 = 0.04$) scores low while Air Quality is $0.99$?** | Air Quality has direct physical predictors (`PM2.5`, `PM10`, `NO2`, `CO`) that define AQI. Traffic and Blower Energy only use weather/hour features in the current script; omitting `date_time` rush-hour/weekday signals (Traffic) and `TxnDate`/operational load/lags (Energy) limits variance explained. |
| **Why use `df.sample(...)` in Waste and Crime modules?** | Downsampling `229,365` waste rows to `10%` (`22,936`) and `45,601` crime coordinates to `10,000` with fixed `random_state=42` keeps memory usage low and UI rendering sub-second while preserving distributional fidelity. |
| **Why does K-Means use `random_state=42` and `n_init='auto'`?** | `random_state=42` guarantees reproducible hotspot clusters across reruns, and `n_init='auto'` defaults to `k-means++` initialization for stable convergence. |
| **What future improvements can be added?** | (1) Extract `hour`, `dayofweek`, and `holiday` encoding for Traffic; (2) add `TxnDate` calendar + lag features for Energy; (3) cache trained models with `@st.cache_resource` so models aren't retrained on button clicks; (4) pass DataFrames (with column names) to `model.predict()` to avoid Scikit-Learn feature-name warnings; (5) add real VRP/shortest-path routing (e.g., OSRM/OR-Tools) for Waste Management. |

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
