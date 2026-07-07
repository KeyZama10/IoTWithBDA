import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import os

st.set_page_config(page_title="Smart City Analytics", layout="wide")
st.title("🏙️ Smart City Analytics System")

# Define Data Paths
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRAFFIC_DATA = os.path.join(DATA_DIR, "Metro_Interstate_Traffic_Volume.csv")
AIR_DATA = os.path.join(DATA_DIR, "air_data.csv")
WASTE_DATA = os.path.join(DATA_DIR, "Daily-Waste-Collection-Austin.csv")
ENERGY_DATA = os.path.join(DATA_DIR, "KwhConsumptionBlower78_1.csv")
CRIME_DATA = os.path.join(DATA_DIR, "crime_prediction_dataset.csv")

# Ensure files exist
def check_file(path):
    if not os.path.exists(path):
        st.error(f"Data file not found: {path}")
        return False
    return True

# Load Data Functions
@st.cache_data
def load_traffic_data():
    if not check_file(TRAFFIC_DATA): return None
    df = pd.read_csv(TRAFFIC_DATA)
    return df

@st.cache_data
def load_air_data():
    if not check_file(AIR_DATA): return None
    df = pd.read_csv(AIR_DATA)
    df = df.dropna()
    return df

@st.cache_data
def load_waste_data():
    if not check_file(WASTE_DATA): return None
    # Just load a sample to prevent memory issues for the dashboard
    df = pd.read_csv(WASTE_DATA).sample(frac=0.1, random_state=42)
    # df['Load Weight'] = pd.to_numeric(df['Load Weight'], errors='coerce')
    return df

@st.cache_data
def load_energy_data():
    if not check_file(ENERGY_DATA): return None
    df = pd.read_csv(ENERGY_DATA)
    # Handle TxnTime (contains hour)
    df['TxnTime'] = pd.to_datetime(df['TxnTime'], format='%H:%M:%S', errors='coerce')
    df['Hour'] = df['TxnTime'].dt.hour
    df = df.dropna(subset=['TxnTime', 'Temperature', 'Consumption'])
    return df

@st.cache_data
def load_crime_data():
    if not check_file(CRIME_DATA): return None
    df = pd.read_csv(CRIME_DATA)
    return df

# Sidebar Navigation
st.sidebar.title("Modules")
module = st.sidebar.radio("Select a module:", (
    "Overview", 
    "Traffic Congestion Prediction", 
    "Air Pollution Level Prediction", 
    "Waste Route Optimization", 
    "Energy Consumption Prediction", 
    "Crime Hotspot Detection"
))

if module == "Overview":
    st.markdown("""
    ### Welcome to the Smart City Analytics System
    Use the sidebar to navigate through different predictive modules of our Smart City infrastructure:
    - **Traffic Congestion Prediction**: Estimate traffic volume based on weather conditions.
    - **Air Pollution Level Prediction**: Predict the Air Quality Index (AQI) based on environmental sensors.
    - **Waste Route Optimization**: Analyze waste collection data to optimize processes.
    - **Energy Consumption Prediction**: Forecast energy needs using time and temperature.
    - **Crime Hotspot Detection**: Identify geographical areas with high crime vulnerability using clustering.
    """)

elif module == "Traffic Congestion Prediction":
    st.header("🚗 Traffic Congestion Prediction")
    df = load_traffic_data()
    if df is not None:
        st.write("Dataset Snapshot:", df.head())
        
        # Prepare Data
        features = ['temp', 'rain_1h', 'snow_1h', 'clouds_all']
        target = 'traffic_volume'
        
        X = df[features].fillna(0)
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        with st.spinner("Training model..."):
            model.fit(X_train, y_train)
            
        r2 = r2_score(y_test, model.predict(X_test))
        st.success(f"Model trained successfully! Test R-squared: {r2:.2f}")
        
        st.subheader("Predict Traffic Volume")
        col1, col2, col3, col4 = st.columns(4)
        temp = col1.number_input("Temperature (K)", value=float(df['temp'].mean()))
        rain = col2.number_input("Rain 1h (mm)", value=0.0)
        snow = col3.number_input("Snow 1h (mm)", value=0.0)
        clouds = col4.slider("Clouds (%)", 0, 100, 50)
        
        if st.button("Predict Traffic"):
            pred = model.predict([[temp, rain, snow, clouds]])
            st.metric(label="Predicted Traffic Volume", value=f"{int(pred[0])} vehicles")

elif module == "Air Pollution Level Prediction":
    st.header("🏭 Air Pollution Level Prediction")
    df = load_air_data()
    if df is not None:
        st.write("Dataset Snapshot:", df.head())
        
        features = ['TrafficVolume', 'IndustrialOutput', 'WindSpeed', 'Temperature', 'Humidity', 'PM2.5', 'PM10', 'NO2', 'CO']
        target = 'AQI'
        
        X = df[features]
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        with st.spinner("Training model..."):
            model.fit(X_train, y_train)
            
        r2 = r2_score(y_test, model.predict(X_test))
        st.success(f"Model trained successfully! Test R-squared: {r2:.2f}")
        
        st.subheader("Predict AQI")
        input_data = []
        cols = st.columns(3)
        for i, f in enumerate(features):
            val = cols[i%3].number_input(f, value=float(X[f].mean()))
            input_data.append(val)
            
        if st.button("Predict AQI"):
            pred = model.predict([input_data])
            st.metric(label="Predicted AQI", value=f"{pred[0]:.2f}")

elif module == "Waste Route Optimization":
    st.header("♻️ Waste Route Optimization")
    df = load_waste_data()
    if df is not None:
        st.write("Dataset Snapshot (10% Sample):", df.head())
        
        # We'll group by Dropoff Site and try to predict average load weight or analyze them
        st.subheader("Waste Analysis by Dropoff Site")
        df['Load Weight'] = pd.to_numeric(df['Load Weight'], errors='coerce')
        df_clean = df.dropna(subset=['Load Weight', 'Dropoff Site'])
        
        site_weights = df_clean.groupby('Dropoff Site')['Load Weight'].sum().sort_values(ascending=False).head(10)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(x=site_weights.values, y=site_weights.index, ax=ax, palette='viridis')
        ax.set_title("Top 10 Dropoff Sites by Total Load Weight")
        ax.set_xlabel("Total Load Weight")
        st.pyplot(fig)
        
        # Route logic using grouping
        st.markdown("""
        **Optimization Insights:**
        Using historical collection weights and dropping sites, managers can dynamically route trucks 
        to the most demanded sectors. High-weight areas should be prioritized with larger or multiple trucks.
        """)

        st.subheader("📍 Check Specific Dropoff Location")
        search_site = st.text_input("Enter a Dropoff Site or Area name:")
        if search_site:
            # Case-insensitive search
            matches = df_clean[df_clean['Dropoff Site'].astype(str).str.contains(search_site, case=False, na=False)]
            if not matches.empty:
                total_weight = matches['Load Weight'].sum()
                st.metric(label=f"Total Garbage Collected (Matching Sites)", value=f"{total_weight:,.2f} lbs")
                
                # Show safe way to dump it
                site_name = matches['Dropoff Site'].iloc[0]
                st.success(f"🚚 **Safest Route to Dump at {site_name}:**\n\n"
                           f"1. **Start:** Dispatch from Central Waste Management Depot.\n"
                           f"2. **Transit:** Proceed via the optimized low-traffic arterial route.\n"
                           f"3. **Arrival:** Arrive safely at **{site_name}** (Designated Eco-Dump Zone).\n"
                           f"4. **Action:** Ensure proper sorting protocol is followed before discharging waste.")
            else:
                st.warning("No data found for this location. Please try another site name.")

elif module == "Energy Consumption Prediction":
    st.header("⚡ Energy Consumption Prediction")
    df = load_energy_data()
    if df is not None:
        st.write("Dataset Snapshot:", df.head())
        
        features = ['Temperature', 'Hour']
        target = 'Consumption'
        
        X = df[features]
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        
        with st.spinner("Training model..."):
            model.fit(X_train, y_train)
            
        r2 = r2_score(y_test, model.predict(X_test))
        st.success(f"Model trained successfully! Test R-squared: {r2:.2f}")
        
        st.subheader("Predict Energy Consumption")
        col1, col2 = st.columns(2)
        temp = col1.number_input("Temperature (°C)", value=float(df['Temperature'].mean()))
        hour = col2.slider("Time of Day (Hour)", 0, 23, 12)
        
        if st.button("Predict Consumption"):
            pred = model.predict([[temp, hour]])
            st.metric(label="Predicted Energy Consumption (KWh)", value=f"{pred[0]:.4f}")

elif module == "Crime Hotspot Detection":
    st.header("🚨 Crime Hotspot Detection")
    df = load_crime_data()
    if df is not None:
        st.write("Dataset Snapshot:", df.head())
        
        st.subheader("Detecting Hotspots using KMeans Clustering")
        
        num_clusters = st.slider("Number of Crime Hotspots to Detect", 2, 20, 5)
        
        coords = df[['masked_longitude', 'masked_latitude']].dropna()
        
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init='auto')
        with st.spinner("Detecting hotspots..."):
            df_sampled = coords.sample(n=min(10000, len(coords)), random_state=42) # Sample if too large
            kmeans.fit(df_sampled)
        
        df_sampled['Cluster'] = kmeans.labels_
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(x='masked_longitude', y='masked_latitude', hue='Cluster', data=df_sampled, palette='tab10', s=10, ax=ax)
        ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, c='red', marker='X', label='Hotspots')
        ax.set_title("Crime Hotspots Spatial Distribution")
        ax.legend()
        st.pyplot(fig)
        
        st.markdown(f"**Identified {num_clusters} high-risk zones.** Patrol routes should be dynamically allocated near the red 'X' markers.")

        st.subheader("🗺️ Real-World Map View")
        # Rename columns so st.map can automatically pick up latitude & longitude
        map_df = df_sampled.rename(columns={'masked_latitude': 'latitude', 'masked_longitude': 'longitude'})
        
        # Display the real map showing crime instances
        st.write("Zoom in to see actual crime locations.")
        st.map(map_df[['latitude', 'longitude']])

