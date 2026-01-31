import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

\
# Load Dataset

df = pd.read_csv("city_disease_outbreak_ews_dataset_5000.csv")
df.columns = df.columns.str.strip().str.lower()

# Encoding

enc_zone = LabelEncoder()
enc_disease = LabelEncoder()
enc_target = LabelEncoder()

df["city_zone"] = enc_zone.fit_transform(df["city_zone"])
df["disease_type"] = enc_disease.fit_transform(df["disease_type"])
df["outbreak_risk_level"] = enc_target.fit_transform(df["outbreak_risk_level"])

df.drop("date", axis=1, inplace=True)

# Features & Target

x = df.drop("outbreak_risk_level", axis=1)
y = df["outbreak_risk_level"]


# Train Test Split & Scaling

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.30, random_state=42
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)

# Model

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)


# UI

st.title("🦠 City-Level Disease Outbreak Early Warning System")

city_zone = st.selectbox("City Zone", enc_zone.classes_)
disease_type = st.selectbox("Disease Type", enc_disease.classes_)

temperature_c = st.slider("Temperature (°C)", value=30.0)
rainfall_mm = st.slider("Rainfall (mm)", value=120.0)
humidity_percent = st.slider("Humidity (%)", value=75.0)
population_density = st.slider("Population Density", value=15000)
reported_cases = st.slider("Reported Cases", value=20)
hospital_visits = st.slider("Hospital Visits", value=35)
sanitation_index = st.slider("Sanitation Index", value=0.4)
if st.button("🚨 Predict Early Warning Risk"):

    effective_factors = []
    final_risk = "No Risk"

    # Disease-specific Early Warning Logic
    if disease_type.lower() == "dengue":
        if temperature_c >= 28:
            effective_factors.append("High Temperature favors mosquito breeding")
        if rainfall_mm >= 80:
            effective_factors.append("Heavy Rainfall creates stagnant water")
        if humidity_percent >= 70:
            effective_factors.append("High Humidity increases mosquito survival")
        if sanitation_index <= 0.5:
            effective_factors.append("Poor Sanitation increases breeding sites")

    elif disease_type.lower() == "malaria":
        if rainfall_mm >= 70:
            effective_factors.append("Rainfall creates breeding habitats")
        if sanitation_index <= 0.4:
            effective_factors.append("Low Sanitation increases malaria risk")
        if population_density >= 12000:
            effective_factors.append("High Population Density increases spread")

    elif disease_type.lower() == "flu":
        if temperature_c <= 20:
            effective_factors.append("Low Temperature supports flu transmission")
        if humidity_percent <= 40:
            effective_factors.append("Low Humidity supports airborne spread")
        if hospital_visits >= 25:
            effective_factors.append("Rising Hospital Visits indicate early spread")

    # Risk Level Decision
    if len(effective_factors) >= 3:
        final_risk = "High Risk"
    elif len(effective_factors) >= 1:
        final_risk = "Low Risk"

    # Display Result
    st.subheader("🔮 Early Warning Result")

    if final_risk == "High Risk":
        st.markdown("<h2 style='color:red;'>🔴 HIGH RISK</h2>", unsafe_allow_html=True)
    elif final_risk == "Low Risk":
        st.markdown("<h2 style='color:orange;'>🟡 LOW RISK</h2>", unsafe_allow_html=True)
    else:
        st.markdown("<h2 style='color:green;'>🟢 NO RISK</h2>", unsafe_allow_html=True)

    st.subheader("🧠 Factors Contributing to Risk")
    if effective_factors:
        for f in effective_factors:
            st.write("✅", f)
    else:
        st.write("No early outbreak signals detected.")


    