import json
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

model_path = Path(__file__).parent / "california_model.pkl"

if not model_path.exists():
    st.error("Please run python train_model.py first.")
    st.stop()

model = joblib.load(model_path)

st.sidebar.title("🏠 House Predictor")
st.sidebar.write("California Housing Price Estimator")
st.sidebar.info("Built with Python, Streamlit and Machine Learning.")

st.title("🏠 House Price Predictor")
st.write("Estimate the median home value in a California area.")

st.divider()
st.subheader("Area Information")

col1, col2 = st.columns(2)

with col1:
    income = st.number_input(
        "Median income (in $10,000 units)",
        min_value=0.5, max_value=15.0, value=4.0
    )

    age = st.number_input(
        "Median house age",
        min_value=1, max_value=52, value=25
    )

    rooms = st.number_input(
        "Average rooms per household",
        min_value=1.0, max_value=20.0, value=5.0
    )

    bedrooms = st.number_input(
        "Average bedrooms per household",
        min_value=0.5, max_value=10.0, value=1.0
    )

with col2:
    population = st.number_input(
        "Area population",
        min_value=10, value=1000
    )

    occupancy = st.number_input(
        "Average people per household",
        min_value=0.5, max_value=15.0, value=3.0
    )

    latitude = st.number_input(
        "Latitude",
        min_value=32.5, max_value=42.0, value=34.0
    )

    longitude = st.number_input(
        "Longitude",
        min_value=-124.5, max_value=-114.0, value=-118.0
    )

if st.button("Predict Price", type="primary"):
    features = pd.DataFrame({
        "MedInc": [income],
        "HouseAge": [age],
        "AveRooms": [rooms],
        "AveBedrms": [bedrooms],
        "Population": [population],
        "AveOccup": [occupancy],
        "Latitude": [latitude],
        "Longitude": [longitude]
    })

    price = model.predict(features)[0]

    st.metric("Estimated Median Home Value", f"${price:,.2f}")

st.divider()
st.caption("Educational estimate based on California Housing data.")

metrics_path = Path(__file__).parent / "metrics.json"

if metrics_path.exists():
    with open(metrics_path, "r") as file:
        metrics = json.load(file)

    st.divider()
    st.subheader("📊 Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Mean Absolute Error", f"${metrics['mae']:,.2f}")

    with col2:
        st.metric("R² Score", f"{metrics['r2']:.3f}")

    st.caption("Performance measured on held-out test data.")