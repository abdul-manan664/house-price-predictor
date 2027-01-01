import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

model_path = Path(__file__).parent / "house_model.pkl"
model = joblib.load(model_path)

# Sidebar
st.sidebar.title("🏠 House Predictor")
st.sidebar.write("Enter house details to estimate its price.")
st.sidebar.info("Built with Python, Streamlit and Machine Learning.")

# Main page
st.title("🏠 House Price Predictor")
st.write("Estimate house prices using machine learning.")

st.divider()

st.subheader("Enter House Details")

col1, col2, col3 = st.columns(3)

with col1:
    size = st.number_input("Size (sq ft)", min_value=100, value=1500)

with col2:
    bedrooms = st.number_input("Bedrooms", min_value=1, value=3)

with col3:
    bathrooms = st.number_input("Bathrooms", min_value=1, value=2)

if st.button("Predict Price", type="primary"):
    house = pd.DataFrame({
        "size": [size],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms]
    })

    price = model.predict(house)[0]

    st.metric("Estimated House Price", f"${price:,.2f}")

st.divider()
st.caption("Educational project • Predictions use fictional training data.")