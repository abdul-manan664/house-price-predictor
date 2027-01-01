import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

model_path = Path(__file__).parent / "house_model.pkl"
model = joblib.load(model_path)

st.title("🏠 House Price Predictor")
st.write("Enter house details to estimate the price.")

size = st.number_input("House size (sq ft)", min_value=100)
bedrooms = st.number_input("Bedrooms", min_value=1)
bathrooms = st.number_input("Bathrooms", min_value=1)

if st.button("Predict Price"):
    house = pd.DataFrame({
        "size": [size],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms]
    })

    price = model.predict(house)[0]

    st.success(f"Estimated Price: ${price:,.2f}")