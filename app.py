import streamlit as st

st.title("🏠 House Price Predictor")
st.write("Estimate your house price using AI.")

size = st.number_input("House size (sq ft)", min_value=100)
bedrooms = st.number_input("Bedrooms", min_value=1)
bathrooms = st.number_input("Bathrooms", min_value=1)

if st.button("Predict Price"):
    price = size * 120
    st.success(f"Estimated Price: ${price:,.2f}")