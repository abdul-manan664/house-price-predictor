print("House Price Predictor")

size = float(input("Enter house size in sq ft: "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))

price_per_sqft = 120

estimated_price = size * price_per_sqft

print("Estimated house price: $", estimated_price)