# ----------------------------------------------------
# HOUSE PRICE PREDICTION (PER HOUSE INPUT VERSION)
# ----------------------------------------------------

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# 1. Load Dataset
df = pd.read_csv("housing.csv")

# 2. Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# 3. One-hot encode ocean proximity
df = pd.get_dummies(df, drop_first=True)

# 4. Feature/Target split
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# 5. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 7. Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------------------------------
# FIXED LONGITUDE & LATITUDE (REAL CA COORDINATES)
# ----------------------------------------------------
fixed_longitude = -122.23
fixed_latitude = 37.88

# ----------------------------------------------------
# USER INPUTS (PER HOUSE VALUES)
# ----------------------------------------------------
print("\nEnter House Details for Prediction:\n")

housing_median_age = float(input("Housing Median Age: "))
rooms_per_house = float(input("Rooms per House: "))
bedrooms_per_house = float(input("Bedrooms per House: "))
population = float(input("Population in the Area: "))
households = float(input("Number of Households: "))
median_income = float(input("Median Income (in 10,000 dollars): "))

print("\nOcean Proximity Options:")
print("1 = INLAND")
print("2 = ISLAND")
print("3 = NEAR OCEAN")
print("4 = NEAR BAY")

op = int(input("Enter Ocean Proximity (1-4): "))

# ----------------------------------------------------
# CONVERT PER-HOUSE VALUES TO BLOCK VALUES
# ----------------------------------------------------
total_rooms = rooms_per_house * households
total_bedrooms = bedrooms_per_house * households

# ----------------------------------------------------
# ONE-HOT ENCODE OCEAN PROXIMITY
# ----------------------------------------------------
op_inland = 1 if op == 1 else 0
op_island = 1 if op == 2 else 0
op_near_ocean = 1 if op == 3 else 0
op_near_bay = 1 if op == 4 else 0

# ----------------------------------------------------
# PREPARE INPUT ROW
# ----------------------------------------------------
new_house = [[
    fixed_longitude,
    fixed_latitude,
    housing_median_age,
    total_rooms,
    total_bedrooms,
    population,
    households,
    median_income,
    op_inland,
    op_island,
    op_near_ocean,
    op_near_bay
]]

# Scale
new_house_scaled = scaler.transform(new_house)

# Predict
predicted_price = model.predict(new_house_scaled)[0]

print("\n----------------------------------------")
print(" Predicted House Price:", predicted_price)
print("----------------------------------------")
