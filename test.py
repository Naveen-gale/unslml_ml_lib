import pandas as pd
from unslml import AutoML

# 1. Initialize and Fit AutoML (Will prompt to save as pkl)
ml = AutoML()
ml.fit(
    file="house_prices.csv",
    target="Price (in rupees)"
)

# 2. Load the saved pipeline pkl file
print("\nLoading the saved model pipeline...")
ml_loaded = AutoML.load("best_model.pkl")

# 3. Test predicting on a few sample rows
print("\nTesting prediction on 5 sample rows...")
df = pd.read_csv("house_prices.csv", nrows=5)
X_test_sample = df.drop(columns=["Price (in rupees)"])

predictions = ml_loaded.predict(X_test_sample)
print("True prices per sqft:\n", df["Price (in rupees)"].tolist())
print("Predicted prices per sqft:\n", predictions)
