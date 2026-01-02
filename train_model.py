import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

# 1. Load Data
# Note: Ensure 'housing.csv' is in the same folder
try:
    df = pd.read_csv('housing.csv')
    print("✅ Dataset Loaded!")
except FileNotFoundError:
    print("❌ Error: 'housing.csv' file nahi mili. Please is folder mein copy karein.")
    exit()

# 2. Cleaning (Missing Values bharna)
median_bedrooms = df['total_bedrooms'].median()
df['total_bedrooms'].fillna(median_bedrooms, inplace=True)

# 3. Encoding (Text ko Number banana)
df = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=True)

# 4. Splitting (X aur y alag karna)
X = df.drop('median_house_value', axis=1)
y = df['median_house_value']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Training (Random Forest)
print("Training Model... (Thoda wait karein)")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluation
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f"✅ Model Trained! Error (RMSE): ${rmse:,.2f}")

# 7. Save Model
joblib.dump(model, 'house_price_model.pkl')
print("💾 Model saved as 'house_price_model.pkl'")