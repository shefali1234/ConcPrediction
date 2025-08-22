import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Features and target
X = df[['Scan rate', 'pH', 'Potential', 'Current']]
y = df["Concentration"]

# Step 1: Split into train+val and test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 2: Split train+val into train and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42
)  


# Step 3: Scale features and target
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled = scaler_X.transform(X_val)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_val_scaled = scaler_y.transform(y_val.values.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()

# Step 4: Train model
rf_model = RandomForestRegressor(n_estimators=70, random_state=42)
rf_model.fit(X_train_scaled, y_train_scaled)

# Step 5: Predictions (inverse scaling)
y_train_pred = scaler_y.inverse_transform(rf_model.predict(X_train_scaled).reshape(-1, 1))
y_val_pred = scaler_y.inverse_transform(rf_model.predict(X_val_scaled).reshape(-1, 1))
y_test_pred = scaler_y.inverse_transform(rf_model.predict(X_test_scaled).reshape(-1, 1))

# Step 6: Evaluate performance
def evaluate(y_true, y_pred, name):
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name} - MSE: {mse:.4f}, R2: {r2:.4f}")

evaluate(y_train, y_train_pred, "Training")
evaluate(y_val, y_val_pred, "Validation")
evaluate(y_test, y_test_pred, "Testing")
