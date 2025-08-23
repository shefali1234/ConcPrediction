import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

# Features and target
X = df[['Scan rate', 'pH', 'Potential', 'Current']]
y = df["Concentration"]

# Step 1: Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 2: (Optional) Scaling
# XGBoost does not need scaling (it is tree-based), 
# but if you want consistency with previous pipeline you can keep it.
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()

# Step 3: Train XGBoost model
xgb_model = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    #colsample_bytree=0.8,
    random_state=42,
    #n_jobs=-1
)
xgb_model.fit(X_train_scaled, y_train_scaled)

# Step 4: Predictions (inverse scaling)
y_train_pred = scaler_y.inverse_transform(
    xgb_model.predict(X_train_scaled).reshape(-1, 1)
)
y_test_pred = scaler_y.inverse_transform(
    xgb_model.predict(X_test_scaled).reshape(-1, 1)
)

# Step 5: Evaluate performance
def evaluate(y_true, y_pred, name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name} - MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

evaluate(y_train, y_train_pred, "Training")
evaluate(y_test, y_test_pred, "Testing")
