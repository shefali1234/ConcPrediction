import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


X = df[['Scan rate', 'pH', 'Potential', 'Current']]
y = df["Concentration"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling is optional (tree-based models don’t require it)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()


dt_model = DecisionTreeRegressor(
    max_depth=300,           # limit tree depth to avoid overfitting
   # min_samples_split=5,   # min samples to split
    #min_samples_leaf=2,    # min samples in leaf
    random_state=42
)

dt_model.fit(X_train_scaled, y_train_scaled)


y_train_pred = scaler_y.inverse_transform(
    dt_model.predict(X_train_scaled).reshape(-1, 1)
)
y_test_pred = scaler_y.inverse_transform(
    dt_model.predict(X_test_scaled).reshape(-1, 1)
)


def evaluate(y_true, y_pred, name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name} - MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

evaluate(y_train, y_train_pred, "Training")
evaluate(y_test, y_test_pred, "Testing")
