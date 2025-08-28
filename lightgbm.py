import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
from mpl_toolkits.mplot3d import Axes3D


# df = pd.read_csv("dataset.csv")


# Define feature and target columns
X = df[['Scan rate', 'pH', 'Potential', 'Current']]
y = df["Concentration"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler_X = StandardScaler()
scaler_y = StandardScaler()


X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)


y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

lgb_model = lgb.LGBMRegressor(
    boosting_type='gbdt',
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    random_state=42
)


lgb_model.fit(X_train_scaled, y_train_scaled)


y_train_pred_scaled = lgb_model.predict(X_train_scaled)
y_test_pred_scaled = lgb_model.predict(X_test_scaled)


y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled.reshape(-1, 1))
y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled.reshape(-1, 1))

def calculate_metrics(y_true, y_pred, dataset_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"{dataset_name} Dataset:")
    print(f"  MSE : {mse:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    print(f"  MAE : {mae:.6f}")
    print(f"  R²  : {r2:.4f}\n")

calculate_metrics(y_train, y_train_pred, "Training")
calculate_metrics(y_test, y_test_pred, "Testing")