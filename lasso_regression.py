import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error

# ----------------------------------------------------------
# Load data
# ----------------------------------------------------------
dtype_dict = {
    'bathrooms': float,
    'waterfront': int,
    'sqft_above': int,
    'sqft_living15': float,
    'grade': int,
    'yr_renovated': int,
    'price': float,
    'bedrooms': float,
    'zipcode': str,
    'long': float,
    'sqft_lot15': float,
    'sqft_living': float,
    'floors': str,
    'condition': int,
    'lat': float,
    'date': str,
    'sqft_basement': int,
    'yr_built': int,
    'id': str,
    'sqft_lot': int,
    'view': int
}

data_train = pd.read_csv("kc_house_train_data.csv", dtype=dtype_dict)
data_test = pd.read_csv("kc_house_test_data.csv", dtype=dtype_dict)

# ----------------------------------------------------------
# Target variable
# ----------------------------------------------------------
y_train = data_train["price"]
y_test = data_test["price"]

# ----------------------------------------------------------
# Create 3 latitude groups
# ----------------------------------------------------------
lat_bins = np.quantile(data_train["lat"], [0, 1/3, 2/3, 1])

data_train["lat_group"] = pd.cut(
    data_train["lat"], bins=lat_bins, labels=[1, 2, 3], include_lowest=True
)

data_test["lat_group"] = pd.cut(
    data_test["lat"], bins=lat_bins, labels=[1, 2, 3], include_lowest=True
)

# ----------------------------------------------------------
# Create features for 3 slopes + 3 intercepts
# ----------------------------------------------------------
def create_interaction_features(df):
    return pd.DataFrame({
        # slopes
        "sqft_lat1": df["sqft_living"] * (df["lat_group"] == 1),
        "sqft_lat2": df["sqft_living"] * (df["lat_group"] == 2),
        "sqft_lat3": df["sqft_living"] * (df["lat_group"] == 3),

        # intercepts (one hot)
        "int_lat1": (df["lat_group"] == 1).astype(float),
        "int_lat2": (df["lat_group"] == 2).astype(float),
        "int_lat3": (df["lat_group"] == 3).astype(float),
    })

X_train = create_interaction_features(data_train)
X_test = create_interaction_features(data_test)

# ----------------------------------------------------------
# Train Lasso model
# ----------------------------------------------------------
model = Lasso(alpha=1.0, fit_intercept=False)
model.fit(X_train, y_train)

print("\nModel coefficients:")
print("slope1, slope2, slope3, int1, int2, int3")
print(model.coef_)

# ----------------------------------------------------------
# Evaluate MSE and RSS
# ----------------------------------------------------------
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

train_rss = train_mse * len(y_train)
test_rss = test_mse * len(y_test)

print("\nTrain MSE:", train_mse)
print("Train RSS:", train_rss)
print("Test MSE:", test_mse)
print("Test RSS:", test_rss)

# ----------------------------------------------------------
# Function to plot regression lines
# ----------------------------------------------------------
def plot_regression(df, y_true, coefs, title="Regression", save_path=None):
    plt.figure(figsize=(10,6))
    colors = {1: "blue", 2: "green", 3: "red"}
    
    # Plot actual points
    for g in [1, 2, 3]:
        group_mask = df["lat_group"] == g
        plt.scatter(df.loc[group_mask, "sqft_living"],
                    y_true[group_mask],
                    color=colors[g],
                    alpha=0.4,
                    label=f"Latitude Group {g}")
    
    # Plot regression lines
    for g in [1, 2, 3]:
        slope = coefs[g-1]
        intercept = coefs[3 + g - 1]
        sqft_range = np.linspace(df["sqft_living"].min(), df["sqft_living"].max(), 100)
        price_pred = intercept + slope * sqft_range
        plt.plot(sqft_range, price_pred, color=colors[g], linewidth=2, label=f"Regression Group {g}")
    
    plt.xlabel("sqft_living")
    plt.ylabel("Price")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
    plt.show()

# ----------------------------------------------------------
# Plot and save Training Set figure
# ----------------------------------------------------------
plot_regression(data_train, y_train, model.coef_, title="Training Set", save_path="training_set.png")

# ----------------------------------------------------------
# Plot and save Test Set figure
# ----------------------------------------------------------
plot_regression(data_test, y_test, model.coef_, title="Test Set", save_path="test_set.png")
