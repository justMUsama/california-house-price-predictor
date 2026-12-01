import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


def main():
    # 1. Load the California Housing dataset
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    # 2. Split data into 80% training and 20% testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Train and compare Linear Regression vs. Random Forest
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    predictions_map = {}

    print("--- Model Comparison Results ---")
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        predictions_map[name] = preds

        mae = mean_absolute_error(y_test, preds) * 100000
        r2 = r2_score(y_test, preds)
        print(f"{name:18} | MAE: ${mae:,.2f} | R² Score: {r2:.3f}")

    # 4. Generate Actual vs. Predicted Scatter Plot
    rf_preds = predictions_map["Random Forest"]

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test * 100000, rf_preds * 100000, alpha=0.3, color="#2563eb", edgecolors="none")
    plt.plot([0, 500000], [0, 500000], color="#dc2626", linestyle="--", linewidth=2, label="Perfect Prediction")

    plt.title("Random Forest: Actual vs. Predicted House Prices")
    plt.xlabel("Actual Median House Value ($)")
    plt.ylabel("Predicted Median House Value ($)")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=150)
    print("\nSaved evaluation plot to 'actual_vs_predicted.png'")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
    input("\nPress Enter to exit...")