# California House Price Predictor

A supervised machine learning pipeline built in Python to predict median California district housing values using demographic and geographic features. This project benchmarks a baseline **Linear Regression** model against an ensemble **Random Forest Regressor** and visualizes prediction accuracy.

## Model Performance & Iteration

To move beyond a single baseline model, two algorithms were trained on an 80/20 train-test split of the California Housing dataset (20,640 samples, 8 features):

| Model | Mean Absolute Error (MAE) | R² Score |
| :--- | :---: | :---: |
| **Linear Regression (Baseline)** | $53,320.01 | 0.576 |
| **Random Forest Regressor** | **$32,754.26** | **0.805** |

### Why Random Forest Performed Better
* **Non-linear relationships:** Housing prices do not scale purely linearly with latitude, longitude, or room counts. Decision trees capture complex regional pricing pockets (such as coastal vs. inland districts) that a straight hyperplane misses.
* **Feature interactions:** Random Forest naturally models interactions between median income, household occupancy, and location without manual polynomial feature engineering.

## Prediction Visualization

The scatter plot below compares actual test-set house values against Random Forest predictions. Points clustering tightly along the red dashed diagonal indicate accurate predictions.

![Actual vs Predicted House Prices](actual_vs_predicted.png)

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/justMUsama/california-house-price-predictor.git](https://github.com/justMUsama/california-house-price-predictor.git)
   cd california-house-price-predictor
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training and evaluation script:**
   ```bash
   python house_price_predictor.py
   ```
   Running the script prints the benchmark metrics to the terminal and saves `actual_vs_predicted.png` in the project directory.

## Tech Stack
* **Python 3**
* **Scikit-Learn** (Model training, train-test splitting, evaluation metrics)
* **Pandas** (Data structuring)
* **Matplotlib** (Performance visualization)