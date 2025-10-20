# AI-ML-Assignment-2-Linear-Regression
**Author:** Asma Begum  
**Repo:** AI-ML-Assignment-2-Linear-Regression

## Project Overview
This project demonstrates the ML lifecycle on a small regression task: predicting house prices with a **Linear Regression** model.

- **Dataset:** scikit-learn California Housing (target renamed to `SalePrice`)
- **Goal:** Predict `SalePrice` using a simple model with 1–2 features
- **Lifecycle Covered:** data loading → cleaning → feature engineering → train/test split → training → evaluation → visualization → demo predictions

## Data & Cleaning
- Loaded California Housing as a DataFrame and renamed target `MedHouseVal` → `SalePrice`.
- Engineered feature **`RoomsPerPerson = AveRooms / AveOccup`** (handles divide-by-zero safely).
- Replaced `±inf` with `NaN` and dropped missing rows used for modeling.
- **Outliers:** simple percentile clipping (1st–99th) on features and target to reduce extreme leverage.

## Features
- **Base feature used for the final model/plot:** `MedInc` (median income; strong linear signal).
- **Engineered feature (created but not used in final 1D plot):** `RoomsPerPerson`.

> Note: I trained the final model with **one feature (`MedInc`)** so the required **single regression line** plot is valid. The engineered feature is included in the notebook and could be used for a 2-feature model if desired (no single line plot then).

## Model
- **Model:** `LinearRegression` (scikit-learn)
- **Split:** 80/20 train/test with `random_state=42`

## Results
- **Feature:** `MedInc`  
- **Coefficient:** `0.4469`  
- **Intercept:** `0.3467`  
- **R² (test):** `0.4679`  
- **MSE (test):** `0.6959`  
- **Train/Test sizes:** `16512 / 4128`

Interpretation: With a single feature, the model explains ~47% of the variance; residual spread is expected given the simplicity (many real-world factors not modeled).

## Visualization
The notebook includes a **scatter plot of test data** with the **learned regression line** overlaid (for `MedInc` → `SalePrice`).

## Demo Predictions
Two custom predictions are shown in the notebook (e.g., `MedInc = 2.0` and `6.0`) to verify inference works.

## How to Run
1. Install deps:
   ```bash
   pip install jupyter pandas numpy scikit-learn matplotlib
