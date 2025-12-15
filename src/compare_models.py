import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.ml_model import IPLPredictor

# Initialize Predictor to reuse feature logic
predictor = IPLPredictor()
data_path = 'data/player_match_details.csv'

print("Loading data...")
df = pd.read_csv(data_path)
df['date'] = pd.to_datetime(df['date'])

# Generate Strict Features
df = predictor.create_features(df)

# Prepare Data
test_season = '2024' # Using latest as test
train_df = df[df['season'] != test_season]
test_df = df[df['season'] == test_season]

# Handle NaN
train_df = train_df.fillna(0)
test_df = test_df.fillna(0)

# Features
feature_cols = predictor.feature_cols
X_train = train_df[feature_cols]
y_train = train_df['target_runs']
X_test = test_df[feature_cols]
y_test = test_df['target_runs']

# Models to Test (Regression)
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
    "XGBoost (Standard)": XGBRegressor(n_estimators=100, max_depth=5, random_state=42)
}

results = []

print("\n--- Benchmarking Models (Target: Runs) ---")
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    
    print(f"{name}: R2={r2:.4f}, MAE={mae:.2f}")
    results.append({'Model': name, 'R2 Score': r2, 'MAE': mae})

# Save to Markdown
with open("model_benchmark.md", "w", encoding="utf-8") as f:
    f.write("# ML Model Benchmark Results\n\n")
    f.write("Evaluation on **Strict Time-Based Split** (Test Season: 2024)\n\n")
    f.write("| Model | R2 Score | MAE |\n")
    f.write("|-------|----------|-----|\n")
    for r in results:
        f.write(f"| {r['Model']} | {r['R2 Score']:.4f} | {r['MAE']:.2f} |\n")
    
    f.write("\n\n**Note**: \n")
    f.write("- **Random Forest/XGBoost** generally perform best for non-linear sports data.\n")
    f.write("- The R2 scores may be lower than previous iterations because we removed **future data leakage** (strict per-match features).\n")
    f.write("- This represents **realistic** predictive power.")

print("\nBenchmark saved to model_benchmark.md")
