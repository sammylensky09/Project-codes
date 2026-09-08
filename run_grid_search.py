import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import warnings
warnings.filterwarnings('ignore')

print("=== GOAL 5: AI GRID SEARCH FOR PROCESS OPTIMIZATION ===\n")

# 1. Load Data and Train Models
df_kinetics = pd.read_csv('kinetic_data_augmented.csv').dropna()
temp_col = 'Temperature_K' if 'Temperature_K' in df_kinetics.columns else 'Temperature'
kp_col = 'Calculated_kp' if 'Calculated_kp' in df_kinetics.columns else 'Calculated_k'

X_kin = df_kinetics[[temp_col, 'Time_min', kp_col]]

print("Training Extra Trees models...")
et_yield = ExtraTreesRegressor(random_state=42).fit(X_kin, df_kinetics['Yield_Pct'])
et_mw = ExtraTreesRegressor(random_state=42).fit(X_kin, df_kinetics['Mw_Da'])

# 2. Create a Fine-Tuned Process Grid for Dodecyl Acrylate
# Searching every single minute and every single degree
temperatures = np.arange(300, 380, 1) 
times = np.arange(10, 120, 1) 

grid_data = []
for T in temperatures:
    for t in times:
        # Arrhenius calculation for kp
        kp = 10900000 * np.exp(-(15.80 * 1000) / (8.314 * T))
        grid_data.append([T, t, kp])

df_grid = pd.DataFrame(grid_data, columns=[temp_col, 'Time_min', kp_col])

# 3. AI Predictions
print(f"AI is scanning a grid of {len(df_grid)} possible reactor conditions...")
df_grid['Predicted_Yield'] = et_yield.predict(df_grid[[temp_col, 'Time_min', kp_col]])
df_grid['Predicted_Mw'] = et_mw.predict(df_grid[[temp_col, 'Time_min', kp_col]])

# 4. Filter for Optimum Conditions: Target > 98% Yield with Maximum Mw
optimal_conditions = df_grid[df_grid['Predicted_Yield'] >= 98.0].sort_values(by='Predicted_Mw', ascending=False)
best_setup = optimal_conditions.iloc[0]

print("\n--- OPTIMAL REACTOR SETUP FOUND ---")
print(f"Optimal Temperature: {best_setup[temp_col]:.0f} K")
print(f"Optimal Reaction Time: {best_setup['Time_min']:.0f} minutes")
print(f"Predicted Yield: {best_setup['Predicted_Yield']:.2f} %")
print(f"Predicted Molecular Weight: {best_setup['Predicted_Mw']:.2f} Da")
print("-----------------------------------")
