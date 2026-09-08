import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=== CHAPTER 4: MACHINE LEARNING MODEL EVALUATION ===\n")

def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    print(f"{name} Performance:")
    print(f"  R-squared (R2): {r2:.4f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE: {mae:.2f}\n")
    return model, predictions, r2

def plot_parity(y_test, predictions, title, filename):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, predictions, alpha=0.7, color='#004c99', edgecolor='black')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Experimental / Actual Values', fontsize=12, weight='bold')
    plt.ylabel('ML Predicted Values', fontsize=12, weight='bold')
    plt.title(title, fontsize=14, weight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# ==========================================
# PART 1: KINETIC MODEL (YIELD & MW)
# ==========================================
print("--- PREDICTING PROCESS KINETICS (Yield & Mw) ---")
df_kinetics = pd.read_csv('kinetic_data_augmented.csv').dropna()

temp_col = 'Temperature_K' if 'Temperature_K' in df_kinetics.columns else 'Temperature'
kp_col = 'Calculated_kp' if 'Calculated_kp' in df_kinetics.columns else 'Calculated_k'

X_kin = df_kinetics[[temp_col, 'Time_min', kp_col]]

# Target 1: Yield
y_yield = df_kinetics['Yield_Pct']
X_train_Y, X_test_Y, y_train_Y, y_test_Y = train_test_split(X_kin, y_yield, test_size=0.2, random_state=42)

print("Target: REACTION YIELD (%)")
rf_yield, pred_rf_Y, r2_rf_Y = evaluate_model(RandomForestRegressor(random_state=42), X_train_Y, X_test_Y, y_train_Y, y_test_Y, "Random Forest")
et_yield, pred_et_Y, r2_et_Y = evaluate_model(ExtraTreesRegressor(random_state=42), X_train_Y, X_test_Y, y_train_Y, y_test_Y, "Extra Trees")
plot_parity(y_test_Y, pred_et_Y, "Parity Plot: Reaction Yield (Extra Trees)", "Fig_4_Parity_Yield.png")

# Target 2: Molecular Weight (Mw)
y_mw = df_kinetics['Mw_Da']
X_train_M, X_test_M, y_train_M, y_test_M = train_test_split(X_kin, y_mw, test_size=0.2, random_state=42)

print("Target: MOLECULAR WEIGHT (Mw)")
rf_mw, pred_rf_M, r2_rf_M = evaluate_model(RandomForestRegressor(random_state=42), X_train_M, X_test_M, y_train_M, y_test_M, "Random Forest")
et_mw, pred_et_M, r2_et_M = evaluate_model(ExtraTreesRegressor(random_state=42), X_train_M, X_test_M, y_train_M, y_test_M, "Extra Trees")
plot_parity(y_test_M, pred_et_M, "Parity Plot: Molecular Weight (Extra Trees)", "Fig_4_Parity_Mw.png")

# ==========================================
# PART 2: PROPERTY MODEL (Tg)
# ==========================================
print("--- PREDICTING MATERIAL PROPERTY (Glass Transition, Tg) ---")
df_prop = pd.read_csv('property_data_with_features.csv').fillna(0)

X_prop = df_prop[['NumRotatableBonds', 'BalabanJ', 'MolLogP', 'TPSA', 'MaxEStateIndex']]
y_tg = df_prop['Tg_K']

X_train_T, X_test_T, y_train_T, y_test_T = train_test_split(X_prop, y_tg, test_size=0.2, random_state=42)

print("Target: GLASS TRANSITION TEMPERATURE (Tg)")
rf_tg, pred_rf_T, r2_rf_T = evaluate_model(RandomForestRegressor(random_state=42), X_train_T, X_test_T, y_train_T, y_test_T, "Random Forest")
et_tg, pred_et_T, r2_et_T = evaluate_model(ExtraTreesRegressor(random_state=42), X_train_T, X_test_T, y_train_T, y_test_T, "Extra Trees")
plot_parity(y_test_T, pred_rf_T, "Parity Plot: Glass Transition Temp (Random Forest)", "Fig_4_Parity_Tg.png")

print("ALL PROCESSES COMPLETED! Check your folder for 3 new PNG Parity plots.")
