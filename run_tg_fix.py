import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneOut
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=== CHAPTER 4: Tg PROPERTY MODEL FIX (LOOCV) ===\n")

# Load data and fill blanks with 0 to prevent row deletion
df_prop = pd.read_csv('property_data_with_features.csv').fillna(0)
X_prop = df_prop[['NumRotatableBonds', 'BalabanJ', 'MolLogP', 'TPSA', 'MaxEStateIndex']]
y_tg = df_prop['Tg_K']

loo = LeaveOneOut()

y_true = []
y_pred_rf = []
y_pred_et = []

print("Training models using Leave-One-Out Cross-Validation on 22 samples...\n")

for train_index, test_index in loo.split(X_prop):
    X_train, X_test = X_prop.iloc[train_index], X_prop.iloc[test_index]
    y_train, y_test = y_tg.iloc[train_index], y_tg.iloc[test_index]
    
    # Random Forest
    rf = RandomForestRegressor(random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf.append(rf.predict(X_test)[0])
    
    # Extra Trees
    et = ExtraTreesRegressor(random_state=42)
    et.fit(X_train, y_train)
    y_pred_et.append(et.predict(X_test)[0])
    
    y_true.append(y_test.values[0])

# Metrics Calculation
r2_rf = r2_score(y_true, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_true, y_pred_rf))
mae_rf = mean_absolute_error(y_true, y_pred_rf)

r2_et = r2_score(y_true, y_pred_et)
rmse_et = np.sqrt(mean_squared_error(y_true, y_pred_et))
mae_et = mean_absolute_error(y_true, y_pred_et)

print("Target: GLASS TRANSITION TEMPERATURE (Tg)")
print("Random Forest Performance (LOOCV):")
print(f"  R-squared (R2): {r2_rf:.4f}")
print(f"  RMSE: {rmse_rf:.2f}")
print(f"  MAE: {mae_rf:.2f}\n")

print("Extra Trees Performance (LOOCV):")
print(f"  R-squared (R2): {r2_et:.4f}")
print(f"  RMSE: {rmse_et:.2f}")
print(f"  MAE: {mae_et:.2f}\n")

# Generate Parity Plot
plt.figure(figsize=(6, 6))
plt.scatter(y_true, y_pred_et, alpha=0.7, color='#004c99', edgecolor='black')
plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--', lw=2)
plt.xlabel('Experimental Tg (K)', fontsize=12, weight='bold')
plt.ylabel('ML Predicted Tg (K)', fontsize=12, weight='bold')
plt.title('Parity Plot: Glass Transition Temp (LOOCV)', fontsize=14, weight='bold')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('Fig_4_Parity_Tg_LOOCV.png', dpi=300)
plt.close()

print("Plot saved as 'Fig_4_Parity_Tg_LOOCV.png'.")
