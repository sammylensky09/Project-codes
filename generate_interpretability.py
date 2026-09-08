import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
import warnings
warnings.filterwarnings('ignore')

print("=== GENERATING MODEL INTERPRETABILITY GRAPHS ===")

def plot_feature_importance(importances, feature_names, title, filename):
    # Sort features by importance
    indices = np.argsort(importances)
    
    plt.figure(figsize=(8, 5))
    plt.title(title, fontsize=14, weight='bold')
    plt.barh(range(len(indices)), importances[indices], color='#0066cc', align='center', edgecolor='black')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices], fontsize=11)
    plt.xlabel('Relative Importance (Weight)', fontsize=12, weight='bold')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# ---------------------------------------------------------
# 1. Interpretability for Process Kinetics (Target: Mw)
# ---------------------------------------------------------
df_kinetics = pd.read_csv('kinetic_data_augmented.csv').dropna()
temp_col = 'Temperature_K' if 'Temperature_K' in df_kinetics.columns else 'Temperature'
kp_col = 'Calculated_kp' if 'Calculated_kp' in df_kinetics.columns else 'Calculated_k'

X_kin = df_kinetics[[temp_col, 'Time_min', kp_col]]
y_mw = df_kinetics['Mw_Da']

et_kin = ExtraTreesRegressor(random_state=42)
et_kin.fit(X_kin, y_mw)

plot_feature_importance(
    et_kin.feature_importances_, 
    X_kin.columns, 
    'Drivers of Molecular Weight (Kinetics)', 
    'Fig_4_Feature_Importance_Kinetic.png'
)
print("Saved: Fig_4_Feature_Importance_Kinetic.png")

# ---------------------------------------------------------
# 2. Interpretability for Material Property (Target: Tg)
# ---------------------------------------------------------
df_prop = pd.read_csv('property_data_with_features.csv').fillna(0)
X_prop = df_prop[['NumRotatableBonds', 'BalabanJ', 'MolLogP', 'TPSA', 'MaxEStateIndex']]
y_tg = df_prop['Tg_K']

et_prop = ExtraTreesRegressor(random_state=42)
et_prop.fit(X_prop, y_tg)

plot_feature_importance(
    et_prop.feature_importances_, 
    X_prop.columns, 
    'Drivers of Glass Transition Temp (Properties)', 
    'Fig_4_Feature_Importance_Property.png'
)
print("Saved: Fig_4_Feature_Importance_Property.png")
print("ALL DONE! Check your folder for the two new graphs.")
