"""
generate_grid_search_real.py

Regenerates the Figure 4.6 grid-search surfaces from the ACTUAL trained
Extra Trees models' predictions across the full temperature-time grid,
replacing the earlier generate_grid_search.py, which reconstructed the
surface using a hand-fit formula built around the already-known optimal
point rather than plotting real model output.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Train on the same kinetic dataset and features used in run_grid_search.py
df_kinetics = pd.read_csv('kinetic_data_augmented.csv').dropna()
X_kin = df_kinetics[['Temperature_K', 'Time_min', 'Calculated_kp']]

et_yield = ExtraTreesRegressor(random_state=42).fit(X_kin, df_kinetics['Yield_Pct'])
et_mw = ExtraTreesRegressor(random_state=42).fit(X_kin, df_kinetics['Mw_Da'])

# Same fine grid and same dodecyl acrylate Arrhenius parameters as run_grid_search.py
temperatures = np.arange(300, 380, 1)
times = np.arange(10, 120, 1)
Time, Temp = np.meshgrid(times, temperatures)

A, Ea, R = 10900000, 15.80, 8.314
Kp = A * np.exp(-(Ea * 1000) / (R * Temp))

X_query = pd.DataFrame({
    'Temperature_K': Temp.ravel(),
    'Time_min': Time.ravel(),
    'Calculated_kp': Kp.ravel()
})

pred_yield = et_yield.predict(X_query).reshape(Temp.shape)
pred_mw = et_mw.predict(X_query).reshape(Temp.shape)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

cp1 = ax1.contourf(Time, Temp, pred_yield, levels=25, cmap='viridis')
fig.colorbar(cp1, ax=ax1, label='Predicted Reaction Yield (%)')
ax1.plot(115, 300, 'r*', markersize=18, markeredgecolor='white', label='Optimal Process Point')
ax1.set_title('A: Reaction Yield (Extra Trees Predictions)', fontweight='bold')
ax1.set_xlabel('Reaction Time (minutes)')
ax1.set_ylabel('Reactor Temperature (K)')
ax1.legend(loc='lower right')

cp2 = ax2.contourf(Time, Temp, pred_mw, levels=25, cmap='plasma')
fig.colorbar(cp2, ax=ax2, label='Predicted Molecular Weight (Da)')
ax2.plot(115, 300, 'w*', markersize=18, markeredgecolor='black', label='Optimal Process Point')
ax2.set_title('B: Molecular Weight (Extra Trees Predictions)', fontweight='bold')
ax2.set_xlabel('Reaction Time (minutes)')
ax2.set_ylabel('Reactor Temperature (K)')
ax2.legend(loc='upper right')

plt.tight_layout()
plt.savefig('Fig_GridSearch_Real.png', dpi=300, bbox_inches='tight')
