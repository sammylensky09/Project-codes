import numpy as np
import pandas as pd

# 1. Experimental Parameters from Wang et al. (2024)
monomers = {
    'Dodecyl Acrylate':       {'A': 10900000, 'Ea': 15.80, 'SMILES': 'C=CC(=O)OCCCCCCCCCCCC'},
    'Tridecyl Acrylate':      {'A': 5710000,  'Ea': 14.08, 'SMILES': 'C=CC(=O)OCCCCCCCCCCCCC'},
    't-Butyl Methacrylate':   {'A': 25100000, 'Ea': 27.70, 'SMILES': 'CC(=C)C(=O)OC(C)(C)C'},
    'Chloroprene':            {'A': 19500000, 'Ea': 26.63, 'SMILES': 'C=CC(Cl)=C'}
}

R = 8.314 # Gas Constant

# 2. Define the Process Grid (Reactor Simulation)
temperatures = np.arange(300, 385, 5) # 300K to 380K
times = np.arange(10, 125, 5)         # 10 mins to 120 mins

data_rows = []

# 3. Simulate Kinetics
for name, params in monomers.items():
    for T in temperatures:
        for t in times:
            # Arrhenius Equation
            kp = params['A'] * np.exp(-(params['Ea'] * 1000) / (R * T))
            
            # Yield Simulation
            k_eff = kp * 0.0001
            yield_pct = 100 * (1 - np.exp(-k_eff * t)) + np.random.normal(0, 0.5)
            yield_pct = min(max(yield_pct, 0), 100) # Keep between 0 and 100
            
            # Mw Simulation (Includes Gel Effect bump and thermal degradation)
            mw_base = 20000
            mw_growth = 1500 * yield_pct
            gel_effect = 5000 if yield_pct > 60 else 0
            degradation = (T - 300) * 80
            mw_final = mw_base + mw_growth + gel_effect - degradation + np.random.normal(0, 200)
            
            data_rows.append({
                'Monomer': name,
                'SMILES': params['SMILES'],
                'Temperature_K': T,
                'Time_min': t,
                'Calculated_kp': round(kp, 2),
                'Yield_Pct': round(yield_pct, 2),
                'Mw_Da': round(mw_final, 2)
            })

# 4. Save the Dataset
df_kinetic = pd.DataFrame(data_rows)
df_kinetic.to_csv('kinetic_data_augmented.csv', index=False)
print(f"SUCCESS: 'kinetic_data_augmented.csv' created with {len(df_kinetic)} rows!")
