import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import EState
import rdkit.Chem.EState.EState

# 1. The Standard Experimental Library (Manual Data)
monomer_data = [
    {"Name": "Poly(methyl acrylate)", "SMILES": "C=CC(=O)OC", "Tg_K": 283},
    {"Name": "Poly(ethyl acrylate)", "SMILES": "C=CC(=O)OCC", "Tg_K": 249},
    {"Name": "Poly(propyl acrylate)", "SMILES": "C=CC(=O)OCCC", "Tg_K": 225},
    {"Name": "Poly(butyl acrylate)", "SMILES": "C=CC(=O)OCCCC", "Tg_K": 219},
    {"Name": "Poly(pentyl acrylate)", "SMILES": "C=CC(=O)OCCCCC", "Tg_K": 216},
    {"Name": "Poly(hexyl acrylate)", "SMILES": "C=CC(=O)OCCCCCC", "Tg_K": 216},
    {"Name": "Poly(heptyl acrylate)", "SMILES": "C=CC(=O)OCCCCCCC", "Tg_K": 213},
    {"Name": "Poly(octyl acrylate)", "SMILES": "C=CC(=O)OCCCCCCCC", "Tg_K": 208},
    {"Name": "Poly(dodecyl acrylate)", "SMILES": "C=CC(=O)OCCCCCCCCCCCC", "Tg_K": 267},
    {"Name": "Poly(tert-butyl acrylate)", "SMILES": "C=CC(=O)OC(C)(C)C", "Tg_K": 316},
    {"Name": "Poly(cyclohexyl acrylate)", "SMILES": "C=CC(=O)OC1CCCCC1", "Tg_K": 292},
    {"Name": "Poly(phenyl acrylate)", "SMILES": "C=CC(=O)OC1=CC=CC=C1", "Tg_K": 330},
    {"Name": "Poly(methyl methacrylate)", "SMILES": "CC(=C)C(=O)OC", "Tg_K": 378},
    {"Name": "Poly(ethyl methacrylate)", "SMILES": "CC(=C)C(=O)OCC", "Tg_K": 338},
    {"Name": "Poly(propyl methacrylate)", "SMILES": "CC(=C)C(=O)OCCC", "Tg_K": 308},
    {"Name": "Poly(butyl methacrylate)", "SMILES": "CC(=C)C(=O)OCCCC", "Tg_K": 293},
    {"Name": "Poly(hexyl methacrylate)", "SMILES": "CC(=C)C(=O)OCCCCCC", "Tg_K": 268},
    {"Name": "Poly(isobutyl methacrylate)", "SMILES": "CC(=C)C(=O)OCC(C)C", "Tg_K": 326},
    {"Name": "Poly(tert-butyl methacrylate)", "SMILES": "CC(=C)C(=O)OC(C)(C)C", "Tg_K": 391},
    {"Name": "Poly(cyclohexyl methacrylate)", "SMILES": "CC(=C)C(=O)OC1CCCCC1", "Tg_K": 377},
    {"Name": "Poly(benzyl methacrylate)", "SMILES": "CC(=C)C(=O)OCC1=CC=CC=1", "Tg_K": 327},
    {"Name": "Poly(phenyl methacrylate)", "SMILES": "CC(=C)C(=O)OC1=CC=CC=C1", "Tg_K": 383}
]

df_prop = pd.DataFrame(monomer_data)

# 2. Feature Engineering (RDKit Descriptors)
def get_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return pd.Series({
            'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
            'BalabanJ': Descriptors.BalabanJ(mol),
            'MolLogP': Descriptors.MolLogP(mol),
            'TPSA': Descriptors.TPSA(mol),
            'MaxEStateIndex': max(EState.EState.EStateIndices(mol)) if mol else 0
        })
    return pd.Series([None]*5)

print("Calculating molecular descriptors using RDKit...")
df_features = df_prop['SMILES'].apply(get_descriptors)
df_final = pd.concat([df_prop, df_features], axis=1)

# 3. Save the Dataset
df_final.to_csv('property_data_with_features.csv', index=False)
print(f"SUCCESS: 'property_data_with_features.csv' created with {len(df_final)} rows and RDKit descriptors!")
