# Application of Machine Learning in Predicting Properties and Yield of Polymers

Code and datasets for the manuscript: *"Application of Machine Learning in Predicting Properties and Yield of Polymers"* (Department of Chemical Engineering, University of Lagos).

## Datasets
- `kinetic_data_augmented.csv` — Simulated batch-reactor kinetic dataset (1,564 process–property points across 4 monomers).
- `property_data_with_features.csv` — Curated dataset of 22 polyacrylate/polymethacrylate monomers with SMILES strings, RDKit molecular descriptors, and experimental $T_g$ values.

## Requirements
- Python 3.10+
- `numpy`, `pandas`, `scikit-learn`, `rdkit`, `matplotlib`

## Execution Order
1. `generate_kinetics.py` & `generate_properties.py` — Generate datasets and extract RDKit descriptors.
2. `run_ml_models.py` & `run_tg_fix.py` — Train and evaluate Random Forest and Extra Trees models (80/20 split and LOOCV).
3. `generate_interpretability.py` — Compute Gini feature importance plots.
4. `run_grid_search.py` / `A9_generate_grid_search_real.py` — Run reactor grid-search optimization and generate contour surfaces.
5. 
