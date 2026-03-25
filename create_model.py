import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, GraphDescriptors
import rdkit.Chem.rdmolops as rdmolops
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# 1. LOAD REAL DATASET
df = pd.read_csv('data/raw/dataset.csv', sep=';', low_memory=False)

# Basic cleaning: we need Smiles and pChEMBL Value
df = df.dropna(subset=['Smiles', 'pChEMBL Value'])
# Remove any rows where pChEMBL value cannot be converted to float
df['pChEMBL Value'] = pd.to_numeric(df['pChEMBL Value'], errors='coerce')
df = df.dropna(subset=['pChEMBL Value'])

print(f"Loaded dataset with {len(df)} valid rows.")

# 2. PREPARE FEATURES (X) AND TARGET (y)
features = [
    'MW', 'LogP', 'HBD', 'HBA', 'TPSA',
    'RotBonds', 'AromaticRings', 'HeavyAtoms', 'Complexity', 'Charge'
]
morgan_features = [f"Morgan_{i}" for i in range(1024)]
features.extend(morgan_features)

print("Computing molecular descriptors from SMILES...")
def compute_features(smiles):
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {f: np.nan for f in features}
    try: complexity = GraphDescriptors.BertzCT(mol)
    except: complexity = 0.0
    
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    
    feat_dict = {
        'MW': Descriptors.MolWt(mol),
        'LogP': Descriptors.MolLogP(mol),
        'HBD': rdMolDescriptors.CalcNumHBD(mol),
        'HBA': rdMolDescriptors.CalcNumHBA(mol),
        'TPSA': Descriptors.TPSA(mol),
        'RotBonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
        'AromaticRings': rdMolDescriptors.CalcNumAromaticRings(mol),
        'HeavyAtoms': mol.GetNumHeavyAtoms(),
        'Complexity': complexity,
        'Charge': rdmolops.GetFormalCharge(mol)
    }
    for i, bit in enumerate(fp):
        feat_dict[f"Morgan_{i}"] = bit
    return feat_dict

# Compute features into a temp dataframe
feature_list = df['Smiles'].apply(compute_features).tolist()
df_features = pd.DataFrame(feature_list)

# Combine and drop rows where features couldn't be calculated
df = pd.concat([df.reset_index(drop=True), df_features], axis=1)
df = df.dropna(subset=features)

print(f"Dataset ready with {len(df)} rows after feature calculation.")

X = df[features]
y = df['pChEMBL Value']

# 3. SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. TRAIN MODEL
import lightgbm as lgb
print("Training the LightGBM model on dataset.csv...")
model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 5. EVALUATE MODEL
from sklearn.metrics import mean_absolute_error, mean_squared_error
y_pred = model.predict(X_test)
r2_score = model.score(X_test, y_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"\n--- MODEL ACCURACY METRICS ---")
print(f"R^2 Score (Accuracy): {r2_score:.4f} ({r2_score*100:.2f}%)")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"------------------------------\n")

# 6. SAVE MODEL AND FEATURES
pipeline = {
    'model': model,
    'features': features
}
joblib.dump(pipeline, "bioactivity_model.pkl")

print("Unified bioactivity_model.pkl (containing both model and features) saved successfully!")
