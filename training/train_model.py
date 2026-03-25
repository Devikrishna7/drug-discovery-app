import pandas as pd
import numpy as np
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# -----------------------------
# 1. LOAD DATA (from your notebook CSV)
# -----------------------------
df = pd.read_csv("../data/chembl_data.csv")

# Expect columns:
# SMILES, pIC50

# -----------------------------
# 2. CONVERT SMILES → FEATURES
# -----------------------------
def smiles_to_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    arr = np.zeros((1,))
    from rdkit import DataStructs
    DataStructs.ConvertToNumpyArray(fp, arr)
    
    descriptors = [
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.MolWt(mol)
    ]
    
    return np.append(arr, descriptors)

# Apply feature extraction
features = []
valid_rows = []

for i, row in df.iterrows():
    feat = smiles_to_features(row["SMILES"])
    if feat is not None:
        features.append(feat)
        valid_rows.append(i)

X = np.array(features)
y = df.loc[valid_rows, "pIC50"].values

# -----------------------------
# 3. TRAIN MODEL
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestRegressor(n_estimators=200)
model.fit(X_train, y_train)

print("Model trained!")

# -----------------------------
# 4. SAVE MODEL
# -----------------------------
joblib.dump(model, "../models/bioactivity_model.pkl")

print("Model saved successfully!")