import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib

# create dummy dataset
X = np.random.rand(100, 10)
y = np.random.rand(100)

# train model
model = RandomForestRegressor()
model.fit(X, y)

# save model
joblib.dump(model, "bioactivity_model.pkl")

print("Model created successfully")