"""
Train_AI_Model.py
Purpose:
- Load training data (from training_data.csv or merged_training_data.csv)
- Preprocess features and labels
- Train a simple neural network (MLP)
- Save trained model for live trading use

Dependencies:
pip install tensorflow pandas scikit-learn joblib
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# ============================================================
# ⚙️ CONFIGURATION
# ============================================================
DATA_FILE = "training_data.csv"   # Or merged_training_data.csv
MODEL_FILE = "model_balanced_ai.h5"
SCALER_FILE = "scaler_balanced_ai.pkl"
TEST_SIZE = 0.2
EPOCHS = 40
BATCH_SIZE = 32

# ============================================================
# 📥 LOAD DATA
# ============================================================
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"❌ Data file not found: {DATA_FILE}")

print(f"📊 Loading dataset from {DATA_FILE}...")
df = pd.read_csv(DATA_FILE)

# Drop unused / non-numeric columns
drop_cols = ["time", "symbol", "future_price", "future_return"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

# Separate features and label
X = df.drop("label", axis=1)
y = df["label"]

# ============================================================
# 🧮 DATA PREPROCESSING
# ============================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save the scaler for live use
joblib.dump(scaler, SCALER_FILE)
print(f"✅ Scaler saved to {SCALER_FILE}")

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=TEST_SIZE, random_state=42, shuffle=True)

# ============================================================
# 🧠 MODEL DEFINITION
# ============================================================
model = keras.Sequential([
    keras.layers.Input(shape=(X_train.shape[1],)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(1, activation='sigmoid')  # Binary classification
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ============================================================
# 🚀 TRAIN MODEL
# ============================================================
print("🚀 Training model...")
history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                    epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

# ============================================================
# 💾 SAVE MODEL
# ============================================================
model.save(MODEL_FILE)
print(f"✅ Model saved: {MODEL_FILE}")

# ============================================================
# 📈 EVALUATION
# ============================================================
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"📊 Final Accuracy: {acc*100:.2f}%")
