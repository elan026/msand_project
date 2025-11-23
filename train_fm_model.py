# train_fm_model.py
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt

CSV_PATH = "dataset/metadata.csv"
IMG_DIR  = "dataset"
IMG_SIZE = (224, 224)
EPOCHS   = 25
BATCH_SIZE = 16
MODEL_OUT = "fm_predictor.h5"

df = pd.read_csv(CSV_PATH)
print(f"Loaded metadata: {len(df)} samples")

def load_image(img_rel):
    path = os.path.join(IMG_DIR, img_rel)
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    return img / 255.0

X = np.array([load_image(n) for n in df["image_name"]])
y = df["fm_est"].values

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train:", X_train.shape, "Val:", X_val.shape)

base = MobileNetV2(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))
x = GlobalAveragePooling2D()(base.output)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(1, activation='linear')(x)
model = Model(inputs=base.input, outputs=output)

for layer in base.layers:
    layer.trainable = False

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1
)

preds = model.predict(X_val).flatten()
mae = mean_absolute_error(y_val, preds)
r2 = r2_score(y_val, preds)
print(f"Validation MAE: {mae:.3f}, R²: {r2:.3f}")

model.save(MODEL_OUT)
print("✅ Model saved →", MODEL_OUT)
