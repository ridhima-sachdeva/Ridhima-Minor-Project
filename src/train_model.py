import os
import numpy as np
import json
import tensorflow as tf

DATA_DIR = "data/landmarks"
MODEL_DIR = "models"

GESTURES = ['B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'R', 'Y', 'V']


os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    X, y = [], []

    for label_idx, gesture in enumerate(GESTURES):
        folder = os.path.join(DATA_DIR, gesture)
        for file in os.listdir(folder):
            if file.endswith(".csv"):
                path = os.path.join(folder, file)
                data = np.loadtxt(path, delimiter=",")
                X.append(data)
                y.append(label_idx)

    return np.array(X), np.array(y)

print("Loading dataset...")
X, y = load_data()
print("Dataset loaded:", X.shape, y.shape)

num_classes = len(GESTURES)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss="sparse_categorical_crossentropy",
              metrics=['accuracy'])

print("\nTraining model...")
model.fit(X, y, epochs=50, batch_size=32)

model.save(os.path.join(MODEL_DIR, "gesture_model.keras"))
print("\nSaved gesture_model.keras")

with open(os.path.join(MODEL_DIR, "label_map.json"), "w") as f:
    json.dump({i: g for i, g in enumerate(GESTURES)}, f)

print("Saved label_map.json")
print("\nTRAINING COMPLETE!")
