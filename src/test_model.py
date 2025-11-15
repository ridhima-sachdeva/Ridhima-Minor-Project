import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
import os

MODEL_PATH = "models/gesture_model.keras"
LABEL_PATH = "models/label_map.json"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load labels
with open(LABEL_PATH, "r") as f:
    label_map = json.load(f)

label_map = {int(k): v for k,v in label_map.items()}

cap = cv2.VideoCapture(0)

print("\nTesting started... Press 'q' to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    prediction_text = ""

    if result.multi_hand_landmarks:
        for handLM in result.multi_hand_landmarks:
            lm = []

            for p in handLM.landmark:
                lm.extend([p.x, p.y, p.z])

            # pad/trim to 64
            while len(lm) < 64: lm.append(0.0)
            lm = lm[:64]

            lm = np.array(lm).reshape(1, -1)

            pred = model.predict(lm)[0]
            idx = np.argmax(pred)
            prediction_text = label_map[idx]

    cv2.putText(frame, f"Prediction: {prediction_text}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
