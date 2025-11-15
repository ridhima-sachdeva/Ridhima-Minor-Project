import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
import os

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "gesture_model.keras")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.json")

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load labels
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)

index_to_label = {int(k): v for k, v in label_map.items()}

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def extract_landmarks(results):
    if not results.multi_hand_landmarks:
        return None
    lm = []
    hand = results.multi_hand_landmarks[0]
    for p in hand.landmark:
        lm.extend([p.x, p.y, p.z])
    while len(lm) < 64:
        lm.append(0.0)
    return np.array(lm[:64], dtype=np.float32).reshape(1, 64)

cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        landmarks = extract_landmarks(results)

        if landmarks is not None:
            pred = model.predict(landmarks)[0]
            idx = np.argmax(pred)
            gesture = index_to_label[idx]
            confidence = pred[idx]

            cv2.putText(frame,
                        f"{gesture} ({confidence:.2f})",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2)

            mp_draw.draw_landmarks(
                frame,
                results.multi_hand_landmarks[0],
                mp_hands.HAND_CONNECTIONS
            )

        cv2.imshow("Test Model (KERAS)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
