import cv2
import mediapipe as mp
import numpy as np
import os
import csv

DATA_DIR = "data/landmarks"
GESTURES = ['B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'R', 'Y', 'V']

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Create folders
os.makedirs(DATA_DIR, exist_ok=True)
for g in GESTURES:
    os.makedirs(os.path.join(DATA_DIR, g), exist_ok=True)

def record_gesture(gesture):
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

    print(f"\nRecording gesture: {gesture}")
    print("Press 'q' to stop...\n")

    counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for handLM in result.multi_hand_landmarks:
                lm = []

                for p in handLM.landmark:
                    lm.extend([p.x, p.y, p.z])

                # Fix input length to exactly 64
                while len(lm) < 64:
                    lm.append(0.0)
                lm = lm[:64]

                filename = os.path.join(DATA_DIR, gesture, f"{counter}.csv")
                with open(filename, "w") as f:
                    writer = csv.writer(f)
                    writer.writerow(lm)

                counter += 1

        cv2.imshow("Recording...", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {counter} samples for {gesture}")

if __name__ == "__main__":
    print("\nChoose a gesture:")
    for i, g in enumerate(GESTURES):
        print(f"{i}. {g}")

    idx = int(input("\nEnter index: "))
    record_gesture(GESTURES[idx])
