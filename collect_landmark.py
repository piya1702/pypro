import cv2
import mediapipe as mp
import os
import csv
import time

# Folder to save captured images
DATASET_DIR = "dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

GESTURES = [
    "hello_wave",
    "thank_you",
    "i_love_you",
    "thumbs_up",
    "open_palm",
    "fist",
    "pointing",
    "victory",
    "applause"
]

mp_hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

print("==============================")
print("🎥 Sign Language Data Collector")
print("==============================")
print("Press number key (1-9) for a gesture")
print("Hold your pose for about 1 second")
print("Press Q to quit at any time")
print("==============================")

cap = cv2.VideoCapture(0)
collected = {g: 0 for g in GESTURES}

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    result = mp_hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if result.multi_hand_landmarks:
        for landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, landmarks, mp.solutions.hands.HAND_CONNECTIONS)

    cv2.putText(frame, "Press 1-9 for gesture", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Collect Data", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif ord('1') <= key <= ord('9'):
        gesture = GESTURES[key - ord('1')]
        print(f"✋ Capturing gesture: {gesture}")
        folder = os.path.join(DATASET_DIR, gesture)
        os.makedirs(folder, exist_ok=True)
        filename = os.path.join(folder, f"{int(time.time())}.jpg")
        cv2.imwrite(filename, frame)
        collected[gesture] += 1

cap.release()
cv2.destroyAllWindows()

print("\n==============================")
print("📦 Collection Summary:")
for g, n in collected.items():
    print(f" - {g:15s}: {n} images")
print("==============================")
print("✅ All done! Images saved in 'dataset' folder.")