import cv2
import mediapipe as mp
import numpy as np
import pickle

# Load model
model = pickle.load(open("sign_model.pkl","rb"))
print("Model loaded successfully")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # get bounding box
            h, w, c = frame.shape
            x_list = []
            y_list = []

            for lm in hand_landmarks.landmark:
                x_list.append(int(lm.x * w))
                y_list.append(int(lm.y * h))

            xmin, xmax = min(x_list), max(x_list)
            ymin, ymax = min(y_list), max(y_list)

            hand_img = frame[ymin:ymax, xmin:xmax]

            try:
                hand_img = cv2.resize(hand_img,(64,64))
                hand_img = hand_img.flatten().reshape(1,-1)

                prediction = model.predict(hand_img)
                gesture = prediction[0]

                cv2.putText(frame, gesture,(50,50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,(0,255,0),2)

            except:
                pass

    cv2.imshow("Sign Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()