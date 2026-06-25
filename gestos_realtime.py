import cv2
import mediapipe as mp
import numpy as np
import joblib

modelo = joblib.load("modelo_gestos.pkl")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            puntos = []
            for lm in hand_landmarks.landmark:
                puntos.extend([lm.x, lm.y, lm.z])

            entrada = np.array(puntos).reshape(1, -1)

            prediccion = modelo.predict(entrada)[0]
            cv2.putText(frame,f"Gesto: {prediccion}", (10,40), cv2.FONT_HERSHEY_SIMPLEX,1.2,(0, 255, 0), 2)

            cv2.imshow("Reconocimiento de Gestos", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

cam.release()
cv2.destroyAllWindows()