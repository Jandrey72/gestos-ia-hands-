import cv2
import mediapipe as mp
import numpy as np
import os
import winsound

nombre_gesto = input("¿Que gesto vas a capturar? (ej: puno, abierto, pulgar): ")
total_muestras = int(input("¿Cuántas muestras quieres capturar?: "))
ruta = os.path.join("dataset_gestos", nombre_gesto)
os.makedirs(ruta, exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
estilo_puntos = mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=4)
estilo_lineas = mp_draw.DrawingSpec(color=(0, 128, 255), thickness=2)

camera = cv2.VideoCapture(0)
contador = 0
flash = 0

while True:
    ret, frame = camera.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    key = cv2.waitKey(10) & 0xFF

    if results.multi_hand_landmarks:
        for hands_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hands_landmarks, mp_hands.HAND_CONNECTIONS,
                                   estilo_puntos, estilo_lineas)

            puntos = []
            for lm in hands_landmarks.landmark:
                puntos.extend([lm.x, lm.y, lm.z])

            if key == ord('s'):
                np.save(os.path.join(ruta, f"{contador}.npy"), np.array(puntos))
                contador += 1
                print(f"Muestra guardada: {contador}/{total_muestras}")
                flash = 8
                winsound.Beep(1000, 100)

    # UI - siempre visible, no solo al presionar s
    cv2.putText(frame, f"Gesto: {nombre_gesto}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Muestras: {contador}/{total_muestras}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, "S: guardar  |  Q: salir", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Barra de progreso
    ancho_barra = 300
    progreso = int((contador / total_muestras) * ancho_barra)
    cv2.rectangle(frame, (10, 90), (10 + ancho_barra, 115), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, 90), (10 + progreso, 115), (0, 255, 128), -1)
    cv2.rectangle(frame, (10, 90), (10 + ancho_barra, 115), (255, 255, 255), 2)

    if flash > 0:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (255, 255, 255), -1)
        alpha = flash / 8
        frame = cv2.addWeighted(overlay, alpha * 0.4, frame, 1 - alpha * 0.4, 0)
        flash -= 1


    cv2.imshow("Captura de gestos", frame)

    if key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()




