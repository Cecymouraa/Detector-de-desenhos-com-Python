import cv2
import mediapipe as mp
import numpy as np

# Iniciar câmera
cap = cv2.VideoCapture(0)

# MediaPipe mãos
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Pegar primeiro frame para criar tela de desenho
ret, frame = cap.read()
canvas = np.zeros_like(frame)

# Posição anterior do dedo
xp, yp = 0, 0

with mp_hands.Hands() as hands:

    while True:
        success, image = cap.read()
        if not success:
            break

        # Espelhar imagem
        image = cv2.flip(image, 1)

        # Converter para RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Detectar mãos
        results = hands.process(image_rgb)

        # Se encontrou mão
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                h, w, _ = image.shape

                # Ponta do dedo indicador
                x = int(hand_landmarks.landmark[8].x * w)
                y = int(hand_landmarks.landmark[8].y * h)

                # Base do dedo indicador
                y_base = int(hand_landmarks.landmark[6].y * h)

                # Se dedo estiver levantado
                if y < y_base:

                    cv2.circle(image, (x, y), 10, (0, 255, 0), -1)

                    if xp == 0 and yp == 0:
                        xp, yp = x, y

                    # Desenhar linha
                    cv2.line(canvas, (xp, yp), (x, y), (255, 0, 255), 5)

                    xp, yp = x, y

                else:
                    xp, yp = 0, 0

                # Mostrar pontos da mão
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        # Misturar vídeo com desenho
        image = cv2.add(image, canvas)

        cv2.imshow("Desenho com a Mao", image)

        # Teclas
        key = cv2.waitKey(1)

        if key == 27:  
            break

        if key == ord('c'):  # C limpa
            canvas = np.zeros_like(frame)

cap.release()
cv2.destroyAllWindows()