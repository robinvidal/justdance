import cv2
import mediapipe as mp

# 1. Configuration de MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 2. Démarrage de la Webcam
# L'index 0 est généralement la webcam intégrée.
# Si tu as une webcam USB externe et que ça ne marche pas, essaie 1 ou 2.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la webcam.")
    exit()

print("Appuie sur 'q' pour quitter.")

# 3. Boucle temps réel
while cap.isOpened():
    ret, frame = cap.read()
    
    if not ret:
        print("Erreur de lecture frame.")
        break

    # ASTUCE : Effet miroir (flip horizontal)
    # C'est beaucoup plus naturel pour "piloter" ses mouvements
    frame = cv2.flip(frame, 1)

    # Conversion BGR -> RGB
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Optimisation
    image_rgb.flags.writeable = False
    
    # DÉTECTION
    results = pose.process(image_rgb)

    # DESSIN
    image_rgb.flags.writeable = True
    
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
        )

    # 4. Affichage
    # J'ai retiré le resize forcé (900x1000) car cela déforme l'image d'une webcam (souvent 16:9).
    # Si la fenêtre est trop grande, tu peux remettre un cv2.resize avec un ratio correct (ex: 1280x720).
    cv2.imshow('MediaPipe Pose - Webcam', frame)

    # Quitter avec 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Nettoyage
cap.release()
cv2.destroyAllWindows()
pose.close()