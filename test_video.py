import cv2
import mediapipe as mp

# 1. Configuration de MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# IMPORTANT : Pour la vidéo, on met static_image_mode=False
# Cela permet à l'IA d'utiliser l'image précédente pour deviner la suivante (c'est plus rapide et plus fluide)
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 2. Chargement de la vidéo
# Remplace 'test_danse.mp4' par le VRAI nom de ton fichier vidéo
video_path = 'test_danse.mp4' 
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Erreur: Impossible d'ouvrir la vidéo {video_path}. Vérifie le nom et l'extension (.mp4 ?).")
    exit()

print("Appuie sur 'q' pour quitter la vidéo.")

# 3. Boucle de lecture frame par frame
while cap.isOpened():
    ret, frame = cap.read()
    
    if not ret:
        print("Fin de la vidéo.")
        break

    # OpenCV lit en BGR (Bleu-Vert-Rouge), mais MediaPipe veut du RGB.
    # On convertit les couleurs.
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Pour optimiser la vitesse, on marque l'image comme non-modifiable temporairement
    image_rgb.flags.writeable = False
    
    # DÉTECTION
    results = pose.process(image_rgb)

    # On redonne les droits d'écriture pour dessiner dessus
    image_rgb.flags.writeable = True
    
    # On redessine sur l'image originale (qui est en BGR pour l'affichage OpenCV)
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
        )

    # 4. Affichage

    # Redimensionner la frame à 720p (1280x720)
    frame_resized = cv2.resize(frame, (900, 1000))
    cv2.imshow('MediaPipe Pose - Video', frame_resized)

    # Quitter si on appuie sur la touche 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Nettoyage à la fin
cap.release()
cv2.destroyAllWindows()
pose.close()