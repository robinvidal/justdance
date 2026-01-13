import cv2
import mediapipe as mp
import time

print("Initialisation de MediaPipe...")
# 1. Configuration de MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# On peut garder complexity=1 ici car on n'est pas en temps réel, 
# on veut la meilleure qualité possible pour le modèle enregistré.
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 2. Chargement de la vidéo source
video_path = 'VIDEOS/test_danse.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Erreur: Impossible d'ouvrir {video_path}")
    exit()

# --- NOUVEAU : Configuration de l'enregistrement ---

# On récupère les propriétés de la vidéo originale pour que la sortie soit identique
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Nom du fichier de sortie
output_path = 'danse_squelette_.avi'

# Choix du codec (MJPG est très compatible, crée des fichiers .avi)
fourcc = cv2.VideoWriter_fourcc(*'MJPG')

# Création de l'objet "Writer" qui va enregistrer
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

print(f"Début du traitement de '{video_path}'...")
print(f"Résolution: {frame_width}x{frame_height}, FPS: {fps}")
print("Cela peut prendre du temps selon la durée de la vidéo. Veuillez patienter...")
start_time = time.time()
frame_count = 0

# 3. Boucle de lecture frame par frame
while cap.isOpened():
    ret, frame = cap.read()
    
    if not ret:
        print("\nFin de la vidéo source.")
        break

    frame_count += 1
    # Petit indicateur de progression tous les 30 frames
    if frame_count % 30 == 0:
        print(f".", end="", flush=True)

    # Conversion et Détection
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    results = pose.process(image_rgb)
    image_rgb.flags.writeable = True
    
    # Dessin sur la frame originale
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
        )

    # --- NOUVEAU : Enregistrement de la frame ---
    # On écrit l'image traitée dans le fichier de sortie.
    # IMPORTANT : La taille de 'frame' doit correspondre exactement à la taille déclarée dans VideoWriter
    out.write(frame)
    
    # NOTE : J'ai supprimé cv2.imshow et le resize pour accélérer le traitement.
    # Le script tourne sans interface graphique.

# Nettoyage à la fin
cap.release()
out.release() # Très important de fermer le fichier de sortie !
pose.close()
cv2.destroyAllWindows()

end_time = time.time()
print(f"\nTerminé en {round(end_time - start_time, 2)} secondes !")
print(f"Vidéo enregistrée sous : {output_path}")