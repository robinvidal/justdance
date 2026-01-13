import cv2
import mediapipe as mp
import time

print("Initialisation de MediaPipe pour l'image...")

# Configuration MediaPipe (mode image statique)
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=True,  # Mode image unique
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Fichier d'entrée / sortie (modifie les chemins si besoin)
input_path = 'PICS/ronaldo.jpeg'
output_path = 'PICS/ronaldo_squelette.png'

print(f"Chargement de l'image '{input_path}'...")
image_bgr = cv2.imread(input_path)
if image_bgr is None:
    print(f"Erreur: Impossible de lire {input_path}. Vérifie le chemin et l'extension.")
    pose.close()
    exit(1)

start_time = time.time()

# Conversion et détection
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
image_rgb.flags.writeable = False
results = pose.process(image_rgb)
image_rgb.flags.writeable = True

# Dessin des landmarks sur l'image originale
if results.pose_landmarks:
    mp_drawing.draw_landmarks(
        image_bgr,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
    )
else:
    print("Aucun squelette détecté sur l'image.")

# Sauvegarde
if cv2.imwrite(output_path, image_bgr):
    duration = round(time.time() - start_time, 2)
    print(f"Image squelette enregistrée: {output_path} (en {duration} s)")
else:
    print(f"Erreur lors de l'enregistrement de {output_path}.")

pose.close()
cv2.destroyAllWindows()
