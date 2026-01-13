import cv2
import mediapipe as mp
import json
import os

# --- CONFIGURATION ---
INPUT_IMAGE = 'PICS/ref_pose.jpg'
OUTPUT_JSON = 'JSON/ref_pose_data.json'

print(f"Initialisation pour {INPUT_IMAGE}...")

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    min_detection_confidence=0.5
)

# 1. Chargement
image = cv2.imread(INPUT_IMAGE)
if image is None:
    print("Erreur: Image introuvable.")
    exit()

# 2. Détection
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
results = pose.process(image_rgb)

# 3. Extraction des données
if results.pose_landmarks:
    landmarks_list = []
    
    # On parcourt les 33 points clés (Landmarks)
    for idx, landmark in enumerate(results.pose_landmarks.landmark):
        # On récupère le nom de l'articulation (ex: NOSE, LEFT_SHOULDER) pour que le JSON soit clair
        joint_name = mp_pose.PoseLandmark(idx).name
        
        data_point = {
            "id": idx,
            "name": joint_name,
            "x": landmark.x,          # Coordonnée normalisée (0.0 à 1.0)
            "y": landmark.y,
            "z": landmark.z,          # Profondeur relative
            "visibility": landmark.visibility # Est-ce que le point est visible ?
        }
        landmarks_list.append(data_point)

    # 4. Sauvegarde en JSON
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(landmarks_list, f, indent=4) # indent=4 pour que ce soit joli à lire
        
    print(f" Succès ! Données squelette sauvegardées dans '{OUTPUT_JSON}'")
    print(f"Nombre de points extraits : {len(landmarks_list)}")

else:
    print(" Aucun squelette détecté.")

pose.close()