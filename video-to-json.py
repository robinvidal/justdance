import cv2
import mediapipe as mp
import json
import os

# --- CONFIGURATION ---
VIDEO_INPUT = 'VIDEOS/SHAPE_OF_YOU.mp4'
JSON_OUTPUT = 'JSON/shape_of_you.json'

print(f"Traitement de la vidéo : {VIDEO_INPUT}...")

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False, # Important pour la vidéo (lissage temporel)
    model_complexity=2,      # On met la précision MAXimale car on n'est pas en temps réel
    min_detection_confidence=0.5
)

cap = cv2.VideoCapture(VIDEO_INPUT)
if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la vidéo.")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Nombre total de frames à traiter : {total_frames}")

all_frames_data = [] # Cette liste contiendra toutes les frames
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    frame_landmarks = []

    if results.pose_landmarks:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            # On stocke l'essentiel. round(x, 4) réduit la taille du fichier.
            point = {
                "id": i,
                "x": round(lm.x, 4),
                "y": round(lm.y, 4),
                "z": round(lm.z, 4),
                "vis": round(lm.visibility, 2)
            }
            frame_landmarks.append(point)
    
    # On ajoute la liste des points de CETTE frame à la liste principale
    # Si aucun squelette n'est détecté, on ajoute une liste vide []
    all_frames_data.append(frame_landmarks)

    frame_count += 1
    if frame_count % 50 == 0:
        print(f"Traitement : {frame_count}/{total_frames} frames...")

cap.release()
pose.close()

# Sauvegarde
print("Sauvegarde du fichier JSON en cours...")
with open(JSON_OUTPUT, 'w') as f:
    json.dump(all_frames_data, f)

print(f"Terminé ! Données sauvegardées dans '{JSON_OUTPUT}'")