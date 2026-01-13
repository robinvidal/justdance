import cv2
import mediapipe as mp
import numpy as np
import json
import math

# --- CONFIGURATION ---
REFERENCE_IMAGE = 'PICS/ref_pose.jpg'   # L'image pour l'affichage visuel
REFERENCE_JSON = 'JSON/ref_pose_data.json'   # Les données mathématiques (créées par extract_json.py)

THRES_GOOD = 0.85  # Seuil pour Bleu (Excellent)
THRES_OKAY = 0.65  # Seuil pour Vert (Pas mal) - J'ai remonté un peu 0.50 c'est très permissif

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# On n'a plus besoin de pose_static, car on a le JSON !
pose_stream = mp_pose.Pose(
    static_image_mode=False, 
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Liste des connexions (Squelette simplifié pour Just Dance)
BONES_TO_COMPARE = [
    (11, 13), (13, 15), # Bras Gauche
    (12, 14), (14, 16), # Bras Droit
    (23, 25), (25, 27), # Jambe Gauche
    (24, 26), (26, 28), # Jambe Droite
    (11, 12), (23, 24)  # Torse et Hanches
]

def get_landmark_array_from_mediapipe(landmarks, width, height):
    """Convertit les résultats LIVE de la webcam en dictionnaire numpy"""
    points = {}
    for i, lm in enumerate(landmarks.landmark):
        cx, cy = int(lm.x * width), int(lm.y * height)
        points[i] = np.array([cx, cy])
    return points

def load_reference_from_json(json_path, width, height):
    """Charge le JSON et convertit les coordonnées normalisées (0-1) en pixels"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    points = {}
    for item in data:
        idx = item['id']
        # Conversion 0.0-1.0 -> Pixels réels de l'image de ref
        cx = int(item['x'] * width)
        cy = int(item['y'] * height)
        points[idx] = np.array([cx, cy])
    return points

def cosine_similarity(v1, v2):
    """Calcule la similarité d'angle (1.0 = identique, 0 = 90°, -1.0 = opposé)"""
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    if norm_v1 == 0 or norm_v2 == 0:
        return 0 
        
    return np.dot(v1, v2) / (norm_v1 * norm_v2)

# --- ETAPE 1 : PRÉPARATION DE LA RÉFÉRENCE (JSON + IMAGE) ---
print("Chargement de l'image et du JSON de référence...")

img_ref = cv2.imread(REFERENCE_IMAGE)
if img_ref is None:
    print(f"Erreur: Impossible de lire {REFERENCE_IMAGE}")
    exit()

h_ref, w_ref, _ = img_ref.shape

# 1. Chargement des données MATHÉMATIQUES depuis le JSON
try:
    ref_points = load_reference_from_json(REFERENCE_JSON, w_ref, h_ref)
    print("✅ Données JSON chargées avec succès.")
except FileNotFoundError:
    print(f"Erreur: Le fichier {REFERENCE_JSON} est introuvable. Lance extract_json.py d'abord.")
    exit()

# 2. Dessin VISUEL du squelette sur l'image de référence (Manuellement)
# Comme on n'a pas utilisé pose.process sur l'image, on doit dessiner les traits nous-mêmes
for start_idx, end_idx in mp_pose.POSE_CONNECTIONS:
    if start_idx in ref_points and end_idx in ref_points:
        pt1 = tuple(ref_points[start_idx])
        pt2 = tuple(ref_points[end_idx])
        cv2.line(img_ref, pt1, pt2, (255, 255, 255), 2) # Lignes blanches sur la ref
        cv2.circle(img_ref, pt1, 3, (0, 0, 255), -1)

# Affichage de la fenêtre "Cible"
cv2.imshow('Cible (Reference)', img_ref)


# --- ETAPE 2 : BOUCLE WEBCAM (COMPARAISON) ---
cap = cv2.VideoCapture(0)
cv2.namedWindow('Toi (Comparaison)', cv2.WINDOW_NORMAL)

print("Lancement webcam... Imite la pose !")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Miroir pour l'ergonomie
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Détection Webcam
    img_rgb.flags.writeable = False
    results = pose_stream.process(img_rgb)
    img_rgb.flags.writeable = True

    if results.pose_landmarks:
        # On récupère les points de l'utilisateur
        user_points = get_landmark_array_from_mediapipe(results.pose_landmarks, w, h)
        
        # Comparaison membre par membre
        for start_idx, end_idx in BONES_TO_COMPARE:
            
            # --- CALCUL ---
            # Il faut que les points existent dans le JSON de ref ET sur la webcam
            if (start_idx in ref_points and end_idx in ref_points and 
                start_idx in user_points and end_idx in user_points):
                
                # 1. Vecteur Reference (depuis JSON)
                v_ref = ref_points[end_idx] - ref_points[start_idx]
                
                # 2. Vecteur Utilisateur (depuis Webcam)
                p_start = user_points[start_idx]
                p_end = user_points[end_idx]
                v_user = p_end - p_start
                
                # 3. Score
                score = cosine_similarity(v_ref, v_user)
                
                # --- VISUEL ---
                # Code couleur (BGR)
                color = (0, 0, 255) # Rouge (Mauvais)
                if score > THRES_GOOD:
                    color = (255, 0, 0) # Bleu (Parfait)
                elif score > THRES_OKAY:
                    color = (0, 255, 0) # Vert (OK)
                
                # Dessin ligne épaisse
                cv2.line(frame, tuple(p_start), tuple(p_end), color, 4)
                # Dessin jointure
                cv2.circle(frame, tuple(p_start), 5, (255, 255, 255), -1)

    cv2.imshow('Toi (Comparaison)', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pose_stream.close()