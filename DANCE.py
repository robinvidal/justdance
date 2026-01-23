import cv2
import mediapipe as mp
import numpy as np
import json
import time

# --- CONFIGURATION ---
VIDEO_FILE = 'VIDEOS/SHAPE_OF_YOU.mp4'
JSON_FILE = 'JSON/shape_of_you.json'
TARGET_WIDTH = 640

# Vitesse de la vidéo
VITESSE_VIDEO = 1.0

# Seuils de précision (Angles)
THRES_GOOD = 0.85 
THRES_OKAY = 0.70 

# Seuils de Jeu (Game Design)
MIN_SCORE_DISPLAY = 0.70 # En dessous de 70% de précision moyenne, on marque 0 point
BONUS_THRESHOLD = 80     # Il faut avoir > 80% de précision pour charger le bonus
BONUS_TIME_TO_FILL = 2.0 # Temps (en secondes) pour remplir la jauge bonus

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose_webcam = mp_pose.Pose(static_image_mode=False, model_complexity=0)

# --- FONCTIONS UTILITAIRES ---
def load_json_data(path):
    with open(path, 'r') as f: return json.load(f)

def get_landmarks_dict(landmarks_list, width, height):
    points = {}
    if hasattr(landmarks_list, 'landmark'): 
        iterable = enumerate(landmarks_list.landmark)
        is_mediapipe_obj = True
    else:
        iterable = enumerate(landmarks_list)
        is_mediapipe_obj = False

    for i, lm in iterable:
        if is_mediapipe_obj:
            x, y, vis = lm.x, lm.y, lm.visibility
        else:
            x, y = lm['x'], lm['y']
            vis = lm.get('vis', 1.0) 
        if vis > 0.5:
            points[i] = np.array([int(x * width), int(y * height)])
    return points

def cosine_similarity(v1, v2):
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0: return 0 
    return np.dot(v1, v2) / (norm_v1 * norm_v2)

def resize_frame_width(frame, width):
    h, w = frame.shape[:2]
    scale = width / w
    return cv2.resize(frame, (width, int(h * scale)))

def draw_ui(img, instant_score, total_score, bonus_time, is_bonus_active, multiplier):
    """Dessine toute l'interface utilisateur"""
    h, w, _ = img.shape
    
    # 1. BARRE DE PRÉCISION INSTANTANÉE (Haut)
    bar_x, bar_y, bar_w, bar_h = 50, 30, w - 100, 20
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    
    fill_w = int(bar_w * (instant_score / 100))
    # Couleur barre précision
    color_score = (0, 0, 255)
    if instant_score > 80: color_score = (0, 255, 0)
    elif instant_score > 50: color_score = (0, 255, 255)
    
    if fill_w > 0:
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color_score, -1)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 2)
    cv2.putText(img, f"PRECISION: {int(instant_score)}%", (bar_x, bar_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # 2. BARRE BONUS (Juste en dessous)
    bonus_y = bar_y + 35
    bonus_h = 10
    
    # Pourcentage de remplissage du bonus (0 à 2 secondes)
    bonus_fill_ratio = min(bonus_time / BONUS_TIME_TO_FILL, 1.0)
    bonus_fill_w = int(bar_w * bonus_fill_ratio)
    
    # Fond
    cv2.rectangle(img, (bar_x, bonus_y), (bar_x + bar_w, bonus_y + bonus_h), (30, 30, 30), -1)
    
    # Couleur Bonus
    color_bonus = (255, 100, 0) # Bleu foncé
    if is_bonus_active:
        color_bonus = (0, 0, 255) # ROUGE PÉTANT SI ACTIF
        
    if bonus_fill_w > 0:
        cv2.rectangle(img, (bar_x, bonus_y), (bar_x + bonus_fill_w, bonus_y + bonus_h), color_bonus, -1)
        
    cv2.rectangle(img, (bar_x, bonus_y), (bar_x + bar_w, bonus_y + bonus_h), (200, 200, 200), 1)
    
    label_bonus = "COMBO CHARGE..."
    if is_bonus_active: label_bonus = "!!! SUPER BONUS x3 !!!"
    cv2.putText(img, label_bonus, (bar_x, bonus_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bonus, 2)

    # 3. SCORE TOTAL (Gros texte)
    score_text = f"SCORE: {int(total_score)}"
    if multiplier > 1:
        score_text += f" (x{multiplier})"
    
    # Effet visuel si bonus actif
    txt_color = (255, 255, 255)
    if is_bonus_active: txt_color = (0, 0, 255)
        
    cv2.putText(img, score_text, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, txt_color, 3)

# --- INITIALISATION ---
video_data = load_json_data(JSON_FILE)
cap_video = cv2.VideoCapture(VIDEO_FILE)
cap_webcam = cv2.VideoCapture(0)

if not cap_video.isOpened() or not cap_webcam.isOpened(): exit()

cv2.namedWindow('Modele', cv2.WINDOW_NORMAL)
cv2.namedWindow('Just Dance AI', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Modele', TARGET_WIDTH, 480)
cv2.resizeWindow('Just Dance AI', TARGET_WIDTH, 480)
cv2.moveWindow('Modele', 50, 100)
cv2.moveWindow('Just Dance AI', 50 + TARGET_WIDTH + 20, 100)

ret_init, frame_init = cap_video.read()
if ret_init: current_display_video = resize_frame_width(frame_init, TARGET_WIDTH)
else: exit()

# VARIABLES DE JEU
accumulateur_vitesse = 0.0
total_score = 0.0
bonus_timer = 0.0       # Compteur de temps pour le bonus
is_bonus_active = False # État du bonus
multiplier = 1

# VARIABLES FIN DE PARTIE
display_final_score_until = 0 # Timestamp pour savoir jusqu'à quand afficher le score
last_final_score = 0
show_end_screen = False

prev_time = time.time()

print("Jeu lancé ! Prépare-toi...")

while True:
    # --- GESTION DU TEMPS (Delta Time) ---
    curr_time = time.time()
    dt = curr_time - prev_time
    prev_time = curr_time

    # 1. WEBCAM
    ret_webcam, frame_webcam = cap_webcam.read()
    if not ret_webcam: break
    
    frame_webcam = cv2.flip(frame_webcam, 1)
    frame_webcam_small = resize_frame_width(frame_webcam, TARGET_WIDTH)
    h_cam, w_cam, _ = frame_webcam_small.shape
    
    img_rgb = cv2.cvtColor(frame_webcam_small, cv2.COLOR_BGR2RGB)
    img_rgb.flags.writeable = False
    results = pose_webcam.process(img_rgb)
    
    # 2. VITESSE VIDEO & BOUCLE DE JEU
    accumulateur_vitesse += VITESSE_VIDEO
    video_reset_this_loop = False # Flag pour savoir si la vidéo a recommencé

    while accumulateur_vitesse >= 1.0:
        ret_temp, frame_temp = cap_video.read()
        
        # --- DETECTION FIN DE VIDEO ---
        if not ret_temp: 
            # C'est ici que la vidéo boucle
            video_reset_this_loop = True
            cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_temp, frame_temp = cap_video.read()
            
        if ret_temp: current_display_video = resize_frame_width(frame_temp, TARGET_WIDTH)
        accumulateur_vitesse -= 1.0

    # --- LOGIQUE DE FIN DE PARTIE ---
    if video_reset_this_loop:
        last_final_score = total_score
        total_score = 0      # Reset score
        bonus_timer = 0      # Reset bonus
        is_bonus_active = False
        display_final_score_until = time.time() + 2.0 # On affiche pendant 2 secondes

    # 3. ANALYSE ET CALCULS
    current_frame_idx = int(cap_video.get(cv2.CAP_PROP_POS_FRAMES))
    target_landmarks = []
    if current_frame_idx < len(video_data): target_landmarks = video_data[current_frame_idx]

    # Dessin Modèle (Vert)
    if len(target_landmarks) > 0:
        h_ref, w_ref, _ = current_display_video.shape
        ref_points_display = get_landmarks_dict(target_landmarks, w_ref, h_ref)
        for s, e in mp_pose.POSE_CONNECTIONS:
            if s in ref_points_display and e in ref_points_display:
                cv2.line(current_display_video, tuple(ref_points_display[s]), tuple(ref_points_display[e]), (0, 255, 0), 2)

    # 4. SCORING
    current_precision_percent = 0
    
    if results.pose_landmarks:
        user_points = get_landmarks_dict(results.pose_landmarks, w_cam, h_cam)
        ref_points = {}
        if len(target_landmarks) > 0: ref_points = get_landmarks_dict(target_landmarks, w_cam, h_cam)

        accum_score = 0
        bone_count = 0

        for start, end in mp_pose.POSE_CONNECTIONS:
            if start in user_points and end in user_points:
                color = (0, 0, 255)
                if start in ref_points and end in ref_points:
                    v_target = ref_points[end] - ref_points[start]
                    v_user = user_points[end] - user_points[start]
                    score = cosine_similarity(v_target, v_user)
                    
                    accum_score += score
                    bone_count += 1

                    if score > THRES_GOOD: color = (255, 0, 0)
                    elif score > THRES_OKAY: color = (0, 255, 0)
                
                cv2.line(frame_webcam_small, tuple(user_points[start]), tuple(user_points[end]), color, 4)

        # Calcul du pourcentage instantané
        if bone_count > 0:
            avg = accum_score / bone_count
            if avg > MIN_SCORE_DISPLAY:
                current_precision_percent = (avg - MIN_SCORE_DISPLAY) / (1.0 - MIN_SCORE_DISPLAY) * 100
                current_precision_percent = min(100, max(0, current_precision_percent))

    # --- 5. LOGIQUE BONUS (Mise à jour avec dt) ---
    
    # Est-ce qu'on joue bien (> 80%) ?
    if current_precision_percent >= BONUS_THRESHOLD:
        bonus_timer += dt # On remplit la jauge
    else:
        bonus_timer = 0   # Cassé ! On remet à zéro (ou bonus_timer -= dt * 2 pour descendre doucement)

    # Vérification activation bonus
    if bonus_timer >= BONUS_TIME_TO_FILL:
        is_bonus_active = True
        bonus_timer = BONUS_TIME_TO_FILL # On cap à max
        multiplier = 3
    else:
        is_bonus_active = False
        multiplier = 1

    # --- 6. ACCUMULATION POINTS ---
    # On gagne des points basés sur la précision * le multiplicateur
    # On ajoute des points proportionnels au temps écoulé (dt) pour être indépendant des FPS
    points_gained = (current_precision_percent * 10) * multiplier * dt
    total_score += points_gained

    # --- 7. DESSIN INTERFACE ---
    
    # Si on est dans le moment "Fin de partie"
    if time.time() < display_final_score_until:
        # On assombrit l'image
        overlay = frame_webcam_small.copy()
        cv2.rectangle(overlay, (0, 0), (w_cam, h_cam), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, frame_webcam_small, 0.2, 0, frame_webcam_small)
        
        # Texte BRAVO
        cv2.putText(frame_webcam_small, "TERMINE !", (50, h_cam//2 - 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
        cv2.putText(frame_webcam_small, f"SCORE FINAL: {int(last_final_score)}", (50, h_cam//2 + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    else:
        # Jeu normal
        draw_ui(frame_webcam_small, current_precision_percent, total_score, bonus_timer, is_bonus_active, multiplier)

    # Affichage
    cv2.imshow('Modele', current_display_video)
    cv2.imshow('Just Dance AI', frame_webcam_small)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap_video.release()
cap_webcam.release()
cv2.destroyAllWindows()
pose_webcam.close()