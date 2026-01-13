import cv2
import mediapipe as mp
import time

# --- CONFIGURATION ---
VIDEO_FILE = 'VIDEOS/danse_squelette_.avi'
TARGET_WIDTH = 640

# --- REGLAGE VITESSE (FLOAT) ---
# 1.0 = Vitesse normale
# 1.5 = +50% plus rapide
# 2.0 = 2x plus rapide
VITESSE_VIDEO = 1.8

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

pose_webcam = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap_video = cv2.VideoCapture(VIDEO_FILE)
cap_webcam = cv2.VideoCapture(0)

if not cap_video.isOpened() or not cap_webcam.isOpened():
    print("Erreur fichiers.")
    exit()

cv2.namedWindow('Modele', cv2.WINDOW_NORMAL)
cv2.namedWindow('Toi', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Modele', TARGET_WIDTH, 480)
cv2.resizeWindow('Toi', TARGET_WIDTH, 480)
cv2.moveWindow('Modele', 50, 100)
cv2.moveWindow('Toi', 50 + TARGET_WIDTH + 20, 100)

def resize_frame_width(frame, width):
    h, w = frame.shape[:2]
    scale = width / w
    return cv2.resize(frame, (width, int(h * scale)))

def process_webcam(detector, frame):
    frame_small = resize_frame_width(frame, TARGET_WIDTH)
    frame_flipped = cv2.flip(frame_small, 1)
    
    image_rgb = cv2.cvtColor(frame_flipped, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    results = detector.process(image_rgb)
    image_rgb.flags.writeable = True
    
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame_flipped, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
        )
    return frame_flipped

# --- CORRECTION : INITIALISATION AVANT LA BOUCLE ---
# On lit la première image tout de suite pour éviter l'écran noir
ret_init, frame_init = cap_video.read()
if ret_init:
    current_display_video = resize_frame_width(frame_init, TARGET_WIDTH)
else:
    print("La vidéo semble vide !")
    exit()

accumulateur_vitesse = 0.0
pTime = 0

print("C'est parti !")

while True:
    # --- PARTIE 1 : WEBCAM (Le maître du temps) ---
    ret_webcam, frame_webcam = cap_webcam.read()
    if not ret_webcam: break

    # On traite ta webcam
    display_webcam = process_webcam(pose_webcam, frame_webcam)

    # --- PARTIE 2 : VIDÉO MODÈLE (Synchronisation) ---
    # On ajoute la vitesse au réservoir
    accumulateur_vitesse += VITESSE_VIDEO
    
    # Tant qu'on a au moins "1.0" image à lire dans le réservoir, on avance
    images_lues_ce_tour = 0
    while accumulateur_vitesse >= 1.0:
        ret_temp, frame_temp = cap_video.read()
        
        # Gestion de la boucle (Loop)
        if not ret_temp: 
            cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_temp, frame_temp = cap_video.read()
        
        # On met à jour l'image à afficher
        if ret_temp:
            current_display_video = resize_frame_width(frame_temp, TARGET_WIDTH)
        
        accumulateur_vitesse -= 1.0
        images_lues_ce_tour += 1

    # --- AFFICHAGE ---
    # On affiche 'current_display_video' qui contient soit la nouvelle image, 
    # soit l'ancienne si on n'a pas avancé ce tour-ci.
    cv2.imshow('Modele', current_display_video)

    # FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    cv2.putText(display_webcam, f"FPS: {int(fps)}", (20, 50), 
                cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
    
    cv2.imshow('Toi', display_webcam)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap_video.release()
cap_webcam.release()
cv2.destroyAllWindows()
pose_webcam.close()