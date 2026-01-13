import mediapipe as mp 
import matplotlib.pyplot as plt
import matplotlib.image as pimg
import numpy as np

# Initialisation
mp_pose = mp.solutions.pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils 

# 1. Chargement de l'image
raw_img = pimg.imread('ronaldo.jpeg')

# 2. CORRECTION : On fait une copie modifiable pour pouvoir dessiner dessus
img = raw_img.copy()

# 3. Détection
results = mp_pose.process(img)

# On vérifie si on a trouvé quelque chose avant de dessiner
if results.pose_landmarks:
    print("Squelette trouvé ! Dessin en cours...")
    
    mp_drawing.draw_landmarks(
        img, 
        results.pose_landmarks, 
        mp.solutions.pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=4, circle_radius=2), # Couleur des points
        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=4, circle_radius=2)  # Couleur des liens
    )
else:
    print("Pas de squelette détecté.")

# 4. Affichage
plt.figure(figsize=(10,10))
plt.imshow(img)
plt.axis('off') # Enlève les axes moches
plt.show()      # Indispensable pour voir la fenêtre