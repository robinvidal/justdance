"""
Test de configuration - Vérifie que MediaPipe et la webcam fonctionnent correctement.
Lance ce fichier pour vérifier ton installation avant de jouer.
"""

import sys

def test_imports():
    """Test des imports nécessaires"""
    print("=" * 50)
    print("TEST 1: Vérification des dépendances")
    print("=" * 50)
    
    errors = []
    
    # Test MediaPipe
    try:
        import mediapipe as mp
        print(f"✅ MediaPipe installé (version: {mp.__version__})")
    except ImportError as e:
        print(f"❌ MediaPipe non installé")
        errors.append("mediapipe")
    
    # Test OpenCV
    try:
        import cv2
        print(f"✅ OpenCV installé (version: {cv2.__version__})")
    except ImportError as e:
        print(f"❌ OpenCV non installé")
        errors.append("opencv-python")
    
    # Test NumPy
    try:
        import numpy as np
        print(f"✅ NumPy installé (version: {np.__version__})")
    except ImportError as e:
        print(f"❌ NumPy non installé")
        errors.append("numpy")
    
    if errors:
        print(f"\n⚠️  Installe les dépendances manquantes avec:")
        print(f"   pip install {' '.join(errors)}")
        return False
    
    print("\n✅ Toutes les dépendances sont installées !")
    return True


def test_webcam():
    """Test de la webcam"""
    import cv2
    
    print("\n" + "=" * 50)
    print("TEST 2: Vérification de la webcam")
    print("=" * 50)
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Impossible d'ouvrir la webcam (index 0)")
        print("   Essaie de vérifier que ta webcam est branchée/activée")
        cap.release()
        return False
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret or frame is None:
        print("❌ La webcam s'ouvre mais ne retourne pas d'image")
        return False
    
    h, w = frame.shape[:2]
    print(f"✅ Webcam fonctionnelle ! Résolution: {w}x{h}")
    return True


def test_mediapipe_pose():
    """Test de la détection de pose MediaPipe"""
    import cv2
    import mediapipe as mp
    
    print("\n" + "=" * 50)
    print("TEST 3: Détection de pose MediaPipe")
    print("=" * 50)
    
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=0)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Webcam inaccessible pour ce test")
        return False
    
    print("📷 Capture d'une frame pour test...")
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("❌ Impossible de capturer une frame")
        return False
    
    # Test détection
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    pose.close()
    
    if results.pose_landmarks:
        nb_points = len(results.pose_landmarks.landmark)
        print(f"✅ Détection réussie ! {nb_points} points détectés")
    else:
        print("⚠️  Aucune pose détectée (assure-toi d'être visible devant la caméra)")
        print("   Ce n'est pas une erreur si tu n'étais pas devant la webcam.")
    
    return True


def test_webcam_live():
    """Test interactif avec affichage en direct"""
    import cv2
    import mediapipe as mp
    
    print("\n" + "=" * 50)
    print("TEST 4: Affichage en direct (optionnel)")
    print("=" * 50)
    print("Appuie sur 'q' pour quitter, 'ESPACE' pour lancer le test live")
    
    response = input("\nLancer le test live ? (o/n): ").strip().lower()
    if response != 'o':
        print("Test live ignoré.")
        return True
    
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=0)
    cap = cv2.VideoCapture(0)
    
    print("🎥 Fenêtre ouverte - Appuie sur 'q' pour fermer")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)  # Miroir
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)
            )
            cv2.putText(frame, "Pose detectee!", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Aucune pose...", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Test MediaPipe - Appuie sur Q pour quitter', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    
    print("✅ Test live terminé !")
    return True


def main():
    print("\n" + "🎮 " * 20)
    print("   JUST DANCE AI - TEST DE CONFIGURATION")
    print("🎮 " * 20 + "\n")
    
    # Test 1: Imports
    if not test_imports():
        print("\n❌ Échec: Installe d'abord les dépendances")
        sys.exit(1)
    
    # Test 2: Webcam
    if not test_webcam():
        print("\n❌ Échec: Problème de webcam")
        sys.exit(1)
    
    # Test 3: MediaPipe
    if not test_mediapipe_pose():
        print("\n❌ Échec: Problème MediaPipe")
        sys.exit(1)
    
    # Test 4: Live (optionnel)
    test_webcam_live()
    
    print("\n" + "=" * 50)
    print("🎉 TOUS LES TESTS SONT PASSÉS !")
    print("=" * 50)
    print("\nTu peux maintenant lancer le jeu avec:")
    print("   python JustDance/game/main.py")
    print()


if __name__ == "__main__":
    main()
