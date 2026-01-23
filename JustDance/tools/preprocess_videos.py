"""
Script de prétraitement des vidéos.
- Lit les vidéos du dossier videos/raw/
- Extrait les poses avec MediaPipe
- Génère les fichiers JSON dans data/json/
- Crée une vidéo avec squelette dans videos/processed/
- Extrait l'audio en MP3 dans data/audio/
"""

import cv2
import mediapipe as mp
import json
import os
import sys
import subprocess
import shutil

# --- CONFIGURATION ---
# Chemins relatifs depuis ce fichier
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

RAW_VIDEOS_DIR = os.path.join(PROJECT_DIR, 'videos', 'raw')
PROCESSED_VIDEOS_DIR = os.path.join(PROJECT_DIR, 'videos', 'processed')
JSON_OUTPUT_DIR = os.path.join(PROJECT_DIR, 'data', 'json')
AUDIO_OUTPUT_DIR = os.path.join(PROJECT_DIR, 'data', 'audio')

# Extensions vidéo supportées
VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.webm')


def ensure_directories():
    """Crée les dossiers nécessaires s'ils n'existent pas"""
    os.makedirs(RAW_VIDEOS_DIR, exist_ok=True)
    os.makedirs(PROCESSED_VIDEOS_DIR, exist_ok=True)
    os.makedirs(JSON_OUTPUT_DIR, exist_ok=True)
    os.makedirs(AUDIO_OUTPUT_DIR, exist_ok=True)


def check_ffmpeg():
    """Vérifie si ffmpeg est installé"""
    return shutil.which('ffmpeg') is not None


def extract_audio(video_path, audio_output):
    """Extrait l'audio d'une vidéo en MP3 avec ffmpeg"""
    if not check_ffmpeg():
        return False
    
    try:
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-vn',
            '-acodec', 'libmp3lame',
            '-ab', '192k',
            '-ar', '44100',
            audio_output
        ]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        
        return result.returncode == 0 and os.path.exists(audio_output)
    except Exception as e:
        print(f"   Erreur extraction audio: {e}")
        return False


def get_video_files():
    """Retourne la liste des vidéos à traiter dans le dossier raw"""
    if not os.path.exists(RAW_VIDEOS_DIR):
        return []
    
    videos = []
    for filename in os.listdir(RAW_VIDEOS_DIR):
        if filename.lower().endswith(VIDEO_EXTENSIONS):
            videos.append(filename)
    
    return sorted(videos)


def process_video(video_filename, generate_skeleton_video=True, extract_audio_file=True):
    """
    Traite une vidéo :
    1. Extrait les poses frame par frame
    2. Sauvegarde les données en JSON
    3. (Optionnel) Génère une vidéo avec le squelette superposé
    4. (Optionnel) Extrait l'audio en MP3
    """
    input_path = os.path.join(RAW_VIDEOS_DIR, video_filename)
    base_name = os.path.splitext(video_filename)[0]
    
    json_output = os.path.join(JSON_OUTPUT_DIR, f"{base_name}.json")
    video_output = os.path.join(PROCESSED_VIDEOS_DIR, f"{base_name}_skeleton.mp4")
    audio_output = os.path.join(AUDIO_OUTPUT_DIR, f"{base_name}.mp3")
    
    print(f"\n{'='*60}")
    print(f"📹 Traitement: {video_filename}")
    print(f"{'='*60}")
    
    # Initialisation MediaPipe
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,  # Précision maximale
        min_detection_confidence=0.5
    )
    
    # Ouverture vidéo
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Erreur: Impossible d'ouvrir {input_path}")
        return False
    
    # Infos vidéo
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"   Résolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Frames: {total_frames}")
    
    # Préparation de l'écriture vidéo (optionnel)
    video_writer = None
    if generate_skeleton_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_output, fourcc, fps, (width, height))
    
    # Traitement frame par frame
    all_frames_data = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Conversion et détection
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        # Extraction des landmarks
        frame_landmarks = []
        if results.pose_landmarks:
            for i, lm in enumerate(results.pose_landmarks.landmark):
                point = {
                    "id": i,
                    "x": round(lm.x, 4),
                    "y": round(lm.y, 4),
                    "z": round(lm.z, 4),
                    "vis": round(lm.visibility, 2)
                }
                frame_landmarks.append(point)
            
            # Dessin du squelette sur la frame (pour la vidéo processed)
            if video_writer:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
                )
        
        all_frames_data.append(frame_landmarks)
        
        if video_writer:
            video_writer.write(frame)
        
        frame_count += 1
        if frame_count % 100 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"   Progression: {frame_count}/{total_frames} ({progress:.1f}%)")
    
    # Nettoyage
    cap.release()
    if video_writer:
        video_writer.release()
    pose.close()
    
    # Sauvegarde JSON
    print(f"   💾 Sauvegarde JSON: {json_output}")
    with open(json_output, 'w') as f:
        json.dump(all_frames_data, f)
    
    # Stats
    frames_with_pose = sum(1 for f in all_frames_data if len(f) > 0)
    detection_rate = (frames_with_pose / total_frames) * 100 if total_frames > 0 else 0
    
    print(f"\n   ✅ Terminé !")
    print(f"   📊 Taux de détection: {detection_rate:.1f}% ({frames_with_pose}/{total_frames} frames)")
    print(f"   📁 JSON: {json_output}")
    if generate_skeleton_video:
        print(f"   🎬 Vidéo: {video_output}")
    
    # Extraction audio
    if extract_audio_file:
        print(f"   🎵 Extraction audio...")
        if extract_audio(input_path, audio_output):
            print(f"   🎵 Audio: {audio_output}")
        else:
            print(f"   ⚠️  Pas d'audio extrait (vidéo sans son ou ffmpeg manquant)")
    
    return True


def main():
    print("\n" + "🎬 " * 20)
    print("   JUST DANCE AI - PRÉTRAITEMENT DES VIDÉOS")
    print("🎬 " * 20)
    
    # Création des dossiers
    ensure_directories()
    
    # Liste des vidéos
    videos = get_video_files()
    
    if not videos:
        print(f"\n⚠️  Aucune vidéo trouvée dans: {RAW_VIDEOS_DIR}")
        print(f"\n📝 Instructions:")
        print(f"   1. Place tes vidéos de danse dans le dossier:")
        print(f"      {RAW_VIDEOS_DIR}")
        print(f"   2. Formats supportés: {', '.join(VIDEO_EXTENSIONS)}")
        print(f"   3. Relance ce script")
        return
    
    print(f"\n📋 Vidéos à traiter ({len(videos)}):")
    for i, v in enumerate(videos, 1):
        print(f"   {i}. {v}")
    
    # Confirmation
    print(f"\n⏳ Le traitement peut prendre plusieurs minutes par vidéo.")
    response = input("Continuer ? (o/n): ").strip().lower()
    
    if response != 'o':
        print("Annulé.")
        return
    
    # Demander si on génère les vidéos avec squelette
    generate_videos = input("Générer les vidéos avec squelette ? (o/n, défaut: o): ").strip().lower()
    generate_skeleton = generate_videos != 'n'
    
    # Vérifier ffmpeg pour l'audio
    if check_ffmpeg():
        print("✅ ffmpeg détecté - extraction audio activée")
        extract_audio_enabled = True
    else:
        print("⚠️  ffmpeg non trouvé - extraction audio désactivée")
        print("   Pour activer: sudo apt install ffmpeg")
        extract_audio_enabled = False
    
    # Traitement
    success_count = 0
    for video in videos:
        if process_video(video, generate_skeleton_video=generate_skeleton, extract_audio_file=extract_audio_enabled):
            success_count += 1
    
    # Résumé
    print("\n" + "=" * 60)
    print(f"🎉 TRAITEMENT TERMINÉ")
    print(f"   {success_count}/{len(videos)} vidéos traitées avec succès")
    print("=" * 60)
    
    print(f"\n📁 Fichiers générés:")
    print(f"   JSON (pour le jeu): {JSON_OUTPUT_DIR}")
    if generate_skeleton:
        print(f"   Vidéos (preview):   {PROCESSED_VIDEOS_DIR}")
    if extract_audio_enabled:
        print(f"   Audio (musique):    {AUDIO_OUTPUT_DIR}")
    
    print(f"\n🎮 Tu peux maintenant jouer avec ces vidéos !")


if __name__ == "__main__":
    main()
