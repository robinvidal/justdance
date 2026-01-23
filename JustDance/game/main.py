"""
JUST DANCE AI - Interface 100% OpenCV (stable sur Linux)
Clone de Just Dance avec détection de pose MediaPipe
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import time
import os
import sys

# Initialisation pygame pour l'audio (optionnel)
AUDIO_ENABLED = False
try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    AUDIO_ENABLED = True
except ImportError:
    print("⚠️  pygame non installé - audio désactivé")
    print("   Pour activer: pip install pygame")
except Exception as e:
    print(f"⚠️  Erreur init audio: {e}")

# --- CHEMINS ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

PROCESSED_VIDEOS_DIR = os.path.join(PROJECT_DIR, 'videos', 'processed')
JSON_DIR = os.path.join(PROJECT_DIR, 'data', 'json')
AUDIO_DIR = os.path.join(PROJECT_DIR, 'data', 'audio')
SCORES_FILE = os.path.join(PROJECT_DIR, 'data', 'highscores.json')

# --- COULEURS BGR pour OpenCV ---
COLORS = {
    'orange': (0, 152, 255),
    'blue': (244, 169, 3),
    'pink': (146, 98, 240),
    'green': (106, 187, 102),
    'yellow': (59, 235, 255),
    'red': (54, 67, 244),
    'white': (255, 255, 255),
    'black': (0, 0, 0),
    'dark_bg': (46, 26, 26),
    'gray': (80, 80, 80),
    'light_gray': (150, 150, 150)
}

# --- CONFIGURATION JEU ---
THRES_GOOD = 0.85 
THRES_OKAY = 0.70 
MIN_SCORE_DISPLAY = 0.70
BONUS_THRESHOLD = 80
BONUS_TIME_TO_FILL = 2.0

# Taille de fenêtre
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720


class JustDanceGame:
    def __init__(self):
        # MediaPipe
        self.mp_pose = mp.solutions.pose
        self.pose = None
        
        # Captures
        self.cap_webcam = None
        self.cap_video = None
        
        # Audio
        self.audio_playing = False
        
        # État
        self.state = "menu"  # menu, game, pause, end
        self.selected_song_idx = 0
        self.songs = []
        
        # Variables de jeu
        self.video_data = None
        self.total_score = 0
        self.bonus_timer = 0
        self.is_bonus_active = False
        self.multiplier = 1
        self.current_frame_idx = 0
        self.prev_time = 0
        self.current_precision = 0
        self.video_path = None
        self.json_path = None
        self.is_new_highscore = False  # Flag pour nouveau record
        
        # Highscores
        self.highscores = {}
        self.load_highscores()
        
        # Charger les chansons
        self.load_songs()
        
    def load_highscores(self):
        """Charge les meilleurs scores depuis le fichier JSON"""
        self.highscores = {}
        if os.path.exists(SCORES_FILE):
            try:
                with open(SCORES_FILE, 'r') as f:
                    self.highscores = json.load(f)
            except Exception as e:
                print(f"⚠️  Erreur chargement highscores: {e}")
    
    def save_highscore(self, song_name, score):
        """Sauvegarde un nouveau record si meilleur que l'ancien"""
        current_best = self.highscores.get(song_name, 0)
        if score > current_best:
            self.highscores[song_name] = int(score)
            try:
                with open(SCORES_FILE, 'w') as f:
                    json.dump(self.highscores, f, indent=2)
                return True  # Nouveau record!
            except Exception as e:
                print(f"⚠️  Erreur sauvegarde highscore: {e}")
        return False
    
    def get_highscore(self, song_name):
        """Retourne le meilleur score pour une chanson"""
        return self.highscores.get(song_name, 0)
    
    def load_songs(self):
        """Charge la liste des chansons disponibles"""
        self.songs = []
        if os.path.exists(JSON_DIR):
            for f in os.listdir(JSON_DIR):
                if f.endswith('.json'):
                    name = os.path.splitext(f)[0]
                    self.songs.append(name)
        self.songs.sort()
        
    def find_video_for_song(self, song_name):
        """Trouve la vidéo correspondant à une chanson"""
        if not os.path.exists(PROCESSED_VIDEOS_DIR):
            return None
            
        # Chercher avec différents patterns
        patterns = [
            f"{song_name}_skeleton.mp4",
            f"{song_name}.mp4",
            f"{song_name.upper()}.mp4",
            f"{song_name.upper()}_skeleton.mp4",
            f"{song_name.lower()}.mp4",
        ]
        
        for pattern in patterns:
            video_path = os.path.join(PROCESSED_VIDEOS_DIR, pattern)
            if os.path.exists(video_path):
                return video_path
        
        # Recherche insensible à la casse
        for f in os.listdir(PROCESSED_VIDEOS_DIR):
            if song_name.lower() in f.lower() and f.endswith('.mp4'):
                return os.path.join(PROCESSED_VIDEOS_DIR, f)
        
        return None
    
    def find_audio_for_song(self, song_name):
        """Trouve le fichier audio correspondant à une chanson"""
        if not os.path.exists(AUDIO_DIR):
            return None
            
        # Chercher avec différents patterns
        patterns = [
            f"{song_name}.mp3",
            f"{song_name.upper()}.mp3",
            f"{song_name.lower()}.mp3",
            f"{song_name}_audio.mp3",
        ]
        
        for pattern in patterns:
            audio_path = os.path.join(AUDIO_DIR, pattern)
            if os.path.exists(audio_path):
                return audio_path
        
        # Recherche insensible à la casse
        for f in os.listdir(AUDIO_DIR):
            if song_name.lower() in f.lower() and f.endswith('.mp3'):
                return os.path.join(AUDIO_DIR, f)
        
        return None
    
    def draw_menu(self, frame):
        """Dessine le menu principal"""
        h, w = frame.shape[:2]
        
        # Fond dégradé
        frame[:] = COLORS['dark_bg']
        
        # Titre
        title = "JUST DANCE AI"
        cv2.putText(frame, title, (w//2 - 250, 100), 
                   cv2.FONT_HERSHEY_DUPLEX, 2.5, COLORS['orange'], 4)
        
        subtitle = "Selectionne une musique avec les fleches"
        cv2.putText(frame, subtitle, (w//2 - 280, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['pink'], 2)
        
        # Instructions
        instructions = [
            "HAUT/BAS : Naviguer",
            "ENTREE : Lancer",
            "Q : Quitter"
        ]
        for i, instr in enumerate(instructions):
            cv2.putText(frame, instr, (50, h - 100 + i * 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['light_gray'], 1)
        
        # Liste des chansons
        if not self.songs:
            cv2.putText(frame, "Aucune chanson disponible", (w//2 - 200, h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['red'], 2)
            cv2.putText(frame, "Place des videos dans videos/raw/ et lance preprocess", 
                       (w//2 - 350, h//2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['gray'], 1)
            return
        
        # Calculer la zone d'affichage des chansons
        start_y = 220
        item_height = 60
        visible_items = min(7, len(self.songs))
        
        # Calculer le scroll
        scroll_offset = max(0, self.selected_song_idx - visible_items + 2)
        scroll_offset = min(scroll_offset, max(0, len(self.songs) - visible_items))
        
        for i in range(visible_items):
            idx = i + scroll_offset
            if idx >= len(self.songs):
                break
                
            y = start_y + i * item_height
            song_name = self.songs[idx]
            display_name = song_name.replace('_', ' ').title()
            
            # Couleur de la carte
            card_colors = [COLORS['orange'], COLORS['blue'], COLORS['pink'], COLORS['green']]
            card_color = card_colors[idx % len(card_colors)]
            
            # Fond de la carte
            if idx == self.selected_song_idx:
                # Sélectionné
                cv2.rectangle(frame, (100, y - 10), (w - 100, y + 40), card_color, -1)
                cv2.rectangle(frame, (100, y - 10), (w - 100, y + 40), COLORS['white'], 3)
                text_color = COLORS['white']
                prefix = "> "
            else:
                # Non sélectionné
                cv2.rectangle(frame, (100, y - 10), (w - 100, y + 40), COLORS['gray'], -1)
                cv2.rectangle(frame, (100, y - 10), (w - 100, y + 40), card_color, 2)
                text_color = COLORS['light_gray']
                prefix = "  "
            
            # Texte
            cv2.putText(frame, f"{prefix}{display_name}", (120, y + 22), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2)
            
            # Indicateur vidéo disponible
            video = self.find_video_for_song(song_name)
            status = "[VIDEO]" if video else "[JSON]"
            status_color = COLORS['green'] if video else COLORS['yellow']
            cv2.putText(frame, status, (w - 200, y + 22), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            
            # Meilleur score (grosse police comme le titre)
            best = self.get_highscore(song_name)
            if best > 0:
                best_text = f"{best}"
                cv2.putText(frame, best_text, (w - 380, y + 25), 
                           cv2.FONT_HERSHEY_DUPLEX, 0.8, COLORS['yellow'], 2)
        
        # Indicateur de scroll
        if len(self.songs) > visible_items:
            if scroll_offset > 0:
                cv2.putText(frame, "^", (w//2, start_y - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['white'], 2)
            if scroll_offset + visible_items < len(self.songs):
                cv2.putText(frame, "v", (w//2, start_y + visible_items * item_height + 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['white'], 2)
    
    def draw_pause_menu(self, frame):
        """Dessine le menu pause par-dessus le jeu"""
        h, w = frame.shape[:2]
        
        # Overlay sombre
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), COLORS['black'], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Boîte de menu
        box_w, box_h = 400, 300
        box_x = (w - box_w) // 2
        box_y = (h - box_h) // 2
        
        cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), COLORS['dark_bg'], -1)
        cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), COLORS['orange'], 3)
        
        # Titre
        cv2.putText(frame, "PAUSE", (box_x + 130, box_y + 60), 
                   cv2.FONT_HERSHEY_DUPLEX, 1.8, COLORS['orange'], 3)
        
        # Options
        options = [
            ("R - Reprendre", COLORS['green']),
            ("N - Recommencer", COLORS['blue']),
            ("M - Menu principal", COLORS['red'])
        ]
        
        for i, (text, color) in enumerate(options):
            y = box_y + 120 + i * 50
            cv2.putText(frame, text, (box_x + 80, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    def draw_game_ui(self, frame, webcam_frame):
        """Dessine l'interface de jeu"""
        h, w = frame.shape[:2]
        
        # --- HEADER ---
        # Fond du header
        cv2.rectangle(frame, (0, 0), (w, 70), COLORS['dark_bg'], -1)
        
        # Bouton pause (indicateur)
        cv2.rectangle(frame, (20, 15), (140, 55), COLORS['orange'], -1)
        cv2.putText(frame, "P:PAUSE", (30, 42), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['white'], 2)
        
        # Nom de la chanson
        if self.songs and self.selected_song_idx < len(self.songs):
            song_name = self.songs[self.selected_song_idx].replace('_', ' ').title()
            cv2.putText(frame, song_name, (170, 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS['pink'], 2)
        
        # Score
        score_text = f"SCORE: {int(self.total_score)}"
        if self.multiplier > 1:
            score_text += f" (x{self.multiplier})"
        score_color = COLORS['red'] if self.is_bonus_active else COLORS['yellow']
        cv2.putText(frame, score_text, (w - 350, 45), 
                   cv2.FONT_HERSHEY_DUPLEX, 1.2, score_color, 2)
        
        # --- WEBCAM EN PETIT (bas droite) ---
        if webcam_frame is not None:
            wc_h, wc_w = webcam_frame.shape[:2]
            # Redimensionner
            new_w, new_h = 280, 210
            webcam_small = cv2.resize(webcam_frame, (new_w, new_h))
            
            # Position (bas droite avec marge)
            x_offset = w - new_w - 20
            y_offset = h - new_h - 100
            
            # Bordure
            cv2.rectangle(frame, (x_offset - 3, y_offset - 3), 
                         (x_offset + new_w + 3, y_offset + new_h + 3), COLORS['pink'], 3)
            
            # Placer la webcam
            frame[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = webcam_small
        
        # --- BARRES DE SCORE (en bas, redesign moderne) ---
        self.draw_score_bars(frame)
    
    def draw_score_bars(self, frame):
        """Dessine les barres de précision et bonus avec un design moderne"""
        h, w = frame.shape[:2]
        
        # Zone des barres (fond semi-transparent)
        bar_zone_h = 90
        bar_zone_y = h - bar_zone_h
        
        # Overlay sombre pour la zone des barres
        overlay = frame[bar_zone_y:h, 0:w-320].copy()
        dark_overlay = np.zeros_like(overlay)
        dark_overlay[:] = (30, 20, 20)
        cv2.addWeighted(dark_overlay, 0.7, overlay, 0.3, 0, overlay)
        frame[bar_zone_y:h, 0:w-320] = overlay
        
        # === BARRE DE PRÉCISION ===
        bar_x = 30
        bar_y = bar_zone_y + 15
        bar_w = w - 400
        bar_h = 30
        
        # Texte précision avec pourcentage bien visible
        precision_text = f"PRECISION"
        cv2.putText(frame, precision_text, (bar_x, bar_y + 22), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['white'], 2)
        
        # Valeur pourcentage à droite du texte
        percent_text = f"{int(self.current_precision)}%"
        if self.current_precision > 80:
            percent_color = COLORS['green']
        elif self.current_precision > 50:
            percent_color = COLORS['yellow']
        else:
            percent_color = COLORS['red']
        cv2.putText(frame, percent_text, (bar_x + 140, bar_y + 22), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.8, percent_color, 2)
        
        # Position de la barre (après le texte)
        bar_start_x = bar_x + 220
        actual_bar_w = bar_w - 220
        
        # Fond de la barre avec coins arrondis (simulé)
        cv2.rectangle(frame, (bar_start_x, bar_y), 
                     (bar_start_x + actual_bar_w, bar_y + bar_h), 
                     COLORS['gray'], -1)
        
        # Remplissage avec dégradé de couleur
        fill_w = int(actual_bar_w * (self.current_precision / 100))
        
        if fill_w > 0:
            # Couleur basée sur la précision
            if self.current_precision > 80:
                bar_color = COLORS['green']
            elif self.current_precision > 50:
                bar_color = COLORS['yellow']
            else:
                bar_color = COLORS['red']
            
            cv2.rectangle(frame, (bar_start_x, bar_y), 
                         (bar_start_x + fill_w, bar_y + bar_h), 
                         bar_color, -1)
            
            # Effet de brillance (ligne claire en haut)
            cv2.line(frame, (bar_start_x, bar_y + 3), 
                    (bar_start_x + fill_w, bar_y + 3), 
                    COLORS['white'], 1)
        
        # Contour de la barre
        cv2.rectangle(frame, (bar_start_x, bar_y), 
                     (bar_start_x + actual_bar_w, bar_y + bar_h), 
                     COLORS['white'], 2)
        
        # Marqueurs de seuil (50% et 80%)
        marker_50 = bar_start_x + int(actual_bar_w * 0.5)
        marker_80 = bar_start_x + int(actual_bar_w * 0.8)
        cv2.line(frame, (marker_50, bar_y), (marker_50, bar_y + bar_h), COLORS['light_gray'], 1)
        cv2.line(frame, (marker_80, bar_y), (marker_80, bar_y + bar_h), COLORS['light_gray'], 1)
        
        # === BARRE BONUS / COMBO ===
        bonus_y = bar_y + bar_h + 12
        bonus_h = 20
        
        # Texte bonus
        if self.is_bonus_active:
            bonus_label = "SUPER BONUS x3"
            bonus_label_color = COLORS['red']
            # Animation clignotante (basée sur le temps)
            if int(time.time() * 4) % 2 == 0:
                bonus_label_color = COLORS['yellow']
        else:
            bonus_label = "COMBO"
            bonus_label_color = COLORS['blue']
        
        cv2.putText(frame, bonus_label, (bar_x, bonus_y + 16), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, bonus_label_color, 2)
        
        # Barre bonus (même position que précision)
        bonus_bar_x = bar_start_x
        bonus_bar_w = actual_bar_w
        
        # Fond
        cv2.rectangle(frame, (bonus_bar_x, bonus_y), 
                     (bonus_bar_x + bonus_bar_w, bonus_y + bonus_h), 
                     COLORS['gray'], -1)
        
        # Remplissage
        bonus_ratio = min(self.bonus_timer / BONUS_TIME_TO_FILL, 1.0)
        bonus_fill_w = int(bonus_bar_w * bonus_ratio)
        
        if self.is_bonus_active:
            bonus_color = COLORS['red']
        else:
            bonus_color = COLORS['blue']
        
        if bonus_fill_w > 0:
            cv2.rectangle(frame, (bonus_bar_x, bonus_y), 
                         (bonus_bar_x + bonus_fill_w, bonus_y + bonus_h), 
                         bonus_color, -1)
            
            # Effet brillance
            cv2.line(frame, (bonus_bar_x, bonus_y + 2), 
                    (bonus_bar_x + bonus_fill_w, bonus_y + 2), 
                    COLORS['white'], 1)
        
        # Contour
        cv2.rectangle(frame, (bonus_bar_x, bonus_y), 
                     (bonus_bar_x + bonus_bar_w, bonus_y + bonus_h), 
                     COLORS['white'], 1)
        
        # Indicateur du seuil de bonus (80%)
        threshold_x = bonus_bar_x + int(bonus_bar_w * (BONUS_THRESHOLD / 100))
        cv2.line(frame, (threshold_x, bonus_y - 3), (threshold_x, bonus_y + bonus_h + 3), 
                COLORS['orange'], 2)
    
    def draw_end_screen(self, frame):
        """Dessine l'écran de fin"""
        h, w = frame.shape[:2]
        song_key = self.songs[self.selected_song_idx] if self.songs else ""
        best_score = self.get_highscore(song_key)
        
        # Fond
        frame[:] = COLORS['dark_bg']
        
        # Titre - différent si nouveau record!
        if self.is_new_highscore:
            # Animation clignotante pour nouveau record
            blink = int(time.time() * 3) % 2
            title_color = COLORS['yellow'] if blink else COLORS['orange']
            cv2.putText(frame, "NOUVEAU RECORD", (w//2 - 260, 150), 
                       cv2.FONT_HERSHEY_DUPLEX, 2.2, title_color, 4)
        else:
            cv2.putText(frame, "TERMINE", (w//2 - 150, 150), 
                       cv2.FONT_HERSHEY_DUPLEX, 2.5, COLORS['yellow'], 4)
        
        # Chanson
        if self.songs and self.selected_song_idx < len(self.songs):
            song_name = self.songs[self.selected_song_idx].replace('_', ' ').title()
            cv2.putText(frame, song_name, (w//2 - 150, 220), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS['pink'], 2)
        
        # Boîte de score
        box_w, box_h = 400, 180
        box_x = (w - box_w) // 2
        box_y = 260
        
        # Couleur de la boîte selon record
        border_color = COLORS['yellow'] if self.is_new_highscore else COLORS['orange']
        cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), COLORS['gray'], -1)
        cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), border_color, 3)
        
        cv2.putText(frame, "SCORE FINAL", (box_x + 100, box_y + 45), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS['blue'], 2)
        
        cv2.putText(frame, str(int(self.total_score)), (box_x + 100, box_y + 100), 
                   cv2.FONT_HERSHEY_DUPLEX, 2, COLORS['orange'], 3)
        
        # Meilleur score (toujours affiché)
        if best_score > 0:
            best_text = f"Meilleur: {best_score}"
            best_color = COLORS['yellow'] if self.is_new_highscore else COLORS['light_gray']
            cv2.putText(frame, best_text, (box_x + 115, box_y + 145), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, best_color, 2)
        
        # Options
        cv2.putText(frame, "R - Rejouer", (w//2 - 100, 520), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS['green'], 2)
        cv2.putText(frame, "M - Menu principal", (w//2 - 130, 570), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS['blue'], 2)
    
    def get_landmarks_dict(self, landmarks_list, width, height):
        """Convertit les landmarks en dictionnaire"""
        points = {}
        if hasattr(landmarks_list, 'landmark'):
            for i, lm in enumerate(landmarks_list.landmark):
                if lm.visibility > 0.5:
                    points[i] = np.array([int(lm.x * width), int(lm.y * height)])
        else:
            for i, lm in enumerate(landmarks_list):
                vis = lm.get('vis', 1.0)
                if vis > 0.5:
                    points[i] = np.array([int(lm['x'] * width), int(lm['y'] * height)])
        return points
    
    def cosine_similarity(self, v1, v2):
        """Calcule la similarité cosinus"""
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        if norm_v1 == 0 or norm_v2 == 0:
            return 0
        return np.dot(v1, v2) / (norm_v1 * norm_v2)
    
    def start_game(self):
        """Démarre une partie"""
        if not self.songs:
            return False
        
        song_name = self.songs[self.selected_song_idx]
        self.json_path = os.path.join(JSON_DIR, f"{song_name}.json")
        self.video_path = self.find_video_for_song(song_name)
        self.audio_path = self.find_audio_for_song(song_name)
        
        # Charger JSON
        try:
            with open(self.json_path, 'r') as f:
                self.video_data = json.load(f)
        except Exception as e:
            print(f"Erreur chargement JSON: {e}")
            return False
        
        # Ouvrir webcam
        self.cap_webcam = cv2.VideoCapture(0)
        if not self.cap_webcam.isOpened():
            print("Erreur: Webcam inaccessible")
            return False
        
        # Ouvrir vidéo
        if self.video_path:
            self.cap_video = cv2.VideoCapture(self.video_path)
        
        # Initialiser MediaPipe
        self.pose = self.mp_pose.Pose(static_image_mode=False, model_complexity=0)
        
        # Lancer l'audio
        self.audio_playing = False
        if AUDIO_ENABLED and self.audio_path:
            try:
                pygame.mixer.music.load(self.audio_path)
                pygame.mixer.music.set_volume(0.7)
                pygame.mixer.music.play()
                self.audio_playing = True
                print(f"🎵 Audio: {os.path.basename(self.audio_path)}")
            except Exception as e:
                print(f"⚠️  Erreur audio: {e}")
        elif not self.audio_path:
            print("⚠️  Pas de fichier audio pour cette chanson")
        
        # Reset variables
        self.total_score = 0
        self.bonus_timer = 0
        self.is_bonus_active = False
        self.multiplier = 1
        self.current_frame_idx = 0
        self.prev_time = time.time()
        self.game_start_time = time.time()  # Pour sync audio
        self.current_precision = 0
        
        # Récupérer le FPS de la vidéo pour la synchronisation
        self.video_fps = 30  # Défaut
        if self.cap_video:
            fps = self.cap_video.get(cv2.CAP_PROP_FPS)
            if fps > 0:
                self.video_fps = fps
        
        self.state = "game"
        return True
    
    def stop_game(self):
        """Arrête la partie en cours"""
        # Arrêter l'audio
        if AUDIO_ENABLED and self.audio_playing:
            try:
                pygame.mixer.music.stop()
            except:
                pass
            self.audio_playing = False
        
        if self.cap_webcam:
            self.cap_webcam.release()
            self.cap_webcam = None
        
        if self.cap_video:
            self.cap_video.release()
            self.cap_video = None
        
        if self.pose:
            self.pose.close()
            self.pose = None
    
    def process_game_frame(self):
        """Traite une frame du jeu, retourne (video_frame, webcam_frame, game_ended)"""
        # Temps
        curr_time = time.time()
        dt = curr_time - self.prev_time
        self.prev_time = curr_time
        
        # Webcam
        ret_webcam, frame_webcam = self.cap_webcam.read()
        if not ret_webcam:
            return None, None, True
        
        frame_webcam = cv2.flip(frame_webcam, 1)
        h_cam, w_cam = frame_webcam.shape[:2]
        
        # Détection pose
        img_rgb = cv2.cvtColor(frame_webcam, cv2.COLOR_BGR2RGB)
        results = self.pose.process(img_rgb)
        
        # Vidéo - Synchronisation sur l'audio ou le temps écoulé
        video_frame = None
        game_ended = False
        
        if self.cap_video:
            # Calculer quelle frame on devrait afficher basé sur le temps
            if AUDIO_ENABLED and self.audio_playing:
                # Utiliser le temps de l'audio comme référence
                audio_pos_ms = pygame.mixer.music.get_pos()  # Position en ms
                if audio_pos_ms >= 0:
                    target_frame = int((audio_pos_ms / 1000.0) * self.video_fps)
                else:
                    target_frame = self.current_frame_idx + 1
            else:
                # Sans audio, utiliser le temps écoulé
                elapsed = curr_time - self.game_start_time
                target_frame = int(elapsed * self.video_fps)
            
            # Si on est en retard, sauter des frames pour rattraper
            current_pos = int(self.cap_video.get(cv2.CAP_PROP_POS_FRAMES))
            if target_frame > current_pos + 1:
                # Sauter directement à la bonne frame
                self.cap_video.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            
            ret_video, video_frame = self.cap_video.read()
            if not ret_video:
                game_ended = True
            else:
                self.current_frame_idx = int(self.cap_video.get(cv2.CAP_PROP_POS_FRAMES))
        else:
            elapsed = curr_time - self.game_start_time
            self.current_frame_idx = int(elapsed * 30) % len(self.video_data)
        
        # Landmarks de référence
        target_landmarks = []
        if self.current_frame_idx < len(self.video_data):
            target_landmarks = self.video_data[self.current_frame_idx]
        
        # Calcul du score
        self.current_precision = 0
        
        if results.pose_landmarks:
            user_points = self.get_landmarks_dict(results.pose_landmarks, w_cam, h_cam)
            ref_points = {}
            if target_landmarks:
                ref_points = self.get_landmarks_dict(target_landmarks, w_cam, h_cam)
            
            accum_score = 0
            bone_count = 0
            
            for start, end in self.mp_pose.POSE_CONNECTIONS:
                if start in user_points and end in user_points:
                    color = COLORS['red']
                    
                    if start in ref_points and end in ref_points:
                        v_target = ref_points[end] - ref_points[start]
                        v_user = user_points[end] - user_points[start]
                        score = self.cosine_similarity(v_target, v_user)
                        
                        accum_score += score
                        bone_count += 1
                        
                        if score > THRES_GOOD:
                            color = COLORS['blue']
                        elif score > THRES_OKAY:
                            color = COLORS['green']
                    
                    cv2.line(frame_webcam, tuple(user_points[start]), 
                            tuple(user_points[end]), color, 4)
            
            if bone_count > 0:
                avg = accum_score / bone_count
                if avg > MIN_SCORE_DISPLAY:
                    self.current_precision = (avg - MIN_SCORE_DISPLAY) / (1.0 - MIN_SCORE_DISPLAY) * 100
                    self.current_precision = min(100, max(0, self.current_precision))
        
        # Bonus
        if self.current_precision >= BONUS_THRESHOLD:
            self.bonus_timer += dt
        else:
            self.bonus_timer = 0
        
        if self.bonus_timer >= BONUS_TIME_TO_FILL:
            self.is_bonus_active = True
            self.bonus_timer = BONUS_TIME_TO_FILL
            self.multiplier = 3
        else:
            self.is_bonus_active = False
            self.multiplier = 1
        
        # Points
        points_gained = (self.current_precision * 10) * self.multiplier * dt
        self.total_score += points_gained
        
        return video_frame, frame_webcam, game_ended
    
    def run(self):
        """Boucle principale"""
        cv2.namedWindow('Just Dance AI', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Just Dance AI', WINDOW_WIDTH, WINDOW_HEIGHT)
        
        print("\n=== JUST DANCE AI ===")
        print("Controles:")
        print("  MENU: Fleches Haut/Bas, Entree pour jouer, Q pour quitter")
        print("  JEU: P pour pause")
        print("  PAUSE: R reprendre, N recommencer, M menu")
        print("========================\n")
        
        while True:
            # Créer une frame de base
            display_frame = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
            
            # === MENU ===
            if self.state == "menu":
                self.draw_menu(display_frame)
                
                cv2.imshow('Just Dance AI', display_frame)
                key = cv2.waitKey(30) & 0xFF
                
                if key == ord('q') or key == 27:  # Q ou ESC
                    break
                elif key == 82 or key == 0:  # Flèche haut
                    if self.songs:
                        self.selected_song_idx = (self.selected_song_idx - 1) % len(self.songs)
                elif key == 84 or key == 1:  # Flèche bas
                    if self.songs:
                        self.selected_song_idx = (self.selected_song_idx + 1) % len(self.songs)
                elif key == 13 or key == 10:  # Entrée
                    if self.songs:
                        self.start_game()
            
            # === JEU ===
            elif self.state == "game":
                video_frame, webcam_frame, game_ended = self.process_game_frame()
                
                if game_ended:
                    self.stop_game()
                    # Sauvegarder le score et vérifier si nouveau record
                    song_key = self.songs[self.selected_song_idx] if self.songs else ""
                    self.is_new_highscore = self.save_highscore(song_key, self.total_score)
                    self.state = "end"
                    continue
                
                # Afficher la vidéo en grand
                if video_frame is not None:
                    # Redimensionner la vidéo pour remplir la fenêtre
                    video_frame = cv2.resize(video_frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
                    display_frame = video_frame.copy()
                else:
                    display_frame[:] = COLORS['dark_bg']
                
                # Dessiner l'UI par-dessus
                self.draw_game_ui(display_frame, webcam_frame)
                
                cv2.imshow('Just Dance AI', display_frame)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('p') or key == ord('P'):
                    self.state = "pause"
                    # Mettre l'audio en pause
                    if AUDIO_ENABLED and self.audio_playing:
                        try:
                            pygame.mixer.music.pause()
                        except:
                            pass
                elif key == ord('q') or key == 27:
                    self.stop_game()
                    self.state = "menu"
            
            # === PAUSE ===
            elif self.state == "pause":
                # Afficher la dernière frame avec le menu pause
                if video_frame is not None:
                    display_frame = cv2.resize(video_frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
                else:
                    display_frame[:] = COLORS['dark_bg']
                
                self.draw_game_ui(display_frame, webcam_frame)
                self.draw_pause_menu(display_frame)
                
                cv2.imshow('Just Dance AI', display_frame)
                key = cv2.waitKey(30) & 0xFF
                
                if key == ord('r') or key == ord('R'):
                    self.prev_time = time.time()
                    self.state = "game"
                    # Reprendre l'audio
                    if AUDIO_ENABLED and self.audio_playing:
                        try:
                            pygame.mixer.music.unpause()
                        except:
                            pass
                elif key == ord('n') or key == ord('N'):
                    self.stop_game()
                    self.start_game()
                elif key == ord('m') or key == ord('M'):
                    self.stop_game()
                    self.state = "menu"
            
            # === FIN ===
            elif self.state == "end":
                self.draw_end_screen(display_frame)
                
                cv2.imshow('Just Dance AI', display_frame)
                key = cv2.waitKey(30) & 0xFF
                
                if key == ord('r') or key == ord('R'):
                    self.start_game()
                elif key == ord('m') or key == ord('M'):
                    self.state = "menu"
                elif key == ord('q') or key == 27:
                    break
        
        # Nettoyage
        self.stop_game()
        cv2.destroyAllWindows()


def main():
    game = JustDanceGame()
    game.run()


if __name__ == "__main__":
    main()
