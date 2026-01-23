# 🕺 Just Dance AI

Clone de Just Dance utilisant la vision par ordinateur (MediaPipe) pour détecter les poses et calculer un score de précision.

## 📁 Structure du projet

```
JustDance/
├── tests/
│   └── test_setup.py          # Test de configuration (MediaPipe + webcam)
├── videos/
│   ├── raw/                   # ⬅️ Place tes vidéos ici
│   └── processed/             # Vidéos avec squelette (générées)
├── data/
│   ├── json/                  # Fichiers JSON des poses (générés)
│   ├── audio/                 # Fichiers MP3 extraits (générés)
│   └── highscores.json        # Meilleurs scores (généré)
├── game/
│   └── main.py                # 🎮 Jeu principal
└── tools/
    └── preprocess_videos.py   # Script de prétraitement
```

## 🚀 Installation

### 1. Créer l'environnement virtuel

```bash
# Se placer dans le dossier du projet
cd JustDance

# Créer l'environnement
python3 -m venv venv

# Activer l'environnement
source venv/bin/activate   # Linux/Mac
# ou
venv\Scripts\activate      # Windows
```

### 2. Installer les dépendances Python

```bash
pip install -r requirements.txt
```

### 3. (Optionnel) Installer ffmpeg pour l'audio

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# Arch Linux
sudo pacman -S ffmpeg

# Mac
brew install ffmpeg
```

## 🔧 Utilisation

> ⚠️ **Important** : Active toujours l'environnement virtuel avant de lancer les scripts !
> ```bash
> source venv/bin/activate
> ```

### 1. Vérifier l'installation

```bash
python tests/test_setup.py
```

### 2. Ajouter une vidéo de danse

1. Place ta vidéo dans `videos/raw/`
2. Lance le prétraitement:
   ```bash
   python tools/preprocess_videos.py
   ```
   Cela génère :
   - `data/json/<nom>.json` - Poses de chaque frame
   - `videos/processed/<nom>_skeleton.mp4` - Vidéo avec squelette
   - `data/audio/<nom>.mp3` - Audio extrait (si ffmpeg installé)

### 3. Jouer !

```bash
python game/main.py
```

## 🎮 Contrôles

### Menu
- **↑/↓** : Naviguer dans les chansons
- **Entrée** : Lancer la chanson
- **Q** : Quitter

### En jeu
- **P** : Pause

### Pause
- **R** : Reprendre
- **N** : Recommencer
- **M** : Retour au menu

### Fin de partie
- **R** : Rejouer
- **M** : Retour au menu

## 📊 Scoring

| Couleur | Précision |
|---------|-----------|
| 🔴 Rouge | < 70% |
| 🟢 Vert | 70-85% |
| 🔵 Bleu | > 85% |

**Bonus x3** : Maintiens > 80% de précision pendant 2 secondes !

Les **meilleurs scores** sont sauvegardés automatiquement.

## 📝 Notes techniques

- La précision est calculée via la **similarité cosinus** entre les vecteurs des membres
- MediaPipe détecte 33 points du squelette humain
- Les fichiers JSON stockent les coordonnées normalisées (0-1) pour chaque frame
- Interface 100% OpenCV (pas de Tkinter) pour éviter les segfaults sur Linux
- Audio synchronisé avec la vidéo via pygame.mixer
