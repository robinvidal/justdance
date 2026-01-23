# JustDance - README principal
Pour utiliser le jeu voir le Readme.md du dossier JustDance. [lien vers ce Readme](./JustDance/README.md)


# JustDance - test et outils divers
Pour jouer il faut soit utiliser les vidéos actuelles et simplement lancer le fichier DANCE.py.
Soit on peut autrement importer une vidéo via video-to-json.py. Cela extrait le squelette humain de la vidéo via mediapipe (bibliothèque Google).

On a :
imitation_pose.py qui est comme le Just Dance sans score où il faut simplement une pose (une image).
raw_pic_converter.py qui convertit une image en image squelette.
rawpic_to_json.py qui convertit une image en json.
rawvideo_converter.py qui convertit une vidéo brute en vidéo avec squelette.
test_live.py qui sert à tester avec notre webcam la détection du squelette.
test_photo.py pareil mais sur une photo.
video_et_live qui affiche à la fois une vidéo squelette et notre vidéo en squelette.

Les bâtons sont rouges en dessous de 70% de précision, ensuite verts puis bleus au-delà de 85%.
La précision est calculée via cosine_similarity().
La vidéo est accélérée en X3 car elle paraissait extrêmement lente (je ne sais pas trop pourquoi).
