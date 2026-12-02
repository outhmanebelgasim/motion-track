# MotionTrack

Projet 1 — Estimation du mouvement d'un objet unique. Application scientifique de bureau en Python, développée par Outhmane BELGASIM.

## Objectif

Estimer le champ de mouvement d'un objet dans une séquence d'images, extraire sa trajectoire globale et étudier sa vitesse et sa direction. Les expériences examineront l'influence de la rigidité, des petits déplacements et de l'éclairage constant. Les objets déformables feront uniquement l'objet d'observations qualitatives.

Deux modes sont prévus : l'analyse d'une vidéo locale et un laboratoire d'expériences synthétiques avec vérité terrain. L'interface prévue comportera Accueil, Analyse vidéo, Laboratoire scientifique et Résultats. Les algorithmes ciblés sont Shi–Tomasi, Lucas–Kanade pyramidal et Farnebäck.

## État du projet

Phase 04 : analyse incrémentale d'une vidéo entière, propagation indépendante des ROI, trajectoires et mesures cinématiques pour Lucas–Kanade et Farnebäck. L'interface PySide6 et le laboratoire scientifique complet ne sont pas encore implémentés.

## Installation (Fedora Linux)

Python 3.14 et un environnement virtuel `.venv` sont utilisés ici. Depuis la racine du dépôt :

```bash
python3 -m venv .venv  # uniquement si .venv n'existe pas
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --help
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

Sous Fedora, l'import de PySide6 peut nécessiter les bibliothèques système X11/XCB, même sans ouvrir de fenêtre.

## Démonstration vidéo

```bash
.venv/bin/python main.py --video data/real/sample.mp4
.venv/bin/python main.py --video data/real/sample.mp4 --roi 100 120 150 100
.venv/bin/python main.py --video data/real/sample.mp4 --roi 100 120 150 100 --headless
.venv/bin/python main.py --video data/real/sample.mp4 --roi 100 120 150 100 --algorithm lucas-kanade --headless
.venv/bin/python main.py --video data/real/sample.mp4 --roi 100 120 150 100 --algorithm farneback --headless
.venv/bin/python main.py --video data/real/sample.mp4 --roi 100 120 150 100 --algorithm both --headless --output-dir outputs/figures/demo
.venv/bin/python main.py --video data/real/sample.mp4 --roi 100 120 150 100 --algorithm both --full-analysis --headless --output-dir outputs/figures/trajectoires
```

Sans `--roi`, une fenêtre OpenCV permet de tracer un rectangle sur la première image (Entrée ou Espace pour valider, Échap pour annuler). La fenêtre nécessite un affichage et un backend OpenCV compatibles. Avec `--headless`, `--roi X Y LARGEUR HAUTEUR` est obligatoire. Les coordonnées sont toujours exprimées dans l'image originale ; un éventuel redimensionnement sert uniquement à l'affichage. Les métadonnées manquantes, notamment le FPS, sont affichées comme indisponibles.

`--algorithm` accepte `lucas-kanade`, `farneback` ou `both`. Sans cet argument, le comportement vidéo de la phase 02 est conservé. Le masque de ROI limite les points Shi–Tomasi et les vecteurs denses analysés à l'objet. `--output-dir` enregistre les vues de démonstration sans écraser les fichiers existants ; `--magnitude-scale` fixe le nombre de pixels de déplacement correspondant à la luminosité maximale de la vue HSV (5 par défaut). Une estimation impossible est indiquée explicitement.

Avec `--full-analysis`, toutes les images sont traitées une à une. Chaque méthode possède sa propre trajectoire et sa propre ROI. Le programme rapporte position, vitesses, distance parcourue, déplacement global, échecs et taux de suivi ; le dossier de sortie reçoit une image finale annotée par méthode. La vitesse utilise la cadence de la vidéo source et reste indisponible si celle-ci est invalide. Une perte de suivi arrête la trajectoire de la méthode concernée : aucune distance n'est ajoutée pendant les intervalles inconnus.

## Organisation

`core/` contient la lecture vidéo et contiendra l'analyse, `visualization/` les rendus, `experiments/` le laboratoire et `gui/` l'interface PySide6. `data/` recevra les vidéos sources et `outputs/` les résultats. La méthode et le plan expérimental sont dans `docs/`.

Licence MIT : voir [LICENSE](LICENSE).
