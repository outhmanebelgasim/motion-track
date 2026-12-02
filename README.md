# MotionTrack

Projet 1 — Estimation du mouvement d'un objet unique. Application scientifique de bureau en Python, développée par Outhmane BELGASIM.

## Objectif

Estimer le champ de mouvement d'un objet dans une séquence d'images, extraire sa trajectoire globale et étudier sa vitesse et sa direction. Les expériences examineront l'influence de la rigidité, des petits déplacements et de l'éclairage constant. Les objets déformables feront uniquement l'objet d'observations qualitatives.

Deux modes sont prévus : l'analyse d'une vidéo locale et un laboratoire d'expériences synthétiques avec vérité terrain. L'interface prévue comportera Accueil, Analyse vidéo, Laboratoire scientifique et Résultats. Les algorithmes ciblés sont Shi–Tomasi, Lucas–Kanade pyramidal et Farnebäck.

## État du projet

Phase 05 : laboratoire scientifique reproductible avec vidéos synthétiques, vérité terrain des objets rigides, six scénarios contrôlés et comparaison des méthodes. L'interface PySide6 et les graphiques scientifiques avancés restent à réaliser.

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

## Laboratoire scientifique

```bash
.venv/bin/python main.py --experiment reference --headless --seed 17 --output-dir outputs/metrics/essai_reference
.venv/bin/python main.py --experiment displacement --headless --seed 17 --output-dir outputs/metrics/essai_deplacement
.venv/bin/python main.py --experiment illumination --headless --seed 17 --output-dir outputs/metrics/essai_lumiere
.venv/bin/python main.py --experiment rigidity --headless --seed 17 --output-dir outputs/metrics/essai_rigidite
.venv/bin/python main.py --experiment stationary --headless --seed 17 --output-dir outputs/metrics/essai_immobile
.venv/bin/python main.py --experiment variable-speed --headless --seed 17 --output-dir outputs/metrics/essai_vitesse
.venv/bin/python main.py --experiment all --headless --seed 17 --output-dir outputs/metrics/essai_complet
```

Chaque scénario crée ses vidéos MJPG, paramètres JSON, mesures CSV et vues essentielles. Le fichier `comparison_summary.csv` regroupe les six scénarios avec `all`. Les objets déformables n'ont pas de vérité terrain de translation rigide ni de classement quantitatif. `NA` indique une valeur indisponible. Choisir un nouveau dossier à chaque exécution : les sorties existantes ne sont pas écrasées. La méthode et les résultats de référence sont détaillés dans [docs/experiments.md](docs/experiments.md).

## Organisation

`core/` contient la lecture et l'analyse vidéo, `visualization/` les rendus, `experiments/` le laboratoire et `gui/` accueillera l'interface PySide6. `data/` reçoit les vidéos sources et `outputs/` les résultats. La méthode et les résultats expérimentaux sont dans `docs/`.

Licence MIT : voir [LICENSE](LICENSE).
