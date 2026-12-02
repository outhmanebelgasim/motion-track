# MotionTrack

Projet 1 — Estimation du mouvement d'un objet unique. Application scientifique de bureau en Python, développée par Outhmane BELGASIM.

## Objectif

Estimer le champ de mouvement d'un objet dans une séquence d'images, extraire sa trajectoire globale et étudier sa vitesse et sa direction. Les expériences examineront l'influence de la rigidité, des petits déplacements et de l'éclairage constant. Les objets déformables feront uniquement l'objet d'observations qualitatives.

Deux modes sont prévus : l'analyse d'une vidéo locale et un laboratoire d'expériences synthétiques avec vérité terrain. L'interface prévue comportera Accueil, Analyse vidéo, Laboratoire scientifique et Résultats. Les algorithmes ciblés sont Shi–Tomasi, Lucas–Kanade pyramidal et Farnebäck.

## État du projet

Phase 06 : figures scientifiques réutilisables, export CSV/JSON, vidéos annotées et comparaisons visuelles des six scénarios. Le moteur et les exports fonctionnent sans PySide6 ; l'interface reste à réaliser.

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

## Figures et exports scientifiques

```bash
.venv/bin/python main.py --experiment reference --headless --seed 17 --export-all --output-dir outputs/metrics/phase06_reference_experiment
.venv/bin/python main.py --video outputs/metrics/phase06_reference_experiment/E01_reference/reference/video.avi --roi 40 40 48 48 --algorithm both --full-analysis --headless --export-all --output-dir outputs/metrics/phase06_analysis_demo
.venv/bin/python main.py --experiment all --headless --seed 17 --export-all --output-dir outputs/metrics/phase06_experiments
```

Utiliser de nouveaux noms de dossiers si ceux de l'exemple existent déjà. Pour une analyse vidéo, `--export-figures`, `--export-csv`, `--export-json` et `--export-video` sélectionnent séparément les sorties ; `--export-all` les réunit. Ces options nécessitent `--full-analysis` et `--output-dir`. Les expériences acceptent `--export-all` pour produire l'ensemble des sorties scientifiques.

Chaque analyse exportée possède son propre dossier : `summary.json`, `measurements_<méthode>.csv`, `annotated_<méthode>.avi` et `figures/`. Une expérience ajoute `aligned_<méthode>.csv` lorsque la vérité terrain rigide existe, ainsi que des figures de comparaison par scénario. Les CSV emploient `NA` pour une mesure inconnue ; le JSON emploie `null` et omet les métriques de précision sans vérité terrain. Les figures PNG sont enregistrées à 220 dpi. Les vidéos MJPG sont vérifiées après écriture ; XVID/AVI sert de solution de repli si nécessaire.

Les courbes montrent trajectoire, positions, vitesse, direction, distance cumulée et, avec vérité terrain, erreurs de position et EPE globale. Bleu : Lucas–Kanade ; orange : Farnebäck ; noir pointillé : vérité terrain. L'axe vertical des trajectoires suit le repère image (croissant vers le bas). Les trous de suivi restent vides, et la direction indéfinie n'est pas tracée. Les figures scientifiques sont des objets Matplotlib réutilisables par la future interface.

## Organisation

`core/` contient la lecture et l'analyse vidéo, `visualization/` les rendus, `experiments/` le laboratoire et `gui/` accueillera l'interface PySide6. `data/` reçoit les vidéos sources et `outputs/` les résultats. La méthode et les résultats expérimentaux sont dans `docs/`.

Licence MIT : voir [LICENSE](LICENSE).
