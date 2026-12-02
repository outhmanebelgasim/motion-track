# MotionTrack

Projet 1 — Estimation du mouvement d'un objet unique. Application scientifique de bureau en Python, développée par Outhmane BELGASIM.

## Objectif

Estimer le champ de mouvement d'un objet dans une séquence d'images, extraire sa trajectoire globale et étudier sa vitesse et sa direction. Les expériences examineront l'influence de la rigidité, des petits déplacements et de l'éclairage constant. Les objets déformables feront uniquement l'objet d'observations qualitatives.

Deux modes sont prévus : l'analyse d'une vidéo locale et un laboratoire d'expériences synthétiques avec vérité terrain. L'interface prévue comportera Accueil, Analyse vidéo, Laboratoire scientifique et Résultats. Les algorithmes ciblés sont Shi–Tomasi, Lucas–Kanade pyramidal et Farnebäck.

## État du projet

Phase 01 : structure du dépôt, environnement et vérifications initiales. L'analyse de mouvement et l'interface ne sont pas encore implémentées.

## Installation (Fedora Linux)

Python 3.14 et un environnement virtuel `.venv` sont utilisés ici. Depuis la racine du dépôt :

```bash
python3 -m venv .venv  # uniquement si .venv n'existe pas
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

Sous Fedora, l'import de PySide6 peut nécessiter les bibliothèques système X11/XCB, même sans ouvrir de fenêtre.

## Organisation

`core/` contiendra le traitement vidéo et l'analyse, `visualization/` les rendus, `experiments/` le laboratoire et `gui/` l'interface PySide6. `data/` recevra les vidéos sources et `outputs/` les résultats. La méthode et le plan expérimental sont dans `docs/`.

Licence MIT : voir [LICENSE](LICENSE).
