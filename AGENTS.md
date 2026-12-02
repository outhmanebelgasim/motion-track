# MotionTrack — règles de développement

## Contexte

- Auteur : Outhmane BELGASIM. Projet 1 — Estimation du mouvement d'un objet unique, en vision par ordinateur.
- Développement : trois jours à temps plein, une personne, Fedora Linux.
- Objectif académique : estimer le champ de mouvement d'un seul objet dans une séquence, extraire sa trajectoire globale, puis analyser vitesse et direction.
- Étudier la rigidité, les petits déplacements et l'éclairage constant. Limiter l'analyse des objets déformables à des observations qualitatives.
- Application de bureau autonome : analyse vidéo et laboratoire scientifique. Écrans prévus : Accueil, Analyse vidéo, Laboratoire scientifique, Résultats.
- Méthodes prévues : Shi–Tomasi, Lucas–Kanade pyramidal et Farnebäck.

## Architecture

- `main.py` : point d'entrée ; `config.py` : paramètres des algorithmes.
- `core/` : vidéo, flux optique, analyse du mouvement et pipeline.
- `visualization/` : incrustations et graphiques.
- `experiments/` : génération synthétique et évaluation.
- `gui/` : fenêtre, traitement en arrière-plan et styles PySide6.
- `data/` : vidéos réelles et synthétiques ; `outputs/` : vidéos, figures et métriques ; `tests/` et `docs/` : validation et documentation.

## Règles permanentes

- Garder une architecture simple et modulaire ; éviter la suringénierie et les abstractions inutiles.
- Garder le moteur de vision indépendant de PySide6 ; utiliser des fonctions réutilisables et des classes simples ; éviter la duplication.
- Centraliser les paramètres des algorithmes dans `config.py`.
- Respecter PEP 8, utiliser des annotations de type et des identifiants anglais dans le code source.
- Utiliser le français dans l'interface et la documentation académique.
- Gérer explicitement les entrées invalides et les échecs de suivi.
- Utiliser la cadence ou les horodatages de la vidéo source pour calculer la vitesse ; l'exprimer en pixels par seconde sans calibration spatiale.
- Ne jamais inventer de résultats expérimentaux.
- Exécuter les tests pertinents après chaque implémentation et préserver les fonctions opérationnelles.
- Ne jamais créer de commit ni pousser automatiquement.
- Garder la documentation concise et professionnelle.
