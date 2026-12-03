# Démonstration MotionTrack

Ce parcours utilise une vidéo créée par le générateur du projet; il ne dépend
pas de fichier temporaire ou d'une vidéo non suivie dans Git. Choisir des
répertoires de sortie neufs si les exemples ont déjà été exécutés.

## 1. Installation et démarrage

À la racine du dépôt :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python main.py --version
.venv/bin/python main.py --gui
```

La version attendue est `MotionTrack 1.0.0`. Dans la fenêtre, ouvrir **Analyse
vidéo**.

## 2. Générer puis importer une séquence de démonstration

Dans un terminal, générer E01 avec sa vérité terrain :

```bash
.venv/bin/python main.py --experiment reference --seed 17 --headless --output-dir outputs/metrics/demo-source
```

Dans l'application, importer
`outputs/metrics/demo-source/E01_reference/reference/video.avi`. La séquence
contient un objet texturé unique, une translation rigide de (3, 2) px/image et
un FPS source de 30 i/s.

## 3. Sélectionner la cible

Sur la première image, tracer une ROI autour de l'objet ou saisir ses coordonnées
source. Pour E01, la ROI d'exemple est `x=40, y=40, largeur=48, hauteur=48`.
Vérifier la prévisualisation et les métadonnées avant de lancer le traitement.

## 4. Comparer les algorithmes

Choisir Lucas–Kanade puis Farnebäck séparément, et enfin **Lucas–Kanade et
Farnebäck**. Pour chaque analyse, consulter le champ de mouvement, la trajectoire,
les positions, la vitesse, la direction et la table par image. Les distances
sont en pixels; la vitesse utilise les 30 i/s de la vidéo source.

L'équivalent CLI, y compris une analyse complète des deux méthodes et l'export
des figures, CSV, JSON et vidéos annotées, est :

```bash
.venv/bin/python main.py --video outputs/metrics/demo-source/E01_reference/reference/video.avi --roi 40 40 48 48 --algorithm both --full-analysis --headless --export-all --output-dir outputs/metrics/demo-analysis
```

Pour tester chaque implémentation indépendamment, remplacer `both` par
`lucas-kanade` ou `farneback`.

## 5. Laboratoire scientifique

Dans la page **Laboratoire scientifique**, fixer la graine à 17, sélectionner
E02 et exécuter le scénario. Consulter les cinq pas de déplacement. Répéter avec
E03 pour les illuminations constante, modérée et forte. Comparer les colonnes
EPE et couverture, puis ouvrir les graphiques de déplacement et d'illumination.
Lancer ensuite les six scénarios pour voir E01–E06 et l'observation qualitative
E04. Les valeurs `NA` sont des mesures indisponibles, pas des erreurs nulles.

Pour reproduire le tableau multi-graines depuis le terminal :

```bash
.venv/bin/python main.py --experiment all --seeds 17 42 123 --headless --output-dir outputs/metrics/demo-multiseed
```

Cette commande produit les mesures brutes, l'agrégat par condition et deux
figures de synthèse. Elle n'active pas l'export détaillé des analyses.

## 6. Exporter les résultats

Dans **Résultats**, sélectionner CSV, JSON, PNG ou vidéo annotée; **Tout
exporter** regroupe ces sorties. Dans le laboratoire, cocher
**Inclure les exports détaillés** pour générer les figures haute résolution,
CSV/JSON et vidéos annotées par scénario. Ces exports sont facultatifs.

## Enregistrer une vidéo réelle

La validation réelle est en attente : `data/real/` ne contient aucun clip.
Pour la réaliser, enregistrer avec une caméra fixe et un seul objet rigide et
texturé, visible dans tout le champ. Conserver une cadence constante et un
éclairage d'abord stable; éviter les mouvements de caméra, les occultations et
les changements d'échelle. Filmer des passages horizontaux, diagonaux et à
vitesse variable, puis une séquence d'illumination contrôlée. Garder le clip
source local dans `data/real/` (les vidéos personnelles sont ignorées par Git).
Pour mesurer une précision, enregistrer une vérité terrain indépendante; sans
calibration spatiale, rapporter uniquement pixels et pixels par seconde.
