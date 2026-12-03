# Audit académique et validation v1.0.0

## Conformité académique

| Exigence | Fonction implémentée et sources | Expériences et preuves | État |
|---|---|---|---|
| Estimer le champ de mouvement d'un objet sélectionné | ROI et masque dans `core/video.py`; Shi–Tomasi et Lucas–Kanade parcimonieux, Farnebäck dense dans `core/optical_flow.py`; vues dans `visualization/overlays.py` | E01 et E04; [champ qualitatif E04](figures/e04-champs-qualitatifs.png); `tests/test_optical_flow.py`, `tests/test_pipeline.py` | Validé sur séquences synthétiques; validation réelle en attente |
| Extraire une trajectoire globale | États indépendants et positions incrémentales dans `core/pipeline.py`; mesures dans `core/motion_analysis.py`; graphe dans `visualization/plots.py` | E01 et E06; [trajectoire E01 contre vérité terrain](figures/trajectoire-e01-reference.png); tests de pipeline et GUI | Validé synthétiquement |
| Mesurer vitesse et direction | FPS source, vitesse en px/s et angle en degrés dans `core/pipeline.py` et `core/motion_analysis.py` | E05 (arrêt) et E06 (vitesse variable); tests directionnels couvrant les octants, vitesse manquante sans FPS | Validé synthétiquement |
| Étudier les petits déplacements | Variantes E02 de 2, 5, 10, 20 et 40 px/image dans `experiments/evaluation.py` et `experiments/generator.py` | 21/21 intervalles pour Lucas–Kanade à chaque niveau; Farnebäck 21/21 jusqu'à 20 px/image et 0/21 à 40 px/image; [table multi-graines](seeded_summary.csv), [figure E02](figures/e02-erreur-deplacement.png) | Validé pour cette texture et ces paramètres; aucune généralisation |
| Étudier l'illumination constante | E01 constant et variations E03 dans `experiments/generator.py` | Constant et offset modéré : 21/21 pour les deux méthodes; offset fort : 0/21 chacune, erreur `NA`; [table](seeded_summary.csv), [figure E03](figures/e03-couverture-illumination.png) | Hypothèse et limite observées synthétiquement |
| Étudier la rigidité | Variantes E04 dans `experiments/evaluation.py` | E04 rigide : 21/21 par méthode; erreurs et champs mesurés dans les CSV; comparaison visuelle dans la [figure E04](figures/e04-champs-qualitatifs.png) | Validé sur objet synthétique rigide |
| Limiter l'analyse des objets déformables au qualitatif | `build_ground_truth()` retourne `None` pour `deformable`; `qualitative_only` interdit les scores d'erreur dans `experiments/evaluation.py` | E04, graines 17/42/123; champ HSV joint ci-dessus; les cellules de précision et couverture sont `NA` | Respecté; aucune métrique rigide inventée |
| Valider sur vidéo réelle | Analyse vidéo générique dans `core/video.py` et `core/pipeline.py` | `data/real/` ne contient que `.gitkeep`; voir les instructions d'enregistrement dans [demo.md](demo.md) | En attente d'une séquence réelle et, pour la précision, d'une vérité terrain |

## Validation scientifique multi-graines

Les graines **17, 42 et 123** ont été exécutées pour les six scénarios, soit 78
analyses de méthode-condition. Les tables brutes et agrégées sont conservées dans
[`seeded_results.csv`](seeded_results.csv) et
[`seeded_summary.csv`](seeded_summary.csv). Chaque condition rigide attend 21
intervalles au cumul des graines; le résumé présente couverture, échecs et
`n` valide pour chaque mesure. Les échecs ne sont ni supprimés du dénominateur ni
remplacés par zéro. E04 déformable conserve les observations de champ et les
temps d'exécution, mais aucune erreur ni couverture de précision.

Les valeurs E01 mesurées sont EPE 0,00362 ± 0,00072 px et MAE vitesse
0,04088 ± 0,01386 px/s pour Lucas–Kanade, EPE 0,00626 ± 0,00085 px et MAE
vitesse 0,08946 ± 0,01029 px/s pour Farnebäck; couverture 21/21 dans les deux
cas. Ce sont des mesures synthétiques propres au protocole, pas une conclusion
de supériorité générale. L'interprétation détaillée est dans
[experiments.md](experiments.md).

## Interface, performances et ressources

- Les quatre pages, ROI, résultats, états vide/erreur/chargement et tableaux ont
  été inspectés en Qt hors écran. Les captures couvrent 1280 × 720 et 1920 ×
  1080 dans [`screenshots/`](screenshots/). Aucune validation manuelle sur un
  bureau natif n'est revendiquée.
- Les tests vérifient l'analyse vidéo et le laboratoire réels, le mapping ROI,
  l'annulation, l'arrêt différé de la fenêtre, la libération lecteur/writer et
  les exports CSV/JSON/PNG/AVI.
- Le pipeline traite une image à la fois. Le worker Qt communique par signaux,
  l'annulation est coopérative, l'export de figures Agg utilise le verrou
  Matplotlib et l'export détaillé est opt-in dans le parcours interactif.
- Le parcours `--seeds` conserve les CSV et crée deux figures représentatives
  plutôt que les figures par variante. L'export détaillé explicite demeure
  disponible.

## Validation logicielle et installation

Exécuté le 2026-12-03 sur Python 3.14.8 :

| Vérification | Résultat |
|---|---|
| `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -v` | 99 passed en 60,59 s |
| `.venv/bin/python -m ruff check .` | Réussi |
| `.venv/bin/python -m pip check` | No broken requirements found |
| `git diff --check` | Aucune erreur |
| Installation de `requirements-lock.txt` dans un venv neuf | Réussie; `pip check` propre |
| `main.py --version` dans le venv neuf | `MotionTrack 1.0.0` |
| `main.py --gui` dans le venv neuf, Qt hors écran | Boucle d'événements lancée puis fermée proprement; 4 pages créées |
| E01 dans le venv neuf | Lucas–Kanade et Farnebäck, 100 % de couverture chacun |
| CLI README : génération, analyse `--export-all`, 3 graines | Réussi; export AVI/CSV/JSON/PNG et agrégat 78/26 vérifiés |

## État de publication

Le numéro `1.0.0` est partagé par l'application, le README et le journal des
changements. La licence MIT du projet et la licence Lucide sont présentes; le
verrou de dépendances correspond à Python 3.14.8. `.venv/`, vidéos personnelles
et résultats générés sont ignorés par Git. L'audit du suivi Git n'a relevé
aucun fichier de plus de 1 Mo ni motif d'identifiant secret; les captures et
figures conservées sont des éléments documentaires intentionnels. Aucun commit,
tag ou publication GitHub n'a été effectué.

La version est prête pour une démonstration et une évaluation académique des
scénarios synthétiques. La validation sur vidéo réelle reste en attente; le
rapport doit conserver cette limite tant qu'un clip adapté n'est pas disponible.
