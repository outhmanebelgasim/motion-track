# Expériences contrôlées

## Protocole

Le générateur, le pipeline et `evaluate_result` ont été exécutés sans modifier
les paramètres optiques. Les graines déterministes sont **17, 42 et 123**; elles
fixent la texture synthétique. Chaque condition contient huit images et sept
intervalles, à 30 i/s, et les mesures sont alignées sur la vérité terrain des
positions effectivement rendues.

- **E01 :** vidéo 128 × 128 px; objet rigide 48 × 48 px à (40, 40), pas (3, 2)
  px/image, fond uniforme et luminosité constante.
- **E02 :** vidéo 384 × 128 px; pas horizontaux de 2, 5, 10, 20 et 40 px/image,
  les dimensions évitant une sortie de cadre.
- **E03 :** mouvement de référence; offsets alternés 0/0, 0/+20 ou 0/+80 par
  image. Chaque pixel, y compris le fond, est transformé par
  `clip(intensité + offset, 0, 255)`; la saturation est possible.
- **E04 :** mouvement de référence; pour la variante déformable, chaque ligne de
  l'objet reçoit un décalage sinusoïdal horizontal limité à ±3 px.
- **E05 :** translation nulle; vitesse vraie nulle et direction indéfinie.
- **E06 :** pas horizontaux de 1, 2, 3, 4, 3, 2, 1 px/image, soit 30, 60, 90,
  120, 90, 60, 30 px/s.

Les définitions et équations sont dans [methodology.md](methodology.md).

La campagne comprend 13 conditions par graine et deux méthodes, soit **78
analyses**. Les fichiers [`seeded_results.csv`](seeded_results.csv) et
[`seeded_summary.csv`](seeded_summary.csv) conservent respectivement les 78
résultats et les 26 agrégats méthode-condition. Chaque moyenne et écart-type
échantillonnal est calculé sur les graines ayant effectivement produit cette
métrique; `*_valid_runs` donne `n`. La couverture garde tous les intervalles
attendus (21 par condition sur trois graines). Les échecs ne sont jamais
remplacés par une erreur nulle. Les temps incluent décodage et analyse, sans
export, et dépendent de l'environnement.

## Résultats mesurés

E01, conditions de référence; moyenne ± écart-type sur trois graines :

| Méthode | Erreur position moyenne (px) | RMSE position (px) | EPE globale (px) | MAE vitesse (px/s) | Erreur finale (px) | Couverture | Temps (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lucas–Kanade | 0,00284 ± 0,00047 | 0,00310 ± 0,00049 | 0,00362 ± 0,00072 | 0,04088 ± 0,01386 | 0,00189 ± 0,00123 | 21/21 | 0,01365 ± 0,00314 |
| Farnebäck | 0,00512 ± 0,00106 | 0,00579 ± 0,00114 | 0,00626 ± 0,00085 | 0,08946 ± 0,01029 | 0,00547 ± 0,00391 | 21/21 | 0,07147 ± 0,00139 |

E02, EPE globale et couverture par déplacement; `NA` signifie qu'aucune graine
n'a fourni une mesure valide :

| Déplacement (px/image) | Lucas–Kanade : EPE (px) | Couverture | Farnebäck : EPE (px) | Couverture |
|---:|---:|---:|---:|---:|
| 2 | 0,00327 ± 0,00068 | 21/21 | 0,00612 ± 0,00294 | 21/21 |
| 5 | 0,00345 ± 0,00174 | 21/21 | 0,00594 ± 0,00200 | 21/21 |
| 10 | 0,00326 ± 0,00070 | 21/21 | 0,00612 ± 0,00292 | 21/21 |
| 20 | 0,00388 ± 0,00183 | 21/21 | 0,00217 ± 0,00143 | 21/21 |
| 40 | 0,00004 ± 0,00002 | 21/21 | NA | 0/21 |

E03, couverture sur trois graines : les deux méthodes suivent 21/21 intervalles
sous illumination constante et modérée; sous l'offset fort, chacune suit 0/21
intervalle, donc EPE, RMSE, erreur de position et MAE vitesse restent `NA`.
Sous offset modéré, l'EPE vaut 0,01107 ± 0,00493 px (Lucas–Kanade) et 0,00629 ±
0,00082 px (Farnebäck). Cette seule configuration ne permet pas de conclure à
une supériorité générale.

Pour E04 rigide, la couverture est 21/21 par méthode et l'EPE vaut 0,00362 ±
0,00071 px (Lucas–Kanade) et 0,00615 ± 0,00081 px (Farnebäck). Pour E05, les
deux méthodes couvrent 21/21 intervalles et toutes les erreurs mesurées sont
nulle dans cette séquence immobile. Pour E06, la couverture est 21/21; l'EPE
vaut 0,00298 ± 0,00141 px et la MAE vitesse 0,04831 ± 0,03407 px/s pour
Lucas–Kanade, contre 0,00492 ± 0,00150 px et 0,09051 ± 0,03040 px/s pour
Farnebäck.

Les deux figures agrégées montrent l'effet du déplacement et les échecs sous
illumination. La trajectoire E01 est comparée à la vérité terrain; E04 montre
uniquement des champs de mouvement qualitatifs.

![Trajectoire E01 et vérité terrain](figures/trajectoire-e01-reference.png)

![EPE selon le déplacement](figures/e02-erreur-deplacement.png)

![Couverture selon l'illumination](figures/e03-couverture-illumination.png)

![Champs qualitatifs E04](figures/e04-champs-qualitatifs.png)

## Interprétation et limites

- **Petits déplacements :** les deux méthodes couvrent les niveaux 2–20
  px/image dans ces vidéos. À 40 px/image, Lucas–Kanade reste valide et
  Farnebäck échoue. Ce résultat dépend de la texture, des pyramides et du
  protocole, il n'établit pas une tolérance universelle.
- **Illumination constante :** la référence et l'offset modéré sont suivis sur
  les 21 intervalles. L'offset fort provoque un échec complet des deux méthodes;
  aucune erreur n'est attribuée à ces intervalles absents.
- **Rigidité :** la variante rigide permet la comparaison quantitative. Pour la
  cible déformable, le champ HSV présente des orientations locales non
  uniformes; aucun score de translation ou couverture de précision n'est
  produit. Il s'agit d'une observation qualitative seulement.

Les résultats proviennent d'objets synthétiques MJPG, d'une texture par graine,
d'un petit nombre de répétitions et d'une caméra fixe simulée. Le temps inclut
le décodage et varie avec la charge de la machine. Aucune supériorité générale
n'est revendiquée. Une validation sur vidéo réelle est en attente d'enregistrements
avec une cible unique; sans vérité terrain, elle ne fournira pas d'erreur de
précision.

Reproduire la campagne complète, sans activer l'export détaillé :

```bash
.venv/bin/python main.py --experiment all --seeds 17 42 123 --headless --output-dir outputs/metrics/phase08-three-seeds
```

La commande écrit les mesures et la synthèse dans le dossier choisi, ainsi que
deux figures représentatives. `--export-all` reste disponible explicitement
pour les sorties complètes par variante.
