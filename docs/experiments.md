# Expériences contrôlées — phases 05 et 06

Les trois hypothèses étudiées sont la **rigidité**, les **petits déplacements** et l'**éclairage constant**. Une caméra fixe voit un objet texturé sur un fond uniforme. La graine 17, les paramètres optiques, le codec MJPG et le FPS source de 30 restent fixes dans chaque comparaison ; les paramètres de chaque vidéo et des algorithmes sont enregistrés en JSON. Les données ci-dessous proviennent de l'exécution locale `--experiment all --seed 17` dans `outputs/metrics/phase05_final/`, et ne sont pas des performances générales.

## Scénarios

- **E01, référence** : huit images de 128 × 128, objet rigide de 48 × 48 au départ (40, 40), déplacement (3, 2) px/image, éclairage constant. Le centre initial est (64, 64), le centre final théorique (85, 78), et la distance théorique sur sept intervalles est 25,2389 px.
- **E02, déplacement** : huit images de 384 × 128, même texture et même direction horizontale ; 2, 5, 10, 20 ou 40 px/image. Les dimensions préviennent toute sortie du cadre.
- **E03, éclairage** : mouvement de référence ; offsets alternés par image `0/0` (constant), `0/+20` (modéré) et `0/+80` (fort). Chaque pixel est transformé par `clip(intensité_initiale + offset, 0, 255)`, y compris le fond ; la saturation à 255 est donc possible.
- **E04, rigidité** : mouvement de référence, puis déformation sinusoïdale horizontale des lignes de l'objet, limitée à ±3 px. Les deux séquences utilisent une ROI initiale comparable. Aucune erreur de translation rigide n'est calculée pour la variante déformable.
- **E05, immobilité** : déplacement (0, 0) ; vitesse vraie nulle et direction vraie indéfinie.
- **E06, vitesse variable** : pas horizontaux rendus de 1, 2, 3, 4, 3, 2, 1 px, soit des vitesses vraies de 30, 60, 90, 120, 90, 60, 30 px/s. `speed_comparison.csv` aligne les trois courbes numériques par indice d'image.

La vérité terrain CSV décrit chaque position **effectivement rendue** : indice, temps, centre, déplacement, norme, vitesse, direction, distance cumulée et ROI. Les valeurs initiales non définies portent `NA`. Le fichier de comparaison indique également le nombre attendu et valide d'intervalles, la couverture, l'erreur de position, la RMSE, l'EPE globale, l'erreur de vitesse, l'erreur finale et le temps de traitement. Les erreurs numériques sont absentes quand aucun intervalle valide n'est disponible.

## Résultats observés

EPE moyenne de la translation globale, en pixels ; chaque cellule indique `intervalles valides/7 ; EPE` :

| Scénario | Lucas–Kanade | Farnebäck |
|---|---:|---:|
| E01 référence | 7/7 ; 0,00445 | 7/7 ; 0,00717 |
| E02 — 2 px | 7/7 ; 0,00357 | 7/7 ; 0,00889 |
| E02 — 5 px | 7/7 ; 0,00477 | 7/7 ; 0,00824 |
| E02 — 10 px | 7/7 ; 0,00361 | 7/7 ; 0,00887 |
| E02 — 20 px | 7/7 ; 0,00288 | 7/7 ; 0,00296 |
| E02 — 40 px | 7/7 ; 0,00007 | 0/7 ; NA |
| E03 constant | 7/7 ; 0,00445 | 7/7 ; 0,00717 |
| E03 modéré | 7/7 ; 0,01676 | 7/7 ; 0,00715 |
| E03 fort | 0/7 ; NA | 0/7 ; NA |
| E04 rigide | 7/7 ; 0,00444 | 7/7 ; 0,00691 |
| E05 immobile | 7/7 ; 0 | 7/7 ; 0 |
| E06 vitesse variable | 7/7 ; 0,00401 | 7/7 ; 0,00665 |

Pour E01, l'erreur finale mesurée est de 0,00143 px (Lucas–Kanade) et 0,00704 px (Farnebäck). Les erreurs moyennes de vitesse sont respectivement 0,04686 et 0,08026 px/s. Les temps complets observés, décodage inclus et export exclu, sont 0,03376 et 0,07367 s ; ces temps dépendent de la machine et ne sont pas des mesures isolées du noyau optique.

À 40 px/image, Farnebäck perd le suivi dès le premier intervalle ; son erreur finale et son FPS comparable restent `NA`. Lucas–Kanade reste valide dans **cette** texture et avec ses pyramides : l'expérience ne démontre pas une tolérance universelle aux grands déplacements. Avec l'offset fort alterné, les deux suivis échouent. Sur la première paire forte, le champ dense donnait une translation médiane de (3,011 ; 1,994) px, mais le contrôle d'apparence de Farnebäck l'a rejetée ; des vecteurs numériques seuls ne prouvent donc pas un suivi fiable. À l'arrêt, les déplacements estimés dans cette séquence sont nuls ; une direction issue d'un bruit numérique dans d'autres séquences ne décrirait pas un mouvement réel.

En E04 déformable, la vue HSV montre des directions locales non uniformes. Lucas–Kanade termine son suivi, Farnebäck le perd ; ces statuts ne constituent **pas** une comparaison de précision sur un objet déformable. Une translation globale unique ne représente pas la déformation des lignes. Les variations d'éclairage, la compression MJPG, la ROI rectangulaire et une seule graine limitent la portée de ces observations. Aucun algorithme n'est déclaré universellement supérieur.

## Figures et fichiers de la phase 06

`--export-all` produit, pour chaque variante, un dossier `analysis_export/` avec figures PNG de trajectoire, positions, vitesse, direction et distance cumulée, CSV par image, résumé JSON et vidéo annotée par méthode. Les séquences rigides y ajoutent trajectoire et vitesse comparées à la vérité terrain, erreur de position et EPE globale, ainsi que CSV alignés. Le dossier `comparison_figures/` de chaque scénario contient les comparaisons propres à E01–E06 : E02 sépare erreur et taux de suivi, E03 montre les échecs d'éclairage, E04 juxtapose les champs HSV et de vecteurs rigide/déformable, E05 illustre l'immobilité, E06 la vitesse variable. Les temps de traitement sont comparés séparément ; ils incluent le décodage et dépendent de la machine.

Les courbes d'erreur conservent les lacunes de suivi, sans transformer `NA` en zéro. La couverture valide accompagne les résultats quantitatifs. Les figures E04 ne donnent aucune métrique de précision rigide au cas déformable. Les résultats chiffrés ci-dessus proviennent uniquement de l'exécution de phase 05 indiquée ; les exports de phase 06 doivent être interprétés selon leur propre `comparison_summary.csv`.

L'exécution locale de phase 06 dans `outputs/metrics/phase06_release/`, avec graine 17, a confirmé, pour E01, 7/7 intervalles valides par méthode et une EPE globale moyenne de 0,00445 px (Lucas–Kanade) contre 0,00717 px (Farnebäck). Pour E02 à 40 px/image, Farnebäck a fourni 0/7 mesure valide ; pour E03 fort, les deux méthodes ont fourni 0/7. Ces `NA` figurent dans les CSV et laissent les erreurs absentes des graphiques. Les durées mesurées varient selon l'exécution et sont conservées dans `comparison_summary.csv` plutôt que généralisées.
