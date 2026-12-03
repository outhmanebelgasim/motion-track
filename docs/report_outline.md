# Plan du rapport académique

Rapport en français de **5 à 7 pages**, hors page de titre, bibliographie et
annexes si les consignes officielles le permettent. Remplacer cette répartition
si le barème de remise impose un autre format. Présenter les mesures comme des
résultats de séquences synthétiques contrôlées, pas comme des performances
générales.

## 1. Introduction et problématique — ½ à ¾ page

- Contexte : estimation du mouvement d'un objet unique dans une vidéo.
- Question : comment Lucas–Kanade et Farnebäck suivent-ils une translation et
  reconstruisent-ils trajectoire, vitesse et direction ?
- Objectifs et hypothèses étudiées : petits déplacements, illumination stable,
  rigidité.
- Résumer la portée et les limites avant de présenter les résultats.

## 2. Fondements théoriques du flux optique — ¾ à 1 page

- Contrainte de constance d'intensité :
  \(I_xu+I_yv+I_t=0\); expliquer pourquoi elle est sous-déterminée localement.
- Détection Shi–Tomasi par minimum de valeur propre du tenseur de gradients.
- Formulation locale des moindres carrés de Lucas–Kanade et pyramide coarse-to-
  fine.
- Approximation polynomiale locale et champ dense Farnebäck.
- Mentionner les hypothèses photométriques et le problème de la fenêtre.

## 3. Méthodologie et algorithmes — ¾ à 1 page

- Décrire l'import, l'image source, la ROI, le masque, la conversion en niveaux
  de gris et le suivi indépendant des deux méthodes.
- Translation globale par médiane des vecteurs de la ROI.
- Équations utilisées :
  \(p_i=p_{i-1}+(\Delta x_i,\Delta y_i)\),
  \(v_i=\sqrt{\Delta x_i^2+\Delta y_i^2}/\Delta t\),
  \(\theta_i=\operatorname{mod}_{360}(\operatorname{atan2}(-\Delta y_i,\Delta x_i))\).
- Préciser que \(\Delta t\) vient du FPS source; les vitesses sont en px/s.
- Références primaires en fin de rapport : Lucas–Kanade (1981), Shi–Tomasi
  (1994) et Farnebäck (2003), liées dans [methodology.md](methodology.md).

## 4. Architecture et implémentation — ½ à ¾ page

- Présenter `core/`, `visualization/`, `experiments/`, `gui/` et le rôle du CLI.
- Expliquer le décodage incrémental, les workers Qt, l'annulation coopérative et
  la séparation entre calcul et rendu.
- Insérer le diagramme Mermaid du [README](../README.md) ou une version adaptée.
- Décrire les valeurs indisponibles, l'arrêt du suivi et la protection contre
  l'écrasement des résultats.

## 5. Protocole expérimental — ¾ à 1 page

- Décrire E01 à E06, la texture déterministe, MJPG, 30 i/s et la vérité terrain
  des positions effectivement rendues.
- Rapporter les graines 17, 42 et 123 et les 78 analyses comparées.
- Définir erreur moyenne de position, RMSE de position, EPE globale, MAE de
  vitesse, erreur finale, couverture et temps de traitement.
- Préciser que la moyenne et l'écart-type sont calculés sur les répétitions
  valides et que les échecs restent dans le dénominateur de couverture.
- Décrire le protocole prévu pour les vidéos réelles, actuellement en attente.

## 6. Résultats et interprétation — 1½ à 2 pages

- Reprendre le tableau E01 et les tableaux E02/E03 de
  [experiments.md](experiments.md); ne pas recopier des valeurs différentes des
  fichiers CSV.
- Insérer la trajectoire E01 comparée à la vérité terrain :
  `figures/trajectoire-e01-reference.png`.
- Insérer E02 avec les barres d'écart-type :
  `figures/e02-erreur-deplacement.png`.
- Insérer E03 et E04 :
  `figures/e03-couverture-illumination.png` et
  `figures/e04-champs-qualitatifs.png`.
- Comparer les deux algorithmes par condition, couverture et temps mesuré.
- Discuter les observations : perte de Farnebäck à 40 px/image dans ce protocole,
  échec des deux méthodes sous illumination forte, et champs non uniformes sur
  l'objet déformable. Ne pas en tirer une supériorité universelle.

## 7. Limites et conclusion — ½ à ¾ page

- Limites : scènes synthétiques, trois graines, compression MJPG, cible unique,
  ROI rectangulaire, hypothèse de translation, absence de calibration spatiale
  et validation réelle en attente.
- Conclure seulement sur les mesures obtenues et proposer l'enregistrement de
  vidéos réelles avec vérité terrain comme suite expérimentale.
- Indiquer que les objets déformables ne sont évalués que qualitativement.
