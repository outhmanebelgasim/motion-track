# Méthodologie

Le projet étudiera une seule cible par séquence. Après une sélection manuelle, Shi–Tomasi fournira des points d'intérêt et Lucas–Kanade pyramidal estimera leur mouvement ; Farnebäck fournira un champ dense pour comparaison. La trajectoire globale sera dérivée du déplacement de l'objet suivi.

Les distances seront mesurées en pixels et la vitesse en pixels par seconde à partir de la cadence ou des horodatages de la vidéo source. La direction sera calculée dans le repère de l'image. Les échecs de suivi et les entrées invalides devront être signalés.

La première image est décodée avant la sélection de l'objet. Ses dimensions déterminent le repère des calculs ; une copie réduite peut servir à l'affichage sans modifier ce repère. La conversion BGR vers niveaux de gris prépare les images pour les méthodes de flux optique. La ROI est un rectangle entier validé dans l'image originale. Son masque binaire limite la détection de points Shi–Tomasi à l'objet sélectionné. Un FPS absent ou invalide reste inconnu : aucune vitesse ne sera calculée sur une cadence supposée.

Le **flux optique** estime le déplacement apparent entre deux images consécutives. Sous l'hypothèse de luminosité constante et pour un petit déplacement, sa contrainte locale s'écrit :

`Ix * u + Iy * v + It = 0`

`Ix` et `Iy` sont les dérivées spatiales de l'intensité, `It` sa dérivée temporelle, et `(u, v)` le déplacement horizontal et vertical. L'équation seule ne détermine pas toujours les deux composantes : des hypothèses locales supplémentaires sont nécessaires.

Shi–Tomasi choisit des coins caractéristiques dans le masque de l'objet. Lucas–Kanade pyramidal suit ces points d'une image à l'autre : les pyramides aident à traiter des déplacements dépassant une seule fenêtre locale. Les points invalides, hors image ou incohérents lors d'un aller-retour sont écartés. On obtient un champ **parcimonieux**, défini uniquement aux points retenus.

Farnebäck calcule un champ **dense** sur les images entières ; seuls les vecteurs dans la ROI initiale servent ensuite à l'estimation de l'objet. La médiane des composantes horizontales et verticales des vecteurs valides fournit une translation globale robuste aux valeurs aberrantes. Il s'agit d'une approximation pour un objet surtout translaté, pas d'une transformation rigide complète avec rotation ou changement d'échelle. En l'absence d'assez de vecteurs, l'estimation échoue explicitement.

Sur une séquence, la translation médiane estimée entre deux images met à jour le centre et la ROI de l'objet. Chaque méthode conserve indépendamment ses points, sa ROI et sa trajectoire. Lucas–Kanade ne redétecte des points qu'après un déplacement jugé fiable. Pour Farnebäck, la partie centrale de la ROI réduit la contribution du fond proche des bords ; une comparaison d'apparence vérifie aussi le déplacement proposé. Cette vérification ne garantit pas l'identité de l'objet dans toutes les scènes.

Pour chaque intervalle valide, `distance = sqrt(dx² + dy²)` en pixels et `vitesse = distance / durée de l'intervalle` en pixels par seconde. La durée provient uniquement de la cadence source valide ; sans elle, vitesse et horodatage restent indisponibles. La direction est `degrees(atan2(-dy, dx))` ramenée dans `[0, 360)` : 0° pointe vers la droite et 90° vers le haut de l'image. Elle est indéfinie à l'arrêt. La distance parcourue additionne les pas valides, tandis que le déplacement global relie le premier et le dernier centre connu d'une trajectoire continue.

Une erreur de translation peut se cumuler au fil des images. En cas de perte de suivi, de sortie du cadre ou de décodage interrompu, les résultats partiels restent accessibles ; aucun segment de trajectoire ne relie des positions inconnues. Les méthodes dépendent de la texture, de la constance de luminosité, de la taille des déplacements, de la visibilité et du comportement de l'objet. Une ROI rectangulaire peut encore inclure du fond, et la vérification d'apparence peut rejeter un objet dont l'éclairage change. Les objets déformables ne feront l'objet que d'observations qualitatives ; aucune supériorité expérimentale d'une méthode n'est présumée.

## Évaluation expérimentale

Une texture aléatoire fixée par graine est rendue sur un fond uniforme avec un seul objet. Les positions sous-pixel cumulées sont arrondies avec `round` de Python avant le rendu ; la vérité terrain reprend ces coordonnées entières, le centre de la ROI et le FPS source. Les séquences déformables n'ont pas de vérité terrain de translation rigide. Le mouvement reste dans l'image grâce à une validation préalable de toutes les positions.

Les mesures sont alignées par indice d'image. L'erreur de position est la distance euclidienne entre centres ; la **RMSE** est `sqrt(mean(erreur_position²))`. L'**EPE globale** est `mean(sqrt((dx_est-dx_vrai)² + (dy_est-dy_vrai)²))` sur les vecteurs de translation correspondants, et l'erreur de vitesse est `mean(abs(v_est-v_vrai))`. Le taux de suivi est `intervalles valides / intervalles attendus`. Les valeurs manquantes sont exclues des moyennes, mais comptées dans les échecs et la couverture ; l'erreur finale est indisponible si le dernier centre n'est pas connu.

Les temps de traitement sont mesurés séparément par méthode autour de l'analyse complète, sans création vidéo ni export des figures ; ils incluent toutefois le décodage vidéo et ne représentent pas le temps du seul algorithme OpenCV. Le FPS de traitement est `images traitées / temps de traitement` pour une analyse complète ; il est indisponible après un arrêt précoce du suivi. La vitesse de l'objet utilise exclusivement le FPS source.

## Visualisation et conservation des résultats

Les figures Matplotlib séparent calculs et présentation. Le bleu désigne Lucas–Kanade, l'orange Farnebäck et le noir pointillé la vérité terrain ; les échecs sont signalés en rouge lorsque pertinent. Les trajectoires utilisent une échelle spatiale égale et un axe vertical inversé pour conserver les coordonnées image. Une position absente crée un trou, sans segment inventé. La direction est tracée par points : 0° vers la droite, 90° vers le haut, aucune valeur à l'arrêt et aucune interpolation trompeuse entre 359° et 0°.

Les comparaisons quantitatives n'utilisent que des objets rigides avec vérité terrain alignée par image. Les erreurs inconnues restent absentes des courbes ; la couverture et les échecs sont présentés séparément. Pour une déformation, les champs de vecteurs et leur codage HSV ne servent qu'à une comparaison qualitative : la teinte représente l'orientation locale et la luminosité l'amplitude selon une échelle explicite. Le champ dense est calculé sur l'image entière puis visualisé dans la ROI.

Les mesures par image sont exportées en CSV avec `NA` pour les valeurs indisponibles ; les exports synthétiques ajoutent un CSV alignant estimation et vérité terrain. `summary.json` contient métadonnées, ROI, paramètres, couverture, statistiques et noms de fichiers ; il utilise `null` pour les valeurs absentes et ne présente une évaluation de précision que lorsqu'une vérité terrain existe. Les vidéos annotées conservent résolution et FPS source, sont écrites image par image puis redécodées pour vérifier leur intégrité. Les flèches d'export illustrent le flux optique recalculé sur la paire d'images ; les mesures et statuts affichés proviennent de l'analyse conservée.
