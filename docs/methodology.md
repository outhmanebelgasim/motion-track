# Méthodologie

Le projet étudiera une seule cible par séquence. Après une sélection manuelle, Shi–Tomasi fournira des points d'intérêt et Lucas–Kanade pyramidal estimera leur mouvement ; Farnebäck fournira un champ dense pour comparaison. La trajectoire globale sera dérivée du déplacement de l'objet suivi.

Les distances seront mesurées en pixels et la vitesse en pixels par seconde à partir de la cadence ou des horodatages de la vidéo source. La direction sera calculée dans le repère de l'image. Les échecs de suivi et les entrées invalides devront être signalés.

La première image est décodée avant la sélection de l'objet. Ses dimensions déterminent le repère des calculs ; une copie réduite peut servir à l'affichage sans modifier ce repère. La conversion BGR vers niveaux de gris prépare les images pour les méthodes de flux optique. La ROI est un rectangle entier validé dans l'image originale. Son masque binaire limite la détection de points Shi–Tomasi à l'objet sélectionné. Un FPS absent ou invalide reste inconnu : aucune vitesse ne sera calculée sur une cadence supposée.

Le **flux optique** estime le déplacement apparent entre deux images consécutives. Sous l'hypothèse de luminosité constante et pour un petit déplacement, sa contrainte locale s'écrit :

`Ix * u + Iy * v + It = 0`

`Ix` et `Iy` sont les dérivées spatiales de l'intensité, `It` sa dérivée temporelle, et `(u, v)` le déplacement horizontal et vertical. L'équation seule ne détermine pas toujours les deux composantes : des hypothèses locales supplémentaires sont nécessaires.

Shi–Tomasi choisit des coins caractéristiques dans le masque de l'objet. Lucas–Kanade pyramidal suit ces points d'une image à l'autre : les pyramides aident à traiter des déplacements dépassant une seule fenêtre locale. Les points invalides, hors image ou incohérents lors d'un aller-retour sont écartés. On obtient un champ **parcimonieux**, défini uniquement aux points retenus.

Farnebäck calcule un champ **dense** sur les images entières ; seuls les vecteurs dans la ROI initiale servent ensuite à l'estimation de l'objet. La médiane des composantes horizontales et verticales des vecteurs valides fournit une translation globale robuste aux valeurs aberrantes. Il s'agit d'une approximation pour un objet surtout translaté, pas d'une transformation rigide complète avec rotation ou changement d'échelle. En l'absence d'assez de vecteurs, l'estimation échoue explicitement.

Les deux méthodes dépendent de la texture, de la constance de luminosité, de la taille des déplacements, de la visibilité et du comportement de l'objet. Les objets déformables ne feront l'objet que d'observations qualitatives. La trajectoire et les grandeurs cinématiques restent à développer ; aucune supériorité expérimentale d'un algorithme n'est présumée.
