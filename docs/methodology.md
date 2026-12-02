# Méthodologie

Le projet étudiera une seule cible par séquence. Après une sélection manuelle, Shi–Tomasi fournira des points d'intérêt et Lucas–Kanade pyramidal estimera leur mouvement ; Farnebäck fournira un champ dense pour comparaison. La trajectoire globale sera dérivée du déplacement de l'objet suivi.

Les distances seront mesurées en pixels et la vitesse en pixels par seconde à partir de la cadence ou des horodatages de la vidéo source. La direction sera calculée dans le repère de l'image. Les échecs de suivi et les entrées invalides devront être signalés.

La première image est décodée avant la sélection de l'objet. Ses dimensions déterminent le repère des calculs ; une copie réduite peut servir à l'affichage sans modifier ce repère. La conversion BGR vers niveaux de gris prépare les images pour les méthodes de flux optique. La ROI est un rectangle entier validé dans l'image originale. Un masque binaire de mêmes dimensions marquera ses pixels afin de limiter plus tard la détection de points Shi–Tomasi à l'objet sélectionné. Un FPS absent ou invalide reste inconnu : aucune vitesse ne sera calculée sur une cadence supposée.

Cette phase ne contient encore ni estimation de mouvement ni résultats.
