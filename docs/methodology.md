# Méthodologie

Le projet étudiera une seule cible par séquence. Après une sélection manuelle, Shi–Tomasi fournira des points d'intérêt et Lucas–Kanade pyramidal estimera leur mouvement ; Farnebäck fournira un champ dense pour comparaison. La trajectoire globale sera dérivée du déplacement de l'objet suivi.

Les distances seront mesurées en pixels et la vitesse en pixels par seconde à partir de la cadence ou des horodatages de la vidéo source. La direction sera calculée dans le repère de l'image. Les échecs de suivi et les entrées invalides devront être signalés.

Cette phase ne contient encore ni analyse ni résultats.
