# Méthodologie

## Objet et hypothèses

MotionTrack suit une seule cible dans une vidéo fixe. L'analyse quantitative de
translation suppose un objet rigide, une texture visible, une illumination assez
stable et un déplacement identifiable entre images consécutives. Les limites de
ces hypothèses sont étudiées par E02–E04. Une ROI rectangulaire peut inclure du
fond; le suivi et la vérification d'apparence peuvent échouer si la cible change
trop d'apparence ou sort de l'image.

## Estimation du mouvement

La première image décodée définit le repère source. L'utilisateur sélectionne une
ROI dans ce repère; l'aperçu peut être réduit sans changer ses coordonnées. La
zone fournit le masque de détection Shi–Tomasi. Les images BGR sont converties en
niveaux de gris avant l'estimation.

Sous les hypothèses de petits déplacements et d'intensité constante, le
développement local de l'intensité donne la contrainte du flux optique :

\[
I_x u + I_y v + I_t = 0,
\]

où \((u,v)\) est le déplacement image et \(I_x,I_y,I_t\) les dérivées spatiales
et temporelle. Cette équation seule est sous-déterminée. Shi–Tomasi retient les
coins dont la plus petite valeur propre du tenseur local
\(G=\sum_{q\in W}\nabla I(q)\nabla I(q)^\top\) est élevée. Lucas–Kanade estime le
déplacement qui minimise, dans une fenêtre \(W\),

\[
\sum_{q\in W}\left(I_x(q)u+I_y(q)v+I_t(q)\right)^2.
\]

Le suivi pyramidal traite les décalages plus grands qu'une fenêtre au niveau le
plus fin; le contrôle aller-retour écarte certains points incohérents. Le champ
est parcimonieux et limité aux points suivis.

Farnebäck approxime localement l'intensité par des polynômes quadratiques,
\(I(x)\approx x^\top A x+b^\top x+c\), puis déduit le déplacement du changement
de coefficients entre images. Il produit un champ dense. Dans la ROI, la
translation globale est la médiane des composantes des vecteurs valides :

\[
\Delta x=\operatorname{mediane}(u_i),\qquad
\Delta y=\operatorname{mediane}(v_i).
\]

Cette translation ne représente pas une rotation ou une déformation complète.
La ROI et l'état de suivi sont maintenus indépendamment pour chaque méthode.

## Trajectoire et cinématique

À chaque intervalle valide, le centre estimé est mis à jour par
\(p_i=p_{i-1}+(\Delta x_i,\Delta y_i)\). L'intervalle source vaut
\(\Delta t=1/f_{\mathrm{source}}\) si le FPS est valide. La distance et la vitesse
instantanées sont :

\[
d_i=\sqrt{\Delta x_i^2+\Delta y_i^2},\qquad v_i=d_i/\Delta t
\quad (\mathrm{px/s}).
\]

La direction image est
\(\theta_i=\operatorname{mod}_{360}(\operatorname{atan2}(-\Delta y_i,\Delta x_i))\)
en degrés; 0° pointe à droite et 90° vers le haut. Elle est indisponible à
l'arrêt. Les distances cumulées somment les pas valides. En cas d'échec, une
position et les mesures qui en dépendent restent absentes; aucun segment ne
franchit une lacune. Sans FPS source, la vitesse reste indisponible.

## Protocole et métriques

Le générateur crée une texture aléatoire déterministe, un fond uniforme, une
cible, une vidéo MJPG et une vérité terrain fondée sur les positions entières
effectivement rendues. Les graines 17, 42 et 123 sont comparées avec les mêmes
paramètres d'algorithme. Les six scénarios E01–E06 sont définis dans
[experiments.md](experiments.md).

Pour les séquences rigides seulement, les mesures sont alignées par indice
d'image. Pour les centres vrais \(p_i\) et estimés \(\hat p_i\),

\[
e_i=\|\hat p_i-p_i\|_2,\quad
\mathrm{RMSE}_{p}=\sqrt{\frac{1}{N_v}\sum_{i\in V}e_i^2},\quad
\mathrm{EPE}=\frac{1}{N_v}\sum_{i\in V}
\|\widehat{\Delta p_i}-\Delta p_i\|_2,
\]

où \(V\) est l'ensemble des intervalles valides et \(N_v=|V|\). L'erreur
absolue moyenne de vitesse est
\(\mathrm{MAE}_v=N_s^{-1}\sum_{i\in S}|\hat v_i-v_i|\). L'erreur finale est
calculée au dernier intervalle attendu et demeure indisponible si ce centre a
échoué. La couverture est \(N_v/N_{\mathrm{attendus}}\), également comptée pour
la vitesse. Les échecs contribuent au dénominateur, jamais à une erreur nulle.

Les tableaux multi-graines donnent la moyenne et l'écart-type échantillonnal
(\(n-1\)) des métriques par condition. Chaque colonne `*_valid_runs` donne le
nombre de graines ayant produit la mesure; la couverture conserve tous les
intervalles attendus. Le temps comprend le décodage et l'analyse complète,
exclut les exports et dépend de la machine. Il ne mesure pas uniquement le noyau
OpenCV.

E04 déformable n'a pas de vérité terrain de translation rigide. Les vecteurs et
la représentation HSV sont observés qualitativement; aucune EPE, RMSE ou
couverture de précision n'est assignée à cette variante.

## Références algorithmiques

- B. D. Lucas et T. Kanade, “An Iterative Image Registration Technique with an
  Application to Stereo Vision,” *Proceedings of the Imaging Understanding
  Workshop*, 1981, p. 121–130. [Copie de l'article](https://idl.uw.edu/living-papers-paper/lucas-kanade/).
- J. Shi et C. Tomasi, “Good Features to Track,” *IEEE Conference on Computer
  Vision and Pattern Recognition*, 1994, p. 593–600.
  [DOI: 10.1109/CVPR.1994.323794](https://doi.org/10.1109/CVPR.1994.323794).
- G. Farnebäck, “Two-Frame Motion Estimation Based on Polynomial Expansion,”
  *Proceedings of the 13th Scandinavian Conference on Image Analysis*, 2003,
  p. 363–370. [DOI: 10.1007/3-540-45103-X_50](https://doi.org/10.1007/3-540-45103-X_50).
