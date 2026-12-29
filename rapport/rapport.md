# Le jeu du camouflage : camoufleur contre détecteur, résolu comme un jeu à somme nulle

*Master 2 Informatique Visuelle 2026/2027 — Module Théorie des jeux — Projet final*

DJADI Boudjemaa, AYMEN Boukaoula, ALIOUANE Hocine 

## Résumé

Ce projet traite un problème de vision par ordinateur, la **détection d'objets camouflés**, comme un **jeu à deux joueurs à somme nulle**. Le camoufleur choisit la texture d'un objet ; le détecteur choisit ses poids ; le gain du camoufleur est le taux de non-détection.

Au lieu d'un entraînement adverse naïf (alternance de meilleures réponses, comme dans un GAN), nous résolvons le jeu par **PSRO / Double Oracle** : à chaque itération, chaque joueur ajoute une meilleure réponse à sa population de stratégies, et le méta-jeu empirique est résolu par **notre implémentation de Lemke-Howson** (projet 1), comparée à Hedge et au méta-solveur uniforme. La convergence est mesurée par l'**exploitabilité** (projets 1 et 2).

En 20 itérations, l'exploitabilité passe de 0,94 à 0,12 avec Lemke-Howson et à 0,08 avec Hedge, contre 0,23 avec le méta-solveur uniforme : résoudre le méta-jeu vers l'équilibre rapproche 2 à 3 fois plus de l'équilibre que le fictitious play. Sous une attaque nouvelle et plus forte que celles de l'entraînement, les détecteurs issus du jeu manquent 33 % à 39 % des objets, contre 77 % pour un détecteur entraîné avec des camouflages aléatoires et 96 % pour le détecteur initial (significatif sur 3 graines, tests de Wilcoxon avec correction de Holm).

Les camouflages appris trompent une architecture jamais vue (MobileNetV3) dans environ 50 % des cas, contre 0,4 % sans camouflage. Mais nos résultats n'établissent pas que PSRO dépasse l'entraînement adverse naïf en robustesse finale, ni que Hedge l'emporte sur Lemke-Howson, et aucune défense ne résiste hors du domaine de fonds d'entraînement (photos COCO). Enfin, tout camouflage est trouvé par un détecteur entraîné contre lui : dans ce jeu, le détecteur gagne dès qu'il peut s'adapter.

## Plan du rapport

| Partie | Contenu |
|---|---|
| 1 | Le problème et son utilité réelle ; lien avec les projets 1 et 2 |
| A | État de l'art |
| B | Modélisation : joueurs, stratégies, gains, PSRO, pseudo-code |
| C | Implémentation et validation |
| E | Protocole expérimental et résultats |
| F | Analyse : quand le jeu aide, n'aide pas, ou coûte trop cher ; limites |
| — | Conclusion, références, annexes (reproduction, glossaire) |

## 1. Le problème

### 1.1 Pourquoi un jeu

Un détecteur d'objets (voiture autonome, caméra de surveillance, détection de drones) est entraîné sur des objets « normaux ». Un adversaire qui connaît le détecteur peut peindre l'objet pour qu'il ne soit plus vu : c'est le camouflage adverse. La réponse habituelle, l'**entraînement adverse**, alterne : on trouve une attaque, on réentraîne le détecteur contre elle, on recommence. Chaque détecteur ne se défend alors que contre la dernière attaque, et rien ne garantit qu'il ne redevienne pas vulnérable aux anciennes. C'est exactement la situation d'un jeu à somme nulle où l'on ne joue que des meilleures réponses successives, qui peut cycler (comme le jeu de Shapley étudié au projet 1, où le fictitious play ne converge pas).

Le bon objet est donc l'**équilibre de Nash** du jeu camoufleur contre détecteur : un mélange de détecteurs qu'aucun camouflage ne trompe plus que la valeur du jeu, et un mélange de camouflages qu'aucun détecteur ne trouve plus souvent. Le jeu est trop grand pour être écrit (une stratégie est une image ou les millions de poids d'un réseau) ; nous le résolvons par **PSRO** [3, 4], qui ne construit qu'un petit méta-jeu entre les stratégies déjà découvertes.

### 1.2 Utilité réelle

1. **Tester un détecteur avant son déploiement (« red team »).** PSRO trouve automatiquement le pire camouflage, et l'exploitabilité donne un chiffre de robustesse mesurable, au lieu de quelques attaques choisies à la main.
2. **Un détecteur robuste à tous les camouflages connus**, et non au dernier seulement : le mélange de Nash des détecteurs, comparé à l'entraînement adverse naïf (partie E).
3. **Évaluer des motifs de camouflage** (militaires, affûts d'observation de la faune, dissimulation de matériel) par un critère objectif : la non-détection face au meilleur détecteur qui leur répond.
4. **Protection de la vie privée** face à la surveillance automatique : le même jeu, du point de vue du camoufleur.

**Limites assumées dès maintenant** : les textures sont numériques, plaquées sur des images ; un camouflage peint subit l'éclairage, l'angle de vue et l'impression, et nous ne montrons pas ce transfert physique (section E.7). Le détecteur (ResNet-18 à carte de chaleur) est plus petit que les détecteurs industriels.

### 1.3 Lien avec les projets précédents

| Projet | Question | Ce qui est réutilisé ici |
|---|---|---|
| 1 — *Un jeu à somme nulle dans une métaheuristique* | Calculer des équilibres de Nash (GA, Lemke-Howson, Hedge) | **Lemke-Howson** (copié sans modification) comme méta-solveur ; **Hedge** comme méta-solveur concurrent ; l'**exploitabilité** comme mesure |
| 2 — *Prédiction de l'équilibre de Nash en stratégies mixtes* | Prédire un équilibre par un réseau de neurones | La leçon que l'exploitabilité, et non la distance à un équilibre de référence, est la bonne mesure ; la rigueur du protocole (jeux de test jamais vus) |
| 3 — ce projet | **Utiliser** un équilibre de Nash pour résoudre un problème de vision | — |

Les trois projets forment une suite : calculer un équilibre, le prédire, puis s'en servir.

## Partie A : État de l'art

**Jeux à somme nulle et équilibre.** Le théorème minimax de von Neumann [5] garantit qu'un jeu fini à somme nulle a une valeur et des stratégies mixtes optimales, qui sont ses équilibres de Nash [6]. Lemke-Howson [7] calcule un équilibre de tout jeu bimatriciel ; dans le cas à somme nulle, la programmation linéaire donne la même valeur (nous l'utilisons comme vérification). Le fictitious play [8] converge en valeur dans les jeux à somme nulle [9] ; Hedge (mises à jour multiplicatives) joué par les deux joueurs donne des stratégies moyennes qui convergent vers le minimax [10].

**Les GAN comme jeux.** Un GAN [11] est un jeu à somme nulle entre un générateur et un discriminateur, entraîné par descente de gradient alternée ; cette dynamique peut osciller au lieu de converger. Notre ligne de base « alternance naïve » est l'équivalent, pour le camouflage, de cet entraînement.

**Double Oracle et PSRO.** Double Oracle [3] résout un grand jeu à somme nulle en faisant croître deux ensembles de stratégies : à chaque itération, on résout le jeu restreint, puis chaque joueur ajoute une meilleure réponse au mélange de l'autre ; l'algorithme s'arrête quand aucune meilleure réponse n'améliore le gain. PSRO [4] généralise cette idée quand les meilleures réponses sont apprises (réseaux de neurones) et que le jeu restreint est un « méta-jeu » estimé empiriquement ; le méta-solveur peut être Nash, uniforme (fictitious play) ou autre. Lanctot et al. [4] définissent aussi l'exploitabilité que nous utilisons depuis le projet 1.

**Exemples adverses et camouflage.** Athalye et al. [12] montrent qu'un exemple adverse robuste aux transformations (position, échelle, éclairage) s'obtient en optimisant l'espérance sur ces transformations (EOT) ; nous utilisons EOT pour le camoufleur. Brown et al. [13] introduisent le patch adverse universel ; Thys et al. [14] trompent un détecteur de personnes avec un patch imprimé porté devant le corps. Des travaux récents apprennent des camouflages adverses couvrant tout un véhicule 3D [15, 16] *(références [15, 16] à vérifier avant le rendu)*. Ces travaux attaquent un détecteur **fixe** : ils calculent une seule meilleure réponse, pas un équilibre.

**Défense par entraînement adverse.** Madry et al. [17] formulent la robustesse comme un problème min-max et l'approchent par entraînement adverse ; Brückner et Scheffer [18] modélisent la prédiction face à un adversaire comme un jeu de Stackelberg. Ces approches cherchent un seul modèle robuste ; elles ne construisent pas un mélange de modèles à l'équilibre.

**Positionnement.** À notre connaissance, dans les sources consultées, le camouflage contre la détection n'a pas été résolu comme un jeu à somme nulle par PSRO avec un méta-solveur exact et une mesure d'exploitabilité. Notre contribution est cette formulation, sa comparaison honnête à l'entraînement adverse naïf, et l'évaluation de ses deux équilibres (camouflage et détecteur) sur des attaques, architectures et fonds jamais vus.

## Partie B : Modélisation

### B.1 Les scènes

Une scène est une image de 256 × 256 pixels : un fond naturel, sur lequel on colle un objet. L'objet est une silhouette parmi quatre (ellipse, boîte, véhicule, personne) remplie par la texture du camoufleur. Les fonds viennent de DTD [19] (*Describable Textures Dataset* : écorce, herbe, pierre, feuillage…), découpés au hasard : 1 500 fonds de la partie *train* de DTD pour l'entraînement, 500 de la partie *test* pour l'évaluation (fonds disjoints).

Chaque placement est tiré au hasard (EOT [12]) : centre dans [−0,6 ; 0,6]² (coordonnées normalisées), demi-taille dans [0,18 ; 0,32] de l'image, rotation uniforme, luminosité multipliée par un facteur dans [0,7 ; 1,3], flou gaussien de l'appareil d'écart-type 0, 0,6, 1,2 ou 1,8 pixel. La composition est **différentiable** par rapport à la texture (rééchantillonnage bilinéaire), ce qui permet d'optimiser la texture par gradient.

### B.2 Les joueurs et leurs stratégies

- **Le camoufleur (H)** : une stratégie pure est une texture τ de 64 × 64 pixels RVB, paramétrée par τ = sigmoïde(z), donc toujours valide.
- **Le détecteur (S)** : une stratégie pure est un jeu de poids θ d'un réseau qui produit une **carte de chaleur** (comme CenterNet [20]) : ResNet-18 [21] pré-entraîné sur ImageNet, dont on fusionne les caractéristiques de pas 8 (couche 2) et de pas 16 (couche 3, ré-échantillonnée), comme dans un FPN [22], suivies d'une convolution 1 × 1, puis ré-échantillonnage à la taille de l'image. La réponse du détecteur est le maximum de la carte ; il **trouve** l'objet si ce maximum tombe dans la silhouette.

### B.3 Le gain

Sur un ensemble fixé de 500 scènes d'évaluation (fonds d'évaluation, placements tirés une fois pour toutes), le gain du camoufleur est

M[τ, θ] = taux de non-détection de θ sur les scènes portant la texture τ,

et celui du détecteur est −M[τ, θ] : le jeu est **à somme nulle**. M est dans [0, 1], donc comparable d'une expérience à l'autre.

Pour l'entraînement, les deux joueurs optimisent le même score différentiable : le logarithme de la masse de la carte de chaleur (softmax spatial) qui tombe sur l'objet, log P(trouvé) ≤ 0. Le détecteur le maximise, le camoufleur le minimise : la version différentiable du même jeu à somme nulle.

### B.4 Meilleures réponses

- **Camoufleur** : à partir d'une texture aléatoire, 300 pas d'Adam (pas 0,05, lots de 32 scènes tirées au hasard) qui minimisent Σ_j y_j · log P_j(trouvé), la moyenne pondérée par le mélange y des détecteurs (les détecteurs de poids < 10⁻³ sont ignorés).
- **Détecteur** : copie du détecteur de plus grand poids dans y (démarrage à chaud), puis 300 pas d'AdamW (pas 10⁻⁴, lots de 32) sur des scènes dont la texture est tirée selon le mélange x des camouflages, avec 30 % d'objets unis pour ne pas oublier les objets non camouflés.

Ces meilleures réponses sont **approchées** (optimisation locale, budget fixe), comme dans tout PSRO à base de réseaux.

### B.5 L'algorithme : PSRO

```
Populations initiales : H = {bruit uniforme, couleur moyenne des fonds}
                        S = {détecteur entraîné 2 000 pas sur des objets unis}
M ← matrice des gains de toutes les paires (sur les 500 scènes d'évaluation)
pour k = 1 .. 20 :
    (x, y) ← méta-solveur(M)                    # Lemke-Howson | Hedge | uniforme
    v ← xᵀ M y                                   # valeur du méta-jeu
    τ_k ← meilleure réponse du camoufleur à y    # B.4
    θ_k ← meilleure réponse du détecteur à x     # B.4
    ajouter τ_k à H et θ_k à S ; compléter M (une ligne, une colonne)
    exploitabilité_k ← (M[τ_k, :] · y − v) + (v − x · M[:, θ_k])
sortie : les populations, M, et le dernier (x, y) — un équilibre approché
```

**Méta-solveurs comparés.** (1) **Lemke-Howson** sur le jeu bimatriciel (M, −M), notre implémentation du projet 1 ; (2) **Hedge** joué par les deux joueurs pendant 5 000 itérations, avec η = √(8 ln n / T), stratégies moyennes (projet 1) ; (3) **uniforme** : chaque stratégie découverte a le même poids, ce qui fait de PSRO un fictitious play.

**Exploitabilité.** C'est le gain total que les deux joueurs obtiennent en passant à leur nouvelle meilleure réponse. Elle vaut 0 à un équilibre de Nash. Comme nos meilleures réponses sont approchées, c'est une **borne inférieure** de la vraie exploitabilité : une valeur basse signifie « nos meilleures attaques et défenses ne gagnent plus rien », pas « aucune attaque n'existe ».

### B.6 Pourquoi un jeu à somme nulle et PSRO sont adaptés

1. **Le conflit est réellement à somme nulle** : chaque objet trouvé est un échec du camoufleur.
2. **L'ensemble des stratégies est immense** (images, poids de réseaux) : on ne peut pas écrire la matrice du jeu, mais on sait calculer des meilleures réponses par gradient. C'est exactement le cadre de Double Oracle et PSRO.
3. **Un mélange est plus robuste qu'une stratégie pure** : face à un mélange de détecteurs, une attaque doit tromper plusieurs réseaux à la fois.
4. **Le coût du jeu lui-même est négligeable** : le méta-jeu fait au plus 22 × 21 cases (à 20 itérations) ; Lemke-Howson le résout en millisecondes. Le coût est celui des meilleures réponses et du calcul de M.

## Partie C : Implémentation

### C.1 Modules

| Module | Rôle |
|---|---|
| `camogame/scenes.py` | silhouettes, placements aléatoires (EOT), composition différentiable, fonds DTD ou dossier d'images (COCO), cache |
| `camogame/detector.py` | détecteur à carte de chaleur (ResNet-18, ou MobileNetV3 pour le transfert), score log P(trouvé), entraînement, taux de non-détection |
| `camogame/attack.py` | meilleure réponse du camoufleur |
| `camogame/lemke_howson.py` | Lemke-Howson du projet 1, **copié sans modification** |
| `camogame/nash.py` | méta-solveurs (Lemke-Howson, Hedge, uniforme), exploitabilité |
| `camogame/psro.py` | boucle PSRO, reprise après interruption |
| `camogame/patterns.py` | camouflages dessinés à la main (« woodland », « digital ») |
| `camogame/strategies.py` | stratégies comparées et leur évaluation scène par scène |
| `experiments/` | PSRO, lignes de base, évaluation, transfert, analyse |
| `app.py`, `demo.command` | démo interactive (Gradio), lancée d'un double-clic |
| `tests/` | 19 tests |

### C.2 Bibliothèques

PyTorch et torchvision (réseaux, ResNet-18 et MobileNetV3 pré-entraînés, DTD) ; NumPy ; SciPy pour la vérification par programmation linéaire et les tests de Wilcoxon ; Matplotlib pour les figures ; Gradio pour la démo seulement. Lemke-Howson et Hedge sont nos implémentations NumPy (projet 1).

### C.3 Validation

Les 19 tests vérifient notamment : que Lemke-Howson renvoie un équilibre d'exploitabilité < 10⁻⁸ sur pierre-papier-ciseaux et sur une variante à somme nulle du jeu de Shapley, et la **même valeur que la programmation linéaire** sur 10 méta-jeux aléatoires ; que Hedge s'en approche (exploitabilité < 0,05) ; que la texture est collée exactement dans la silhouette et que le fond est intact ailleurs ; que la meilleure réponse du camoufleur fait baisser le score de détection de son détecteur cible ; que les gains sont dans [0, 1] ; qu'un PSRO interrompu puis repris donne **exactement la même matrice** M qu'un PSRO continu ; que les motifs dessinés ont 4 couleurs ordonnées ; que la démo produit des images valides pour une photo non carrée, et qu'une manche du jeu « Trouvez l'objet » compte correctement les points (clic dans l'objet = trouvé).

### C.4 La démo

Une application (Gradio, sur le processeur d'un ordinateur portable, sans Internet) rend le jeu visible :

- **« Trouvez l'objet ! »** : un objet porte un camouflage tiré selon le mélange de Nash x ; le joueur clique où il pense le voir ; on révèle ensuite le vrai objet et les réponses du détecteur simple et d'un détecteur tiré selon le mélange de Nash y (la stratégie mixte du détecteur, jouée réellement). Un tableau des scores compare humains et IA.
- **« Cacher l'objet »** : sur une photo quelconque ou une image de la webcam, un clic place l'objet camouflé ; la carte de chaleur de chaque détecteur montre où il cherche.
- **« Comment le jeu a été résolu »** : les camouflages de l'équilibre et leurs poids, l'exploitabilité au fil des itérations, les figures de l'analyse.

### C.5 Ce que le pilote a changé

Démarche « pilote d'abord », comme au projet 1 (128 × 128, 3 itérations) :

1. **Résolution du détecteur.** Avec une carte de chaleur de pas 16 seulement, le détecteur initial manquait **9 %** des objets unis, et **27 %** des silhouettes de personne (contre 0,8 % des ellipses et des boîtes) : sa réponse tombait à côté des objets fins. Le contraste de couleur avec le fond n'expliquait pas ces échecs (pas de tendance). Après ajout des caractéristiques de pas 8, il n'en manque plus que **1,0 %** à 128 × 128 et **0,0 %** à 256 × 256.
2. **Apprentissage par raccourci.** À 256 × 256, le détecteur initial, parfait sur les objets unis, manque **58,8 %** des objets couverts de **bruit aléatoire** (et 0 % des objets de la couleur moyenne des fonds). Entraîné sur des objets unis, il a appris « une zone unie = l'objet », un raccourci [23] qu'une simple texture aléatoire déjoue. C'est l'argument concret de ce projet : un détecteur parfait sur données propres n'est pas robuste.
3. **Le jeu fonctionne.** Exploitabilité du pilote : 0,73 → 0,65 → 0,35 en trois itérations.

## Partie E : Expérimentation

### E.1 Protocole

| Élément | Valeur |
|---|---|
| Images | 256 × 256, fonds DTD (1 500 d'entraînement, 500 d'évaluation, disjoints) |
| PSRO | 20 itérations (évaluation des sections E.3 à E.6 sur les populations à 12 itérations) ; meilleures réponses 300 pas chacune ; détecteur initial 2 000 pas ; M sur 500 scènes |
| Méta-solveurs | Lemke-Howson, Hedge, uniforme (fictitious play) |
| Graines | 3 par méta-solveur (9 exécutions de PSRO) |
| Matériel | Google Colab, GPU NVIDIA T4 |

**Lignes de base** (même détecteur initial que PSRO pour la même graine, même calcul par tour) :

| Nom | Camp | Description |
|---|---|---|
| noise, mean_bg | camoufleur | bruit uniforme ; couleur moyenne des fonds |
| woodland, digital | camoufleur | motifs dessinés à la main, 4 couleurs prises dans les fonds (quartiles de luminance) |
| adv_single | camoufleur | une seule attaque, contre le détecteur initial (ce que fait la littérature sur le camouflage adverse) |
| alternating | les deux | alternance naïve de meilleures réponses pendant 12 tours (entraînement adverse « à la GAN ») : dernier camouflage, dernier détecteur |
| plain | détecteur | détecteur initial (objets unis) |
| augmented | détecteur | détecteur initial réentraîné 3 600 pas sur 300 camouflages aléatoires (bruit, woodland, digital) : même budget que le détecteur de PSRO |
| psro_lh, psro_hedge, psro_uniform | les deux | mélanges finaux de PSRO |

**Évaluation** (sur 1 000 **nouvelles** scènes, placements jamais utilisés) :

1. **Évaluation croisée** : chaque stratégie de camouflage contre chaque stratégie de détection.
2. **Test « red team »** : contre chaque stratégie de détection, une **nouvelle** attaque (1 000 pas, plus de 3 fois le budget des meilleures réponses de PSRO) ; contre chaque camouflage, un **nouveau** détecteur (1 000 pas).
3. **Transfert** : vers une architecture jamais vue (MobileNetV3 [24], entraîné sur objets unis, et augmenté), et vers des fonds jamais vus (photos COCO [25]).
4. **Statistiques** : moyenne ± écart-type sur les 3 graines ; tests de Wilcoxon appariés sur les scènes, avec correction de Holm, comme au projet 1.

### E.2 Convergence de PSRO

![Exploitabilité et valeur du méta-jeu au fil des itérations (moyenne et écart-type sur 3 graines)](figures/exploitability.png)

| Méta-solveur | it. 1 | moyenne it. 4 à 8 | it. 12 | moyenne it. 16 à 20 | exploitabilité finale (it. 20) | valeur finale | exploitabilité de (x, y) dans le méta-jeu final |
|---|---|---|---|---|---|---|---|
| PSRO + Lemke-Howson | 0,94 | **0,477** | 0,321 | 0,176 | 0,122 ± 0,035 | 0,080 ± 0,037 | **0,000** ± 0,000 |
| PSRO + Hedge | 0,94 | 0,489 | **0,199** | **0,121** | **0,077** ± 0,038 | 0,059 ± 0,022 | 0,015 ± 0,001 |
| PSRO uniforme (fictitious play) | 0,95 | 0,531 | 0,311 | 0,269 | 0,228 ± 0,031 | 0,182 ± 0,004 | 0,262 ± 0,009 |

*3 graines par méta-solveur. Les moyennes sur des plages d'itérations sont calculées sur les journaux des 9 exécutions. Les exécutions ont d'abord tourné 12 itérations, puis ont été prolongées à 20 depuis leurs points de reprise.*

1. **PSRO converge avec les trois méta-solveurs.** L'exploitabilité baisse dans les 9 exécutions sans exception : de 0,94 à 0,12 (Lemke-Howson), 0,08 (Hedge) et 0,23 (uniforme).
2. **Un méta-solveur de Nash accélère le début.** À l'itération 3, Lemke-Howson et Hedge sont à 0,55 et 0,60, contre 0,73 pour l'uniforme ; sur les itérations 4 à 8, ils restent en avance (0,48 et 0,49 contre 0,53).
3. **À 12 itérations, les trois étaient au même niveau ; à 20, l'uniforme décroche.** Sur les itérations 10 à 12, les trois étaient entre 0,29 et 0,33. Ensuite, Lemke-Howson et Hedge continuent de baisser (0,18 et 0,12 en moyenne sur les itérations 16 à 20), alors que l'uniforme plafonne vers 0,27. À l'itération 20, l'uniforme est au-dessus des deux autres sur chacune des 3 graines (0,19 à 0,26, contre 0,03 à 0,16).
4. **Hedge et Lemke-Howson ne sont pas départagés.** Hedge finit plus bas en moyenne (0,077 contre 0,122), mais l'écart est de l'ordre d'un écart-type et Lemke-Howson est devant sur une graine sur trois (graine 2 : 0,074 contre 0,094).
5. **Le calcul exact fait osciller le jeu.** Avec Lemke-Howson et Hedge, la valeur du méta-jeu saute (0,57 à l'itération 2, 0,08 à l'itération 3, 0,40 à l'itération 4), et l'exploitabilité remonte parfois d'une itération à l'autre (Lemke-Howson, graine 0 : 0,35 puis 0,43 aux itérations 13 et 14) : chaque nouvelle stratégie peut changer tout le support de l'équilibre. Avec l'uniforme, la valeur descend sans à-coups (0,32 → 0,18).
6. **Résoudre le méta-jeu compte, mais pas seul.** La dernière colonne mesure l'exploitabilité de (x, y) *dans le méta-jeu final* : nulle pour Lemke-Howson (équilibre exact), faible pour Hedge (0,015), grande pour l'uniforme (0,262), qui ne cherche pas l'équilibre. Les deux méta-solveurs qui visent l'équilibre sont aussi ceux qui s'en rapprochent dans le **vrai** jeu. Mais leur exploitabilité dans le vrai jeu (0,08 à 0,12) reste bien au-dessus de leur exploitabilité dans le méta-jeu (0 à 0,015) : l'écart restant vient de la **population**, à laquelle les nouvelles meilleures réponses ajoutent encore des stratégies que le méta-jeu ne contient pas.
7. **La valeur du jeu baisse.** À l'équilibre trouvé, le camouflage échappe au détecteur dans 6 % à 8 % des scènes (Lemke-Howson et Hedge), contre 15 % à l'itération 12. L'uniforme, qui n'est pas à l'équilibre du méta-jeu, la surestime (18 %).

### E.3 Le méta-jeu et l'équilibre

![Méta-jeu final de PSRO + Lemke-Howson (graine 0) et marges de l'équilibre de Nash](figures/metagame.png)

La figure montre la matrice finale M (14 camouflages × 13 détecteurs) de l'exécution Lemke-Howson, graine 0, avec l'équilibre calculé dans les marges.

- **La structure est celle d'une course aux armements.** Sous la diagonale, les cases sont claires : chaque camouflage trompe les détecteurs plus anciens que lui. À droite, les colonnes sont sombres : chaque nouveau détecteur trouve les camouflages précédents. La première colonne (détecteur initial) est claire pour tous les camouflages sauf la couleur unie (ligne 1) : c'est l'apprentissage par raccourci de la section C.5.
- **L'équilibre a un petit support.** Il met un poids non nul sur 5 camouflages sur 14 (poids 0,44 ; 0,22 ; 0,19 ; 0,13 ; 0,02), tous parmi les plus récents (n° 10 à 13), et sur 5 détecteurs sur 13 (n° 2, 5, 8, 10, 12, poids d'environ 0,10 à 0,40). Les premiers camouflages sont dominés et reçoivent un poids nul. Les détecteurs retenus sont étalés sur toute l'exécution : l'équilibre garde la mémoire des anciennes défenses.

![Camouflages du support de l'équilibre (ligne 1), une scène d'évaluation (ligne 2, contour vert = objet) et la carte de chaleur du détecteur principal (ligne 3)](figures/gallery.png)

Les camouflages appris ne ressemblent pas à des camouflages « naturels ». Ce sont des motifs de lignes et de taches à haute fréquence, adaptés aux faiblesses des réseaux plutôt qu'à l'œil humain. Le bord de chaque texture reste du bruit : ces pixels tombent rarement dans une silhouette, donc l'optimisation ne les modifie presque pas.

### E.4 Évaluation croisée et test « red team »

Toutes les valeurs sont des taux de non-détection sur 1 000 scènes jamais vues, en moyenne ± écart-type sur les 3 graines.

**Évaluation croisée** (camouflage en ligne, détecteur en colonne ; plus haut = camouflage meilleur) :

| camouflage \ détecteur | plain | augmented | alternating | psro_lh | psro_hedge | psro_uniform |
|---|---|---|---|---|---|---|
| noise | 0,432 ± 0,113 | 0,001 ± 0,001 | 0,020 ± 0,018 | 0,016 ± 0,006 | 0,013 ± 0,001 | 0,047 ± 0,003 |
| mean_bg | 0,003 ± 0,001 | 0,002 ± 0,001 | 0,005 ± 0,001 | 0,009 ± 0,003 | 0,009 ± 0,004 | 0,005 ± 0,001 |
| woodland | 0,373 ± 0,099 | 0,010 ± 0,002 | 0,106 ± 0,074 | 0,085 ± 0,027 | 0,068 ± 0,011 | 0,112 ± 0,006 |
| digital | 0,683 ± 0,073 | 0,013 ± 0,003 | 0,116 ± 0,080 | 0,105 ± 0,017 | 0,070 ± 0,030 | 0,134 ± 0,011 |
| adv_single | 0,950 ± 0,019 | 0,301 ± 0,139 | 0,054 ± 0,033 | 0,038 ± 0,016 | 0,017 ± 0,004 | 0,120 ± 0,007 |
| alternating | 0,491 ± 0,104 | 0,113 ± 0,062 | 0,002 ± 0,001 | 0,067 ± 0,037 | 0,053 ± 0,021 | 0,136 ± 0,027 |
| psro_lh | 0,595 ± 0,135 | 0,232 ± 0,057 | 0,124 ± 0,021 | 0,134 ± 0,029 | 0,079 ± 0,006 | 0,213 ± 0,025 |
| psro_hedge | 0,700 ± 0,052 | 0,123 ± 0,041 | 0,108 ± 0,017 | 0,108 ± 0,011 | 0,077 ± 0,004 | 0,203 ± 0,008 |
| psro_uniform | 0,738 ± 0,035 | 0,181 ± 0,020 | 0,109 ± 0,038 | 0,088 ± 0,015 | 0,069 ± 0,009 | 0,207 ± 0,009 |

- Le **détecteur initial** (plain) est trompé par tout, sauf la couleur unie : 37 % de non-détection sous le motif woodland, 68 % sous le motif digital, 95 % sous une seule attaque adverse.
- Le **détecteur augmenté** paraît excellent sur woodland, digital et le bruit (≤ 1,3 %). Mais ces trois familles sont exactement celles de son entraînement : la comparaison est biaisée en sa faveur. Sur les camouflages adverses, qu'il n'a pas vus, il manque 11 % à 30 % des objets.
- Les **camouflages de PSRO** trompent tous les détecteurs qui n'ont pas été entraînés contre eux : 60 % à 74 % de non-détection contre le détecteur initial, 12 % à 23 % contre le détecteur augmenté.

**Test « red team »** : une nouvelle attaque de 1 000 pas contre chaque détecteur (plus bas = détecteur plus robuste).

| détecteur | non-détection sous la pire attaque |
|---|---|
| plain | 0,962 ± 0,019 |
| augmented | 0,768 ± 0,069 |
| alternating | 0,354 ± 0,112 |
| psro_lh | 0,365 ± 0,116 |
| psro_hedge | 0,387 ± 0,050 |
| psro_uniform | **0,330** ± 0,034 |

Wilcoxon apparié sur les 1 000 scènes, psro_lh contre chaque autre détecteur, p corrigé de Holm (+ = psro_lh significativement plus robuste, − = moins robuste) :

| contre | graine 0 | graine 1 | graine 2 |
|---|---|---|---|
| plain | + (p = 5·10⁻¹³⁶) | + (9·10⁻¹²⁴) | + (6·10⁻¹⁶⁸) |
| augmented | + (1·10⁻⁷¹) | + (2·10⁻⁶⁴) | + (3·10⁻¹⁵²) |
| alternating | + (0,012) | − (1·10⁻⁸) | + (5·10⁻⁸) |
| psro_hedge | − (7·10⁻³⁹) | − (3·10⁻¹²) | + (3·10⁻⁵⁹) |
| psro_uniform | − (4·10⁻⁵⁵) | − (3·10⁻¹⁴) | + (2·10⁻⁴⁹) |

1. **Les détecteurs issus du jeu sont environ deux fois plus robustes que les défenses classiques.** Sous la pire attaque, ils manquent 33 % à 39 % des objets, contre 77 % pour le détecteur augmenté et 96 % pour le détecteur initial. La différence est significative sur les trois graines.
2. **La robustesse du détecteur augmenté est une illusion.** Parfait sur les motifs qu'il a vus, il est trompé 77 % du temps par une attaque qui le vise.
3. **Contre l'alternance naïve, aucune différence n'est établie.** Le signe du test change d'une graine à l'autre (+, −, +). Il en va de même entre les trois méta-solveurs.

**Nouveau détecteur contre chaque camouflage** (un détecteur entraîné 1 000 pas contre le camouflage, ou contre le mélange ; plus haut = camouflage plus robuste) : **tous les camouflages sont trouvés**. La non-détection va de 0,000 (noise, mean_bg) à 0,007 (mélanges de PSRO). Les mélanges de PSRO font significativement mieux que les camouflages fixes sur les graines 0 et 2 (Wilcoxon), mais l'écart est de quelques millièmes : il est significatif et pratiquement nul. **Dans ce jeu, le détecteur gagne dès qu'il peut s'entraîner contre le camouflage**, même contre un mélange de 5 textures. Le camoufleur ne gagne que contre les détecteurs qui ne l'ont pas encore vu.

### E.5 Alternance naïve : cycle ou non ?

![Alternance naïve, graine 0 : non-détection du camouflage du tour i par le détecteur obtenu après le tour j](figures/cycling.png)

- **Chaque attaque bat la défense précédente.** Juste sous la diagonale (j = i − 1), les cases sont claires : le camouflage du tour i trompe le détecteur qui le précède.
- **Chaque défense élimine l'attaque qu'elle vise.** Sur la diagonale (j = i), les cases sont noires.
- **Mais les défenses oublient.** Au-dessus de la diagonale, d'anciens camouflages trompent de nouveau des détecteurs plus récents (cases violettes, jusqu'à environ 0,4). En moyenne, le dernier détecteur de l'alternance manque **7,3 % ± 2,2 %** des camouflages des tours précédents, et **37,5 %** sur les fonds COCO (graine 0).

Ce n'est pas un cycle strict, où les mêmes stratégies reviendraient périodiquement : c'est une suite d'attaques nouvelles, avec un **oubli partiel** des anciennes. PSRO n'a pas ce défaut : sa population conserve tous les détecteurs, et l'équilibre en retient d'anciens (section E.3).

### E.6 Transfert

**Vers une architecture jamais vue (MobileNetV3)** : non-détection de chaque camouflage, 3 graines.

| camouflage | MobileNet initial | MobileNet augmenté |
|---|---|---|
| mean_bg (sans camouflage) | 0,004 ± 0,003 | 0,003 ± 0,003 |
| noise | 0,223 ± 0,026 | 0,001 ± 0,001 |
| woodland | 0,281 ± 0,063 | 0,003 ± 0,001 |
| digital | 0,468 ± 0,074 | 0,005 ± 0,004 |
| adv_single | 0,485 ± 0,021 | 0,090 ± 0,033 |
| alternating | 0,295 ± 0,026 | 0,055 ± 0,043 |
| psro_lh | 0,369 ± 0,179 | **0,104** ± 0,064 |
| psro_hedge | 0,487 ± 0,120 | 0,046 ± 0,018 |
| psro_uniform | **0,517** ± 0,063 | 0,086 ± 0,017 |

1. **Les camouflages appris transfèrent.** Contre un MobileNet qu'aucun d'eux n'a vu, le mélange de PSRO uniforme fait 52 % de non-détection, contre 0,4 % sans camouflage.
2. **Mais PSRO ne bat pas clairement les camouflages plus simples.** Contre le MobileNet initial, les mélanges de Hedge et de l'uniforme (0,49 et 0,52) sont au niveau d'une attaque unique (0,49) et du motif digital (0,47). Les tests de Wilcoxon de psro_lh contre adv_single changent de signe selon la graine.
3. **psro_lh est très instable** : de 0,16 à 0,60 selon la graine. Son équilibre ne retient que quelques camouflages, donc le résultat dépend fortement de ceux-là.
4. **Le MobileNet augmenté résiste presque à tout** (≤ 10 %).

**Vers des fonds jamais vus (photos COCO, graine 0 seulement)** : les détecteurs, entraînés sur les textures de DTD, sont évalués sur des photos réelles, et les nouvelles attaques et nouveaux détecteurs sont entraînés sur des photos COCO.

| | plain | augmented | alternating | psro_lh | psro_hedge | psro_uniform |
|---|---|---|---|---|---|---|
| bruit (noise) | 0,956 | 0,017 | 0,042 | 0,059 | 0,089 | 0,136 |
| attaque unique (adv_single) | 1,000 | 0,701 | 0,339 | 0,237 | **0,194** | 0,218 |
| pire attaque (red team) | 1,000 | 0,974 | 0,869 | 0,830 | 0,873 | **0,826** |

1. **Le changement de domaine dégrade tous les détecteurs.** Sur des photos, le bruit seul trompe le détecteur initial 96 % du temps : les scènes COCO sont pleines de contours et de couleurs que les textures de DTD ne montraient pas.
2. **Les détecteurs de PSRO restent les plus robustes aux camouflages adverses**, y compris hors domaine : 19 % à 24 % de non-détection sous l'attaque unique, contre 70 % pour le détecteur augmenté. Au test « red team », psro_lh est significativement meilleur que plain, augmented, alternating et psro_hedge, et non différent de psro_uniform (Wilcoxon).
3. **Mais hors domaine, aucun détecteur ne résiste à une attaque ciblée** (83 % à 100 %). La robustesse apprise sur un domaine de fonds ne se transporte pas à un autre.
4. **Un camouflage connu est encore trouvé** : un nouveau détecteur entraîné sur photos COCO le trouve dans plus de 99 % des cas.

### E.7 Test physique (optionnel)

Non réalisé dans cette version. Le protocole prévu : imprimer les camouflages, les coller sur une boîte, prendre 20 à 30 photos au téléphone et y appliquer les détecteurs.

### E.8 Temps de calcul

Sur un GPU T4 (Colab), à 256 × 256 : les 12 premières itérations d'une exécution de PSRO (détecteur initial compris) durent **environ 25 minutes** (mesure de l'exécution PSRO + Lemke-Howson, graine 0), soit environ 2 minutes par itération en moyenne ; les 9 exécutions durent environ 3 h 45. Les itérations suivantes coûtent plus cher, car M et le support du mélange de détecteurs grandissent : environ 6 minutes par itération vers l'itération 15 avec Hedge (d'après l'horodatage des journaux). Avec Hedge et l'uniforme, dont le support contient presque tous les détecteurs, la meilleure réponse du camoufleur dépassait la mémoire du GPU (15 Go) vers l'itération 14 ; elle rétropropage maintenant détecteur par détecteur, ce qui donne le même gradient avec la mémoire d'un seul détecteur. Le méta-solveur est négligeable : sur 200 méta-jeux aléatoires de la taille atteinte à 12 itérations (14 × 13), Lemke-Howson met **0,43 ms** en médiane (0,82 ms au plus) et Hedge (5 000 itérations) 60 ms (processeur Apple M3) ; tout le coût vient des meilleures réponses et du calcul de M. Les lignes de base, l'évaluation et le transfert n'ont pas été chronométrés précisément : ils ont tourné en plusieurs sessions Colab, interrompues par les quotas de GPU et reprises grâce aux points de reprise. Pour la même raison, l'évaluation sur fonds COCO n'a été faite que pour la graine 0.

## Partie F : Analyse

### F.1 Ce que les résultats établissent

1. **PSRO converge sur ce jeu.** En 20 itérations, l'exploitabilité passe de 0,94 à 0,12 (Lemke-Howson) et 0,08 (Hedge), dans les 9 exécutions.
2. **Le jeu produit des détecteurs nettement plus robustes que les défenses classiques.** Sous une attaque nouvelle et plus forte que celles de l'entraînement, les détecteurs de PSRO manquent 33 % à 39 % des objets, contre 77 % pour le détecteur augmenté et 96 % pour le détecteur initial. C'est significatif sur les 3 graines, et cela reste vrai sur des photos réelles (COCO) face aux camouflages adverses.
3. **Une robustesse mesurée sur les attaques connues peut être illusoire.** Le détecteur augmenté est le meilleur de tous sur les motifs qu'il a vus, et l'un des pires face à une attaque qui le vise. Seul le test « red team » le révèle.
4. **Un méta-solveur qui vise l'équilibre converge mieux que le fictitious play.** Lemke-Howson et Hedge sont en avance dès les premières itérations, et à l'itération 20 ils sont 2 à 3 fois plus proches de l'équilibre que le méta-solveur uniforme (0,12 et 0,08 contre 0,23), sur chacune des 3 graines.
5. **Lemke-Howson résout le méta-jeu exactement** (exploitabilité nulle dans le méta-jeu final), en moins d'une milliseconde. La théorie des jeux ne coûte presque rien dans ce calcul.
6. **Dans ce jeu, le détecteur gagne s'il peut s'adapter.** Un détecteur entraîné contre un camouflage, ou contre le mélange de l'équilibre, le trouve dans plus de 99 % des cas, sur DTD comme sur COCO. Un camouflage ne trompe que les détecteurs qui ne l'ont pas encore vu.
7. **Les camouflages appris transfèrent à une architecture inconnue** : environ 50 % de non-détection contre MobileNetV3, contre 0,4 % sans camouflage.
8. **L'entraînement adverse naïf oublie** : son dernier détecteur manque 7 % des anciens camouflages sur DTD, 37 % sur COCO.

### F.2 Ce qu'ils n'établissent pas

1. **Que PSRO soit plus robuste que l'alternance naïve.** Au test « red team », l'alternance fait aussi bien (0,354 contre 0,33 à 0,39) et le signe du test de Wilcoxon change d'une graine à l'autre. L'avantage établi de PSRO sur l'alternance est la mémoire (point F.1.8) et la mesure d'exploitabilité, pas la robustesse finale.
2. **Que Hedge soit meilleur que Lemke-Howson.** Hedge finit plus bas en moyenne (0,077 contre 0,122), mais l'écart est de l'ordre d'un écart-type et ne va pas dans le même sens sur les 3 graines.
3. **Que l'équilibre soit atteint.** L'exploitabilité finale reste de 0,08 à 0,23 selon le méta-solveur. C'est une **borne inférieure**, car les meilleures réponses sont approchées : la vraie distance à l'équilibre est au moins celle-là. Lemke-Howson et Hedge décroissent encore à l'itération 20.
4. **Que les camouflages de PSRO transfèrent mieux qu'une attaque unique** : en transfert vers MobileNetV3, ils font jeu égal avec elle et avec le motif digital.
5. **Une robustesse d'un domaine de fonds à l'autre** : sur COCO, toutes les défenses s'effondrent sous une attaque ciblée. Ce résultat ne porte que sur une graine.
6. **Un transfert physique** : rien n'a été imprimé ni photographié.
7. **La généralité entre graines.** Les tests de Wilcoxon comparent des scènes au sein d'une graine. Avec 3 graines, la variabilité d'une exécution à l'autre est grande (psro_lh en transfert : de 0,16 à 0,60), et seuls les effets de même signe sur les 3 graines sont retenus comme établis.
8. **Un résultat pour d'autres détecteurs** : le jeu ne contient qu'une architecture (ResNet-18 à carte de chaleur, un objet par image).

### F.3 Quand le jeu aide, n'aide pas, ou coûte trop cher

**Le jeu aide**
- Quand le défenseur doit résister à un attaquant qui s'adapte : il gagne un facteur 2 sous la pire attaque par rapport aux défenses classiques.
- Pour choisir le méta-solveur : à 20 itérations, viser l'équilibre du méta-jeu (Lemke-Howson ou Hedge) rapproche 2 à 3 fois plus de l'équilibre du vrai jeu que le fictitious play (section E.2).
- Quand on veut **mesurer** la robustesse : l'exploitabilité donne un chiffre, alors que l'alternance ne dit pas si l'on a fini.
- Quand on ne veut pas oublier les anciennes attaques : la population de PSRO les garde, et l'équilibre retient d'anciens détecteurs.
- Pour un « red team » : chaque itération de PSRO livre un camouflage qui trompe les défenses existantes. Le méta-jeu (section E.3) montre exactement quels détecteurs sont vulnérables à quels camouflages.

**Le jeu n'aide pas**
- Pour la robustesse finale, contre une alternance de même budget, dans nos expériences.
- Quand le domaine de déploiement diffère du domaine d'entraînement : il faut faire tourner le jeu sur des fonds du domaine visé.
- Pour le camoufleur face à un défenseur qui s'adapte : aucun camouflage ne résiste à un détecteur entraîné contre lui. Pour la protection de la vie privée (section 1.2), cela veut dire qu'un camouflage fixe ne protège que tant qu'il n'est pas connu.

**Ce que le jeu coûte**
- Les meilleures réponses : autant que l'alternance, qui en calcule une par joueur et par tour.
- Le calcul de M : à l'itération k, une nouvelle ligne et une nouvelle colonne, soit environ 2k évaluations sur 500 scènes. Ce coût croît avec le nombre d'itérations.
- Le méta-solveur : négligeable (0,43 ms).
- Le déploiement d'un mélange de détecteurs : il faut stocker tous les détecteurs du support (5 ResNet-18 ici), mais chaque image n'en utilise qu'un, tiré selon y. Le coût par image est donc celui d'un seul détecteur.

Au total, une exécution de 12 itérations dure environ 25 minutes sur un GPU T4, et les itérations suivantes quelques minutes chacune : le jeu reste accessible avec des moyens d'étudiant.

### F.4 Limites

- Textures numériques : pas de preuve de transfert physique (section E.7, non réalisée).
- Scènes synthétiques (objet collé sur un fond) et silhouettes simples.
- Détecteur à carte de chaleur à un seul objet, plus simple qu'un détecteur multi-objets.
- Meilleures réponses approchées, à budget fixe ; 20 itérations ; 3 graines.
- Évaluation de robustesse et de transfert (sections E.3 à E.6) faite sur les populations à 12 itérations, avant la prolongation à 20 : elle n'a pas été refaite, faute de quota de GPU.
- Fonds COCO : une seule graine, faute de quota de GPU.

## Conclusion

Nous avons traité la détection d'objets camouflés comme un jeu à somme nulle entre un camoufleur et un détecteur, résolu par PSRO avec notre Lemke-Howson du projet 1 comme méta-solveur. Le jeu converge (exploitabilité de 0,94 à 0,08–0,12 en 20 itérations), et il produit des détecteurs deux fois plus robustes que les défenses classiques face à une attaque nouvelle. Il révèle aussi que la robustesse d'un détecteur augmenté, parfaite sur les motifs connus, ne tient pas face à une attaque qui le vise.

Les résultats négatifs sont aussi instructifs. À budget égal, l'entraînement adverse naïf atteint la même robustesse finale ; PSRO apporte en plus la mémoire des attaques passées et une mesure de la distance à l'équilibre. Le choix du méta-solveur compte : viser l'équilibre du méta-jeu, avec notre Lemke-Howson ou avec Hedge, rapproche 2 à 3 fois plus de l'équilibre que le fictitious play ; l'erreur qui reste vient de la population de stratégies. Et dans ce jeu, le détecteur gagne dès qu'il peut s'adapter : un camouflage ne trompe que les détecteurs qui ne l'ont pas encore vu.

Les trois projets forment ainsi une suite : calculer un équilibre (projet 1), le prédire (projet 2), puis s'en servir pour un problème de vision (projet 3).

Plusieurs suites sont possibles :
- plus d'itérations, pour savoir jusqu'où l'exploitabilité continue de baisser, et l'évaluation refaite sur les populations à 20 itérations ;
- des meilleures réponses plus diverses (plusieurs départs, plusieurs architectures dans la population) ;
- le jeu joué directement sur des fonds du domaine visé ;
- un test d'impression ;
- un détecteur multi-objets.

## Références

[1] Projet 1 du groupe : *Un jeu à somme nulle dans une métaheuristique : le duel de populations, puis le calcul d'équilibres de Nash.*
[2] Projet 2 du groupe : *Prédiction de l'équilibre de Nash en stratégies mixtes.*
[3] McMahan, H. B., Gordon, G. J., & Blum, A. (2003). Planning in the presence of cost functions controlled by an adversary. *ICML 2003*.
[4] Lanctot, M., et al. (2017). A unified game-theoretic approach to multiagent reinforcement learning. *Advances in Neural Information Processing Systems 30*.
[5] von Neumann, J. (1928). Zur Theorie der Gesellschaftsspiele. *Mathematische Annalen*, 100, 295–320.
[6] Nash, J. (1951). Non-cooperative games. *Annals of Mathematics*, 54(2), 286–295.
[7] Lemke, C. E., & Howson, J. T. (1964). Equilibrium points of bimatrix games. *SIAM Journal on Applied Mathematics*, 12(2), 413–423.
[8] Brown, G. W. (1951). Iterative solution of games by fictitious play. In *Activity Analysis of Production and Allocation*, pp. 374–376. Wiley.
[9] Robinson, J. (1951). An iterative method of solving a game. *Annals of Mathematics*, 54(2), 296–301.
[10] Freund, Y., & Schapire, R. E. (1999). Adaptive game playing using multiplicative weights. *Games and Economic Behavior*, 29(1–2), 79–103.
[11] Goodfellow, I., et al. (2014). Generative adversarial nets. *Advances in Neural Information Processing Systems 27*.
[12] Athalye, A., Engstrom, L., Ilyas, A., & Kwok, K. (2018). Synthesizing robust adversarial examples. *ICML 2018*.
[13] Brown, T. B., Mané, D., Roy, A., Abadi, M., & Gilmer, J. (2017). Adversarial patch. arXiv:1712.09665.
[14] Thys, S., Van Ranst, W., & Goedemé, T. (2019). Fooling automated surveillance cameras: adversarial patches to attack person detection. *CVPR Workshops 2019*.
[15] Wang, J., et al. (2021). Dual attention suppression attack: generate adversarial camouflage in physical world. *CVPR 2021*. *(à vérifier)*
[16] Wang, D., et al. (2022). FCA: learning a 3D full-coverage vehicle camouflage for multi-view physical adversarial attack. *AAAI 2022*. *(à vérifier)*
[17] Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. *ICLR 2018*.
[18] Brückner, M., & Scheffer, T. (2011). Stackelberg games for adversarial prediction problems. *KDD 2011*.
[19] Cimpoi, M., Maji, S., Kokkinos, I., Mohamed, S., & Vedaldi, A. (2014). Describing textures in the wild. *CVPR 2014*.
[20] Zhou, X., Wang, D., & Krähenbühl, P. (2019). Objects as points. arXiv:1904.07850.
[21] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*.
[22] Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). Feature pyramid networks for object detection. *CVPR 2017*.
[23] Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.
[24] Howard, A., et al. (2019). Searching for MobileNetV3. *ICCV 2019*.
[25] Lin, T.-Y., et al. (2014). Microsoft COCO: common objects in context. *ECCV 2014*.
[26] Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83.
[27] Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

## Annexe A : reproduire les résultats

Sur Google Colab (GPU T4), avec le notebook `notebooks/colab_run.ipynb`, cellules dans l'ordre ; chaque étape reprend là où elle s'est arrêtée après une déconnexion. En ligne de commande :

```
python -m pytest tests -q                                               # 19 tests
python experiments/run_psro.py --solver lh --seed 0 --out results/main  # x 3 solveurs x 3 graines
python experiments/run_baselines.py --seed 0 --out results/main         # x 3 graines
python experiments/evaluate.py --seed 0 --out results/main              # x 3 graines
python experiments/transfer.py --seed 0 --out results/main              # x 3 graines
python experiments/evaluate.py --seed 0 --backgrounds <dossier COCO val2017> --out results/main
python experiments/analyze.py --out results/main
python app.py --ckpt results/main/psro_lh_s0_256.pt --baselines results/main/baselines_s0_256.pt --share
```

## Annexe B : glossaire

- **Jeu à somme nulle** : ce que gagne un joueur, l'autre le perd. **Valeur** : le gain que chaque joueur peut se garantir.
- **Équilibre de Nash** : couple de stratégies (mixtes) où aucun joueur ne gagne à changer seul.
- **Stratégie pure / mixte** : une texture ou un détecteur précis / une loi de probabilité sur plusieurs.
- **Meilleure réponse** : la stratégie qui maximise le gain contre une stratégie (ou un mélange) fixée de l'adversaire.
- **Double Oracle, PSRO** : résolution d'un grand jeu en ajoutant à chaque itération une meilleure réponse par joueur et en résolvant le petit jeu restreint (méta-jeu).
- **Méta-jeu, méta-solveur** : la matrice des gains entre stratégies déjà découvertes ; l'algorithme qui la résout.
- **Exploitabilité** : gain total obtenu en passant à une meilleure réponse ; nulle à un équilibre. Ici, borne inférieure.
- **Fictitious play** : chaque joueur répond au mélange uniforme des stratégies passées de l'autre.
- **EOT** (*Expectation Over Transformation*) : optimiser une attaque en moyenne sur des transformations aléatoires (position, échelle, éclairage, flou).
- **Carte de chaleur** : image de scores produite par le détecteur ; son maximum est la position prédite de l'objet.
- **Red team** : attaquer son propre système pour en mesurer la robustesse.
- **Apprentissage par raccourci** : un réseau qui réussit grâce à un indice facile (ici « zone unie ») au lieu du concept visé.
