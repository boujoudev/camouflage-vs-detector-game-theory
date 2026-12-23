# Le jeu du camouflage

**Camoufleur contre détecteur d'objets, résolu comme un jeu à somme nulle.**

Projet final du module *Théorie des jeux*, Master 2 Informatique Visuelle (2026/2027).
DJADI Boudjemaa, AYMEN Boukaoula, ALIOUANE Hocine.

📄 Rapport complet : [`rapport/rapport.docx`](rapport/rapport.docx) (source : [`rapport/rapport.md`](rapport/rapport.md))

---

## L'idée

Un détecteur d'objets peut être trompé par un objet peint d'un motif adverse. La défense habituelle, l'entraînement adverse, alterne attaque et défense, et chaque nouveau détecteur ne se protège que de la dernière attaque.

Nous posons le problème comme un **jeu à deux joueurs à somme nulle** :

| | Stratégie pure | Gain |
|---|---|---|
| **Camoufleur** | une texture 64 × 64 collée sur l'objet (position, échelle, rotation, éclairage et flou aléatoires, EOT) | taux de non-détection |
| **Détecteur** | les poids d'un réseau à carte de chaleur (ResNet-18) | − taux de non-détection |

Ce jeu est trop grand pour être écrit. Nous le résolvons par **PSRO / Double Oracle**. À chaque itération :

1. Chaque joueur ajoute une meilleure réponse (apprise par gradient) à sa population.
2. Le petit méta-jeu entre les stratégies découvertes est résolu par **notre Lemke-Howson** (projet 1), comparé à Hedge et au méta-solveur uniforme (fictitious play).
3. La convergence est mesurée par l'**exploitabilité**.

## Résultats principaux

Ces résultats portent sur 9 exécutions de PSRO (3 méta-solveurs × 3 graines) de 20 itérations, sur des images 256 × 256 avec des fonds DTD ; l'évaluation de robustesse et de transfert porte sur les populations à 12 itérations. L'évaluation utilise 1 000 scènes jamais vues. Les tests sont des Wilcoxon appariés avec correction de Holm.

| | |
|---|---|
| **Convergence** | l'exploitabilité passe de 0,94 à 0,12 (Lemke-Howson) et 0,08 (Hedge), contre 0,23 pour le méta-solveur uniforme, dans les 9 exécutions |
| **Robustesse (test « red team »)** | sous une attaque nouvelle, les détecteurs issus du jeu manquent **33 à 39 %** des objets, contre **77 %** pour un détecteur entraîné avec des camouflages aléatoires et **96 %** pour le détecteur initial |
| **Transfert** | les camouflages appris trompent un MobileNetV3 jamais vu dans environ 50 % des cas (0,4 % sans camouflage) |
| **Non établi** | PSRO n'est pas plus robuste que l'alternance naïve en robustesse finale ; Hedge et Lemke-Howson ne sont pas départagés ; aucune défense ne résiste sur des fonds d'un autre domaine (photos COCO) |
| **Leçon de théorie des jeux** | tout camouflage, même le mélange de Nash, est trouvé à plus de 99 % par un détecteur entraîné contre lui : le détecteur gagne dès qu'il peut s'adapter |

<p align="center">
  <img src="rapport/figures/exploitability.png" width="90%"><br>
  <em>Exploitabilité et valeur du méta-jeu au fil des itérations (moyenne ± écart-type sur 3 graines).</em>
</p>

<p align="center">
  <img src="rapport/figures/gallery.png" width="90%"><br>
  <em>Camouflages de l'équilibre de Nash (ligne 1), une scène (ligne 2) et la carte de chaleur du détecteur (ligne 3).</em>
</p>

<p align="center">
  <img src="rapport/figures/metagame.png" width="45%">
  <img src="rapport/figures/cycling.png" width="45%"><br>
  <em>Gauche : méta-jeu final et équilibre de Nash. Droite : l'alternance naïve oublie ses anciennes défenses.</em>
</p>

## Organisation du code

```
camogame/          bibliothèque
  scenes.py          silhouettes, placements aléatoires (EOT), composition différentiable, fonds DTD / COCO
  detector.py        détecteur à carte de chaleur (ResNet-18, MobileNetV3), entraînement, taux de non-détection
  attack.py          meilleure réponse du camoufleur (optimisation de la texture)
  lemke_howson.py    Lemke-Howson du projet 1 (copié sans modification)
  nash.py            méta-solveurs (Lemke-Howson, Hedge, uniforme) et exploitabilité
  psro.py            boucle PSRO, reprise après interruption
  patterns.py        camouflages dessinés (« woodland », « digital »)
  strategies.py      stratégies comparées et évaluation scène par scène
experiments/       run_psro, run_baselines, evaluate, transfer, analyze
notebooks/         colab_run.ipynb : toute la chaîne sur Google Colab
app.py             démo interactive (Gradio)
demo.command       lance la démo d'un double-clic (macOS)
tests/             19 tests (pytest, sur CPU)
rapport/           rapport (Markdown et Word), figures, script de conversion
```

## Installation

```bash
pip install -r requirements.txt
python -m pytest tests -q        # 19 tests
```

Les fonds DTD (~600 Mo) se téléchargent automatiquement dans `data/` au premier lancement.

## Reproduire les résultats

Le plus simple : ouvrir [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) sur Google Colab avec un GPU T4, et lancer les cellules dans l'ordre. Chaque étape enregistre ses résultats dans `results/main/` et reprend là où elle s'était arrêtée après une déconnexion.

En ligne de commande :

```bash
for s in lh hedge uniform; do for k in 0 1 2; do
  python experiments/run_psro.py --solver $s --seed $k --out results/main      # ~25 min chacune sur T4
done; done
for k in 0 1 2; do
  python experiments/run_baselines.py --seed $k --out results/main            # alternance naïve, détecteur augmenté
  python experiments/evaluate.py --seed $k --out results/main                 # évaluation croisée, « red team »
  python experiments/transfer.py --seed $k --out results/main                 # transfert vers MobileNetV3
done
python experiments/evaluate.py --seed 0 --backgrounds <dossier COCO val2017> --out results/main
python experiments/analyze.py --out results/main                              # figures, tableaux, Wilcoxon
```

Toutes les graines sont fixées.

## La démo

```bash
python app.py --ckpt results/main/psro_lh_s0_256.pt --baselines results/main/baselines_s0_256.pt --figures results/main/figures
```

Sur macOS, un double-clic sur `demo.command` fait la même chose et ouvre le navigateur. La démo tourne sur le processeur, sans Internet une fois les fonds téléchargés.

- **Trouvez l'objet !** Un objet porte un camouflage tiré selon l'équilibre de Nash. Vous cliquez où vous pensez le voir, puis l'application révèle où ont cherché le détecteur simple et un détecteur tiré selon le mélange de Nash. Un tableau des scores compare humains et IA.
- **Cacher l'objet.** Sur votre photo ou une image de la webcam, un clic place l'objet camouflé, et la carte de chaleur de chaque détecteur montre où il cherche.
- **Comment le jeu a été résolu.** Les camouflages de l'équilibre et leurs poids, l'exploitabilité au fil de PSRO, et les figures.

Les fichiers de résultats (`results/`) ne sont pas dans le dépôt, car ils sont trop volumineux. On les obtient avec les étapes ci-dessus.
