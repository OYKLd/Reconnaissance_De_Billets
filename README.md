# Reconnaissance de billets FCFA sur une photo

Test pratique — stage en intelligence artificielle (QuanTech AI).

À partir d'une photo, le programme reconnaît la valeur d'un billet BCEAO : **500, 1 000, 2 000, 5 000 ou 10 000 F CFA**, recto ou verso. S'il n'est pas assez sûr de lui, il répond **« Reprends la photo »**.

- Modèle : **MobileNetV2** pré-entraîné sur ImageNet (apprentissage par transfert), les 3 derniers blocs réentraînés.
- Données : 164 photos personnelles prises à l'iPhone. Le test est séparé physiquement de l'entraînement.
- Résultat sur le test (50 photos jamais vues) : **48 % pour la v1**, mesuré à l'aveugle ; **54 % pour la v2**, un chiffre optimiste (voir [Résultats](#résultats)).
- Aucune API payante ni aucun LLM : tout tourne en local sur le CPU, avec PyTorch.

---

## Sommaire
1. [Installation](#installation)
2. [Utilisation](#utilisation)
3. [Organisation du dépôt](#organisation-du-dépôt)
4. [Données](#données)
5. [Méthode et choix techniques](#méthode-et-choix-techniques)
6. [Résultats](#résultats)
7. [Trois erreurs expliquées](#trois-erreurs-expliquées)
8. [Limites](#limites)
9. [Pistes d'amélioration](#pistes-damélioration)

---

## Installation

Testé sous Windows 11 avec Python 3.13, sur CPU uniquement (pas de GPU nécessaire).

```powershell
git clone https://github.com/OYKLd/Reconnaissance_De_Billets.git
cd Reconnaissance_De_Billets
python -m venv .venv
.venv\Scripts\Activate.ps1          # si PowerShell refuse : Set-ExecutionPolicy -Scope Process RemoteSigned
pip install -r requirements.txt
```

`requirements.txt` installe les versions CPU de PyTorch : torch 2.15.0, torchvision 0.29.2, scikit-learn 1.10.0, matplotlib 3.11.2 et streamlit 1.68.0. Le modèle entraîné (`models/modele_billets.pth`, 9 Mo) est inclus dans le dépôt : rien n'est à réentraîner pour l'utiliser.

## Utilisation

### Prédire un billet (script demandé)

```powershell
python predire.py photo.jpg
```

Exemples de sortie :

```
Billet de 2 000 FCFA (confiance : 97%)
Reprends la photo (confiance trop faible : 61%)
```

Options :
- `--details` affiche le score de chaque billet et le seuil utilisé ;
- `--seuil 0.9` remplace le seuil enregistré dans le modèle ;
- `--modele chemin.pth` utilise un autre modèle.

Formats acceptés : JPG et PNG. Si le fichier est absent ou illisible, le script affiche un message clair au lieu de planter.

### Page web (bonus)

```powershell
python -m streamlit run app.py
```

La page s'ouvre sur `http://localhost:8501`. On peut y envoyer une photo ou prendre une photo avec la webcam. Elle affiche le résultat et, en option, le score de chaque billet. La page ne contient aucune logique propre : elle importe les fonctions de `predire.py`, donc elle applique le même prétraitement, le même modèle et le même seuil que le script.

### Refaire l'entraînement et l'évaluation

```powershell
python entrainer.py --degeler 3 --epochs 30   # environ 3 min sur CPU -> models/modele_billets.pth
python choisir_seuil.py                       # choisit le seuil sur la validation et l'enregistre dans le modèle
python evaluer.py                             # mesure le modèle sur data/test -> results/
```

Les photos préparées (`data/train_val`, `data/test`) sont dans le dépôt. Ces trois commandes peuvent donc être relancées telles quelles. En revanche, les photos originales (`data/brut/`) ne sont pas publiées : `trier_photos.py` et `preparer_donnees.py` documentent comment le jeu de données a été construit, mais ils ne peuvent pas être relancés depuis un clone.

## Organisation du dépôt

| Fichier | Rôle |
|---|---|
| `commun.py` | Partagé par tous les scripts : liste des classes, prétraitement, chargement des images, création du modèle |
| `trier_photos.py` | Range les photos de l'iPhone (`data/brut/import`) dans train_val / test / réserve démo, selon une répartition écrite dans le code |
| `preparer_donnees.py` | Vérifie les comptes, cherche les doublons, copie les photos réduites et sans GPS, écrit `data/provenance.csv` |
| `entrainer.py` | Entraînement avec un découpage entraînement/validation, garde le meilleur modèle |
| `choisir_seuil.py` | Choisit le seuil de confiance sur la validation |
| `evaluer.py` | Accuracy, rapport par classe, matrice de confusion, image des erreurs |
| `predire.py` | `python predire.py photo.jpg` |
| `app.py` | Page Streamlit (bonus) |
| `data/train_val/`, `data/test/` | Photos préparées (1024 px max, JPEG qualité 90) |
| `data/provenance.csv` | Pour chaque photo : ensemble, classe, face, fichier iPhone d'origine, taille d'origine, source |
| `models/modele_billets.pth` | Modèle final (v2) avec ses classes, son seuil et ses réglages |
| `results/` | Rapport de test, prédictions, matrice de confusion, erreurs, courbes, choix du seuil |

## Données

### Collecte

Toutes les photos sont personnelles : un seul exemplaire physique par valeur, photographié à l'iPhone sous des lumières variées (intérieur, fenêtre, plein soleil, ombre) et sur des fonds variés.

| | 500 | 1 000 | 2 000 | 5 000 | 10 000 | Total |
|---|---|---|---|---|---|---|
| train_val (entraînement + validation) | 28 | 20 | 26 | 20 | 20 | **114** |
| test | 10 | 10 | 10 | 10 | 10 | **50** |

Chaque classe a autant de photos de recto que de verso, dans chaque ensemble. Convention : recto = masque + numéro de série ; verso = animal + « B C E A O ».

### Protocole de séparation : des fonds réservés au test

Le danger principal avec un petit jeu de données est que le modèle reconnaisse **le fond de la photo** plutôt que le billet. Pour que le test mesure vraiment la capacité à généraliser :

- **Les fonds du test ne sont jamais utilisés à l'entraînement.** Fonds du test : pagne, rebord en granit, escalier/terrasse avec le billet en main, carrelage gris imitation bois de la terrasse, table en plastique gris foncé, terrasse avec des cordes à linge. Fonds de l'entraînement : table en bois, carrelage blanc, livre, tissus, drap blanc, sac tissé, rebord de fenêtre en ciment, cadre de lit, etc.
- Les photos de test sont dans un dossier à part (`data/test`). Elles ne servent **jamais** à l'entraînement, ni au choix de l'epoch, ni au choix du seuil.
- La répartition est écrite numéro par numéro dans `trier_photos.py`. Elle est donc traçable et vérifiable.
- Les variantes augmentées sont créées à la volée, pendant l'entraînement, à partir des seules photos d'entraînement. Ce ne sont **pas** de nouvelles photos indépendantes et elles ne sont jamais enregistrées.

### Contrôle des doublons et des fuites

`preparer_donnees.py` compare toutes les photos deux à deux, avec une empreinte MD5 (copies exactes) et une empreinte perceptuelle 8×8 (quasi-copies, au plus 5 bits de différence). Si une quasi-copie apparaît entre train_val et test, le script affiche « FUITE POSSIBLE ».

- **Une fuite a été détectée et corrigée.** La photo IMG_0339 (5 000, test) avait été prise sur la même surface ensoleillée, avec la même pose, qu'une photo d'entraînement du 1 000. Elle a été remplacée dans le test par IMG_0326, prise sur le vrai fond « carrelage de la terrasse », et IMG_0339 est passée dans la réserve démo.
- Les 9 alertes restantes sont des **fausses alertes**, vérifiées à l'œil. L'empreinte 8×8 ne voit que la mise en page générale (même fond, billet au même endroit) : elle signale donc deux billets différents photographiés au même endroit. Aucune de ces alertes ne relie train_val et test.
- Les 4 photos IMG_0442 à 0445, prises sur la table en plastique gris, avaient été prévues pour l'entraînement. Elles ont été écartées et placées dans la réserve démo, car cette table est un fond réservé au test.

### Taille et confidentialité

Les photos sont réduites à 1024 px maximum (JPEG qualité 90), et leurs métadonnées EXIF, dont la position GPS, sont supprimées. Au total, cela représente 26 Mo de photos et un modèle de 9 Mo. Les originaux en pleine résolution (4032×3024) et les vidéos restent en local, exclus par le `.gitignore`. La réserve démo (photos en plus, utilisées seulement pour répéter la démonstration) n'est pas publiée non plus.

## Méthode et choix techniques

### Pourquoi MobileNetV2 avec apprentissage par transfert
- Avec 114 photos, entraîner un réseau de zéro est impossible. Un réseau pré-entraîné sur ImageNet sait déjà reconnaître des formes, des textures et des couleurs : il suffit de lui apprendre à distinguer 5 billets.
- MobileNetV2 est léger (3,5 millions de paramètres, 9 Mo) : il s'entraîne en environ 3 minutes sur un CPU et prédit sans GPU. C'est adapté à une démonstration en direct sur un ordinateur portable.
- Alternatives écartées : ResNet50 est plus lourd et plus lent sur CPU pour un gain incertain avec si peu de données ; un classifieur classique sur des descripteurs faits à la main (couleur, SIFT) est moins robuste aux changements de lumière.

### Le modèle
- La dernière couche est remplacée par `Linear(1280 → 5)`.
- Fine-tuning partiel : les **3 derniers blocs** de `features` sont réentraînés, le reste est gelé. Cela fait 1 212 485 paramètres entraînés.
- Deux taux d'apprentissage : 1e-3 pour la nouvelle couche, 1e-4 pour les blocs dégelés, afin de ne pas détruire ce qu'ils savent déjà.
- Les statistiques de BatchNorm restent figées (`model.features.eval()`), car des lots de 16 images sont trop petits pour les réestimer correctement.
- Perte CrossEntropy, optimiseur Adam, lots de 16 images, 30 epochs. On garde le modèle de **l'epoch qui a la plus faible perte de validation**.
- Comparaison faite sur la validation (toujours les mêmes 20 photos dans la v1) : tout geler pendant 15 epochs donnait 60 % ; tout geler pendant 40 epochs, 75 % (meilleure perte 0,650) ; dégeler 3 blocs, 75 % (meilleure perte **0,516**). Le fine-tuning partiel a été retenu.

### Prétraitement : identique à l'entraînement et à la prédiction
Rotation selon l'EXIF, conversion en RGB, redimensionnement en 224×224, normalisation ImageNet. Ce code est écrit **une seule fois** dans `commun.py` et réutilisé par `entrainer.py`, `evaluer.py`, `predire.py` et `app.py`. L'ordre des classes est fixe et il est enregistré dans le modèle, avec une vérification au chargement.

### Augmentation de données (entraînement uniquement)
- Rotation de 180° (probabilité 0,3) : un billet peut être photographié à l'envers.
- Rotation de ±15° et perspective (0,2) : la photo n'est jamais prise parfaitement de face.
- Variations de luminosité (0,6), de contraste (0,5), de saturation (0,3) et de teinte (0,02) : imitent le soleil et l'ombre.
- **Pas de symétrie miroir**, car un billet retourné en miroir n'existe pas dans la réalité.

### Validation
20 % de train_val, tirés de façon stratifiée (proportions des classes respectées) avec la graine 42 : 91 photos d'entraînement et 23 de validation dans la v2. La validation sert à choisir l'epoch et le seuil, jamais le test.

### Seuil de confiance : « Reprends la photo »
Le modèle donne une probabilité (Softmax) pour chaque billet. Si la plus haute est inférieure au seuil, le programme ne donne pas de valeur. `choisir_seuil.py` essaie les seuils de 0,30 à 0,95 sur la validation et retient **le plus bas qui ne donne aucune réponse fausse**, sans descendre sous 0,60. Le seuil est enregistré dans le modèle : il vaut **85 % pour la v2** (90 % pour la v1).

Pourquoi ce choix : afficher une mauvaise valeur, par exemple un 5 000 annoncé comme un 10 000, est plus grave que demander une nouvelle photo. Le seuil échange donc des réponses contre de la sécurité.

## Résultats

### Deux versions, présentées honnêtement

| | **v1** : mesure à l'aveugle | **v2** : décidée après avoir vu le test de la v1 |
|---|---|---|
| Changement | — | + 14 photos du 500 et du 2 000, dont 4 en plein soleil, et des variations de luminosité plus fortes |
| Validation | 75 % (20 photos) | 83 % (23 photos) |
| **Accuracy sur le test (50 photos)** | **48 % (24/50)** | **54 % (27/50)** |
| Seuil | 90 % | 85 % |
| Valeur affichée et juste | 14 | **18** |
| Valeur affichée mais **fausse** | 5 | **3** |
| « Reprends la photo » | 31 | 29 |
| Commit | `0403f96` | `1dd4e75` (modèle actuel) |

**Le score à retenir est 48 %** : c'est le seul obtenu sans que le test ait influencé aucune décision. La v2 a été conçue *après* avoir analysé les erreurs du test de la v1, donc ses 54 % sont **optimistes**. Avec 50 photos, une réponse correcte de plus ou de moins fait varier le score de 2 points : la différence entre les deux versions est faible. Le modèle livré est la v2, parce qu'elle affiche moins de valeurs fausses.

### Détail de la v2 (`results/rapport_test.txt`)

| Billet | Précision | Rappel |
|---|---|---|
| 500 | 0,78 | 0,70 |
| 1 000 | 0,57 | 0,80 |
| 2 000 | 0,33 | 0,60 |
| 5 000 | 1,00 | 0,40 |
| 10 000 | 0,40 | 0,20 |

Matrice de confusion (lignes = vraie classe, colonnes = classe prédite ; `results/matrice_confusion.png`) :

| vrai \ prédit | 500 | 1 000 | 2 000 | 5 000 | 10 000 |
|---|---|---|---|---|---|
| **500** | 7 | 2 | 1 | 0 | 0 |
| **1 000** | 0 | 8 | 2 | 0 | 0 |
| **2 000** | 0 | 1 | 6 | 0 | 3 |
| **5 000** | 2 | 0 | 4 | 4 | 0 |
| **10 000** | 0 | 3 | 5 | 0 | 2 |

Autres fichiers : `results/erreurs.png` (les photos mal classées), `results/predictions_test.csv` (une ligne par photo), `results/courbes_apprentissage.png` et `results/choix_seuil.png`.

### Diagnostic : le modèle apprend des indices de contexte

Pour la **v1**, en comptant les bonnes réponses par fond de test : surface gris foncé 7/9, terrasse en main 5/6, pagne 4/10, carrelage de la terrasse 3/6, escalier en main 2/6, rebord en granit 3/13. Surtout, **19 des 26 erreurs étaient prédites « 1 000 »**. Le 1 000 était le seul billet dont l'entraînement contenait des photos en plein soleil : le modèle avait appris « lumière forte → 1 000 », un raccourci lié au contexte et non au billet.

La v2 ajoute des photos au soleil du 500 et du 2 000, les seuls autres billets encore disponibles. Les fausses prédictions « 1 000 » passent de 18 à 6, ce qui montre que le diagnostic était juste. Mais l'erreur **se déplace vers le 2 000** (12 fausses prédictions « 2 000 »). Le 5 000 et le 10 000, qui n'ont toujours aucune photo d'entraînement au soleil, restent les plus faibles (rappel de 40 % et 20 %).

**Conclusion :** avec un seul exemplaire par billet et 20 à 28 photos par classe, le modèle ne voit pas assez de situations différentes pour séparer le billet de son contexte. Plus de données variées compterait davantage qu'un changement d'architecture.

## Trois erreurs expliquées

Ces trois erreurs sont celles du modèle livré (v2) qui **passent le seuil**, c'est-à-dire que l'application afficherait une mauvaise valeur. Ce sont les plus graves.

**1. IMG_0294 — vrai 10 000 (recto), prédit 1 000 avec 96,9 % de confiance.** Fond de test : table en plastique gris foncé, en plein soleil, avec des ombres marquées. La v1 faisait déjà cette erreur (99,1 %). Explication : le seul billet vu en plein soleil à l'entraînement était le 1 000, et aucune photo du 10 000 au soleil n'existe dans l'entraînement. Le modèle associe la lumière dure au 1 000. Cette erreur montre aussi la limite du seuil : Softmax peut être **très confiant sur une image différente de tout ce qu'il a vu**, et le seuil ne protège pas dans ce cas.

**2. IMG_0372 — vrai 2 000 (recto), prédit 10 000 avec 87,9 %.** Fond de test : rebord en granit rougeâtre, jamais vu à l'entraînement, et c'est le fond le plus difficile (3/13 en v1). Le 2 000 photographié est usé et décoloré. Hypothèse : sous cette lumière, sa couleur dominante bleu pâle ressemble aux tons bleu-violet du 10 000, et le fond granuleux brouille les motifs fins qui distinguent les deux billets. Trois autres photos du 2 000 ont été confondues avec le 10 000, mais sous le seuil.

**3. IMG_0375 — vrai 500 (recto), prédit 1 000 avec 85,6 %.** Même rebord en granit, avec une moitié du billet au soleil et l'autre à l'ombre. Les deux billets sont dans les tons beige et orangé, et le raccourci « soleil → 1 000 » n'a pas complètement disparu. La confiance est juste au-dessus du seuil de 85 % : un seuil un peu plus haut aurait transformé cette erreur en « Reprends la photo », au prix de plus de refus.

## Limites

- **Un seul billet physique par valeur.** Le modèle apprend *ce* billet-là, avec son usure et ses plis. Le 500 et le 2 000 utilisés sont très usés, les autres presque neufs : l'état d'usure peut servir d'indice à tort.
- **Petit jeu de données** : 20 à 28 photos par classe en entraînement, 23 en validation, 50 en test. Les pourcentages varient beaucoup avec une ou deux photos.
- **Le seuil est réglé sur la même validation** qui sert à choisir l'epoch. Il est donc un peu optimiste.
- **Softmax n'est pas fait pour dire « je ne sais pas »** : sur une image qui n'est pas un billet, ou sur un fond très différent, il peut donner une confiance élevée à tort. Le seuil réduit les erreurs, il ne les supprime pas.
- **Déséquilibres de couverture** : aucune photo du 5 000 ni du 10 000 au soleil à l'entraînement (ces billets n'étaient plus disponibles pour la v2) ; 28 et 26 photos pour le 500 et le 2 000 contre 20 pour les autres. Dans le test, le 2 000 n'a pas de photo sur le carrelage de la terrasse et le verso du 500 n'en a pas sur la surface gris foncé. La jupe à fleurs, un fond d'entraînement, apparaît au bord de quelques photos de test.
- **Le score de la v2 est optimiste**, car elle a été décidée après avoir vu le test de la v1.

## Pistes d'amélioration

1. **Plus de données variées** : plusieurs exemplaires de chaque billet (neufs et usés), des photos au soleil pour toutes les valeurs, plus de fonds et plus de personnes qui photographient.
2. **Une 6ᵉ classe « autre »** (photos sans billet, autres billets, pièces), pour que le modèle puisse refuser une image hors sujet plutôt que forcer l'une des 5 classes.
3. **Détecter les images inhabituelles** autrement qu'avec Softmax, par exemple par la distance de l'image aux exemples d'entraînement dans l'espace des caractéristiques du réseau.
4. **Recadrer le billet** avant de le classer, avec un détecteur ou un détourage, pour retirer le fond de l'image et supprimer les raccourcis de contexte.
5. **Validation croisée** (k-fold) au lieu d'un seul découpage, pour des mesures plus stables avec si peu de photos.
