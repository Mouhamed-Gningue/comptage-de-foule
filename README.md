# Comptage de foule : comparaison HOG+SVR, CNN et VGG16 (ShanghaiTech Part B)

Projet de synthèse en vision par ordinateur. Il compare une méthode classique et deux approches d'apprentissage profond pour estimer le nombre de personnes dans une image de foule.

## Objectif

Comparer trois méthodes de comptage de foule sur le même jeu de données et mesurer ce que l'apprentissage profond apporte par rapport à une méthode classique :

* une méthode classique : extraction de caractéristiques HOG et régression SVR
* un CNN simple entraîné depuis zéro, qui prédit une carte de densité
* un modèle avec encodeur VGG16 pré-entraîné sur ImageNet (apprentissage par transfert)

## Données

ShanghaiTech Part B : 716 images de foule annotées point par point (une coordonnée par tête). Le jeu fournit 400 images d'entraînement et 316 images de test. Les 400 images d'entraînement sont divisées en 320 pour l'entraînement et 80 pour la validation. Le jeu de test sert seulement à l'évaluation finale.

Le jeu de données n'est pas inclus dans ce dépôt. Il est téléchargeable sur Kaggle : https://www.kaggle.com/datasets/tthien/shanghaitech

## Méthode

* Génération de cartes de densité : chaque tête annotée devient un point, étalé par un filtre gaussien. La somme de la carte correspond au nombre de personnes.
* HOG + SVR : caractéristiques HOG sur des images de 128 x 128 pixels, normalisées, puis régression par SVR.
* CNN simple : architecture encodeur et décodeur (378 641 paramètres) qui prédit la carte de densité. Le comptage est la somme des pixels de la carte.
* VGG16 : encodeur VGG16 pré-entraîné sur ImageNet (10 premières couches gelées), décodeur entraîné sur ce projet.
* Test de trois taux d'apprentissage (1e-3, 1e-4, 1e-5). Seul 1e-4 permet au CNN simple d'apprendre correctement.
* Évaluation avec le MAE, le RMSE, l'erreur relative et le temps de prédiction par image.

## Résultats sur le jeu de test (316 images)

| Méthode | MAE | RMSE | Erreur relative | Temps par image |
|---|---|---|---|---|
| HOG + SVR | 66,43 | 97,08 | 73,6 % | 3,7 ms |
| CNN simple | 44,40 | 67,56 | 33,2 % | 84,6 ms |
| VGG16 | 19,40 | 26,41 | 22,8 % | 33,5 ms |

* VGG16 réduit l'erreur (MAE) de 70,8 % par rapport à la méthode classique et de 56,3 % par rapport au CNN simple.
* Le SVR prédit presque toujours une valeur proche de la moyenne du jeu de données (entre 90 et 105 personnes), quelle que soit l'image. Il ne distingue pas une foule dense d'une foule peu dense.
* Les foules denses (plus de 93 personnes, la médiane du jeu) restent les plus difficiles : MAE de 22,33 pour VGG16 contre 95,01 pour HOG + SVR.

## Limites

* Les modèles sont entraînés sur seulement 320 images.
* Le MAE de VGG16 reste supérieur à celui des méthodes publiées plus récentes (par exemple CSRNet, 10,6 selon Li et al., 2018). La comparaison avec la littérature est donnée à titre indicatif.
* Les foules très denses sont encore sous-estimées.

## Outils

Python, PyTorch, scikit-learn, scikit-image, NumPy, Matplotlib, Google Colab (GPU Tesla T4).

## Auteur

Mouhamed Gningue
LinkedIn : https://linkedin.com/in/mouhamed-gningue1
