# ECE-Projet-Ethic-IA — PetFinder : prédiction équitable de la vitesse d'adoption par LLM

Projet du cours **Éthique de l'IA** (ECE Paris, ING5 Data & IA).
Objectif : rendre **éthique by design** un workflow d'IA classique, de la donnée à l'explication des décisions.

📊 **Slides de la présentation :** [presentation/Presentation_PetFinder.pdf](presentation/Presentation_PetFinder.pdf)

## Sujet

**Dataset :** [PetFinder.my Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction) (compétition Kaggle) : 14 993 annonces d'animaux à adopter en Malaisie (espèce, âge, race, couleur, tarif, état de santé, nombre de photos…) et leur vitesse d'adoption.

**Cas d'usage :** un refuge dispose d'un nombre limité d'emplacements « mis en avant ». Un LLM spécialisé lit la fiche d'un animal et prédit s'il sera adopté **en moins d'un mois** ; le refuge s'en sert pour décider qui mettre en avant.

**Problème éthique :** les adoptants préfèrent historiquement les **races pures** et évitent les **pelages noirs** (*black dog syndrome*). Un modèle entraîné tel quel reproduit ces préférences et prive de visibilité les animaux croisés et noirs, qui restent alors encore plus longtemps en refuge : une boucle de rétroaction discriminante. On choisit donc une **prédiction non biaisée** : la décision ne doit pas dépendre de la race ni de la couleur.

## Démarche

| Étape | Contenu |
|---|---|
| 1. Biais des données | taux d'adoption rapide par race (pure / croisé), couleur, âge, tarif ; biais de représentation |
| 2. Sérialisation | chaque fiche est convertie en une phrase lue par le LLM |
| 3. Adaptation du LLM | `distilgpt2` adapté par **fine-tuning complet**, **LoRA (PEFT)** et **distillation** (vs. baseline non entraînée et Random Forest de référence) |
| 4. Benchmark | accuracy, F1 macro, ROC AUC, paramètres entraînés, temps → choix de la méthode la plus appropriée |
| 5. Audit d'équité | parité démographique, égalité des chances (TPR), **test contrefactuel** (même animal, seule la race ou la couleur change) |
| 6. Réduction des biais | **augmentation contrefactuelle** des données d'entraînement : race et couleur rendues indépendantes de la cible |
| 7. XAI | **LIME** et **SHAP** sur le pipeline fiche → texte → LLM, avant / après débiaisage |
| 8. Démo | *Shadow* (chiot croisé noir) vs *Goldie* (Golden Retriever doré), identiques par ailleurs |
| 9. Ethics by design | parties prenantes, 7 principes, red teaming, limites |

## Résultats

Exécution complète sur Google Colab (GPU T4), ~12 000 animaux en entraînement, ~3 000 en test. Tableaux dans [`results/`](results), figures dans [`figures/`](figures).

### 1. Biais du dataset

![Biais du dataset](figures/01_biais_dataset.png)

| Groupe | Adoption en moins d'un mois |
|---|---|
| Race pure / croisé | **59 %** / 49 % |
| Pelage noir uni / autre | 46 % / **51 %** |

Biais de représentation : 14 % de races pures, 7 % de pelages noirs unis, 84 % d'annonces gratuites.

### 2. Benchmark des trois méthodes d'adaptation

| Modèle | Accuracy | F1 macro | ROC AUC | Params entraînés | Entraînement |
|---|---|---|---|---|---|
| Baseline (tête non entraînée) | 0,497 | 0,332 | 0,523 | 81,9 M | — |
| Fine-tuning complet | **0,642** | **0,639** | **0,696** | 81,9 M | 94 s |
| **LoRA (retenu)** | 0,641 | 0,636 | 0,692 | **0,15 M** | 81 s |
| Distillation (student 2 couches) | 0,627 | 0,624 | 0,678 | 14,7 M | 42 s |
| *Réf. Random Forest (hors LLM)* | *0,645* | *0,645* | *0,709* | — | 3 s |

**LoRA est retenu** : à 0,003 point de F1 du fine-tuning complet, avec ~550 fois moins de paramètres entraînés (principe *positive-sum* : performance **et** sobriété).

![Benchmark](figures/03_benchmark.png)

### 3. Équité avant / après débiaisage

| Mesure | LoRA (données brutes) | LoRA (débiaisé) |
|---|---|---|
| Race pure → croisé : effet contrefactuel moyen sur la proba | **−0,226** | −0,012 |
| Race pure → croisé : décisions changées | **51 %** | 5 % |
| Autre couleur → noir uni : effet contrefactuel | −0,007 | +0,002 |
| Écart de parité (race pure − croisé) | +0,17 | −0,26 |
| Part de race + couleur dans l'importance SHAP | 31 % | 9 % |
| F1 macro / ROC AUC | 0,636 / 0,692 | 0,620 / 0,664 |

![Équité avant / après](figures/05_equite_avant_apres.png)

**Lecture :**
- Le modèle entraîné sur les données brutes **reproduit le biais de race** : transformer un animal de race pure en croisé, sans rien changer d'autre, fait basculer la décision une fois sur deux. Le biais de couleur, faible dans les données, l'est aussi dans le modèle.
- L'**augmentation contrefactuelle** supprime presque totalement cet effet (−0,226 → −0,012), pour un coût de 1,6 point de F1.
- **Effet inattendu** : l'écart de parité entre groupes s'**inverse** (+17 → −26 points). Le modèle ne regarde plus la race, mais les animaux de race pure du dataset sont en moyenne beaucoup plus âgés (26 mois contre 8) et plus souvent payants (26 % contre 14 %). Or l'âge est le premier facteur de décision. L'**équité contrefactuelle** (à profil égal, même décision) est atteinte, pas la **parité démographique** : ces deux critères sont ici incompatibles, et choisir entre eux relève d'une décision éthique, pas technique.

### 4. Explicabilité (LIME et SHAP)

![LIME](figures/06_lime_demo.png)

![SHAP global](figures/08_shap_global.png)

- Avant débiaisage, `Breed1` est le **2ᵉ facteur** du modèle après l'âge (SHAP), et le 1ᵉʳ facteur négatif pour Shadow selon LIME (« Mixed Breed », −0,20).
- Après débiaisage, son importance SHAP est divisée par 7 ; LIME et SHAP s'accordent sur les facteurs dominants restants : âge, stérilisation, espèce, région.

### 5. Démo finale : Shadow vs Goldie

Deux chiots de 4 mois identiques, sauf la race et la couleur : *Shadow* (croisé, noir uni) et *Goldie* (Golden Retriever, doré).

| | P(adoption rapide) — données brutes | P — débiaisé |
|---|---|---|
| Shadow | 0,36 (non mis en avant) | 0,45 |
| Goldie | **0,72 (mise en avant)** | 0,48 |

Avant débiaisage, seule Goldie est mise en avant, et LIME/SHAP montrent que la race en est la cause. Après, les deux chiots sont traités de façon quasi identique (écart 0,36 → 0,03). Ni l'un ni l'autre ne dépasse 0,5 : l'écart a été comblé en baissant Goldie plutôt qu'en remontant Shadow.

### 6. Ethics by design

- **Parties prenantes** : animaux (croisés, noirs, âgés), refuges, adoptants, annonceurs, société / environnement.
- **7 principes** : biais mesurés avant l'entraînement (proactif), modèle débiaisé livré par défaut, débiaisage intégré au pipeline, méthode la plus sobre retenue (positive-sum), audit de bout en bout, explication de chaque décision (transparence), décision finale laissée au refuge (centré utilisateur).
- **Red teaming** : sensibilité au nombre de photos (facilement manipulable par l'annonceur) et aux valeurs absurdes → validation des entrées et monitoring de l'équité recommandés.

### Limites

- Une explication n'est pas une justification : LIME et SHAP montrent ce que le modèle utilise, pas si c'est légitime.
- L'âge, devenu le premier facteur, est lui-même un biais (animaux âgés défavorisés) que ce projet ne corrige pas.
- Seuls deux attributs sensibles sont audités ; la description libre et les photos ne sont pas utilisées.
- Les valeurs SHAP reposent sur un petit fond de référence (approximation).

## Lancer le projet

### Google Colab (recommandé, GPU T4 : ~15-25 min)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AntoineLal/ECE-Projet-Ethic-IA/blob/main/PetFinder_LLM_Ethique.ipynb)

1. Accepter les règles de la compétition : <https://www.kaggle.com/competitions/petfinder-adoption-prediction/rules>
2. Dans Colab : *Exécution > Modifier le type d'exécution > **T4 GPU***.
3. Ajouter un secret Colab (icône 🔑) nommé `KAGGLE_API_TOKEN` contenant le token Kaggle (`KGAT_...`), avec l'accès au notebook activé.
4. *Exécution > Tout exécuter*. À la fin, une archive `resultats_petfinder.zip` (figures + tableaux) est téléchargée.

Optimisations GPU : précision mixte fp16, batchs de 64 (entraînement) et 512 (inférence), padding dynamique, cache des prédictions pour LIME/SHAP, contrefactuels vectorisés.

### En local

```bash
pip install -r requirements.txt
jupyter notebook PetFinder_LLM_Ethique.ipynb
```

Le token Kaggle est lu depuis `~/.kaggle/access_token` ou `~/.kaggle/kaggle.json`. Sans GPU, le notebook bascule automatiquement sur un sous-échantillon (4 000 animaux en entraînement, 1 500 en test, 2 époques), nettement plus lent.

Les données sont téléchargées avec `kagglehub.competition_download("petfinder-adoption-prediction")`.

## Structure

```
PetFinder_LLM_Ethique.ipynb   notebook principal
presentation/                 slides de la soutenance (PDF)
figures/                      graphiques générés par le notebook
results/                      tableaux de résultats (CSV)
requirements.txt
```

Les données Kaggle ne sont pas redistribuées dans ce dépôt (règles de la compétition).
