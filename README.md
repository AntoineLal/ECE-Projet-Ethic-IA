# ECE-Projet-Ethic-IA — PetFinder : prédiction équitable de la vitesse d'adoption par LLM

Projet du cours **Éthique de l'IA** (ECE Paris, ING5 Data & IA).
Objectif : rendre **éthique by design** un workflow d'IA classique, de la donnée à l'explication des décisions.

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

*Section complétée après l'exécution complète du notebook (voir `results/` et `figures/`).*

## Lancer le projet

1. Accepter les règles de la compétition : <https://www.kaggle.com/competitions/petfinder-adoption-prediction/rules>
2. Configurer un token Kaggle (`~/.kaggle/kaggle.json` ou `~/.kaggle/access_token`).
3. Installer les dépendances et exécuter le notebook :

```bash
pip install -r requirements.txt
jupyter notebook PetFinder_LLM_Ethique.ipynb
```

Les données sont téléchargées avec `kagglehub.competition_download("petfinder-adoption-prediction")`.
Sur **GPU (Google Colab)**, le notebook utilise toutes les données ; sur **CPU**, il bascule automatiquement sur un sous-échantillon (4 000 animaux en entraînement, 1 500 en test, 2 époques).

## Structure

```
PetFinder_LLM_Ethique.ipynb   notebook principal
figures/                      graphiques générés par le notebook
results/                      tableaux de résultats (CSV)
requirements.txt
```

Les données Kaggle ne sont pas redistribuées dans ce dépôt (règles de la compétition).
