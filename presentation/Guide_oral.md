# Guide d'oral — PetFinder : prédire l'adoption sans discriminer

Ranya Stitou · Antoine Lallement · Soutenance du 1er décembre 2026 · 10 minutes

Ce document sert à préparer l'oral : quoi dire à chaque slide, comment expliquer les chiffres, et comment répondre aux questions. Il ne se lit pas tel quel : retenez le **message clé** de chaque slide et les **chiffres à citer**, le reste est là pour comprendre et pouvoir improviser.

---

## Le fil rouge en une phrase

> Un modèle d'IA qui apprend sur des données humaines apprend aussi nos préjugés. On l'a montré sur un cas concret (l'adoption d'animaux), on l'a mesuré, corrigé et expliqué, et on a découvert que « corriger un biais » oblige à choisir **quelle** équité on veut.

Toute la présentation suit ce chemin : **un problème réel → un biais mesuré → une correction → une explication → une limite honnête.**

## Répartition proposée (à ajuster)

| Slides | Qui | Durée | Partie |
|---|---|---|---|
| 1 à 4 | Ranya | ~3 min 30 | Contexte : sujet, problématique, démarche |
| 5 à 8 | Antoine | ~5 min 30 | Résultats : benchmark, équité, effet inattendu, démo XAI |
| 9 | Ranya | ~1 min | Conclusion, puis questions |

Transition entre vous deux à la fin de la slide 4 : *« Antoine va vous présenter ce que ça a donné. »*

---

## Slide 1 — Couverture (≈ 20 s) · Ranya

**Message clé :** on a construit une IA qui aide un refuge, et on s'est demandé si elle était juste.

**À dire :**
- Se présenter tous les deux.
- « Notre projet : un LLM qui prédit si un animal sera adopté rapidement. La question centrale : est-ce qu'il traite tous les animaux de la même façon, quelle que soit leur race ou leur couleur ? »

---

## Slide 2 — Le sujet (≈ 50 s) · Ranya

**Message clé :** un vrai dataset, un vrai usage où la sortie du modèle a des conséquences.

**À dire :**
- Le dataset vient d'une compétition Kaggle, **PetFinder.my** : environ **15 000 annonces** d'animaux à adopter en Malaisie. Pour chaque animal : espèce, âge, race, couleur, tarif, santé, nombre de photos, et le temps qu'il a mis à être adopté.
- On a simplifié la cible en une question oui / non : **adopté en moins d'un mois ?** C'est à peu près moitié-moitié.
- Le cas d'usage : un refuge a peu de places « mises en avant » sur son site. Le modèle prédit qui sera adopté vite, et le refuge s'en sert pour décider qui mettre en avant.

**Pourquoi ce cas d'usage ?** Parce que la prédiction devient une **décision** : elle donne ou retire de la visibilité à un animal. Si le modèle est biaisé, il a un effet concret.

**Pourquoi binariser la cible ?** La vitesse d'adoption originale a 5 niveaux (de « le jour même » à « jamais adopté après 100 jours »). La version oui / non est équilibrée, plus simple à mesurer en équité et plus lisible pour LIME et SHAP.

---

## Slide 3 — La problématique (≈ 1 min) · Ranya

**Message clé :** les données contiennent les préférences des adoptants, et un modèle va les apprendre.

**Chiffres à citer :**
- Races pures : **59 %** adoptées en moins d'un mois, contre **49 %** pour les croisés.
- Pelage noir uni : **46 %**, contre **51 %** pour les autres couleurs (le « black dog syndrome », connu dans les refuges).

**À dire :**
- « Ces écarts ne viennent pas d'une erreur dans les données : ils reflètent les préférences réelles des gens. C'est un **biais historique / sociétal**. »
- « Si on entraîne un modèle là-dessus, il va apprendre que "race pure = adopté vite". Il mettra moins en avant les croisés et les noirs, qui resteront encore plus longtemps au refuge. C'est une **boucle de rétroaction** : le modèle aggrave le biais qu'il a appris. »
- Poser la question de la slide : **comment prédire sans que la race ni la couleur ne comptent ?**

**Le lien avec le cours :** le prof distingue deux types de projets, la *prédiction réaliste* (on garde le biais, on veut coller à la réalité) et la *prédiction non biaisée* (le modèle sert à décider, donc on corrige). Nous sommes dans le second cas, parce que le modèle décide de la visibilité.

**Si on vous demande :** il y a aussi un **biais de représentation** : seulement 14 % de races pures et 7 % de pelages noirs unis dans le dataset.

---

## Slide 4 — Ce qu'on a testé (≈ 1 min 20) · Ranya

**Message clé :** quatre étapes, qui suivent la consigne du projet.

**À dire, étape par étape :**
1. **Fiche → texte.** Un LLM ne lit que du texte. On transforme chaque ligne du tableau en une phrase en anglais, par exemple *« Dog, 4 months old, male. Breed: Mixed Breed. Color: Black… »*. L'anglais, parce que GPT-2 a été pré-entraîné en anglais.
2. **Trois façons d'adapter le LLM.** On part de **distilgpt2**, une version allégée de GPT-2 (82 millions de paramètres), et on l'adapte à notre tâche de trois façons vues en cours : fine-tuning complet, LoRA et distillation. Puis on les compare.
3. **Mesurer et réduire le biais.** On mesure le biais avec un **test contrefactuel**, puis on le réduit en réentraînant le modèle sur des données où la race et la couleur sont tirées au hasard.
4. **Expliquer.** On utilise **LIME** et **SHAP** pour comprendre sur quoi le modèle fonde ses décisions, avant et après la correction.

**Transition :** « Antoine va vous présenter les résultats. »

---

## Slide 5 — Résultat 1 : le benchmark (≈ 1 min 15) · Antoine

**Message clé :** LoRA fait aussi bien que le fine-tuning complet en entraînant 550 fois moins de paramètres.

**Chiffres à citer :** F1 de **0,639** (fine-tuning), **0,636** (LoRA), **0,624** (distillation). LoRA n'entraîne que **0,15 million** de paramètres, contre 82 millions.

**Expliquer les trois méthodes simplement :**
- **Fine-tuning complet** : on réentraîne tous les poids du modèle. Efficace mais coûteux.
- **LoRA** : on gèle le modèle et on ajoute de petites matrices dans les couches d'attention. Seules elles sont entraînées (0,18 % des paramètres).
- **Distillation** : un petit modèle « élève » (2 couches, 15 M de paramètres) apprend à imiter le modèle fine-tuné, le « professeur ». Plus rapide à l'usage, un peu moins précis.
- **Baseline** : le modèle sans entraînement sur notre tâche. Il répond au hasard (F1 0,33), c'est le plancher.

**Comment on a choisi :** la méthode au meilleur F1, et si deux méthodes sont à moins de 0,01 point d'écart, la plus sobre. C'est le principe **« positive-sum »** de l'Ethics by design : performance **et** frugalité.

**Comment lire les métriques :**
- **F1 macro** : équilibre entre précision et rappel, moyenné sur les deux classes. 0,5 ≈ hasard, 1 = parfait.
- **ROC AUC** : capacité à classer un animal adopté vite au-dessus d'un animal adopté lentement. 0,5 = hasard.

**Pourquoi seulement 0,64 ?** Prédire l'adoption est difficile : on n'utilise ni les photos ni la description libre, qui sont très informatives. Le Random Forest de référence (0,645) montre que c'est à peu près le maximum avec ces seules colonnes : nos LLM sont au niveau.

---

## Slide 6 — Résultat 2 : biais reproduit puis supprimé (≈ 1 min 30) · Antoine

**Message clé :** c'est le résultat central. Le modèle a appris le biais de race, et notre correction le supprime.

**Expliquer le test contrefactuel (le plus important) :**
- « On prend chaque animal de race pure du jeu de test, on change **uniquement** sa race pour qu'il devienne croisé, sans rien toucher d'autre, et on regarde si la prédiction change. »
- « Si le modèle était juste, la race seule ne devrait rien changer. »

**Chiffres à citer :**
- Modèle sur données brutes : la probabilité baisse de **0,23** en moyenne, et la décision change pour **51 %** des animaux. Changer seulement la race fait basculer la décision **une fois sur deux**.
- Modèle débiaisé : **−0,01** et **5 %**. L'effet a quasiment disparu.
- Coût : F1 de 0,636 à **0,620**, soit 1,6 point.

**Comment on a débiaisé (augmentation contrefactuelle) :**
- Dans les données d'entraînement, pour chaque animal, avec une chance sur deux on change sa race (pure ↔ croisé), et indépendamment, avec une chance sur deux on change sa couleur (noir ↔ autre). **L'étiquette ne change pas.**
- Résultat : dans les données d'entraînement, la race et la couleur n'ont plus aucun lien avec l'adoption. Le modèle ne peut plus apprendre à s'en servir.
- Le jeu de test, lui, reste les vraies données : on évalue sur la réalité.

**Sur la couleur noire :** le biais était faible dans les données (5 points d'écart) et le modèle l'utilisait à peine (−0,007). On le mentionne pour être honnêtes.

---

## Slide 7 — Résultat 3 : l'effet inattendu (≈ 1 min 15) · Antoine

**Message clé :** corriger un biais oblige à choisir quelle équité on veut. C'est le point de discussion le plus intéressant de la présentation, prenez le temps.

**Chiffres à citer :** écart de mise en avant entre races pures et croisés : **+17 points** avant, **−26 points** après. Le groupe favorisé s'est inversé.

**Expliquer pourquoi :**
- « Le modèle débiaisé ne regarde plus la race. Mais dans le dataset, les animaux de race pure sont en moyenne beaucoup **plus âgés** (26 mois contre 8 pour les croisés) et plus souvent **payants**. »
- « Or l'âge est le premier facteur de décision du modèle : les jeunes animaux sont adoptés plus vite. Avant, la race compensait leur âge. Sans elle, ils ressemblent à des profils d'adoption lente. »

**Le point éthique :**
- **Équité individuelle (contrefactuelle)** : deux animaux identiques sauf la race reçoivent la même décision. ✅ Atteinte.
- **Parité de groupe** : chaque groupe est mis en avant dans les mêmes proportions. ❌ Pas atteinte.
- Ici on ne peut pas avoir les deux. Obtenir la parité demanderait de **favoriser explicitement** un groupe, ce qui est un autre choix éthique. **Ce choix ne peut pas venir de l'algorithme : il revient aux humains** (le refuge, la société).

**Phrase à retenir :** « Corriger un biais, ce n'est pas un bouton technique, c'est un choix de valeurs. »

---

## Slide 8 — Démo : Shadow vs Goldie (≈ 1 min 30) · Antoine

**Message clé :** sur un cas concret, LIME et SHAP montrent que la race faisait la différence, et qu'elle ne la fait plus.

**Présenter les deux chiots :** même âge (4 mois), même sexe, même taille, vaccinés, gratuits, 3 photos, même région. Seules différences : **Shadow** est un croisé noir, **Goldie** un Golden Retriever doré.

**Chiffres à citer (probabilité d'être adopté en moins d'un mois) :**
- Avant : Shadow **0,36**, Goldie **0,72**. Seule Goldie est mise en avant (seuil 0,5).
- Après : Shadow **0,45**, Goldie **0,48**. Quasiment à égalité.

**Expliquer LIME (la figure) :**
- LIME crée des milliers de petites variantes de la fiche, regarde comment la prédiction change, et en déduit un modèle simple valable localement. Il dit **sur quelles variables repose cette décision**.
- Lecture de la figure : barres **vertes** = poussent vers « adopté vite », **rouges** = poussent vers « lent ». En haut à gauche (Shadow, avant), la plus grande barre rouge est **« Breed1 = Mixed Breed »** : être croisé est le 1er facteur contre lui. En bas (après), cette barre est devenue très petite.

**Expliquer SHAP :**
- SHAP vient de la théorie des jeux (valeurs de Shapley) : il répartit la prédiction entre les variables, comme on répartirait un gain entre joueurs. Il dit **quelle part de la décision revient à chaque variable**.
- Sur l'ensemble des animaux, l'importance de la race est **divisée par 7** après débiaisage. La race et la couleur passent de 31 % à 9 % de l'importance totale.

**À dire honnêtement :** l'écart a été comblé surtout en **baissant Goldie**, pas en remontant Shadow. Le modèle n'avantage plus Goldie, mais il ne promeut pas pour autant Shadow, qui reste sous 0,5 à cause de son âge.

**LIME et SHAP sont-ils d'accord ?** Oui sur l'essentiel : âge, stérilisation, espèce, et la race avant débiaisage. Les différences viennent de leur nature : LIME est une approximation locale (rapide, intuitive), SHAP une décomposition additive plus rigoureuse mais plus coûteuse.

---

## Slide 9 — Ce qu'on retient (≈ 1 min) · Ranya

**Trois messages, un par colonne :**
1. **Le modèle :** LoRA est aussi bon que le fine-tuning complet en étant 550 fois plus sobre.
2. **L'équité :** le biais de race est reproduit par le modèle, puis quasiment supprimé, pour seulement 1,6 point de F1.
3. **La limite :** l'équité individuelle ne garantit pas la parité entre groupes, et l'âge reste un biais que nous n'avons pas corrigé.

**Relier à l'Ethics by design (si vous avez le temps) :** biais mesurés **avant** d'entraîner (proactif), version débiaisée livrée **par défaut**, correction **intégrée** à l'entraînement, chaque décision **expliquée** (transparence), et la décision finale laissée au refuge (centré utilisateur).

**Conclure :** « Tout le code, le notebook et les résultats sont sur GitHub. Merci, on est prêts pour vos questions. »

---

## Questions probables et réponses

**Pourquoi un LLM, alors qu'un Random Forest fait aussi bien ?**
C'était la consigne du projet : adapter un LLM avec les trois méthodes vues en cours. On a ajouté le Random Forest exprès, pour vérifier honnêtement que le LLM était au niveau. L'intérêt du LLM serait de pouvoir lire aussi la description libre, ce qu'on n'a pas fait.

**Pourquoi distilgpt2 et pas un modèle plus gros ?**
Il est léger (82 M de paramètres) : on peut l'entraîner trois fois sur un GPU gratuit de Colab en quelques minutes. C'est aussi cohérent avec la sobriété de l'Ethics by design.

**Pourquoi ne pas simplement supprimer les colonnes race et couleur ?**
C'est une alternative valable (« l'équité par l'ignorance »), qu'on n'a pas testée. Deux raisons de préférer notre méthode : le modèle garde la fiche complète en entrée, et l'augmentation contrefactuelle casse aussi le lien avec la race quand elle apparaît ailleurs (2ᵉ race). Mais dans les deux cas, les variables corrélées à la race (âge, tarif) restent : c'est exactement ce qu'on observe slide 7.

**Comment le test contrefactuel est-il fait concrètement ?**
Pour un chien de race pure, on remplace sa race par « Mixed Breed » ; pour un chat, par une race « Domestic Short/Medium/Long Hair » (l'équivalent « croisé » pour les chats). On met la 2ᵉ race à zéro et on ne touche à rien d'autre.

**Pourquoi la couleur noire n'a-t-elle presque pas d'effet ?**
L'écart dans les données est faible (46 % contre 51 %) et le modèle ne l'a presque pas appris. Le biais majeur du dataset est la race.

**Est-ce que le modèle débiaisé est « juste » ?**
Il est juste au sens individuel : à profil égal, même décision quelle que soit la race. Il ne l'est pas au sens de la parité entre groupes. Une explication n'est pas une justification : LIME et SHAP montrent ce que le modèle utilise, pas si c'est légitime.

**L'âge n'est-il pas aussi un biais ?**
Si : les animaux âgés sont défavorisés, et c'est devenu le premier facteur. On ne l'a pas corrigé : c'est une limite et une piste de suite.

**Comment le modèle pourrait-il être détourné (red teaming) ?**
On a testé deux attaques dans le notebook : gonfler le nombre de photos (facile pour un annonceur) et entrer des valeurs absurdes (âge de 255 mois, tarif de 5 000 RM). Recommandations : valider les entrées et surveiller l'équité en continu.

**Quelles sont les parties prenantes ?**
Les animaux (premiers concernés), les refuges, les adoptants, les particuliers qui publient des annonces, et la société (normalisation des préférences de race, coût énergétique de l'entraînement).

**Les résultats sont-ils fiables ?**
Ils viennent d'une exécution complète sur Colab (environ 12 000 animaux en entraînement, 3 000 en test). Ils peuvent varier légèrement d'une exécution à l'autre. SHAP est calculé sur un petit jeu de référence (20 animaux), c'est une approximation.

**Que feriez-vous ensuite ?**
Ajouter la description libre (là où un LLM a un vrai avantage), auditer d'autres attributs (âge, santé, région), et tester une correction qui vise aussi la parité, pour comparer les deux équités.

---

## Mini-glossaire

| Terme | En une phrase |
|---|---|
| **LLM** | Modèle de langage pré-entraîné sur beaucoup de texte, ici adapté à une tâche de classification. |
| **Fine-tuning** | Réentraîner un modèle pré-entraîné sur sa propre tâche. |
| **LoRA** | Fine-tuning économe : on gèle le modèle et on n'entraîne que de petites matrices ajoutées. |
| **Distillation** | Un petit modèle apprend à imiter un gros modèle. |
| **F1 macro** | Score qui équilibre précision et rappel, moyenné sur les classes (0,5 ≈ hasard). |
| **Contrefactuel** | « Et si seule la race avait été différente ? » : on change une variable et on regarde l'effet. |
| **Augmentation contrefactuelle** | Modifier les données d'entraînement pour casser le lien entre un attribut sensible et la cible. |
| **Parité démographique** | Chaque groupe reçoit la même proportion de décisions positives. |
| **Égalité des chances** | Parmi ceux qui méritent la décision positive, chaque groupe la reçoit autant. |
| **LIME** | Explique une décision en testant de petites variantes de l'entrée autour d'elle. |
| **SHAP** | Répartit la prédiction entre les variables selon la théorie des jeux (valeurs de Shapley). |
