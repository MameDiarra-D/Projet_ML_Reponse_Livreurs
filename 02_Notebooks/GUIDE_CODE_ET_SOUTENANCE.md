# Guide pédagogique du code et préparation à la soutenance (Sujet 8)

Ce document explique **en français simple** ce que fait chaque bloc du carnet [Sujet8_Reponse_Livreurs.ipynb](file:///c:/Users/HP/Documents/Projet_ML_Reponse_Livreurs/02_Notebooks/Sujet8_Reponse_Livreurs.ipynb) pour que **Mame Diarra Dramé**, **Mouhamed Sow** et **Ernest Urbain Diatta** puissent tous répondre à n'importe quelle question du jury (critères B2, C1, C2, C3).

---

## 1. Explication simple de chaque section du carnet

### Cellule 1 · Configuration et chemins (`RANDOM_STATE = 42`)
- **Ce qu'elle fait :** Importe les bibliothèques (`pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`), fixe la graine aléatoire `RANDOM_STATE = 42` et repère automatiquement le dossier `01_Donnees/`.
- **Si le jury demande : « Que change `RANDOM_STATE = 42` ? »**  
  Sans graine fixe, le découpage aléatoire train/test, la validation croisée, `RandomForest` et `KMeans` changeraient légèrement à chaque exécution. Avec `42`, tout le carnet est **100 % reproductible**.

### Cellule 2 · Chargement et jointure (`merge`)
- **Ce qu'elle fait :** Charge `Commandes.csv` (26 000 lignes) et `Riders.csv` (600 lignes), puis les fusionne sur `rider_id` avec `how="left"` et `validate="many_to_one"`.
- **Pourquoi `validate="many_to_one"` ?**  
  Pour vérifier automatiquement qu'il n'y a pas de doublon de `rider_id` dans `Riders.csv` (sinon une commande serait dupliquée plusieurs fois).

### Cellules 3 à 7 · Audit et 4 figures d'exploration
- **Ce qu'elles font :** Vérifient les valeurs manquantes (`pluie` 4,98 %, `note_moyenne` 3,96 %, `distance_livreur_retrait_km` 3,04 %, `mode_paiement` 1,89 %), les zéros, le déséquilibre de `reponse` (`accepte` 46,4 %, `refuse` 38,4 %, `ignore` 15,2 %), et tracent les 4 graphiques dans `05_Images_Graphiques/`.
- **Idée clé à retenir :**
  - Plus `distance_livreur_retrait_km` est grande, plus le livreur refuse (8,71 km en moyenne contre 3,91 km quand il accepte).
  - Sous la pluie, l'acceptation tombe de 48,0 % à 34,4 % (et le refus monte à 50,5 %).
  - Quand le retrait est dans la `zone_base` du livreur, il accepte dans **77,97 %** des cas !

### Cellule 8 · Préparation sans fuite, `GroupShuffleSplit` et `ColumnTransformer`
- **Ce qu'elle fait :**
  1. **Supprime `order_id` et `rider_id`** des variables explicatives (ce sont des identifiants, pas des nombres à comparer).
  2. **Découpe AVANT toute préparation** avec `GroupShuffleSplit(test_size=0.20)` sur `rider_id` : 480 livreurs (20 909 commandes) vont en train, 120 livreurs (5 091 commandes) vont en test. *Aucun livreur du test n'est vu à l'entraînement.*
  3. **Calcule des variables métier ligne par ligne** (`construire_variables_metier`) : `montant_par_km`, `meme_zone_retrait_base`, `meme_zone_course`, `ratio_avis`, `heure_sin`/`heure_cos`, `est_weekend`.
  4. **Construit le `ColumnTransformer` :**
     - Colonnes numériques → `SimpleImputer(strategy="median")` puis `StandardScaler()`
     - Colonnes catégorielles → `SimpleImputer(strategy="most_frequent")` puis `OneHotEncoder(handle_unknown="ignore")`
- **Si le jury demande : « Que se passe-t-il si on met `StandardScaler` avant le découpage train/test ? »**  
  C'est une **fuite d'information** (*data leakage*) : la moyenne et l'écart-type du jeu de test influenceraient la mise à l'échelle utilisée à l'entraînement, ce qui surestimerait artificiellement les performances.

### Cellule 9 · Modèle de référence et 5 familles en validation croisée (`GroupKFold`)
- **Ce qu'elle fait :** Teste 9 modèles avec `cross_validate(..., cv=GroupKFold(n_splits=5), scoring=["f1_macro", "accuracy"])` sur le train uniquement :
  - `DummyClassifier` (`most_frequent` : F1 macro = 0,2108 ; `stratified` : 0,3343)
  - `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`
- **Point crucial pour l'oral :**  
  Comparez `LogReg (standard)` (Accuracy = 0,6417, F1 macro = **0,4775**) et `LogReg (balanced)` (Accuracy = 0,5772, F1 macro = **0,5306**) : sans `class_weight="balanced"`, le modèle néglige `ignore` (15,2 %), donc son *accuracy* paraît bonne mais son **F1 macro** est mauvais !

### Cellule 10 · Réglage des hyperparamètres (`GridSearchCV`)
- **Ce qu'elle fait :** Teste plusieurs combinaisons d'hyperparamètres pour `LogisticRegression`, `RandomForest` et `HistGradientBoosting` sur les 5 plis `GroupKFold`, et choisit le meilleur uniquement d'après le F1 macro en CV (`RandomForest` : `0,5340 ± 0,0116`, devant `HistGradientBoosting` `0,5333` et `LogisticRegression` `0,5306`).

### Cellule 11 · Évaluation finale sur le test (utilisé une seule fois)
- **Ce qu'elle fait :** Applique le `RandomForest` retenu sur `X_test` (5 091 commandes, 120 livreurs jamais vus).
- **Résultats exacts :** F1 macro = **0,5519** (gain de **+0,3389** par rapport au `Dummy` à 0,2130), Accuracy = **0,6195**, Log-loss = **0,9033**, matrice de confusion 3 × 3.

### Cellules 12 & 13 · Non supervisé (`KMeans`) et anomalies (`IsolationForest`)
- **Ce qu'elles font :**
  - `KMeans` (`k=3`) segmente les 480 livreurs du train en 3 profils (67 vétérans très actifs qui n'ignorent presque pas, 248 réguliers bien notés à 4,51/5, 165 moins bien notés à 3,96/5 avec le plus fort taux d'ignorance à 17 %).
  - `IsolationForest` isole 3 % de commandes extrêmes : elles sont refusées dans **63,22 %** des cas (contre 37,67 % pour les commandes normales).

### Cellules 14 à 16 · Interprétation, erreurs et export `joblib`
- **Ce qu'elles font :** Mesurent la baisse de F1 macro quand on mélange chaque colonne (`permutation_importance`), affichent les erreurs principales (confusions entre `refuse` et `accepte` ou `ignore`), et sauvegardent le `Pipeline` complet dans `06_Modeles/modele_reponse_livreur.joblib`.

---

## 2. Réponses prêtes aux questions types du jury (page 11 du sujet)

### Questions collectives
1. **Quel est votre modèle de référence, et de combien votre modèle final fait-il mieux ?**  
   Notre référence est `DummyClassifier(strategy="most_frequent")`, qui prédit toujours `accepte` et obtient un F1 macro de **0,2130** sur le test (0,2108 en CV). Notre `RandomForest` réglé atteint **0,5519** sur le test, soit un gain de **+0,3389 point** de F1 macro.
2. **À quel moment exact avez-vous utilisé le jeu de test ?**  
   Uniquement à la **cellule 11** (étape 6), une seule fois, après avoir figé le prétraitement, comparé les familles et sélectionné le meilleur modèle par validation croisée sur le train.
3. **Quels risques de fuite d'information avez-vous identifiés ?**  
   (a) Un même livreur apparaît ~43 fois : un découpage aléatoire simple mettrait le même livreur en train et en test, d'où l'usage de `GroupShuffleSplit` et `GroupKFold` sur `rider_id`. (b) Les variables `nb_commandes_total`, `note_moyenne` et `nb_avis` supposent qu'elles ont été figées avant la commande. (c) Toute imputation, encodage et standardisation est encapsulée dans le `Pipeline` ajusté uniquement sur chaque pli d'entraînement.
4. **Qui pourrait être lésé par une erreur de votre modèle, et comment le limiter ?**  
   Les nouveaux livreurs (faible ancienneté) ou les livreurs à vélo peuvent recevoir moins de propositions si le modèle prédit trop souvent `refuse`/`ignore` (boucle d'exclusion). On limite cela en utilisant la probabilité prédite comme **aide au classement** tout en gardant un quota d'exploration pour les nouveaux livreurs.

### Questions individuelles de cours
1. **Pourquoi standardiser les variables avant un k-NN ou un SVM, et pas avant un arbre ?**  
   k-NN et SVM (ainsi que la régression logistique régularisée) reposent sur des **distances euclidiennes** ou des produits scalaires : sans standardisation, `montant_fcfa` (800 à 10 850) écraserait `note_moyenne` (3 à 5). Un arbre de décision ou un Random Forest ne fait que des seuils sur une variable à la fois, donc il est invariant aux changements d'échelle monotones.
2. **Avec VP = 40, FP = 10, FN = 20, calculez la précision et le rappel.**  
   - $\text{Précision} = \frac{VP}{VP + FP} = \frac{40}{40 + 10} = \frac{40}{50} = 0{,}80$ (80 %)
   - $\text{Rappel} = \frac{VP}{VP + FN} = \frac{40}{40 + 20} = \frac{40}{60} \approx 0{,}667$ (66,7 %)
3. **Expliquez ce qui se passe dans le `Pipeline` à chaque pli de la validation croisée.**  
   À chacun des 5 plis de `GroupKFold`, `scikit-learn` prend 4/5 des livreurs : il calcule les médianes, les moyennes/écarts-types (`StandardScaler`) et les catégories (`OneHotEncoder`) **uniquement** sur ces 4/5, entraîne le modèle, puis applique ces mêmes paramètres figés au 1/5 de validation restant pour calculer le F1 macro.
4. **Si on fixe `max_depth = 2` dans un arbre, que prévoyez-vous sur les scores train et validation ?**  
   Un fort **sous-apprentissage** (*underfitting* / biais élevé) : l'arbre est trop simple (au plus 4 feuilles), donc les scores d'apprentissage et de validation baisseront tous les deux et resteront proches l'un de l'autre.
