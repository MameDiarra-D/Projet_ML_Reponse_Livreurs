# Soutenance · Sujet 8 : Prévoir la réponse des livreurs à Dakar
**Durée totale de présentation : 12 minutes** (~4 minutes par membre)  
**Équipe :** Mame Diarra Dramé · Mouhamed Sow · Ernest Urbain Diatta

---

## Diapositive 1 · Titre & Message principal *(0:00 – 0:45 · Ernest)*
**Prévoir la réponse des livreurs à une commande à Dakar**  
*Comment réduire les refus et les non-réponses grâce à l'apprentissage automatique sans fuite d'information ?*
- **Message clé :** En envoyant chaque course à un livreur proche (< 4 km), dans sa `zone_base` et en tenant compte de la météo, notre `RandomForest` réglé atteint **F1 macro = 0,5519** sur des livreurs jamais vus (contre **0,2130** pour le modèle de référence, soit **+0,3389**).
- **Équipe :** Mame Diarra Dramé (Données) · Mouhamed Sow (Modélisation) · Ernest Urbain Diatta (Évaluation & Communication).

---

## Diapositive 2 · Contexte métier et formulation ML *(0:45 – 1:45 · Ernest)*
- **Problème réel (Dakar) :** La plateforme propose une commande à un livreur qui peut **accepter** (46,4 %), **refuser** (38,4 %) ou **ignorer** (15,2 %). Chaque refus retarde la livraison.
- **Tâche ML :** Classification multiclasse supervisée (`reponse` à 3 classes) à partir des caractéristiques de la course et du profil livreur.
- **Pourquoi le F1 macro ?** La classe `ignore` est minoritaire (15,2 %) ; l'*accuracy* seule masquerait son oubli. Le F1 macro donne un poids égal (1/3) aux 3 classes.
- *Visuel :* `05_Images_Graphiques/fig1_cible_et_manquants.png`

---

## Diapositive 3 · Données, jointure et audit qualité *(1:45 – 3:00 · Mame Diarra)*
- **`Commandes.csv` :** 26 000 propositions uniques (`order_id`), 14 colonnes.
- **`Riders.csv` :** 600 livreurs uniques (`rider_id`), 7 colonnes.
- **Jointure documentée :** Fusion gauche `many_to_one` sur `rider_id` → **100 % d'appariement**, 0 doublon, 26 000 × 20.
- **Valeurs manquantes (< 5 %) :** `pluie` (4,98 %), `note_moyenne` (3,96 %), `distance_livreur_retrait_km` (3,04 %), `mode_paiement` (1,89 %) → conservées et imputées dans le `Pipeline`.

---

## Diapositive 4 · Exploration : les facteurs clés *(3:00 – 4:15 · Mame Diarra)*
- **Distance d'approche :** `accepte` = **3,91 km** vs `ignore` = **6,06 km** vs `refuse` = **8,71 km** en moyenne.
- **Zone habituelle (`zone_base`) :** Retrait dans la zone habituelle → **77,97 % d'acceptation** (contre 43,37 % hors zone).
- **Météo (`pluie`) :** Sous la pluie, l'acceptation chute de **48,0 % à 34,4 %** (refus : **50,5 %**).
- **Véhicule & charge :** Vélo plus sensible (34,4 % accepte) ; la fatigue (`commandes_livreur_jour`) augmente les refus/ignorances.
- *Visuels :* `fig2_distances_et_montants.png`, `fig3_contexte_meteo_heure.png`, `fig4_profil_livreur_et_zones.png`

---

## Diapositive 5 · Prévention des fuites & Pipeline *(4:15 – 5:30 · Mame Diarra)*
- **Identifiants exclus :** `order_id` et `rider_id` jamais utilisés comme variables d'entrée.
- **Découpage avant préparation :** **`GroupShuffleSplit` (80/20) sur `rider_id`** → 20 909 train (480 livreurs) / 5 091 test (120 livreurs strictement disjoints).
- **7 variables métier déterministes :** `montant_par_km` (protégé contre division par 0), `meme_zone_retrait_base`, `meme_zone_course`, `ratio_avis`, `heure_sin`, `heure_cos`, `est_weekend`.
- **`ColumnTransformer` dans un `Pipeline` :** Médiane + `StandardScaler` (numérique) ; Mode + `OneHotEncoder` (catégoriel).

---

## Diapositive 6 · Comparaison des familles de modèles *(5:30 – 6:45 · Mouhamed)*
Validation croisée **`GroupKFold(n_splits=5)`** sur le train uniquement :
- `Dummy (majoritaire)` : F1 macro = **0,2108 ± 0,0057**
- `k-NN (k=15)` : **0,4484 ± 0,0079**
- `LogReg (standard)` : 0,4775 (Accuracy 0,6417, mais néglige `ignore`) → **`LogReg (balanced)` : 0,5306 ± 0,0091**
- `Arbre (depth=6, bal.)` : **0,5071 ± 0,0142**
- `HistGB (balanced)` : **0,5269 ± 0,0129**
- **`RandomForest (balanced)` :** **0,5327 ± 0,0143**
- *Visuel :* `05_Images_Graphiques/fig5_comparaison_cv.png`

---

## Diapositive 7 · Réglage des hyperparamètres (`GridSearchCV`) *(6:45 – 7:45 · Mouhamed)*
Sélection par validation croisée (`GroupKFold`, critère `f1_macro`) :
1. **`RandomForestClassifier`** (`max_depth=14`, `min_samples_leaf=6`, `n_estimators=150`, `class_weight="balanced"`) : **0,5340 ± 0,0116** → **Modèle retenu**.
2. **`HistGradientBoostingClassifier`** (`learning_rate=0.03`, `max_depth=4`, `max_iter=150`) : **0,5333 ± 0,0154**.
3. **`LogisticRegression`** (`C=0.2`, `class_weight="balanced"`) : **0,5306 ± 0,0091**.

---

## Diapositive 8 · Évaluation finale sur le jeu de test *(7:45 – 9:00 · Mouhamed / Ernest)*
Évaluation **unique** sur les 5 091 commandes des 120 livreurs de test :
- **F1 macro :** **0,5519** (gain de **+0,3389** vs `Dummy` à **0,2130**) | **Accuracy :** 0,6195 | **Log-loss :** 0,9033.
- **Détail par classe :** `accepte` F1 = **0,7056** · `refuse` F1 = **0,6423** · `ignore` F1 = **0,3076** (rappel 32,8 %).
- *Visuel :* `05_Images_Graphiques/fig6_matrice_confusion_test.png`

---

## Diapositive 9 · Non supervisé (`KMeans`) et anomalies *(9:00 – 10:00 · Ernest)*
- **`KMeans` ($k=3$) sur les 480 livreurs du train :**
  - *Cluster 0 (67 vétérans, 1 873 courses)* : n'ignorent presque jamais (**11 %**).
  - *Cluster 1 (248 réguliers bien notés, note 4,51)* : meilleur taux d'acceptation (**48 %**).
  - *Cluster 2 (165 livreurs note 3,96)* : le moins réceptif (`accepte` 44 %, `ignore` 17 %).
- **`IsolationForest` (3 % atypiques) :** **63,22 % de refus** contre 37,67 % pour les commandes normales.
- *Visuel :* `05_Images_Graphiques/fig7_kmeans_livreurs.png`

---

## Diapositive 10 · Interprétation, limites et éthique *(10:00 – 11:00 · Ernest)*
- **Variables dominantes (`permutation_importance`) :** `distance_livreur_retrait_km` (**0,1403**), `anciennete_jours` (0,0238), `montant_fcfa` (0,0120), `distance_livraison_km` (0,0103), `pluie` (0,0061).
- **Limites :** Données simulées, absence de trafic temps réel et de coordonnées GPS intra-quartier, frontière floue entre `ignore` et `refuse`.
- **Éthique :** Éviter d'exclure automatiquement les nouveaux livreurs ou vélos (boucle de pénalisation) ; utiliser le score pour classer les candidats avec équité.
- *Visuel :* `05_Images_Graphiques/fig8_importance_variables.png`

---

## Diapositive 11 · Conclusion, recommandations & démo *(11:00 – 12:00 · Tous)*
- **Message final :** Un pipeline `RandomForest` sans fuite d'information permet de doubler largement le F1 macro par rapport à la référence (**0,5519 vs 0,2130**) et d'identifier les leviers d'action concrets à Dakar.
- **3 actions pour la plateforme :**
  1. Envoyer en priorité à **< 4 km** et dans la **`zone_base`** (78 % d'acceptation).
  2. Activer une **prime pluie / approche** quand `pluie = oui` ou distance > 6 km.
  3. Réduire le délai d'expiration face au risque `ignore` et déployer l'outil via Streamlit (`app/app.py`).

---

## Diapositive de secours · Synthèse chiffrée (questions du jury)
- **Données :** `Commandes.csv` (26 000 × 14) + `Riders.csv` (600 × 7) → 26 000 × 20.
- **Cible :** `accepte` 12 064 (46,4 %) · `refuse` 9 984 (38,4 %) · `ignore` 3 952 (15,2 %).
- **Split (`GroupShuffleSplit` sur `rider_id`) :** Train 20 909 (480 livreurs) | Test 5 091 (120 livreurs).
- **CV `GroupKFold(5)` :** Dummy 0,2108 ± 0,0057 · k-NN 0,4484 ± 0,0079 · LogReg 0,5306 ± 0,0091 · HistGB 0,5333 ± 0,0154 · **RandomForest 0,5340 ± 0,0116**.
- **Test unique (5 091 lignes) :** F1 macro **0,5519** · Accuracy **0,6195** · Log-loss **0,9033** · Gain vs Dummy **+0,3389**.
