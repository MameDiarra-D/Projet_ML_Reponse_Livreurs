# Projet de fin de module – Apprentissage automatique (Master 2)
## Sujet 8 · Prévoir la réponse des livreurs à une commande à Dakar

- **Établissement :** Université Assane Seck de Ziguinchor – UFR TS – Département Informatique (2025–2026)
- **Groupe :** *[Numéro de groupe à compléter]*
- **Membres et rôles :**
  - **Mame Diarra Dramé** – Responsable des données
  - **Mouhamed Sow** – Responsable de la modélisation
  - **Ernest Urbain Diatta** – Responsable de l'évaluation et de la communication
- **Application déployée (Bonus) :** *[Lien public Streamlit Community Cloud à insérer après publication, ou démonstration locale via `streamlit run app/app.py`]*

---

## 1. Contexte et question

### 1.1 Contexte métier à Dakar
Dans les grandes métropoles africaines comme Dakar, la livraison à moto, en scooter, à vélo ou en voiture est devenue un maillon essentiel du commerce de proximité et de la restauration. Lorsqu'un client passe commande, la plateforme logistique doit identifier rapidement un livreur disponible et lui proposer la course. À la réception de la notification, le livreur peut adopter trois comportements : **accepter** la course (`accepte`), la **refuser** explicitement (`refuse`), ou **ignorer** la demande jusqu'à expiration du délai (`ignore`).

Chaque refus ou non-réponse allonge le temps d'attribution de la commande, dégrade l'expérience client et mobilise inutilement des livreurs qui ne souhaitent pas effectuer ce trajet. Anticiper la réaction probable d'un livreur face aux caractéristiques d'une commande donnée permet d'adresser directement l'offre au livreur le plus réceptif et d'ajuster les incitations (tarification, rayon d'envoi) lorsque le risque de refus est élevé.

### 1.2 Question métier et question d'apprentissage
- **Question métier :** *Comment prédire si un livreur à Dakar va accepter, refuser ou ignorer une proposition de commande afin d'orienter chaque course vers le bon livreur et de réduire les délais d'attente ?*
- **Question d'apprentissage :** Il s'agit d'une tâche de **classification multiclasse supervisée** portant sur la variable cible `reponse` à trois modalités (`accepte`, `refuse`, `ignore`), à partir des informations contextuelles de la commande (`Commandes.csv`) jointes au profil historique du livreur (`Riders.csv`).

### 1.3 Choix et justification de la métrique principale
La variable cible est **déséquilibrée** : sur les 26 000 propositions de commandes, `accepte` représente **46,40 %** (12 064 cas), `refuse` **38,40 %** (9 984 cas) et `ignore` seulement **15,20 %** (3 952 cas).

Dans un tel contexte, **l'exactitude (*accuracy*) seule est trompeuse** : un classifieur naïf qui prédit systématiquement la classe majoritaire (`accepte`) atteint déjà 46,4 % d'exactitude sans jamais repérer le moindre refus ni aucune commande ignorée. De même, un modèle optimisé uniquement pour l'exactitude aura tendance à sacrifier la classe minoritaire `ignore`.

Nous retenons donc le **F1 macro** comme **métrique principale** :
$$\text{F1}_{\text{macro}} = \frac{\text{F1}_{\text{accepte}} + \text{F1}_{\text{refuse}} + \text{F1}_{\text{ignore}}}{3}$$
Cette métrique accorde un poids égal (1/3) à chacune des trois classes et sanctionne tout modèle incapable de détecter les commandes ignorées ou refusées. En complément, nous analysons la **matrice de confusion 3 × 3** (en effectifs bruts et normalisée par ligne) ainsi que la **log-loss** pour évaluer la calibration des probabilités prédites.

---

## 2. Données et exploration

### 2.1 Sources, structure et jointure documentée
Le jeu de données, simulé pour le contexte de Dakar et inspiré du défi Zindi *InDabaX Sénégal 2021*, est constitué de deux tables CSV encodées en UTF-8 :
1. **`Commandes.csv`** : **26 000 lignes × 14 colonnes**. Chaque ligne correspond à une proposition de commande unique (`order_id` de `C000001` à `C026000`) envoyée à un livreur (`rider_id` de `L0001` à `L0600`). Les variables couvrent l'horaire (`heure_envoi` de 6h à 23h, `jour_semaine`), la géographie (`zone_retrait`, `zone_livraison` parmi 12 quartiers de Dakar, `distance_livreur_retrait_km`, `distance_livraison_km`), la tarification (`montant_fcfa`, `mode_paiement`, `type_client`), la météo (`pluie`), la charge récente (`commandes_livreur_jour`) et la cible `reponse`.
2. **`Riders.csv`** : **600 lignes × 7 colonnes**. Chaque ligne décrit un livreur unique (`rider_id` de `L0001` à `L0600`) : `anciennete_jours`, `nb_commandes_total`, `note_moyenne`, `nb_avis`, `type_vehicule` et `zone_base`.

La jointure a été effectuée par fusion gauche (`pd.merge(commandes, riders, on="rider_id", how="left", validate="many_to_one")`). L'audit confirme :
- **100,00 % d'appariement** des `rider_id` ;
- **0 doublon** dans chacune des deux tables ;
- **26 000 lignes × 20 colonnes** conservées après fusion.

### 2.2 Qualité des données : manquants, extrêmes et zéros
Quatre variables présentent des valeurs manquantes (toutes inférieures à 5 %) :
- `pluie` : 1 296 manquants (**4,98 %**) ;
- `note_moyenne` : 1 029 manquants dans la table jointe (**3,96 %**, correspondant à 23 livreurs sur 600 dans `Riders.csv`) ;
- `distance_livreur_retrait_km` : 790 manquants (**3,04 %**) ;
- `mode_paiement` : 491 manquants (**1,89 %**).

Concernant les valeurs particulières : `distance_livreur_retrait_km` vaut `0` dans 21 cas (livreur déjà sur le point de retrait), `distance_livraison_km` vaut `0` dans 1 cas (livraison dans le même pâté de maisons — important à protéger lors du calcul d'un ratio par km), et `commandes_livreur_jour` vaut `0` dans 491 cas (première proposition de la journée). Les variables continues présentent des amplitudes plausibles (`montant_fcfa` de 800 à 10 850 FCFA, moyenne 3 650,85 FCFA ; `nb_commandes_total` de 6 à 5 445).

### 2.3 Enseignements de l'exploration visuelle
Les quatre figures sauvegardées dans `05_Images_Graphiques/` mettent en lumière les mécanismes principaux du jeu de données :

1. **Déséquilibre et données manquantes (`fig1_cible_et_manquants.png`) :** La classe `ignore` (15,2 %) est trois fois moins fréquente que `accepte` (46,4 %), justifiant l'utilisation d'une pondération de classes et du F1 macro. Les taux de valeurs manquantes étant faibles (< 5 %), aucune colonne ni ligne n'est supprimée : l'imputation sera gérée dans le `Pipeline`.
2. **Distances et montant (`fig2_distances_et_montants.png`) :** La distance d'approche (`distance_livreur_retrait_km`) sépare très fortement les trois classes : elle est en moyenne de **3,91 km** pour les commandes acceptées, **6,06 km** pour les commandes ignorées et **8,71 km** pour les commandes refusées. La distance de livraison (`distance_livraison_km`) est également plus élevée pour les refus (11,51 km contre 10,31 km pour `accepte`).
3. **Météo, heure et charge journalière (`fig3_contexte_meteo_heure.png`) :** La pluie fait chuter l'acceptation de **48,0 %** (`pluie = non`) à **34,4 %** (`pluie = oui`), tandis que le refus grimpe à **50,5 %**. Par ailleurs, plus `commandes_livreur_jour` augmente, plus la part d'acceptation décroît au profit du refus et de l'ignorance (fatigue/saturation).
4. **Profil du livreur et correspondance de zone (`fig4_profil_livreur_et_zones.png`) :** Lorsque le point de retrait se trouve dans la `zone_base` du livreur, le taux d'acceptation atteint **77,97 %** (contre **43,37 %** hors zone). En outre, les voitures (52,1 %) et scooters (47,6 %) acceptent nettement plus souvent que les vélos (34,4 %).

---

## 3. Préparation des données et prévention des fuites

### 3.1 Suppression des identifiants et découpage avant préparation
Conformément aux bonnes pratiques et aux exigences du sujet :
- Les identifiants `order_id` et `rider_id` sont **retirés** des variables explicatives afin qu'aucun modèle ne les traite comme des grandeurs numériques ou ne mémorise un identifiant.
- **Prévention des fuites par groupe (`rider_id`) :** Contrairement au jeu brut Zindi où une commande pouvait apparaître plusieurs fois, `order_id` est ici unique par ligne, mais chaque livreur (`rider_id`) apparaît en moyenne **43,3 fois** avec des caractéristiques constantes (`anciennete_jours`, `nb_commandes_total`, `note_moyenne`, `nb_avis`). Un découpage aléatoire classique placerait un même livreur simultanément dans l'apprentissage et le test, permettant au modèle de sur-apprendre des profils individuels.  
  Nous avons donc appliqué **avant toute préparation** un découpage **`GroupShuffleSplit(test_size=0.20, random_state=42)` sur `rider_id`**, obtenant :
  - **Jeu d'entraînement :** 20 909 commandes (480 livreurs) ;
  - **Jeu de test :** 5 091 commandes (120 livreurs, strictement disjoints des 480 livreurs d'entraînement).

### 3.2 Construction de variables métier sans fuite
Après le découpage, la fonction déterministe `construire_variables_metier` calcule ligne par ligne (sans aucune statistique globale de population, donc sans fuite) sept variables complémentaires :
- `montant_par_km = montant_fcfa / clip(distance_livraison_km, 0.5)` (rémunération au kilomètre, protégée contre la division par zéro) ;
- `meme_zone_retrait_base = (zone_retrait == zone_base)` (indicateur fort d'acceptation) ;
- `meme_zone_course = (zone_retrait == zone_livraison)` (course intra-quartier) ;
- `ratio_avis = nb_avis / clip(nb_commandes_total, 1)` ;
- `heure_sin`, `heure_cos` : encodage trigonométrique cyclique sur 24 h ;
- `est_weekend` : indicateur samedi/dimanche.

### 3.3 Encapsulation dans un `Pipeline` et `ColumnTransformer`
Tout le prétraitement est encapsulé dans un `ColumnTransformer` lui-même intégré au `Pipeline` final :
- **16 variables numériques :** `SimpleImputer(strategy="median")` suivi de `StandardScaler()` (centrage-réduction indispensable pour la régression logistique et k-NN).
- **8 variables catégorielles :** `SimpleImputer(strategy="most_frequent")` suivi de `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

---

## 4. Modèles et protocole de validation

### 4.1 Protocole de validation croisée
Toutes les comparaisons et sélections de modèles ont été réalisées **exclusivement sur les 20 909 commandes d'entraînement** via une validation croisée **`GroupKFold(n_splits=5)` sur `rider_id`**. À chaque pli, le `ColumnTransformer` est réajusté uniquement sur les 4/5 des livreurs puis appliqué au pli de validation (1/5), garantissant l'absence de fuite d'information.

### 4.2 Familles de modèles comparées
Nous avons confronté un modèle de référence et **cinq familles d'algorithmes** vues en cours :
1. **Référence (`DummyClassifier`) :** stratégies `most_frequent` (prédit toujours `accepte`) et `stratified`.
2. **Famille linéaire :** `LogisticRegression` (testée sans puis avec `class_weight="balanced"`).
3. **Famille par proximité :** `KNeighborsClassifier` ($k = 15$, bénéficiant du `StandardScaler`).
4. **Arbre de décision :** `DecisionTreeClassifier` (`max_depth=6`, `class_weight="balanced"`).
5. **Ensemble par bagging :** `RandomForestClassifier` (`class_weight="balanced"`).
6. **Ensemble par boosting :** `HistGradientBoostingClassifier` (sans puis avec `class_weight="balanced"`).

### 4.3 Réglage des hyperparamètres
Les trois familles les plus performantes (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`) ont ensuite été optimisées par `GridSearchCV` sur `GroupKFold(n_splits=5)` avec `scoring="f1_macro"` :
- `LogisticRegression` : `C` $\in \{0{,}05 ; 0{,}2 ; 1{,}0 ; 5{,}0\}$, `class_weight="balanced"`.
- `RandomForestClassifier` : `max_depth` $\in \{10 ; 14 ; 18\}$, `min_samples_leaf` $\in \{3 ; 6\}$, `n_estimators=150`, `class_weight="balanced"`.
- `HistGradientBoostingClassifier` : `max_iter` $\in \{150 ; 250\}$, `learning_rate` $\in \{0{,}03 ; 0{,}06\}$, `max_depth` $\in \{4 ; 6\}$, `class_weight="balanced"`.

---

## 5. Résultats

### 5.1 Comparaison initiale en validation croisée (`fig5_comparaison_cv.png`)

| Modèle | F1 macro CV (moy ± écart-type) | Accuracy CV (moy ± écart-type) |
| :--- | :---: | :---: |
| **RandomForest (balanced)** | **0,5327 ± 0,0143** | 0,6021 ± 0,0200 |
| LogReg (balanced) | 0,5306 ± 0,0091 | 0,5772 ± 0,0154 |
| HistGB (balanced) | 0,5269 ± 0,0129 | 0,5890 ± 0,0169 |
| Arbre (depth=6, balanced) | 0,5071 ± 0,0142 | 0,5513 ± 0,0267 |
| HistGB (standard) | 0,4841 ± 0,0050 | 0,6342 ± 0,0114 |
| LogReg (standard) | 0,4775 ± 0,0029 | **0,6417 ± 0,0102** |
| k-NN (k=15) | 0,4484 ± 0,0079 | 0,5973 ± 0,0120 |
| Dummy (stratifié) | 0,3343 ± 0,0038 | 0,3876 ± 0,0067 |
| Dummy (majoritaire) | 0,2108 ± 0,0057 | 0,4627 ± 0,0183 |

Ce tableau illustre parfaitement l'importance du choix de la métrique et du traitement du déséquilibre : sans `class_weight="balanced"`, `LogReg (standard)` affiche la meilleure *accuracy* (0,6417) mais un F1 macro médiocre (0,4775) car il néglige `ignore`. La pondération des classes fait progresser le F1 macro de plus de **+0,05 point** sur la régression logistique et le boosting.

### 5.2 Résultats du réglage d'hyperparamètres (`GridSearchCV`)

| Modèle réglé | Meilleurs hyperparamètres | F1 macro CV (moy ± écart-type) |
| :--- | :--- | :---: |
| **RandomForest** *(retenu)* | `max_depth=14`, `min_samples_leaf=6` | **0,5340 ± 0,0116** |
| HistGradientBoosting | `learning_rate=0.03`, `max_depth=4`, `max_iter=150` | 0,5333 ± 0,0154 |
| LogisticRegression | `C=0.2`, `class_weight="balanced"` | 0,5306 ± 0,0091 |

### 5.3 Évaluation finale sur le jeu de test (utilisé une seule fois)
Sur les **5 091 commandes** des 120 livreurs de test jamais vus :
- **Dummy (majoritaire) :** F1 macro = **0,2130** | Accuracy = **0,4695**
- **RandomForest final :** **F1 macro = 0,5519** (**+0,3389** par rapport au Dummy) | **Accuracy = 0,6195** | **Log-loss = 0,9033**

Détail des performances par classe (`fig6_matrice_confusion_test.png`) :

| Classe réelle | Effectif | Précision | Rappel | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| `accepte` | 2 390 | 0,6993 | 0,7121 | **0,7056** |
| `refuse` | 1 948 | 0,6680 | 0,6186 | **0,6423** |
| `ignore` | 753 | 0,2896 | 0,3280 | **0,3076** |

Le modèle distingue solidement `accepte` (F1 = 0,71) et `refuse` (F1 = 0,64), tout en réussissant à retrouver environ un tiers des commandes ignorées (`rappel = 32,8 %` contre 0 % pour le modèle majoritaire).

### 5.4 Approche non supervisée (`KMeans`) et anomalies (`IsolationForest`)
- **Segmentation des livreurs (`fig7_kmeans_livreurs.png`) :** L'algorithme **k-means** ($k=3$) appliqué aux 480 livreurs du train (après imputation médiane et standardisation de `anciennete_jours`, `nb_commandes_total`, `note_moyenne`, `nb_avis`) dégage trois profils :
  - *Cluster 0 (67 vétérans très actifs)* : ancienneté moyenne 624 jours, 1 873 courses, note 4,29 → taux d'ignorance le plus faible (**11 %**), très réactifs (`accepte` 47 %, `refuse` 42 %).
  - *Cluster 1 (248 livreurs réguliers bien notés)* : ancienneté 247 jours, 515 courses, note 4,51 → taux d'acceptation le plus élevé (**48 %**, `ignore` 15 %).
  - *Cluster 2 (165 livreurs moins bien notés)* : ancienneté 247 jours, 498 courses, note 3,96 → taux d'acceptation le plus faible (**44 %**) et taux d'ignorance le plus élevé (**17 %**).
- **Détection d'anomalies (`IsolationForest`, 3 % des commandes du train) :** Les 3 % de commandes les plus extrêmes (très longues distances ou montants/charges élevés) subissent un taux de refus de **63,22 %** contre **37,67 %** pour les commandes normales (et seulement **28,82 %** d'acceptation).

---

## 6. Interprétation, limites et éthique

### 6.1 Variables les plus influentes et analyse des erreurs
L'importance par permutation calculée sur le jeu de test (`fig8_importance_variables.png`) montre que la prédiction repose avant tout sur :
1. **`distance_livreur_retrait_km`** (baisse moyenne de **0,1403 ± 0,0052** en F1 macro) : facteur dominant de loin ;
2. **`anciennete_jours`** (0,0238 ± 0,0040) ;
3. **`montant_fcfa`** (0,0120 ± 0,0024) ;
4. **`distance_livraison_km`** (0,0103 ± 0,0023) ;
5. **`commandes_livreur_jour`** (0,0063 ± 0,0036) et **`pluie`** (0,0061 ± 0,0008).

Sur les **1 937 erreurs** observées sur les 5 091 commandes du test (38,0 %), les confusions principales concernent `refuse` prédit `accepte` (462 cas), `accepte` prédit `refuse` (363 cas) et `accepte` prédit `ignore` (325 cas). L'examen des erreurs à forte confiance montre des situations ambiguës (par exemple de longues courses à Rufisque à > 10 km où le livreur a finalement accepté en raison d'un montant élevé de 7 700–8 050 FCFA, ou des commandes ignorées présentant exactement le profil d'un refus).

### 6.2 Limites et enjeux éthiques
- **Limites techniques des données :** Les données sont simulées ; elles ne contiennent pas l'état du trafic routier dakarois en temps réel (axes saturés aux heures de pointe), ni les coordonnées GPS exactes à l'intérieur de grands quartiers comme Rufisque ou Keur Massar, ni les aléas réseau expliquant une non-réponse (`ignore`). De plus, dans une mise en production réelle, les variables `nb_commandes_total` et `note_moyenne` doivent impérativement être calculées *avant* chaque commande pour éviter toute fuite temporelle.
- **Enjeux éthiques :** Utiliser un tel modèle pour exclure automatiquement certains livreurs (par ex. les livreurs à vélo, les nouveaux livreurs ou ceux du Cluster 2) créerait une **boucle de rétroaction injuste** réduisant leurs revenus et bloquant leur progression. Le modèle doit servir uniquement d'**aide à l'ordonnancement** avec maintien d'un quota d'opportunités équitable, et sans sanction disciplinaire automatique en cas d'alerte `ignore`.

---

## 7. Conclusion et recommandations

Ce projet a permis de construire de bout en bout un pipeline complet d'apprentissage automatique sans fuite d'information, validé par `GroupKFold` sur `rider_id` et testé une unique fois sur 120 livreurs inédits. Le modèle `RandomForest` réglé obtient un **F1 macro de 0,5519** sur le jeu de test (contre **0,2130** pour le `DummyClassifier`), tout en offrant une interprétabilité claire et un déploiement prêt à l'emploi via `joblib` et Streamlit.

**Recommandations opérationnelles au commanditaire :**
1. **Ciblage géographique strict :** Prioriser les livreurs situés à **moins de 4 km** du retrait et opérant dans leur **`zone_base`** (77,97 % d'acceptation).
2. **Tarification incitative dynamique :** Déclencher une prime météo / distance d'approche dès que `pluie = oui` (où le refus passe à 50,5 %) ou `distance_livreur_retrait_km > 6 km`.
3. **Réattribution rapide face au risque `ignore` :** Réduire le délai d'expiration de l'offre lorsque `commandes_livreur_jour` est élevé ou que le score `P(ignore)` est important afin de basculer plus vite vers un second livreur.

---

## Annexes

### Annexe A · Fiche de cadrage
Voir [fiche_de_cadrage.md](file:///c:/Users/HP/Documents/Projet_ML_Reponse_Livreurs/03_Rapport/fiche_de_cadrage.md).

### Annexe B · Fiche de contribution (à signer par les trois membres)

| Membre | Rôle | Tâches réalisées | Part du travail (%) | Signature |
| :--- | :--- | :--- | :---: | :--- |
| **Mame Diarra Dramé** | Responsable données | Audit et jointure `Commandes.csv` + `Riders.csv`, exploration (4 figures), nettoyage, `ColumnTransformer` et prévention des fuites (`GroupShuffleSplit`). | 33,3 % | |
| **Mouhamed Sow** | Responsable modélisation | `DummyClassifier`, comparaison de 5 familles en `GroupKFold`, réglage `GridSearchCV`, `KMeans` et `IsolationForest`, reproductibilité et export `joblib`. | 33,3 % | |
| **Ernest Urbain Diatta** | Responsable évaluation et communication | Évaluation finale sur test, matrice de confusion et log-loss, `permutation_importance`, analyse des erreurs et éthique, rédaction du rapport, des diapositives et de l'app Streamlit. | 33,4 % | |

*Les trois parts totalisent 100 %. Chaque membre a relu, exécuté et compris l'ensemble du carnet.*

### Annexe C · Déclaration d'usage de l'IA générative
- **Outil utilisé :** Assistant IA Antigravity (Google DeepMind).
- **Usage déclaré :** Aide à la structuration du carnet Python (`scikit-learn` / `Pipeline` / `GroupKFold`), débogage de l'environnement d'exécution local, mise en forme des graphiques `matplotlib`/`seaborn`, relecture méthodologique (prévention des fuites) et aide à la structuration du rapport, des diapositives et de l'application Streamlit.
- **Exemples de requêtes :**
  - *« Aide-moi à réaliser le projet Sujet 8 avec un découpage sans fuite sur `rider_id` et un `Pipeline` scikit-learn complet. »*
  - *« Explique simplement ce que fait chaque cellule du carnet pour préparer la soutenance orale. »*
- **Vérification humaine :** Tous les chiffres, tableaux, graphiques et sorties ont été exécutés et vérifiés directement sur les données `Commandes.csv` et `Riders.csv` dans le carnet [Sujet8_Reponse_Livreurs.ipynb](file:///c:/Users/HP/Documents/Projet_ML_Reponse_Livreurs/02_Notebooks/Sujet8_Reponse_Livreurs.ipynb).

### Annexe D · Sources
- Énoncé du projet : *Projet de fin de module – Apprentissage automatique*, Université Assane Seck de Ziguinchor, Master 2 (2025–2026).
- Documentation des données : *Réponse des livreurs à Dakar : description des données* (`Commandes.csv`, `Riders.csv`), inspirée du défi Zindi *InDabaX Sénégal 2021* (Sendy Delivery Rider Response Challenge).
- Documentation officielle `scikit-learn` (v1.10.0) : `Pipeline`, `ColumnTransformer`, `GroupShuffleSplit`, `GroupKFold`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `KMeans`, `IsolationForest`, `permutation_importance`.
