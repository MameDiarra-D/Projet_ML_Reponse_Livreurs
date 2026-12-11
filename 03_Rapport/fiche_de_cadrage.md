# Annexe 1 · Fiche de cadrage (à envoyer 24 h après le lancement)

- **Groupe n°** : *[À compléter]*
- **Code du sujet** : **Sujet 8** – Prévoir la réponse des livreurs à une commande
- **Membres et rôles** :
  1. **Mame Diarra Dramé** *(rôle : Responsable des données — téléchargement et documentation des données, exploration, nettoyage, Pipeline de préparation, prévention des fuites)*
  2. **Mouhamed Sow** *(rôle : Responsable de la modélisation — choix et entraînement des modèles, validation croisée, réglage des hyperparamètres, ensembles, reproductibilité du carnet)*
  3. **Ernest Urbain Diatta** *(rôle : Responsable de l'évaluation et de la communication — protocole d'évaluation, métriques, analyse des erreurs et interprétation, calendrier, coordination rapport/diapositives)*

> *Note : conformément au cahier des charges, chaque membre code, rédige et doit être capable d'expliquer l'ensemble du projet lors de la soutenance.*

---

### Question métier (1 phrase)
Prédire si un livreur à moto va accepter, refuser ou ignorer une proposition de commande afin d'envoyer directement les courses aux bons livreurs et réduire le temps d'attente des clients.

### Question d'apprentissage (variable cible, type de tâche)
Classification multiclasse supervisée consistant à prédire la variable cible `reponse` à 3 classes (`accepte`, `refuse`, `ignore`) à partir des données d'envoi (`Commandes.csv`) jointes aux caractéristiques des livreurs (`Riders.csv` via `rider_id`), avec un découpage apprentissage/test groupé par livreur (`GroupShuffleSplit` / `GroupKFold` sur `rider_id`) pour évaluer la généralisation à de nouveaux livreurs sans fuite d'information liée au profil individuel.

### Métrique principale et justification
**F1 macro** (complétée par la matrice de confusion 3 × 3 et la log-loss sur les probabilités prédites).  
La classe `ignore` étant minoritaire (15,2 % contre 46,4 % pour `accepte` et 38,4 % pour `refuse`), l'exactitude globale masquerait une mauvaise détection des commandes ignorées. Le F1 macro accorde le même poids à chacune des 3 classes et oblige le modèle à bien distinguer `accepte`, `refuse` et `ignore`.

### Taille des données, déséquilibre, valeurs manquantes (premiers constats)
- **`Commandes.csv`** : **26 000 lignes × 14 colonnes** (`order_id` unique de `C000001` à `C026000`, `rider_id` de `L0001` à `L0600`, aucun doublon).
- **`Riders.csv`** : **600 lignes × 7 colonnes** (`rider_id` unique de `L0001` à `L0600`, couverture à **100 %** lors de la jointure sur `rider_id`, aucun doublon).
- **Déséquilibre de la cible `reponse`** :
  - `accepte` : **12 064** (46,40 %)
  - `refuse` : **9 984** (38,40 %)
  - `ignore` : **3 952** (15,20 %)
- **Valeurs manquantes** :
  - `Commandes.csv` : `distance_livreur_retrait_km` (790 soit 3,04 %), `mode_paiement` (491 soit 1,89 %), `pluie` (1 296 soit 4,98 %).
  - `Riders.csv` : `note_moyenne` (23 soit 3,83 %).
- **Points de vigilance identifiés** : retirer `order_id` et `rider_id` des variables explicatives numériques ; vérifier la pertinence métier d'un découpage groupé par `rider_id` (puisque `order_id` est unique par ligne dans ce jeu adapté à Dakar, tandis qu'un même livreur apparaît en moyenne ~43 fois) ; vérifier l'absence de fuite liée aux statistiques globales des livreurs (`nb_commandes_total`, `note_moyenne`, `nb_avis`).

### Difficultés ou questions pour l'enseignant
- Confirmer que, dans ce jeu adapté à Dakar où `order_id` est unique par ligne (une commande proposée à un livreur) et où les distances `distance_livreur_retrait_km` et `distance_livraison_km` sont déjà fournies, le découpage groupé pertinent doit bien se faire sur `rider_id` (ou en comparaison avec un découpage stratifié classique), et que les quartiers de Dakar remplacent la formule de Haversine sur coordonnées GPS.
