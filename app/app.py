"""Application Streamlit (Bonus déploiement - Sujet 8).

Charge le Pipeline complet sauvegardé avec joblib sans rien réentraîner.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Prédiction Réponse Livreurs – Dakar",
    page_icon="🛵",
    layout="centered",
)

QUARTIERS = [
    "Almadies",
    "Grand Yoff",
    "Guédiawaye",
    "Keur Massar",
    "Médina",
    "Mermoz",
    "Ouakam",
    "Parcelles Assainies",
    "Pikine",
    "Plateau",
    "Rufisque",
    "Sacré-Cœur",
]
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MODES_PAIEMENT = ["espèces", "Wave", "Orange Money", "carte"]
VEHICULES = ["moto", "scooter", "voiture", "vélo"]


def construire_variables_metier(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Construit exactement les mêmes variables métier que le carnet Colab."""
    out = dataframe.drop(columns=["order_id", "rider_id", "reponse"], errors="ignore").copy()
    out["montant_par_km"] = out["montant_fcfa"] / out["distance_livraison_km"].clip(lower=0.5)
    out["meme_zone_retrait_base"] = (out["zone_retrait"] == out["zone_base"]).astype(int)
    out["meme_zone_course"] = (out["zone_retrait"] == out["zone_livraison"]).astype(int)
    out["ratio_avis"] = out["nb_avis"] / out["nb_commandes_total"].clip(lower=1)
    out["heure_sin"] = np.sin(2 * np.pi * out["heure_envoi"] / 24.0)
    out["heure_cos"] = np.cos(2 * np.pi * out["heure_envoi"] / 24.0)
    out["est_weekend"] = out["jour_semaine"].isin(["samedi", "dimanche"]).astype(int)
    return out


@st.cache_resource
def load_model():
    """Charge le Pipeline joblib depuis app/ ou 06_Modeles/."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "modele_reponse_livreur.joblib",
        here.parent / "06_Modeles" / "modele_reponse_livreur.joblib",
    ]
    for path in candidates:
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError("Fichier modele_reponse_livreur.joblib introuvable.")


pipeline = load_model()

st.title("Prévision de la réponse d'un livreur (Dakar)")
st.markdown(
    "Cet outil estime si un livreur partenaire va **accepter**, **refuser** ou **ignorer** "
    "une proposition de commande à Dakar à partir du **Pipeline Random Forest** entraîné "
    "dans le carnet (`F1 macro test = 0,5519` contre `0,2130` pour le modèle de référence)."
)

with st.form("formulaire_commande"):
    st.subheader("1. Caractéristiques de la commande")
    col1, col2 = st.columns(2)
    with col1:
        heure_envoi = st.slider("Heure d'envoi", min_value=6, max_value=23, value=13)
        jour_semaine = st.selectbox("Jour de la semaine", JOURS, index=1)
        zone_retrait = st.selectbox("Quartier de retrait", QUARTIERS, index=0)
        zone_livraison = st.selectbox("Quartier de livraison", QUARTIERS, index=7)
        type_client = st.selectbox("Type de client", ["particulier", "entreprise"])
        mode_paiement = st.selectbox("Mode de paiement", MODES_PAIEMENT, index=1)
    with col2:
        distance_livreur_retrait_km = st.number_input(
            "Distance livreur → retrait (km)", min_value=0.0, max_value=30.0, value=5.3, step=0.1
        )
        distance_livraison_km = st.number_input(
            "Distance retrait → livraison (km)", min_value=0.0, max_value=45.0, value=4.3, step=0.1
        )
        montant_fcfa = st.number_input(
            "Montant proposé (FCFA)", min_value=500, max_value=15000, value=1750, step=50
        )
        pluie = st.selectbox("Pluie au moment de l'envoi", ["non", "oui"], index=0)
        commandes_livreur_jour = st.slider(
            "Commandes déjà reçues par le livreur ce jour", min_value=0, max_value=15, value=5
        )

    st.subheader("2. Profil du livreur")
    col3, col4 = st.columns(2)
    with col3:
        type_vehicule = st.selectbox("Type de véhicule", VEHICULES, index=0)
        zone_base = st.selectbox("Zone habituelle (zone_base)", QUARTIERS, index=2)
        anciennete_jours = st.number_input(
            "Ancienneté (jours)", min_value=1, max_value=2000, value=114, step=1
        )
    with col4:
        nb_commandes_total = st.number_input(
            "Nombre total de commandes livrées", min_value=1, max_value=10000, value=156, step=1
        )
        note_moyenne = st.slider(
            "Note moyenne (/ 5)", min_value=1.0, max_value=5.0, value=3.88, step=0.01
        )
        nb_avis = st.number_input(
            "Nombre d'avis reçus", min_value=0, max_value=3000, value=41, step=1
        )

    submitted = st.form_submit_button("Prédire la réponse du livreur")

if submitted:
    row = pd.DataFrame([{
        "heure_envoi": heure_envoi,
        "jour_semaine": jour_semaine,
        "zone_retrait": zone_retrait,
        "zone_livraison": zone_livraison,
        "distance_livreur_retrait_km": distance_livreur_retrait_km,
        "distance_livraison_km": distance_livraison_km,
        "type_client": type_client,
        "montant_fcfa": montant_fcfa,
        "mode_paiement": mode_paiement,
        "pluie": pluie,
        "commandes_livreur_jour": commandes_livreur_jour,
        "anciennete_jours": anciennete_jours,
        "nb_commandes_total": nb_commandes_total,
        "note_moyenne": note_moyenne,
        "nb_avis": nb_avis,
        "type_vehicule": type_vehicule,
        "zone_base": zone_base,
    }])
    features = construire_variables_metier(row)
    prediction = pipeline.predict(features)[0]
    probas = pipeline.predict_proba(features)[0]
    proba_dict = dict(zip(pipeline.classes_, probas))

    st.success(f"Réponse prédite : **{prediction.upper()}**")

    st.write("**Probabilités estimées par classe :**")
    proba_df = pd.DataFrame({
        "Classe": ["accepte", "refuse", "ignore"],
        "Probabilité (%)": [round(100 * proba_dict.get(c, 0.0), 2) for c in ["accepte", "refuse", "ignore"]],
    })
    st.bar_chart(proba_df.set_index("Classe"))
    st.dataframe(proba_df, hide_index=True, use_container_width=True)

    st.info(
        "Interprétation : la distance d'approche (`distance_livreur_retrait_km`), "
        "la correspondance avec la `zone_base` du livreur, la pluie et l'ancienneté "
        "sont les facteurs les plus influents sur cette prédiction."
    )

st.divider()
st.caption(
    "Limites : modèle entraîné sur des données simulées pour Dakar (26 000 commandes, 600 livreurs). "
    "Ne tient pas compte du trafic routier en temps réel ni des coupures réseau. "
    "La classe minoritaire `ignore` (15,2 %) reste la plus difficile à distinguer (`F1 = 0,3076`)."
)
