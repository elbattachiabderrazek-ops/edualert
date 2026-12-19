from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="EduAlert", page_icon="🎓", layout="wide")
DOSSIER = Path(__file__).parent

@st.cache_resource
def charger():
    modele = joblib.load(DOSSIER / "modele_edualert.joblib")
    resultats = joblib.load(DOSSIER / "resultats_edualert.joblib")
    return modele, resultats

modele, res = charger()
pipe = modele["pipeline"]
SEUIL = modele["seuil"]
COLONNES = modele["colonnes"]
DEFAUTS = modele["defauts"]

FILIERES = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
    8014: "Social Service (soir)", 9003: "Agronomy", 9070: "Communication Design",
    9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
    9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication", 9853: "Basic Education",
    9991: "Management (soir)",
}
ETATS_CIVILS = {1: "Célibataire", 2: "Marié(e)", 3: "Veuf / veuve",
                4: "Divorcé(e)", 5: "Union libre", 6: "Séparé(e) légalement"}
OUI_NON = {"Oui": 1, "Non": 0}


def niveau(p):
    """Niveau de risque pédagogique à partir de la probabilité."""
    if p >= SEUIL:
        return "ÉLEVÉ"
    if p >= SEUIL / 2:
        return "MODÉRÉ"
    return "FAIBLE"

JOLIS = {
    "bin__Tuition fees up to date": "Frais de scolarité à jour",
    "bin__Scholarship holder": "Boursier",
    "bin__Debtor": "Débiteur",
    "num__Age at enrollment": "Âge à l'inscription",
    "num__Admission grade": "Note d'admission",
    "num__Curricular units 1st sem (approved)": "Unités validées S1",
    "num__Curricular units 1st sem (enrolled)": "Unités inscrites S1",
    "num__Curricular units 1st sem (grade)": "Note moyenne S1",
    "num__Curricular units 1st sem (evaluations)": "Évaluations S1",
    "num__Curricular units 2nd sem (approved)": "Unités validées S2",
    "num__Curricular units 2nd sem (enrolled)": "Unités inscrites S2",
    "num__Curricular units 2nd sem (grade)": "Note moyenne S2",
    "num__Curricular units 2nd sem (evaluations)": "Évaluations S2",
    "num__Unemployment rate": "Taux de chômage",
}

def joli(nom):
    """Nom lisible d'une colonne issue du prétraitement."""
    if nom in JOLIS:
        return JOLIS[nom]
    reste = nom.split("__", 1)[1]
    if reste.startswith("Course_"):
        try:
            return "Filière : " + FILIERES[int(reste.split("_")[1])]
        except (ValueError, KeyError):
            return reste
    return reste.replace("_", " : ", 1)

def contributions(ligne):
    """Contribution de chaque colonne au score de l'étudiant (coefficient x valeur)."""
    prep = pipe.named_steps["prep"]
    lr = pipe.named_steps["model"]
    x = prep.transform(ligne)[0]
    return pd.Series(x * lr.coef_[0], index=prep.get_feature_names_out())

st.title("🎓 EduAlert : alerte précoce du décrochage étudiant")
st.caption("Mini-projet d'Intelligence Artificielle | Régression logistique | "
           "Données : UCI, Predict Students' Dropout and Academic Success")

tn, fp, fn, tp = (res["matrice"][k] for k in ("tn", "fp", "fn", "tp"))
auc = res["tableau"].loc["Régression logistique", "AUC (test)"]
st.sidebar.header("Modèle retenu")
st.sidebar.write("Régression logistique")
st.sidebar.metric("AUC (test)", f"{auc:.3f}")
st.sidebar.metric("Seuil d'alerte", f"{SEUIL:.0%}")
st.sidebar.metric("Rappel (abandons détectés)", f"{tp / (tp + fn):.1%}")
st.sidebar.metric("Précision (alertes justifiées)", f"{tp / (tp + fp):.1%}")

onglet_pred, onglet_data, onglet_modeles, onglet_info = st.tabs(
    ["🔮 Prédiction", "📊 Données", "🤖 Modèles", "ℹ️ À propos et limites"])

with onglet_pred:
    st.subheader("Évaluer le risque d'abandon d'un étudiant")
    st.write("Renseigne les informations, puis clique sur **Calculer le risque**. "
             "Les variables non demandées prennent une valeur typique "
             "(médiane ou valeur la plus fréquente de l'échantillon d'entraînement).")

    with st.form("formulaire"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Profil**")
            age = st.number_input("Âge à l'inscription", 17, 70, int(DEFAUTS["Age at enrollment"]))
            filiere = st.selectbox("Filière", list(FILIERES), format_func=FILIERES.get,
                                   index=list(FILIERES).index(int(DEFAUTS["Course"])))
            etat = st.selectbox("Situation familiale", list(ETATS_CIVILS),
                                format_func=ETATS_CIVILS.get, index=0)
            adm = st.number_input("Note d'admission (95 à 190)", 95.0, 190.0,
                                  float(DEFAUTS["Admission grade"]), step=1.0)
            st.markdown("**Situation financière**")
            frais = st.selectbox("Frais de scolarité à jour ?", list(OUI_NON), index=0)
            bourse = st.selectbox("Boursier ?", list(OUI_NON), index=1)
            dette = st.selectbox("Débiteur ?", list(OUI_NON), index=1)

        with c2:
            st.markdown("**1er semestre**")
            s1_ins = st.number_input("Unités inscrites (S1)", 0, 26, int(DEFAUTS["Curricular units 1st sem (enrolled)"]))
            s1_eval = st.number_input("Évaluations passées (S1)", 0, 45, int(DEFAUTS["Curricular units 1st sem (evaluations)"]))
            s1_val = st.number_input("Unités validées (S1)", 0, 26, int(DEFAUTS["Curricular units 1st sem (approved)"]))
            s1_note = st.number_input("Note moyenne (S1, sur 20)", 0.0, 20.0,
                                      float(DEFAUTS["Curricular units 1st sem (grade)"]), step=0.5)

        with c3:
            st.markdown("**2e semestre**")
            s2_ins = st.number_input("Unités inscrites (S2)", 0, 23, int(DEFAUTS["Curricular units 2nd sem (enrolled)"]))
            s2_eval = st.number_input("Évaluations passées (S2)", 0, 33, int(DEFAUTS["Curricular units 2nd sem (evaluations)"]))
            s2_val = st.number_input("Unités validées (S2)", 0, 20, int(DEFAUTS["Curricular units 2nd sem (approved)"]))
            s2_note = st.number_input("Note moyenne (S2, sur 20)", 0.0, 20.0,
                                      float(DEFAUTS["Curricular units 2nd sem (grade)"]), step=0.5)

        envoye = st.form_submit_button("Calculer le risque")

    if envoye:
        ligne = dict(DEFAUTS)
        ligne.update({
            "Age at enrollment": age, "Course": filiere, "Marital Status": etat,
            "Admission grade": adm,
            "Tuition fees up to date": OUI_NON[frais],
            "Scholarship holder": OUI_NON[bourse], "Debtor": OUI_NON[dette],
            "Curricular units 1st sem (enrolled)": s1_ins,
            "Curricular units 1st sem (evaluations)": s1_eval,
            "Curricular units 1st sem (approved)": s1_val,
            "Curricular units 1st sem (grade)": s1_note,
            "Curricular units 2nd sem (enrolled)": s2_ins,
            "Curricular units 2nd sem (evaluations)": s2_eval,
            "Curricular units 2nd sem (approved)": s2_val,
            "Curricular units 2nd sem (grade)": s2_note,
        })
        X_new = pd.DataFrame([ligne])[COLONNES]
        p = float(pipe.predict_proba(X_new)[0, 1])
        niv = niveau(p)

        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Probabilité d'abandon", f"{p:.1%}")
        m2.metric("Niveau de risque", niv)
        st.progress(min(p, 1.0))

        if niv == "ÉLEVÉ":
            st.error(f"🚨 Alerte : la probabilité dépasse le seuil de {SEUIL:.0%}. "
                     "Un entretien d'accompagnement est recommandé.")
        elif niv == "MODÉRÉ":
            st.warning("⚠️ Situation à surveiller : le risque est modéré, sans atteindre le seuil d'alerte.")
        else:
            st.success("✅ Risque faible d'après les informations saisies.")

        c = contributions(X_new)
        pos = c[c > 0].nlargest(5)
        neg = c[c < 0].nsmallest(5)
        top = pd.concat([neg, pos]).sort_values()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh([joli(n) for n in top.index], top.values,
                color=["#337ab7" if v < 0 else "#d9534f" for v in top.values])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("← protège de l'abandon | augmente le risque →")
        ax.set_title("Facteurs qui pèsent le plus sur ce résultat")
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("Contribution = coefficient du modèle × valeur de la variable "
                   "(par rapport à un étudiant « médian »). C'est une aide à la lecture, "
                   "pas une explication causale.")

with onglet_data:
    st.subheader("Exploration des données")
    st.write("4 424 étudiants, 36 variables, aucune valeur manquante. "
             "Cible binaire : **Abandon** (1) contre non-abandon (0).")
    fig_dir = DOSSIER / "figures"
    graphiques = [
        ("1_cible.png", "Répartition de la cible"),
        ("2_financier.png", "Taux d'abandon selon la situation financière"),
        ("3_notes.png", "Notes des deux semestres selon le statut"),
        ("4_age.png", "Âge à l'inscription"),
        ("5_unites.png", "Unités validées au 2e semestre"),
        ("6_correlation.png", "Variables les plus corrélées à l'abandon"),
    ]
    for fichier, legende in graphiques:
        st.image(str(fig_dir / fichier), caption=legende)

with onglet_modeles:
    st.subheader("Comparaison des 4 modèles (même découpage 70 % / 30 %)")
    st.dataframe(res["tableau"].sort_values("AUC (test)", ascending=False))

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for nom, (fpr, tpr) in res["roc"].items():
        ax.plot(fpr, tpr, label=f"{nom} (AUC = {res['tableau'].loc[nom, 'AUC (test)']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Hasard (AUC = 0.5)")
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.set_title("Courbes ROC")
    ax.legend(loc="lower right")
    st.pyplot(fig)

    st.markdown(
        "**Modèle retenu : régression logistique.** Son AUC égale celle du Random Forest "
        "et dépasse nettement celle du KNN. Elle a aussi la meilleure AUC en validation "
        "croisée, elle est **interprétable** (un coefficient par variable) et légère à déployer.")

    st.markdown(f"**Matrice de confusion au seuil {SEUIL:.0%} (jeu de test)**")
    st.table(pd.DataFrame([[tn, fp], [fn, tp]],
                          index=["Réel : non-abandon", "Réel : abandon"],
                          columns=["Prédit : non-abandon", "Prédit : abandon"]))
    st.write("Le seuil est abaissé à 35 % (au lieu de 50 %) pour détecter davantage d'abandons : "
             "une fausse alerte coûte un entretien, un abandon manqué coûte un étudiant.")

    coefs = res["coefs"]
    ext = pd.concat([coefs.head(10), coefs.tail(10)])
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.barh([joli(n) for n in ext.index], ext.values,
             color=["#337ab7" if v < 0 else "#d9534f" for v in ext.values])
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_title("Coefficients de la régression logistique (les 20 plus forts)")
    plt.tight_layout()
    st.pyplot(fig2)

with onglet_info:
    st.subheader("À propos")
    st.write("EduAlert estime la probabilité qu'un étudiant abandonne ses études, à partir "
             "de son profil et de ses résultats des deux premiers semestres.")
    st.markdown("""
**Données.** Realinho, V., Vieira Martins, M., Machado, J., Baptista, L. (2021).
*Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5MC89 (licence CC BY 4.0).

**Méthode.** Prétraitement (encodage one-hot, normalisation robuste), découpage 70 % / 30 %
stratifié, comparaison de 4 modèles par AUC, seuil d'alerte choisi par validation croisée.
""")
    st.subheader("Limites")
    st.markdown("""
- **Outil pédagogique** : ne doit pas servir à décider seul du sort d'un étudiant.
- **Alerte après un ou deux semestres**, pas dès l'inscription : les notes pèsent beaucoup.
- **Variables non saisies** : elles prennent une valeur typique, ce qui rend le résultat approximatif.
- **Corrélation n'est pas causalité** : un facteur associé à l'abandon n'en est pas forcément la cause.
- **Variables sensibles** (profession des parents, besoins éducatifs, genre) présentes dans le modèle :
  elles ne doivent servir qu'à proposer un accompagnement, jamais à pénaliser un étudiant.
- **Données d'un seul établissement portugais** : le modèle ne se généralise pas sans réévaluation.
- **Seuil de 35 %** : il privilégie la détection au prix de fausses alertes (environ 1 alerte sur 5).
""")
                            