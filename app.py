# ============================================
# 🌸 IRIS ML PRO - VERSION AVANCÉE (Branche 1)
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Configuration de la page
st.set_page_config(page_title="🌸 Iris ML Pro", layout="wide", page_icon="🌺")

# 2. Titre et Introduction
st.title("🌺 Iris ML Pro - Analyse Avancée")
st.markdown("### Une application de Machine Learning interactive et visuelle")
st.write("---")

# 3. Chargement et préparation des données
iris = datasets.load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
noms_fleurs = iris.target_names

# Création d'un beau DataFrame
df = X.copy()
df["Fleur"] = y
df["Fleur"] = df["Fleur"].map({0: "Setosa", 1: "Versicolor", 2: "Virginica"})

# 4. Onglets pour organiser l'application
tab1, tab2, tab3 = st.tabs(["📊 Exploration", "🧠 Modèles & IA", "🔍 Prédiction"])

# ================= ONGLET 1 : EXPLORATION =================
with tab1:
    st.subheader("🔍 Visualisation interactive des données")
    st.write("Passe ta souris sur les points pour voir les détails !")

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.scatter(df, x="petal length (cm)", y="petal width (cm)",
                          color="Fleur", title="Pétales (Longueur vs Largeur)",
                          hover_data=["sepal length (cm)", "sepal width (cm)"])
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.scatter(df, x="sepal length (cm)", y="sepal width (cm)",
                          color="Fleur", title="Sépales (Longueur vs Largeur)",
                          hover_data=["petal length (cm)", "petal width (cm)"])
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("📋 Aperçu du dataset")
    st.dataframe(df.head(10), use_container_width=True)

# ================= ONGLET 2 : MODÈLES =================
with tab2:
    st.sidebar.header("⚙️ Paramètres du modèle")
    model_name = st.sidebar.selectbox("Choisir un algorithme", [
        "Random Forest", "Logistic Regression", "SVM", "Decision Tree"
    ])

    test_size = st.sidebar.slider("Données de test (%)", 10, 40, 20) / 100

    # Division des données
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Dictionnaire des modèles
    modeles = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42)
        # max_depth=3 pour que l'arbre soit lisible
    }

    # Entraînement
    model = modeles[model_name]
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    st.subheader(f"📈 Performance : {model_name}")
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="🎯 Précision", value=f"{accuracy * 100:.1f}%")
    with col2:
        st.metric(label="📏 Taille du test", value=f"{int(test_size * 100)}%")

    # Visualisation spéciale pour l'arbre de décision
    if model_name == "Decision Tree":
        st.subheader("🌳 Comment l'IA réfléchit (Arbre de décision)")
        st.write("Voici les règles exactes que l'ordinateur a apprises !")
        fig_tree, ax_tree = plt.subplots(figsize=(14, 7))
        plot_tree(model, feature_names=iris.feature_names,
                  class_names=iris.target_names, filled=True, rounded=True)
        st.pyplot(fig_tree)

# ================= ONGLET 3 : PRÉDICTION =================
with tab3:
    st.subheader("🔍 Devine le type de fleur")
    st.write("Modifie les curseurs pour voir comment la prédiction change en temps réel.")

    col1, col2 = st.columns(2)
    with col1:
        sl = st.slider("Longueur sépale (cm)", 4.0, 8.0, 5.5, 0.1)
        pl = st.slider("Longueur pétale (cm)", 1.0, 7.0, 4.0, 0.1)
    with col2:
        sw = st.slider("Largeur sépale (cm)", 2.0, 4.5, 3.0, 0.1)
        pw = st.slider("Largeur pétale (cm)", 0.1, 2.5, 1.3, 0.1)

    if st.button("🎯 Lancer la prédiction", use_container_width=True):
        input_data = np.array([[sl, sw, pl, pw]])
        prediction = model.predict(input_data)
        proba = model.predict_proba(input_data)[0]

        st.success(
            f"✨ D'après le modèle **{model_name}**, c'est une fleur : **{noms_fleurs[prediction[0]].upper()}** !")

        st.subheader("📊 Degré de confiance du modèle")
        proba_df = pd.DataFrame({
            "Fleur": noms_fleurs,
            "Probabilité": [round(p * 100, 1) for p in proba]
        })
        fig_bar = px.bar(proba_df, x="Fleur", y="Probabilité", color="Fleur",
                         text="Probabilité", title="Pourcentage de certitude")
        fig_bar.update_traces(texttemplate='%{text}%', textposition='outside')
        st.plotly_chart(fig_bar, use_container_width=True)

# Footer
st.write("---")
st.caption("💡 Branche : branche_1 | Streamlit + Scikit-learn + Plotly")