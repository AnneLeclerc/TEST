# ============================================
# 🌸 APPLICATION MACHINE LEARNING AVEC STREAMLIT
# Prédiction du type de fleur Iris
# ============================================

# 1️⃣ Importation des bibliothèques
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 2️⃣ Configuration de la page
st.set_page_config(page_title="🌸 Iris ML App", layout="wide")

# 3️⃣ Titre de l'application
st.title("🌸 Prédicteur de fleurs Iris")
st.markdown("### Une application de Machine Learning qui devine le type de fleur !")
st.write("---")

# 4️⃣ Chargement du dataset Iris
iris = datasets.load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
noms_fleurs = iris.target_names

# 5️⃣ Sidebar : paramètres du modèle
st.sidebar.header("⚙️ Paramètres du modèle")
n_estimators = st.sidebar.slider("Nombre d'arbres (forêt)", 10, 200, 100)
max_depth = st.sidebar.slider("Profondeur max des arbres", 1, 20, 5)
test_size = st.sidebar.slider("Taille du test (%)", 10, 50, 20) / 100

# 6️⃣ Entraînement du modèle
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

model = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=max_depth,
    random_state=42
)
model.fit(X_train, y_train)

# Prédictions et précision
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# 7️⃣ Affichage des résultats du modèle
st.subheader("📊 Performance du modèle")
col1, col2 = st.columns(2)

with col1:
    st.metric(label="Précision du modèle", value=f"{accuracy*100:.2f}%")

with col2:
    st.metric(label="Nombre d'arbres", value=n_estimators)

# 8️⃣ Sidebar : saisie des mesures pour la prédiction
st.sidebar.write("---")
st.sidebar.header("🔍 Tes mesures de fleur")

longueur_sepale = st.sidebar.slider("Longueur du sépale (cm)", 4.0, 8.0, 5.5, 0.1)
largeur_sepale = st.sidebar.slider("Largeur du sépale (cm)", 2.0, 4.5, 3.0, 0.1)
longueur_petale = st.sidebar.slider("Longueur du pétale (cm)", 1.0, 7.0, 4.0, 0.1)
largeur_petale = st.sidebar.slider("Largeur du pétale (cm)", 0.1, 2.5, 1.3, 0.1)

# 9️⃣ Bouton de prédiction
if st.sidebar.button("🎯 Prédire le type de fleur"):
    # Création des données d'entrée
    input_data = np.array([[longueur_sepale, largeur_sepale, longueur_petale, largeur_petale]])
    prediction = model.predict(input_data)
    proba = model.predict_proba(input_data)[0]

    # Affichage du résultat
    st.success(f"🌺 C'est une fleur de type : **{noms_fleurs[prediction[0]].upper()}** !")

    # Probabilités
    st.subheader("📈 Probabilités pour chaque type")
    proba_df = pd.DataFrame({
        "Type de fleur": noms_fleurs,
        "Probabilité (%)": [p * 100 for p in proba]
    })
    st.bar_chart(proba_df.set_index("Type de fleur"))

# 🔟 Visualisation des données
st.write("---")
st.subheader("📉 Visualisation du dataset")

tab1, tab2 = st.tabs(["📋 Données brutes", "📊 Graphique"])

with tab1:
    st.dataframe(X.head(10))
    st.write(f"**Total de fleurs :** {len(X)}")

with tab2:
    fig, ax = plt.subplots()
    scatter = ax.scatter(
        X["petal length (cm)"],
        X["petal width (cm)"],
        c=y,
        cmap="viridis",
        alpha=0.7
    )
    ax.set_xlabel("Longueur du pétale (cm)")
    ax.set_ylabel("Largeur du pétale (cm)")
    ax.set_title("Répartition des fleurs Iris")
    plt.colorbar(scatter, label="Type de fleur")
    st.pyplot(fig)

# 1️⃣1️⃣ Footer
st.write("---")
st.caption("💡 Créé avec Streamlit + Scikit-learn | Projet Machine Learning")