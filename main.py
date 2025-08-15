import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import pickle
import io
import base64
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
import shap
import lime
from lime.lime_tabular import LimeTabularExplainer
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="PsyAnalyser CIS Hammada Ahmed",
    page_icon="👨‍⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Titre principal
st.title("👨‍⚕️ PsyAnalyser CIS")
st.markdown("---")

# Sidebar pour la navigation
st.sidebar.title("📋 Navigation")
module = st.sidebar.selectbox(
    "Choisissez un module",
    ["🔄 Traitement Texte → Excel", "📊 Visualisation de données", "🤖 Modèles ML & Prédictions"]
)

# ============================================================================
# MODULE 1: TRAITEMENT DE FICHIERS TEXTE
# ============================================================================

if module == "🔄 Traitement Texte → Excel":
    st.header("🔄 Traitement de Fichiers Texte")
    st.markdown("Importez un fichier texte, traitez-le et téléchargez le résultat en Excel")
    
    uploaded_file = st.file_uploader(
        "Choisissez un fichier texte", 
        type=['txt', 'csv'],
        help="Formats supportés: .txt, .csv"
    )
    
    if uploaded_file is not None:
        # Lecture du fichier
        try:
            if uploaded_file.name.endswith('.txt'):
                content = str(uploaded_file.read(), "utf-8")
                st.text_area("Contenu du fichier:", content, height=200)
            else:
                df_input = pd.read_csv(uploaded_file)
                st.dataframe(df_input.head())
                content = df_input.to_string()
        except Exception as e:
            st.error(f"Erreur lors de la lecture du fichier: {e}")
            content = ""
        
        # Options de traitement
        st.subheader("⚙️ Options de traitement")
        col1, col2 = st.columns(2)
        
        with col1:
            traitement_type = st.selectbox(
                "Type de traitement",
                ["Analyse de texte", "Nettoyage", "Statistiques", "Transformation personnalisée"]
            )
        
        with col2:
            options_avancees = st.checkbox("Options avancées")
        
        if st.button("🔄 Traiter le fichier"):
            # Ici vous pouvez intégrer votre code de traitement
            processed_data = process_text_data(content, traitement_type)
            
            st.success("✅ Traitement terminé!")
            st.dataframe(processed_data)
            
            # Bouton de téléchargement Excel
            excel_buffer = io.BytesIO()
            processed_data.to_excel(excel_buffer, index=False, engine='openpyxl')
            excel_buffer.seek(0)
            
            st.download_button(
                label="📥 Télécharger en Excel",
                data=excel_buffer,
                file_name="fichier_traite.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

# ============================================================================
# MODULE 2: VISUALISATION DE DONNÉES
# ============================================================================

elif module == "📊 Visualisation de données":
    st.header("📊 Visualisation de Données")
    st.markdown("Importez vos fichiers Excel et créez des visualisations interactives")
    
    uploaded_files = st.file_uploader(
        "Choisissez un ou plusieurs fichiers Excel",
        type=['xlsx', 'xls'],
        accept_multiple_files=True,
        help="Vous pouvez sélectionner plusieurs fichiers"
    )
    
    if uploaded_files:
        # Sélection du fichier si plusieurs
        if len(uploaded_files) > 1:
            selected_file = st.selectbox(
                "Sélectionnez le fichier à analyser",
                [f.name for f in uploaded_files]
            )
            current_file = next(f for f in uploaded_files if f.name == selected_file)
        else:
            current_file = uploaded_files[0]
        
        # Lecture du fichier
        try:
            df = pd.read_excel(current_file)
            st.success(f"✅ Fichier chargé: {current_file.name}")
            
            # Aperçu des données
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Lignes", df.shape[0])
            with col2:
                st.metric("Colonnes", df.shape[1])
            with col3:
                st.metric("Valeurs manquantes", df.isnull().sum().sum())
            
            st.dataframe(df.head())
            
            # Sélection des visualisations
            st.subheader("🎨 Choisissez vos visualisations")
            
            viz_col1, viz_col2 = st.columns(2)
            
            with viz_col1:
                viz_types = st.multiselect(
                    "Types de visualisation",
                    ["Histogramme", "Scatter Plot", "Box Plot", "Heatmap", 
                     "Bar Chart", "Line Chart", "Pie Chart", "Violin Plot"]
                )
            
            with viz_col2:
                columns = df.select_dtypes(include=[np.number]).columns.tolist()
                selected_columns = st.multiselect(
                    "Colonnes à analyser",
                    df.columns.tolist(),
                    default=columns[:3] if len(columns) >= 3 else columns
                )
            
            # Génération des visualisations
            if viz_types and selected_columns:
                create_visualizations(df, viz_types, selected_columns)
                
        except Exception as e:
            st.error(f"Erreur lors du chargement du fichier: {e}")

# ============================================================================
# MODULE 3: MODÈLES ML ET PRÉDICTIONS
# ============================================================================

elif module == "🤖 Modèles ML & Prédictions":
    st.header("🤖 Modèles de Machine Learning")
    st.markdown("Intégrez vos modèles pré-entraînés et obtenez des prédictions avec interprétation")
    
    # Sidebar pour les options ML
    st.sidebar.subheader("🔧 Configuration ML")
    
    # Option pour charger un modèle pré-entraîné
    model_option = st.sidebar.radio(
        "Source du modèle",
        ["Modèle de démonstration", "Charger un modèle (.pkl/.joblib)"]
    )
    
    model = None
    
    if model_option == "Charger un modèle (.pkl/.joblib)":
        model_file = st.sidebar.file_uploader(
            "Chargez votre modèle",
            type=['pkl', 'joblib']
        )
        if model_file:
            try:
                model = joblib.load(model_file)
                st.sidebar.success("✅ Modèle chargé!")
            except:
                try:
                    model = pickle.load(model_file)
                    st.sidebar.success("✅ Modèle chargé!")
                except Exception as e:
                    st.sidebar.error(f"Erreur: {e}")
    
    # Chargement des données pour prédiction
    data_file = st.file_uploader(
        "Chargez vos données pour prédiction",
        type=['csv', 'xlsx']
    )
    
    if data_file:
        try:
            if data_file.name.endswith('.csv'):
                df_pred = pd.read_csv(data_file)
            else:
                df_pred = pd.read_excel(data_file)
            
            st.success("✅ Données chargées!")
            st.dataframe(df_pred.head())
            
            # Création d'un modèle de démonstration si nécessaire
            if model_option == "Modèle de démonstration" and model is None:
                st.info("🔄 Création d'un modèle de démonstration...")
                model, feature_columns = create_demo_model(df_pred)
            
            if model is not None:
                # Interface de prédiction
                st.subheader("🎯 Prédictions")
                
                # Sélection des features
                if 'feature_columns' in locals():
                    features = feature_columns
                else:
                    features = st.multiselect(
                        "Sélectionnez les colonnes features",
                        df_pred.select_dtypes(include=[np.number]).columns.tolist()
                    )
                
                if features:
                    # Prédictions
                    X_pred = df_pred[features].fillna(0)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if st.button("🚀 Faire les prédictions"):
                            predictions = model.predict(X_pred)
                            
                            # Affichage des résultats
                            results_df = df_pred.copy()
                            results_df['Prédiction'] = predictions
                            
                            st.dataframe(results_df)
                            
                            # Métriques
                            st.subheader("📈 Statistiques des prédictions")
                            if hasattr(model, 'predict_proba'):
                                # Classification
                                probas = model.predict_proba(X_pred)
                                st.write(f"Classes prédites: {np.unique(predictions)}")
                                
                                # Distribution des prédictions
                                fig_dist = px.histogram(
                                    x=predictions,
                                    title="Distribution des prédictions"
                                )
                                st.plotly_chart(fig_dist)
                            else:
                                # Régression
                                st.write(f"Moyenne des prédictions: {np.mean(predictions):.2f}")
                                st.write(f"Écart-type: {np.std(predictions):.2f}")
                                
                                # Distribution des prédictions
                                fig_dist = px.histogram(
                                    x=predictions,
                                    title="Distribution des prédictions"
                                )
                                st.plotly_chart(fig_dist)
                    
                    with col2:
                        if st.button("🔍 Interprétation du modèle"):
                            create_model_interpretation(model, X_pred, features)
            
        except Exception as e:
            st.error(f"Erreur: {e}")

# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def process_text_data(content, traitement_type):
    """Fonction pour traiter les données texte selon le type choisi"""
    
    if traitement_type == "Analyse de texte":
        # Analyse basique du texte
        lines = content.split('\n')
        words = content.split()
        
        data = {
            'Métrique': ['Nombre de lignes', 'Nombre de mots', 'Nombre de caractères', 'Mots uniques'],
            'Valeur': [len(lines), len(words), len(content), len(set(words))]
        }
        
    elif traitement_type == "Nettoyage":
        # Nettoyage du texte
        lines = [line.strip() for line in content.split('\n') if line.strip()]
        words = content.lower().split()
        
        data = {
            'Ligne': range(1, len(lines) + 1),
            'Contenu_nettoyé': lines
        }
        
    elif traitement_type == "Statistiques":
        # Statistiques sur le texte
        lines = content.split('\n')
        line_lengths = [len(line) for line in lines]
        
        data = {
            'Statistique': ['Longueur moyenne des lignes', 'Ligne la plus longue', 'Ligne la plus courte'],
            'Valeur': [np.mean(line_lengths), max(line_lengths), min(line_lengths) if line_lengths else 0]
        }
    
    else:  # Transformation personnalisée
        # Exemple de transformation
        words = content.split()
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # Top 10 des mots les plus fréquents
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
        
        data = {
            'Mot': [item[0] for item in sorted_words],
            'Fréquence': [item[1] for item in sorted_words]
        }
    
    return pd.DataFrame(data)

def create_visualizations(df, viz_types, selected_columns):
    """Créer les visualisations demandées"""
    
    for viz_type in viz_types:
        st.subheader(f"📊 {viz_type}")
        
        if viz_type == "Histogramme":
            for col in selected_columns:
                if df[col].dtype in ['int64', 'float64']:
                    fig = px.histogram(df, x=col, title=f"Histogramme de {col}")
                    st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Scatter Plot":
            if len(selected_columns) >= 2:
                fig = px.scatter(df, x=selected_columns[0], y=selected_columns[1], 
                               title=f"Scatter Plot: {selected_columns[0]} vs {selected_columns[1]}")
                st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Box Plot":
            for col in selected_columns:
                if df[col].dtype in ['int64', 'float64']:
                    fig = px.box(df, y=col, title=f"Box Plot de {col}")
                    st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Heatmap":
            numeric_cols = [col for col in selected_columns if df[col].dtype in ['int64', 'float64']]
            if len(numeric_cols) >= 2:
                corr_matrix = df[numeric_cols].corr()
                fig = px.imshow(corr_matrix, text_auto=True, title="Matrice de corrélation")
                st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Bar Chart":
            for col in selected_columns:
                if df[col].dtype == 'object':
                    value_counts = df[col].value_counts().head(10)
                    fig = px.bar(x=value_counts.index, y=value_counts.values, 
                               title=f"Bar Chart de {col}")
                    st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Line Chart":
            for col in selected_columns:
                if df[col].dtype in ['int64', 'float64']:
                    fig = px.line(df, y=col, title=f"Line Chart de {col}")
                    st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Pie Chart":
            for col in selected_columns:
                if df[col].dtype == 'object':
                    value_counts = df[col].value_counts().head(8)
                    fig = px.pie(values=value_counts.values, names=value_counts.index, 
                               title=f"Pie Chart de {col}")
                    st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Violin Plot":
            for col in selected_columns:
                if df[col].dtype in ['int64', 'float64']:
                    fig = px.violin(df, y=col, title=f"Violin Plot de {col}")
                    st.plotly_chart(fig, use_container_width=True)

def create_demo_model(df):
    """Créer un modèle de démonstration"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) >= 2:
        # Prendre les premières colonnes numériques comme features et target
        feature_columns = numeric_cols[:-1]
        target_column = numeric_cols[-1]
        
        X = df[feature_columns].fillna(0)
        y = df[target_column].fillna(0)
        
        # Décider si c'est un problème de classification ou régression
        if len(y.unique()) <= 10 and y.dtype in ['int64', 'object']:
            # Classification
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            # Régression
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        
        # Entraînement
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(X_train, y_train)
        
        return model, feature_columns
    
    return None, []

def create_model_interpretation(model, X, features):
    """Créer l'interprétation du modèle"""
    
    try:
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'Feature': features,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig = px.bar(importance_df, x='Importance', y='Feature', 
                        orientation='h', title="Importance des Features")
            st.plotly_chart(fig, use_container_width=True)
        
        # SHAP values (si possible)
        if len(X) <= 1000:  # Limiter pour les performances
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X.iloc[:100])  # Premier 100 échantillons
                
                st.subheader("🔍 Analyse SHAP")
                
                # Summary plot
                fig, ax = plt.subplots()
                if isinstance(shap_values, list):  # Classification multi-classe
                    shap.summary_plot(shap_values[0], X.iloc[:100], feature_names=features, 
                                    show=False, ax=ax)
                else:
                    shap.summary_plot(shap_values, X.iloc[:100], feature_names=features, 
                                    show=False, ax=ax)
                st.pyplot(fig)
                
            except Exception as e:
                st.info("SHAP non disponible pour ce modèle")
        
    except Exception as e:
        st.error(f"Erreur lors de l'interprétation: {e}")

# Footer
st.markdown("---")
st.markdown("### 🚀 Application créée avec Streamlit")
st.markdown("Modules: Traitement Texte | Visualisation | Machine Learning")
