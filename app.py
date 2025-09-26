import streamlit as st
import pandas as pd
import joblib

# 1️⃣ Charger le modèle
model = joblib.load("models/lgbm_model.joblib")

st.title("💳 Financial Inclusion Prediction")

# 2️⃣ Charger le dataset pour connaître les colonnes
df = pd.read_csv("data/financial_inclusion.csv")
feature_cols = [col for col in df.columns if col != "bank_account"]  # colonne cible

# 3️⃣ Créer les champs de saisie
user_input = {}
for col in feature_cols:
    if df[col].dtype == 'object':
        user_input[col] = st.text_input(col, value=str(df[col].mode()[0]))
    else:
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        default_val = float(df[col].mean())
        user_input[col] = st.number_input(col, min_value=min_val, max_value=max_val, value=default_val)

# 4️⃣ Bouton de prédiction
if st.button("Prédire l'inclusion financière"):
    input_df = pd.DataFrame([user_input])

    for col in input_df.select_dtypes(include=['object']).columns:
        input_df[col] = input_df[col].astype(str)

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success("✅ Cette personne a ou est susceptible d’avoir un compte bancaire")
    else:
        st.error("❌ Cette personne n’a pas de compte bancaire")
