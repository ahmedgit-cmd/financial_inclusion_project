import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from lightgbm import LGBMClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# 1️⃣ Charger le dataset
df = pd.read_csv("data/financial_inclusion.csv")

# 2️⃣ Explorer les données
print("Informations générales :")
print(df.info())
print("\nStatistiques :")
print(df.describe())
print("\nValeurs manquantes :")
print(df.isna().sum())

# 3️⃣ Prétraitement
num_cols = df.select_dtypes(include=['float', 'int']).columns
cat_cols = df.select_dtypes(include=['object']).columns

# Remplir les valeurs manquantes
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Supprimer les doublons
df.drop_duplicates(inplace=True)

# Gérer les outliers (optionnel)
for col in num_cols:
    Q1 = df[col].quantile(0.01)
    Q99 = df[col].quantile(0.99)
    df[col] = df[col].clip(Q1, Q99)

# Encoder les colonnes catégorielles
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

# 4️⃣ Séparer X et y
X = df.drop("bank_account", axis=1)  # Remplacer par le nom exact de la colonne cible
y = df["bank_account"]

# 5️⃣ Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Entraîner le modèle
model = LGBMClassifier()
model.fit(X_train, y_train)

# 7️⃣ Évaluer le modèle
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# 8️⃣ Sauvegarder le modèle
joblib.dump(model, "models/lgbm_model.joblib")
print("✅ Modèle sauvegardé dans models/lgbm_model.joblib")
