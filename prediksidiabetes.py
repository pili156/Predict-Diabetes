import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ── 1. Load Dataset ──────────────────────────────────────────
df = pd.read_csv('diabetes.csv')
print('Shape dataset:', df.shape)
print(df.head())

# ── 2. Cek Missing Values ────────────────────────────────────
print('Missing values per kolom:')
print(df.isnull().sum())

# ── 3. Pisahkan Fitur dan Label ──────────────────────────────
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# ── 4. Scaling Fitur ─────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 5. Split Train-Test ──────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

# ── 6. Training Model ────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ── 7. Evaluasi Model ────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'Akurasi Model: {acc:.4f} ({acc*100:.2f}%)')
print(classification_report(y_test, y_pred,
      target_names=['Tidak Diabetes','Diabetes']))

# ── 8. Simpan Model & Scaler ─────────────────────────────────
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print('✅ model.pkl dan scaler.pkl berhasil disimpan!')
