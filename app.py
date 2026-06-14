import streamlit as st
import pandas as pd
import pickle
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("1. Menyiapkan Data Sheet (Dataset)...")
# Membuat dataset otomatis jika file belum ada
if not os.path.exists('data_kesehatan.csv'):
    print("   -> Membuat file data_kesehatan.csv secara otomatis...")
    np.random.seed(42)
    jumlah_data = 1500
    
    umur = np.random.randint(15, 65, jumlah_data)
    tinggi = np.random.randint(145, 190, jumlah_data) 
    berat = np.random.randint(40, 120, jumlah_data) 
    olahraga = np.random.randint(0, 10, jumlah_data) 
    kalori = np.random.randint(1200, 3500, jumlah_data) 
    
    df_dummy = pd.DataFrame({
        'Umur': umur, 'Tinggi_cm': tinggi, 'Berat_kg': berat, 
        'Olahraga_jam_per_minggu': olahraga, 'Kalori_harian': kalori
    })
    
    bmi = df_dummy['Berat_kg'] / ((df_dummy['Tinggi_cm']/100)**2)
    
    kondisi = [
        (bmi < 18.5),
        (bmi >= 18.5) & (bmi < 25.0),
        (bmi >= 25.0) & (bmi < 30.0),
        (bmi >= 30.0)
    ]
    kategori = ['Kurang Berat Badan', 'Berat Badan Ideal', 'Kelebihan Berat Badan', 'Obesitas']
    
    # PERBAIKAN DI SINI: Menambahkan default berupa teks agar tipe datanya seragam
    df_dummy['Kategori'] = np.select(kondisi, kategori, default='Lainnya')
    
    df_dummy.to_csv('data_kesehatan.csv', index=False)

df = pd.read_csv('data_kesehatan.csv')

print("2. Memproses Data...")
X = df.drop('Kategori', axis=1)
y = df['Kategori']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("3. Melatih Model AI (Random Forest)...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("4. Evaluasi Model...")
y_pred = model.predict(X_test)
print(f"   - Tingkat Akurasi Model: {accuracy_score(y_test, y_pred)*100:.2f}%")

print("5. Menyimpan Model...")
with open('model_berat_badan.pkl', 'wb') as file:
    pickle.dump(model, file)
print("SELESAI! Model berhasil disimpan sebagai 'model_berat_badan.pkl'.")
