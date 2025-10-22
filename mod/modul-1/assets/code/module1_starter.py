# module1_starter.py
# Amaç: CSV'yi içe al, X/Y ayrımı yap, ilk istatistikleri yazdır.

import pandas as pd

# 1) Veri yolu: kendi dosyanın yolunu ver
csv_path = "data/ev_fiyatlari.csv"  # Örn: ./data/ev_fiyatlari.csv

df = pd.read_csv(csv_path)

# 2) X/Y ayrımı (örnek kolonlar)
y_col = "fiyat"
x_cols = ["metrekare", "oda_sayisi", "bina_yasi", "semt", "isitma"]

# 3) İlk bakış
print("\n--- İlk 5 Satır ---")
print(df.head())

print("\n--- Özet İstatistikler (Sayısal) ---")
print(df[x_cols].select_dtypes(include="number").describe())

# 4) Eksik değer kontrolü
print("\n--- Eksik Değer Sayıları ---")
print(df[[y_col] + x_cols].isna().sum())

# Not: Kategorik değişkenlerde (semt, isitma) daha sonra OHE uygulanacak (Modül 3).
