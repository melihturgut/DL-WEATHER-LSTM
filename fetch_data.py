from meteostat import Daily, Point
from datetime import datetime, timedelta
import pandas as pd
import os

istanbul = Point(41.0082, 28.9784)

# ✅ Güncel veri: 2021'den BUGÜN'e kadar
start = datetime(2021, 1, 1)
end   = datetime.now()  # bugün

df = Daily(istanbul, start, end).fetch()

print("Gelen kolonlar:", list(df.columns))
print("Veri aralığı:", df.index.min(), "->", df.index.max())
print(df.tail(5))

cols_wanted = ["tavg", "pres", "wspd", "prcp"]
available = [c for c in cols_wanted if c in df.columns]

if "tavg" not in available:
    raise ValueError("tavg (ortalama sıcaklık) kolonu gelmedi.")

# ✅ dropna ama önce sayalım (son günlerde eksik olabilir)
df2 = df[available].copy()
before = len(df2)
df2 = df2.dropna()
after = len(df2)

print(f"dropna öncesi satır: {before}, sonrası: {after} (silinen: {before-after})")

os.makedirs("data", exist_ok=True)
out_path = os.path.join("data", "istanbul_weather.csv")

# ✅ index'i 'time' olarak kaydet (train/serve için kolay)
df2.to_csv(out_path)

print("Kaydedildi:", out_path)
print("Kullanılan kolonlar:", available)
print("CSV son 5 satır:")
print(df2.tail(5))
 