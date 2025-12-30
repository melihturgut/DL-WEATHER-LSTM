import os, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from weather_model import LSTMWeatherModel

# --------------------
DATA_PATH = os.path.join("data", "istanbul_weather.csv")
ART_DIR = "artifacts"
os.makedirs(ART_DIR, exist_ok=True)

MODEL_PATH = os.path.join(ART_DIR, "model.pth")
SCALER_PATH = os.path.join(ART_DIR, "scaler.json")

# ✅ Daha iyi bağlam
SEQ_LEN = 90
HORIZON = 7

TRAIN_RATIO = 0.8          # test ayırma oranı (en sondan)
VAL_RATIO = 0.1            # train içinden validation
EPOCHS = 600
LR = 0.001
BATCH_SIZE = 64

BASE_COLS = ["tavg", "pres", "wspd", "prcp"]
TARGET_COL = "tavg"

# --------------------
def make_windows_multistep(X, y, seq_len, horizon):
    Xw, yw = [], []
    for i in range(len(X) - seq_len - horizon + 1):
        Xw.append(X[i:i+seq_len])
        yw.append(y[i+seq_len:i+seq_len+horizon])
    return np.array(Xw), np.array(yw)

def mae(a, b): return float(np.mean(np.abs(a - b)))
def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

# -------------------- LOAD CSV --------------------
df = pd.read_csv(DATA_PATH)

# tarih sütunu
if "time" in df.columns:
    df["date"] = pd.to_datetime(df["time"])
elif "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"])
else:
    raise ValueError("CSV'de time/date kolonu bulunamadı.")

df = df.sort_values("date").reset_index(drop=True)

# ✅ Takvim feature'ları (mevsimsellik)
dayofyear = df["date"].dt.dayofyear.astype("float32").values
df["doy_sin"] = np.sin(2 * np.pi * dayofyear / 365.25).astype("float32")
df["doy_cos"] = np.cos(2 * np.pi * dayofyear / 365.25).astype("float32")

FEATURE_COLS = BASE_COLS + ["doy_sin", "doy_cos"]

# duplicate kontrol
if len(FEATURE_COLS) != len(set(FEATURE_COLS)):
    raise ValueError(f"FEATURE_COLS içinde tekrar eden kolon var: {FEATURE_COLS}")

# sadece feature kolonlarını al (TARGET_COL zaten tavg ve feature listesinde var; tekrar eklemiyoruz!)
need = FEATURE_COLS
missing = [c for c in need if c not in df.columns]
if missing:
    raise ValueError(f"CSV içinde eksik kolonlar: {missing}. Mevcut: {list(df.columns)}")

df = df[need].dropna().reset_index(drop=True)

print("FEATURE_COLS:", FEATURE_COLS)
print("Feature sayısı:", len(FEATURE_COLS))

# X ve y
X_raw = df[FEATURE_COLS].astype("float32").values     # (N, 6)
y_raw = df["tavg"].astype("float32").to_numpy()       # (N,)

print("X_raw shape:", X_raw.shape, "y_raw shape:", y_raw.shape)

# güvenlik kontrolleri
if X_raw.shape[1] != len(FEATURE_COLS):
    raise ValueError(f"Feature boyutu yanlış: {X_raw.shape[1]} geldi ama {len(FEATURE_COLS)} bekleniyor.")
if y_raw.ndim != 1:
    raise ValueError(f"Target boyutu yanlış: y_raw.ndim={y_raw.ndim} (1 olmalı).")

# -------------------- NORMALIZE --------------------
x_mean = X_raw.mean(axis=0)
x_std  = X_raw.std(axis=0)
x_std[x_std == 0] = 1.0
X = (X_raw - x_mean) / x_std

y_mean = float(y_raw.mean())
y_std  = float(y_raw.std()) if float(y_raw.std()) != 0 else 1.0
y = (y_raw - y_mean) / y_std

# -------------------- WINDOWS --------------------
Xw, yw = make_windows_multistep(X, y, SEQ_LEN, HORIZON)
print("Window shapes:", "Xw", Xw.shape, "yw", yw.shape)  # beklenen: (.., 90, 6) ve (.., 7)

n = len(Xw)
split_test = int(n * TRAIN_RATIO)

X_trainval, y_trainval = Xw[:split_test], yw[:split_test]
X_test, y_test = Xw[split_test:], yw[split_test:]

# train/val split
n_tv = len(X_trainval)
split_val = int(n_tv * (1 - VAL_RATIO))

X_train, y_train = X_trainval[:split_val], y_trainval[:split_val]
X_val, y_val     = X_trainval[split_val:], y_trainval[split_val:]

# torch tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)

X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)

X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)

# -------------------- MODEL --------------------
input_size = X_train_t.shape[-1]  # 6 olmalı
model = LSTMWeatherModel(
    input_size=input_size,
    hidden_size=96,
    horizon=HORIZON,
    num_layers=2,
    dropout=0.2
)

criterion = nn.SmoothL1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_val = float("inf")
patience = 40
wait = 0

print("Eğitim başlıyor...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    losses = []

    for xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(xb)                 # (batch, 7)
        loss = criterion(pred, yb)       # yb: (batch, 7)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # validation
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t)
        val_loss = criterion(val_pred, y_val_t).item()

    if epoch % 20 == 0:
        print(f"Epoch {epoch}/{EPOCHS} - Train Loss: {np.mean(losses):.4f} | Val Loss: {val_loss:.4f}")

    # early stopping
    if val_loss < best_val - 1e-4:
        best_val = val_loss
        wait = 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        wait += 1
        if wait >= patience:
            print(f"Early stopping ✅ (epoch {epoch})")
            break

# -------------------- TEST --------------------
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

with torch.no_grad():
    pred_test = model(X_test_t).detach().cpu().numpy()
    y_test_np = y_test_t.detach().cpu().numpy()

pred_test_c = pred_test * y_std + y_mean
y_test_c = y_test_np * y_std + y_mean

print("\n--- TEST METRICS (7 gün) ---")
print("MAE (°C):", mae(y_test_c, pred_test_c))
print("RMSE(°C):", rmse(y_test_c, pred_test_c))

# -------------------- SAVE SCALER --------------------
with open(SCALER_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "FEATURE_COLS": FEATURE_COLS,
        "BASE_COLS": BASE_COLS,
        "TARGET_COL": TARGET_COL,
        "SEQ_LEN": SEQ_LEN,
        "HORIZON": HORIZON,
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": float(y_mean),
        "y_std": float(y_std),
    }, f, indent=2, ensure_ascii=False)

print("\nModel ve scaler kaydedildi:")
print(" ", MODEL_PATH)
print(" ", SCALER_PATH)
