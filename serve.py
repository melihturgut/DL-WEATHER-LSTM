import os, json
import numpy as np
import torch
import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime, timedelta

from weather_model import LSTMWeatherModel

# Meteostat (internet varsa güncelleme)
try:
    from meteostat import Daily, Point
    METEOSTAT_OK = True
except Exception:
    METEOSTAT_OK = False

DATA_PATH = os.path.join("data", "istanbul_weather.csv")
ART_DIR = "artifacts"
MODEL_PATH = os.path.join(ART_DIR, "model.pth")
SCALER_PATH = os.path.join(ART_DIR, "scaler.json")

with open(SCALER_PATH, "r", encoding="utf-8") as f:
    sc = json.load(f)

FEATURE_COLS = sc["FEATURE_COLS"]          # 6 feature: tavg,pres,wspd,prcp,doy_sin,doy_cos
BASE_COLS = sc.get("BASE_COLS", ["tavg","pres","wspd","prcp"])
SEQ_LEN = int(sc["SEQ_LEN"])               # 90
HORIZON = int(sc["HORIZON"])               # 7

x_mean = np.array(sc["x_mean"], dtype=np.float32)
x_std  = np.array(sc["x_std"], dtype=np.float32)
y_mean = float(sc["y_mean"])
y_std  = float(sc["y_std"])

model = LSTMWeatherModel(
    input_size=len(FEATURE_COLS),
    hidden_size=96,
    horizon=HORIZON,
    num_layers=2,
    dropout=0.2
)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

TR_COLS = {
    "tavg": "Ortalama Sıcaklık (°C)",
    "pres": "Basınç (hPa)",
    "wspd": "Rüzgar Hızı (km/s)",
    "prcp": "Yağış (mm)"
}

def _ensure_date(df):
    if "time" in df.columns:
        df["date"] = pd.to_datetime(df["time"])
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    else:
        raise ValueError("CSV içinde time/date kolonu yok.")
    return df

def _add_calendar_features(df):
    # date datetime olmalı
    doy = df["date"].dt.dayofyear.astype("float32")
    df["doy_sin"] = np.sin(2*np.pi*doy/365.25).astype("float32")
    df["doy_cos"] = np.cos(2*np.pi*doy/365.25).astype("float32")
    return df

def _load_csv():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"CSV bulunamadı: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = _ensure_date(df)
    df = df.sort_values("date").reset_index(drop=True)
    df = _add_calendar_features(df)

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV kolonları eksik: {missing}. Mevcut: {list(df.columns)}")

    # yalnızca modelin beklediği feature'ları tut
    df = df[["date"] + FEATURE_COLS].dropna().reset_index(drop=True)

    # date'i date objesine çevir (karşılaştırmalar için)
    df["date_only"] = df["date"].dt.date
    return df

def _try_update_csv_online():
    if not METEOSTAT_OK:
        raise RuntimeError("Meteostat import edilemedi.")

    istanbul = Point(41.0082, 28.9784)

    if os.path.exists(DATA_PATH):
        old = pd.read_csv(DATA_PATH)
        old = _ensure_date(old)
        last = old["date"].max()
        start_dt = (last - pd.Timedelta(days=7)).to_pydatetime()
    else:
        os.makedirs("data", exist_ok=True)
        start_dt = datetime(2021, 1, 1)

    end_dt = datetime.now()

    df_new = Daily(istanbul, start_dt, end_dt).fetch()
    if df_new is None or len(df_new) == 0:
        raise RuntimeError("Meteostat veri döndürmedi.")

    df_new = df_new.reset_index()  # time kolonu gelir
    keep = ["time", "tavg", "pres", "wspd", "prcp"]
    for c in keep:
        if c not in df_new.columns:
            raise RuntimeError(f"Meteostat'tan '{c}' kolonu gelmedi.")
    df_new = df_new[keep].dropna()

    if os.path.exists(DATA_PATH):
        old = pd.read_csv(DATA_PATH)
        old = _ensure_date(old)
        df_all = pd.concat([old, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all["time"] = pd.to_datetime(df_all["time"])
    df_all = df_all.sort_values("time").drop_duplicates(subset=["time"], keep="last")

    df_all.to_csv(DATA_PATH, index=False)

    mn = df_all["time"].min().date()
    mx = df_all["time"].max().date()
    return mn, mx, len(df_all)

def _predict_from_window(window_seq_90x6: np.ndarray) -> np.ndarray:
    w = window_seq_90x6.astype(np.float32)
    w_norm = (w - x_mean) / x_std
    x = torch.tensor(w_norm, dtype=torch.float32).unsqueeze(0)  # (1, 90, 6)
    with torch.no_grad():
        preds_norm = model(x).detach().cpu().numpy().flatten()   # (7,)
    return preds_norm * y_std + y_mean

def _mae(a, b): return float(np.mean(np.abs(a - b)))
def _rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

def run(date_str: str, update_online: bool):
    online_note = "Online güncelleme kapalı."

    if update_online:
        try:
            mn, mx, n = _try_update_csv_online()
            online_note = f"✅ Online güncellendi: {mn} → {mx} | satır: {n}"
        except Exception as e:
            online_note = f"⚠️ Online güncelleme başarısız: {e} (Offline CSV ile devam)"

    # CSV yükle
    df_all = _load_csv()
    MIN_DATE = df_all["date_only"].min()
    MAX_DATE = df_all["date_only"].max()
    CSV_INFO = f"📌 CSV Veri Aralığı: {MIN_DATE} → {MAX_DATE} | Toplam gün: {len(df_all)}"

    try:
        target_date = datetime.strptime(date_str.strip(), "%Y-%m-%d").date()
    except ValueError:
        return f"Hata: Tarih formatı yanlış. Örnek: {MAX_DATE}\n{CSV_INFO}\n{online_note}", None, None, None, None

    # tarih aralığı kontrol
    if target_date <= MIN_DATE + timedelta(days=SEQ_LEN):
        earliest = MIN_DATE + timedelta(days=SEQ_LEN + 1)
        return (f"Hata: Bu tarih için yeterli geçmiş veri yok.\n"
                f"{CSV_INFO}\nEn erken güvenli tarih: {earliest}\n{online_note}"), None, None, None, None

    if target_date > MAX_DATE:
        return (f"Hata: Bu tarih CSV aralığının dışında.\n{CSV_INFO}\n{online_note}"), None, None, None, None

    # geçmiş pencere (SEQ_LEN gün)
    start_need = target_date - timedelta(days=SEQ_LEN)
    hist = df_all[(df_all["date_only"] >= start_need) & (df_all["date_only"] < target_date)].copy()
    if len(hist) < SEQ_LEN:
        return (f"Hata: Gerekli {SEQ_LEN} gün bulunamadı (bulunan: {len(hist)}).\n{CSV_INFO}\n{online_note}"), None, None, None, None

    # Kullanıcıya gösterilecek son 7 gün (sadece 4 meteorolojik kolon)
    used7 = hist.tail(7).copy()
    used7_table = pd.DataFrame({
        "Tarih": [d.strftime("%d.%m.%Y") for d in used7["date_only"].to_list()],
        TR_COLS["tavg"]: np.round(used7["tavg"].to_numpy(), 2),
        TR_COLS["pres"]: np.round(used7["pres"].to_numpy(), 2),
        TR_COLS["wspd"]: np.round(used7["wspd"].to_numpy(), 2),
        TR_COLS["prcp"]: np.round(used7["prcp"].to_numpy(), 2),
    })

    # Tahmin
    window = hist.tail(SEQ_LEN)[FEATURE_COLS].to_numpy()
    preds = _predict_from_window(window)  # (7,)

    pred_dates = [target_date + timedelta(days=i+1) for i in range(HORIZON)]
    table = pd.DataFrame({
        "Tarih": [d.strftime("%d.%m.%Y") for d in pred_dates],
        "Tahmin (tavg °C)": np.round(preds, 2)
    })

    # Gerçek değerler (CSV'de varsa)
    future = df_all[df_all["date_only"].isin(pred_dates)][["date_only", "tavg"]].copy()
    if len(future) > 0:
        future["Tarih"] = future["date_only"].apply(lambda d: d.strftime("%d.%m.%Y"))
        future = future.drop(columns=["date_only"]).rename(columns={"tavg": "Gerçek (tavg °C)"})
        table = table.merge(future, on="Tarih", how="left")

        valid = table["Gerçek (tavg °C)"].notna()
        if valid.any():
            mae_v = _mae(table.loc[valid, "Gerçek (tavg °C)"].to_numpy(),
                         table.loc[valid, "Tahmin (tavg °C)"].to_numpy())
            rmse_v = _rmse(table.loc[valid, "Gerçek (tavg °C)"].to_numpy(),
                           table.loc[valid, "Tahmin (tavg °C)"].to_numpy())
            metrics = f"MAE: {mae_v:.3f} °C | RMSE: {rmse_v:.3f} °C (grafikteki günler için)"
        else:
            metrics = "Metrikler hesaplanamadı (gerçek değer yok)."
    else:
        metrics = "Metrikler hesaplanamadı (gerçek değer yok)."

    # Grafik
    fig = plt.figure()
    plt.plot(table["Tarih"], table["Tahmin (tavg °C)"], marker="o", label="Tahmin")
    if "Gerçek (tavg °C)" in table.columns and table["Gerçek (tavg °C)"].notna().any():
        plt.plot(table["Tarih"], table["Gerçek (tavg °C)"], marker="o", label="Gerçek")
    plt.title(f"{target_date} sonrası {HORIZON} gün: Tahmin vs Gerçek")
    plt.xlabel("Tarih")
    plt.ylabel("Sıcaklık (°C)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()

    msg = (
        "✅ Tahmin üretildi.\n"
        f"{CSV_INFO}\n"
        f"{online_note}\n"
        f"Model girişi: Son {SEQ_LEN} gün + mevsimsellik (doy_sin/doy_cos). "
        "Aşağıda bunun son 7 günü gösteriliyor."
    )

    return msg, used7_table, table, metrics, fig

app = gr.Interface(
    fn=run,
    inputs=[
        gr.Textbox(label="Başlangıç tarihi (YYYY-AA-GG)", value="2025-12-15"),
        gr.Checkbox(value=True, label="İnternet varsa CSV'yi güncelle (Meteostat)")
    ],
    outputs=[
        gr.Textbox(label="Durum"),
        gr.Dataframe(label="Modelin kullandığı son 7 gün verisi (tavg/pres/wspd/prcp)"),
        gr.Dataframe(label="7 Günlük Tahmin (Tahmin / Gerçek)"),
        gr.Textbox(label="Metrikler (°C)"),
        gr.Plot(label="Tahmin vs Gerçek Grafik")
    ],
    title="İstanbul için 7 Günlük Sıcaklık Tahmini (LSTM) — Güncel + Offline",
    description=(
        "Model, son 90 günün (tavg, pres, wspd, prcp) verisine ve mevsimselliğe (sin/cos(day-of-year)) bakarak "
        "önümüzdeki 7 günün ortalama sıcaklığını tahmin eder.\n"
        "İnternet varsa veriyi Meteostat’tan günceller; internet yoksa CSV’den offline devam eder."
    )
)

if __name__ == "__main__":
    app.launch(share=True)
