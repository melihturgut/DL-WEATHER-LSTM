# İstanbul İçin 7 Günlük Ortalama Sıcaklık Tahmini  
## LSTM Tabanlı Derin Öğrenme Projesi

---

## 1. Proje Tanımı

Bu projede, İstanbul’a ait günlük meteorolojik veriler kullanılarak **önümüzdeki 7 günün ortalama sıcaklığını (tavg)** tahmin eden bir **derin öğrenme modeli** geliştirilmiştir.  
Zaman serisi verileri üzerinde başarılı sonuçlar veren **LSTM (Long Short-Term Memory)** mimarisi kullanılmıştır.

Proje; veri hazırlama, model eğitimi, model değerlendirme ve kullanıcı arayüzü aşamalarını kapsayan uçtan uca bir uygulamadır.

---

## 2. Projenin Amacı

Projenin temel amaçları şunlardır:

- Zaman serisi problemleri için uygun bir derin öğrenme yöntemi uygulamak  
- Geçmiş hava durumu verilerine dayanarak **ileri tarihli sıcaklık tahmini** yapmak  
- Modelin tahminlerini gerçek değerlerle karşılaştırarak performansını değerlendirmek  
- Tahmin sonuçlarını kullanıcıya görsel ve anlaşılır bir arayüz üzerinden sunmak  

Bu kapsamda model, yalnızca bir sonraki günü değil, **ardışık 7 gün için sıcaklık tahmini** üretmektedir.

---

## 3. Veri Seti

### 3.1 Veri Kaynağı

- **Kaynak:** Meteostat  
- **Şehir:** İstanbul  
- **Veri Türü:** Günlük meteorolojik gözlemler  
- **Zaman Aralığı:** 2021 – 2025  

Proje, internet bağlantısı bulunduğunda Meteostat üzerinden güncel verileri çekebilmekte; bağlantı olmadığında ise yerel CSV dosyası üzerinden **offline** olarak çalışmaktadır.

---

### 3.2 Kullanılan Değişkenler

Model eğitiminde aşağıdaki değişkenler kullanılmıştır:

| Değişken | Açıklama |
|--------|---------|
| `tavg` | Günlük ortalama sıcaklık (°C) |
| `pres` | Atmosfer basıncı (hPa) |
| `wspd` | Rüzgar hızı (km/s) |
| `prcp` | Günlük yağış miktarı (mm) |
| `doy_sin` | Günün yıl içindeki konumunun sinüs dönüşümü |
| `doy_cos` | Günün yıl içindeki konumunun kosinüs dönüşümü |

`doy_sin` ve `doy_cos` değişkenleri, sıcaklığın yıl içerisindeki mevsimsel değişimini modele yansıtmak amacıyla eklenmiştir.

---

## 4. Kullanılan Yöntem

### 4.1 LSTM (Long Short-Term Memory)

Zaman serisi problemlerinde klasik RNN yapıları uzun vadeli bağımlılıkları öğrenmekte zorlanabilmektedir.  
Bu nedenle, geçmiş bilgileri daha uzun süre belleğinde tutabilen **LSTM mimarisi** tercih edilmiştir.

Model, geçmiş günlere ait meteorolojik verilerden öğrenerek ileri tarihli sıcaklık tahmini yapmaktadır.

---

### 4.2 Model Girdi – Çıktı Yapısı

- **Girdi:** Son **90 günün** meteorolojik verileri  
- **Çıkış:** Önümüzdeki **7 günün** ortalama sıcaklık değerleri  

Bu yapı sayesinde model, **çok adımlı (multi-step) ileriye dönük tahmin** yapabilmektedir.

---

## 5. Model Mimarisi ve Eğitim Süreci

### 5.1 Mimari Özellikler

- 2 katmanlı LSTM
- Hidden size: 96
- Dropout oranı: 0.2
- Çıkış katmanı: 7 boyutlu (7 günlük tahmin)

### 5.2 Eğitim Ayarları

- **Kayıp Fonksiyonu:** Smooth L1 Loss  
- **Optimizasyon Algoritması:** Adam  
- **Epoch:** Maksimum 600  
- **Early Stopping:** Validation loss’a göre uygulanmıştır  

---

## 6. Model Değerlendirmesi

Model, eğitim verisinden ayrılan test seti üzerinde değerlendirilmiştir.

### 6.1 Başarım Metrikleri

- **MAE (Mean Absolute Error):** ≈ 2.0 °C  
- **RMSE (Root Mean Square Error):** ≈ 2.5 °C  

Bu sonuçlar, modelin sıcaklık tahminlerinde kabul edilebilir bir hata aralığında çalıştığını göstermektedir.

---

## 7. Kullanıcı Arayüzü

Model çıktıları, **Gradio** kullanılarak geliştirilen bir web arayüzü üzerinden sunulmaktadır.

Arayüz üzerinden:
- Başlangıç tarihi girilebilmekte  
- 7 günlük sıcaklık tahmini görüntülenebilmekte  
- Modelin kullandığı son 7 günün verileri tablo halinde gösterilmekte  
- Tahmin edilen ve gerçek sıcaklık değerleri karşılaştırılabilmekte  
- Grafiksel görselleştirme yapılabilmektedir  

---

## 8. Proje Yapısı
DL-WEATHER-LSTM/
│
├── data/
│ └── istanbul_weather.csv
│
├── artifacts/
│ ├── model.pth
│ └── scaler.json
│
├── weather_model.py
├── train.py
├── serve.py
├── README.md




## 9. Çalıştırma Talimatları
### Model Eğitimi
bash
python train.py

arayüzü başlatma:
python serve.py

uygulama varsayılan olarak aşağıdaki adreste çalışır:
http://127.0.0.1:7860

10. Sonuç

Bu projede:

Zaman serisi verileri için uygun bir LSTM tabanlı derin öğrenme modeli geliştirilmiştir

Gerçek meteorolojik veriler kullanılmıştır

Model performansı sayısal metrikler ve görsellerle değerlendirilmiştir

Proje, sunuma ve değerlendirmeye hazır bir yapıdadır

Bu çalışma, derin öğrenme yöntemlerinin zaman serisi tahmini problemlerine uygulanmasını göstermektedir.
