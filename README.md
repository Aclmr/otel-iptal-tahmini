# Otel Rezervasyon İptali Tahmini

**Hazırlayan:** Emre Açıl (1306220081), Makine Öğrenmesi dönem projesi

Bir otel rezervasyonunun, yapıldığı anda iptal edilip edilmeyeceğini tahmin eden makine öğrenmesi projesi ve bu modeli kullanan Streamlit web uygulaması.

## Veri seti

- **Kaynak:** [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Orijinal makale:** Antonio, N., Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49.
- Portekiz'deki bir şehir oteli ve bir tatil otelinin Temmuz 2015 – Ağustos 2017 arası 119.390 rezervasyonu, 32 sütun.
- **Hedef değişken:** `is_canceled` (1 = iptal, 0 = gerçekleşti)
- Dosya: `data/hotel_bookings.csv`

## Rapor

Proje raporu: [reports/rapor.pdf](reports/rapor.pdf) (Markdown kaynağı: [reports/rapor.md](reports/rapor.md))

## Yöntem

1. Keşifçi veri analizi (EDA)
2. Ön işleme: sızıntı sütunlarının atılması, eksik/hatalı veriler, özellik türetme, kodlama ve ölçekleme (scikit-learn Pipeline)
3. Modeller: Lojistik Regresyon, Random Forest, XGBoost
4. Hiperparametre optimizasyonu: RandomizedSearchCV (5 katlı çapraz doğrulama)
5. Karşılaştırma: F1, ROC-AUC, precision, recall, confusion matrix
6. En iyi modelin Streamlit uygulamasına entegrasyonu

## Sonuçlar (test seti)

| Model | Baseline F1 | Optimize F1 | ROC-AUC |
|---|---|---|---|
| Lojistik Regresyon | 0,529 | 0,623 | 0,832 |
| Random Forest | 0,652 | 0,700 | 0,893 |
| XGBoost | 0,664 | 0,706 | 0,898 |
| XGBoost (otopark özelliği çıkarıldı) | | 0,690 | 0,883 |
| **XGBoost (otoparksız, kalibre) - Final** | | **0,690** | **0,883** |

Otopark talebi özelliği modelden çıkarıldı: veride otopark isteyen hiçbir rezervasyon iptal edilmemiş, bu bilgi büyük ihtimalle
girişte kaydediliyor (sızıntı). Final modelin olasılıkları isotonic kalibrasyonla düzeltildi ve "iptal" kararı için eşik
F1'e göre seçildi (0,34). Web uygulaması bu final modeli kullanıyor. Ayrıntılı yorum: `notebooks/02_modelleme.ipynb`, bölüm 9-12.

## Proje yapısı

```
data/            Veri seti
notebooks/       01_eda.ipynb (keşifçi analiz), 02_modelleme.ipynb (ön işleme, modeller, karşılaştırma)
src/             ozellikler.py: notebook ve web uygulamasının ortak kullandığı ön işleme kodu
models/          Kaydedilen model (model.pkl)
app/             Streamlit uygulaması (app.py)
reports/         Proje raporu, sonuç tablosu ve grafikler
```

## Kurulum

```bash
git clone https://github.com/Aclmr/otel-iptal-tahmini.git
cd otel-iptal-tahmini
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Çalıştırma

1. (İsteğe bağlı) Notebook'ları sırayla çalıştır: `01_eda.ipynb`, `02_modelleme.ipynb`. İkincisi `models/model.pkl`'i yeniden üretir (~15 dk).
2. Web uygulamasını başlat (proje kök klasöründe):

```bash
streamlit run app/app.py
```

Tarayıcıda `http://localhost:8501` açılır. Uygulamanın üç sekmesi var:
- **Tahmin:** rezervasyon bilgilerini gir, iptal olasılığını, model kararını, risk seviyesini ve bu tahmini en çok etkileyen faktörleri (SHAP) gör. Fiyat boş bırakılırsa seçilen otel ve ay için tipik fiyat kullanılır.
- **Model karşılaştırma:** üç modelin test sonuçları ve grafikler.
- **Hakkında:** problem, yöntem ve kısıtlar.
