# Otel Rezervasyon İptali Tahmini

Bir otel rezervasyonunun, yapıldığı anda iptal edilip edilmeyeceğini tahmin eden makine öğrenmesi projesi ve bu modeli kullanan Streamlit web uygulaması.

> Bu README taslaktır. Proje ilerledikçe sonuçlar ve ekran görüntüleri eklenecek.

## Veri seti

- **Kaynak:** [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Orijinal makale:** Antonio, N., Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49.
- Portekiz'deki bir şehir oteli ve bir tatil otelinin Temmuz 2015 – Ağustos 2017 arası 119.390 rezervasyonu, 32 sütun.
- **Hedef değişken:** `is_canceled` (1 = iptal, 0 = gerçekleşti)
- Dosya: `data/hotel_bookings.csv`

## Yöntem (plan)

1. Keşifçi veri analizi (EDA)
2. Ön işleme: sızıntı sütunlarının atılması, eksik/hatalı veriler, özellik türetme, kodlama ve ölçekleme (scikit-learn Pipeline)
3. Modeller: Lojistik Regresyon, Random Forest, XGBoost
4. Hiperparametre optimizasyonu: RandomizedSearchCV (5 katlı çapraz doğrulama)
5. Karşılaştırma: F1, ROC-AUC, precision, recall, confusion matrix
6. En iyi modelin Streamlit uygulamasına entegrasyonu

## Proje yapısı

```
data/            Veri seti
notebooks/       01_eda.ipynb, 02_modelleme.ipynb
models/          Kaydedilen model (model.pkl)
app/             Streamlit uygulaması (app.py)
reports/         Proje raporu ve grafikler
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

```bash
streamlit run app/app.py
```
