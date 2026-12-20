"""
Ortak ön işleme kodu.

Bu dosya hem modelleme notebook'u (notebooks/02_modelleme.ipynb) hem de web uygulaması
(app/app.py) tarafından kullanılır. Böylece eğitimde ve tahmin anında veriye BİREBİR AYNI
dönüşümler uygulanır. Aynı kodu iki yere kopyalasaydık, birinde yapılan bir değişiklik
diğerine yansımaz ve model sessizce yanlış tahmin yapmaya başlardı.

İçindekiler:
    veriyi_temizle      -> Satır silme işlemleri (sadece eğitim verisine, bir kez uygulanır)
    ozellik_turet       -> Yeni sütunlar türetir (pipeline'ın ilk adımı)
    UstKirpici          -> Aykırı değerleri üst %1 sınırına kırpan dönüştürücü
    on_isleyici_olustur -> Sayısal/kategorik sütunlar için ColumnTransformer
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HEDEF = "is_canceled"

# Rezervasyon anında bilinmeyen (sızıntı yapan) sütunlar. Ayrıntı: 01_eda.ipynb, bölüm 7.
SIZINTI_SUTUNLARI = ["reservation_status", "reservation_status_date", "assigned_room_type"]

AYLAR = ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"]

# En sık görülen ülkeler. Geri kalanlar "Other" olarak gruplanır. Liste eğitim verisinden
# (01_eda) alındı; 170'ten fazla ülkeyi tek tek one-hot kodlamak yerine en sık 10 tanesini
# tutuyoruz, çünkü çok nadir görülen ülkelerden model güvenilir bir şey öğrenemez.
SIK_ULKELER = ["PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BEL", "BRA", "NLD"]

# Modelin kullandığı sütunlar (ozellik_turet çalıştıktan sonra)
SAYISAL_SUTUNLAR = [
    "lead_time", "arrival_month", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
    # türetilenler
    "total_nights", "total_guests", "has_kids", "has_agent",
]
KATEGORIK_SUTUNLAR = [
    "hotel", "meal", "market_segment", "distribution_channel", "deposit_type",
    "customer_type", "reserved_room_type", "country_group",
]
KIRPILACAK_SUTUNLAR = ["lead_time", "adr"]


def veriyi_temizle(df: pd.DataFrame) -> pd.DataFrame:
    """Hatalı ve tekrar eden SATIRLARI siler, sızıntı sütunlarını atar.

    Bu fonksiyon pipeline'ın içinde değil, train/test bölmesinden ÖNCE bir kez çalışır.
    Sebebi: pipeline'daki adımlar her satırı dönüştürür ama satır sayısını değiştiremez.
    Web uygulamasında da kullanıcıdan gelen tek satırı silmek istemeyiz.
    """
    df = df.copy()
    baslangic = len(df)

    df = df.drop(columns=SIZINTI_SUTUNLARI)

    # 1) Birebir tekrar eden satırlar: bir kopyası train'e, diğeri test'e düşerse sızıntı olur.
    #    (Sızıntı sütunlarını attıktan SONRA bakıyoruz; çünkü sadece durum tarihi farklı
    #    olan iki satır, model açısından aynı satırdır.)
    df = df.drop_duplicates()
    # 2) Misafir sayısı 0 olan rezervasyonlar veri girişi hatası
    misafir = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[misafir > 0]
    # 3) Negatif fiyat olamaz; 5400'lük tek değer de açık bir hata
    df = df[(df["adr"] >= 0) & (df["adr"] < 5000)]

    print(f"Temizlik: {baslangic} satır -> {len(df)} satır ({baslangic - len(df)} silindi)")
    return df.reset_index(drop=True)


def ozellik_turet(df: pd.DataFrame) -> pd.DataFrame:
    """Ham rezervasyon verisinden modelin kullandığı sütunları üretir.

    Pipeline'ın ilk adımıdır; yani hem eğitimde hem web uygulamasında otomatik çalışır.
    Sadece satırın KENDİ bilgisini kullanır (başka satırlara bakmaz), bu yüzden
    train/test arasında bilgi sızdırmaz.
    """
    df = df.copy()

    # Eksik değerler: children -> 0 (4 eksik), country -> "Unknown"
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")

    # agent boşsa rezervasyon acente üzerinden yapılmamış -> 0/1 bayrak
    df["has_agent"] = df["agent"].notna().astype(int) if "agent" in df else 0

    # Ay ismini sayıya çevir (January -> 1 ... December -> 12)
    df["arrival_month"] = df["arrival_date_month"].map({ay: i + 1 for i, ay in enumerate(AYLAR)})

    # Türetilen özellikler
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_kids"] = ((df["children"] + df["babies"]) > 0).astype(int)

    # Ülke: en sık 10 ülke + Other
    df["country_group"] = np.where(df["country"].isin(SIK_ULKELER), df["country"], "Other")

    return df[SAYISAL_SUTUNLAR + KATEGORIK_SUTUNLAR]


class UstKirpici(BaseEstimator, TransformerMixin):
    """Değerleri, EĞİTİM verisinde hesaplanan üst yüzdelik sınırına kırpar (winsorize).

    Neden ayrı bir sınıf? Kırpma sınırı (örneğin adr için ~252) eğitim verisinden
    öğrenilmeli ve test verisine/web formuna AYNI sınır uygulanmalı. scikit-learn'de
    "veriden bir şey öğrenip sonra uygulamak" fit/transform ile yapılır:
        fit       -> eğitim verisinde sınırları hesaplar ve saklar
        transform -> saklanan sınırları uygular
    """

    def __init__(self, ust_yuzdelik=0.99):
        self.ust_yuzdelik = ust_yuzdelik

    def fit(self, X, y=None):
        self.sinirlar_ = np.nanquantile(np.asarray(X, dtype=float), self.ust_yuzdelik, axis=0)
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.sinirlar_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def on_isleyici_olustur(cikarilacak=()) -> ColumnTransformer:
    """Sayısal ve kategorik sütunlara farklı işlemler uygulayan ColumnTransformer.

    Sayısal (kırpılacaklar): eksikse medyan -> üst %1 kırp -> standartlaştır
    Sayısal (diğerleri):     eksikse medyan -> standartlaştır
    Kategorik:               eksikse en sık değer -> One-Hot Encoding

    StandardScaler her sütunu ortalaması 0, standart sapması 1 olacak şekilde ölçekler.
    Lojistik regresyon için gerekli (yoksa büyük sayılı sütunlar ağırlıkları domine eder);
    ağaç modelleri için gereksiz ama zararsız.

    OneHotEncoder(handle_unknown="ignore"): eğitimde hiç görülmemiş bir kategori gelirse
    (ör. web formunda) hata vermek yerine o sütunların hepsini 0 yapar.

    cikarilacak: modele VERİLMEYECEK sütunlar (ör. sızıntı şüphesi olan otopark talebi).
    ColumnTransformer sadece listelediğimiz sütunları alır, diğerlerini atar.
    """
    digerleri = [s for s in SAYISAL_SUTUNLAR
                 if s not in KIRPILACAK_SUTUNLAR and s not in cikarilacak]
    kategorikler = [s for s in KATEGORIK_SUTUNLAR if s not in cikarilacak]

    kirpilan = Pipeline([
        ("doldur", SimpleImputer(strategy="median")),
        ("kirp", UstKirpici(0.99)),
        ("olcekle", StandardScaler()),
    ])
    sayisal = Pipeline([
        ("doldur", SimpleImputer(strategy="median")),
        ("olcekle", StandardScaler()),
    ])
    kategorik = Pipeline([
        ("doldur", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("kirpilan", kirpilan, KIRPILACAK_SUTUNLAR),
        ("sayisal", sayisal, digerleri),
        ("kategorik", kategorik, kategorikler),
    ])
