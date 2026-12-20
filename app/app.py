"""
Otel Rezervasyon İptali Tahmini - Streamlit web uygulaması

Çalıştırmak için (proje kök klasöründe, sanal ortam aktifken):
    streamlit run app/app.py

Streamlit nasıl çalışır?
    Streamlit bu dosyayı YUKARIDAN AŞAĞIYA bir Python betiği gibi çalıştırır. Her st.xxx çağrısı
    sayfaya bir öğe ekler. Kullanıcı bir şeye tıkladığında (ör. "Tahmin et" butonu) betik baştan
    tekrar çalışır. Bu yüzden modeli her seferinde yeniden yüklememek için @st.cache_resource
    kullanıyoruz: fonksiyon ilk çağrıda çalışır, sonraki çağrılarda hafızadaki sonucu döndürür.

Uygulamanın akışı:
    form (ham değerler) -> tek satırlık DataFrame -> pipeline.predict_proba -> olasılık -> ekran
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# Proje kök klasörünü yola ekle: model dosyası içindeki pipeline, src/ozellikler.py'deki
# fonksiyonlara referans veriyor. joblib modeli yüklerken bu modülü bulabilmeli.
KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from src.ozellikler import KATEGORIK_SUTUNLAR, SIK_ULKELER  # noqa: E402

st.set_page_config(page_title="Otel İptal Tahmini", page_icon="🏨", layout="wide")


# ---------------------------------------------------------------------------
# Model yükleme
# ---------------------------------------------------------------------------
@st.cache_resource
def modeli_yukle():
    """models/model.pkl dosyasını bir kez yükler (bkz. 02_modelleme.ipynb, bölüm 9)."""
    return joblib.load(KOK / "models" / "model.pkl")


paket = modeli_yukle()
model = paket["model"]                      # kalibre edilmiş, eşiği ayarlanmış final model
aciklama_pipeline = paket["aciklama_pipeline"]  # SHAP açıklaması için içerideki XGBoost pipeline'ı
esik = paket["esik"]                        # "iptal" kararı için olasılık eşiği
varsayilanlar = paket["varsayilanlar"]
tipik_fiyatlar = paket["tipik_fiyatlar"]    # (otel, ay) -> medyan gecelik fiyat


# ---------------------------------------------------------------------------
# Arayüzdeki Türkçe etiketler -> veri setindeki (İngilizce) değerler
# Kullanıcı Türkçe seçenek görüyor, model ise eğitimde gördüğü değerleri alıyor.
# ---------------------------------------------------------------------------
OTEL = {"Şehir oteli": "City Hotel", "Tatil oteli": "Resort Hotel"}
AYLAR = {
    "Ocak": "January", "Şubat": "February", "Mart": "March", "Nisan": "April",
    "Mayıs": "May", "Haziran": "June", "Temmuz": "July", "Ağustos": "August",
    "Eylül": "September", "Ekim": "October", "Kasım": "November", "Aralık": "December",
}
DEPOZITO = {
    "Depozito yok": "No Deposit",
    "İade edilmeyen depozito": "Non Refund",
    "İade edilebilir depozito": "Refundable",
}
SEGMENT = {
    "Online acente": "Online TA",
    "Çevrimdışı acente / tur operatörü": "Offline TA/TO",
    "Grup": "Groups",
    "Doğrudan (otelin kendisi)": "Direct",
    "Kurumsal": "Corporate",
}
MUSTERI = {
    "Bireysel (Transient)": "Transient",
    "Bireysel, bir gruba bağlı (Transient-Party)": "Transient-Party",
    "Sözleşmeli (Contract)": "Contract",
    "Grup (Group)": "Group",
}
ULKE_ADLARI = {
    "PRT": "Portekiz", "GBR": "Birleşik Krallık", "FRA": "Fransa", "ESP": "İspanya",
    "DEU": "Almanya", "ITA": "İtalya", "IRL": "İrlanda", "BEL": "Belçika",
    "BRA": "Brezilya", "NLD": "Hollanda", "Other": "Diğer",
}

# Pazar segmenti seçilince dağıtım kanalını da tutarlı şekilde dolduruyoruz.
# (Formda ikisini ayrı ayrı sormak kullanıcıyı yorardı ve çelişkili girişlere açık olurdu.)
SEGMENT_KANAL = {
    "Online TA": "TA/TO", "Offline TA/TO": "TA/TO", "Groups": "TA/TO",
    "Direct": "Direct", "Corporate": "Corporate",
}

# Sonuç açıklamasında gösterilecek Türkçe özellik adları
OZELLIK_ADLARI = {
    "lead_time": "Rezervasyon ile giriş arası gün", "arrival_month": "Geliş ayı",
    "stays_in_weekend_nights": "Hafta sonu gece sayısı", "stays_in_week_nights": "Hafta içi gece sayısı",
    "adults": "Yetişkin sayısı", "children": "Çocuk sayısı", "babies": "Bebek sayısı",
    "is_repeated_guest": "Daha önce konaklamış mı", "previous_cancellations": "Önceki iptal sayısı",
    "previous_bookings_not_canceled": "Önceki gerçekleşen rezervasyonlar",
    "booking_changes": "Rezervasyon değişikliği sayısı", "days_in_waiting_list": "Bekleme listesinde gün",
    "adr": "Gecelik fiyat",
    "total_of_special_requests": "Özel istek sayısı", "total_nights": "Toplam gece",
    "total_guests": "Toplam misafir", "has_kids": "Çocuklu aile", "has_agent": "Acente üzerinden",
    "hotel": "Otel tipi", "meal": "Yemek planı", "market_segment": "Pazar segmenti",
    "distribution_channel": "Dağıtım kanalı", "deposit_type": "Depozito tipi",
    "customer_type": "Müşteri tipi", "reserved_room_type": "Oda tipi", "country_group": "Ülke",
}


# ---------------------------------------------------------------------------
# Tahmine özel açıklama: hangi özellikler bu tahmini yukarı / aşağı itti?
# ---------------------------------------------------------------------------
def katkilari_hesapla(satir: pd.DataFrame) -> pd.Series:
    """Her özelliğin BU tahmine katkısını hesaplar (SHAP değerleri).

    XGBoost, pred_contribs=True ile her özelliğin tahmini (log-odds ölçeğinde) ne kadar
    artırıp azalttığını verir. Bu değerlerin toplamı + sabit terim = modelin çıktısı.
    Pozitif katkı iptal riskini artırır, negatif katkı azaltır.

    One-hot kodlanmış sütunlar (ör. deposit_type_No Deposit, deposit_type_Non Refund ...)
    aynı orijinal sütundan geldiği için katkılarını topluyoruz; kullanıcı "Depozito tipi"
    olarak tek bir satır görüyor.
    """
    on_isleme = aciklama_pipeline[:-1]            # model hariç tüm adımlar
    X = on_isleme.transform(satir)
    adlar = on_isleme.named_steps["on_isleme"].get_feature_names_out()
    booster = aciklama_pipeline.named_steps["model"].get_booster()
    katki = booster.predict(xgb.DMatrix(X), pred_contribs=True)[0, :-1]  # son sütun = sabit terim

    def orijinal_ad(ad):
        ad = ad.split("__", 1)[1]                 # "kategorik__deposit_type_Non Refund" -> "deposit_type_Non Refund"
        for sutun in KATEGORIK_SUTUNLAR:
            if ad.startswith(sutun + "_"):
                return sutun
        return ad

    return pd.Series(katki, index=[orijinal_ad(a) for a in adlar]).groupby(level=0).sum()


# ---------------------------------------------------------------------------
# Sayfa
# ---------------------------------------------------------------------------
st.title("🏨 Otel Rezervasyon İptali Tahmini")
st.caption(
    "Bir rezervasyonun bilgilerini girin; model bu rezervasyonun iptal edilme olasılığını tahmin etsin. "
    f"Kullanılan model: **{paket['model_adi']}** "
    "([Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) veri seti)."
)

sekme_tahmin, sekme_karsilastirma, sekme_hakkinda = st.tabs(
    ["🔮 Tahmin", "📊 Model karşılaştırma", "ℹ️ Hakkında"]
)

# ------------------------------- Tahmin sekmesi -----------------------------
with sekme_tahmin:
    # st.form: içindeki alanlar değiştikçe sayfa yeniden çalışmaz, sadece butona basılınca çalışır.
    with st.form("rezervasyon"):
        st.subheader("Rezervasyon bilgileri")
        s1, s2, s3 = st.columns(3)

        with s1:
            st.markdown("**Otel ve tarih**")
            otel = st.selectbox("Otel tipi", list(OTEL))
            lead_time = st.number_input("Rezervasyon ile giriş arası (gün)", 0, 700, 60,
                                        help="Rezervasyon, giriş tarihinden kaç gün önce yapıldı?")
            ay = st.selectbox("Geliş ayı", list(AYLAR), index=6)
            hafta_sonu = st.number_input("Hafta sonu gece sayısı", 0, 20, 1)
            hafta_ici = st.number_input("Hafta içi gece sayısı", 0, 50, 2)

        with s2:
            st.markdown("**Misafir ve müşteri**")
            yetiskin = st.number_input("Yetişkin sayısı", 1, 10, 2)
            cocuk = st.number_input("Çocuk sayısı", 0, 10, 0)
            ulke = st.selectbox("Ülke", SIK_ULKELER + ["Other"], format_func=ULKE_ADLARI.get)
            musteri = st.selectbox("Müşteri tipi", list(MUSTERI))
            onceki_iptal = st.number_input("Müşterinin önceki iptal sayısı", 0, 30, 0)
            tekrar_misafir = st.checkbox("Daha önce bu otelde konaklamış")

        with s3:
            st.markdown("**Kanal, ödeme ve istekler**")
            segment = st.selectbox("Rezervasyon kanalı", list(SEGMENT))
            depozito = st.selectbox("Depozito tipi", list(DEPOZITO))
            adr = st.number_input(
                "Gecelik fiyat (€)", 0.0, 1000.0, value=None, step=5.0,
                placeholder="Boş bırakılırsa tipik fiyat",
                help="Boş bırakırsan, seçilen otel tipi ve ay için veri setindeki medyan fiyat kullanılır.",
            )
            ozel_istek = st.number_input("Özel istek sayısı", 0, 5, 0,
                                         help="Yüksek kat, bebek yatağı, manzaralı oda gibi istekler")

        gonder = st.form_submit_button("Tahmin et", type="primary", width="stretch")

    if gonder:
        # 1) Formda sormadığımız sütunlar eğitim verisindeki en yaygın değerle doldurulur,
        #    formdan gelenler bunların üzerine yazılır.
        seg = SEGMENT[segment]
        fiyat_tipik = adr is None
        if fiyat_tipik:
            adr = float(tipik_fiyatlar[(OTEL[otel], AYLAR[ay])])
        satir = {
            **varsayilanlar,
            "hotel": OTEL[otel],
            "lead_time": lead_time,
            "arrival_date_month": AYLAR[ay],
            "stays_in_weekend_nights": hafta_sonu,
            "stays_in_week_nights": hafta_ici,
            "adults": yetiskin,
            "children": cocuk,
            "babies": 0,
            "country": ulke,
            "customer_type": MUSTERI[musteri],
            "previous_cancellations": onceki_iptal,
            "is_repeated_guest": int(tekrar_misafir),
            "market_segment": seg,
            "distribution_channel": SEGMENT_KANAL[seg],
            # Doğrudan ve kurumsal rezervasyonlarda acente yok
            "agent": np.nan if seg in ("Direct", "Corporate") else varsayilanlar["agent"],
            "deposit_type": DEPOZITO[depozito],
            "adr": adr,
            "total_of_special_requests": ozel_istek,
        }
        satir = pd.DataFrame([satir])

        # 2) Tahmin: predict_proba [[P(gerçekleşir), P(iptal)]] döndürür, ikincisini alıyoruz.
        #    Model kalibre edildiği için bu sayı gerçek bir olasılık gibi yorumlanabilir.
        #    predict ise olasılığı, F1'e göre seçilen eşikle karşılaştırıp 0/1 kararı verir.
        olasilik = float(model.predict_proba(satir)[0, 1])
        iptal_karari = int(model.predict(satir)[0]) == 1

        st.divider()
        st.subheader("Sonuç")
        k1, k2 = st.columns([1, 2])
        with k1:
            st.metric("İptal olasılığı", f"%{olasilik * 100:.0f}")
            st.progress(olasilik)
            if olasilik < 0.25:
                st.success("**Düşük risk**: Rezervasyonun gerçekleşmesi bekleniyor.")
            elif olasilik < 0.5:
                st.warning("**Orta risk**: Giriş tarihine yakın bir hatırlatma göndermek faydalı olabilir.")
            else:
                st.error("**Yüksek risk**: Depozito istemek veya teyit almak düşünülebilir.")
            st.markdown(
                f"**Model kararı:** {'İptal edilecek' if iptal_karari else 'Gerçekleşecek'} "
                f"(karar eşiği %{esik * 100:.0f})"
            )
            st.caption(
                "Karşılaştırma için: veri setindeki genel iptal oranı %28. "
                "Risk seviyeleri: %25'in altı düşük, %25-50 orta, %50 ve üstü yüksek. "
                + (f"Fiyat girilmediği için tipik fiyat kullanıldı: {adr:.0f} €." if fiyat_tipik else "")
            )

        with k2:
            st.markdown("**Bu tahmini en çok etkileyen faktörler**")
            if "aciklama_pipeline" in paket:
                katki = katkilari_hesapla(satir)
                en_etkili = katki.reindex(katki.abs().sort_values(ascending=False).index).head(6)
                tablo = pd.DataFrame({
                    "Faktör": [OZELLIK_ADLARI.get(a, a) for a in en_etkili.index],
                    "Etki": ["▲ riski artırıyor" if v > 0 else "▼ riski azaltıyor" for v in en_etkili],
                    "Büyüklük": en_etkili.abs().round(2).values,
                })
                st.dataframe(tablo, hide_index=True, width="stretch")
                st.caption(
                    "Değerler SHAP katkılarıdır: her faktörün, bu rezervasyonun riskini ORTALAMA bir "
                    "rezervasyona göre ne kadar yukarı (▲) veya aşağı (▼) ittiğini gösterir. "
                    "Örneğin özel istek sayısı 0 ise, istekte bulunan ortalama müşteriye göre riski artırır."
                )
            else:
                onem = paket["onem"].head(6)
                st.dataframe(onem.rename("Önem"), width="stretch")
                st.caption("Seçilen model için tahmine özel açıklama yok; genel özellik önemleri gösteriliyor.")

# --------------------------- Karşılaştırma sekmesi --------------------------
with sekme_karsilastirma:
    st.subheader("Üç modelin test seti sonuçları")
    st.markdown(
        "Modeller 68.785 rezervasyonla eğitildi ve hiç görmedikleri 17.197 rezervasyonda test edildi. "
        "**Baseline** varsayılan ayarları, **Optimize** ise RandomizedSearchCV ile bulunan en iyi ayarları gösteriyor. "
        "**Otoparksız** satırı, sızıntı şüphesi olan otopark özelliği çıkarılarak eğitilen modeli; **Final** ise "
        "bu modelin kalibre edilmiş ve karar eşiği ayarlanmış halini (uygulamada kullanılan model) gösteriyor. "
        "Ana metrik: **F1** (iptal sınıfı)."
    )
    sonuclar = paket["sonuclar"].reset_index()
    st.dataframe(
        sonuclar.style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]})
        .highlight_max(subset=["F1", "ROC-AUC"], color="#d4edda"),
        hide_index=True, width="stretch",
    )

    st.markdown("**Test F1 skoru**")
    grafik = sonuclar.assign(Etiket=sonuclar["Model"] + " - " + sonuclar["Ayar"]).set_index("Etiket")["F1"]
    st.bar_chart(grafik, y_label="F1", horizontal=True)

    # Notebook'lar çalıştırıldıysa kaydettikleri grafikleri de göster
    sekil_klasoru = KOK / "reports" / "figures"
    sekiller = {
        "Confusion matrix": "11_confusion_matrix.png",
        "ROC eğrileri": "12_roc.png",
        "XGBoost özellik önemi (otoparklı model)": "13_ozellik_onemi.png",
        "Kalibrasyon: önce ve sonra": "15_kalibrasyon.png",
    }
    mevcut = {baslik: sekil_klasoru / dosya for baslik, dosya in sekiller.items()
              if (sekil_klasoru / dosya).exists()}
    if mevcut:
        for baslik, yol in mevcut.items():
            st.markdown(f"**{baslik}**")
            st.image(str(yol))
    else:
        st.info("Ek grafikler için önce notebooks/02_modelleme.ipynb'yi çalıştırın.")

# ------------------------------ Hakkında sekmesi ----------------------------
with sekme_hakkinda:
    st.subheader("Proje hakkında")
    st.markdown(
        """
**Problem:** Bir otel rezervasyonu yapıldığı anda, bu rezervasyonun iptal edilip edilmeyeceğini tahmin etmek
(ikili sınıflandırma). Otel, riskli rezervasyonlarda depozito isteyebilir veya kontrollü overbooking yapabilir.

**Veri:** Portekiz'deki iki otelin 2015-2017 arası 119.390 rezervasyonu. Temizlikten sonra 85.982 satır kaldı
(tekrar eden ve hatalı kayıtlar silindi).

**Yöntem:**
1. Keşifçi veri analizi (EDA) ve sızıntı yapan sütunların tespiti
2. scikit-learn Pipeline ile ön işleme: özellik türetme, eksik değer doldurma, aykırı değer kırpma, one-hot kodlama, ölçekleme
3. Üç model: Lojistik Regresyon, Random Forest, XGBoost
4. RandomizedSearchCV ve 5 katlı çapraz doğrulama ile hiperparametre optimizasyonu
5. Test setinde karşılaştırma: Accuracy, Precision, Recall, F1, ROC-AUC

**Final model:** XGBoost, otopark özelliği çıkarılarak eğitildi (veride otopark isteyen hiçbir rezervasyon iptal
edilmemiş; bu bilgi büyük ihtimalle girişte kaydediliyor, yani tahmin anında bilinemez). Olasılıklar isotonic
kalibrasyonla düzeltildi ve "iptal" kararı için eşik F1'e göre seçildi.

**Kısıtlar:** İade edilmeyen depozitolardaki yüksek iptal oranı bu veri setine özgü bir durum.
Formda sorulmayan alanlar, eğitim verisindeki en yaygın değerlerle doldurulur.
        """
    )
