---
title: "Otel Rezervasyon İptali Tahmini"
subtitle: "Makine Öğrenmesi Dönem Projesi Raporu"
---

| | |
|---|---|
| **Öğrenci** | [Ad Soyad] - [Öğrenci No] |
| **Tema** | Turizm |
| **Veri seti** | [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| **Kaynak kod** | [github.com/Aclmr/otel-iptal-tahmini](https://github.com/Aclmr/otel-iptal-tahmini) |
| **Tarih** | Aralık 2026 |

## Özet

Bu projede, bir otel rezervasyonunun yapıldığı anda iptal edilip edilmeyeceğini tahmin eden bir sınıflandırma modeli geliştirildi
ve bu model bir Streamlit web uygulamasına dönüştürüldü. Portekiz'deki iki otelin 119.390 rezervasyonu temizlendikten sonra
85.982 kayıt kaldı. Lojistik Regresyon, Random Forest ve XGBoost modelleri RandomizedSearchCV ile optimize edildi ve karşılaştırıldı.
En iyi model XGBoost oldu (test F1 = 0,706, ROC-AUC = 0,898). Analiz sırasında otopark talebi özelliğinin bir veri sızıntısı olduğu
tespit edildi ve bu özellik modelden çıkarıldı. Ardından olasılıklar kalibre edildi ve karar eşiği F1'e göre ayarlandı. Web uygulamasında
kullanılan final modelin test performansı F1 = 0,690, ROC-AUC = 0,883'tür.

## 1. Problem tanımı

Otel rezervasyonlarının önemli bir kısmı iptal ediliyor. Son anda yapılan iptaller boş oda ve gelir kaybı anlamına geliyor.
Rezervasyon anında iptal riski tahmin edilebilirse otel, yüksek riskli rezervasyonlar için depozito isteyebilir,
müşteriye hatırlatma gönderebilir ya da kontrollü overbooking yapabilir.

- **Görev:** İkili sınıflandırma. Hedef değişken `is_canceled` (1 = iptal, 0 = gerçekleşti).
- **Tahmin anı:** Rezervasyonun yapıldığı an. Bu nedenle o anda bilinemeyecek her bilgi modelden çıkarılmalıdır.
- **Ana metrik:** İptal sınıfı için **F1**. Sınıflar dengesiz olduğundan accuracy yanıltıcı olabilir. Ayrıca eşikten bağımsız
  bir ölçü olarak **ROC-AUC**, hata türlerini yorumlamak için **precision**, **recall** ve **confusion matrix** kullanıldı.

## 2. Veri seti

Veri seti, Antonio, Almeida ve Nunes (2019) tarafından yayımlanan ve Kaggle'da paylaşılan *Hotel Booking Demand* veri setidir.
Bir şehir oteli (City Hotel) ve bir tatil otelinin (Resort Hotel) Temmuz 2015 - Ağustos 2017 arasındaki 119.390 rezervasyonunu ve
32 sütunu içerir. Sütunlar şu gruplara ayrılabilir:

| Grup | Örnek sütunlar |
|---|---|
| Otel ve zaman | `hotel`, `lead_time`, `arrival_date_month` |
| Konaklama | `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `meal` |
| Müşteri ve kanal | `country`, `market_segment`, `distribution_channel`, `customer_type`, `agent` |
| Geçmiş davranış | `previous_cancellations`, `previous_bookings_not_canceled`, `booking_changes` |
| Oda ve ödeme | `reserved_room_type`, `deposit_type`, `adr` (ortalama gecelik fiyat) |
| Talepler | `required_car_parking_spaces`, `total_of_special_requests` |
| Rezervasyon sonucu | `reservation_status`, `reservation_status_date` |

## 3. Keşifçi veri analizi

Ham veride iptal oranı %37'dir. Öne çıkan bulgular:

- **Otel tipi:** Şehir otelinde iptal oranı %41,7, tatil otelinde %27,8.
- **Lead time:** İptal edilen rezervasyonlar medyan 113 gün önceden, gerçekleşenler 45 gün önceden yapılmış.
  Uzun süre önce yapılan rezervasyonlarda planların değişme ihtimali daha yüksek.
- **Depozito tipi:** İade edilmeyen (Non Refund) depozitolu rezervasyonların %99,4'ü iptal edilmiş. İlk bakışta ters görünen bu durum,
  bu kategorinin büyük ölçüde gruplar ve tur operatörleri tarafından toplu yapılıp sonra toplu iptal edilen rezervasyonlardan
  oluşmasıyla açıklanıyor. Yani bireysel müşteri davranışını değil, bu veri setine özgü bir durumu yansıtıyor.
- **Pazar segmenti:** Gruplar (%61) ve online acenteler (%37) yüksek, doğrudan (%15) ve kurumsal (%19) rezervasyonlar düşük iptal oranına sahip.
- **Özel istekler ve otopark:** Özel istekte bulunan müşteriler daha az iptal ediyor. Otopark talep eden 7.289 rezervasyonun
  **hiçbiri** iptal edilmemiş. Bu durum ileride sızıntı olarak ele alındı (Bölüm 8).
- **Önceki iptaller:** Daha önce iptal etmiş müşterilerin %92'si yine iptal etmiş.

![Lead time ve iptal](figures/03_lead_time.png){width=48%} ![Depozito tipine göre iptal oranı](figures/04_depozito.png){width=48%}

![Sayısal özelliklerin hedefle korelasyonu](figures/09_korelasyon.png){width=62%}

**Veri kalitesi sorunları:**

| Sorun | Miktar |
|---|---|
| `company` eksik | 112.593 satır (%94) |
| `agent` eksik | 16.340 satır (%14) |
| `country` eksik | 488 satır |
| Misafir sayısı 0 | 180 satır |
| Negatif / uçuk `adr` | 1 negatif, 1 adet 5.400 € |
| Birebir tekrar eden satır | 31.994 (%26,8) |

**Sızıntı kontrolü:** `reservation_status` sütunu hedefle birebir aynı bilgiyi taşıyor (Canceled / No-Show ise her zaman iptal,
Check-Out ise her zaman gerçekleşti). `reservation_status_date` iptal tarihini içeriyor. `assigned_room_type` ise müşteri
otele geldiğinde belli oluyor. Bu üç sütun rezervasyon anında bilinemeyeceği için modelden çıkarıldı.

## 4. Veri ön işleme

Ön işleme iki katmanda yapıldı. Kod, hem modelleme notebook'u hem de web uygulaması tarafından kullanılan `src/ozellikler.py` dosyasındadır.
Böylece eğitimde ve tahmin anında birebir aynı dönüşümler uygulanır.

**a) Satır temizliği (train/test bölmesinden önce, bir kez):**
sızıntı sütunlarının atılması, birebir tekrar eden satırların, misafir sayısı 0 olan satırların ve hatalı fiyatların silinmesi.
Sonuçta **119.390 satırdan 85.982 satır** kaldı.

Tekrar eden satırların silinmesi kritik bir karardır. Aynı satırın bir kopyası eğitim setine, diğeri test setine düşerse model test
örneğini ezberden bilir ve skor olduğundan yüksek görünür. Tekrarlar silindikten sonra iptal oranı **%37'den %27,6'ya** düştü.
Bu da tekrar eden kayıtların büyük çoğunluğunun iptal edilmiş toplu rezervasyonlar olduğunu gösterir.

**b) scikit-learn Pipeline (her model için aynı):**

1. **Özellik türetme** (`FunctionTransformer`): `total_nights`, `total_guests`, `has_kids`, `has_agent` (acente boşluğu bilgi taşıdığı için
   numara yerine var/yok bayrağı), `arrival_month` (ay ismi → 1-12), `country_group` (en sık 10 ülke + "Other").
   Eksik `children` 0 ile, eksik `country` "Unknown" ile dolduruldu. `company`, `agent` numarası, yıl ve gün bilgileri kullanılmadı.
2. **Sayısal sütunlar:** medyan ile eksik doldurma → `lead_time` ve `adr` için üst %1 sınırına kırpma (winsorize; sınır eğitim verisinden
   öğrenilen özel bir dönüştürücüyle hesaplanır) → `StandardScaler`.
3. **Kategorik sütunlar:** en sık değerle doldurma → `OneHotEncoder(handle_unknown="ignore")`.

28 ham sütun bu işlemlerden sonra modele 66 sütun olarak giriyor. Pipeline kullanmanın iki faydası var. Birincisi, çapraz doğrulamada
ölçekleme ve kırpma gibi istatistiklerin sadece eğitim katmanından öğrenilmesini sağlayarak sızıntıyı önler. İkincisi, kaydedilen model
dosyası ön işlemeyi de içerdiği için web uygulaması ham form verisini doğrudan kullanabilir.

**Bölme:** %80 eğitim (68.785), %20 test (17.197), sınıf oranı korunarak (`stratify`). Model seçimi ve optimizasyon sadece eğitim setinde,
5 katlı stratified çapraz doğrulamayla yapıldı. Test seti yalnızca son değerlendirmede kullanıldı.

## 5. Model geliştirme

Birbirinden farklı mantıkla çalışan üç algoritma seçildi:

| Model | Mantık | Güçlü yanı | Zayıf yanı |
|---|---|---|---|
| **Lojistik Regresyon** | Özelliklerin ağırlıklı toplamını sigmoid ile olasılığa çevirir | Yorumlanabilir katsayılar, hızlı | Sadece doğrusal ilişkiler, ölçeklemeye duyarlı |
| **Random Forest** | Rastgele veri ve özellik alt kümeleriyle eğitilen yüzlerce ağacın ortalaması (*bagging*) | Doğrusal olmayan ilişkiler, ezbere karşı dirençli | Büyük model, derin ağaçlar ezberleyebilir |
| **XGBoost** | Her yeni ağacın önceki ağaçların hatalarını düzelttiği sıralı ağaçlar (*boosting*) | Tablo verilerinde genelde en yüksek doğruluk | Çok sayıda hiperparametre |

Varsayılan ayarlarla 5 katlı çapraz doğrulama sonuçları (baseline):

| Model | CV F1 | CV ROC-AUC |
|---|---|---|
| Lojistik Regresyon | 0,534 | 0,828 |
| Random Forest | 0,649 | 0,880 |
| XGBoost | 0,665 | 0,889 |

## 6. Hiperparametre optimizasyonu

Optimizasyon için **RandomizedSearchCV** (5 katlı CV, skor: F1) kullanıldı. GridSearch tüm kombinasyonları denediği için parametre sayısı
arttıkça maliyeti katlanarak büyür. Rastgele arama ise aynı bütçeyle önemli parametrelerin her birinde çok daha fazla farklı değer dener
(Bergstra ve Bengio, 2012). Azınlık sınıfı olan iptallerin daha iyi yakalanması için sınıf ağırlıklandırma da bir hiperparametre olarak
aramaya eklendi.

| Model | Arama uzayı | Deneme | Süre | En iyi parametreler | CV F1 |
|---|---|---|---|---|---|
| Lojistik Regresyon | `alpha` (log-uniform 10⁻⁴-10), `l1_ratio` {0; 0,5; 1}, `class_weight` | 20 | 40 sn | alpha ≈ 0,0002, L2, balanced | 0,618 |
| Random Forest | `n_estimators` 100-400, `max_depth` {None, 10, 20, 30}, `min_samples_leaf` 1-10, `max_features`, `class_weight` | 15 | 366 sn | 317 ağaç, derinlik 30, min_leaf 2, max_features 0,3, balanced | 0,695 |
| XGBoost | `n_estimators` 200-800, `learning_rate` (log-uniform 0,01-0,3), `max_depth` 3-10, `subsample`, `colsample_bytree`, `scale_pos_weight` | 25 | 159 sn | 587 ağaç, lr ≈ 0,024, derinlik 10, subsample 0,77, colsample 0,95, scale_pos_weight ≈ 2,6 | 0,700 |

*Not: scikit-learn 1.10 ile lojistik regresyondaki `C` parametresi `alpha` olarak değişti (`C = 1/alpha`).*

Üç model de sınıf ağırlıklandırmayı seçti. Optimizasyonun sağladığı kazancın büyük kısmı bu ayardan geliyor.

## 7. Model değerlendirme ve karşılaştırma

Test seti sonuçları:

| Model | Ayar | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Lojistik Regresyon | Baseline | 0,785 | 0,669 | 0,437 | 0,529 | 0,832 |
| Random Forest | Baseline | 0,826 | 0,728 | 0,590 | 0,652 | 0,881 |
| XGBoost | Baseline | 0,830 | 0,727 | 0,611 | 0,664 | 0,889 |
| Lojistik Regresyon | Optimize | 0,742 | 0,522 | 0,773 | 0,623 | 0,832 |
| Random Forest | Optimize | 0,818 | 0,642 | 0,771 | 0,700 | 0,893 |
| **XGBoost** | **Optimize** | 0,815 | 0,628 | **0,806** | **0,706** | **0,898** |

![Test F1 karşılaştırması](figures/10_f1_karsilastirma.png){width=60%}

![Confusion matrix (optimize modeller)](figures/11_confusion_matrix.png){width=95%}

![ROC eğrileri](figures/12_roc.png){width=50%}

**Ezber (overfitting) kontrolü:**

| Model | Eğitim F1 | Test F1 | Fark |
|---|---|---|---|
| Lojistik Regresyon | 0,619 | 0,623 | -0,004 |
| Random Forest | 0,903 | 0,700 | 0,202 |
| XGBoost | 0,805 | 0,706 | 0,099 |

**Yorumlar:**

1. **Ağaç modelleri doğrusal modelden belirgin şekilde iyi.** İptal riski, özelliklerin doğrusal toplamıyla değil, birbirleriyle olan
   kombinasyonlarıyla belirleniyor (örneğin uzun lead time, depozitosuz ödeme ve online acente bir arada). Lojistik regresyonun
   eğitim ve test skorlarının aynı olması, modelin ezber yapmadığını ama bu karmaşık ilişkileri öğrenmeye kapasitesinin yetmediğini
   (*underfitting*) gösteriyor.
2. **Boosting, bagging'i az farkla geçti.** XGBoost hem en yüksek skoru verdi hem de Random Forest'a göre daha az ezber yaptı
   (fark 0,10'a karşı 0,20). Random Forest'taki büyük farkın sebebi derin ağaçların (`max_depth=30`) eğitim verisini ezberlemesi.
   Ancak yüzlerce ağacın ortalaması sayesinde test performansı yine de yüksek kaldı.
3. **Optimizasyonun etkisi** en çok lojistik regresyonda görüldü (F1 +0,09). Ağaç modellerinde kazanç daha küçük (+0,04 ile +0,05),
   çünkü varsayılan ayarları zaten makul. Ulaşılabilir performansın bir tavanı da var: aynı özelliklere sahip iki müşteriden biri
   iptal edip diğeri etmiyorsa, bu ayrımı hiçbir ayar sağlayamaz.
4. **Accuracy düştü ama F1 arttı.** Sınıf ağırlıklandırma modeli iptal sınıfına daha çok "evet" demeye itiyor. Bu da recall'u artırırken
   precision ve accuracy'yi düşürüyor. Accuracy'nin bu problemde neden ana metrik olarak seçilmediğinin somut bir örneği.
5. **Precision ve recall arasındaki denge bir iş kararıdır.** Kaçırılan iptal boş oda demek, yanlış alarm ise müşteriden gereksiz yere
   depozito istemek demek. Otel için hangisinin daha maliyetli olduğuna göre karar eşiği değiştirilebilir.

**Önemli özellikler:** XGBoost'un özellik önemi ve lojistik regresyon katsayıları aynı özellikleri öne çıkarıyor:
otopark talebi, depozito tipi, pazar segmenti, ülke (Portekiz'den yapılan yerli rezervasyonlar daha riskli), önceki iptaller ve özel istekler.

![XGBoost özellik önemi (otoparklı model)](figures/13_ozellik_onemi.png){width=48%} ![Lojistik regresyon katsayıları](figures/14_lr_katsayilar.png){width=48%}

## 8. Sızıntı düzeltmesi ve olasılık kalibrasyonu

Web uygulaması test edilirken iki sorun fark edildi:
(1) otopark seçildiğinde sonuç her zaman %0 çıkıyordu; (2) otopark seçilmediğinde sıradan rezervasyonlar bile %80-90 gibi
gerçekçi olmayan olasılıklar alıyordu.

**Otopark sızıntısı:** Eğitim verisinde otopark isteyen hiçbir rezervasyon iptal edilmemiş ve model bunu istisnasız bir kural olarak öğrenmiş.
Bu özellik, özellik öneminde açık ara birinci sıradaydı. En olası açıklama, otopark bilgisinin müşteri otele geldiğinde kaydedilmesi.
Yani bu bilgi tahmin anında bilinemez. Özellik çıkarıldı ve XGBoost aynı arama ayarlarıyla yeniden optimize edildi (ablation):
test F1 **0,706'dan 0,690'a**, ROC-AUC **0,898'den 0,883'e** düştü. Bu küçük düşüş, modelin gerçek hayattaki performansının
daha dürüst bir ölçüsüdür.

**Kalibrasyon:** Sınıf ağırlıklandırma (`scale_pos_weight ≈ 2,6`) F1'i artırırken `predict_proba` çıktılarını yukarı kaydırıyor.
Model test setinde ortalama **%37,0** iptal tahmin ederken gerçek oran **%27,6** idi. Bunu düzeltmek için iki adım uygulandı:

1. `CalibratedClassifierCV` (isotonic): Modelin skorlarını, çapraz doğrulama tahminlerinden öğrenilen sıralamayı koruyan bir fonksiyonla
   gerçek olasılıklara çevirir.
2. `TunedThresholdClassifierCV`: "İptal" kararı için 0,5 yerine F1'i en yüksek yapan eşiği çapraz doğrulamayla seçer. Seçilen eşik **0,343**.

| | Ortalama tahmin | Gerçek oran | Brier skoru |
|---|---|---|---|
| Kalibrasyon öncesi | %37,0 | %27,6 | 0,1334 |
| Kalibrasyon sonrası | **%27,8** | %27,6 | **0,1199** |

![Kalibrasyon eğrisi: önce ve sonra](figures/15_kalibrasyon.png){width=50%}

**Final model** (otoparksız, kalibre, eşik 0,343): Accuracy 0,808, Precision 0,623, Recall 0,774, **F1 0,690**, **ROC-AUC 0,883**.
Bu model F1'i korurken gerçekçi olasılıklar üretiyor ve web uygulamasında kullanılıyor.

## 9. Web uygulaması

Uygulama **Streamlit** ile geliştirildi (`app/app.py`). Başlatma komutu: `streamlit run app/app.py`. Üç sekmeden oluşur:

- **Tahmin:** Kullanıcı rezervasyon bilgilerini (otel tipi, lead time, ay, gece sayıları, misafir sayıları, ülke, müşteri tipi, önceki iptaller,
  rezervasyon kanalı, depozito tipi, gecelik fiyat, özel istek sayısı) Türkçe bir forma girer. Uygulama iptal olasılığını, risk seviyesini
  (düşük < %25 ≤ orta < %50 ≤ yüksek), model kararını ve **bu tahmini en çok etkileyen faktörleri** gösterir.
- **Model karşılaştırma:** Tüm modellerin test sonuçları ve grafikler.
- **Hakkında:** Problem, yöntem ve kısıtlar.

**Çalışma mantığı:**

1. Model paketi (`models/model.pkl`) `joblib` ile bir kez yüklenir ve `@st.cache_resource` ile önbelleğe alınır. Streamlit her etkileşimde
   betiği baştan çalıştırdığı için bu önbellekleme gereklidir.
2. Form Türkçe etiketler gösterir. Bunlar veri setindeki değerlere çevrilir ("Şehir oteli" → "City Hotel"). Dağıtım kanalı, seçilen pazar
   segmentinden tutarlı biçimde türetilir.
3. Formda sorulmayan sütunlar, eğitim verisindeki en sık değer veya medyanla doldurulur. Fiyat boş bırakılırsa seçilen otel ve ay için
   eğitim verisindeki medyan fiyat kullanılır.
4. Oluşan tek satırlık tablo doğrudan modele verilir. Ön işleme pipeline'ın içinde olduğu için ayrıca dönüşüm gerekmez.
   `predict_proba` kalibre edilmiş olasılığı, `predict` ise ayarlanmış eşiğe göre kararı verir.
5. **Tahmine özel açıklama:** XGBoost'un `pred_contribs` özelliğiyle her özelliğin bu tahmine katkısı (SHAP değerleri) hesaplanır.
   One-hot sütunların katkıları orijinal sütun altında toplanır ve en etkili 6 faktör gösterilir. Özellik önemi tüm veri için genel bir
   sıralama verirken, SHAP tek bir rezervasyon için hangi özelliğin riski ne kadar artırıp azalttığını gösterir.

## 10. Kısıtlar ve gelecek çalışmalar

- **Veri setine özgü ilişkiler:** Non Refund depozitolardaki yüksek iptal oranı genellenebilir bir müşteri davranışı değil. Model başka bir otelde
  bu özelliğe fazla güvenebilir.
- **Fiyata keskin tepki:** Derin ağaçlar (derinlik 10) dar fiyat aralıklarına özel kurallar öğrenebiliyor. Örneğin benzer bir rezervasyonda
  70 € ile 100 € arasında tahmin, gerçek veride görülenden daha sert değişiyor. XGBoost'un *monotonic constraint* özelliği ya da daha sığ ağaçlar
  bu davranışı yumuşatabilir.
- **Varsayılan değerler:** Formda sorulmayan alanlar tipik değerlerle doldurulduğu için tahmin, bu alanlarda tipik olmayan rezervasyonlarda daha az isabetli olabilir.
- **Kaggle karşılaştırması:** Tekrar eden satırlar silindiği için skorlar, bu veri setiyle yapılan birçok çalışmada raporlanan %85-90 accuracy değerlerinden düşüktür.
  Ancak modelin yeni rezervasyonlardaki gerçek performansını daha dürüst yansıtır.
- **Gelecek çalışmalar:** Zaman bazlı bölme (geçmiş veriyle eğitip gelecek dönemle test etme), maliyet duyarlı eşik seçimi, ek özellikler (tatil günleri, etkinlikler).

## 11. Sonuç

Otel rezervasyonlarının iptal riskini tahmin eden uçtan uca bir makine öğrenmesi sistemi geliştirildi: veri analizi, sızıntı kontrolü ve ön işleme,
üç algoritmanın optimizasyonu ve karşılaştırılması, kalibrasyon ve web uygulaması. En iyi sonucu XGBoost verdi.
Projenin en önemli dersi, yüksek skorun tek başına yeterli olmadığı oldu. Tekrar eden satırlar ve otopark gibi sızıntılar
skoru yapay olarak yükseltiyordu. Bunları gidermek skoru biraz düşürdü ama gerçekte kullanılabilecek, olasılıkları güvenilir bir model ortaya çıktı.

## Kaynaklar

- Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41-49. <https://doi.org/10.1016/j.dib.2018.11.126>
- Mostipak, J. *Hotel Booking Demand* (Kaggle veri seti). <https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand>
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281-305.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD '16*, 785-794.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
- Pedregosa, F. ve ark. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825-2830.
