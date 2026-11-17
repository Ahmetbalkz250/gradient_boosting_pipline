# Data Classification & Feature Engineering(XGBoost & LightGBM)

Bu repo; **XGBoost**, **LightGBM** ve **Random Forest** algoritmalarını, özel `Scikit-learn` dönüştürücüleri (`Transformer`) ile veri sızıntısından (data leakage) arındırılmış bir `Pipeline` mimarisi içinde uygulamak amacıyla oluşturulmuş kişisel öğrenme ve mühendislik arşividir.

Çalışma kapsamında klasik **Titanic** veri seti üzerinde keşifsel veri analizi (EDA), alan bilgisine dayalı manuel özellik mühendisliği (Feature Engineering) ve düzenli (regularized) ağaç tabanlı modellerin çapraz doğrulama (Cross-Validation) performansları karşılaştırılmıştır.

---

## Proje Yapısı

```text
├── model.py            # Özel Scikit-learn Transformer, Pipeline ve model eğitim/değerlendirme betiği
├── titanic_rapor.py    # Keşifsel Veri Analizi (EDA) ve istatistiksel kırılım raporu betiği
├── requirements.txt    # Proje bağımlılıkları
└── README.md           # Proje dokümantasyonu
```

> **Geliştirme Notu (AI-Human İş Bölümü):** Veri setindeki dağılımları ve hayatta kalma kırılımlarını hızla raporlayan `titanic_rapor.py` betiği **Google Antigravity IDE (Argon Agent)** kullanılarak üretilmiştir. Rapordan elde edilen istatistiksel bulgular yorumlanarak kurgulanan özellik mühendisliği adımları, sızıntısız `Pipeline` mimarisi ve model hiperparametre ayarları ise `model.py` dosyasında manuel olarak sadeleştirilip uygulanmıştır.

---

## Uygulanan Özellik Mühendisliği (Feature Engineering)

Ham veri setindeki eksik kayıtları yönetmek ve ağaç tabanlı modellere daha güçlü ayrıştırıcı sinyaller sunmak için özel `TitanicOnIsleme(BaseEstimator, TransformerMixin)` sınıfı içinde şu dönüşümler uygulanmıştır:

* **Cinsiyet × Bilet Sınıfı Etkileşimi (`sex_pclass`):** Kadın ve erkek yolcuların kabin sınıflarına göre hayatta kalma oranlarındaki keskin farkı yakalamak için iki değişken sıralı tek bir etkileşim özelliğinde birleştirildi.
* **Unvan Çıkarımı (`Title`):** Yolcu isimlerinden ayıklanan unvanlar (`Mr`, `Mrs`, `Miss`, `Master` ve nadir unvanlar `Rare`) gruplanarak yaş ve sosyal statü sinyali güçlendirildi.
* **Kabin Güvertesi (`Deck`) ve Kayıt Durumu (`Cabin`):** Kabin kodlarının baş harflerinden yolcunun gemideki güverte katmanı (`A-B-C`, `D-E`, `F-G`, `U/T`) çıkarıldı; ayrıca kabin bilgisinin varlığı ikili (binary) özellik olarak eklendi.
* **Bilet Grubu ve Kişi Başı Ücret (`TicketCount`, `KisiBasiFare`):** Aynı bilet numarasıyla seyahat eden aile/arkadaş gruplarının büyüklüğü hesaplanarak toplam bilet ücreti grup kişi sayısına bölündü.
* **Aile Büyüklüğü ve Yalnızlık (`FamilySize`, `YalnizMi`):** `SibSp` ve `Parch` değişkenlerinden toplam aile büyüklüğü ve yalnız seyahat etme durumu türetildi.
* **Yaş Segmentasyonu (`Age`):** Eksik yaş kayıtları ayrı bir kategori olarak korunurken bilinen yaşlar hayatta kalma eğilimlerine göre segmentlendi.

---

## Model Mimarisi ve 5-Fold Stratified CV Sonuçları

Küçük ölçekli tablosal veride aşırı öğrenmeyi (overfitting) engellemek amacıyla modeller `max_depth=3`, `learning_rate=0.04`, `subsample=0.8`, `colsample_bytree=0.8` ile `L1/L2` (`reg_alpha`, `reg_lambda`) düzenlileştirme parametreleriyle sınırlandırılmıştır.

Tüm ön işleme adımları `Pipeline` içine alınarak **5-Fold Stratified Cross-Validation** ile değerlendirildiğinde elde edilen sonuçlar:

| Model | 5-Fold CV Accuracy | Weighted F1 | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **XGBClassifier** | **%83.39 (±%0.78)** | **%83.16** | **0.8808** |
| RandomForestClassifier | %82.94 (±%0.94) | %82.68 | 0.8737 |
| VotingClassifier (Soft) | %82.60 (±%1.03) | %82.33 | 0.8773 |
| LGBMClassifier | %82.38 (±%0.94) | %82.14 | 0.8833 |

---

## Kurulum ve Çalıştırma

1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
2. Eğitim ve çapraz doğrulama sürecini başlatın:
   ```bash
   python model.py
   ```

---

*Not: Bu çalışmada geliştirilen model, deneme amacıyla gönderilen Kaggle Titanic Public Leaderboard değerlendirmesinde **0.78229** doğruluk skoru elde ederek **11.282** katılımcı arasında **3.272.** sırada (**Top %29**) yer almıştır.*