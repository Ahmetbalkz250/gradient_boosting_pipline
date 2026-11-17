import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# --- 1. YARDIMCI FONKSİYONLAR ---

def yas_grupla(age):
    """Yaş değerini hayatta kalma oranlarına göre 0-5 arası kodlar."""
    if pd.isna(age):
        return 0  # Yaş Yok (NaN)
    elif age < 12:
        return 5  # 0-11 (Çocuk)
    elif age < 18:
        return 4  # 12-17 (Genç)
    elif age < 30:
        return 1  # 18-29 (Genç Yetişkin)
    elif age < 50:
        return 3  # 30-49 (Yetişkin)
    else:
        return 2  # 50+ (İleri Yaş)


def unvan_cikar_ve_kodla(name_sutunu):
    """İsim sütunundan unvanları ayıklar ve hayatta kalma sırasına göre kodlar."""
    unvanlar = name_sutunu.fillna("").str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()

    # Eş anlamlı unvanları birleştir
    unvanlar = unvanlar.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})

    # Ana 4 unvan dışındakileri 'Rare' yap
    ana_unvanlar = ["Mrs", "Miss", "Master", "Mr"]
    unvanlar = unvanlar.where(unvanlar.isin(ana_unvanlar), "Rare")

    unvan_sozlugu = {"Mrs": 4, "Miss": 3, "Master": 2, "Rare": 1, "Mr": 0}
    return unvanlar.map(unvan_sozlugu).astype(int)


def guverte_cikar_ve_kodla(cabin_sutunu):
    """Cabin sütununun ilk harfinden güverte grubunu çıkarır ve hayatta kalma sırasına göre kodlar."""
    temiz_kabin = cabin_sutunu.replace(r"^\s*$", np.nan, regex=True).fillna("U")
    ilk_harfler = temiz_kabin.astype(str).str.strip().str[0]

    guverte_sozlugu = {
        "A": 3, "B": 3, "C": 3,  # En üst grup
        "D": 2, "E": 2,          # Orta grup
        "F": 1, "G": 1,          # Alt güverte
        "U": 0, "T": 0,          # Bilinmeyen / en düşük
    }

    guverte_kodlari = []
    for harf in ilk_harfler:
        if harf in guverte_sozlugu:
            guverte_kodlari.append(guverte_sozlugu[harf])
        else:
            guverte_kodlari.append(0)
    return guverte_kodlari


def temel_modelleri_olustur():
    """Overfitting korumalı (frenli) XGBClassifier, LGBMClassifier ve RandomForestClassifier döndürür."""
    xgb_model = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="logloss"
    )

    lgbm_model = LGBMClassifier(
        n_estimators=150,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=15,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1
    )

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=3,
        random_state=42
    )

    return xgb_model, lgbm_model, rf_model


# --- 2. ÖZEL ÖN İŞLEME DÖNÜŞTÜRÜCÜSÜ (TRANSFORMER) ---

class TitanicOnIsleme(BaseEstimator, TransformerMixin):
    """Veri sızıntısını (Data Leakage) önleyen özel Scikit-learn dönüştürücüsü."""

    def __init__(self, bilet_sayimlari=None):
        self.bilet_sayimlari = bilet_sayimlari

    def fit(self, X, y=None):
        # Fare medyanını yalnızca eğitim verisinden öğrenir
        self.fare_medyani_ = X["Fare"].median()

        # Ortak train+test bilet havuzu verilmişse onu kullanır, yoksa eğitim verisinden sayar
        if self.bilet_sayimlari is not None:
            self.ticket_sayimlari_ = self.bilet_sayimlari
        else:
            bilet_metin = X["Ticket"].fillna("").astype(str).str.strip()
            self.ticket_sayimlari_ = bilet_metin.value_counts().to_dict()
        return self

    def transform(self, X):
        df = X.copy()

        # 1. Cinsiyet dönüşümü (female: 1, male: 0)
        cinsiyet_metin = df["Sex"].str.strip()
        df["Sex"] = cinsiyet_metin.map({"female": 1, "male": 0}).astype(int)

        # 2. Sex ve Pclass etkileşimi (1. sınıf kadın: 5 -> 3. sınıf erkek: 0)
        etkilesim_sozlugu = {
            ("female", 1): 5,
            ("female", 2): 4,
            ("female", 3): 3,
            ("male", 1): 2,
            ("male", 2): 1,
            ("male", 3): 0,
        }
        sex_pclass_listesi = []
        for cinsiyet, sinif in zip(cinsiyet_metin, df["Pclass"]):
            sex_pclass_listesi.append(etkilesim_sozlugu[(cinsiyet, sinif)])
        df["sex_pclass"] = sex_pclass_listesi

        # 3. Embarked limanı (eksik değerleri 'C' yap ve C:2, Q:1, S:0 kodla)
        df["Embarked"] = df["Embarked"].fillna("C").str.strip()
        df["Embarked"] = df["Embarked"].map({"C": 2, "Q": 1, "S": 0}).astype(int)

        # 4. Yaş gruplama
        df["Age"] = df["Age"].apply(yas_grupla).astype(int)

        # 5. Unvan çıkarma ve kodlama
        df["Title"] = unvan_cikar_ve_kodla(df["Name"])

        # 6. Kabin güvertesi (Deck) ve kabin doluluk durumu (Cabin)
        df["Deck"] = guverte_cikar_ve_kodla(df["Cabin"])
        df["Cabin"] = df["Cabin"].notna().astype(int)

        # 7. Aile büyüklüğü, yalnızlık durumu, Fare doldurma ve bilet grup özellikleri
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["YalnizMi"] = (df["FamilySize"] == 1).astype(int)
        df["Fare"] = df["Fare"].fillna(self.fare_medyani_)

        bilet_metin = df["Ticket"].fillna("").astype(str).str.strip()
        df["TicketCount"] = bilet_metin.map(self.ticket_sayimlari_).fillna(1).astype(int)
        df["KisiBasiFare"] = df["Fare"] / df["TicketCount"]

        # İşimiz biten ham sütunları çıkar
        silinecekler = ["Name", "Ticket", "PassengerId"]
        mevcut_silinecekler = []
        for col in silinecekler:
            if col in df.columns:
                mevcut_silinecekler.append(col)
        df = df.drop(columns=mevcut_silinecekler)

        return df


# --- 3. ANA ÇALIŞMA BLOĞU ---

if __name__ == "__main__":
    # 3.1 Veri Okuma
    klasor = Path(__file__).resolve().parent
    try:
        train_df = pd.read_csv(klasor / "train.csv")
        test_df = pd.read_csv(klasor / "test.csv")
    except FileNotFoundError as hata:
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {hata.filename}")
    except Exception as hata:
        raise RuntimeError(f"CSV dosyaları okunurken hata oluştu: {hata}")

    X_train = train_df.drop(columns=["Survived"])
    y_train = train_df["Survived"]

    # Hedef (Survived) sızıntısı olmadan gerçek grup büyüklüğü için train + test Ticket havuzunu say
    tum_biletler = pd.concat([train_df["Ticket"], test_df["Ticket"]], ignore_index=True)
    tum_biletler = tum_biletler.fillna("").astype(str).str.strip()
    ortak_bilet_sayimlari = tum_biletler.value_counts().to_dict()

    # 3.2 Modellerin ve 3'lü Voting Ensemble Yapısının Kurulması
    xgb_tek, lgbm_tek, rf_tek = temel_modelleri_olustur()
    xgb_ortak, lgbm_ortak, rf_ortak = temel_modelleri_olustur()

    voting_model = VotingClassifier(
        estimators=[
            ("xgb", xgb_ortak),
            ("lgbm", lgbm_ortak),
            ("rf", rf_ortak),
        ],
        voting="soft"
    )

    modeller = {
        "XGBClassifier": Pipeline([
            ("on_isleme", TitanicOnIsleme(bilet_sayimlari=ortak_bilet_sayimlari)),
            ("model", xgb_tek),
        ]),
        "LGBMClassifier": Pipeline([
            ("on_isleme", TitanicOnIsleme(bilet_sayimlari=ortak_bilet_sayimlari)),
            ("model", lgbm_tek),
        ]),
        "RandomForestClassifier": Pipeline([
            ("on_isleme", TitanicOnIsleme(bilet_sayimlari=ortak_bilet_sayimlari)),
            ("model", rf_tek),
        ]),
        "VotingClassifier": Pipeline([
            ("on_isleme", TitanicOnIsleme(bilet_sayimlari=ortak_bilet_sayimlari)),
            ("model", voting_model),
        ]),
    }

    # 3.3 5-Fold Stratified Cross-Validation Kıyaslaması
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrikler = {
        "accuracy": "accuracy",
        "f1_weighted": "f1_weighted",
        "roc_auc": "roc_auc",
    }

    en_iyi_skor = 0.0
    en_iyi_model = None
    en_iyi_isim = ""

    print("--- 5-FOLD STRATIFIED CV SONUÇLARI ---")
    for isim, pipe in modeller.items():
        sonuclar = cross_validate(pipe, X_train, y_train, cv=cv, scoring=metrikler)
        tahmin_cv = cross_val_predict(pipe, X_train, y_train, cv=cv)
        karisiklik_matrisi = confusion_matrix(y_train, tahmin_cv)

        acc_ort = sonuclar["test_accuracy"].mean()
        acc_std = sonuclar["test_accuracy"].std()
        f1_ort = sonuclar["test_f1_weighted"].mean()
        auc_ort = sonuclar["test_roc_auc"].mean()

        print(f"\n[{isim}]")
        print(f"  Accuracy     : %{acc_ort * 100:.2f} (±%{acc_std * 100:.2f})")
        print(f"  Weighted F1  : %{f1_ort * 100:.2f}")
        print(f"  ROC-AUC      : {auc_ort:.4f}")
        print(f"  Confusion Matrix (TN, FP / FN, TP): {karisiklik_matrisi.tolist()}")

        if acc_ort > en_iyi_skor:
            en_iyi_skor = acc_ort
            en_iyi_model = pipe
            en_iyi_isim = isim

    print(f"\nKazanan Model: {en_iyi_isim} (Accuracy: %{en_iyi_skor * 100:.2f})")

    # 3.4 Kazanan Modeli Eğitme ve Submission Oluşturma
    en_iyi_model.fit(X_train, y_train)
    tahminler = en_iyi_model.predict(test_df)

    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": tahminler
    })
    submission.to_csv(klasor / "submission.csv", index=False)
    print("submission.csv başarıyla oluşturuldu!")
