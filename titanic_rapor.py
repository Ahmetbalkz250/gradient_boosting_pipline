#!/usr/bin/env python3
"""Kaggle Titanic veri seti (train.csv ve test.csv) için özet keşifsel veri analizi (EDA) raporu."""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

COLUMN_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "PassengerId": ("Kimlik", "Yolcu için benzersiz sıra numarası (ID)"),
    "Survived": (
        "Hedef Değişken",
        "Hayatta kalma durumu (0 = Hayır / Öldü, 1 = Evet / Kurtuldu) [yalnızca train.csv]",
    ),
    "Pclass": ("Kategorik (Sıralı)", "Bilet sınıfı / sosyo-ekonomik statü (1 = 1. Sınıf, 2 = 2. Sınıf, 3 = 3. Sınıf)"),
    "Name": ("Metin", "Yolcunun tam adı ve unvanı (Mr., Mrs., Miss. vb.)"),
    "Sex": ("Kategorik", "Cinsiyet (male = erkek, female = kadın)"),
    "Age": ("Sayısal (Sürekli)", "Yolcunun yaşı (yıl cinsinden; 1'den küçük değerler kesirlidir)"),
    "SibSp": ("Sayısal (Kesikli)", "Gemideki kardeş ve/veya eş sayısı"),
    "Parch": ("Sayısal (Kesikli)", "Gemideki ebeveyn ve/veya çocuk sayısı"),
    "Ticket": ("Kategorik / Metin", "Bilet numarası"),
    "Fare": ("Sayısal (Sürekli)", "Yolcunun ödediği bilet ücreti (İngiliz sterlini)"),
    "Cabin": ("Kategorik / Metin", "Kabin numarası"),
    "Embarked": (
        "Kategorik",
        "Biniş limanı (C = Cherbourg, Q = Queenstown, S = Southampton)",
    ),
}


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """CSV dosyasını okur; sütun adlarını ve satır sözlüklerini döndürür."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV başlık satırı bulunamadı: {path}")
        rows = list(reader)
        return list(reader.fieldnames), rows


def infer_column_type(values: list[str]) -> str:
    """Boş olmayan değerlere bakarak sütun veri tipini çıkarır ('int64', 'float64' veya 'object')."""
    non_empty = [v.strip() for v in values if v.strip() != ""]
    if not non_empty:
        return "object (tamamen boş)"

    is_int = True
    for v in non_empty:
        try:
            int(v)
        except ValueError:
            is_int = False
            break
    if is_int:
        return "int64"

    is_float = True
    for v in non_empty:
        try:
            val = float(v)
            if math.isnan(val) or math.isinf(val):
                is_float = False
                break
        except ValueError:
            is_float = False
            break
    if is_float:
        return "float64"

    return "object"


def percentile(sorted_vals: list[float], q: float) -> float:
    """Sıralı listede doğrusal enterpolasyon (pandas/numpy uyumlu) ile yüzdelik hesaplar."""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return sorted_vals[lower]
    frac = pos - lower
    return sorted_vals[lower] * (1.0 - frac) + sorted_vals[upper] * frac


def compute_numeric_stats(values: list[float]) -> dict[str, float]:
    """Sayısal liste için özet dağılım istatistiklerini hesaplar."""
    sorted_vals = sorted(values)
    count = len(sorted_vals)
    mean = statistics.fmean(sorted_vals)
    std = statistics.stdev(sorted_vals) if count > 1 else 0.0
    return {
        "count": float(count),
        "mean": mean,
        "std": std,
        "min": sorted_vals[0],
        "q25": percentile(sorted_vals, 0.25),
        "median": percentile(sorted_vals, 0.50),
        "q75": percentile(sorted_vals, 0.75),
        "max": sorted_vals[-1],
    }


def format_table(headers: list[str], rows: list[list[str]], right_align: set[int] | None = None) -> str:
    """Metin tablosunu sütun genişliklerine göre hizalar."""
    right_align = right_align or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for idx, cell in enumerate(cells):
            if idx in right_align:
                parts.append(cell.rjust(widths[idx]))
            else:
                parts.append(cell.ljust(widths[idx]))
        return " | ".join(parts)

    separator = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), separator]
    lines.extend(fmt_row(r) for r in rows)
    return "\n".join(lines)


def print_column_dictionary(columns: list[str]) -> None:
    """Sütunların ne anlama geldiğini tablo halinde yazdırır."""
    print("=" * 88)
    print("1. SÜTUN ANLAMLARI (VERİ SÖZLÜĞÜ)")
    print("=" * 88)
    rows: list[list[str]] = []
    for col in columns:
        role, desc = COLUMN_DESCRIPTIONS.get(col, ("Bilinmiyor", "Açıklama tanımlanmamış"))
        rows.append([col, role, desc])
    print(format_table(["Sütun", "Rol / Kategori", "Açıklama"], rows))
    print()


def summarize_dataset(name: str, path: Path) -> None:
    """Tek bir CSV dosyası için tam veri özetini ekrana basar."""
    columns, data = load_csv(path)
    total_rows = len(data)

    print("=" * 88)
    print(f"VERİ SETİ: {name} ({path.name}) — {total_rows} satır, {len(columns)} sütun")
    print("=" * 88)

    col_values: dict[str, list[str]] = {c: [] for c in columns}
    for row in data:
        for c in columns:
            col_values[c].append(row.get(c, ""))

    col_types: dict[str, str] = {c: infer_column_type(col_values[c]) for c in columns}

    # Veri tipleri ve eksik değerler tablosu
    print("\n[A] Veri Tipleri ve Eksik Değer Özeti")
    print("-" * 88)
    overview_rows: list[list[str]] = []
    for col in columns:
        raw = col_values[col]
        non_empty = [v.strip() for v in raw if v.strip() != ""]
        missing_count = total_rows - len(non_empty)
        missing_pct = (missing_count / total_rows * 100.0) if total_rows else 0.0
        unique_count = len(set(non_empty))
        overview_rows.append(
            [
                col,
                col_types[col],
                str(len(non_empty)),
                str(missing_count),
                f"{missing_pct:.2f}%",
                str(unique_count),
            ]
        )
    print(
        format_table(
            ["Sütun", "Veri Tipi", "Dolu", "Eksik", "Eksik (%)", "Eşsiz"],
            overview_rows,
            right_align={2, 3, 4, 5},
        )
    )

    # Sayısal sütunların dağılımı
    numeric_cols = [c for c in columns if col_types[c] in {"int64", "float64"}]
    print("\n[B] Sayısal Sütunların Dağılımı")
    print("-" * 88)
    if numeric_cols:
        num_rows: list[list[str]] = []
        for col in numeric_cols:
            vals = [float(v.strip()) for v in col_values[col] if v.strip() != ""]
            if not vals:
                continue
            stats = compute_numeric_stats(vals)
            num_rows.append(
                [
                    col,
                    f"{int(stats['count'])}",
                    f"{stats['mean']:.2f}",
                    f"{stats['std']:.2f}",
                    f"{stats['min']:.2f}",
                    f"{stats['q25']:.2f}",
                    f"{stats['median']:.2f}",
                    f"{stats['q75']:.2f}",
                    f"{stats['max']:.2f}",
                ]
            )
        print(
            format_table(
                ["Sütun", "Adet", "Ort.", "Std.", "Min", "%25", "%50 (Med)", "%75", "Max"],
                num_rows,
                right_align={1, 2, 3, 4, 5, 6, 7, 8},
            )
        )
    else:
        print("Sayısal sütun bulunamadı.")

    # Kategorik (ve düşük kardinaliteli kodlanmış) sütunların eşsiz değer analizi
    categorical_cols = [c for c in columns if col_types[c] == "object"]
    print("\n[C] Kategorik / Metin Sütunların Eşsiz Değer Özeti")
    print("-" * 88)
    if categorical_cols:
        cat_rows: list[list[str]] = []
        for col in categorical_cols:
            non_empty = [v.strip() for v in col_values[col] if v.strip() != ""]
            counts = Counter(non_empty)
            if counts:
                top_val, top_freq = counts.most_common(1)[0]
                top_display = top_val if len(top_val) <= 28 else top_val[:25] + "..."
            else:
                top_display, top_freq = "-", 0
            cat_rows.append(
                [
                    col,
                    str(len(non_empty)),
                    str(len(counts)),
                    top_display,
                    str(top_freq),
                ]
            )
        print(
            format_table(
                ["Sütun", "Dolu", "Eşsiz Değer", "En Sık Değer", "Frekans"],
                cat_rows,
                right_align={1, 2, 4},
            )
        )
    else:
        print("Kategorik sütun bulunamadı.")

    # Düşük eşsiz değerli sütunların frekans dağılımı (Survived, Pclass, Sex, Embarked vb.)
    print("\n[D] Düşük Kardinaliteli Sütunların Sınıf Dağılımı (Eşsiz Değer <= 10)")
    print("-" * 88)
    low_card_found = False
    for col in columns:
        non_empty = [v.strip() for v in col_values[col] if v.strip() != ""]
        counts = Counter(non_empty)
        if 0 < len(counts) <= 10:
            low_card_found = True
            total_non_empty = len(non_empty)
            parts = [
                f"{val}: {cnt} (%{cnt / total_non_empty * 100:.1f})"
                for val, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
            ]
            print(f"  - {col} ({col_types[col]}, {len(counts)} eşsiz): " + " | ".join(parts))
    if not low_card_found:
        print("  Düşük kardinaliteli sütun bulunamadı.")
    print()


TITLE_PATTERN = re.compile(r",\s*([^\.]+)\.")


def age_group(age_str: str) -> str:
    """Yaş değerini çakışmasız yaş gruplarına ayırır."""
    raw = age_str.strip()
    if raw == "":
        return "Eksik (Yaş Yok)"
    age = float(raw)
    if age < 12:
        return "0-11 (Çocuk)"
    if age < 18:
        return "12-17 (Genç)"
    if age < 30:
        return "18-29 (Genç Yetişkin)"
    if age < 50:
        return "30-49 (Yetişkin)"
    return "50+ (İleri Yaş)"


def extract_title(name: str) -> str:
    """Name sütunundan unvanı (Mr, Mrs, Miss vb.) çıkarır."""
    match = TITLE_PATTERN.search(name)
    return match.group(1).strip() if match else "Bilinmiyor"


def normalize_title(raw_title: str) -> str:
    """Eş anlamlı ve nadir unvanları standart gruplarda toplar."""
    mapping = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
    }
    title = mapping.get(raw_title, raw_title)
    if title in {"Mr", "Mrs", "Miss", "Master"}:
        return title
    return "Nadir (Dr, Rev, Askeri/Soylu)"


def summarize_survival(
    rows: list[dict[str, str]],
    key_fn: Callable[[dict[str, str]], str],
    order: list[str] | None = None,
) -> list[list[str]]:
    """Verilen gruplama anahtarına göre kişi sayısı, kurtulan ve hayatta kalma oranını hesaplar."""
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [toplam, kurtulan]
    for row in rows:
        key = key_fn(row)
        stats[key][0] += 1
        stats[key][1] += int(row["Survived"])

    total_all = len(rows)
    if order is not None:
        keys = [k for k in order if k in stats] + sorted(k for k in stats if k not in order)
    else:
        keys = sorted(stats.keys(), key=lambda k: (-stats[k][0], k))

    table_rows: list[list[str]] = []
    for k in keys:
        total, survived = stats[k]
        died = total - survived
        rate = (survived / total * 100.0) if total else 0.0
        share = (total / total_all * 100.0) if total_all else 0.0
        table_rows.append(
            [
                k,
                str(total),
                f"%{share:.1f}",
                str(survived),
                str(died),
                f"%{rate:.2f}",
            ]
        )
    return table_rows


def print_survival_section(title: str, group_header: str, table_rows: list[list[str]]) -> None:
    """Hayatta kalma analizi bölümünü hizalanmış tablo olarak yazdırır."""
    print("=" * 88)
    print(title)
    print("=" * 88)
    print(
        format_table(
            [group_header, "Kişi", "Pay", "Kurtulan", "Ölen", "Hayatta Kalma"],
            table_rows,
            right_align={1, 2, 3, 4, 5},
        )
    )
    print()


def analyze_survival(train_path: Path) -> None:
    """train.csv üzerinde Sex, Pclass, Embarked, Age, Name unvanı ve Cabin doluluğu bazlı hayatta kalma analizi yapar."""
    _, rows = load_csv(train_path)
    total = len(rows)
    survived_total = sum(int(r["Survived"]) for r in rows)

    print("=" * 88)
    print(
        f"HAYATTA KALMA (Survived) ANALİZİ — {train_path.name} "
        f"({survived_total}/{total} kurtulan, %{survived_total / total * 100:.2f})"
    )
    print("=" * 88)
    print()

    print_survival_section(
        "[S1] CİNSİYETE (Sex) GÖRE HAYATTA KALMA",
        "Cinsiyet",
        summarize_survival(rows, lambda r: r["Sex"].strip(), order=["female", "male"]),
    )

    print_survival_section(
        "[S2] BİLET SINIFINA (Pclass) GÖRE HAYATTA KALMA",
        "Pclass",
        summarize_survival(
            rows,
            lambda r: f"{r['Pclass'].strip()}. Sınıf",
            order=["1. Sınıf", "2. Sınıf", "3. Sınıf"],
        ),
    )

    print_survival_section(
        "[S2b] CİNSİYET × BİLET SINIFI KIRILIMI",
        "Cinsiyet | Sınıf",
        summarize_survival(
            rows,
            lambda r: f"{r['Sex'].strip()} | {r['Pclass'].strip()}. Sınıf",
            order=[
                "female | 1. Sınıf",
                "female | 2. Sınıf",
                "female | 3. Sınıf",
                "male | 1. Sınıf",
                "male | 2. Sınıf",
                "male | 3. Sınıf",
            ],
        ),
    )

    embarked_labels = {
        "C": "C (Cherbourg)",
        "Q": "Q (Queenstown)",
        "S": "S (Southampton)",
        "": "Eksik (Boş)",
    }
    print_survival_section(
        "[S3] BİNİŞ LİMANINA (Embarked) GÖRE HAYATTA KALMA",
        "Liman",
        summarize_survival(
            rows,
            lambda r: embarked_labels.get(r["Embarked"].strip(), r["Embarked"].strip()),
            order=["C (Cherbourg)", "Q (Queenstown)", "S (Southampton)", "Eksik (Boş)"],
        ),
    )

    print_survival_section(
        "[S4] YAŞ GRUPLARINA (Age) GÖRE HAYATTA KALMA",
        "Yaş Grubu",
        summarize_survival(
            rows,
            lambda r: age_group(r["Age"]),
            order=[
                "0-11 (Çocuk)",
                "12-17 (Genç)",
                "18-29 (Genç Yetişkin)",
                "30-49 (Yetişkin)",
                "50+ (İleri Yaş)",
                "Eksik (Yaş Yok)",
            ],
        ),
    )

    print_survival_section(
        "[S5a] NAME UNVANLARINA (GRUPLANMIŞ) GÖRE HAYATTA KALMA",
        "Unvan Grubu",
        summarize_survival(
            rows,
            lambda r: normalize_title(extract_title(r["Name"])),
            order=["Master", "Miss", "Mrs", "Mr", "Nadir (Dr, Rev, Askeri/Soylu)"],
        ),
    )

    print_survival_section(
        "[S5b] NAME UNVANLARINA (TÜM HAM UNVANLAR) GÖRE HAYATTA KALMA",
        "Ham Unvan",
        summarize_survival(rows, lambda r: extract_title(r["Name"])),
    )

    print_survival_section(
        "[S6a] CABIN SÜTUNU DOLULUK DURUMUNA GÖRE HAYATTA KALMA",
        "Cabin Durumu",
        summarize_survival(
            rows,
            lambda r: "Dolu (Kabin Var)" if r["Cabin"].strip() else "Boş (Kabin Eksik)",
            order=["Dolu (Kabin Var)", "Boş (Kabin Eksik)"],
        ),
    )

    print_survival_section(
        "[S6b] CABIN DOLULUĞU × BİLET SINIFI (Pclass) KIRILIMI",
        "Sınıf | Cabin",
        summarize_survival(
            rows,
            lambda r: (
                f"{r['Pclass'].strip()}. Sınıf | "
                f"{'Dolu' if r['Cabin'].strip() else 'Boş'}"
            ),
            order=[
                "1. Sınıf | Dolu",
                "1. Sınıf | Boş",
                "2. Sınıf | Dolu",
                "2. Sınıf | Boş",
                "3. Sınıf | Dolu",
                "3. Sınıf | Boş",
            ],
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kaggle Titanic train.csv ve test.csv dosyaları için özet veri raporu oluşturur."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="train.csv ve test.csv dosyalarının bulunduğu klasör (varsayılan: betik klasörü)",
    )
    args = parser.parse_args()

    train_path = args.dir / "train.csv"
    test_path = args.dir / "test.csv"

    datasets: list[tuple[str, Path]] = []
    if train_path.exists():
        datasets.append(("EĞİTİM SETİ", train_path))
    if test_path.exists():
        datasets.append(("TEST SETİ", test_path))

    if not datasets:
        raise FileNotFoundError(f"{args.dir} içinde train.csv veya test.csv bulunamadı.")

    # Tüm benzersiz sütunları sırayla topla
    all_columns: list[str] = []
    for _, path in datasets:
        cols, _ = load_csv(path)
        for c in cols:
            if c not in all_columns:
                all_columns.append(c)

    print_column_dictionary(all_columns)
    for label, path in datasets:
        summarize_dataset(label, path)
    if train_path.exists():
        analyze_survival(train_path)


if __name__ == "__main__":
    main()
