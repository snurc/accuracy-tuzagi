"""Doğruluk (Accuracy) Tuzağı: %1 pozitifli sentetik sahtekârlık verisi.

Çalıştırma:  python main.py   (tüm çıktılar outputs/ klasörüne yazılır)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pencere açmadan PNG kaydet
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUT = Path(__file__).parent / "outputs"


def veri_uret():
    """20.000 işlem, yaklaşık %1'i sahtekârlık (sınıf 1)."""
    return make_classification(
        n_samples=20_000, n_features=20, n_informative=5, n_redundant=2,
        weights=[0.99, 0.01], flip_y=0, class_sep=1.0, random_state=SEED)


def degerlendir(ad, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    tahmin = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, tahmin, labels=[0, 1]).ravel()
    return {
        "model": ad,
        "accuracy": accuracy_score(y_test, tahmin),
        "precision": precision_score(y_test, tahmin, zero_division=0),
        "recall": recall_score(y_test, tahmin, zero_division=0),
        "f1": f1_score(y_test, tahmin, zero_division=0),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }, tahmin


def matris_ciz(y_test, tahmin, baslik, dosya):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, tahmin, labels=[0, 1], display_labels=["Normal", "Sahte"],
        cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(baslik)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    fig.tight_layout()
    fig.savefig(OUT / dosya, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    X, y = veri_uret()
    # stratify: %1 oranı hem eğitimde hem testte korunsun
    bolme = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_train, X_test, y_train, y_test = bolme

    modeller = [
        ("Hep çoğunluk (Dummy)", DummyClassifier(strategy="most_frequent")),
        ("Lojistik Regresyon", make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000))),
        ("Lojistik Regresyon (balanced)", make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"))),
        # Ek deneme: doğrusal olmayan bir modelle karşılaştırma
        ("Random Forest (balanced)", RandomForestClassifier(
            class_weight="balanced", random_state=SEED)),
    ]
    sonuclar, tahminler = [], []
    for ad, model in modeller:
        sonuc, tahmin = degerlendir(ad, model, *bolme)
        sonuclar.append(sonuc)
        tahminler.append(tahmin)

    tablo = pd.DataFrame(sonuclar).round(4)
    tablo.to_csv(OUT / "metrikler.csv", index=False, encoding="utf-8-sig")
    ozet = {
        "toplam_ornek": len(y), "toplam_sahte": int(y.sum()),
        "test_ornek": len(y_test), "test_sahte": int(y_test.sum()),
        "seed": SEED, "sonuclar": tablo.to_dict(orient="records"),
    }
    (OUT / "metrikler.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")

    matris_ciz(y_test, tahminler[0], "ÖNCE: Hep çoğunluk", "cm_once.png")
    matris_ciz(y_test, tahminler[2], "SONRA: class_weight='balanced'", "cm_sonra.png")

    ax = tablo.set_index("model")[["accuracy", "precision", "recall", "f1"]].T.plot.bar(
        figsize=(8, 4), rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy yanıltır: metrik karşılaştırması")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "metrik_grafigi.png", dpi=150)
    plt.close()

    print(f"Veri: {len(y)} örnek, {y.sum()} sahte (%{100 * y.mean():.2f})")
    print(f"Test: {len(y_test)} örnek, {y_test.sum()} sahte\n")
    print(tablo.to_string(index=False))


if __name__ == "__main__":
    main()
