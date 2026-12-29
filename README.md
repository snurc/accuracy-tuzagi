# Doğruluk (Accuracy) Tuzağı Gösterimi

## Problem
Verinin yalnızca %1’i sahtekârlık olduğunda, hiçbir şey öğrenmeyen bir model bile %99 doğruluk alır. Bu proje bunu gösterir ve modelleri precision, recall, F1 ile değerlendirir.

## Veri kaynağı
Gerçek kişi verisi yoktur. Veri, scikit-learn [`make_classification`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_classification.html) ile kod içinde üretilir (20.000 örnek, 200 sahte, `random_state=42`).

## Çalıştırma
```
pip install -r requirements.txt
python main.py
```

## Sonuçlar (test: 6000 örnek, 60 sahte)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Önce: hep çoğunluk | 0.990 | 0.000 | 0.000 | 0.000 |
| Lojistik Regresyon | 0.990 | 0.000 | 0.000 | 0.000 |
| Sonra: LR balanced | 0.783 | 0.037 | 0.817 | 0.070 |
| Ek: Random Forest balanced | 0.993 | 1.000 | 0.333 | 0.500 |

![Metrikler](outputs/metrik_grafigi.png)

![Önce](outputs/cm_once.png) ![Sonra](outputs/cm_sonra.png)

## Akış şeması
![Akış](akis_semasi.png)

## Sınırlılıklar
1. Veri sentetiktir; gerçek sahtekârlık örüntülerini temsil etmez.
2. Testte yalnızca 60 sahte örnek var; tek bir örnek recall’u yaklaşık 1,7 puan değiştirir.
3. Tek bir eğitim/test bölmesi kullanıldı, çapraz doğrulama yapılmadı.
4. Karar eşiği 0,5’te bırakıldı ve hiperparametre ayarı yapılmadı.
5. Yanlış alarm ile kaçırılan sahtekârlığın maliyeti hesaba katılmadı.
