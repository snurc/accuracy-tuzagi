# Neden %99 doğruluk iyi değil?

1. Test verisindeki 6000 işlemin 5940’ı normal olduğu için hiçbir şey öğrenmeden her işleme “normal” demek bile %99 doğruluk verir.
2. Bu model 60 sahte işlemin hiçbirini yakalayamaz, yani recall değeri 0’dır ve asıl görevinde tamamen başarısızdır.
3. Accuracy bütün doğru tahminleri birlikte saydığı için çoğunluktaki normal sınıf, azınlıktaki sahte sınıfın hatalarını gizler.
4. class_weight="balanced" kullanan lojistik regresyon doğruluğu %78,3’e düşürmesine rağmen 60 sahte işlemin 49’unu yakalar; bunun bedeli 1291 yanlış alarmdır.
5. Bu yüzden dengesiz veride model, precision, recall, F1 ve confusion matrix birlikte incelenerek ve iki hata türünün maliyeti düşünülerek seçilmelidir.
