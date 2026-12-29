# Ne denedim, ne yanlış gitti, nasıl düzelttim

1. Önce her işleme “normal” diyen DummyClassifier’ı denedim ve %99 doğruluk, 0 recall elde ettim.
2. Ardından ağırlıksız lojistik regresyon denedim; beklediğimin aksine o da test verisinde hiç sahte işlem yakalayamadı.
3. Bunu düzeltmek için class_weight="balanced" ekledim; recall 0,817’ye çıktı.
4. Bu kez precision 0,037’de kaldı ve 1291 yanlış alarm oluştu, yani sorun tam çözülmedi.
5. Doğrusal olmayan bir modelin farkını görmek için Random Forest (balanced) ekledim; yanlış alarm 0 oldu ama 60 sahte işlemin 40’ı kaçtı.
6. Modelleri aynı test kümesinde karşılaştırdığım için Random Forest sonucunu kesin bir üstünlük olarak yorumlamadım.
7. Kodu çalıştırırken "requirements.txt bulunamadı" hatası aldım; zip’i ayıklayıp doğru klasörde çalıştırınca düzeldi.

Not: Bu çalışma yapay zekâ (Claude) yardımıyla hazırlanmıştır.
