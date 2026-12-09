# Bölüm 8 · Sunum Slayt İçerikleri
## Transformer Hata Ayıklama Rehberi (NLP 2026)

> **Sunum Dosyası:** [2026-guz-nlp08.pdf](2026-guz-nlp08.pdf)  
> **Toplam Slayt Sayısı:** 30  
> **Kaynak:** Hugging Face LLM Course — Bölüm 8 ve Türkçe çeviri

---

### Slayt 1: Kapak
* **Başlık:** 8. BÖLÜM — Yardım isteme ve hata ayıklama
* **Alt Başlık:** Transformer Hata Ayıklama Rehberi
* **Bağlam:** HUGGING FACE LLM COURSE

---

### Slayt 2: İçindekiler
Bölüm 8’in konu sırası:

| Bölüm | Konu Başlığı | Slayt |
| :--- | :--- | :---: |
| 8.1 | Giriş | 3 |
| 8.2 | Bir hata aldığınızda ne yapmalısınız | 4–9 |
| 8.3 | Forumlarda yardım istemek | 10–11 |
| 8.4 | Eğitim hattında hata ayıklama — PyTorch | 12–21 |
| 8.5 | Eğitim hattında hata ayıklama — TensorFlow | 22–26 |
| 8.6 | İyi bir GitHub sorun bildirimi nasıl yazılır | 27–28 |
| 8.7 | Hata ayıklama kontrol listesi | 29 |

---

### Slayt 3: 8.1 Giriş — Teşhise küçük bir deneyle başla
1. **01 Belirti:** İstisna, düşük metrik veya artan kayıp.
2. **02 Hipotez:** Veri, model girdisi, ortam veya ayar.
3. **03 Küçük test:** Tek örnek ve tek değişkenle sınama.
4. **04 Kanıt:** Gözlemi kaydet ve sonraki testi seç.
* **Örnek:** Kayıp hesaplanmıyorsa önce `batch` içinde `labels` alanını ara.

---

### Slayt 4: 8.2 Bir hata aldığınızda ne yapmalısınız — Traceback’i son satırdan oku
* **Örnek Hata İzi:**
  ```python
  File "train.py", line 42, in train
    labels = batch["labels"]
  KeyError: 'labels'
  ```
* **İstisna:** `KeyError`, aranan alanın sözlükte bulunmadığını gösterir.
* **Çağrı noktası:** Kendi dosyandaki satırı bul.
* **İlk kontrol:** `batch.keys()` ile alanları incele.

---

### Slayt 5: Model deposunu doğrula
*Model yükleme hatasında depo adı, yapılandırma ve erişimi kontrol et.*
* **Belirti (Model yüklenemiyor):**
  * Depo kimliği yanlış yazılmış olabilir.
  * `config.json` beklenen konumda bulunmayabilir.
  * Depo erişimi veya seçili revizyon farklı olabilir.
* **İlk Kontrol (Doğru depoyu aç):**
  * Hub’da tam model kimliğini karşılaştır.
  * Seçili revizyonda `config.json` dosyasını ara.
  * Gerekirse `list_repo_files()` ile dosyaları listele.

---

### Slayt 6: Transformers'dan işlem hattında hata ayıklama
*Ara çıktılar, hatanın hangi adımda başladığını gösterir.*
* **Tokenizer:** Metni token kimliklerine ve dikkat maskesine çevirir.
* **Model:** Model girdisinden ham skorları (`logits`) üretir.
* **Son işlem:** Skorları görev için etiket veya yanıta dönüştürür.

---

### Slayt 7: Modelinizin ileri geçişinde hata ayıklama
*Tokenizer çıktısını modelin kullandığı tensör biçiminde üret.*
```python
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs)
scores = outputs.logits
```
* **Belirti:** Liste girdisi, model içinde `size` hatasına yol açabilir.
* **PyTorch:** `return_tensors="pt"` ile PyTorch tensörü üret.
* **TensorFlow:** TF modeli için `return_tensors="tf"` kullan.

---

### Slayt 8: Batch ve tensör boyutlarını oku
*Örnekte iki giriş, beş token konumu ve üç hedef sınıf var.*
* **Model girdisi (`input_ids: [2, 5]`):**
  * Girdi 1: `[101, 2129, 2024, 102, 0]` (`0` = padding kimliği)
  * Girdi 2: `[101, 1045, 2293, 2009, 102]`
* **Model çıktısı (`logits: [2, 3]`):**
  * Girdi 1: `[0.4, 2.1, -0.6]`
  * Girdi 2: `[1.6, 0.2, -0.5]`
* **Not:** `input_ids` ve `attention_mask` aynı konumları izler. Örnek sayılarını ve eksenleri karşılaştır.

---

### Slayt 9: Ham skordan görev çıktısına
*Sınıflandırma ile soru yanıtlama farklı son işlem kullanır.*
* **Sınıflandırma (Sınıf skorları):**
  * Tek etiketli görevde en yüksek skorlu sınıfı seç.
  * Sınıf kimliğini `id2label` eşlemesiyle etiketle.
* **Soru Yanıtlama (Başlangıç ve bitiş skorları):**
  * Bağlam içindeki geçerli token aralıklarını değerlendir.
  * Seçilen aralığı özgün metne eşleştir.

---

### Slayt 10: 8.3 Forumlarda yardım istemek — Forum mu, GitHub mı?
| Durum | Kanal | Gönderi İçeriği |
| :--- | :--- | :--- |
| Kullanım adımı belirsiz | Topluluk forumu | Bağlam ve denenen adımlar |
| Kütüphane hatası tekrar ediyor | GitHub sorun bildirimi | Minimal örnek ve sürümler |

* Yeni gönderi oluşturmadan önce benzer konu ve açık sorunları ara.

---

### Slayt 11: İyi bir forum gönderisi yazmak
*Başlık, kısa bağlam ve temiz hata izi okura başlangıç noktası verir.*
* **Belirsiz Başlık:** *"Kodum çalışmıyor"*
  * Hangi model, hangi işlem ve hangi hata belirsiz.
  * Gözlenen ve beklenen sonuç ayrışmıyor.
* **Bilgi Taşıyan Başlık:** *"Trainer.train() sırasında KeyError"*
  * Hangi adımda ve hangi girdiyle oluştuğunu yaz.
  * Kısa kodu ve temizlenmiş traceback’i ekle.
  * Denediğin adımları ve beklenen sonucu belirt.

---

### Slayt 12: 8.4 Eğitim hattında hata ayıklama — PyTorch
*Eğitim hattındaki kontrol noktaları:*
1. **01 Veri:** Ham metin ve etiket
2. **02 Batch:** Padding ve şekiller
3. **03 Model:** Logits ve loss
4. **04 Güncelleme:** Gradyan ve optimizer
5. **05 Metrik:** Tahmin ve referans
* Her aşamada tek bir küçük örneğin gerçek çıktısını gözle.

---

### Slayt 13: Verilerinizi kontrol edin
*Ham örneği, tokenize edilmiş girdiyi ve etiketi yan yana doğrula.*
* **Ham Örnek (Metin ve anlam):**
  * Birkaç ham satırı ve etiketini oku.
  * Etiket numarasının sınıf anlamını doğrula.
  * Eğitim ve doğrulama bölümlerini kontrol et.
* **İşlenmiş Örnek (Token kimlikleri):**
  * `tokenizer.decode()` ile örneği geri oku.
  * Kesilen bölüm ve özel token’ları incele.
  * Batch alanlarını model imzasıyla eşleştir.

---

### Slayt 14: Etiket kimliğini sınıf anlamıyla eşleştir
*Temsili duygu sınıflandırması örneğinde üç ayrı kaynağı karşılaştır:*

| Ham Örnek | Veri Etiketi | Model Eşlemesi |
| :--- | :--- | :--- |
| “Çok beğendim.” | `1` → Olumlu | `id2label[1]` → Olumlu |
| “Beklentimi karşılamadı.” | `0` → Olumsuz | `id2label[0]` → Olumsuz |

* Model ile veri kümesi aynı sayıya farklı anlam veriyorsa eşlemeyi eğitimden önce düzelt.

---

### Slayt 15: Veri kümelerinden veri yükleyicilere
*Değişken dizi uzunluklarını batch içinde ortak bir uzunluğa getir.*
* **Farklı uzunluklar:** Örnek 1 (4 token), Örnek 2 (7 token), Örnek 3 (5 token).
* **Batch içinde ortak uzunluk:** Kısa örnekler padding (`P`) ile en uzun örneğe tamamlanır.
* `DataCollatorWithPadding`, her batch’i o batch içindeki en uzun örneğe göre doldurabilir.

---

### Slayt 16: PyTorch’ta tek batch’i izle
*İleri geçişi, kaybı ve gradyanı aynı örnekte doğrula:*
1. **01 DataLoader:** İlk batch’in alanlarını, şekillerini ve veri tiplerini yazdır.
2. **02 İleri geçiş:** `model(**batch)` ile `logits` ve `loss` değerlerini incele.
3. **03 Geri yayılım:** `loss.backward()` sonrası beklenen gradyanları kontrol et.
4. **04 Güncelleme:** Optimizer adımından önce ve sonra parametre değişimini karşılaştır.

---

### Slayt 17: CUDA hatasını küçük girdide ayır
*GPU çağrısı gecikmeli hata veriyorsa daha görünür bir test kur.*
* **GPU (Hata başka satırda görünebilir):**
  * Asenkron çalışma, istisnanın sonraki çağrıda görünmesine neden olabilir.
  * İlk belirtiyi ve batch özelliklerini kaydet.
* **CPU (Aynı girdiyi küçük örnekle dene):**
  * Model ve tensörleri birlikte CPU’ya taşı.
  * Etiket aralığı veya indeks hatasını kontrol et.
  * GPU’ya özgü hata CPU’da tekrarlanmayabilir.

---

### Slayt 18: CUDA'da yetersiz bellek hatalarıyla baş etme
*Bellek hatasının eğitim sırasında mı, değerlendirmede mi çıktığını kaydet:*
1. **01 Ölç:** Cihazı, batch boyutunu ve giriş uzunluğunu kaydet.
2. **02 Küçült:** Önce daha küçük batch veya daha kısa girdi dene.
3. **03 Temizle:** Kullanılmayan notebook çekirdeklerini ve süreçleri kapat.
4. **04 Karşılaştır:** Aynı deneyin yeni bellek ve hız sonucunu kaydet.

---

### Slayt 19: Modelin değerlendirilmesi
*Logits ve referans etiketleri metriğin beklediği biçime dönüştür:*
1. **01 Logits:** Örnek başına ham skorlar
2. **02 Tahmin:** Tek etiketli sınıflandırmada sınıf ekseninde `argmax`
3. **03 Referans:** Aynı örneklere ait sınıf kimlikleri
4. **04 Metrik:** Dizi uzunluğu, sıralama ve tip kontrolü
* Metrik API’si ve görev değiştiğinde gerekli dönüşüm de değişebilir.

---

### Slayt 20: Modeli tek bir batch üzerinde aşırı uydurun
*Dar bir örnekte eğitim hattının öğrenme sinyalini gözle.*
* **Beklenen gözlem:** Tek gruptaki eğitim kaybı, model bu örneği öğrendikçe düşebilir.
* Kayıp azalmıyorsa etiket eşlemesini, `loss` hesabını ve optimizer adımını yeniden kontrol et.

---

### Slayt 21: Uygulama: eksik `labels` alanı
*Bir etiketi kaybettiğinde hangi aşamada olduğunu göster:*
```python
batch = {"input_ids": ..., "attention_mask": ...}
"labels" in batch  # False
```
* **Ham veri:** Sentetik satırda etiket alanı var mı?
* **Collator:** Etiket alanı batch’e aktarılıyor mu?
* **Beklenti:** Model sınıfı `labels` alanıyla bir `loss` üretiyor mu?

---

### Slayt 22: 8.5 Eğitim hattında hata ayıklama — TensorFlow
*TensorFlow eğitimini adımlara ayır:*
1. **01 `tf.data`:** İlk batch’in içerik ve şekillerini incele.
2. **02 `compile()`:** Optimizer, loss ve metrik seçimini kaydet.
3. **03 `fit()`:** Tek batch üzerinde loss değişimini gözle.
4. **04 `evaluate()`:** Metrik girdilerini ve etiketleri karşılaştır.
* Teşhis sırasında `run_eagerly=True` daha okunabilir bir hata izi sağlayabilir.

---

### Slayt 23: TensorFlow’da etiketin yolunu izle
*Keras ve model sınıfının etiketleri nereden okuduğunu doğrula.*
* **Keras Hattı (Etiket ayrı bileşen olabilir):**
  * `tf.data` örneği `(girdi, etiket)` yapısında olabilir.
  * Haricî bir `loss` kullanıyorsan tensör şekil ve tiplerini eşleştir.
* **Model Kaybı (Etiket model girdisine ulaşmalı):**
  * Modelin `labels` alanını ve desteklediği loss hesaplamasını kontrol et.
  * Seçtiğin model ve sürümle tek batch üzerinde `loss` üret.

---

### Slayt 24: NaN’in ilk görüldüğü adımı bul
*Sağlam bir kontrol noktasından başlayıp tek adımı gözle:*
1. **01 Girdi:** Geçersiz sayı ve yanlış sınıf kimliği ara.
2. **02 Logits ve loss:** İleri geçişte ilk sonlu olmayan değeri bul.
3. **03 Gradyan:** Geri yayılım çıktısını kontrol et.
4. **04 Ağırlık:** Güncelleme sonrası değerleri karşılaştır.
* Optimizer nesnesinde öğrenme oranını açıkça ayarla ve deney kaydına yaz.

---

### Slayt 25: PyTorch ve TensorFlow karşılaştırması
*Her iki çerçevede de gerçek model girdisini kaydet:*

| Kontrol noktası | PyTorch | TensorFlow / Keras |
| :--- | :--- | :--- |
| **Batch** | `DataLoader + collator` | `tf.data.Dataset / to_tf_dataset()` |
| **İleri geçiş** | `model(**batch)` | Model sınıfının girdi imzası |
| **Güncelleme** | `backward() + optimizer.step()` | `fit()` veya `GradientTape` |
| **Hata gözlemi** | Küçük CPU/GPU karşılaştırması | Geçici eager çalışma |

---

### Slayt 26: Belirtiye göre ilk kontrolü seç
*İlk testin sonucu, bir sonraki inceleme noktasını belirler:*

| Belirti | İlk Kontrol | Aranacak Kanıt |
| :--- | :--- | :--- |
| Model yüklenmiyor | Depo ve revizyon | Yapılandırma dosyası |
| Loss, NaN oluyor | İlk batch ve ileri geçiş | İlk sonlu olmayan değer |
| Metrik düşük kalıyor | Etiket ve tahmin eşlemesi | Aynı örneğin sınıf kimliği |

* Her denemede yalnızca bir değişkeni değiştir ve sonucu önceki denemeyle karşılaştır.

---

### Slayt 27: 8.6 İyi bir GitHub sorun bildirimi nasıl yazılır
*Minimal tekrarlanabilir bir örnek oluşturma:*
1. **01 Küçük veri:** Gereken alanları taşıyan birkaç sentetik örnek seç.
2. **02 Sabit ortam:** Paket sürümleri, cihaz ve gerekiyorsa model revizyonunu kaydet.
3. **03 Tek komut:** Kurulum ve çalıştırma adımlarını kısa tut.
4. **04 Bağımsız deneme:** Temiz bir ortamda aynı belirtiyi doğrula.

---

### Slayt 28: Sorun bildirim şablonunu doldurma
*Bakım ekibinin ilk denemesinde ihtiyaç duyacağı bilgileri ver:*

| Alan | Yazılacak bilgi | Örnek |
| :--- | :--- | :--- |
| **Ortam** | Paket, işletim sistemi, cihaz | Python ve Transformers sürümü, CPU/GPU |
| **Yeniden üretim** | Kod, veri ve çalıştırma adımı | Sentetik batch ve tek komut |
| **Gözlenen davranış** | Temizlenmiş istisna ve çağrı | `KeyError: 'labels'` |
| **Beklenen davranış** | Geçerli girdinin sonucu | Batch modelin beklediği etiketi içerir |

---

### Slayt 29: 8.7 Hata ayıklama kontrol listesi
*Paylaşmadan önce teşhisi ve örneği doğrula:*
1. **01:** İstisnayı ve ilk koşulu kaydet.
2. **02:** Tek örnekle ilk bozulduğu aşamayı bul.
3. **03:** Düzeltmeyi temiz ortamda tekrar dene.
4. **04:** Gerekiyorsa temizlenmiş örneği paylaş.

---

### Slayt 30: Kapanış
* **Mesaj:** Bizi dinlediğiniz için teşekkür ederiz.
