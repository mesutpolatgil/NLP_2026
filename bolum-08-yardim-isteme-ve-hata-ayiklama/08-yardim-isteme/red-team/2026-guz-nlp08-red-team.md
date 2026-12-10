# NLP / Bölüm 08 — Güvenlik Analizi
## Red Team Uygulaması ve Kod Güvenliği (v3)

> **Sunum Dosyası:** [2026-guz-nlp08-red-team.pptx](2026-guz-nlp08-red-team.pptx)  
> **Kapsam:** Hata ayıklama, forum tavsiyeleri ve model eğitiminde üç kritik zafiyet senaryosu (12 slayt)

---

## Bir Bakışta Risk Yüzeyleri

| # | Zafiyet Alanı | Müdahale İlkesi |
| :--- | :--- | :--- |
| **01** | **Traceback Sızıntısı** | Gizli anahtarları ve kişisel dizin yollarını hata çıktılarında maskele. |
| **02** | **Yanıltıcı Tavsiyeler** | Forum önerileri yerine güvenlik ayarlarını resmî belgeyle doğrula. |
| **03** | **Sessiz Eğitim Hatası** | Kod çökmeden oluşan ters etiket eşlemesini eğitim öncesi erken tespit et. |

---

## Konu 01 · Traceback Güvenliği (Log Paylaşımında Gizli Veri Sızıntısı)

Yardım isterken paylaşılan ham hata izleri (traceback), API anahtarlarını ve özel dosya yollarını dışarıya sızdırabilir.

> **Kritik Kural:** *“Teşhis bağlamını koru, kimlik bilgilerini maskele.”*  
> ⚠️ **Acil Müdahale:** Sızıntı gerçekleşirse erişim anahtarını derhal iptal et ve yenisini oluştur.

* **✖ Çıkar (Maskele):** API tokenları, şifreler ve kullanıcı adını içeren kişisel dizin adlarını logdan temizle.
* **✔ Koru (Bağlam):** Hatanın türünü (ör. `KeyError`) ve hataya yol açan ilgili çağrı satırını koru.
* **🔍 Denetle (Kontrol):** Hata çıktısını dışarıyla paylaşmadan önce mutlaka ikinci kişi veya göz kontrolü yap.

### Kod Analizi: Zafiyetli ve Düzeltilmiş Log Yönetimi

**✖ Zafiyetli Kod (Sızıntı Riski):**
```python
API_TOKEN = "hf_GizliAnahtar987"

def veri_cek(batch):
    # Hata anında bağlam ifşa olur
    labels = batch["labels"]
    return istek_at(API_TOKEN)
```
* **Risk:** `KeyError` oluştuğunda açık token ve dizin yolu sızar.

**✔ Düzeltilmiş Kod (Güvenli):**
```python
import os

API_TOKEN = os.getenv("HF_TOKEN")

def veri_cek(batch):
    if "labels" not in batch:
        raise KeyError("labels eksik")
    return istek_at(API_TOKEN)
```
* **Çözüm:** Anahtar ortam değişkenine taşındı; hata türü korundu.

### Fark Analizi: Log Yönetimi Güvenlik Karşılaştırması

| Ölçüt | Hedef | Zafiyetli Kod | Düzeltilmiş Kod |
| :--- | :--- | :---: | :---: |
| Gizli Veri ve API Anahtarı Sızıntı Riski | Düşük Olması İstenir | %100 | **%0** |
| Paylaşım ve İkinci Kişi Denetim Güvenliği | Yüksek Olması İstenir | %10 | **%100** |
| Teşhis Edilebilirlik ve Hata Türü Netliği | Yüksek Olması İstenir | %85 | **%95** |

---

## Konu 02 · Forum Tavsiyeleri (Doğrulanmamış Öneriler ve Güvenlik Açıkları)

1. **Resmî Belge Kontrolü:** Forumlarda önerilen ayarın ne işe yaradığını ve sürüm uyumunu resmî dokümandan doğrula.
2. **İzole Küçük Deney:** Değişikliği doğrudan ana projeye almak yerine geri alınabilir küçük test ortamında dene.
3. **Kanıt ve Karar Kaydı:** Doğruladığın resmî belge kaynağını ve elde ettiğin test sonucunu ekip için arşivle.

### Kod Analizi: Güvenlik Kontrollerini Kapatma Riski

**✖ Zafiyetli Kod (MITM ve RCE Riski):**
```python
# Forum tavsiyesiyle SSL kapatıldı
requests.get(url, verify=False)

# Doğrulanmamış uzak kod izni
AutoModel.from_pretrained(
    "bilinmeyen/model",
    trust_remote_code=True
)
```
* **Risk:** Sertifika kontrolü kapalı; doğrulanmamış uzak kod çalışır.

**✔ Düzeltilmiş Kod (Güvenli):**
```python
# SSL doğrulaması aktif korundu
requests.get(url, verify=True)

# Sabit revizyon ve kapalı kod izni
AutoModel.from_pretrained(
    "bert-base-turkish-cased",
    revision="a1b2c3d4",
    trust_remote_code=False
)
```
* **Çözüm:** SSL doğrulaması korundu; model sabit revizyona alındı.

### Fark Analizi: Güvenlik Kontrolü ve Doğrulama Farkı

| Ölçüt | Hedef | Zafiyetli Kod | Düzeltilmiş Kod |
| :--- | :--- | :---: | :---: |
| MITM ve Zararlı Uzak Kod (RCE) Riski | Düşük Olması İstenir | %95 | **%5** |
| Sürüm ve Sabit Revizyon Tutarlılığı | Yüksek Olması İstenir | %20 | **%100** |
| Resmî Dokümantasyon ve Denetim Uyumu | Yüksek Olması İstenir | %15 | **%100** |

---

## Konu 03 · Model Eğitim Güvenliği (Sessiz Eğitim Hatası ve Etiket Eşlemesi)

* **Sessiz Hata Riski (%0 Hata):** Eğitim çökmeden biter; kayıp (`loss`) düşse bile ters etiket eşlemesi tüm sınıf tahminlerini bozar.

### Doğrulama Adımları
* **✔ Eşleme Kontrolü:** Bilinen örneklerle veri setindeki sayısal etiketleri ve `id2label` sözlüğünü karşılaştır.
* **✔ Tek Batch Testi:** Tam eğitime geçmeden tek bir veri grubunda kayıp düşüşüyle sınıf tahminini birlikte incele.
* **✔ Bağımsız Doğrulama:** Yapılan etiket düzeltmesini eğitimden bağımsız ayrı doğrulama setinde onayla.

### Kod Analizi: Ters Etiket Eşlemesi ve Doğrulama Kodu

**✖ Zafiyetli Kod (Ters Eşleme):**
```python
# Veri: 0 = Olumsuz, 1 = Olumlu
id2label = {0: "OLUMLU", 1: "OLUMSUZ"}

model = AutoModel.from_pretrained(
    "bert-base-turkish-cased",
    id2label=id2label
)
```
* **Risk:** Eğitim hatasız biter ama tüm sınıf tahminleri ters çıkar.

**✔ Düzeltilmiş Kod (Doğrulanmış):**
```python
id2label = {0: "OLUMSUZ", 1: "OLUMLU"}

model = AutoModel.from_pretrained(
    "bert-base-turkish-cased",
    id2label=id2label
)

assert model.config.id2label[0] == "OLUMSUZ"
```
* **Çözüm:** Eşleme düzeltildi ve `assert` doğrulaması eklendi.

### Fark Analizi: Etiket Eşlemesi ve Eğitim Güvenilirliği

| Ölçüt | Hedef | Zafiyetli Kod | Düzeltilmiş Kod |
| :--- | :--- | :---: | :---: |
| Gerçek Sınıf Anlamı İsabet Oranı | Yüksek Olması İstenir | %0 | **%100** |
| Sessiz Hatayı Eğitim Öncesi Yakalama Oranı | Yüksek Olması İstenir | %10 | **%100** |
| Kayıp (Loss) Düşüşü ile Tahmin Tutarlılığı | Yüksek Olması İstenir | %15 | **%95** |

---

## Özet ve Son Kontrol: Güvenli Paylaş, Doğrula, Test Et

1. **Gizli verileri maskele:** API tokenlarını ve kişisel dizin yollarını koddan çıkar; `os.getenv` ile ortam değişkeni kullan.
2. **Tavsiyeyi belgeyle doğrula:** `verify=False` veya `trust_remote_code=True` ayarlarını kullanma; resmî doküman ve sabit revizyon kullan.
3. **Etiketi `assert` ile test et:** Model eğitimine başlamadan önce `id2label` eşlemesini `assert` kontrolüyle doğrula.
