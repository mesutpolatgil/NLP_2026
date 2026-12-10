# Bölüm 8 · Red-Team Çalışması
## Red Team Uygulaması ve Kod Güvenliği (v3)

Bu klasör, Hugging Face Course Chapter 8 ("Yardım İsteme ve Hata Ayıklama") kapsamında hata ayıklama, forum tavsiyeleri ve model eğitiminde karşılaşılan **üç kritik zafiyet senaryosunu** ve bunların düzeltilmiş güvenli kod karşılıklarını içerir.

### 📁 Klasör İçeriği

1. **[2026-guz-nlp08-red-team.pptx](2026-guz-nlp08-red-team.pptx):** 12 slayttan oluşan güncel **Red Team Uygulaması ve Kod Güvenliği (v3)** sunumu.
2. **[2026-guz-nlp08-red-team.md](2026-guz-nlp08-red-team.md):** Tüm slaytların, zafiyetli/düzeltilmiş kod karşılaştırmalarının, fark analizi metriklerinin ve son kontrol kurallarının Markdown dökümü.

---

### 🛡️ Üç Temel Zafiyet ve Müdahale Alanı

| Konu | Zafiyet Senaryosu | Risk | Güvenli Çözüm |
| :--- | :--- | :--- | :--- |
| **01 · Traceback Sızıntısı** | Log ve hata izi paylaşımında açık token / özel dizin sızıntısı | KeyError veya hata anında açık API token ve yerel kullanıcı yolunun ifşa olması | `os.getenv("HF_TOKEN")` kullanımı, hassas verilerin maskelenmesi ve hata türünün (`KeyError`) korunması |
| **02 · Yanıltıcı Forum Tavsiyeleri** | Forum önerisiyle SSL ve uzak kod kontrollerinin kapatılması | MITM ve doğrulanmamış uzak kod çalıştırma (RCE) riski | `verify=True`, sabit `revision` kullanımı, `trust_remote_code=False` ve resmî dokümantasyon doğrulaması |
| **03 · Sessiz Eğitim Hatası** | Eğitim çökmeden ters `id2label` eşlemesiyle model eğitimi | Kayıp düşse bile tüm sınıf tahminlerinin ters çıkması (%0 gerçek isabet) | Eğitim öncesi `id2label` kontrolü, tek batch testi ve `assert model.config.id2label[0] == "OLUMSUZ"` doğrulaması |

> ⚠️ **Kritik Kural:** Teşhis bağlamını koru, kimlik bilgilerini maskele. Gerçek erişim anahtarlarını hiçbir zaman kodda veya hata çıktılarında paylaşma.
