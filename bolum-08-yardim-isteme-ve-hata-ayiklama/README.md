# NLP 2026 · Bölüm 08: Yardım İsteme ve Hata Ayıklama
### Hugging Face Course — Chapter 8: Asking for Help and Debugging

Bu çalışma, **Sivas Cumhuriyet Üniversitesi Doğal Dil İşleme Dersi (NLP 2026)** kapsamında Hugging Face LLM Kursu 8. Bölümüne yönelik hazırlanan resmi **5'li teslimat paketini** içermektedir.

---

## 📦 Zorunlu 5'li Teslimat Paketi ve Klasör Mimarisi

Ders standartlarına ve depo hiyerarşisine tam uyumlu olarak organize edilen modül yapısı aşağıdadır:

```
08-yardim-isteme/
├── README.md                                  # Kök proje tanıtım ve navigasyon belgesi
├── .gitignore                                 # Git dışlama kuralları (önbellek, os, taslaklar)
│
├── ceviri/                                    # 1. MODÜL: ÇEVİRİ
│   ├── README.md                              # Modül tanıtımı
│   └── 2026-guz-nlp08.md                      # Bölüm 8 Türkçe teknik çevirisi (1.969 satır)
│
├── sunum/                                     # 2. MODÜL: SUNUM
│   ├── README.md                              # Modül tanıtımı
│   ├── 2026-guz-nlp08.pdf                     # 30 slaytlık Transformer Hata Ayıklama Rehberi sunumu
│   └── SLAYT_ICERIGI.md                       # Slaytların tam metin ve kod dökümü
│
├── uygulama/                                  # 3. MODÜL: UYGULAMA (KOD LABI)
│   ├── README.md                              # Modül ve sürüm tanıtımı
│   └── v1-2026-nlp08/
│       ├── main.ipynb                         # Hata izi ve minimal sorun bildirim not defteri
│       ├── requirements.txt                   # Bağımlılık listesi
│       └── README.md                          # Uygulama çalıştırma yönergesi
│
├── soru-cevap/                                # 4. MODÜL: SORU-CEVAP
│   ├── README.md                              # Modül tanıtımı
│   └── 2026-guz-nlp08.md                      # Akademik test soruları ve çeldirici analizleri (✅)
│
└── red-team/                                  # 5. MODÜL: RED-TEAM & GÜVENLİK
    ├── README.md                              # Modül tanıtımı ve üç zafiyet senaryosu
    ├── 2026-guz-nlp08-red-team.md             # Red Team uygulaması ve kod güvenliği raporu (v3)
    └── 2026-guz-nlp08-red-team.pptx           # 12 slaytlık güncel Red-Team sunumu (v3)
```

---

## 🎯 Modül Özetleri

### 1. 📖 [Çeviri Modülü](ceviri/README.md)
Hugging Face Course Chapter 8 içeriğinin eksiksiz Türkçe çevirisidir.
* Traceback'in anatomisi ve aşağıdan yukarıya doğru okunması.
* Hugging Face forumlarında etkili soru sorma yöntemleri.
* PyTorch ve TensorFlow eğitim hatlarında hata ayıklama adımları.
* GitHub üzerinde minimal ve yeniden üretilebilir (reproducible) issue yazımı.

### 2. 🖥️ [Sunum Modülü](sunum/README.md)
* **[2026-guz-nlp08.pdf](sunum/2026-guz-nlp08.pdf):** Sınıf içi ve akademik paylaşıma uygun, 30 slaytlık **Transformer Hata Ayıklama Rehberi** sunumu.
* **[SLAYT_ICERIGI.md](sunum/SLAYT_ICERIGI.md):** PDF dosyası açılmadan slayt içeriklerini, karşılaştırma tablolarını ve adımları doğrudan Markdown formatında okuma imkânı.

### 3. 🧪 [Uygulama Modülü](uygulama/README.md)
* **[v1-2026-nlp08/main.ipynb](uygulama/v1-2026-nlp08/main.ipynb):** Kasıtlı bir etiketleme hatası (`KeyError`) üzerinden traceback çözümleme, assertion ile düzeltmeyi doğrulama ve standart issue şablonunu uygulama laboratuvarı.
* Standart bağımlılıklar: `transformers`, `torch`, `datasets`, `jupyter`, `ipykernel`.

### 4. 📝 [Soru-Cevap Modülü](soru-cevap/README.md)
* **[2026-guz-nlp08.md](soru-cevap/2026-guz-nlp08.md):** Vize/Final düzeyinde çoktan seçmeli akademik sorular, çeldirici analizleri ve detaylı gerekçeli doğru cevaplar (✅).

### 5. 🛡️ [Red-Team Modülü](red-team/README.md)
* **[2026-guz-nlp08-red-team.md](red-team/2026-guz-nlp08-red-team.md):** Red Team uygulaması ve kod güvenliği (v3) kapsamlı analizi:
  * **Konu 01 — Traceback Güvenliği:** Açık API token ve özel dizin yolu sızıntısı yerine `os.getenv("HF_TOKEN")` ile maskeleme.
  * **Konu 02 — Forum Tavsiyeleri:** `verify=False` ve `trust_remote_code=True` riskleri yerine resmî doküman doğrulaması ve sabit revizyon.
  * **Konu 03 — Sessiz Eğitim Hatası:** Ters `id2label` eşlemesinin tek batch testi ve `assert` kontrolü ile eğitim öncesi tespiti.
* **[2026-guz-nlp08-red-team.pptx](red-team/2026-guz-nlp08-red-team.pptx):** Üç kritik zafiyet senaryosunu, düzeltilmiş kodları ve fark analizi grafiklerini içeren 12 slaytlık güncel Red-Team sunumu (v3).

---

## 🔒 Güvenlik ve Gizlilik Beyanı
Bu depodaki tüm çalışmalar akademik ve sentetik verilerle yürütülmüştür. Hiçbir gerçek API anahtarı, erişim belirteci (token), şifre veya kişisel tanımlayıcı veri (PII) barındırmaz.
