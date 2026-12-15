# Bölüm 12 uygulaması — v2 (kursun eksik adımlarını tamamlayan defterler)

Bu klasör, ilk teslimdeki uygulamayı (`../v1-2026-nlp12/`) **değiştirmeden** onun üstüne ekler. v1'deki gerçek çalıştırma sonuçları (12.5: hata 43,2 → 9,5 token; 12.6: Colab'da 50 adım) olduğu gibi kalır.

## Dosyalar

| Dosya | Kurs sayfası | Ne yapar | T4'te süre |
|---|---|---|---|
| `12_4_grpo_trl_minimal_colab.ipynb` | 12.4 | Sayfadaki minimal `GRPOTrainer` örneğini gerçek veri ve modelle çalıştırır; `reward`, `reward_std`, `kl` grafiklerini çizer | ≈ 5 dk |
| `12_5_grpo_ince_ayar_tam_colab.ipynb` | 12.5 | Alıştırmanın bütün adımları: W&B (isteğe bağlı), veri, model, LoRA, 50 token ödülü, eğitim, ödül/kayıp/KL grafikleri, önce/sonra ölçüm, `merge_and_unload`, Hub (isteğe bağlı), kedi metniyle üretim | ≈ 3,5 saat (T4'te ölçülen) |
| `12_6_unsloth_grpo_kurs_colab.ipynb` | 12.6 | Kurs sayfasının kodu: `<reasoning>`/`<answer>`, 5 ödül fonksiyonu, 250 adım, "Calculate pi." testi, GSM8K önce/sonra ölçümü, 16 bit ve GGUF kaydı | 4–5 saat |
| `12_5b_tekrar_cezasi_icerik_odulu_colab.ipynb` | 12.5 (B) | **İkinci deneme, bizim eklememiz:** kursun 50 token ödülüne tekrar cezası ve insan özetiyle örtüşme ödülü eklenir; 400 adım; önce/sonra uzunluk + tekrar oranı + tekrar eden cümle + örtüşme. Drive'dan kaldığı yerden devam | ≈ 1,5 saat |
| `12_6b_duzeltilmis_oduller_colab.ipynb` | 12.6 (B) | **İkinci deneme, bizim eklememiz:** Red Team'de bulunan ödül açıkları kapatılır (sayı olarak karşılaştırma, doğru cevap 3 puan, tek format ödülü DOTALL + en az 15 kelime düşünme); 500 adım; 50 test sorusunda önce/sonra (birebir + sayısal). LoRA: `grpo_duzeltilmis_lora.zip` | ≈ 2,5–3 saat |
| `12_6c_hesap_odulu_colab.ipynb` | 12.6 (C) | **Üçüncü deneme, bizim eklememiz:** 12.6 (B)'de model hesap yapmayı bırakınca bedava puanlar (int, xmlcount) kaldırıldı; yalnızca sayısal doğruluk (3) ve "format + düşünmede ≥2 işlem" (0,5). 500 adım, 50 test sorusu. LoRA: `grpo_12_6c_lora.zip` (panel tanır). **Çalıştırılmadı**; yerine 12.6 son sürüm denendi | ≈ 2–3 saat |
| `12_6_son_guvenli_grpo_colab.ipynb` | 12.6 (son) | **Önerilen son sürüm.** 12.6, 12.6b günlüklerinden bulunan 6 nedeni düzeltir: `beta 0.04` (TRL varsayılanı 0 idi), `mask_truncated_completions`, yalnızca sayısal doğruluk (2) + format (0,5), istem 384 token, sistem istemine "cevaba sadece sayı", varsayılan model Qwen2.5-1.5B-Instruct (Gemma seçeneği var). Güvenlik ağı: adım 0 ve her 50 adımdaki kontrol noktası 60 doğrulama sorusunda ölçülür, en iyisi seçilir; sonra 100 test sorusunda önce/sonra. LoRA: `grpo_12_6_son_lora.zip` | ≈ 2–3 saat |
| `12_6_son_degerlendirme_colab.ipynb` | 12.6 (son) | Eğitimsiz: son defterin Drive'daki kontrol noktalarını düzeltilmiş ölçüyle seçer ve 100 test sorusunda önce/sonra ölçer. Sonuç: adım 250, **56 → 63/100** | ≈ 20–25 dk |
| `dusunme_paneli_colab.ipynb` | 12.6 | **Canlı panel**: soru yazılır, model yazarken "Düşünme" ve "Cevap" kutuları ayrı dolar, ödül puanları hesaplanır; eğitilmiş/ham model karşılaştırması | kurulum + yükleme ≈ 5–8 dk |

## Kursun istekleri: önce → şimdi

| İstek | Önce (v1) | v2 ile |
|---|---|---|
| 12.4 minimal trainer örneğini çalıştırmak | Çalıştırılmadı | `12_4_...` |
| 12.4 `reward`, `reward_std`, `kl` takibi | Kısmen | `12_4_...` ve `12_5_...` grafikleri |
| 12.5 ödül ve kayıp grafiklerini yorumlamak | Yoktu | `12_5_...` bölüm 10 |
| 12.5 eğitim günlüğü | Yoktu | `egitim_gunlugu.json` (zip'te) |
| 12.5 kedi metniyle üretim | Yoktu | `12_5_...` bölüm 13 |
| 12.5 W&B, kaydet/Hub | Kapalı | İsteğe bağlı bayraklarla (`KULLAN_WANDB`, `HUB_GONDER`); yerel birleştirilmiş kayıt her zaman |
| 12.6 kurstaki 5 ödül fonksiyonu ile eğitim | Yoktu | `12_6_...` |
| 12.6 250 adım | 50 adım | `12_6_...` (`MAX_STEPS = 250`) |
| 12.6 eğitim sonrası test | Kısmen | "Calculate pi." + GSM8K test kümesinde önce/sonra |
| 12.6 16 bit, GGUF, Hub | Sadece LoRA | 16 bit + GGUF (Q8_0) yerel; Hub isteğe bağlı |
| Düşünmeyi ve cevabı canlı gösteren panel | Yoktu | `dusunme_paneli_colab.ipynb` |

## Çalıştırma sırası (Colab, Çalışma zamanı → T4 GPU)

1. `12_4_...` → Tümünü çalıştır.
2. `12_5_...` → Tümünü çalıştır. Sonda `grpo_12_5_sonuclar.zip` iner.
3. `12_6_...` → Uzun sürer. Kontrol noktaları varsayılan olarak Google Drive'a kaydedilir (`DRIVE_KULLAN = True`, Colab Drive izni ister); bağlantı koparsa defteri yeniden çalıştırın, kaldığı yerden sürer. Sonda `grpo_saved_lora.zip` ve `sonuclar_12_6.zip` iner. **`grpo_saved_lora.zip`'i saklayın.**
4. Sunumdan önce `dusunme_paneli_colab.ipynb`'yi açın, `grpo_saved_lora.zip`'i Dosyalar paneline sürükleyin, Tümünü çalıştır. Çıkan `gradio.live` bağlantısı tahtada açılır. Derse 10 dakika kala başlatın.
5. (İsteğe bağlı, zaman yeterse) `12_5b_...` ve `12_6b_...` → ayrı Colab sekmelerinde/hesaplarında Tümünü çalıştır. Sonda `grpo_12_5b_sonuclar.zip`, `sonuclar_12_6b.zip` ve `grpo_duzeltilmis_lora.zip` iner. Panel `grpo_duzeltilmis_lora.zip`'i de tanır.

Not: Daha önceki Colab eğitiminin `gemma_3_lora` klasörü indirildiyse o da panelde çalışır (`gemma_3_lora.zip` olarak yükleyin).

## Colab sonuçları (özet)

Ayrıntılar ve grafikler: [`sonuclar/SONUCLAR.md`](sonuclar/SONUCLAR.md).

| Deneme | Ne değişti | Sonuç |
|---|---|---|
| 12.4 | Kursun minimal örneği, 30 adım | Çalıştı; `kl` 0 → 0,0026 |
| 12.5 (Uygulama 1) | Kursun kodu, 1000 adım | 50 token hedefinden ortalama hata 43,2 → 4,9 token (≈ %89); 10/10 örnek iyileşti; tekrar eden cümle 34/66 → 0/24 |
| 12.5 (B) | Tekrar cezası + içerik ödülü, 400 adım | Hata 43,2 → 21,0; ilk koşudan zayıf, sunumda ilk koşu kullanıldı |
| 12.6 Deneme 1 | Kursun kodu (Gemma 3 1B), 250 adım | Katı format %0 → %90 ama sayısal doğru 4/20 → 0/20; cevaplar 348 → 62 token (format ödülü kandırıldı) |
| 12.6 Deneme 2 (B) | Düzeltilmiş ödüller, 500 adım | 50 soruda sayısal doğru 14 → 2; model hesap yapmayı bıraktı |
| 12.6 Deneme 3 (son) | Qwen2.5-1.5B, beta 0,04, kesilen cevaplar maskeli, en iyi kontrol noktası seçimi | 100 test sorusunda son sayıya göre **56 → 63**, son satıra göre 65 → 68; `<answer>` etiketi hiç kullanılmadı (0/100) |

Kazanç küçük ve ölçüme bağlı; bu yüzden iki ölçüyü birlikte veriyoruz. Ödülün neden kandırılabildiği Red Team klasöründe (Test 6 ve Test 7) anlatılıyor. LoRA ağırlıkları ve zip dosyaları depo kuralları gereği eklenmedi.

## Nasıl test edildi

Defterler önce küçük rastgele bir modelle CPU'da baştan sona denendi (trl 0.22.2, transformers 4.57.6). Gerçek eğitimler Google Colab T4 GPU'da takım tarafından çalıştırıldı; yukarıdaki sayılar bu koşulardan alınmıştır.
